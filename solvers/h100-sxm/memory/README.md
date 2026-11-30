# H100 SXM: solver notes

Track target: one NVIDIA H100 SXM5 80GB (`sm_90a`, 132 SMs, 1,979 TOPS dense INT8 at 1,830 MHz reference clock, 3.35 TB/s HBM3, 50 MiB L2, 228 KiB SMEM per SM, stock 700 W TDP, `<= 2.0` average CPU cores across all timed trials, physical ceiling ~2,205 TOPS at 1,980 MHz max boost).

Record every meaningful run here: what changed, GPU, driver/CUDA version, exact command, score and telemetry, and why it won or failed. Treat notes from earlier contributors and agents as leads, verify them against the live code and re-run before relying on a claim. See [`docs/AUTORESEARCH.md`](../../../docs/AUTORESEARCH.md) for the shared memory protocol.

## Shipped baseline anatomy (`tpow_solver.cu`)

The shipped solver is deliberately unfused. It runs batches of `kBatchUnits = 512` units (`8,192` rows), launching 14 kernels per batch (1 PRG fill, 2 kernels per layer for 6 layers, 1 digest) serialised on one stream. Because `beta = 0` in `cublasLtMatmul`, cuBLASLt writes int32 `C` without reading it, and `requant_kernel` reads `C` back to write int8 activations.

Exact HBM traffic per 8,192-row batch (`[estimate]` from `SPEC.md` shapes and `tpow_solver.cu`, assuming cold weights):

| Stage | Launches / batch | Ops (GOP) | Unfused HBM traffic | Unfused HBM time at 3.35 TB/s | Ideal compute time at 1,979 TOPS |
|---|---:|---:|---|---:|---:|
| `x0` PRG + embed (`4096x64`) | 3 | 4.29 (0.39%) | 0.5 wr + 0.5 rd (`x0`), 0.25 rd (`W0`), 128 wr + 128 rd (`C`), 32 wr (`X1`) = **289.3 MiB** | 90.5 us | 2.2 us |
| 1 hidden layer (`4096x4096`) | 2 | 274.88 | 16 rd (`W`), 32 rd (`X`), 128 wr + 128 rd (`C`), 32 wr (`X'`) = **336.0 MiB** | 105.2 us | 138.9 us |
| All 4 hidden layers | 8 | 1,099.51 (99.42%) | 4 x 336 MiB = **1,344.0 MiB** (1,280 MiB if `W` hits L2) | 420.7 us | 555.6 us |
| Head (`32x4096`) + digests | 3 | 2.15 (0.19%) | 32 rd (`X5`), 0.125 rd (`W5`), 1 wr + 1 rd (`C`), 0.25 wr + 0.25 rd (`y`) = **34.6 MiB** | 10.8 us | 1.1 us |
| **Total per 8,192-row batch** | **14** | **1,105.95** | **1,667.9 MiB** (1.75 GB) | **522.1 us** | **558.8 us** |

Two consequences jump out of that table:

* Each hidden layer pays 256 MiB of unnecessary int32 `C` round-trip traffic (128 MiB write + 128 MiB read), and the embed layer pays the exact same 256 MiB round-trip for only 4.29 GOP (90.5 us of memory traffic, ~16% of an ideal peak-rate batch).
* All six weight matrices total `64.375 MiB` (`4 x 16 MiB` hidden + `0.25 MiB` embed + `0.125 MiB` head; biases are `80.1 KiB`). Because `64 MiB > 50 MiB` L2, cycling through all layers every 8,192 rows evicts every hidden weight matrix from L2 every batch.

## Roofline targets (`[datasheet]` / `[estimate]`)

H100 dense INT8 ridge point is `1,979 TOPS / 3.35 TB/s = 591 ops/byte`. Ideal compute floor for a full `2^22`-unit trial (`9.060 x 10^15` ops) is `4.578 s` at 1,979 TOPS; total digest pipe traffic over the whole trial is `64 MiB` (~14.7 MB/s at peak, negligible when streamed).

| Configuration (8,192 rows) | Hidden layer HBM traffic | Hidden layer AI | Full-batch HBM traffic | Full-batch HBM time at 3.35 TB/s |
|---|---:|---:|---:|---:|
| Unfused baseline (cold `W`) | 336 MiB | 780 ops/B | 1,668 MiB | 522.1 us |
| Epilogue-fused `q`, 6 separate layers (cold `W`) | 80 MiB (-76.2%) | 3,277 ops/B | 386 MiB (-76.9%) | 120.8 us |
| Epilogue-fused `q`, L2-resident `W` + embed fused into L1 + head fused into L4 | 64 MiB (-80.0% vs L2-`W` unfused) | 4,096 ops/B | ~192 MiB (-88.5%) | 60.1 us |

Once `q` is fused into the GEMM epilogue, arithmetic intensity sits 5.5x to 7x above the H100 ridge point. At that point, the limit shifts from HBM bandwidth to tensor-core issue efficiency (`wgmma`), tile wave occupancy and 700 W power throttling.

## Headroom, roughly in order of expected payoff

1. Fuse `q` into the GEMM epilogue for both hidden and embed layers. Keep the int32 accumulator in registers and write only int8 activations. On `sm_90a`, CUTLASS 3.x / CuTe warp-specialised TMA plus `wgmma.mma_async` (`.s8.s8.s32`) with a custom epilogue is the direct route; `q` costs two integer ops per output and hides behind the MMAs. Fusing `q` eliminates 76% of cold-cache hidden traffic and cuts embed traffic by 88.5%.
2. Raise macro-batch size for L2 weight residency and wave saturation. One hidden activation tensor of 32,768 rows (2,048 units) is 128 MiB (trivial in 80 GB HBM). Running a whole macro-batch through layer `l` before advancing to `l + 1` keeps the 16 MiB `W_l` resident in the 50 MiB L2 across many tile waves and avoids tail effects on 132 SMs. Pair with large `N` wgmma tiles (such as `m64n256k32`) and 2-CTA clusters with TMA multicast of `W`.
3. Build a persistent warp-specialised kernel with cross-batch overlap. Walking `(batch, layer)` tiles inside one persistent kernel removes the 14 launch gaps per batch and lets the tail of layer `l` overlap with the start of layer `l + 1` or the next batch.
4. Fuse embed into layer 1 and head plus digest into layer 4. Embed (`K = 64`) can generate `x0` on the fly, run `W_0 * x0` + `q` in shared memory and feed layer 1 without ever writing `X_1` to HBM; fusing head (`N = 32`) + SHA-256 digest into layer 4's epilogue eliminates the `X_5` round-trip too (bringing total batch HBM traffic down to ~192 MiB).
5. Optimise for the 700 W power cap. Random-data INT8 GEMMs draw up to ~100 W more than zeros and throttle SM clocks below 1,980 MHz boost. Lower HBM traffic leaves more wattage for the tensor cores, and exact power-reducing operand encodings are valid. Track `sm_clock_mhz_median` and `power_w_median` on every run.
6. Keep host overhead and CPU usage clean. Continue streaming digests asynchronously via `emit()` while later batches compute, honour random `first_unit < 2^40` in 64-bit arithmetic, and call `cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync)` (or use a single sync thread) so `cudaEventSynchronize` spin-waiting never trips the `<= 2.0` CPU-core budget.

## Frontier and experiment log

Record actual measurements only. Leave unmeasured cells blank or `pending`; never extrapolate `local-gpu` ratios into H100 TOPS.

| Date / commit | Hardware & CUDA | Command | Score (TOPS) | % peak | Spread | SM clock / Power / CPU | Hypothesis & change | Verdict |
|---|---|---|---:|---:|---:|---|---|---|
| baseline (`tpow_solver.cu`) | H100 SXM5 80GB | `./benchmark.sh --track h100-sxm --note "baseline"` | pending | pending | pending | pending | Unfused cuBLASLt + separate `requant_kernel`, 512-unit batches | baseline |

## Known dead ends

(None recorded yet. When an experiment regresses or hits a hardware wall, add one dated line stating the change, measured delta and root cause so future runs skip it.)

## Checks

* Run `tools/cuda-host-test` against `tests/vectors/tpow-v1.json` to check `__host__ __device__` helpers without a GPU.
* Run `TPOW_BUILD_SANDBOX=auto tools/build-solver.sh solvers/h100-sxm sm_90a build/check-h100` to verify ranked `sm_90a` compilation and sandbox constraints.
* Exact algorithmic speedups are allowed and welcome. Document them here.
