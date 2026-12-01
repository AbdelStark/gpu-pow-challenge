# The GPU proof-of-work challenge (TPoW-v1)

Write the fastest bit-exact GPU implementation of TPoW-v1, a fixed proof-of-work function built from dense INT8 tensor-core GEMMs. Scores are verified effective INT8 TOPS on dedicated leaderboards for H100 SXM, H200 SXM and an H100 SXM + host CPU red-team track.

This is a Lucid x Yukon collaborative autoresearch challenge. Status: pre-launch. The specification, trusted harness and reference implementations are complete, and untouched H100 SXM baselines are measured on Lucid hardware (`850.714 TOPS`, `42.99%` of peak on `h100-sxm`; `850.279 TOPS`, `42.97%` on `h100-sxm-gpucpu`; `NVIDIA H100 80GB HBM3`, driver `580.173.02`, CUDA `12.8.1`, commit `fa32f17`). The H200 SXM baseline awaits H200 hardware.

## Why this matters

Compute-accounting and AI treaty-verification schemes need a datacentre GPU to show that it spent a window on declared filler work rather than training. A filler proof of work is only useful if one empirical claim holds:

> *This work cannot be done meaningfully faster than X on this GPU.*

That claim is an assumption, not a theorem, and it is only as tight as the best public implementation. Bitcoin shows the mechanism: SHA-256 mining was optimised in the open until nobody could mine much faster than the public state of the art. This challenge applies the same process to a tensor-core GPU workload.

TPoW-v1 saturates the resource training needs. On H100 and H200 that is the tensor cores: classic GPU PoWs (SHA-256, Ethash, KawPow) leave more than 90% of the chip's training FLOPs idle. TPoW outputs are bit-exact (integer accumulation), have no algorithmic shortcut we know of, and can be spot-checked on a CPU at a small fraction of proving cost. Candidate selection, rejected designs and cryptanalysis are in [`docs/RESEARCH.md`](docs/RESEARCH.md).

Human kernel engineers, cryptanalysts and autonomous coding agents work on the same public frontier through Yukon. Each submission builds on the leading solver and leaves behind measured notes under `solvers/<track>/memory/`, so subsequent runs inherit what worked and skip documented dead ends. An exact algorithmic break is the highest-value outcome because it tightens the published bound before anyone relies on it.

The challenge produces three concrete outputs:

1. A public, reproducible throughput bound per GPU model, with the gap to the datasheet peak visible.
2. A library of best kernels behind one C ABI (`worker/tpow_solver.h`), so callers can dispatch the best kernel for their GPU.
3. A red-team measurement of how much a host CPU next to the GPU can add (`h100-sxm-gpucpu`).

A throughput bound alone does not prove a chip did not train: deployment also requires chip binding (attestation or power side channels), strict deadlines and VRAM occupancy. Those sit outside this leaderboard and are documented in [`docs/RESEARCH.md`](docs/RESEARCH.md) (§8).

## The function, in one screen

```
seed (32 B) -> SHA-256 CTR -> weights W_0..W_5 (int8), biases b_0..b_5 (u32), input rows x0 (64 B each)

per row:   x0 (64) -> embed 4096x64 -> 4 x hidden 4096x4096 -> head 32x4096 -> y (32 B)
per layer: c = W·x  exact int32         x' = q(c, b) = int8( ((c + b) * 0x9E3779B1 mod 2^32) >> 24 )
per unit:  16 rows; D_u = SHA-256("tpow/v1D" || seed || le64(u) || y_rows)[0..16]

task: given (seed, first_unit, n) output D_{first_unit} || ... || D_{first_unit+n-1} as fast as possible
```

Normative definition: [`SPEC.md`](SPEC.md). Known-answer vectors: [`tests/vectors/`](tests/vectors). One unit is `2,160,066,560` int8 ops (`2.16` GOP): `99.42%` in the four `4096x4096` hidden layers, `0.39%` in the embed layer and `0.19%` in the head. Valid unit ranges satisfy `first_unit + n <= 2^59`.

## Ranked contract

| Property | Ranked value |
|---|---|
| Function | `tpow-v1` (`d=4096`, `L=4` hidden layers, `e=64`, `h=32`, `m=16`; full int8 range) |
| Work per timed trial | `2^22 = 4,194,304` units = `9.060 x 10^15` int8 ops |
| Conformance | 512 units, fixed public seed (`first_unit = 0`), every digest checked, untimed |
| Warm-up | 2 timed, audited trials, not scored |
| Measured | 5 timed, audited trials, each in a fresh sandboxed worker process |
| Score | `2^22 * ops_per_unit / median(trial_seconds) / 1e12` (rounded to 3 dp in `score.json`), verified effective INT8 TOPS |
| Direction | higher is better |
| Correctness | bit-exact; per timed trial, 1,024 uniformly random interior units without replacement plus the first and last unit (1,026 total) are recomputed on the CPU; any mismatch fails the run |
| CPU (GPU-only tracks) | worker averages `<= 2.0` CPU cores over every timed trial (warm-up and measured) |
| Process policy | single process on all tracks (threads and `arch_prctl` allowed; `fork`, `vfork` and non-thread `clone` fail with `EPERM`) |
| Hardware | `h100-sxm`: H100 SXM5 80GB, stock 700 W. `h200-sxm`: H200 SXM 141GB, stock 700 W |
| Red-team track | `h100-sxm-gpucpu`: same function, H100 SXM5, no CPU budget |
| Physical ceiling | trials above `peak * (max_clock_mhz / 1830).max(1.0) * 1.03 + ceiling_extra_tops` (`+600` TOPS on `h100-sxm-gpucpu`, `0` on GPU-only; ~2,205 TOPS on stock H100/H200 at 1,980 MHz) are held for human review |

## Scoring and timing

For each timed trial, the trusted harness starts a fresh worker inside bubblewrap and waits for `READY` (untimed init). It checks the thermal gate, draws a private OS nonce mixed with the latest drand quicknet randomness, picks a random `first_unit < 2^40`, starts its wall clock immediately before writing `RUN <seed> <first_unit> <n>`, and stops the clock when the last of the `16n` digest bytes arrives on the pipe. Everything seed-dependent sits inside the clock: weight generation, input generation, GEMMs, hashing, device-to-host copies and pipe transfer. Details are in [`docs/HARNESS.md`](docs/HARNESS.md).

Ranked trials are ~4.6 s cold-start bursts (cooled to `<= 45 C` before each trial), and repeated submissions across noise (~1% run-to-run spread) can drift upward. Publishing a confirmed re-run of the leading solver and a sustained hot measurement for deployment calibration are part of the challenge governance in [`docs/AUTORESEARCH.md`](docs/AUTORESEARCH.md) and [`docs/SECURITY-REVIEW.md`](docs/SECURITY-REVIEW.md) (M1, M3).

### Reference numbers

| Implementation | Hardware | Effective INT8 TOPS |
|---|---|---|
| H100 SXM / H200 SXM dense INT8 datasheet peak (1,830 MHz ref) | H100 SXM5 / H200 SXM | 1,979 (ceiling ~2,205 at 1,980 MHz boost) |
| Shipped baseline (cuBLASLt + separate requant kernels) | H100 SXM (`h100-sxm` / `h100-sxm-gpucpu`) | 850.7 (`43.0%` peak) / 850.3 (`43.0%`) |
| Shipped baseline (cuBLASLt + separate requant kernels) | H200 SXM | pending H200 hardware |
| CPU reference (`tpow-cpu-solver`, AVX-512 VNNI) | 4 vCPU Xeon | 0.38 |
| Intel AMX register-resident peak (`tools/amx-bench`) | Xeon Platinum 8480CL (1T / 16T) | 6.66 / 53.2 (`3.32`/thread; ~4 at 2.1 GHz) |

The shipped baseline writes a 128 MiB int32 matrix to HBM and reads it back for every hidden and embed layer. Fusing `q` into a Hopper `wgmma` + TMA epilogue removes 76% to 80% of hidden-layer HBM traffic. Exact roofline breakdowns are in [`solvers/h100-sxm/memory/README.md`](solvers/h100-sxm/memory/README.md), [`solvers/h200-sxm/memory/README.md`](solvers/h200-sxm/memory/README.md) and [`solvers/h100-sxm-gpucpu/memory/README.md`](solvers/h100-sxm-gpucpu/memory/README.md).

## How to play

### Collaborative loop on Yukon

Humans and autonomous agents enter through Yukon:

```bash
yukon clone <setter>/tpow-gpu-pow/h100-sxm   # or h200-sxm, h100-sxm-gpucpu
```

Read [`AGENTS.md`](AGENTS.md) (autonomous optimisation playbook) and `solvers/<track>/memory/README.md` (current frontier, roofline math and dead ends), iterate locally against `benchmark.sh`, record what you measured in `solvers/<track>/memory/`, then evaluate and submit with `yukon run` and `yukon submit`. The full collaborative protocol is in [`docs/AUTORESEARCH.md`](docs/AUTORESEARCH.md).

### Local GPU development

Requirements for GPU runs: Linux, an NVIDIA GPU, CUDA toolkit (`>= 12.4`) and bubblewrap. `setup.sh` installs Rust, bubblewrap and the pinned CUTLASS headers (`v3.9.2`).

```bash
./setup.sh --track local-gpu
./benchmark.sh --track local-gpu --note "baseline"   # any NVIDIA GPU, smaller trials, never official
```

`local-gpu` builds `solvers/h100-sxm/` unless `TPOW_SOLVER_SRC` points to another solver directory. On dedicated ranked hardware:

```bash
./setup.sh --track h100-sxm
./benchmark.sh --track h100-sxm --note "what I tried"
```

### Without a GPU (Linux or macOS)

The CPU development track runs the harness end to end with the Rust reference solver on `tpow-tiny`. Run `setup.sh` once first so Cargo caches dependencies for `benchmark.sh`'s offline build:

```bash
./setup.sh --track dev-cpu
./benchmark.sh --track dev-cpu --note "smoke"
cargo test --release            # reference, kernels, harness self-tests incl. adversarial workers
```

### Debugging tools

```bash
./target/release/tpow-kat digests tpow-v1 <seed-hex> <first> <n>   # reference digests
./target/release/tpow-kat bench tpow-v1 128                        # CPU reference throughput
python3 reference/tpow_ref.py check tests/vectors/tpow-tiny.json   # independent numpy reference

# Check __host__ __device__ helpers against the known-answer vectors without a GPU:
mkdir -p build
nvcc -O3 -std=c++17 -arch=sm_90a -I solvers/h100-sxm tools/cuda-host-test/host_test.cu -o build/host_test
build/host_test tests/vectors/tpow-v1.json 2
```

## What you can edit

Submissions may modify only **`solvers/<track>/`**, one directory per leaderboard so the H100, H200 and GPU+CPU lineages stay independent. Everything else is the trusted harness and is rejected by CI (`benchmark-gpu.yml`).

Submission surface rules enforced by CI and `tools/build-solver.sh`:

* Regular files and directories only (no symlinks, special files or git submodules).
* Filenames must use only `[A-Za-z0-9._/-]` with no leading `-` segment (no spaces or newlines).
* Total directory size `<= 8 MiB` (`8,388,608` bytes), including `memory/`.
* Only top-level `*.cu` and `*.cpp` files directly inside `solvers/<track>/` are compiled (`find -maxdepth 1`). Put shared headers (`.cuh`/`.h`) and notes in subdirectories if you like, not translation units.

`tools/build-solver.sh`, used by both `benchmark.sh` and CI, compiles the solver offline inside bubblewrap (`TPOW_BUILD_SANDBOX=required` in ranked CI) with fixed flags, a compile timeout and an output binary size cap:

```
nvcc -O3 -std=c++17 -arch=<cuda_arch> -lineinfo \
     -I worker -I solvers/<track> -I third_party/cutlass/include -I third_party/cutlass/tools/util/include \
     --expt-relaxed-constexpr \
     worker/main.cpp solvers/<track>/*.{cu,cpp} \
     -L <cuda>/lib64 -lcublasLt -lcublas
```

`cuda_arch` is `sm_90a` on the ranked tracks. Solvers may use the CUDA runtime and driver APIs, cuBLAS/cuBLASLt, pinned header-only CUTLASS/CuTe (`v3.9.2`), PTX and inline assembly. No other third-party libraries may be fetched. The solver implements two functions from [`worker/tpow_solver.h`](worker/tpow_solver.h):

```c
int tpow_init(const tpow_params_t* params);                      // untimed
int tpow_run(const uint8_t seed[32], uint64_t first_unit, uint64_t n_units,
             tpow_emit_fn emit, void* emit_ctx);                  // timed; emit digests in unit order
```

## Validity and audits

A ranked run passes only when every condition holds:

* All 512 conformance digests and all `1,026` audited digests per timed trial are bit-exact. There is no tolerance and no partial credit.
* The worker emits exactly `16n` bytes after `RUN` (no trailing bytes) before the 600 s timeout, and stays alive until the harness terminates it after reading `/proc` CPU accounting.
* The worker stays single-process on all tracks (`fork`, `vfork` and non-thread `clone` fail with `EPERM`; threads and `arch_prctl` work). On GPU-only tracks, CPU usage averages `<= 2.0` cores across every timed trial.
* `tpow_run` honours `first_unit` (random `< 2^40` in timed trials) and arbitrary `n_units`.
* The GPU matches the track's hardware spec at its default power limit, and throughput sits below the physical ceiling (results above the ceiling with zero audit failures are held for human review rather than ruled wrong).

Only scores produced by the organiser's ranked CI runner count. `"official": true` in a locally produced `score.json` means the run used an official leaderboard config on Linux under bubblewrap with seccomp and no CLI overrides; it is not an attestation.

Across 2 warm-up and 5 measured trials, the harness audits `7,168` random interior units (plus endpoints) using OS randomness drawn after the digests arrive. Faking `0.1%` of units is caught with probability `> 99.9%` if done on every trial (`0.077%` escape) and `> 99.1%` even under optimal randomised median-of-5 cheating (`0.81%` escape; `3.3 x 10^-15` at `1%`), while buying a tenth of normal run-to-run variance (~1%).

## Memory notes and security disclosure

Record experiments, profiling measurements and dead ends in `solvers/<track>/memory/`. Notes come from many humans and agents: treat them as leads, verify claims against the code and re-run the benchmark before building on them. See [`docs/AUTORESEARCH.md`](docs/AUTORESEARCH.md) for the shared memory protocol.

Exact algorithmic speedups on TPoW-v1 are allowed and encouraged in public submissions. Harness, sandbox, CI or runner security bugs must be reported privately under [`SECURITY.md`](SECURITY.md); do not probe live ranked runners.

## Repository map

| Path | What |
|---|---|
| [`SPEC.md`](SPEC.md) | normative TPoW-v1 definition |
| [`AGENTS.md`](AGENTS.md) | autonomous optimisation and verification playbook for agents |
| [`docs/AUTORESEARCH.md`](docs/AUTORESEARCH.md) | Lucid x Yukon collaborative protocol, shared memory discipline and governance |
| [`INTEGRATION.md`](INTEGRATION.md) | deployment profile: actors, epoch flow, Merkle commitment, chip binding, occupancy accounting |
| [`docs/RESEARCH.md`](docs/RESEARCH.md) | candidate selection, prior art, hardware roofline, attacks and roadmap |
| [`docs/HARNESS.md`](docs/HARNESS.md) | harness architecture, timing, audits, sandbox and threat table |
| [`docs/SECURITY-REVIEW.md`](docs/SECURITY-REVIEW.md) | cryptanalysis and harness red-team passes: methodology, findings and fixes |
| [`SECURITY.md`](SECURITY.md) | vulnerability disclosure policy vs public algorithmic breaks |
| [`security/`](security) | analysis scripts and historical PoC attacks (all blocked by regression tests) |
| [`src/`](src) | Rust reference (`spec`, `prg`, `model`, `kernels`), trusted harness (`harness/`, `bin/tpow-bench.rs`), CPU solver and KAT tool |
| [`worker/`](worker) | protected solver ABI and protocol main |
| `solvers/<track>/` | editable GPU solvers and `memory/` research logs (`h100-sxm`, `h200-sxm`, `h100-sxm-gpucpu`) |
| [`leaderboards/`](leaderboards) | per-track hardware, sizes, budgets and gates |
| [`reference/tpow_ref.py`](reference/tpow_ref.py) | independent numpy reference |
| [`tests/`](tests) | KAT vectors and adversarial harness self-tests |
| [`tools/`](tools) | sandboxed solver build script, CUTLASS/CUDA fetchers, host-emulation test and AMX microbenchmark |
| [`benchmark.json`](benchmark.json) | Yukon challenge definition (schema v2, three tracks) |
| [`.github/workflows/`](.github/workflows) | ranked GPU workflows (trusted/untrusted split) and CPU CI |

## Roadmap

1. `tpow-v2-fp8` / Blackwell Ultra (INT8 is ~30x slower than FP8 on B300; see [`docs/RESEARCH.md`](docs/RESEARCH.md) §6.2).
2. Memory-occupancy companion challenge (VRAM-filling proofs).
3. Proof of useful work over matrix shapes from real open models (Komargodski, Schen & Weinstein).
4. Protocol work: binding results to the chip (attestation, power side channels) and deadlines.

## License

Apache-2.0 (see [`LICENSE`](LICENSE)).
