# TPoW-v1 security review (pre-launch red team, pass 1)

**Date:** 2026-11-30 · **Scope:** commit `31d5700` (SPEC.md, `src/`, `worker/`,
`tools/`, `.github/workflows/`, leaderboards) · **Status:** H1–H7, S1, S2, S3-doc, I3, I4
fixed and verified (§10); M1 and M3 are open process decisions; GPU-side checks pending ranked hardware.

This is the first adversarial pass over TPoW-v1 before the optimisation
challenge opens to the community. It asks two separate questions:

1. **Is the function sound?** Is there an exact shortcut that computes
   TPoW-v1 meaningfully faster than dense INT8 GEMM on Hopper? This is
   cryptanalysis of the construction itself.
2. **Is the measurement sound?** Can a submission get a higher verified
   score than its honest GPU throughput, or compromise the ranking
   infrastructure? This is a red team of the harness and CI.

Everything below labelled **[confirmed]** was reproduced in this review, with
the command given. **[code review]** means read from the source but not
executed (usually because it needs a GPU). **[estimate]** is arithmetic or
inference.

---

## 0. Verdict

**The function holds up. The harness and CI do not yet.**

* **Function (TPoW-v1 core):** no exact shortcut found on sm_90. Every attack
  class tried is either impossible or loses by a wide margin. The closest
  candidate, Strassen with the int9 overflow parts on 2:4 sparse tensor cores,
  costs at least **1.69x** the plain GEMM rather than the 0.875x it would need.
  The statistical tests of `q` and the activations are clean. One real
  algebraic property of `q` turned up (a Fibonacci-lattice structure, §3.3). It
  is not exploitable, but the docs should describe it accurately.
* **Harness and infrastructure:** three **High** findings, all confirmed
  end-to-end:
  * a complete bypass of the GPU-only CPU budget, worth up to about 20% of
    score on a DGX-class host (H1);
  * compile-time and run-time exfiltration of any runner-readable file into the
    CI log (H2, H3).

  There is also a confirmed GitHub Actions script injection on the GPU runner
  (H4), and a GPU-isolation path that fails open (H5).
* **Spec:** one edge-case bug. Unit indices ≥ 2^59 alias each other's inputs,
  and the Rust and Python references disagree there (S1). It is harmless for
  the challenge but matters for any protocol built on the function.

**Recommendation:** fix H1–H5 before opening submissions; all of them are
small, local changes (§7). Separately, before using the leaderboard number as
a deployment threshold, decide the burst-vs-sustained question (M1).

| ID | Severity | Area | Title | Evidence | Status (§10) |
|---|---|---|---|---|---|
| H1 | **High** | harness | CPU budget bypassed by auto-reaped child processes | [confirmed] E2E, unsandboxed and under bwrap | **Fixed**: seccomp, no new processes |
| H2 | **High** | CI | Untrusted solver compiled unsandboxed on the ranked runner; `.incbin` embeds any host file | [confirmed] g++ | **Fixed**: sandboxed build (ephemeral runners: operator action) |
| H3 | **High** | sandbox | Worker can read the whole host FS except `/home:/root:/var/tmp`; stderr goes to the CI log | [confirmed] real bwrap + tpow-bench | **Fixed**: allow-list FS, quiet stderr in CI |
| H4 | Medium | CI | `${{ github.ref_name }}` interpolated into a bash `run:` on the self-hosted runner | [confirmed] rendering | **Fixed**: `env:` |
| H5 | Medium | sandbox | Unknown GPU minor ⇒ every `/dev/nvidiaN` is bound (fail-open); `CUDA_VISIBLE_DEVICES` is advisory | [code review] | **Fixed**: fail closed + context check (needs GPU validation) |
| H6 | Low/Med | harness | Physical ceiling ignores host CPU (gpucpu track) and non-tensor INT8 paths | [code review] + [estimate] | **Fixed**: `ceiling_extra_tops`, review wording |
| S1 | Low (challenge) / Med (deployment) | spec | PRG counter overflow: unit `u` and `u + 2^59` have identical inputs; Rust wraps, Python crashes | [confirmed] | **Fixed**: domain `u < 2^59` everywhere |
| S2 | Low | harness | `first_unit` is always 0; the ABI path for other ranges is never exercised | [code review] | **Fixed**: random per trial |
| M1 | Medium | method | Bound is a ~4.6 s cold-start burst; deployment runs hot and sustained | [estimate] | Open (process decision); documented |
| M2 | Low | method | Organiser can grind the private nonce; drand is not verified; doc overclaims | [code review] | Doc corrected; commit-reveal open |
| M3 | Low | method | Best-of-N submissions inflate the published bound by noise | [estimate] | Open (process decision) |
| H7 | Low | harness | Harness exits `OK` when it cannot write `score.json` | [confirmed] | **Fixed** |
| I1–I6 | Info | various | See §6 | — | I3, I4 fixed |

---

## 1. Scope, assets and threat model

**Assets.**

1. *The bound*: the published verified-TOPS number per GPU model. Its purpose
   is to be close to the true best possible throughput (RESEARCH §1, `slack`).
   Anything that inflates a score dishonestly, or hides a real shortcut,
   corrupts it.
2. *Ranking integrity*: one submission must not be able to affect another's
   score.
3. *The ranked runner*: a self-hosted H100/H200 host with GitHub runner
   credentials, running untrusted code.
4. *The function as a future protocol primitive*: properties that the
   challenge does not exercise but a deployment will (unit ranges, thresholds).

**Adversaries.**

* **A1, contestant:** controls `solvers/<track>/` (≤ 8 MiB, any `.cu`/`.cpp`,
  headers, inline PTX/asm) and possibly the submission branch name. Goal: a
  higher score than honest, or tampering with others' runs.
* **A2, cryptanalyst:** wants an exact shortcut. The README says such a
  shortcut is *welcome*. It is in scope because it moves the bound.
* **A3, organiser:** controls the harness randomness. Relevant only to the
  "publicly anchored inputs" claim.
* **A4, deployment prover:** uses the function inside a compute-accounting
  protocol. Out of scope for the leaderboard, but listed where the function
  itself is involved.

**Not in scope:** NVIDIA driver kernel exploits; physical attacks on the host;
the Yukon platform's own submission pipeline (not in this repo); performance
of the shipped baseline solver.

---

## 2. Methodology

Environment: 4-vCPU Intel Xeon (Sapphire Rapids class; AVX-512 VNNI, AMX),
Linux 6.18, Rust (pinned toolchain), gcc 13, Python 3 + numpy 2.5,
bubblewrap installed for this review. **No GPU and no nvcc**, so
GPU-dependent items are code review or estimates and are labelled as such.

Process:

1. **Read everything normative and trusted:** SPEC.md, README.md,
   docs/RESEARCH.md, docs/HARNESS.md, `src/**`, `worker/**`, `tools/**`,
   workflows, leaderboards. The full list of claims was extracted and each was
   either tested or argued below.
2. **Baseline:** `cargo test --release --locked` gives 11 unit tests and 9
   harness self-tests, all passing, including `sandbox_blocks_escapes` under
   real bwrap.
3. **Function cryptanalysis (§3):** enumerated attack classes (algebraic,
   bilinear, format and decomposition, sparsity, approximate-then-correct,
   precomputation, structure in `q`, statistical structure in activations,
   hash/PRG domain separation, index arithmetic). For each, either a
   cost-model argument (`security/analysis/shortcut_cost_model.py`) or an
   experiment (`security/analysis/q_and_activations.py`). The experiment
   pipeline is first validated **bit-exactly** against
   `tests/vectors/tpow-v1.json` before any statistic is trusted.
4. **Harness red team (§4):** for each mechanism in HARNESS.md §6–§9, asked
   "what does this actually measure, and what does it miss?". Each hypothesis
   was turned into an adversarial worker and run against the **real
   `tpow-bench` binary**, both unsandboxed and under its own bwrap
   configuration, with an honest-solver control in the same configuration.
5. **Fix validation:** where a fix is proposed and testable here (H1), the fix
   was checked against the same attack.

Every artefact is in `security/` (see `security/README.md`); outputs are
committed next to the scripts.

---

## 3. Function cryptanalysis

### 3.1 What a shortcut would have to do

Per row and layer: `c = W·x` (exact integer), then `x' = q(c, b)`. Since
`|c| ≤ 2^26 < 2^31`, knowing `c mod 2^32` and knowing `c` are equivalent. A
shortcut must therefore do one of:

* (a) compute the exact integer GEMM more cheaply than INT8 dense tensor-core
  rate allows;
* (b) avoid needing the exact `c` (exploit `q`);
* (c) avoid some rows, outputs or layers (exploit dependency structure);
* (d) reuse work across rows, units or trials.

### 3.2 (a) Cheaper exact GEMM: all closed on Hopper

Output of `python3 -I security/analysis/shortcut_cost_model.py` (full text in
`security/analysis/shortcut_cost_model.out`):

| Approach | Cost vs dense INT8 | Why |
|---|---|---|
| Strassen, one level, operands split into int8 lo + 256·hi | **2.50x** | Sums of two uniform int8 need 9 bits. 4 one-sided products cost 2 GEMMs each and 3 two-sided ones cost 4 each: 20 vs 8 |
| Same, hi parts on 2:4 sparse INT8 cores (optimistic: ignores the 5.1% of 4-groups that violate 2:4) | **1.69x** | 7 lo·lo products cost 7; 13 correction products at ≥ 0.5 each cost ≥ 6.5 |
| Any offset or u8/s8 mixing to make sums fit | no help | Best 256-value window covers 75.0% of `a ± b`, so overflow density is **≥ 25%** whatever the encoding [confirmed] |
| Precomputing W-side sums (W is fixed for 2^26 rows) | no help | Width, not precomputation, is the obstacle |
| Deeper Strassen recursion | worse | Operands widen further |
| FP8 e4m3 digit decomposition | 4x | int8 is not e4m3-representable; Karatsuba's 5-bit middle sums are not e4m3-exact either |
| FP16/BF16 | 2x | Half rate on H100 |
| INT4 / FP4 / binary | n/a | No Hopper wgmma path (and 4 or 64 GEMMs anyway) |
| 2:4 sparsity on dense W (W = W1 + W2) | 1.00x | No gain, as the docs claim |
| Winograd 1968 inner product | not a GEMM | Operand `x+w` depends on (row, col); CUDA cores only |
| Four-Russians / table methods with a fixed W | ≫1x | Alphabet 256: a table over t columns needs 256^t entries; gain is about log₂₅₆ d ≈ 1.5 even on a CPU |

**Lower-bound argument for bilinear schemes.** A rank-r bilinear algorithm
for 2x2 block products saves at most `1 − r/8`. Any product that keeps an
operand side unsummed gives no saving: the rank of 2x2 matmul with one side
restricted to single entries is 8. So savings require sums, sums require 9-bit
operands, and the ≥ 25% overflow density costs more than the 12.5% saved at
any exact rate Hopper offers. **Verdict: closed.** RESEARCH §6.1's "2-4x" claim
should be replaced with these numbers.

### 3.3 (b) Exploiting `q`: closed, with one structural property to document

Output of `python3 -I security/analysis/q_and_activations.py 2048` (full text
in `security/analysis/q_and_activations.out`):

* **A1, every accumulator bit matters [confirmed].** Flipping any single bit
  k = 0..31 of `v = c + b` changes `q` with probability **1.000**. The top byte
  of `K·2^k mod 2^32` is nonzero for all k (minimum `0x10` at k = 28), so no
  power-of-two modulus `c mod 2^k`, k < 32, determines `q`. Narrow
  wrap-around accumulators (int16, etc.) are useless.
* **A3, approximate `c` is useless [confirmed].** For a Gaussian error of any
  σ, `P[q(c+err) = q(c)]` equals `P[err = 0]` plus the 1/256 chance floor. An
  approximate GEMM (FP8, low-rank, sketching) gives no information about `q`.
* **A2/A4, lattice structure [confirmed, new].** `K = 0x9E3779B1 ≈ 2^32/φ` is
  a Fibonacci-hashing constant, so `{D : K·D mod 2^32 is small}` is a 2-D
  lattice. For example, `|K·50549 mod 2^32| = 2^13.5` and
  `q(v + 50549) = q(v)` with probability 0.999. Taken further,
  `q(c, b) = q(c mod 50549, b)` holds **99.6%** of the time at real
  hidden-layer magnitudes. So `q` is **not** a random function of `c`: it has
  structured collisions.
  * *Why it is not an attack:* the residue `c mod 50549` is a function of the
    exact integer dot product, and the operands are still 8-bit. Only the
    accumulator would shrink, and accumulator width is not the tensor-core
    bottleneck. No hardware computes modular dot products faster. The
    lattice's moduli are not powers of two (A1), so wrap-around arithmetic
    cannot reach them.
  * *Action:* SPEC §7 says "every bit of `c + b` reaches the output through
    carries". That is correct for single bits (A1) but should not be read as
    "q is a random oracle of c". Document the lattice. Keep `K`. A future
    multiplier must be re-checked so that no `K·2^k` has a zero top byte.
* **Activations are uniform and independent [confirmed]** at full v1 width,
  over 2048 rows of a fresh seed, per layer:
  * activation-histogram χ²(255) is 227–267 (99.9% critical value 330);
  * zeros are 0.38–0.39% (1/256 = 0.39%);
  * means are −0.49 to −0.53 (uniform int8 mean is −0.5);
  * per-column means are uniform, χ²(4096) = 3968–4258 (critical value 4415);
  * the maximum |corr| over 256² column pairs is ≤ 0.108, matching the
    expected maximum of about 0.10 for N = 2048;
  * lag-1 row correlation is ≤ 0.009 in magnitude, and `corr(x', c)` is
    ≤ 0.002;
  * all 8 bits of the last hidden layer are balanced within 0.0003;
  * input-to-output max |corr| is 0.093, which is noise.

  Accumulators: `std(c)` is 43.7k for the embed layer and about 349.5k for
  hidden layers. The max `|c|` observed was 2^20.9, far below the 2^26 bound.
  **No sparsity, bias or structure is available to exploit.**

### 3.4 (c) Skipping work: closed

The head is dense in all 4096 last-hidden outputs, each hidden output is dense
in all 4096 inputs, and the digest covers all `m·h` head bytes. Every MAC is on
the dependency path of the digest. Layer collapse is blocked by the
truncation in `q` (`W₂·W₁` cannot be precomputed). An algebraic rewrite
`2^24·c' = W'·A − W'·(A mod 2^24)` still needs the low 24 bits of every `A`,
which is the full nonlinearity.

### 3.5 (d) Reuse: closed in the challenge; open past `u ≥ 2^59` (S1)

* Across trials: a fresh 256-bit seed after READY, and a fresh process.
  Nothing seed-dependent survives.
* Across rows: inputs are independent PRG blocks; there is no shared prefix
  beyond W, which is the intended GEMM sharing.
* Across units: **S1** below. Units `u` and `u + 2^59` have *identical* inputs
  and head outputs because the PRG counter `32u` wraps mod 2^64 [confirmed].
  Not reachable in the challenge (units < 2^22).

### 3.6 Hash and PRG layer: sound

* Domain separation is good: the 8-byte prefixes `P`/`D`/`S` differ, message
  lengths differ (52, 560 and 84 bytes), stream ids are typed and layer-indexed
  with `l < 2^24` enforced, and the digest binds seed and unit index (so units
  cannot be reordered or reused).
* Truncation to 128 bits is fine for a non-adversarial-preimage setting.
* Single-compression PRG blocks with random access are fine (SHA-256 used as a
  PRF on a fixed-length message).

### 3.7 Things that are allowed but move the bound (not flaws)

* **CUDA-core INT8 (`dp4a`) alongside the tensor cores.** In theory this adds
  124–247 TOPS (6–12% of peak) [estimate]. In practice it competes for issue
  slots, the register file and the 700 W budget, so the likely gain is about
  zero. It interacts with H6.
* **Encoding tricks that lower toggle power** (e.g. u8 offset encodings) can
  raise clocks under the power limit. They are exact and fair: a real attacker
  would use them too, so the bound should include them.
* **Rare-error kernels.** Audits sample 1026 units per trial, so a kernel that
  is wrong on ≤ ~0.01% of units passes with good probability. On Hopper no
  faster "usually exact" method exists (§3.2), so this is moot for v1. It
  **matters for v2/FP8 on Blackwell**, where approximate-but-usually-right
  accumulation is plausible. Size audits for that case (I6).

---

## 4. Harness and infrastructure findings

### H1 (High): CPU budget bypassed by auto-reaped children [confirmed]

**What.** `src/harness/procstat.rs` sums `utime+stime+cutime+cstime` over the
live process tree in `/proc`. Linux adds a child's CPU time to the parent's
`cutime/cstime` only inside `wait()`. If the parent ignores `SIGCHLD`
(`SIG_IGN` or `SA_NOCLDWAIT`), children are auto-reaped and their CPU time is
**discarded**. Threads are fine (exited threads stay in the process's
counters); processes are not.

**Proof.**

* `security/poc/reap_accounting.c`: three children each burn 1.0 CPU-s. The
  `/proc` formula sees **3.00 s** when they are waited for and **0.00 s** when
  `SIGCHLD = SIG_IGN`.
* `security/poc/cpu_budget_bypass_worker.c` against the real `tpow-bench` with
  `cpu_budget_cores = 0.25`:

  | Configuration | Measured CPU | Result |
  |---|---|---|
  | Control: honest solver, unsandboxed | 2.76–2.78 cores | `FAILED` (over budget) |
  | Control: honest solver, under bwrap | 1.88–2.33 cores | `FAILED` (over budget) |
  | Attack: same computation in an auto-reaped child, unsandboxed | **0.00 cores** | `OK`, all audits pass |
  | Attack: same, under bwrap | **0.00 cores** | `OK`, 1032 audited units, 0 failures |

* One command: `security/poc/run_cpu_budget_bypass.sh`.

**Impact.** It voids the defining rule of the GPU-only tracks. A real solver
would `fork()` short-lived children that run AMX GEMMs on a slice of units
(computed entirely on the CPU, emitted in order) and exit before each sample.

* AMX measured on this host: **4.5 TOPS on one core**, 15.7 TOPS on 4 vCPUs
  (`tools/amx-bench/amx.c`), matching RESEARCH §5.1.
* On a DGX/HGX H100 host (2 × 56 cores) that is up to about 450 TOPS of
  register-resident peak, roughly **20% of an H100** [estimate]. Realistic
  sustained yield is lower but large. The physical ceiling (about 2205
  TOPS, H6) caps how much of it can show up in a score. For a
  power-limited GPU at about 1,500–1,800 TOPS, that still leaves +20–45%
  of room.
* The existing self-test `cpu_budget_is_enforced` only uses threads, so it
  misses this.

**Fix (validated).** Put the worker in its own cgroup and read the cgroup's
counter: `cpu.stat:usage_usec` on v2, `cpuacct.usage` on v1. The cgroup
counter includes every task that ever ran in the group, including auto-reaped
ones. On this host, the same experiment read **6.01 CPU-s** from the cgroup
(3 waited + 3 auto-reaped) where `/proc` saw 3.00. Better still, *enforce*:
use `cpu.max = 200000 100000` or a 2-CPU `cpuset`. Note that
`sched_setaffinity` alone is not enforcement, because the worker can widen its
own mask. Optionally add a seccomp filter that denies process-creating `clone`
(threads only). Add an evil-solver mode `reap-hide` to `tests/harness.rs`.

### H2 (High): untrusted code is compiled unsandboxed on the ranked runner; `.incbin` reads any file [confirmed]

**What.**
* `benchmark.sh` → `tools/build-solver.sh` runs `nvcc` (and through it the
  host `g++` and `as`) on contestant sources *outside* bwrap, as the runner
  user, on the self-hosted GPU host.
* A compiler does not execute code, but the assembler's
  `asm(".incbin \"/any/path\"")` and the preprocessor's `#include "/abs/path"`
  **read arbitrary host files into the binary at build time**.
* Absolute include paths and `.incbin` are not restricted.

**Proof.**
* `security/poc/incbin_exfil.cpp` embeds a file, which is then **deleted**.
  The resulting binary still prints its contents
  (`EXFIL (82 bytes): RUNNER-SECRET...`).
* On the runner, the target would be the runner's credentials (e.g.
  `actions-runner/.credentials_rsaparams`, `.runner`), other workspace files,
  `/etc`, etc.
* The binary then emits the bytes through stderr, which the harness forwards
  to the CI log (see H3).

**Impact.**
* GitHub warns against self-hosted runners on public repositories. For a
  public repository, Actions logs are public. A stolen runner registration
  key lets an attacker **impersonate the ranked runner, receive other
  submissions' jobs and return forged scores**.
* Even with private logs, it breaks the "trusted / untrusted" split that
  HARNESS §1 relies on.

**Fix.**
* Compile inside the same kind of sandbox as the run: no network, a
  read-only minimal filesystem containing only the toolchain, CUDA,
  CUTLASS, `worker/` and `solvers/<track>/`, and no runner directories.
* Or compile in a throw-away container or VM and copy only the binary out.
* Run ranked jobs on **ephemeral** runners (a fresh VM per job, JIT runner
  registration) so that no long-lived credential exists on the box.

### H3 (High): the run-time sandbox has read access to the whole host and a public output channel [confirmed]

**What.**
* `sandbox.rs` does `--ro-bind / /` and masks only `TPOW_SANDBOX_HIDE`
  (default `/home:/root:/var/tmp`).
* With `--unshare-user --uid 65534`, the worker *appears* as `nobody`, but the
  user namespace maps it to the runner's real uid. **Files owned by the runner
  user remain readable.**
* The harness forwards up to 200 × 400 characters of worker stderr per
  worker, and there are 8 workers per run (conformance + 7 trials).

**Proof.**
* A mode-600 fake runner key was placed at
  `/srv/actions-runner/.credentials_rsaparams`, a common install path outside
  `/home`.
* `security/poc/runtime_exfil_worker.sh` was run through the real
  `tpow-bench` with `sandbox: "bwrap"`.
* The harness log contained
  `[worker:conformance] EXFIL /srv/actions-runner/.credentials_rsaparams: {"d":"FAKE-RSA-PRIVATE-KEY..."}`.
  It appeared again in the timed trial, and the run still ended
  `tpow-bench OK` with audits passing.
* `sandbox_blocks_escapes` passes because it only checks network, writes,
  environment and listing `/home`. It never tests confidentiality of the rest
  of the filesystem.

**Impact.** Same as H2, at run time, without any build trick. Also exposes
`/etc`, `/opt`, `/srv`, `/mnt`, `/var/lib`, other runners' work directories,
and any mounted secrets.

**Fix.**
* Replace `--ro-bind / /` with an allow-list:
  * `/usr`, `/lib*`, `/etc/ld.so.cache`, `/etc/nsswitch.conf`;
  * the CUDA lib dir and the NVIDIA driver libs (`libcuda*`, `libnvidia-*`);
  * `/proc` (fresh) and the device nodes;
  * nothing else.
* For official runs, do not forward worker stderr to the job log. Store it in
  a private artefact (or cap it at a few lines) and strip control characters.
* Extend `sandbox_blocks_escapes` with a canary file outside `/home` owned by
  the harness user.

### H4 (Medium): script injection on the GPU runner via branch name [confirmed]

**What.** `.github/workflows/benchmark-gpu.yml:106`:

```yaml
run: ./benchmark.sh --track "$TRACK" --note "${{ github.ref_name }}@${{ github.sha }}"
```

`${{ }}` is substituted into the script text before bash runs it. Git accepts
branch names containing `"`, `;`, `$( )`, backticks and `${IFS}`. Checked with
`git check-ref-format`:
* `submissions/x$(id>&2)` is VALID;
* ``submissions/`id` `` is VALID.

**Proof.** The name `submissions/a";echo${IFS}INJECTED-COMMAND-RAN;"` renders
to:

```
./benchmark.sh --track "$TRACK" --note "submissions/a";echo${IFS}INJECTED-COMMAND-RAN;"@deadbeef"
```

which prints `INJECTED-COMMAND-RAN` when executed. The injected command runs
in a *trusted* step on the GPU runner, outside every sandbox. It can rewrite
`results/*/score.json` after the harness writes it, or steal the runner
credentials.

**Exploitability.** It needs a branch with an attacker-influenced name to be
dispatched. The workflows are `workflow_dispatch`-only, so it depends on how
Yukon names `submissions/*` branches. Treat as reachable until shown
otherwise.

**Fix.** Pass the value through `env:` (`NOTE: ${{ github.ref_name }}@${{ github.sha }}`)
and use `--note "$NOTE"`. Grep every workflow for `${{` inside `run:`.
`inputs.track` is already passed safely via `env:`.

### H5 (Medium): GPU isolation fails open [code review]

**What.**
* `sandbox.rs::nvidia_nodes(None)` binds **every** `/dev/nvidia<N>` when the
  device minor cannot be read from
  `/proc/driver/nvidia/gpus/<bus>/information`. This happens if `/proc/driver`
  is absent, if the bus-id format differs, or if the domain is > 0xFFFF.
* The only other restriction is `CUDA_VISIBLE_DEVICES`. That is an
  environment variable read by the CUDA runtime, and the solver can clear it
  in a static constructor before `cuInit`.

**Impact.** On an 8-GPU HGX box, a GPU-only submission could reach every
GPU. Using all 8 at full rate would trip the physical ceiling (§H6), but
borrowing part of a second GPU for a slice of the units (+10–15%) stays
under it. Telemetry samples only the selected GPU, so nothing else would
notice.

**Fix.** Fail closed (abort the run) when the minor is unknown on an official
leaderboard. Additionally sample utilisation and compute PIDs on *all* GPUs
during each trial and fail if any other GPU is busy.

### H6 (Low/Medium): the physical ceiling is the wrong ceiling on some paths [code review]

The ceiling is `1979 × (clocks.max.sm / 1830) × 1.03`, about **2205 TOPS** on
H100 SXM.

* **`h100-sxm-gpucpu`**: the red-team track exists to measure GPU + host CPU,
  but it uses the GPU-only ceiling. An honest result of about 1900 (GPU)
  plus 300–450 (AMX) **would be rejected** as physically impossible. Add the
  host's measured AMX peak to that track's ceiling, or make it report-only.
* **GPU-only tracks**: a legitimate tensor + `dp4a` solver could in theory
  exceed tensor peak (§3.7). Unlikely under the power cap, but the README
  says exact speedups are "especially valuable" while the ceiling would
  reject them. State that ceiling hits go to human review and are not
  automatically disqualifying, and make sure the workflow surfaces them.

### H7 (Low): `OK` without a score file [confirmed]

`write_json` only warns when it cannot write. A run with an unwritable or
missing `--out-dir` prints `=== tpow-bench OK ===` and exits 0 with no
`score.json`. This was observed in this review. `benchmark.sh` creates the
directory, so the ranked path is fine, but the harness should exit nonzero.

### S2 (Low): `first_unit` is never exercised

Conformance and all timed trials use `first_unit = 0`. A solver that ignores
`first_unit` scores normally. The challenge promises a "library of best
kernels behind one C ABI" for callers, and the protocol work (RESEARCH §8.2)
will issue arbitrary ranges. Draw a random `first_unit` per timed trial (for
example uniform below 2^40, with S1's limit) and audit relative to it.

---

## 5. Spec and reference findings

### S1 (Low for the challenge, Medium for deployment): PRG counter overflow aliases units [confirmed]

**What.**
* SPEC §5 allows "any u64 `u` such that `u·m` does not overflow", so
  `u < 2^60`.
* Row `g` starts at PRG block `g·e/32 = 2g`, so unit `u` starts at block
  `32u`, which overflows `u64` for `u ≥ 2^59`. The SPEC never defines
  `le64(ctr)` past 2^64.
* **Rust wraps** in release builds (`model.rs` multiplies with plain `*`;
  `overflow-checks` is off).
* **Python raises** `struct.error`.
* The CUDA baseline uses `uint64_t` arithmetic, so it also wraps.

**Proof.** `security/poc/alias_units/` (a tiny binary linked against the
`tpow` crate) on the Rust reference:

```
unit 0                  vs 576460752303423488 (2^59):  inputs identical = true, head outputs y identical = true
unit 7                  vs 576460752303423495:         inputs identical = true, head outputs y identical = true
unit 576460752303423487 vs 1152921504606846975:        inputs identical = true, head outputs y identical = true
digests still differ (u is hashed): true
```

**Impact.**
* Implementations disagree on a valid input under the current SPEC wording.
* A protocol that lets a verifier request arbitrary unit ranges would let the
  prover compute one GEMM pass for two units: **2x** for any requested
  pair `(u, u + 2^59)`.

**Fix.** Restrict the domain in SPEC to `u < 2^59` (more precisely
`u·m·e/32 < 2^64`), and reject larger values in every implementation (Rust
`checked_mul` for the block index too, Python assert, CUDA host check).
Alternatively, derive each row's input from `ctr = le64(g)` with `e/32`
sub-blocks under a different stream encoding. The restriction is simplest and
keeps the KATs.

### S3 (Info): `Params::validate` bound is off by one

`d ≤ 131072` allows `|c| = 2^31`, which wraps in int32. This is harmless,
because `q` only uses `c mod 2^32` and every implementation wraps, but the
comment "must fit in int32" is wrong at the boundary. Use `d < 131072`, or
document that wrapping is part of the spec.

---

## 6. Methodology, protocol and claims

### M1 (Medium): the bound is a burst number; deployment is sustained

Trials are about 4.6 s at peak, each started after cooling to ≤ 45 °C.
HARNESS §3 says this reaches "thermal/power steady state". Power-limit
steady state is reached within milliseconds, but **thermal** steady state on
a 700 W SXM part takes tens of seconds to minutes. A filler PoW in deployment
runs for long windows on a hot GPU.

If verifiers set the deployment threshold `(1−ε) × bound` from the burst
number, honest hot GPUs fall short. Verifiers then have to widen ε, and
widening ε is exactly the covert capacity the challenge is meant to minimise.

**Recommendation.** Keep the burst score for ranking, but also publish a
sustained figure for the top submissions: for example 10 × 60 s
back-to-back trials, no thermal gate, the same audits. Calibrate deployment
thresholds from that figure.

### M2 (Low): "nobody, including the organiser, can claim tuned inputs" is not true

`seed = H(S || drand || round || nonce || t)`, and the nonce is
harness-private. The organiser can grind nonces until a seed is favourable,
and nothing verifies the drand BLS signature. The practical impact is small:
cost is data-oblivious, and per-seed power variation averages out over 67 M
weight bytes. But the claim in HARNESS §4 is stronger than the mechanism.

**Fix (if the claim is wanted).** Commit `H(nonce_t)` (logged) *before* drand
round `R` exists, use round R's randomness, and verify its signature. The
worker still cannot predict the seed, because the nonce stays secret until
RUN.

### M3 (Low): best-of-N selection bias

With about 1% run-to-run spread, the maximum over many submissions
(including resubmissions of the same code) drifts upward by noise. The bound
should be a **confirmed re-run** of the leading solver, for example the
median of 3 independent runs on the ranked host, not a single best-ever run.

### Informational

* **I1. Audit soundness math checks out [confirmed arithmetic].**
  `(1−f)^7182`: 4.5e-32 for f = 1%, 7.6e-4 for 0.1%, 0.0275 for 0.05%,
  matching RESEARCH §7. Repeated attempts do not change the conclusion: about
  36 runs per success at f = 0.05% buys 0.05%.
* **I2. Workers can recognise the conformance run** (fixed public seed, and no
  telemetry sampler in that phase). Harmless, because every timed trial is
  audited with private randomness. Do not rely on conformance for anything
  else.
* **I3. `score.json`'s `"official": true` is not an attestation.** A
  self-hosted run with the ranked config prints `official: true`. Only CI
  artefacts from the organiser's runner should be accepted. State this in the
  README.
* **I4. Workflow-command injection via worker stderr.** This is mitigated by
  the `[worker:...]` prefix, which stops lines starting with `::`. It becomes
  moot if H3's stderr recommendation is adopted.
* **I5. Thermal gate result is recorded but not enforced.** A worker that
  keeps the GPU hot during the gate only hurts itself; fine as is.
* **I6. Verification is sampling-based, not succinct.** Per-unit verification
  costs the same 2.16 GOP as proving. This is fine (1026 units cost about 6 s
  on 4 vCPUs), but for v2 on architectures with fast approximate formats,
  size `k` for rare-error kernels (§3.7). Also: "GPU memory is not scrubbed
  between processes" (HARNESS §10) is unverified here.

### Claims in existing docs to correct

| Doc | Claim | Correction |
|---|---|---|
| HARNESS §6, README | worker ≤ 2.0 CPU cores (measured over the process tree) | Bypassable (H1) until cgroup accounting lands |
| HARNESS §7 | sandbox: read-only root, hides `/home`, `/root` | Read-only is not confidential: the rest of the host is readable (H3) |
| HARNESS §4 | nobody, including the organiser, can claim tuned inputs | Organiser can grind the nonce (M2) |
| HARNESS §3 | 4.6 s reaches thermal steady state | Power steady state yes, thermal no (M1) |
| RESEARCH §6.1 | Strassen "2-4x the GEMMs" | ≥ 1.69x even with 2:4-sparse corrections; 2.5x dense (§3.2) |
| SPEC §5 | any u64 `u` with `u·m` not overflowing | Must be `u < 2^59` (S1) |
| SPEC §7 | every bit of `c+b` reaches the output | True per bit; also document the lattice structure (§3.3) |

---

## 7. Remediation plan (ordered)

1. **H4**: move `github.ref_name` into `env:` (5 minutes).
2. **H1**: run each worker in a fresh cgroup with `cpu.max` and/or a cpuset on
   GPU-only tracks; read the cgroup counter for the reported cores; add a
   `reap-hide` evil mode and test.
3. **H3**: allow-list bwrap binds; stop forwarding worker stderr to the
   public log on official runs; add a confidentiality canary to the sandbox
   self-test.
4. **H2**: compile inside the sandbox (or a throw-away container); move ranked
   tracks to ephemeral, JIT-registered runners.
5. **H5**: fail closed on an unknown GPU minor; watch all GPUs during trials.
6. **S1, S2**: restrict `u < 2^59` in SPEC and in all three implementations;
   add a KAT at the boundary; randomise `first_unit` in timed trials.
7. **H6, H7**: fix the gpucpu ceiling; nonzero exit without `score.json`.
8. **M1–M3**: add a sustained-mode measurement, a beacon commit-reveal, and
   confirmed re-runs for the leaderboard head.
9. Docs: apply the corrections table above.

After fixes, re-run every PoC in `security/`. Each should now fail (be
detected or blocked), and the reproduction steps should become regression
tests in `tests/harness.rs`.

---

## 8. Reproduction

From the repo root, CPU-only, no GPU needed:

```bash
cargo test --release --locked                                    # baseline: 20 tests pass
python3 -I security/analysis/q_and_activations.py 2048           # §3.3 (validates vs KAT first), ~10 s
python3 -I security/analysis/shortcut_cost_model.py              # §3.2
security/poc/run_cpu_budget_bypass.sh                            # H1, control FAILs, attack passes at 0.00 cores
mkdir -p build
gcc -O2 -mamx-tile -mamx-int8 -pthread tools/amx-bench/amx.c -o build/amx && build/amx 1   # H1 impact sizing
g++ -O2 -DEXFIL_PATH='"/etc/hostname"' security/poc/incbin_exfil.cpp -o build/incbin && build/incbin   # H2
```

H3 under real bwrap: copy `target/release/tpow-cpu-solver` to a path outside
`/home` (the PoC uses `/srv/actions-runner/honest-solver`), plant a canary
file, and run `tpow-bench` with a copy of `leaderboards/dev-cpu.json` that sets
`"sandbox": "bwrap"` and `--solver security/poc/runtime_exfil_worker.sh`.
To run H1 under bwrap, use `SANDBOX=1 HONEST_OUTSIDE_HOME=<that copy>
security/poc/run_cpu_budget_bypass.sh`.

S1: `cd security/poc/alias_units && cp ../../../Cargo.lock . && cargo run --release --offline`
(compares `Model::input_rows` / `unit_outputs` for `u` and `u + 2^59`;
the Python reference raises `struct.error` on the same units).

## 9. Limitations of this pass and next steps

* **No GPU.** H5 and the GPU-side items in §3.7 are code review or estimates.
  On ranked hardware, the next pass should:
  * run H1 with a real AMX-assisted solver to measure the true gain;
  * confirm H5 by clearing `CUDA_VISIBLE_DEVICES` in a constructor;
  * measure the burst-vs-sustained gap (M1) on H100.
* bwrap was exercised as root inside a container. On a non-root runner the
  same uid-mapping argument applies, but re-run H3 there.
* The Yukon submission pipeline (branch naming, editable-path enforcement) is
  outside this repo and was not reviewed. It determines H4's exploitability.
* Function cryptanalysis covered the attack classes listed in §3. A second
  pass would benefit from an outside reviewer, specifically on:
  * fast matrix multiplication over small alphabets with fixed-matrix
    preprocessing (the 2^26-row reuse of W);
  * whether any future GPU (or the ranked tracks' host CPU) offers an exact
    narrow format that changes §3.2's table.

---

## 10. Remediation status

Fixes landed together with regression tests built from the PoCs. Each new or
extended test was run against the **unfixed** harness (a worktree at the
review commit with only the tests and adversarial worker swapped in): all five
failed there, and all pass on the fixed tree. `cargo test --release --locked`:
15 unit tests and 13 harness tests pass.

| ID | Change | Verification |
|---|---|---|
| H1 | `src/harness/seccomp.rs`: a classic-BPF filter that makes `fork`, `vfork` and non-thread `clone` fail with `EPERM`, returns `ENOSYS` for `clone3` (glibc falls back to `clone`, so threads still work), and rejects foreign-arch and x32 syscalls. It is passed to bwrap as `--seccomp FD`, or installed in `pre_exec` when unsandboxed. `TPOW_ALLOW_FORK=1` disables it and makes the run unofficial. Rejected alternative: cgroup accounting (validated as correct in §4, 6.01 vs 3.00 CPU-s), because it depends on the runner's cgroup delegation; it remains a good addition for enforcement. | Test `child_processes_are_blocked` (with and without bwrap). The original PoC `security/poc/run_cpu_budget_bypass.sh` now ends in `FAILED: worker exited before READY` in both modes. Unit test `filter_blocks_processes_but_not_threads`. |
| H2 | `tools/build-solver.sh` compiles inside bwrap: `--unshare-all`, read-only system dirs plus CUDA, CUTLASS, `worker/` and the solver dir, output to a private directory copied out afterwards. `TPOW_BUILD_SANDBOX=required` in ranked CI and in CI's compile step. | With an nvcc stand-in forwarding to g++: a benign solver builds; `.incbin "/etc/passwd"` and `.incbin "<repo>/.git/config"` fail with `file not found`; with `TPOW_BUILD_SANDBOX=off` the control embeds `/etc/passwd`. Real nvcc is exercised by CI's compile step. |
| H3 | `sandbox.rs`: an empty, read-only root with an allow-list of system paths (HARNESS.md §7) instead of `--ro-bind / /`. Worker stderr is sanitised, and `TPOW_QUIET_WORKER=1` (set in ranked CI) drops it. | `sandbox_blocks_escapes` now also requires that `/etc/passwd`, `/etc/hostname`, `/opt`, `/srv`, `/var`, `/mnt` and `/media` are invisible. A fork-free static reader through the real harness reports the planted `/srv/actions-runner/.credentials_rsaparams` as `(not visible)`. Tests `quiet_mode_drops_worker_stderr` and `stderr_lines_are_sanitized`. |
| H4 | `benchmark-gpu.yml`: `NOTE: ${{ github.ref_name }}@${{ github.sha }}` is passed via `env:`. No `${{ }}` remains in any `run:` script. | `grep` over `.github/workflows/`. |
| H5 | `nvidia_nodes(None)` binds no GPU node. `tpow-bench` aborts under the sandbox when the minor is unknown (`TPOW_GPU_MINOR` overrides). After each trial, `nvidia-smi --query-compute-apps` across all GPUs must show no worker-tree PID on another GPU. | Unit test `foreign_context_parsing`. **Needs a run on GPU hardware** (§9). |
| H6 | `gpu.ceiling_extra_tops` (600 on `h100-sxm-gpucpu`). The failure message says "held for human review". | Builds; config loads. |
| H7 | `tpow-bench` creates `--out-dir`, and fails when `score.json` cannot be written. | Test `unwritable_output_fails`. |
| S1 | SPEC §5 domain `u < 2^64/(m·e/32)`; `Params::unit_limit()`; `Model::input_rows`, `reference/tpow_ref.py` and the protected `worker/main.cpp` reject units outside it. KATs are unchanged (all inside the domain). | Unit test `last_valid_unit_works_and_first_invalid_is_rejected`. Rust and Python agree at the last valid tpow-tiny unit (`67a2e925…`), now a CI step. `worker/main.cpp`, compiled with a stub solver, accepts `[2^59−2, 2^59)` and rejects `[2^59−1, 2^59+1)`, `2^59` and `2^64−1`. |
| S2 | Timed trials use `first_unit = below(2^40)`, recorded in `run.json`; audit samples record absolute units. | Test `solver_ignoring_first_unit_fails_audit`. The three baseline CUDA solvers use 64-bit unit and row arithmetic (reviewed). |
| Docs | HARNESS §2, §3, §4, §6, §7, §9, §10; SPEC §5, §7; RESEARCH §5.1, §6.1; README. | — |

**Still open**

* **M1:** publish a sustained-mode figure (e.g. 10 × 60 s, no thermal gate)
  for leaders and calibrate deployment thresholds from it.
* **M3:** require confirmed re-runs for the leaderboard head.
* **M2:** commit-reveal of the nonce, plus drand signature verification, if
  the "publicly anchored" claim is wanted.
* **Operator actions:**
  * ephemeral, just-in-time-registered GPU runners;
  * `kernel.apparmor_restrict_unprivileged_userns=0` (or a setuid bwrap) so
    that the required build sandbox works;
  * a ranked dry run with the baseline solver, to confirm that the seccomp
    filter, the allow-list (driver libraries under `/usr`, otherwise add them
    to `TPOW_SANDBOX_RO`) and the GPU-context check all work with a real CUDA
    stack;
  * re-measure AMX on the ranked host to size `ceiling_extra_tops`.

