# Security review artefacts

Supporting material for [`docs/SECURITY-REVIEW.md`](../docs/SECURITY-REVIEW.md).
Everything here is CPU-only and needs no GPU.

These are **attack proofs-of-concept against the harness as it was at the
review commit**. All of them are blocked by the fixes recorded in §10 of the
review, and each has a regression test in `tests/harness.rs`. They stay here
so the fixes can be re-checked: run them against the current tree and they
must fail.

| Path | Finding | What it shows |
|---|---|---|
| `analysis/q_and_activations.py` (+ `.out`) | §3.3 | Bit sensitivity, approximate-`c` uselessness and Fibonacci-lattice structure of `q`; full-width v1 activation statistics (pipeline validated bit-exactly against the KAT first) |
| `analysis/shortcut_cost_model.py` (+ `.out`) | §3.2 | Cost of Strassen with operand splitting (dense and 2:4-sparse corrections), format decompositions, supplements |
| `poc/reap_accounting.c` | H1 | Linux drops auto-reaped children's CPU time from `/proc` `cutime/cstime` |
| `poc/cpu_budget_bypass_worker.c` | H1 | Worker that hides all of its CPU work from the harness budget |
| `poc/run_cpu_budget_bypass.sh` | H1 | One command: control (honest, FAILS budget) vs attack (passes at 0.00 cores) against the real `tpow-bench` |
| `poc/incbin_exfil.cpp` | H2 | Compile-time embedding of an arbitrary host file into the solver binary |
| `poc/runtime_exfil_worker.sh` | H3 | Reads a runner-owned mode-600 file from inside the bwrap sandbox and leaks it via stderr |
| `poc/alias_units/` | S1 | Units `u` and `u + 2^59` have identical inputs and outputs in the Rust reference |

Run commands are in §8 of the review.
