#!/usr/bin/env python3
"""Cost model for exact algorithmic shortcuts against TPoW-v1 on Hopper (sm_90a).

    python3 -I security/analysis/shortcut_cost_model.py

Unit of cost: one dense INT8 tensor-core GEMM of the given block size at the
datasheet rate (1979 TOPS). The baseline for one 2x2 block level is 8 such GEMMs.
Hopper rates used: INT8 dense 1x, INT8 2:4-sparse 2x (A operand only),
FP8 dense 1x, BF16/FP16 0.5x, no INT4/FP4/binary tensor-core path.
Empirical quantities (densities, 2:4 violation rates) are measured below on
uniform int8 data, which is what TPoW weights and activations are (see
q_and_activations.py).
"""
import numpy as np

rng = np.random.default_rng(7)
N = 1 << 22
a = rng.integers(-128, 128, N)
b = rng.integers(-128, 128, N)


def split9(v):
    """v in [-256, 254] -> lo in [-128,127], hi in {-1,0,1}, v = lo + 256*hi."""
    hi = np.floor_divide(v + 128, 256)
    lo = v - 256 * hi
    assert lo.min() >= -128 and lo.max() <= 127
    return lo, hi


print("1. Operand sums leave int8 (Strassen / Winograd need A11+A22 etc.)")
for name, v in [("a+b", a + b), ("a-b", a - b)]:
    lo, hi = split9(v)
    dens = np.mean(hi != 0)
    g = (hi.reshape(-1, 4) != 0).sum(axis=1)
    viol = np.mean(g > 2)
    print(f"   {name}: range [{v.min()},{v.max()}], needs 9 bits; best int8 split v = lo + 256*hi")
    print(f"        hi in {{-1,0,1}}, density {dens:.3f}; groups of 4 violating 2:4 sparsity: {viol:.3f}")
    # Best possible 256-wide window (offset representation, u8/s8 mixing) still leaves:
    h = np.bincount(v + 256, minlength=511)
    best = max(h[i:i + 256].sum() for i in range(0, 256)) / N
    print(f"        best any-offset 256-value window covers {best:.3f} -> overflow density >= {1 - best:.3f}")
dens = np.mean(split9(a + b)[1] != 0)

print("\n2. One level of Strassen (7 block products instead of 8), A = activations, B = W^T")
print("   Products with a sum on one side: M2,M3,M4,M5 (4). On both sides: M1,M6,M7 (3).")
print("   B-side sums are free to precompute (W is fixed for 2^26 rows), but are still 9-bit.")
one_dense, two_dense = 2, 4
one_sparse, two_sparse = 1 + 0.5, 1 + 3 * 0.5          # hi-parts on 2:4 sparse cores, violations ignored
for label, o, t in [("dense split", one_dense, two_dense),
                    ("hi parts on 2:4 sparse tensor cores (optimistic, violations free)", one_sparse, two_sparse)]:
    tot = 4 * o + 3 * t
    print(f"   {label:68s}: {tot:5.1f} GEMM-equiv vs 8  -> {tot / 8:.2f}x the work")
print("   Lower bound argument: the 7 lo*lo products alone cost 7; Strassen can only win if the")
print(f"   13 correction products (4 one-sided + 3x3 two-sided) cost < 1 in total. Each has")
print(f"   operand density >= {dens:.2f} (best window above) and the fastest exact engine for it")
print("   is the 2:4 sparse INT8 core (>= 0.5 each), so corrections cost >= 6.5. Deeper")
print("   recursion widens operands further. Strassen-like bilinear schemes are NOT profitable.")
print("   (Doing the ternary corrections on CUDA cores instead: ~0.25*MNK scalar ops at")
print("   <= ~1/16 of tensor rate -> >= 4 GEMM-equivalents each. Worse.)")

print("\n3. Number-format decompositions")
rows = [
    ("FP8 e4m3: int8 not representable; 2 digits per operand -> 4 GEMMs @1x (3 w/ Karatsuba needs 5-bit sums: not e4m3-exact)", 4.0),
    ("FP16/BF16 (int8 exact, fp32 acc exact for |c|<2^24 but |c| can reach 2^26): 1 GEMM @0.5x", 2.0),
    ("INT4 / FP4 / binary: no Hopper wgmma path (4 or 64 GEMMs anyway)", float("inf")),
    ("2:4 sparse INT8: dense W = W1 + W2, each 2:4 -> 2 GEMMs @2x", 1.0),
    ("Winograd-1968 inner product (x+w pairs): operand depends on (row,col) -> not a GEMM; CUDA cores", float("inf")),
]
for r, c in rows:
    print(f"   {c:5.2f}x  {r}")

print("\n4. Supplements beyond the tensor cores (not shortcuts: more hardware)")
sms, clk = 132, 1.83e9
for lanes in (64, 128):
    t = sms * lanes * 4 * 2 * clk / 1e12
    print(f"   dp4a on CUDA cores, {lanes} lanes/SM/clk: {t:6.0f} TOPS theoretical = {100 * t / 1979:4.1f}% of tensor peak"
          " (shares issue slots, RF and the 700 W budget; realistic gain likely ~0)")
print("   Host CPU AMX (GPU-only tracks are budgeted at 2 cores; see finding H1 for the bypass):")
for cores, per in [(2, 4.0), (112, 4.0)]:
    print(f"     {cores:3d} cores x {per} TOPS/core (repo measurement, register-resident peak) = {cores * per:5.0f} TOPS"
          f" = {100 * cores * per / 1979:5.1f}% of H100 INT8 peak")
