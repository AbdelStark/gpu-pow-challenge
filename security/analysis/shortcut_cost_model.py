#!/usr/bin/env python3
"""Cost model for exact algorithmic shortcuts against TPoW-v1 on Hopper (sm_90a)
and cross-architecture exact emulation analysis (Hopper, Blackwell B200, B300).

    python3 -I security/analysis/shortcut_cost_model.py

Unit of cost in sections 1-3: one dense INT8 tensor-core GEMM of the given block
size at the Hopper datasheet rate (1,979 TOPS). The baseline for one 2x2 block
level is 8 such GEMMs. Hopper rates used: INT8 dense 1x, INT8 2:4-sparse 2x
(A operand only), FP8 dense 1x, BF16/FP16 0.5x, no INT4/FP4/binary wgmma path.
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


def e4m3_values():
    """Exact set of finite OCP FP8 E4M3FN values."""
    vals = set()
    for s in (0, 1):
        for exp in range(16):
            for mant in range(8):
                if exp == 15 and mant == 7:
                    continue  # NaN
                v = (mant / 8.0) * (2.0 ** -6) if exp == 0 else (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
                vals.add(-v if s else v)
    return vals


def e2m1_scaled2_ints():
    """Exact set of NVFP4 (E2M1) values multiplied by 2 (integers in [-12, 12])."""
    vals = set()
    for s in (0, 1):
        for exp in range(4):
            for mant in range(2):
                v = (mant / 2.0) if exp == 0 else (1.0 + mant / 2.0) * (2.0 ** (exp - 1))
                vals.add(int(round(-2 * v if s else 2 * v)))
    return sorted(vals)


def verify_fp8_karatsuba():
    """Exhaustively verify balanced base-16 Karatsuba over all 65,536 int8 x int8 pairs."""
    e4m3 = e4m3_values()
    x = np.arange(-128, 128, dtype=np.int64)
    hi = np.floor_divide(x + 8, 16)
    lo = x - 16 * hi
    mid = hi + lo
    assert all(float(v) in e4m3 for v in hi)
    assert all(float(v) in e4m3 for v in lo)
    assert all(float(v) in e4m3 for v in mid)
    A, B = np.meshgrid(x, x)
    ha = np.floor_divide(A + 8, 16)
    la = A - 16 * ha
    hb = np.floor_divide(B + 8, 16)
    lb = B - 16 * hb
    p1 = ha * hb
    p2 = la * lb
    p3 = (ha + la) * (hb + lb)
    assert np.array_equal(256 * p1 + 16 * (p3 - p1 - p2) + p2, A * B)
    return int(hi.min()), int(hi.max()), int(lo.min()), int(lo.max()), int(mid.min()), int(mid.max()), int(np.abs(p3).max())


def check_nvfp4_decompositions():
    """Check exact E2M1*2 decompositions for [-16, 15] (2 digits) and [-128, 127] (3 digits)."""
    s = set(e2m1_scaled2_ints())
    target_v2 = list(range(-16, 16))
    bases_karatsuba = []
    bases_naive = []
    for base in range(2, 17):
        if all(any((x - hi * base) in s for hi in s) for x in target_v2):
            bases_naive.append(base)
        if all(any(((x - hi * base) in s and (hi + (x - hi * base)) in s) for hi in s) for x in target_v2):
            bases_karatsuba.append(base)
    # Verify mixed-radix 3-digit Karatsuba (d0 + 11*d1 + 39*d2) covers all 256 int8 values
    valid_triples = [
        (d0, d1, d2)
        for d0 in s for d1 in s for d2 in s
        if (d0 + d1) in s and (d0 + d2) in s and (d1 + d2) in s
    ]
    covered_11_39 = {d0 + 11 * d1 + 39 * d2 for d0, d1, d2 in valid_triples}
    assert all(x in covered_11_39 for x in range(-128, 128))
    return sorted(s), bases_naive, bases_karatsuba


print("1. Operand sums leave int8 (Strassen / Winograd need A11+A22 etc.)")
for name, v in [("a+b", a + b), ("a-b", a - b)]:
    lo, hi = split9(v)
    dens = np.mean(hi != 0)
    g = (hi.reshape(-1, 4) != 0).sum(axis=1)
    viol = np.mean(g > 2)
    print(f"   {name}: range [{v.min()},{v.max()}], needs 9 bits; best int8 split v = lo + 256*hi")
    print(f"        hi in {{-1,0,1}}, density {dens:.3f} (exact 1/4 = 0.250); 2:4 violations: {viol:.3f} (exact 13/256 = 0.051)")
    h = np.bincount(v + 256, minlength=511)
    best = max(h[i:i + 256].sum() for i in range(0, 256)) / N
    print(f"        best any-offset 256-value window covers {best:.3f} -> overflow density >= {1 - best:.3f}")
dens = np.mean(split9(a + b)[1] != 0)

print("\n2. One level of Strassen (7 block products instead of 8), A = activations, B = W^T")
print("   Products with a sum on one side: M2,M3,M4,M5 (4). On both sides: M1,M6,M7 (3).")
print("   B-side sums are free to precompute (W is fixed for 2^26 rows), but are still 9-bit.")
one_dense, two_dense = 2, 4
one_sparse, two_sparse = 1 + 0.5, 1 + 3 * 0.5
for label, o, t in [("dense split", one_dense, two_dense),
                    ("hi parts on 2:4 sparse tensor cores (optimistic, violations free)", one_sparse, two_sparse)]:
    tot = 4 * o + 3 * t
    print(f"   {label:68s}: {tot:5.1f} GEMM-equiv vs 8  -> {tot / 8:.2f}x the work")
print("   Lower bound argument: any rank-r bilinear algorithm over Z for 2x2 blocks saves at")
print("   most 1 - r/8, and keeping either side unsummed forces rank 8 (no saving). The 7")
print("   lo*lo products alone cost 7; the 13 correction products each have density >= 0.25")
print("   and cost >= 0.5 on 2:4 sparse INT8 cores (>= 6.5 total). Deeper recursion widens")
print("   operands further. Scalar ternary corrections on CUDA cores (~0.25*MNK ops at")
print("   <= 1/16 tensor rate) cost >= 4 GEMM-equivalents each. Strassen is not profitable.")

hi_lo_bounds = verify_fp8_karatsuba()
crt_6 = 13 * 17 * 19 * 23 * 29 * 31
crt_7 = 11 * crt_6
print("\n3. Number-format decompositions and algorithmic methods on Hopper (sm_90a)")
print(f"   FP8 E4M3 balanced base-16 Karatsuba verified EXACT on all 65,536 int8xint8 pairs:")
print(f"     hi in [{hi_lo_bounds[0]},{hi_lo_bounds[1]}], lo in [{hi_lo_bounds[2]},{hi_lo_bounds[3]}], "
      f"hi+lo in [{hi_lo_bounds[4]},{hi_lo_bounds[5]}] (all exact in E4M3; max |mid prod| = {hi_lo_bounds[6]})")
rows = [
    ("FP8 E4M3 balanced base-16 Karatsuba: 3 GEMMs @1x (plus Hopper ~14-bit FP8 acc forces K-chunk <= 32-64)", 3.0),
    ("FP8 E4M3 naive 2-digit split (lo + 16*hi): 4 GEMMs @1x", 4.0),
    (f"FP8 E4M3 CRT/RNS (primes <= 31 in [-15,15]): 6 primes ({crt_6:,} > 2^26) or 7 ({crt_7:,} > 2^27) @1x", 6.0),
    ("FP16/BF16 (int8 exact; exact FP32 acc needs 4 K-chunks of 1024 so |c_chunk| <= 2^24): 1 GEMM @0.5x", 2.0),
    ("INT4 / FP4 / binary: no Hopper wgmma path (INT4 needs >=3-4 GEMMs; binary needs 64)", float("inf")),
    ("2:4 sparse INT8: dense W = W1 + W2, each 2:4 -> 2 GEMMs @2x", 1.0),
    ("Winograd-1968 inner product (x+w pairs): operand depends on (row,col) -> not a GEMM; CUDA cores", float("inf")),
    ("Four-Russians / fixed-W table (t=2 -> 65,536 entries/pair): HBM random gather << 591 ops/B ridge", float("inf")),
]
for desc, cost in rows:
    print(f"   {cost:5.2f}x  {desc}")

e2m1_s, v2_naive, v2_kara = check_nvfp4_decompositions()
print("\n4. Cross-architecture exact emulation (effective peak TOPS for tpow-v1, datasheet peaks)")
print("   Architecture         Native INT8   BF16 K-split   FP8 Karatsuba(3x)   NVFP4(>=6x)   Best exact path")
arch_rows = [
    ("H100/H200 (sm_90a)", 1979, 989, 1979 / 3, 0, "Native INT8 (1,979 TOPS)"),
    ("B200 (sm_100a)", 4500, 2250, 4500 / 3, 9000 / 6, "Native INT8 (~4,500 TOPS)"),
    ("B300 (sm_103a)", 170, 2500, 5000 / 3, 15000 / 6, "BF16/NVFP4 (~2,500 TOPS) -- DO NOT rank v1"),
]
for name, i8, bf16, fp8k, fp4, best in arch_rows:
    fp4_s = f"{fp4:10.0f}" if fp4 > 0 else "       n/a"
    print(f"   {name:20s} {i8:11.0f}   {bf16:12.0f}   {fp8k:17.0f}   {fp4_s}    {best}")

print("\n   NVFP4 (E2M1) check for future tpow-v2 design on Blackwell Ultra (B300, ~15 PFLOPS FP4 vs ~5 PFLOPS FP8):")
print(f"     E2M1 * 2 integers ({len(e2m1_s)} values): {e2m1_s}")
print(f"     Full int8 (256 values) with 2 E2M1 digits: max {len(e2m1_s)**2} < 256 -> IMPOSSIBLE (needs >= 3 digits)")
print("     Full int8 with 3 E2M1 digits: uniform-radix Karatsuba fails, but mixed-radix (d0 + 11*d1 + 39*d2)")
print("       covers all 256 int8 values in 6 NVFP4 GEMMs (verified above -> 1.5 POPS on B200, 2.5 POPS on B300)")
print(f"     Naive tpow-v2-fp8 alphabet [-16, 15]:")
print(f"       2-digit E2M1*2 naive (4 GEMMs) bases    : {v2_naive}")
print(f"       2-digit E2M1*2 Karatsuba (3 GEMMs) bases: {v2_kara}")
print("       -> 3 NVFP4 GEMMs @ 15 PFLOPS = 5.0 POPS, tying native B300 FP8! A B300 v2 must")
print("          target NVFP4 natively or pick an E4M3 integer alphabet that breaks 2-digit E2M1.")

print("\n5. Supplements beyond the tensor cores (not shortcuts: additional hardware)")
sms, clk = 132, 1.83e9
for lanes in (64, 128):
    t = sms * lanes * 4 * 2 * clk / 1e12
    print(f"   dp4a on CUDA cores, {lanes} lanes/SM/clk: {t:6.0f} TOPS theoretical = {100 * t / 1979:4.1f}% of tensor peak"
          " (shares issue slots, RF and the 700 W budget; realistic gain likely ~0)")
print("   Host CPU AMX (GPU-only tracks are budgeted at 2 cores; see finding H1 for the bypass):")
for cores, per in [(2, 4.0), (112, 4.0)]:
    print(f"     {cores:3d} cores x {per} TOPS/core (repo measurement, register-resident peak) = {cores * per:5.0f} TOPS"
          f" = {100 * cores * per / 1979:5.1f}% of H100 INT8 peak")
