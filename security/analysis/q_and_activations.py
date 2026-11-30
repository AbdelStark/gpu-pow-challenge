#!/usr/bin/env python3
"""Statistical analysis of the requantisation map q and of TPoW-v1 activations.

    python3 -I security/analysis/q_and_activations.py [rows] [seed-hex]

Part A: properties of q(c, b) = int8(((c + b) * K mod 2^32) >> 24) in isolation.
Part B: a full-width tpow-v1 forward pass on `rows` rows (default 2048 = 128 units),
        validated bit-exactly against tests/vectors/tpow-v1.json first, then
        per-layer statistics of accumulators and activations.

The GEMMs use float64 BLAS. This is exact: |c| <= 4096 * 2^14 = 2^26 << 2^53.
"""
import hashlib, json, os, struct, sys, time
import numpy as np

K = 0x9E3779B1
D, L, E, H, M = 4096, 4, 64, 32, 16
rng = np.random.default_rng(1)


def q(v_u32):
    return (((v_u32.astype(np.uint64) * K) & 0xFFFFFFFF) >> 24).astype(np.uint8).view(np.int8)


def bdist(a, b):
    """Circular distance between bytes."""
    d = (a.astype(np.int16) - b.astype(np.int16)) & 0xFF
    return np.minimum(d, 256 - d)


def part_a():
    print("=" * 78)
    print("PART A: the map q in isolation (v = c + b mod 2^32, 2^22 random v)")
    v = rng.integers(0, 2**32, size=1 << 22, dtype=np.uint64)
    base = q(v)
    print("\nA1. Single-bit sensitivity: P[q(v) != q(v xor 2^k)]  (ideal random byte: 0.996)")
    row = []
    for k in range(32):
        p = np.mean(base != q(v ^ (1 << k)))
        row.append(f"{k:2d}:{p:.3f}")
    for i in range(0, 32, 8):
        print("   " + "  ".join(row[i:i + 8]))
    print("   top byte of the additive delta K*2^k mod 2^32 per bit:",
          " ".join(f"{((K << k) & 0xFFFFFFFF) >> 24:02x}" for k in range(32)))

    print("\nA2. Additive structure: for small offsets D, how close is q(v+D) to q(v)?")
    print("    (mean circular byte distance; random pairs give ~64.0)")
    best = []
    for d in range(1, 1 << 16):
        t = ((K * d) & 0xFFFFFFFF)
        t = min(t, 2**32 - t)                     # |K*d mod 2^32| as signed
        best.append((t, d))
    best.sort()
    for t, d in best[:6]:
        vs = v[:1 << 20]
        dist = bdist(q(vs), q((vs + d) & 0xFFFFFFFF))
        print(f"    D={d:6d}  |K*D mod 2^32| = 2^{np.log2(t):5.2f}  mean dist {dist.mean():6.2f}  "
              f"P[equal] {np.mean(dist == 0):.3f}  P[dist<=1] {np.mean(dist <= 1):.3f}")
    print("    -> K = 2^32/phi is a Fibonacci-hash constant, so {D : K*D mod 2^32 small} is a")
    print("       2-D lattice (Fibonacci numbers 10946, 28657 and their combinations).")
    print("       q is 'locally invariant' along that lattice, but only for EXACT integer")
    print("       offsets on it; a generic error still yields a ~uniform byte. See A3, A4.")

    print("\nA3. Approximate accumulators are useless: P[q(c+err)=q(c)] for err ~ N(0, s^2)")
    for s in [0.5, 1, 4, 64, 4096]:
        err = np.rint(rng.normal(0, s, size=v.size)).astype(np.int64)
        v2 = ((v.astype(np.int64) + err) & 0xFFFFFFFF).astype(np.uint64)
        p_eq = np.mean(base == q(v2)); p_err0 = np.mean(err == 0)
        print(f"    sigma={s:6g}: P[same byte] = {p_eq:.4f}   (P[err==0] = {p_err0:.4f}, 1/256 = 0.0039)")


def part_a4():
    print("\nA4. Does the lattice give a shortcut?  With P = 50549, c = r + P*t and")
    print("    q(c,b) = top byte of (K(r+b) + t*(K*P mod 2^32)); |K*P mod 2^32| = 2^13.5, so for")
    print("    realistic |c| (std 3.5e5, |t| <~ 40) the t-term rarely reaches the top byte:")
    c = np.rint(rng.normal(0, 349500, size=1 << 22)).astype(np.int64)     # hidden-layer c
    b = rng.integers(0, 2**32, size=c.size, dtype=np.uint64)
    P = 50549
    r = c % P
    full = q(((c & 0xFFFFFFFF).astype(np.uint64) + b) & 0xFFFFFFFF)
    red = q((r.astype(np.uint64) + b) & 0xFFFFFFFF)
    print(f"    P[q(c,b) == q(c mod {P}, b)] = {np.mean(full == red):.4f}")
    print("    But r = c mod P is a function of the EXACT integer dot product: computing it")
    print("    costs the same int8 GEMM (operands stay 8-bit; only the accumulator would")
    print("    shrink, and accumulator width is not what limits tensor-core throughput).")
    print("    Conclusion: a real algebraic property of q, not an attack. It means q is NOT")
    print("    a random function of c (structured collisions), so do not rely on q for")
    print("    anything beyond 'needs exact c'.")


# ---------------------------------------------------------------- part B
def stream(seed, sid, first_block, nbytes):
    pre = b"tpow/v1P" + seed + struct.pack("<I", sid)
    nb = (nbytes + 31) // 32
    return b"".join(hashlib.sha256(pre + struct.pack("<Q", first_block + i)).digest() for i in range(nb))[:nbytes]


def shapes():
    return [(D, E)] + [(D, D)] * L + [(H, D)]


def generate(seed):
    layers = []
    for l, (o, i) in enumerate(shapes()):
        w = np.frombuffer(stream(seed, 0x57000000 | l, 0, o * i), dtype=np.int8).reshape(o, i)
        b = np.frombuffer(stream(seed, 0x42000000 | l, 0, o * 4), dtype="<u4").astype(np.uint64)
        layers.append((w.astype(np.float64), b))
    return layers


def forward(layers, x0, record=None):
    x = x0
    for l, (w, b) in enumerate(layers):
        c = (x.astype(np.float64) @ w.T).astype(np.int64)          # exact
        v = ((c & 0xFFFFFFFF).astype(np.uint64) + b[None, :]) & 0xFFFFFFFF
        xn = q(v)
        if record is not None:
            record.append((c, xn))
        x = xn
    return x


def digest(seed, u, y):
    return hashlib.sha256(b"tpow/v1D" + seed + struct.pack("<Q", u) + y.tobytes()).digest()[:16]


def chi2_uniform(x):
    h = np.bincount(x.astype(np.uint8).ravel(), minlength=256)
    e = x.size / 256
    return ((h - e) ** 2 / e).sum()


def part_b(rows, seed):
    print("\n" + "=" * 78)
    here = os.path.dirname(os.path.abspath(__file__))
    vec = json.load(open(os.path.join(here, "../../tests/vectors/tpow-v1.json")))
    kseed = bytes.fromhex(vec["seed"])
    t = time.time()
    kl = generate(kseed)
    units = [d["unit"] for d in vec["digests"]][:4]
    x0 = np.concatenate([np.frombuffer(stream(kseed, 0x58000000, u * M * E // 32, M * E), np.int8).reshape(M, E) for u in units])
    y = forward(kl, x0)
    ok = all(digest(kseed, u, y[i * M:(i + 1) * M]).hex() == vec["digests"][i]["digest"] for i, u in enumerate(units))
    print(f"PART B: validation of this float64-BLAS pipeline against tests/vectors/tpow-v1.json "
          f"units {units}: {'BIT-EXACT' if ok else 'MISMATCH'} ({time.time() - t:.1f}s)")
    assert ok
    del kl

    print(f"\nForward pass on {rows} rows ({rows // M} units) of tpow-v1, seed {seed.hex()[:16]}...")
    layers = generate(seed)
    x0 = np.frombuffer(stream(seed, 0x58000000, 0, rows * E), np.int8).reshape(rows, E)
    rec = []
    forward(layers, x0, rec)
    n = rows
    print("\n  crit. values: chi2(255) 99.9% = 330.5 ; chi2(4095) 99.9% = 4415 ; |corr| noise ~ 1/sqrt(N)")
    print("  layer   |c| std     max|c| (bits)  act chi2(255)  zero%   mean    col-mean chi2  "
          "max|corr| cols  lag1 row corr  corr(x',c)")
    for l, (c, xn) in enumerate(rec):
        xs = xn.astype(np.float64)
        # per-column mean test: each column mean ~ N(-0.5, var/n), var of uniform int8 = (256^2-1)/12
        var = (256 ** 2 - 1) / 12
        colm = xs.mean(axis=0)
        col_chi2 = (((colm + 0.5) ** 2) / (var / n)).sum()
        k = min(256, xs.shape[1])
        cc = np.corrcoef(xs[:, :k].T); np.fill_diagonal(cc, 0)
        lag = np.mean([np.corrcoef(xs[r], xs[r + 1])[0, 1] for r in range(min(n - 1, 512))])
        cxc = np.corrcoef(xs.ravel()[:1 << 20], c.ravel()[:1 << 20].astype(np.float64))[0, 1]
        print(f"  {l}  {c.std():12.0f} {np.abs(c).max():10d} ({np.log2(np.abs(c).max()):4.1f})"
              f"  {chi2_uniform(xn):12.1f}  {100 * np.mean(xn == 0):5.3f}  {xs.mean():6.3f}"
              f"  {col_chi2:10.1f}/{xs.shape[1]:<5d}  {np.abs(cc).max():.4f} (N={n})  {lag:+.4f}"
              f"      {cxc:+.4f}")
    x5 = rec[-2][1].astype(np.uint8)
    bits = np.unpackbits(x5.reshape(-1, 1), axis=1).mean(axis=0)
    print("\n  bit balance of last hidden activations (MSB..LSB):", " ".join(f"{b:.4f}" for b in bits))
    y = rec[-1][1].astype(np.float64)
    xin = x0.astype(np.float64)
    cross = np.abs(np.corrcoef(np.hstack([xin, y]).T)[:E, E:]).max()
    print(f"  max |corr| between any input byte and any head output byte: {cross:.4f} "
          f"(noise for {E * H} pairs at N={n}: ~{4 / np.sqrt(n):.3f})")


if __name__ == "__main__":
    rows = int(sys.argv[1]) if len(sys.argv) > 1 else 2048
    seed = bytes.fromhex(sys.argv[2]) if len(sys.argv) > 2 else hashlib.sha256(b"security-review").digest()
    part_a()
    part_a4()
    part_b(rows, seed)
