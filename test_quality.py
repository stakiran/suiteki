"""Lightweight but strict randomness test battery, run on raw vs whitened."""
import math
import zlib
from dropletrng import DropletRNG


def bits_from_u64(stream, nwords):
    bits = []
    for _ in range(nwords):
        v = stream.next_u64()
        for i in range(64):
            bits.append((v >> i) & 1)
    return bits


def monobit(bits):
    """NIST-style monobit. Returns p-value; >0.01 = pass."""
    s = sum(1 if b else -1 for b in bits)
    sobs = abs(s) / math.sqrt(len(bits))
    return math.erfc(sobs / math.sqrt(2))


def runs_test(bits):
    """NIST runs test. p>0.01 = pass."""
    n = len(bits)
    pi = sum(bits) / n
    if abs(pi - 0.5) >= 2 / math.sqrt(n):
        return 0.0
    vobs = 1 + sum(1 for i in range(n - 1) if bits[i] != bits[i + 1])
    num = abs(vobs - 2 * n * pi * (1 - pi))
    den = 2 * math.sqrt(2 * n) * pi * (1 - pi)
    return math.erfc(num / den)


def byte_chisq(stream, nbytes):
    """Chi-square uniformity over byte values. p>0.01 = pass."""
    counts = [0] * 256
    data = stream.randbytes(nbytes)
    for b in data:
        counts[b] += 1
    exp = nbytes / 256
    chi = sum((c - exp) ** 2 / exp for c in counts)
    # df=255; use Wilson-Hilferty approx for p-value
    df = 255
    z = ((chi / df) ** (1/3) - (1 - 2/(9*df))) / math.sqrt(2/(9*df))
    p = 0.5 * math.erfc(z / math.sqrt(2))
    return chi, p


def autocorr(stream, nwords, lag=1):
    """Lag-1 autocorrelation of float stream. |r| near 0 = good."""
    xs = [stream.random() for _ in range(nwords)]
    mean = sum(xs) / len(xs)
    num = sum((xs[i]-mean)*(xs[i+lag]-mean) for i in range(len(xs)-lag))
    den = sum((x-mean)**2 for x in xs)
    return num / den if den else 0.0


def compression_ratio(stream, nbytes):
    """True random ~incompressible (ratio ~1.0). <0.99 = structure leaking."""
    data = stream.randbytes(nbytes)
    comp = zlib.compress(data, 9)
    return len(comp) / len(data)


def run_suite(label, mode):
    print(f"\n{'='*52}\n  {label}  (mode={mode})\n{'='*52}")
    rng = DropletRNG(seed=0xC0FFEE, mode=mode)
    bits = bits_from_u64(rng, 4000)  # 256k bits

    p_mono = monobit(bits)
    p_runs = runs_test(bits)
    chi, p_chi = byte_chisq(DropletRNG(seed=1, mode=mode), 200_000)
    r1 = autocorr(DropletRNG(seed=2, mode=mode), 50_000, lag=1)
    cr = compression_ratio(DropletRNG(seed=3, mode=mode), 100_000)

    def verdict(ok): return "PASS" if ok else "FAIL"

    print(f"Monobit (bit balance)     p={p_mono:.4f}   {verdict(p_mono>0.01)}")
    print(f"Runs test                 p={p_runs:.4f}   {verdict(p_runs>0.01)}")
    print(f"Byte chi-square           p={p_chi:.4f}   {verdict(p_chi>0.01)}  (chi={chi:.1f}, df=255)")
    print(f"Lag-1 autocorrelation     r={r1:+.4f}   {verdict(abs(r1)<0.02)}")
    print(f"Compression ratio         {cr:.4f}     {verdict(cr>0.99)}")


if __name__ == "__main__":
    run_suite("RAW CHAOS (no whitening)", "raw")
    run_suite("WHITENED (default)", "whitened")
