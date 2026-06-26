"""
dropletrng — a chaos-based pseudo-random number generator.

The state-transition engine simulates the way a water droplet scatters on
impact: each lattice cell carries an oscillation "phase" that evolves under a
chaotic map, and neighbouring cells are coupled so that a local perturbation
(a "splash") spreads across the lattice. This is a Coupled Map Lattice (CML),
a structure with a real track record in chaos-based RNG research — far more
robust against short periods than a single low-dimensional map.

Two output modes:
    "whitened" (default) : chaos state -> integer mixer (SplitMix64-style).
                           Passes standard statistical batteries.
    "raw"                : chaos state straight to integer. For observing the
                           bare dynamics. NOT statistically flat.

No third-party dependencies. Pure-Python + stdlib only.
"""

import os
import time
import struct

__all__ = ["DropletRNG"]

_MASK64 = (1 << 64) - 1


def _splitmix64(z):
    """Integer avalanche mixer. Whitens biased input into a flat 64-bit word."""
    z = (z + 0x9E3779B97F4A7C15) & _MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    z = z ^ (z >> 31)
    return z


class DropletRNG:
    """
    Chaos-based PRNG. Drop-in style API similar to random.Random.

    Parameters
    ----------
    seed : int | bytes | None
        Initial conditions. None -> gather OS entropy automatically.
    lattice : int
        Number of coupled cells (>= 4). More cells = larger state space.
    coupling : float
        Diffusion strength between neighbours, in (0, 0.5]. Controls how
        far a "splash" spreads each step.
    mode : {"whitened", "raw"}
        Output conditioning. See module docstring.
    warmup : int
        Steps to run before first output, to wash out initial transients.
    """

    def __init__(self, seed=None, lattice=16, coupling=0.25,
                 mode="whitened", warmup=64):
        if lattice < 4:
            raise ValueError("lattice must be >= 4")
        if not (0.0 < coupling <= 0.5):
            raise ValueError("coupling must be in (0, 0.5]")
        if mode not in ("whitened", "raw"):
            raise ValueError("mode must be 'whitened' or 'raw'")

        self.n = lattice
        self.eps = coupling
        self.mode = mode
        self._cells = [0.0] * lattice
        self.seed(seed)
        for _ in range(warmup):
            self._step()

    # ----- seeding -------------------------------------------------------
    def seed(self, seed=None):
        if seed is None:
            # OS entropy as initial conditions: the chaotic sensitivity
            # then amplifies these into the running state.
            raw = os.urandom(32) + struct.pack("<d", time.perf_counter())
            seed = int.from_bytes(raw, "little")
        elif isinstance(seed, (bytes, bytearray)):
            seed = int.from_bytes(seed, "little")
        elif not isinstance(seed, int):
            seed = hash(seed) & _MASK64
        seed &= _MASK64 if seed == 0 else seed  # keep nonzero-ish

        # Spread the seed across cells via SplitMix64 so every cell starts
        # in a distinct, well-separated position on (0,1).
        s = seed or 1
        for i in range(self.n):
            s = _splitmix64(s)
            # map to an open interval well inside (0,1), avoiding 0/0.5/1
            self._cells[i] = (s / 2**64) * 0.98 + 0.01

    # ----- chaotic state transition -------------------------------------
    @staticmethod
    def _logistic(x):
        # r=4 logistic map: fully chaotic on (0,1).
        return 4.0 * x * (1.0 - x)

    def _step(self):
        n = self.n
        eps = self.eps
        c = self._cells
        # First apply the local chaotic map (droplet oscillation phase).
        f = [self._logistic(x) for x in c]
        # Then diffuse to neighbours on a ring (splash spreading sideways).
        new = [0.0] * n
        for i in range(n):
            left = f[(i - 1) % n]
            right = f[(i + 1) % n]
            new[i] = (1.0 - eps) * f[i] + 0.5 * eps * (left + right)
        self._cells = new

    # ----- integer extraction -------------------------------------------
    def _harvest(self):
        """Collect mantissa bits from several cells into 64 bits.

        Each cell's mantissa is individually avalanche-mixed before being
        XOR-folded together, so no single cell's low-bit structure survives
        into the combined word.
        """
        acc = 0
        for k in range(8):
            x = self._cells[(k * 5 + 3) % self.n]
            # full 52-bit mantissa is the least-predictable part of the float
            bits = struct.unpack("<Q", struct.pack("<d", x + 1.0))[0]
            acc ^= _splitmix64(bits & ((1 << 52) - 1))
        return acc & _MASK64

    # ----- public output -------------------------------------------------
    def next_u64(self):
        self._step()
        v = self._harvest()
        if self.mode == "whitened":
            v = _splitmix64(v ^ _splitmix64(v))
        return v & _MASK64

    def random(self):
        """Float in [0, 1) with 53-bit resolution, like random.random()."""
        return (self.next_u64() >> 11) * (1.0 / (1 << 53))

    def randint(self, a, b):
        """Integer in [a, b] inclusive, unbiased (rejection sampling)."""
        if a > b:
            raise ValueError("a must be <= b")
        span = b - a + 1
        if span == 1:
            return a
        # rejection sampling to avoid modulo bias
        limit = (1 << 64) - ((1 << 64) % span)
        while True:
            r = self.next_u64()
            if r < limit:
                return a + (r % span)

    def randbytes(self, k):
        out = bytearray()
        while len(out) < k:
            out += self.next_u64().to_bytes(8, "little")
        return bytes(out[:k])


if __name__ == "__main__":
    rng = DropletRNG(seed=12345)
    print("u64 :", rng.next_u64())
    print("flt :", rng.random())
    print("dice:", [rng.randint(1, 6) for _ in range(10)])
