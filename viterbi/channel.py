"""BPSK over AWGN, with Eb/N0 defined per *information* bit."""
from __future__ import annotations

import numpy as np


def bpsk(bits) -> np.ndarray:
    """Map bit 0 -> +1, bit 1 -> -1 (unit symbol energy Es = 1)."""
    return 1.0 - 2.0 * np.asarray(bits, dtype=np.float64)


def noise_sigma(ebn0_db: float, rate: float) -> float:
    """Per-dimension noise std for unit-energy BPSK symbols.

    Es = rate * Eb, so N0/2 = Es / (2 * rate * Eb/N0). Rate 1 gives uncoded
    BPSK; rate 1/2 charges the code for its redundancy. This single function
    is used for both, so coded and uncoded curves share one Eb/N0 axis.
    """
    ebn0 = 10.0 ** (ebn0_db / 10.0)
    return float(np.sqrt(1.0 / (2.0 * rate * ebn0)))


def awgn(symbols, ebn0_db: float, rate: float, rng: np.random.Generator) -> np.ndarray:
    s = np.asarray(symbols, dtype=np.float64)
    return s + noise_sigma(ebn0_db, rate) * rng.standard_normal(s.shape)


def hard_slice(y) -> np.ndarray:
    return (np.asarray(y) < 0).astype(np.int8)


def bsc(bits, p: float, rng: np.random.Generator) -> np.ndarray:
    """Binary symmetric channel with crossover probability p."""
    b = np.asarray(bits, dtype=np.int8)
    return b ^ (rng.random(b.shape) < p).astype(np.int8)
