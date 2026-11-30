"""Monte-Carlo bit-error-rate simulation.

BER is counted over information bits only; the 6 tail bits are transmitted
(and cost energy through the rate-1/2 Eb/N0 scaling of the data bits) but are
not counted as errors. With 1000-bit frames the tail overhead is 0.6 %
(0.026 dB), which is not charged in the Eb/N0 axis.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import channel
from .codec import RATE, decode_hard, decode_soft, encode


@dataclass
class BerPoint:
    ebn0_db: float
    bits: int
    errors: int

    @property
    def ber(self) -> float:
        return self.errors / self.bits if self.bits else float("nan")


def simulate(mode: str, ebn0_db: float, rng: np.random.Generator,
             frame_len: int = 1000, frames_per_batch: int = 100,
             max_bits: int = 1_000_000, min_errors: int = 200) -> BerPoint:
    """mode is 'uncoded', 'hard' or 'soft'."""
    if mode not in ("uncoded", "hard", "soft"):
        raise ValueError(mode)
    bits_done = 0
    errors = 0
    while bits_done < max_bits and errors < min_errors:
        u = rng.integers(0, 2, size=(frames_per_batch, frame_len), dtype=np.int8)
        if mode == "uncoded":
            y = channel.awgn(channel.bpsk(u), ebn0_db, 1.0, rng)
            uhat = channel.hard_slice(y)
        else:
            c = np.stack([encode(row) for row in u])
            y = channel.awgn(channel.bpsk(c), ebn0_db, RATE, rng)
            if mode == "hard":
                uhat = decode_hard(channel.hard_slice(y))
            else:
                uhat = decode_soft(y)
        errors += int(np.count_nonzero(uhat != u))
        bits_done += u.size
    return BerPoint(float(ebn0_db), bits_done, errors)
