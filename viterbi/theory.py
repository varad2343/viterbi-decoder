"""Analytical references: uncoded BPSK, code distance spectrum, union bounds."""
from __future__ import annotations

from math import comb

import numpy as np
from scipy.special import erfc

from .codec import MEMORY, N_STATES, NEXT, OUT, RATE


def qfunc(x):
    return 0.5 * erfc(np.asarray(x, dtype=np.float64) / np.sqrt(2.0))


def ber_uncoded_bpsk(ebn0_db):
    ebn0 = 10.0 ** (np.asarray(ebn0_db, dtype=np.float64) / 10.0)
    return qfunc(np.sqrt(2.0 * ebn0))


def distance_spectrum(d_max: int = 20):
    """Enumerate error events of the code from its own trellis.

    Returns {d: (A_d, B_d)} where A_d counts error events of output weight d
    (paths leaving state 0 and first re-merging into it) and B_d is the total
    information weight of those events. Computed by dynamic programming over
    (state, output weight), pruning weight > d_max; terminates because the
    code is non-catastrophic (every non-zero cycle has positive weight).
    """
    # n[s, w] number of partial paths, b[s, w] summed input weight
    n = np.zeros((N_STATES, d_max + 1), dtype=object)
    b = np.zeros((N_STATES, d_max + 1), dtype=object)
    w0 = int(OUT[0, 1].sum())
    s0 = int(NEXT[0, 1])
    n[s0, w0] = 1
    b[s0, w0] = 1
    A = [0] * (d_max + 1)
    B = [0] * (d_max + 1)
    for _ in range(10 * d_max * MEMORY):
        if not n.any():
            break
        n2 = np.zeros_like(n)
        b2 = np.zeros_like(b)
        for s in range(1, N_STATES):
            for w in range(d_max + 1):
                if n[s, w] == 0:
                    continue
                for u in (0, 1):
                    ns = int(NEXT[s, u])
                    nw = w + int(OUT[s, u].sum())
                    if nw > d_max:
                        continue
                    if ns == 0:
                        A[nw] += n[s, w]
                        B[nw] += b[s, w] + u * n[s, w]
                    else:
                        n2[ns, nw] += n[s, w]
                        b2[ns, nw] += b[s, w] + u * n[s, w]
        n, b = n2, b2
    else:
        raise RuntimeError("spectrum enumeration did not terminate")
    return {d: (A[d], B[d]) for d in range(d_max + 1) if A[d]}


def free_distance() -> int:
    return min(distance_spectrum(20))


def _p2_hard(d: int, p: np.ndarray) -> np.ndarray:
    """Pairwise error probability on a BSC for an event at distance d."""
    tot = np.zeros_like(p)
    for e in range(d // 2 + 1, d + 1):
        tot += comb(d, e) * p**e * (1 - p) ** (d - e)
    if d % 2 == 0:
        e = d // 2
        tot += 0.5 * comb(d, e) * p**e * (1 - p) ** (d - e)
    return tot


def union_bound_soft(ebn0_db, d_max: int = 30):
    ebn0 = 10.0 ** (np.asarray(ebn0_db, dtype=np.float64) / 10.0)
    spec = distance_spectrum(d_max)
    return sum(Bd * qfunc(np.sqrt(2.0 * d * RATE * ebn0)) for d, (_, Bd) in spec.items())


def union_bound_hard(ebn0_db, d_max: int = 30):
    ebn0 = 10.0 ** (np.asarray(ebn0_db, dtype=np.float64) / 10.0)
    p = qfunc(np.sqrt(2.0 * RATE * ebn0))
    spec = distance_spectrum(d_max)
    return sum(Bd * _p2_hard(d, p) for d, (_, Bd) in spec.items())
