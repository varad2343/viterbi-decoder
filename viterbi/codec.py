"""Rate-1/2, constraint-length-7 convolutional code and Viterbi decoders.

Conventions (shared with the Verilog RTL, so keep them in sync):

* Generators are the industry-standard pair G0 = 171 (octal), G1 = 133 (octal).
* The encoder state is the last K-1 = 6 input bits, newest bit in state bit 5.
* For an input bit ``u`` and state ``s`` the 7-bit register is
  ``reg = (u << 6) | s``; outputs are ``parity(reg & G0)`` then
  ``parity(reg & G1)``; the next state is ``reg >> 1``.
* Every state ``ns`` therefore has the two predecessors
  ``p = ((ns << 1) | d) & 63`` for ``d`` in {0, 1}; the decision bit stored
  by the add-compare-select step is ``d`` and the decoded bit is ``ns >> 5``.
* ACS tie rule: the predecessor with ``d = 1`` is chosen only when its
  candidate metric is *strictly* smaller.
* Frames are zero-terminated (6 tail bits) and traceback starts in state 0.
"""
from __future__ import annotations

import numpy as np

K = 7
MEMORY = K - 1
N_STATES = 1 << MEMORY
G0 = 0o171
G1 = 0o133
RATE = 0.5

# Hard-decision path metrics in the RTL are 16-bit unsigned. The initial
# metric for unreachable states plus the worst-case growth (2 per stage)
# must fit, which bounds the frame length the hardware model accepts.
HW_METRIC_BITS = 16
HW_INF = 1024
HW_MAX_STAGES = 1024
assert HW_INF + 2 * HW_MAX_STAGES < (1 << HW_METRIC_BITS)


def _parity(x: int) -> int:
    return bin(x).count("1") & 1


def _build_tables():
    out = np.zeros((N_STATES, 2, 2), dtype=np.int8)   # [state, input] -> (c0, c1)
    nxt = np.zeros((N_STATES, 2), dtype=np.int64)
    for s in range(N_STATES):
        for u in (0, 1):
            reg = (u << MEMORY) | s
            out[s, u] = (_parity(reg & G0), _parity(reg & G1))
            nxt[s, u] = reg >> 1
    # Predecessor view used by the decoder: for next state ns and decision d.
    pred = np.zeros((N_STATES, 2), dtype=np.int64)
    pred_out = np.zeros((N_STATES, 2, 2), dtype=np.int8)
    for ns in range(N_STATES):
        u = ns >> (MEMORY - 1)
        for d in (0, 1):
            p = ((ns << 1) | d) & (N_STATES - 1)
            pred[ns, d] = p
            pred_out[ns, d] = out[p, u]
            assert nxt[p, u] == ns
    return out, nxt, pred, pred_out


OUT, NEXT, PRED, PRED_OUT = _build_tables()


def encode(bits, terminate: bool = True) -> np.ndarray:
    """Encode a 1-D bit array. Returns interleaved code bits c0,c1,c0,c1,..."""
    bits = np.asarray(bits, dtype=np.int64).ravel()
    if bits.size and (bits.min() < 0 or bits.max() > 1):
        raise ValueError("input must be bits")
    if terminate:
        bits = np.concatenate([bits, np.zeros(MEMORY, dtype=np.int64)])
    code = np.empty((bits.size, 2), dtype=np.int8)
    s = 0
    for i, u in enumerate(bits):
        code[i] = OUT[s, u]
        s = NEXT[s, u]
    return code.ravel()


def _viterbi(branch_cost: np.ndarray, metric_dtype) -> np.ndarray:
    """Core ACS + traceback, vectorised over frames.

    branch_cost has shape (F, T, 2, 2): cost of hypothesising code bit value
    v (last axis) at position j (third axis) of stage t. Lower is better.
    Returns decoded bits of shape (F, T) including the tail.
    """
    F, T = branch_cost.shape[:2]
    inf = HW_INF if np.issubdtype(metric_dtype, np.integer) else 1e18
    pm = np.full((F, N_STATES), inf, dtype=metric_dtype)
    pm[:, 0] = 0
    decisions = np.zeros((T, F, N_STATES), dtype=np.uint8)
    p0, p1 = PRED[:, 0], PRED[:, 1]
    e00, e01 = PRED_OUT[:, 0, 0], PRED_OUT[:, 0, 1]
    e10, e11 = PRED_OUT[:, 1, 0], PRED_OUT[:, 1, 1]
    for t in range(T):
        bc = branch_cost[:, t]                   # (F, 2, 2)
        bm0 = bc[:, 0, e00] + bc[:, 1, e01]      # (F, 64) metric via d=0 predecessor
        bm1 = bc[:, 0, e10] + bc[:, 1, e11]
        m0 = pm[:, p0] + bm0
        m1 = pm[:, p1] + bm1
        d = m1 < m0                              # strict: ties pick d = 0
        decisions[t] = d
        pm = np.where(d, m1, m0)
    # Traceback from state 0 (zero-terminated frames).
    out = np.zeros((F, T), dtype=np.int8)
    state = np.zeros(F, dtype=np.int64)
    rows = np.arange(F)
    for t in range(T - 1, -1, -1):
        out[:, t] = state >> (MEMORY - 1)
        d = decisions[t, rows, state]
        state = ((state << 1) | d) & (N_STATES - 1)
    return out


def _as_frames(x, cols_per_stage=2):
    x = np.asarray(x)
    if x.ndim == 1:
        x = x[None, :]
    if x.shape[1] % cols_per_stage:
        raise ValueError("code length must be even (rate 1/2)")
    return x.reshape(x.shape[0], -1, 2)


def decode_hard(code_bits, strip_tail: bool = True) -> np.ndarray:
    """Hard-decision (Hamming metric) Viterbi decoding.

    ``code_bits`` is a 1-D received code-bit array (one frame) or a 2-D array
    (frames x code bits). Integer metrics, identical to the RTL.
    """
    r = _as_frames(code_bits).astype(np.int64)
    one_d = np.asarray(code_bits).ndim == 1
    T = r.shape[1]
    if T > HW_MAX_STAGES:
        raise ValueError(f"frame of {T} stages exceeds HW_MAX_STAGES={HW_MAX_STAGES}")
    if r.min() < 0 or r.max() > 1:
        raise ValueError("hard decoder expects bits")
    # cost[v] = Hamming distance between hypothesis v and received bit
    cost = np.stack([r, 1 - r], axis=-1)        # (F, T, 2, 2)
    out = _viterbi(cost, np.int64)
    if strip_tail:
        out = out[:, : T - MEMORY]
    return out[0] if one_d else out


def decode_soft(llr_like, strip_tail: bool = True) -> np.ndarray:
    """Soft-decision Viterbi decoding of BPSK observations.

    Input is the matched-filter output y = (1 - 2c) + noise (bit 0 -> +1).
    Uses the correlation metric, which is ML for AWGN: cost(v) = +y for v=1
    and -y for v=0 (shifting by a constant per stage does not change paths).
    """
    y = _as_frames(llr_like).astype(np.float64)
    one_d = np.asarray(llr_like).ndim == 1
    T = y.shape[1]
    cost = np.stack([-y, y], axis=-1)
    out = _viterbi(cost, np.float64)
    if strip_tail:
        out = out[:, : T - MEMORY]
    return out[0] if one_d else out

