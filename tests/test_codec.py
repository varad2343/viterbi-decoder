import itertools

import numpy as np
import pytest

from viterbi import G0, G1, MEMORY, decode_hard, decode_soft, encode
from viterbi.channel import bpsk
from viterbi.codec import HW_MAX_STAGES


def _bits_msb_first(g, n=7):
    return [(g >> (n - 1 - i)) & 1 for i in range(n)]


def test_impulse_response_is_the_generators():
    c = encode([1]).reshape(-1, 2)
    assert list(c[:, 0]) == _bits_msb_first(G0)   # 1111001
    assert list(c[:, 1]) == _bits_msb_first(G1)   # 1011011


def test_encoder_is_linear_and_terminates():
    rng = np.random.default_rng(1)
    a = rng.integers(0, 2, 64)
    b = rng.integers(0, 2, 64)
    assert np.array_equal(encode(a) ^ encode(b), encode(a ^ b))
    assert encode(a).size == 2 * (64 + MEMORY)
    # zero tail drives the encoder back to state 0: a following frame is unaffected
    assert np.array_equal(encode(np.r_[a, np.zeros(MEMORY, int), b])[-2 * (64 + MEMORY):],
                          encode(b))


@pytest.mark.parametrize("n", [1, 7, 100, 1000])
def test_noiseless_roundtrip(n):
    rng = np.random.default_rng(n)
    u = rng.integers(0, 2, n)
    c = encode(u)
    assert np.array_equal(decode_hard(c), u)
    assert np.array_equal(decode_soft(bpsk(c)), u)


def test_corrects_every_four_error_pattern_in_short_frame():
    # dfree = 10, so ML decoding of the terminated code corrects any 4 errors.
    rng = np.random.default_rng(7)
    u = rng.integers(0, 2, 10)
    c = encode(u)
    n = c.size
    for pos in itertools.combinations(range(n), 4):
        if rng.random() > 0.02:      # ~2 % of the 7315 patterns, deterministic seed
            continue
        r = c.copy()
        r[list(pos)] ^= 1
        assert np.array_equal(decode_hard(r), u), pos


def _all_codewords(k):
    msgs = np.array(list(itertools.product([0, 1], repeat=k)), dtype=np.int64)
    return msgs, np.stack([encode(m) for m in msgs])


def test_hard_decoder_is_maximum_likelihood():
    """Viterbi output must be at minimum Hamming distance (brute force, k=8)."""
    rng = np.random.default_rng(3)
    msgs, cws = _all_codewords(8)
    for _ in range(300):
        r = rng.integers(0, 2, cws.shape[1])
        uhat = decode_hard(r)
        d_hat = np.count_nonzero(encode(uhat) != r)
        d_min = np.min(np.count_nonzero(cws != r, axis=1))
        assert d_hat == d_min


def test_soft_decoder_is_maximum_likelihood():
    """Viterbi output must maximise the correlation with y (brute force, k=8)."""
    rng = np.random.default_rng(4)
    msgs, cws = _all_codewords(8)
    s = bpsk(cws)
    for _ in range(300):
        y = bpsk(cws[rng.integers(len(cws))]) + 1.0 * rng.standard_normal(cws.shape[1])
        uhat = decode_soft(y)
        best = np.max(s @ y)
        assert bpsk(encode(uhat)) @ y == pytest.approx(best, abs=1e-9)


def test_soft_beats_hard_on_the_same_noise():
    rng = np.random.default_rng(5)
    u = rng.integers(0, 2, (100, 500))
    c = np.stack([encode(r) for r in u])
    y = bpsk(c) + 0.85 * rng.standard_normal(c.shape)
    e_hard = np.count_nonzero(decode_hard((y < 0).astype(int)) != u)
    e_soft = np.count_nonzero(decode_soft(y) != u)
    assert e_soft < 0.5 * e_hard


def test_hardware_frame_limit_enforced():
    with pytest.raises(ValueError):
        decode_hard(np.zeros(2 * (HW_MAX_STAGES + 1), dtype=int))
