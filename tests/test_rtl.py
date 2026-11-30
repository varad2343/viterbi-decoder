"""Bit-exact verification of the Verilog RTL against the Python model."""
import numpy as np

from viterbi import decode_hard, encode
from viterbi import hdl
from viterbi.channel import bsc


def test_rtl_encoder_matches_python(tmp_path):
    rng = np.random.default_rng(21)
    frames = [rng.integers(0, 2, n) for n in (1, 2, 17, 64, 300, 500)]
    out, _ = hdl.run_encoder(frames, tmp_path, seed=3)
    assert len(out) == len(frames)
    for got, bits in zip(out, frames):
        assert np.array_equal(got, encode(bits))


def test_rtl_decoder_bit_exact_on_noisy_frames(tmp_path):
    rng = np.random.default_rng(22)
    lengths = [1, 2, 10, 50, 120, 250, 500, 1018]     # 1018 + 6 = HW_MAX_STAGES
    probs = [0.0, 0.02, 0.05, 0.08, 0.11, 0.14]
    frames, rx = [], []
    for n in lengths:
        for p in probs:
            u = rng.integers(0, 2, n)
            frames.append(u)
            rx.append(bsc(encode(u), p, rng))
    out, log = hdl.run_decoder(rx, tmp_path, seed=5)

    # the simulator really ran all frames back to back
    assert f"frames={len(rx)}" in log
    assert len(out) == len(rx)
    assert sum(len(o) for o in out) == sum(len(r) // 2 for r in rx)

    residual_frames = 0
    for got, r, u in zip(out, rx, frames):
        ref = decode_hard(r, strip_tail=False)
        assert np.array_equal(got, ref)                 # bit-exact incl. tail
        residual_frames += int(np.any(ref[: len(u)] != u))
    # the stimulus must be hard enough that the decoder makes mistakes;
    # otherwise tie-breaking and survivor bugs could go unnoticed
    assert residual_frames >= 5


def test_rtl_decoder_back_to_back_identical_frames(tmp_path):
    """Same noisy frame decoded 4 times must give 4 identical results (state reset)."""
    rng = np.random.default_rng(23)
    u = rng.integers(0, 2, 200)
    r = bsc(encode(u), 0.1, rng)
    out, _ = hdl.run_decoder([r] * 4, tmp_path, seed=9)
    ref = decode_hard(r, strip_tail=False)
    assert len(out) == 4
    for got in out:
        assert np.array_equal(got, ref)
