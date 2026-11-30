import numpy as np
import pytest

from viterbi import theory
from viterbi.ber import simulate
from viterbi.channel import noise_sigma


def _binom_ok(errors, bits, p, k=4.0):
    """True when the error count is within k sigma of a Binomial(bits, p)."""
    mean = bits * p
    return abs(errors - mean) <= k * np.sqrt(bits * p * (1 - p))


def test_free_distance_from_trellis_is_10():
    spec = theory.distance_spectrum(14)
    assert theory.free_distance() == 10
    # odd weights cannot occur: both generators have odd weight (5)
    assert all(d % 2 == 0 for d in spec)


def test_noise_scaling_charges_code_rate():
    assert noise_sigma(0.0, 1.0) == pytest.approx(np.sqrt(0.5))
    assert noise_sigma(0.0, 0.5) == pytest.approx(1.0)
    # rate 1/2 at Eb/N0 + 3.01 dB equals rate 1 at Eb/N0
    assert noise_sigma(10 * np.log10(2), 0.5) == pytest.approx(noise_sigma(0.0, 1.0))


@pytest.mark.parametrize("ebn0", [0.0, 4.0, 7.0])
def test_uncoded_simulation_matches_theory(ebn0):
    rng = np.random.default_rng(int(ebn0 * 10) + 1)
    pt = simulate("uncoded", ebn0, rng, max_bits=2_000_000, min_errors=10**9)
    assert _binom_ok(pt.errors, pt.bits, float(theory.ber_uncoded_bpsk(ebn0)))


def test_soft_decision_ber_respects_union_bound_and_gain():
    # 3.5 dB: the bound (event weights up to 30) has converged and is tight,
    # and 4e6 bits give a few hundred bit errors.
    rng = np.random.default_rng(11)
    pt = simulate("soft", 3.5, rng, max_bits=4_000_000, min_errors=10**9)
    ub = float(theory.union_bound_soft(3.5))
    assert pt.errors > 100
    assert pt.ber < ub
    assert pt.ber > 0.4 * ub
    # more than two orders of magnitude better than uncoded BPSK
    assert pt.ber < float(theory.ber_uncoded_bpsk(3.5)) / 100


def test_hard_decision_ber_respects_union_bound():
    rng = np.random.default_rng(12)
    pt = simulate("hard", 5.0, rng, max_bits=400_000, min_errors=10**9)
    assert pt.errors > 0
    assert pt.ber < float(theory.union_bound_hard(5.0))
    assert pt.ber < float(theory.ber_uncoded_bpsk(5.0)) / 3
