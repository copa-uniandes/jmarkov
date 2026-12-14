"""
test_em_cont_fits.py

Tests for the continuous maximum-likelihood fitters EMHyperErlangFit
(em_hyper_erlang_fit.py) and EMPhaseFit (em_phase_fit.py).

jMarkov has no tests for these methods (test/jphase/fit only contains
ECCompleteFitTest), so the tests check that
  * they recover the parameters of known distributions from simulated
    samples;
  * the EM log-likelihood never decreases;
  * the exact E-step matches numerical integration;
  * each deliberate difference from Java holds.

Authors: Juanita Carrascal Mendez, Luciana Bacci Tarazona
Advisor: Juan Fernando Perez Bernal
Version: 1.0
"""

import math
from itertools import combinations_with_replacement

import numpy as np
import pytest
from scipy import integrate
from scipy.linalg import expm

from jmarkov.phase.continuous import DenseContPhaseVar
from jmarkov.phase.fit import EMHyperErlangFit, EMPhaseFit
from jmarkov.phase.fit.em_hyper_erlang_fit import branch_configurations


def hyper_erlang_sample(rng, n, probs, phases, rates):
    branch = rng.choice(len(probs), size=n, p=probs)
    return np.array([rng.gamma(phases[b], 1.0 / rates[b]) for b in branch])


@pytest.fixture(scope="module")
def he_data():
    """Mixture: Erlang(3, 3) with prob. 0.6 and Exp(0.5) with prob. 0.4."""
    return hyper_erlang_sample(np.random.default_rng(0), 3000, [0.6, 0.4], [3, 1], [3.0, 0.5])


# -----------------------------------------------------------------------------
# EMHyperErlangFit
# -----------------------------------------------------------------------------

def test_configurations_are_complete():
    """Every split of N phases into M branches."""
    for n in range(1, 11):
        for m in range(1, n + 1):
            brute = {tuple(sorted(p, reverse=True))
                     for p in combinations_with_replacement(range(1, n + 1), m) if sum(p) == n}
            got = branch_configurations(n, m)
            assert set(got) == brute and len(got) == len(brute)
    assert (2, 2, 2) in branch_configurations(6, 3)          
    assert branch_configurations(6, 3)[0] == (4, 1, 1)        


def test_hyper_erlang_recovers_parameters(he_data):
    fitter = EMHyperErlangFit(he_data)
    var = fitter.fit(4)
    assert fitter.phases == (3, 1)
    assert np.allclose(fitter.probs, [0.6, 0.4], atol=0.03)
    assert np.allclose(fitter.rates, [3.0, 0.5], rtol=0.08)
    assert isinstance(var, DenseContPhaseVar) and var.n_phases == 4


def test_hyper_erlang_weights_form_a_valid_ph(he_data):
    """Java ends with weights that add up to K/(K-1) > 1; here they add up to 1."""
    fitter = EMHyperErlangFit(he_data)
    var = fitter.fit(4)
    assert fitter.probs.sum() == pytest.approx(1.0, abs=1e-12)
    assert var.vec0 == pytest.approx(0.0, abs=1e-12)


def test_hyper_erlang_log_likelihood_is_that_of_the_result(he_data):
    fitter = EMHyperErlangFit(he_data)
    var = fitter.fit(4)
    assert fitter.log_lh == pytest.approx(float(np.log(var.pdf(he_data)).sum()), rel=1e-9)
    assert fitter.log_likelihood() == fitter.log_lh


def test_hyper_erlang_em_never_decreases(he_data):
    fitter = EMHyperErlangFit(he_data, max_iter=300)
    fitter.fit(4)
    history = np.array(fitter.em_result.history)
    assert np.all(np.diff(history) >= -1e-8 * np.abs(history[1:]))


def test_hyper_erlang_one_branch_closed_form():
    x = np.random.default_rng(1).gamma(4, 1 / 2.0, 2000)
    fitter = EMHyperErlangFit(x)
    fitter.fit(1)
    assert fitter.phases == (1,) and fitter.rates[0] == pytest.approx(1.0 / x.mean())
    assert fitter.em_result is None


def test_hyper_erlang_low_variability_single_branch():
    """Erlang(4, 2) data (SCV = 0.25 < 1): with 4 phases a single branch wins."""
    x = np.random.default_rng(2).gamma(4, 1 / 2.0, 4000)
    fitter = EMHyperErlangFit(x)
    fitter.fit(4)
    assert fitter.phases == (4,)
    assert fitter.rates[0] == pytest.approx(4.0 / x.mean())


@pytest.fixture(scope="module")
def hexp_data():
    """Hyper-exponential: Exp(0.2) with prob. 0.2 and Exp(2) with prob. 0.8 (SCV ~ 4.3)."""
    return hyper_erlang_sample(np.random.default_rng(5), 4000, [0.2, 0.8], [1, 1], [0.2, 2.0])


def test_hyper_erlang_high_variability(hexp_data):
    fitter = EMHyperErlangFit(hexp_data)
    fitter.fit(2)
    assert fitter.phases == (1, 1)
    order = np.argsort(fitter.rates)
    assert np.allclose(fitter.probs[order], [0.2, 0.8], atol=0.03)
    assert np.allclose(fitter.rates[order], [0.2, 2.0], rtol=0.08)


def test_number_of_phases_is_mandatory(hexp_data):
    """Project decision: the user sets the number of phases."""
    with pytest.raises(TypeError):
        EMHyperErlangFit(hexp_data).fit()
    with pytest.raises(TypeError):
        EMPhaseFit(hexp_data[:100]).fit()
    with pytest.raises(TypeError):
        EMHyperErlangFit(hexp_data).fit(2.5)
    with pytest.raises(ValueError):
        EMPhaseFit(hexp_data[:100]).fit(0)


def test_hyper_erlang_zero_observation():
    """x = 0 with an exponential branch: Java computes 0 * log(0) = NaN."""
    x = np.concatenate([[0.0], np.random.default_rng(3).exponential(1.0, 500)])
    fitter = EMHyperErlangFit(x)
    fitter.fit(2)
    assert math.isfinite(fitter.log_lh)


def test_hyper_erlang_invalid_input():
    with pytest.raises(ValueError):
        EMHyperErlangFit([0.0, 0.0])
    with pytest.raises(ValueError):
        EMHyperErlangFit([1.0, -2.0])
    with pytest.raises(ValueError):
        EMHyperErlangFit([1.0, 2.0]).fit(0)
    with pytest.raises(TypeError):
        EMHyperErlangFit.from_moments(1.0, 2.0, 6.0)



# ----------------------------------------------------------------------------
# EMPhaseFit
# ----------------------------------------------------------------------------

ALPHA = np.array([0.7, 0.3])
T2 = np.array([[-2.0, 1.5], [0.4, -1.0]])


@pytest.fixture(scope="module")
def ph_data():
    """Sample of PH((0.7, 0.3), T2) simulated with the Markov chain."""
    rng = np.random.default_rng(4)
    t = -T2.sum(axis=1)
    out = np.empty(1500)
    for k in range(out.size):
        state, time = rng.choice(2, p=ALPHA), 0.0
        while True:
            rate = -T2[state, state]
            time += rng.exponential(1.0 / rate)
            probs = np.append(np.where(np.arange(2) == state, 0.0, T2[state]), t[state]) / rate
            state = rng.choice(3, p=probs)
            if state == 2:
                break
        out[k] = time
    return out


def test_e_step_matches_numerical_integration():
    """u, w and H from the block exponential == direct integrals."""
    fitter = EMPhaseFit([1.3])
    t = -T2.sum(axis=1)
    B, Z, N0, Nij, ll = fitter._expected_statistics(ALPHA, T2)
    y = 1.3
    u = lambda s: ALPHA @ expm(T2 * s)
    w = lambda s: expm(T2 * s) @ t
    f = ALPHA @ w(y)
    H = np.array([[integrate.quad(lambda s: u(s)[i] * w(y - s)[j], 0, y, epsabs=1e-13)[0]
                   for j in range(2)] for i in range(2)])
    assert ll == pytest.approx(math.log(f), rel=1e-12)
    assert np.allclose(B, ALPHA * w(y) / f, atol=1e-12)
    assert np.allclose(Z, np.diag(H) / f, atol=1e-10)
    assert np.allclose(N0, t * u(y) / f, atol=1e-12)
    assert Nij[0, 1] == pytest.approx(T2[0, 1] * H[0, 1] / f, abs=1e-10)
    assert Nij[1, 0] == pytest.approx(T2[1, 0] * H[1, 0] / f, abs=1e-10)


def test_expected_counts_are_consistent(ph_data):
    """Each observation starts once and is absorbed once."""
    fitter = EMPhaseFit(ph_data)
    B, Z, N0, Nij, _ = fitter._expected_statistics(ALPHA, T2)
    assert B.sum() == pytest.approx(ph_data.size, rel=1e-10)
    assert N0.sum() == pytest.approx(ph_data.size, rel=1e-10)
    assert Z.sum() == pytest.approx(ph_data.sum(), rel=1e-10)


def test_phase_order_one_is_the_exponential_mle(ph_data):
    var = EMPhaseFit(ph_data).fit(1)
    assert var.T[0, 0] == pytest.approx(-1.0 / ph_data.mean(), rel=1e-10)


def test_phase_fit_recovers_moments(ph_data):
    fitter = EMPhaseFit(ph_data, max_iter=300, tol=1e-8)
    var = fitter.fit(2)
    true = DenseContPhaseVar(ALPHA, T2)
    assert var.expected_value() == pytest.approx(true.expected_value(), rel=0.06)
    assert var.cv() == pytest.approx(true.cv(), rel=0.15)
    # The likelihood reached is not worse than that of the true parameters.
    assert fitter.log_lh >= float(np.log(true.pdf(ph_data)).sum()) - 1.0


def test_phase_em_never_decreases(ph_data):
    fitter = EMPhaseFit(ph_data, max_iter=100, tol=0.0, zero_tol=0.0)
    fitter.fit(2)
    history = np.array(fitter.em_result.history)
    assert np.all(np.diff(history) >= -1e-8 * np.abs(history[1:]))


def test_phase_fit_with_java_defaults(ph_data):
    """Java's defaults (10 iterations, tol 1e-4) and unmodified data."""
    data = ph_data[:300].copy()
    fitter = EMPhaseFit(data)
    var = fitter.fit(3)
    assert var.n_phases == 3 and fitter.em_result.n_iter <= 10
    assert fitter.log_lh == pytest.approx(float(np.log(var.pdf(data)).sum()), rel=1e-9)
    assert np.array_equal(data, ph_data[:300])


def test_phase_invalid_input():
    with pytest.raises(ValueError):
        EMPhaseFit([0.0, 0.0])
    with pytest.raises(ValueError):
        EMPhaseFit([1.0, 2.0], max_iter=0)
    with pytest.raises(ValueError):
        EMPhaseFit([1.0, 2.0]).fit(0)
