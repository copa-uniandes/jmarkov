"""
test_basic_cases.py

Simple tests for the jPhaseFit classes migrated to Python. Each test uses a
case whose answer is known in closed form (an exponential, an Erlang, a
geometric, a small sample), so it can be checked by hand. They complement the
randomized and Java-transcription tests in the other files of this folder.

Authors: Juanita Carrascal Mendez, Luciana Bacci Tarazona
Advisor: Juan Fernando Perez Bernal
Version: 1.0
"""

import math
import unittest

import numpy as np
from numpy.testing import assert_allclose

from jmarkov.phase.continuous import DenseContPhaseVar as C
from jmarkov.phase.discrete import DenseDiscPhaseVar as D
from jmarkov.phase.fit import (EMHyperExpoFit, MomentsACPH2Fit, MomentsACPHFit,
                               MomentsADPH2Fit, MomentsECCompleteFit,
                               MomentsECPositiveFit)
from jmarkov.phase.fit.fitter_utils import (factorial_moment_k, mixture_e_step,
                                            power_moment_k, run_em)


def moments(X):
    return [X.moment(k) for k in (1, 2, 3)]


def erlang_moments(k, lam=1.0):
    """E[X^j] of an Erlang with k phases and rate lam, j = 1, 2, 3."""
    return [math.prod(range(k, k + j)) / lam ** j for j in (1, 2, 3)]


# -----------------------------------------------------------------------------
# Shared utilities (fitter_utils)
# -----------------------------------------------------------------------------

class TestUtilities(unittest.TestCase):

    def test_sample_moments_by_hand(self):
        """For the sample {0, 1, 2, 3}: mean 1.5, E[X^2] = 3.5, E[X(X-1)] = 2."""
        x = [0, 1, 2, 3]
        self.assertAlmostEqual(power_moment_k(x, 1), 1.5)
        self.assertAlmostEqual(power_moment_k(x, 2), 3.5)
        self.assertAlmostEqual(factorial_moment_k(x, 2), 2.0)

    def test_e_step_responsibilities_add_up_to_one(self):
        """Each observation is split among the branches: rows add up to one."""
        rng = np.random.default_rng(0)
        resp, _ = mixture_e_step(np.log([0.2, 0.3, 0.5]), rng.normal(size=(50, 3)))
        assert_allclose(resp.sum(axis=1), 1.0)

    def test_e_step_with_identical_branches(self):
        """Two equal branches with equal weights share every observation 50/50."""
        resp, log_lh = mixture_e_step(np.log([0.5, 0.5]), np.zeros((4, 2)))
        assert_allclose(resp, 0.5)
        self.assertAlmostEqual(log_lh, 0.0)

    def test_run_em_stops_when_the_likelihood_stops_changing(self):
        """A step that always returns the same log-likelihood converges at once."""
        result = run_em(lambda p: (p, -10.0), None, tol=1e-6, max_iter=100)
        self.assertTrue(result.converged)
        self.assertEqual(result.n_iter, 2)


# -----------------------------------------------------------------------------
# Base Classes (input validation shared by every fitter)
# -----------------------------------------------------------------------------

class TestBaseClasses(unittest.TestCase):

    def test_negative_data_is_rejected(self):
        with self.assertRaises(ValueError):
            EMHyperExpoFit([1.0, -2.0, 3.0])

    def test_non_integer_data_is_rejected_in_the_discrete_case(self):
        with self.assertRaises(ValueError):
            MomentsADPH2Fit([1, 2.5, 3])

    def test_em_fitter_cannot_be_built_from_moments(self):
        """from_moments only exists for moment-matching fitters."""
        with self.assertRaises(TypeError):
            EMHyperExpoFit.from_moments(1.0, 2.0, 6.0)


# -----------------------------------------------------------------------------
# EMHyperExpoFit
# -----------------------------------------------------------------------------

class TestEMHyperExpo(unittest.TestCase):

    def setUp(self):
        rng = np.random.default_rng(1)
        self.data = np.concatenate([rng.exponential(1.0, 600),
                                    rng.exponential(20.0, 400)])

    def test_one_phase_gives_the_exponential_mle(self):
        """With one exponential the maximum-likelihood rate is 1 / sample mean."""
        res = EMHyperExpoFit(self.data, max_phases=1).fit_order(1)
        assert_allclose(res.rates, [1.0 / self.data.mean()], rtol=1e-12)
        assert_allclose(res.probs, [1.0])

    def test_every_order_returns_a_valid_mixture(self):
        fitter = EMHyperExpoFit(self.data, max_phases=4)
        for n in range(1, 5):
            res = fitter.fit_order(n)
            self.assertAlmostEqual(res.probs.sum(), 1.0)
            self.assertTrue(np.all(res.rates > 0))

    def test_likelihood_never_decreases(self):
        """Basic property of EM: each iteration improves the log-likelihood."""
        fitter = EMHyperExpoFit(self.data, max_phases=3)
        result = run_em(fitter._em_step, fitter.initial_parameters(3),
                        tol=0.0, max_iter=60)
        self.assertTrue(np.all(np.diff(result.history) >= -1e-9))

    def test_reported_likelihood_matches_the_fitted_variable(self):
        fitter = EMHyperExpoFit(self.data, max_phases=3)
        X = fitter.fit()
        assert_allclose(fitter.log_lh, np.log(X.pdf(self.data)).sum(), rtol=1e-6)

    def test_two_phases_fit_better_than_one(self):
        fitter = EMHyperExpoFit(self.data, max_phases=2)
        self.assertGreater(fitter.fit_order(2).log_lh, fitter.fit_order(1).log_lh)


# -----------------------------------------------------------------------------
# Continuous Moment Fitters 
# -----------------------------------------------------------------------------

class TestContinuousMomentFits(unittest.TestCase):

    def test_acph2_exponential(self):
        """The exponential (m1 = 1, m2 = 2, m3 = 6) is matched exactly."""
        X = MomentsACPH2Fit.from_moments(1.0, 2.0, 6.0).fit()
        assert_allclose(moments(X), [1.0, 2.0, 6.0], rtol=1e-9)

    def test_acph2_erlang_two(self):
        m = erlang_moments(2, lam=3.0)
        X = MomentsACPH2Fit.from_moments(*m).fit()
        assert_allclose(moments(X), m, rtol=1e-9)

    def test_acph2_rejects_too_little_variability(self):
        """An order-two ACPH needs cv^2 >= 1/2; cv^2 = 0.2 is infeasible."""
        with self.assertRaises(ValueError):
            MomentsACPH2Fit.from_moments(1.0, 1.2, 1.8).fit()

    def test_acph_erlang_needs_exactly_k_phases(self):
        for k in (2, 3, 5):
            m = erlang_moments(k)
            X = MomentsACPHFit.from_moments(*m).fit()
            self.assertEqual(X.n_phases, k)
            assert_allclose(moments(X), m, rtol=1e-7)

    def test_acph_result_does_not_depend_on_the_time_unit(self):
        """Measuring in minutes instead of hours scales the moments, not the shape."""
        m = [1.0, 3.0, 15.0]
        X = MomentsACPHFit.from_moments(*m).fit()
        Y = MomentsACPHFit.from_moments(60 * m[0], 60 ** 2 * m[1], 60 ** 3 * m[2]).fit()
        self.assertEqual(X.n_phases, Y.n_phases)
        assert_allclose(Y.expected_value(), 60 * X.expected_value(), rtol=1e-9)

    def test_ec_complete_reproduces_an_erlang(self):
        m = erlang_moments(3, lam=0.5)
        X = MomentsECCompleteFit.from_moments(*m).fit()
        assert_allclose(moments(X), m, rtol=1e-7)

    def test_ec_positive_has_no_mass_at_zero(self):
        H = C.hyper_expo([5.0, 0.5], [0.6, 0.4])
        X = MomentsECPositiveFit.from_moments(*moments(H)).fit()
        self.assertAlmostEqual(X.vec0, 0.0)
        assert_allclose(moments(X), moments(H), rtol=1e-7)

    def test_fit_from_a_sample(self):
        """Built from data, the fit matches the sample moments."""
        data = np.random.default_rng(2).gamma(2.0, 1.5, 2000)
        X = MomentsACPHFit(data).fit()
        assert_allclose(moments(X), [power_moment_k(data, k) for k in (1, 2, 3)],
                        rtol=1e-7)



# -----------------------------------------------------------------------------
# Discrete Moment Fitters
# -----------------------------------------------------------------------------

class TestADPH2(unittest.TestCase):

    def test_geometric(self):
        """Geometric p = 1/2: factorial moments 2, 4 and 12; the pmf is recovered."""
        X = MomentsADPH2Fit.from_moments(2.0, 4.0, 12.0).fit()
        k = np.arange(1, 15)
        assert_allclose(X.pmf(k), 0.5 ** k, atol=1e-12)

    def test_negative_binomial(self):
        """Two geometric phases in series are an ADPH of order two."""
        Nb = D.negative_binomial(0.3, 2)
        f = [Nb.factorial_moment(j) for j in (1, 2, 3)]
        X = MomentsADPH2Fit.from_moments(*f).fit()
        assert_allclose(X.pmf(np.arange(30)), Nb.pmf(np.arange(30)), atol=1e-12)

    def test_fit_from_integer_data(self):
        """
        Built from a sample, the fit matches its first two factorial moments.
        The third one of this sample lies slightly outside the ADPH(2) region,
        so it is moved to the nearest bound with a RuntimeWarning.
        """
        data = np.random.default_rng(3).geometric(0.25, 3000)
        fitter = MomentsADPH2Fit(data)
        with self.assertWarns(RuntimeWarning):
            X = fitter.fit()
        assert_allclose([X.factorial_moment(1), X.factorial_moment(2)],
                        [factorial_moment_k(data, 1), factorial_moment_k(data, 2)],
                        rtol=1e-9)
        self.assertTrue(np.isfinite(fitter.log_likelihood()))


if __name__ == "__main__":
    unittest.main()
