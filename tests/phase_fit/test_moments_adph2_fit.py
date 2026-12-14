"""
test_moments_adph2_fit.py

Tests for the discrete fitting classes: fitter_utils.factorial_moment_k,
AbstractDiscPhaseFitter and MomentsADPH2Fit.

Java has no tests for jPhaseFit's discrete side, so the references are:
  1. Round trips: the factorial moments of a known ADPH(2) must be matched.
  2. A line-by-line transcription of MomentsADPH2Fit.getParamFactible
     (java_parameters below) for the interior of the feasible region.
  3. Closed forms: geometric and negative binomial (r = 2) distributions.

Authors: Juanita Carrascal Mendez, Luciana Bacci Tarazona
Advisor: Juan Fernando Perez Bernal
Version: 1.0
"""

import math
import unittest
import warnings

import numpy as np
from numpy.testing import assert_allclose

from jmarkov.phase.discrete import DenseDiscPhaseVar as D
from jmarkov.phase.fit.abstract_disc_phase_fitter import AbstractDiscPhaseFitter
from jmarkov.phase.fit.fitter_utils import factorial_moment_k
from jmarkov.phase.fit.moments_adph2_fit import MomentsADPH2Fit as Fit


def adph2(p, b1, b2):
    return D([p, 1 - p], [[1 - b1, b1], [0, 1 - b2]])


def factorial_moments(X):
    return [X.factorial_moment(k) for k in (1, 2, 3)]


def java_parameters(f1, f2, f3):
    """Transcription of MomentsADPH2Fit.getParamFactible (Java)."""
    d = 2 * f1 * f1 - 2 * f1 - f2
    c = 3 * f2 * f2 - 2 * f1 * f3
    b = 3 * f1 * f2 - 6 * (f1 + f2 - f1 * f1) - f3
    a = b * b - 6 * c * d
    if abs(c) > 10E-6:
        sqa = math.sqrt(a)
        if c > 0:
            return (-b + 6 * f1 * d + sqa) / (b + sqa), (b - sqa) / c, (b + sqa) / c
        return (b - 6 * f1 * d + sqa) / (-b + sqa), (b + sqa) / c, (b - sqa) / c
    return 0.0, 0.0, 1 / f1


class TestRoundTrip(unittest.TestCase):
    def test_random_adph2_are_recovered(self):
        rng = np.random.default_rng(2026)
        for _ in range(500):
            X = adph2(rng.uniform(0, 1), *rng.uniform(0.01, 1, 2))
            f = factorial_moments(X)
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                Y = Fit.from_moments(*f).fit()
            assert_allclose(factorial_moments(Y), f, rtol=1e-7)

    def test_matches_java_in_the_interior(self):
        rng = np.random.default_rng(7)
        for _ in range(200):
            p, b1, b2 = rng.uniform(0.05, 0.95), *sorted(rng.uniform(0.05, 0.95, 2))
            f = factorial_moments(adph2(p, b1, b2))
            assert_allclose(Fit.parameters(*f), java_parameters(*f), rtol=1e-9,
                            atol=1e-12)

    def test_result_type(self):
        Y = Fit.from_moments(*factorial_moments(adph2(0.3, 0.4, 0.7))).fit()
        self.assertIsInstance(Y, D)
        self.assertEqual(Y.n_phases, 2)
        self.assertEqual(Y.T[1, 0], 0.0)


class TestClosedForms(unittest.TestCase):
    def test_geometric(self):
        G = D.geom(0.3)
        Y = Fit.from_moments(*factorial_moments(G)).fit()
        assert_allclose(Y.pmf(np.arange(30)), G.pmf(np.arange(30)), atol=1e-12)

    def test_geometric_solution_is_a_valid_variable(self):
        p, b1, b2 = Fit.parameters(*factorial_moments(D.geom(0.25)))
        self.assertEqual(p, 0.0)
        self.assertGreater(b1, 0.0)
        self.assertEqual(java_parameters(*factorial_moments(D.geom(0.25)))[1], 0.0)

    def test_negative_binomial_of_order_two(self):
        NB = D.negative_binomial(0.4, 2)
        Y = Fit.from_moments(*factorial_moments(NB)).fit()
        assert_allclose(Y.pmf(np.arange(40)), NB.pmf(np.arange(40)), atol=1e-7)

    def test_deterministic_one(self):
        Y = Fit.from_moments(1.0, 0.0, 0.0).fit()
        self.assertAlmostEqual(Y.pmf(1), 1.0, places=12)


class TestFeasibility(unittest.TestCase):
    def test_bounds_contain_the_moments_of_any_adph2(self):
        rng = np.random.default_rng(3)
        for _ in range(500):
            f1, f2, f3 = factorial_moments(adph2(rng.uniform(0, 1),
                                                 *rng.uniform(0.01, 1, 2)))
            lower, upper = Fit.bounds(f1, f2)
            self.assertLessEqual(lower, f3 * (1 + 1e-9))
            self.assertGreaterEqual(upper, f3 * (1 - 1e-9))

    def test_third_moment_is_corrected_with_a_warning(self):
        f1, f2 = 1.5, 1.2
        lower, upper = Fit.bounds(f1, f2)
        for f3, fixed in ((0.5 * lower, lower), (2 * upper, upper)):
            with self.assertWarns(RuntimeWarning):
                Y = Fit.from_moments(f1, f2, f3).fit()
            assert_allclose(factorial_moments(Y), [f1, f2, fixed], rtol=1e-7)

    def test_geometric_boundary_warns_when_f3_cannot_be_matched(self):
        with self.assertWarns(RuntimeWarning):
            Y = Fit.from_moments(3.0, 12.0, 1000.0).fit()
        assert_allclose(factorial_moments(Y), factorial_moments(D.geom(1 / 3)),
                        rtol=1e-9)

    def test_infeasible_first_and_second_moments_raise(self):
        with self.assertRaises(ValueError):
            Fit.from_moments(0.8, 0.5, 0.5).fit()
        with self.assertRaises(ValueError): 
            Fit.from_moments(1.8, 1.0, 1.0).fit()
        with self.assertRaises(ValueError): 
            Fit.from_moments(4.0, 10.0, 30.0).fit()
        with self.assertRaises(ValueError):
            Fit.from_moments(1.0, 0.5, 0.0).fit()


class TestFitFromData(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(11)
        source = adph2(0.35, 0.3, 0.6)
        k = np.arange(200)
        pmf = source.pmf(k)
        self.data = rng.choice(k, size=50_000, p=pmf / pmf.sum())

    def test_sample_moments_and_fit(self):
        fitter = Fit(self.data)
        for order, m in enumerate((fitter.m1, fitter.m2, fitter.m3), start=1):
            self.assertAlmostEqual(m, factorial_moment_k(self.data, order), places=10)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            Y = fitter.fit()
        self.assertIs(fitter.var, Y)
        self.assertAlmostEqual(Y.expected_value(), fitter.m1, places=8)
        self.assertAlmostEqual(Y.factorial_moment(2), fitter.m2, places=6)

    def test_log_likelihood(self):
        fitter = Fit(self.data)
        with self.assertRaises(RuntimeError):
            fitter.log_likelihood()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            Y = fitter.fit()
        expected = float(np.sum(np.log(Y.pmf(self.data))))
        self.assertAlmostEqual(fitter.log_likelihood(), expected, places=6)
        with self.assertRaises(ValueError):
            Fit.from_moments(2.0, 3.0, 5.0).log_likelihood()

    def test_invalid_data(self):
        for bad in ([1, -2, 3], [1.5, 2], []):
            with self.assertRaises(ValueError):
                Fit(bad)

    def test_data_is_not_aliased(self):
        data = np.array([1, 2, 3, 4, 2, 3])
        fitter = Fit(data)
        data[0] = 100
        self.assertEqual(fitter.data[0], 1)

    def test_base_class_is_abstract(self):
        with self.assertRaises(TypeError):
            AbstractDiscPhaseFitter([1, 2, 3])


if __name__ == "__main__":
    unittest.main()
