"""
test_moments_cont_fits.py

Tests for the continuous moment-matching fitters: MomentsACPH2Fit,
MomentsACPHFit, MomentsECCompleteFit and MomentsECPositiveFit.

Java has no tests for these classes. The main reference is the round trip:
the three moments of random phase-type distributions (Coxian,
hyper-exponential and Erlang with mass at zero) must be matched exactly,
with no more phases than the distribution that generated them when the
method promises minimality. Where Java's closed forms are valid, the
parameters are also compared with transcriptions of its code.

Authors: Juanita Carrascal Mendez, Luciana Bacci Tarazona
Advisor: Juan Fernando Perez Bernal
Version: 1.0
"""

import math
import unittest
import warnings

import numpy as np
from numpy.testing import assert_allclose

from jmarkov.phase.continuous import DenseContPhaseVar as C
from jmarkov.phase.fit import (MomentsACPH2Fit, MomentsACPHFit, MomentsECCompleteFit,
                               MomentsECPositiveFit)


def moments(X):
    return [X.moment(k) for k in (1, 2, 3)]


def assert_matches(test, Y, m, rtol=1e-7):
    assert_allclose(moments(Y), m, rtol=rtol)


def random_ph(rng):
    """Coxian, hyper-exponential, or Erlang with mass at zero."""
    kind = rng.integers(3)
    if kind == 0:
        n = int(rng.integers(1, 9))
        return C.coxian(10 ** rng.uniform(-1, 1, n), rng.uniform(0, 1, n - 1))
    if kind == 1:
        return C.hyper_expo(10 ** rng.uniform(-2, 2, 3), rng.dirichlet([1, 1, 1]))
    E = C.erlang(10 ** rng.uniform(-1, 1), int(rng.integers(1, 12)))
    return C(E.alpha * rng.uniform(0.2, 1.0), E.T)


def java_acph2(m1, m2, m3):
    """Transcription of MomentsACPH2Fit.getParamFactible (Java)."""
    d, c, b = 2 * m1 * m1 - m2, 3 * m2 * m2 - 2 * m1 * m3, 3 * m1 * m2 - m3
    s = math.sqrt(b * b - 6 * c * d)
    if c > 0:
        return (-b + 6 * m1 * d + s) / (b + s), (b - s) / c, (b + s) / c
    return (b - 6 * m1 * d + s) / (-b + s), (b + s) / c, (b - s) / c


class TestACPH2(unittest.TestCase):
    def test_round_trip(self):
        rng = np.random.default_rng(20)
        for _ in range(500):
            p, l1, l2 = rng.uniform(0, 1), *(10 ** rng.uniform(-2, 2, 2))
            m = moments(C([p, 1 - p], [[-l1, l1], [0, -l2]]))
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                assert_matches(self, MomentsACPH2Fit.from_moments(*m).fit(), m)

    def test_matches_java_in_the_interior(self):
        rng = np.random.default_rng(21)
        for _ in range(200):
            p, l1, l2 = rng.uniform(0.1, 0.9), *rng.uniform(0.3, 3, 2)
            m = moments(C([p, 1 - p], [[-l1, l1], [0, -l2]]))
            assert_allclose(MomentsACPH2Fit.parameters(*m), java_acph2(*m), rtol=1e-8)

    def test_scale_invariance(self):
        X = C([0.4, 0.6], [[-3.0, 3.0], [0.0, -0.002]])
        for scale in (1e-3, 1.0, 1e3):
            m = moments(C(X.alpha, X.T / scale))
            assert_matches(self, MomentsACPH2Fit.from_moments(*m).fit(), m)

    def test_corrections_and_errors(self):
        lower, upper = MomentsACPH2Fit.bounds(1.0, 1.8)
        for m3, fixed in ((0.5 * lower, lower), (2 * upper, upper)):
            with self.assertWarns(RuntimeWarning):
                Y = MomentsACPH2Fit.from_moments(1.0, 1.8, m3).fit()
            assert_allclose(moments(Y), [1.0, 1.8, fixed], rtol=1e-8)
        with self.assertRaises(ValueError): 
            MomentsACPH2Fit.from_moments(1.0, 1.2, 2.0).fit()
        with self.assertRaises(ValueError):
            MomentsACPH2Fit.from_moments(-1.0, 1.2, 2.0).fit()

    def test_exponential(self):
        Y = MomentsACPH2Fit.from_moments(2.0, 8.0, 48.0).fit()
        assert_allclose(Y.cdf([0.5, 1, 3]), 1 - np.exp(-np.array([0.5, 1, 3]) / 2))


class TestACPH(unittest.TestCase):
    def test_round_trip_with_minimal_order(self):
        rng = np.random.default_rng(22)
        for order in (2, 3, 4, 5, 6, 8):
            for _ in range(80):
                X = C.coxian(10 ** rng.uniform(-1, 1, order), rng.uniform(0, 1, order - 1))
                m = moments(X)
                fitter = MomentsACPHFit.from_moments(*m)
                Y = fitter.fit()
                assert_matches(self, Y, m)
                self.assertLessEqual(fitter.n, order)
                self.assertEqual(Y.n_phases, fitter.n)
                self.assertAlmostEqual(Y.vec0, 0.0, places=12)

    def test_hyper_exponential_inputs(self):
        rng = np.random.default_rng(23)
        for _ in range(100):
            m = moments(C.hyper_expo(10 ** rng.uniform(-2, 2, 3), rng.dirichlet([1, 1, 1])))
            fitter = MomentsACPHFit.from_moments(*m)
            assert_matches(self, fitter.fit(), m)
            self.assertEqual(fitter.n, 2)

    def test_exponential_with_mass_at_zero(self):
        X = C([0.4], [[-2.0]])
        fitter = MomentsACPHFit.from_moments(*moments(X))
        assert_matches(self, fitter.fit(), moments(X))
        self.assertEqual(fitter.n, 1)

    def test_erlang_needs_its_order(self):
        fitter = MomentsACPHFit.from_moments(*moments(C.erlang(3.0, 5)))
        fitter.fit()
        self.assertEqual(fitter.n, 5)

    def test_not_representable(self):
        for m in ((1.0, 0.9, 1.0), (1.0, 2.0, 1.9)):
            with self.assertRaises(ValueError):
                MomentsACPHFit.from_moments(*m).fit()


class TestECComplete(unittest.TestCase):
    def test_round_trip(self):
        rng = np.random.default_rng(24)
        orders = set()
        for _ in range(600):
            X = random_ph(rng)
            m = moments(X)
            fitter = MomentsECCompleteFit.from_moments(*m)
            assert_matches(self, fitter.fit(), m)
            orders.add(fitter.params.n)
        self.assertTrue({1, 2, 3}.issubset(orders))

    def test_mass_at_zero_is_reproduced(self):
        X = C([0.3], [[-1.5]])
        Y = MomentsECCompleteFit.from_moments(*moments(X)).fit()
        self.assertAlmostEqual(Y.vec0, 0.7, places=12)
        assert_allclose(Y.cdf([0.0, 1.0, 2.0]), X.cdf([0.0, 1.0, 2.0]), atol=1e-12)

    def test_exponential_gives_one_phase(self):
        fitter = MomentsECCompleteFit.from_moments(2.0, 8.0, 48.0)
        Y = fitter.fit()
        self.assertEqual(fitter.params.n, 1)
        self.assertEqual(Y.n_phases, 1)

    def test_not_representable(self):
        with self.assertRaises(ValueError):
            MomentsECCompleteFit.from_moments(1.0, 0.9, 1.0).fit()


class TestECPositive(unittest.TestCase):
    def test_round_trip_without_mass_at_zero(self):
        rng = np.random.default_rng(25)
        kinds = set()
        fitted = 0
        for _ in range(600):
            X = random_ph(rng)
            if X.vec0 > 0:
                continue
            m = moments(X)
            fitter = MomentsECPositiveFit.from_moments(*m)
            try:
                Y = fitter.fit()
            except ValueError:
                n2, n3 = fitter.normalized_moments
                self.assertLess(abs(n2 - 2) + abs(n3 - 3), 0.05)
                continue
            fitted += 1
            assert_matches(self, Y, m, rtol=1e-6)
            self.assertAlmostEqual(Y.vec0, 0.0, places=12)
            kinds.add("mixture" if fitter.p_mix is not None
                      else "convolution" if fitter.lam is not None else "complete")
        self.assertGreater(fitted, 300)
        self.assertEqual(kinds, {"mixture", "convolution", "complete"})

    def test_u0_is_accepted(self):
        m = moments(C.hyper_expo([0.1, 5.0], [0.2, 0.8]))
        Y = MomentsECPositiveFit.from_moments(*m).fit()
        assert_matches(self, Y, m)

    def test_mixture_case_weight_and_rate(self):
        X = C.coxian([2.0, 0.7, 3.0], [0.9, 0.4])
        fitter = MomentsECPositiveFit.from_moments(*moments(X))
        Y = fitter.fit()
        if fitter.p_mix is not None:
            self.assertTrue(0 < fitter.p_mix < 1)
        assert_matches(self, Y, moments(X), rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
