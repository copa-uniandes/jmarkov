"""
test_em_hyper_expo_fit.py

Tests for the EM part of fitter_utils.py, abstract_cont_phase_fitter.py and
em_hyper_expo_fit.py.

Java has no tests for EMHyperExpoFit. The references are a line-by-line
transcription of its EM loop (java_em below, linear scale), closed-form
log-densities, and the recovery of a known hyper-exponential from a large
sample.

Authors: Juanita Carrascal Mendez, Luciana Bacci Tarazona
Advisor: Juan Fernando Perez Bernal
Version: 1.0
"""

import math
import unittest

import numpy as np
import scipy.stats as st
from numpy.testing import assert_allclose

from jmarkov.phase.continuous import DenseContPhaseVar
from jmarkov.phase.fit.abstract_cont_phase_fitter import AbstractContPhaseFitter
from jmarkov.phase.fit.em_hyper_expo_fit import EMHyperExpoFit
from jmarkov.phase.fit.fitter_utils import erlang_log_pdf, mixture_e_step, run_em


def java_em(data, n, max_iter=300, precision=10E-5):
    """Transcription of EMHyperExpoFit.doFitN (Java), including its stopping rule."""
    i = np.arange(n)
    probs = 0.9 * 10.0 ** (-i) / (1 - 10.0 ** (-n))
    rates = 10.0 ** (-i + 1)
    it, lh_new = 0, 0.0
    while True:
        it += 1
        num = probs * rates * np.exp(-np.outer(data, rates))
        p = num / num.sum(axis=1, keepdims=True)
        s, sx = p.sum(axis=0), p.T @ data
        probs, rates = s / data.size, s / sx
        lh_old, lh_new = lh_new, float(np.sum(np.log((probs * rates * np.exp(
            -np.outer(data, rates))).sum(axis=1))))
        if abs(lh_old - lh_new) < precision or it > max_iter:
            return probs, rates, lh_new, it


def sample(rng, size):
    return np.concatenate([rng.exponential(0.5, int(0.7 * size)),
                           rng.exponential(4.0, size - int(0.7 * size))])


class TestEMUtils(unittest.TestCase):
    def test_erlang_log_pdf(self):
        x = np.array([0.1, 0.7, 2.0, 5.0])
        for r, lam in ((1, 2.0), (3, 0.5), (5, 4.0)):
            assert_allclose(erlang_log_pdf(x, r, lam),
                            st.gamma(r, scale=1 / lam).logpdf(x), rtol=1e-12)
        self.assertEqual(erlang_log_pdf([0.0], 1, 3.0)[0], math.log(3.0))
        self.assertEqual(erlang_log_pdf([0.0], 2, 3.0)[0], -math.inf)
        with self.assertRaises(ValueError):
            erlang_log_pdf([1.0], 0, 1.0)

    def test_e_step_against_linear_scale(self):
        x = np.array([0.2, 1.0, 3.0])
        w, lam = np.array([0.3, 0.7]), np.array([2.0, 0.5])
        dens = w * lam * np.exp(-np.outer(x, lam))
        resp, ll = mixture_e_step(np.log(w), np.log(lam) - np.outer(x, lam))
        assert_allclose(resp, dens / dens.sum(axis=1, keepdims=True), rtol=1e-12)
        self.assertAlmostEqual(ll, float(np.log(dens.sum(axis=1)).sum()), places=12)

    def test_e_step_survives_underflow(self):
        lam = np.array([10.0, 12.0])
        resp, ll = mixture_e_step(np.log([0.5, 0.5]), np.log(lam) - np.outer([200.0], lam))
        self.assertTrue(np.all(np.isfinite(resp)) and math.isfinite(ll))
        assert_allclose(resp.sum(axis=1), 1.0)

    def test_run_em_stopping(self):
        res = run_em(lambda k: (k + 1, -1.0 / (k + 1)), 0, tol=1e-3, max_iter=1000)
        self.assertTrue(res.converged)
        self.assertEqual(res.n_iter, len(res.history))
        res = run_em(lambda k: (k + 1, float(k)), 0, tol=1e-3, max_iter=7)
        self.assertFalse(res.converged)
        self.assertEqual(res.n_iter, 7)


class TestContPhaseFitterBase(unittest.TestCase):
    def test_invalid_data(self):
        for bad in ([1.0, -2.0], [1.0, np.inf], []):
            with self.assertRaises(ValueError):
                EMHyperExpoFit(bad)

    def test_moments_from_data_and_from_moments(self):
        from jmarkov.phase.fit.moments_acph2_fit import MomentsACPH2Fit
        data = [0.5, 1.0, 2.5, 4.0]
        f = MomentsACPH2Fit(data)
        for k, m in enumerate((f.m1, f.m2, f.m3), start=1):
            self.assertAlmostEqual(m, float(np.mean(np.array(data) ** k)), places=12)
        g = MomentsACPH2Fit.from_moments(1.0, 3.0, 12.0)
        self.assertIsNone(g.data)
        self.assertEqual(g.normalized_moments, (3.0, 4.0))
        with self.assertRaises(ValueError):
            g.log_likelihood()
        with self.assertRaises(ValueError):
            MomentsACPH2Fit.from_moments(1.0, math.nan, 1.0)
        self.assertTrue(issubclass(MomentsACPH2Fit, AbstractContPhaseFitter))
        self.assertTrue(MomentsACPH2Fit.MOMENT_BASED)
        with self.assertRaises(TypeError):  # EM fitters need data
            EMHyperExpoFit.from_moments(1.0, 3.0, 12.0)
        with self.assertRaises(ValueError):
            EMHyperExpoFit(None)


class TestAgainstJava(unittest.TestCase):
    def setUp(self):
        self.data = sample(np.random.default_rng(10), 2000)

    def test_each_order_matches_the_transcription(self):
        fitter = EMHyperExpoFit(self.data, max_iter=301)  # Java stops at iter > 300
        for n in (1, 2, 3, 4):
            probs, rates, ll, it = java_em(self.data, n)
            res = fitter.fit_order(n)
            self.assertEqual(res.n_iter, it, f"n = {n}")
            assert_allclose(res.probs, probs, rtol=1e-8, atol=1e-12)
            assert_allclose(res.rates, rates, rtol=1e-8)
            self.assertAlmostEqual(res.log_lh, ll, places=7)

    def test_initial_parameters(self):
        for n in (1, 3, 15):
            probs, rates = EMHyperExpoFit.initial_parameters(n)
            self.assertAlmostEqual(probs.sum(), 1.0, places=14)
            assert_allclose(rates, 10.0 ** (1 - np.arange(n)))


class TestFit(unittest.TestCase):
    def setUp(self):
        self.data = sample(np.random.default_rng(11), 20000)
        self.fitter = EMHyperExpoFit(self.data, max_phases=4)
        self.var = self.fitter.fit()

    def test_recovers_the_mixture(self):
        order = np.argsort(self.fitter.rates)
        rates, probs = self.fitter.rates[order], self.fitter.probs[order]
        self.assertGreaterEqual(self.fitter.n, 2)
        self.assertAlmostEqual(probs[0], 0.3, delta=0.03)
        self.assertAlmostEqual(rates[0], 0.25, delta=0.02)
        self.assertAlmostEqual(self.var.expected_value(), self.data.mean(), places=6)

    def test_selection_and_log_likelihood(self):
        lls = [r.log_lh for r in self.fitter.results]
        self.assertEqual(self.fitter.log_lh, max(lls))
        self.assertAlmostEqual(self.fitter.log_likelihood(), self.fitter.log_lh, places=8)
        self.assertAlmostEqual(
            float(np.log(self.var.pdf(self.data)).sum()), self.fitter.log_lh, places=6)
        self.assertIsInstance(self.var, DenseContPhaseVar)

    def test_data_where_java_underflows(self):
        data = np.random.default_rng(12).exponential(200.0, 500)
        fitter = EMHyperExpoFit(data, max_phases=3)
        var = fitter.fit()
        self.assertTrue(math.isfinite(fitter.log_lh))
        self.assertAlmostEqual(var.expected_value(), data.mean(), delta=1e-6 * data.mean())


if __name__ == "__main__":
    unittest.main()
