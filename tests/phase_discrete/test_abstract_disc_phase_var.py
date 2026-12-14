"""
test_abstract_disc_phase_var.py

Tests for abstract_disc_phase_var.py through DenseDiscPhaseVar (the abstract
class cannot be instantiated on its own).

The file covers distributions with a closed form (geometric and negative
binomial; Neuts 1981, Latouche & Ramaswami 1999), internal consistency between
methods, brute-force sums over the support, constructor validation, the
read-only representation, vectorized evaluation, quantiles, loss functions and
equality.

Authors: Juanita Carrascal Mendez, Luciana Bacci Tarazona
Advisor: Juan Fernando Perez Bernal
Version: 1.0
"""

import math
import unittest
from math import comb

import numpy as np
import scipy.sparse as sp
from numpy.testing import assert_allclose

from jmarkov.phase.discrete import AbstractDiscPhaseVar, DenseDiscPhaseVar as D


def brute_force(X, k_max=2000):
    """pmf on 0..k_max computed by propagating alpha T^k by hand."""
    T = np.asarray(X.T.todense() if sp.issparse(X.T) else X.T)
    t = 1.0 - T.sum(axis=1)
    pmf = np.zeros(k_max + 1)
    pmf[0] = 1.0 - X.alpha.sum()
    v = np.array(X.alpha, dtype=float)
    for k in range(1, k_max + 1):
        pmf[k] = v @ t
        v = v @ T
    return pmf


class TestGeometricAnalytic(unittest.TestCase):
    """Geometric(0.5) on {1, 2, ...}: closed form for every quantity."""

    def setUp(self):
        self.p = 0.5
        self.X = D.geom(self.p)

    def test_moments(self):
        p = self.p
        self.assertAlmostEqual(self.X.expected_value(), 1 / p, places=12)
        self.assertAlmostEqual(self.X.variance(), (1 - p) / p ** 2, places=12)
        self.assertAlmostEqual(self.X.moment(2), (2 - p) / p ** 2, places=12)
        self.assertAlmostEqual(self.X.factorial_moment(2), 2 * (1 - p) / p ** 2,
                               places=12)
        self.assertAlmostEqual(self.X.scv(), 1 - p, places=12)
        self.assertAlmostEqual(self.X.cv(), math.sqrt(1 - p), places=12)

    def test_pmf_cdf_survival(self):
        k = np.arange(1, 15)
        assert_allclose(self.X.pmf(k), (1 - self.p) ** (k - 1) * self.p, atol=1e-14)
        assert_allclose(self.X.cdf(k), 1 - (1 - self.p) ** k, atol=1e-14)
        assert_allclose(self.X.survival(k), (1 - self.p) ** k, atol=1e-14)
        self.assertEqual(self.X.pmf(0), 0.0)

    def test_quantile_matches_direct_search(self):
        # Java's Newton iteration returns 0.0 for p = 0.9, 0.95 and 0.99.
        for p_order in (0.5, 0.75, 0.9, 0.95, 0.99):
            reference = next(k for k in range(1, 1000)
                             if self.X.cdf(k) >= p_order - 1e-12)
            self.assertEqual(self.X.quantile(p_order), reference)

    def test_quantile_of_one_is_infinite(self):
        self.assertEqual(self.X.quantile(1.0), math.inf)

    def test_median(self):
        self.assertEqual(self.X.median(), self.X.quantile(0.5))


class TestNegativeBinomialAnalytic(unittest.TestCase):
    """Negative binomial (r = 3, p = 0.4): three geometric phases in series."""

    def setUp(self):
        self.r, self.p = 3, 0.4
        self.X = D.negative_binomial(self.p, self.r)

    def test_mean_and_variance(self):
        r, p = self.r, self.p
        self.assertAlmostEqual(self.X.expected_value(), r / p, places=10)
        self.assertAlmostEqual(self.X.variance(), r * (1 - p) / p ** 2, places=10)

    def test_pmf_matches_formula(self):
        r, p = self.r, self.p
        k = np.arange(r, r + 15)
        expected = [comb(int(i) - 1, r - 1) * p ** r * (1 - p) ** (int(i) - r)
                    for i in k]
        assert_allclose(self.X.pmf(k), expected, atol=1e-13)
        assert_allclose(self.X.pmf([0, 1, 2]), 0.0, atol=0.0)

    def test_degenerate_case_has_finite_quantile(self):
        X = D.negative_binomial(1.0, 4)  # N = 4 almost surely
        self.assertEqual(X.quantile(1.0), 4)
        self.assertAlmostEqual(X.variance(), 0.0, places=12)


class TestFactories(unittest.TestCase):
    def test_geom_is_negative_binomial_of_order_one(self):
        self.assertEqual(D.geom(0.3), D.negative_binomial(0.3, 1))

    def test_invalid_parameters(self):
        for bad in (0.0, -0.1, 1.5):
            with self.assertRaises(ValueError):
                D.geom(bad)
        with self.assertRaises(ValueError):
            D.negative_binomial(0.5, 0)
        with self.assertRaises(TypeError):
            D.negative_binomial(0.5, 2.0)

    def test_from_var_copies_a_sparse_variable(self):
        from jmarkov.phase.discrete import SparseDiscPhaseVar
        S = SparseDiscPhaseVar([0.4, 0.3], [[0.5, 0.2], [0.1, 0.6]])
        X = D.from_var(S)
        self.assertIsInstance(X.T, np.ndarray)
        self.assertEqual(X, S)
        with self.assertRaises(TypeError):
            D.from_var("not a variable")


class TestBruteForce(unittest.TestCase):
    """Every distribution function against a hand-propagated chain."""

    def setUp(self):
        self.X = D([0.4, 0.3, 0.2], [[0.5, 0.2, 0.0],
                                     [0.1, 0.6, 0.1],
                                     [0.0, 0.3, 0.4]])
        self.pmf = brute_force(self.X)

    def test_pmf_cdf_survival(self):
        k = np.arange(60)
        assert_allclose(self.X.pmf(k), self.pmf[:60], atol=1e-14)
        assert_allclose(self.X.cdf(k), np.cumsum(self.pmf)[:60], atol=1e-13)
        assert_allclose(self.X.survival(k), 1 - np.cumsum(self.pmf)[:60], atol=1e-13)

    def test_moments_against_sums(self):
        k = np.arange(self.pmf.size)
        for order in (1, 2, 3, 4):
            self.assertAlmostEqual(self.X.moment(order),
                                   float(np.sum(k ** order * self.pmf)), places=8)
        falling = k * (k - 1) * (k - 2)
        self.assertAlmostEqual(self.X.factorial_moment(3),
                               float(np.sum(falling * self.pmf)), places=8)

    def test_loss_functions_against_sums(self):
        k = np.arange(self.pmf.size)
        for x in (-3, -1, 0, 1, 4, 10):
            y = np.maximum(k - x, 0)
            self.assertAlmostEqual(self.X.loss_function_1(x),
                                   float(np.sum(y * self.pmf)), places=10)
            self.assertAlmostEqual(self.X.loss_function_2(x),
                                   float(np.sum(y * (y + 1) / 2 * self.pmf)), places=9)

    def test_loss_functions_at_zero(self):
        m1 = self.X.expected_value()
        self.assertAlmostEqual(self.X.loss_function_1(0), m1, places=12)
        self.assertAlmostEqual(self.X.loss_function_2(0),
                               (self.X.factorial_moment(2) + 2 * m1) / 2, places=12)

    def test_second_loss_is_sum_of_first(self):
        # L2(k) = sum_{j >= k} L1(j)
        tail = self.X.loss_function_1(np.arange(3, 2000)).sum()
        self.assertAlmostEqual(self.X.loss_function_2(3), tail, places=9)


class TestVectorizedEvaluation(unittest.TestCase):
    def setUp(self):
        self.X = D([0.4, 0.3], [[0.5, 0.2], [0.1, 0.6]])

    def test_shapes_and_types(self):
        self.assertIsInstance(self.X.pmf(3), float)
        self.assertIsInstance(self.X.quantile(0.5), int)
        grid = np.array([[0, 1], [5, 2]])
        for method in ("pmf", "cdf", "survival", "loss_function_1", "loss_function_2"):
            out = getattr(self.X, method)(grid)
            self.assertEqual(out.shape, grid.shape)
            for i in range(2):
                for j in range(2):
                    self.assertAlmostEqual(out[i, j],
                                           getattr(self.X, method)(int(grid[i, j])),
                                           places=14)

    def test_unsorted_and_repeated_points(self):
        k = [7, 0, 3, 7, 1]
        assert_allclose(self.X.pmf(k), [self.X.pmf(i) for i in k], atol=0.0)

    def test_negative_points(self):
        self.assertEqual(self.X.pmf(-2), 0.0)
        self.assertEqual(self.X.cdf(-2), 0.0)
        self.assertEqual(self.X.survival(-1), 1.0)

    def test_large_index(self):
        # Repeated squaring for big jumps agrees with the closed form.
        G = D.geom(0.001)
        self.assertAlmostEqual(G.survival(5000), 0.999 ** 5000, places=14)

    def test_integer_valued_floats_accepted_others_rejected(self):
        self.assertEqual(self.X.pmf(3.0), self.X.pmf(3))
        with self.assertRaises(ValueError):
            self.X.pmf(2.5)
        with self.assertRaises(TypeError):
            self.X.pmf(True)

    def test_prob(self):
        # Convention: P(a < N <= b) = F(b) - F(a); zero when b <= a.
        self.assertAlmostEqual(self.X.prob(2, 5), self.X.cdf(5) - self.X.cdf(2),
                               places=14)
        self.assertEqual(self.X.prob(5, 5), 0.0)
        self.assertEqual(self.X.prob(5, 2), 0.0)
        assert_allclose(self.X.prob([0, 1], 4),
                        [self.X.prob(0, 4), self.X.prob(1, 4)], atol=0.0)

    def test_quantile_vector(self):
        q = self.X.quantile([0.1, 0.5, 0.9])
        self.assertEqual(q.dtype, np.int64)
        self.assertEqual(q.tolist(), [self.X.quantile(p) for p in (0.1, 0.5, 0.9)])
        with self.assertRaises(ValueError):
            self.X.quantile(1.2)


class TestMassAtZero(unittest.TestCase):
    def setUp(self):
        self.X = D([0.5, 0.2], [[0.3, 0.2], [0.1, 0.6]])

    def test_vec0_and_mat0(self):
        self.assertAlmostEqual(self.X.vec0, 0.3, places=14)
        self.assertAlmostEqual(self.X.pmf(0), 0.3, places=14)
        assert_allclose(self.X.mat0, [0.5, 0.3], atol=1e-14)

    def test_quantile_below_mass_at_zero(self):
        self.assertEqual(self.X.quantile(0.0), 0)
        self.assertEqual(self.X.quantile(0.3), 0)
        self.assertGreater(self.X.quantile(0.31), 0)

    def test_moment_zero_is_one(self):
        self.assertEqual(self.X.moment(0), 1.0)
        self.assertEqual(self.X.factorial_moment(0), 1.0)
        with self.assertRaises(ValueError):
            self.X.moment(-1)


class TestConstructorValidation(unittest.TestCase):
    def test_rejects_non_square_matrix(self):
        with self.assertRaises(ValueError):
            D([1.0, 0.0], np.zeros((2, 3)))

    def test_rejects_closed_class(self):
        # Phase 0 never leaves itself: absorption is not certain.
        with self.assertRaises(ValueError):
            D([1.0, 0.0], [[1.0, 0.0], [0.5, 0.4]])
        with self.assertRaises(ValueError):
            D([1.0, 0.0], sp.csr_array(np.array([[1.0, 0.0], [0.5, 0.4]])))

    def test_rejects_invalid_alpha_and_entries(self):
        with self.assertRaises(ValueError):
            D([-0.1, 1.1], [[0.5, 0.0], [0.0, 0.5]])
        with self.assertRaises(ValueError):
            D([0.7, 0.4], [[0.5, 0.0], [0.0, 0.5]])
        with self.assertRaises(ValueError):
            D([1.0, 0.0], [[0.5, -0.1], [0.0, 0.5]])
        with self.assertRaises(ValueError):
            D([1.0, 0.0], [[0.6, 0.5], [0.0, 0.5]])

    def test_rejects_wrong_length(self):
        with self.assertRaises(ValueError):
            D([1.0], [[0.5, 0.0], [0.0, 0.5]])

    def test_constructor_copies_its_inputs(self):
        alpha = np.array([1.0, 0.0])
        T = np.array([[0.5, 0.2], [0.0, 0.5]])
        X = D(alpha, T)
        mean = X.expected_value()
        alpha[0], T[0, 0] = 0.1, 0.7
        self.assertEqual(X.expected_value(), mean)

    def test_validate_false_skips_checks(self):
        X = D([1.0], [[1.0]], validate=False)
        self.assertEqual(X.n_phases, 1)


class TestRepresentationAccess(unittest.TestCase):
    def setUp(self):
        self.X = D([0.4, 0.3], [[0.5, 0.2], [0.1, 0.6]])

    def test_internal_arrays_are_read_only(self):
        with self.assertRaises(ValueError):
            self.X.alpha[0] = 0.9
        with self.assertRaises(ValueError):
            self.X.T[0, 0] = 0.9

    def test_assignment_is_validated(self):
        self.X.alpha = [0.1, 0.1]
        self.assertAlmostEqual(self.X.vec0, 0.8, places=14)
        with self.assertRaises(ValueError):
            self.X.T = [[1.0, 0.0], [0.0, 1.0]]
        self.X.set_representation([1.0], [[0.25]])
        self.assertEqual(self.X.n_phases, 1)
        self.assertAlmostEqual(self.X.expected_value(), 4 / 3, places=14)

    def test_text(self):
        self.assertEqual(self.X.label(), "DPH - 2 Phases")
        self.assertIn("Matrix T", self.X.description())
        self.assertIn("E[N]", self.X.description(include_stats=True))
        self.assertEqual(repr(self.X), "DenseDiscPhaseVar(n_phases=2)")


class TestEquality(unittest.TestCase):
    def test_copy_is_equal_but_independent(self):
        X = D([0.4, 0.3], [[0.5, 0.2], [0.1, 0.6]])
        Y = X.copy()
        self.assertEqual(X, Y)
        self.assertIsNot(X.alpha, Y.alpha)
        Y.alpha = [0.1, 0.1]
        self.assertNotEqual(X, Y)

    def test_unhashable(self):
        # Variables are mutable through the validated setters.
        with self.assertRaises(TypeError):
            hash(D.geom(0.5))

    def test_allclose(self):
        X = D([0.4, 0.3], [[0.5, 0.2], [0.1, 0.6]])
        Y = D([0.4 + 1e-13, 0.3], [[0.5, 0.2], [0.1, 0.6]])
        self.assertNotEqual(X, Y)
        self.assertTrue(X.allclose(Y))

    def test_abstract_class_cannot_be_instantiated(self):
        with self.assertRaises(TypeError):
            AbstractDiscPhaseVar([1.0], [[0.5]])


if __name__ == "__main__":
    unittest.main()
