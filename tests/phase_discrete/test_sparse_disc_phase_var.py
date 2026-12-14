"""
test_sparse_disc_phase_var.py

Tests for sparse_disc_phase_var.py: canonical CSR storage, independent copies,
the abstract contract (new_var, copy) and equivalence with the dense class.

Authors: Juanita Carrascal Mendez, Luciana Bacci Tarazona
Advisor: Juan Fernando Perez Bernal
Version: 1.0
"""

import unittest

import numpy as np
import scipy.sparse as sp
from numpy.testing import assert_allclose

from jmarkov.phase.discrete import DenseDiscPhaseVar as D, SparseDiscPhaseVar as S


class TestStorage(unittest.TestCase):
    def setUp(self):
        self.alpha = np.array([0.4, 0.3])
        self.T = np.array([[0.5, 0.2], [0.1, 0.6]])

    def test_every_input_is_stored_as_canonical_csr_array(self):
        for api in (np.asarray, sp.csr_matrix, sp.csr_array, sp.csc_matrix,
                    sp.csc_array, sp.coo_matrix, sp.lil_matrix):
            X = S(self.alpha, api(self.T))
            stored = X._T
            self.assertIsInstance(stored, sp.csr_array, api.__name__)
            self.assertTrue(stored.has_sorted_indices)
            assert_allclose(stored.toarray(), self.T, atol=0.0)

    def test_explicit_zeros_and_duplicates_are_removed(self):
        T = sp.coo_array((np.array([0.3, 0.2, 0.0, 0.1]),
                          (np.array([0, 0, 1, 1]), np.array([0, 0, 0, 1]))),
                         shape=(2, 2))
        X = S([1.0, 0.0], T)
        self.assertEqual(X._T.nnz, 2)
        assert_allclose(X._T.toarray(), [[0.5, 0.0], [0.0, 0.1]], atol=0.0)

    def test_matrix_property_returns_a_copy(self):
        X = S(self.alpha, self.T)
        M = X.T
        M[0, 0] = 0.9
        self.assertEqual(X.T[0, 0], 0.5)

    def test_no_buffer_shared_with_the_caller(self):
        T = sp.csr_array(self.T)
        X = S(self.alpha, T)
        T.data[0] = 0.9
        self.assertEqual(X.T[0, 0], 0.5)


class TestContract(unittest.TestCase):
    def setUp(self):
        self.X = S([0.4, 0.3], [[0.5, 0.2], [0.1, 0.6]])

    def test_copy(self):
        Y = self.X.copy()
        self.assertIsInstance(Y, S)
        self.assertEqual(self.X, Y)
        self.assertIsNot(self.X._T, Y._T)
        self.assertFalse(np.shares_memory(self.X._T.data, Y._T.data))

    def test_new_var_keeps_the_storage_type(self):
        Y = self.X.new_var([1.0, 0.0, 0.0], np.diag([0.5, 0.5, 0.5]))
        self.assertIsInstance(Y, S)
        self.assertIsInstance(Y._T, sp.csr_array)
        self.assertEqual(Y.n_phases, 3)

    def test_closures_with_a_dense_operand_stay_sparse(self):
        Dv = D([0.6, 0.4], [[0.3, 0.3], [0.0, 0.5]])
        for res in (self.X.sum(Dv), self.X.mix(0.3, Dv), self.X.min(Dv),
                    self.X.max(Dv), self.X.sum_ph(Dv), self.X.sum_geom(0.4)):
            self.assertIsInstance(res, S)
            self.assertIsInstance(res._T, sp.csr_array)


class TestSparseVsDense(unittest.TestCase):
    """Both storage formats give the same numbers up to rounding."""

    def setUp(self):
        alpha = np.array([0.4, 0.3, 0.2])
        T = np.array([[0.5, 0.2, 0.0],
                      [0.1, 0.6, 0.1],
                      [0.0, 0.0, 0.4]])
        self.dense, self.sparse = D(alpha, T), S(alpha, T)

    def test_scalar_methods(self):
        for name in ("expected_value", "variance", "std_deviation", "cv", "scv",
                     "median"):
            self.assertAlmostEqual(getattr(self.dense, name)(),
                                   getattr(self.sparse, name)(), places=12, msg=name)
        for k in (1, 2, 3, 4):
            self.assertAlmostEqual(self.dense.moment(k), self.sparse.moment(k), places=10)
            self.assertAlmostEqual(self.dense.factorial_moment(k),
                                   self.sparse.factorial_moment(k), places=10)
        self.assertEqual(self.dense.vec0, self.sparse.vec0)
        assert_allclose(self.dense.mat0, self.sparse.mat0, atol=1e-15)

    def test_vectorized_methods(self):
        k = np.arange(-2, 40)
        for name in ("pmf", "cdf", "survival", "loss_function_1", "loss_function_2"):
            assert_allclose(getattr(self.dense, name)(k), getattr(self.sparse, name)(k),
                            atol=1e-13, err_msg=name)
        p = [0.1, 0.25, 0.5, 0.75, 0.9, 0.99]
        self.assertEqual(self.dense.quantile(p).tolist(), self.sparse.quantile(p).tolist())

    def test_equality_across_storage_formats(self):
        self.assertEqual(self.dense, self.sparse)


class TestLargeSparseMatrix(unittest.TestCase):
    """A large bidiagonal matrix, the case sparse storage is meant for."""

    def test_bidiagonal_chain(self):
        n, stay, forward = 2000, 0.4, 0.5
        T = sp.diags_array([np.full(n, stay), np.full(n - 1, forward)],
                           offsets=[0, 1], format="csr")
        alpha = np.zeros(n)
        alpha[0] = 1.0
        X = S(alpha, T)
        self.assertLess(X._T.nnz, 2 * n)
        reference = np.linalg.solve(np.eye(n) - T.toarray(), np.ones(n))[0]
        self.assertAlmostEqual(X.expected_value(), reference, places=9)
        self.assertAlmostEqual(X.pmf(np.arange(400)).sum() + X.survival(399), 1.0,
                               places=12)


if __name__ == "__main__":
    unittest.main()
