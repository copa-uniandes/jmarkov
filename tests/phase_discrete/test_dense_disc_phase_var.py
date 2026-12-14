"""
test_dense_disc_phase_var.py

Tests for dense_disc_phase_var.py: dense storage, independent copies and the
abstract contract (new_var, copy). The factories are tested in
test_abstract_disc_phase_var.py together with their closed forms.

Authors: Juanita Carrascal Mendez, Luciana Bacci Tarazona
Advisor: Juan Fernando Perez Bernal
Version: 1.0
"""

import unittest

import numpy as np
import scipy.sparse as sp
from numpy.testing import assert_allclose

from jmarkov.phase.discrete import DenseDiscPhaseVar as D


class TestStorage(unittest.TestCase):
    def test_sparse_input_is_densified(self):
        T = sp.csr_array([[0.5, 0.2], [0.1, 0.6]])
        X = D([0.4, 0.3], T)
        self.assertIsInstance(X.T, np.ndarray)
        self.assertEqual(X.T.dtype, np.float64)
        assert_allclose(X.T, T.toarray(), atol=0.0)

    def test_lists_are_accepted(self):
        X = D([1.0], [[0.25]])
        self.assertAlmostEqual(X.expected_value(), 4 / 3, places=14)


class TestContract(unittest.TestCase):
    def setUp(self):
        self.alpha = np.array([0.4, 0.3])
        self.T = np.array([[0.5, 0.2], [0.1, 0.6]])
        self.X = D(self.alpha, self.T)

    def test_copy_is_equal_and_independent(self):
        Y = self.X.copy()
        self.assertIsInstance(Y, D)
        self.assertEqual(self.X, Y)
        self.assertIsNot(self.X.alpha, Y.alpha)
        self.assertIsNot(self.X.T, Y.T)
        Y.T = [[0.1, 0.1], [0.1, 0.1]]
        assert_allclose(self.X.T, self.T, atol=0.0)

    def test_new_var_builds_the_given_representation(self):
        Y = self.X.new_var([0.5, 0.5, 0.0], np.diag([0.2, 0.3, 0.4]))
        self.assertIsInstance(Y, D)
        self.assertEqual(Y.n_phases, 3)
        assert_allclose(Y.alpha, [0.5, 0.5, 0.0], atol=0.0)

    def test_closure_results_are_dense(self):
        Y = D([1.0], [[0.5]])
        for res in (self.X.sum(Y), self.X.mix(0.3, Y), self.X.min(Y),
                    self.X.max(Y), self.X.sum_ph(Y), self.X.sum_geom(0.4)):
            self.assertIsInstance(res, D)
            self.assertIsInstance(res.T, np.ndarray)


if __name__ == "__main__":
    unittest.main()
