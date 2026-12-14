"""
test_sparse_disc_closure.py

Tests for the closure methods of SparseDiscPhaseVar.

The sparse closure tests re-run the dense closure representation and
distribution checks with matrices stored sparsely, once per SciPy sparse API,
against the same expected values.
SparseDiscClosureStorageTest adds what only matters for sparse storage:
results stay sparse, and combining dense and sparse variables follows the
storage type of the variable on which the operation is called.

Run with:
    python3 -m unittest test_sparse_disc_closure -v

Authors: Juanita Carrascal Mendez, Luciana Bacci Tarazona
Advisor: Juan Fernando Perez Bernal
Version: 1.0
"""

import unittest

import numpy as np

import scipy.sparse as sp
from numpy.testing import assert_allclose

import discrete_fixtures as fx
import test_dense_disc_closure as dense
from jmarkov.phase.discrete import DenseDiscPhaseVar
from jmarkov.phase.discrete import SparseDiscPhaseVar


def make_csr_array(vector, matrix):
    return SparseDiscPhaseVar(vector, sp.csr_array(matrix))


def make_csr_matrix(vector, matrix):
    return SparseDiscPhaseVar(vector, sp.csr_matrix(matrix))


class SparseDiscClosureTest(dense.DenseDiscClosureTest):
    """Closure representation tests using csr_array storage."""
    make = staticmethod(make_csr_array)


class SparseDiscClosureTestSpmatrix(dense.DenseDiscClosureTest):
    make = staticmethod(make_csr_matrix)


class SparseDiscClosureDistributionTest(dense.DenseDiscClosureDistributionTest):
    make = staticmethod(make_csr_array)


class SparseDiscClosureDistributionTestSpmatrix(dense.DenseDiscClosureDistributionTest):
    make = staticmethod(make_csr_matrix)


class SparseDiscClosureStorageTest(unittest.TestCase):

    def setUp(self):
        self.dense1 = DenseDiscPhaseVar(*fx.fixture("closure1"))
        self.dense2 = DenseDiscPhaseVar(*fx.fixture("closure2"))
        self.sparse1 = make_csr_array(*fx.fixture("closure1"))
        self.sparse2 = make_csr_array(*fx.fixture("closure2"))
        self.sparseD = make_csr_array(*fx.fixture("closureD"))

    def operations(self, X, Y, D):
        return {
            "sum": X.sum(Y), "min": X.min(Y), "max": X.max(Y),
            "mix": X.mix(fx.MIX_P, Y), "sum_geom": X.sum_geom(fx.SUM_GEOM_P),
            "sum_ph": X.sum_ph(D),
        }

    def test_results_stay_sparse(self):
        for name, res in self.operations(self.sparse1, self.sparse2, self.sparseD).items():
            self.assertIsInstance(res, SparseDiscPhaseVar, name)
            self.assertTrue(sp.issparse(res.T), name)

    def test_storage_follows_the_calling_variable(self):
        for name, res in self.operations(self.dense1, self.sparse2, self.sparseD).items():
            self.assertIsInstance(res, DenseDiscPhaseVar, name)
            self.assertFalse(sp.issparse(res.T), name)
        for name, res in self.operations(self.sparse1, self.dense2, self.sparseD).items():
            self.assertIsInstance(res, SparseDiscPhaseVar, name)
            self.assertTrue(sp.issparse(res.T), name)

    def test_mixed_storage_gives_same_distribution(self):
        all_dense = self.operations(self.dense1, self.dense2,
                                    DenseDiscPhaseVar(*fx.fixture("closureD")))
        mixed = self.operations(self.dense1, self.sparse2, self.sparseD)
        for name in all_dense:
            assert_allclose(mixed[name].pmf(np.arange(31)), all_dense[name].pmf(np.arange(31)),
                            atol=1e-12, err_msg=name)


if __name__ == "__main__":
    unittest.main()
