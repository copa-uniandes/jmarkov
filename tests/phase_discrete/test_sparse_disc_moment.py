"""
test_sparse_disc_moment.py

Tests for the moment methods of SparseDiscPhaseVar.

Every test of test_dense_disc_moment is re-run with the matrix stored sparsely,
once per SciPy sparse API, against the same expected values.

Run with:
    python3 -m unittest test_sparse_disc_moment -v

Authors: Juanita Carrascal Mendez, Luciana Bacci Tarazona
Advisor: Juan Fernando Perez Bernal
Version: 1.0
"""

import unittest

import scipy.sparse as sp

import test_dense_disc_moment as dense
from jmarkov.phase.discrete import SparseDiscPhaseVar


class SparseDiscMomentTest(dense.DenseDiscMomentTest):
    """Mirror of SparseContMomentTest.java (csr_array storage)."""

    @staticmethod
    def make(vector, matrix):
        return SparseDiscPhaseVar(vector, sp.csr_array(matrix))

    def test_storage_is_sparse(self):
        self.assertTrue(sp.issparse(self.var.T))


class SparseDiscMomentTestSpmatrix(SparseDiscMomentTest):
    """Same tests with the legacy csr_matrix API."""

    @staticmethod
    def make(vector, matrix):
        return SparseDiscPhaseVar(vector, sp.csr_matrix(matrix))


if __name__ == "__main__":
    unittest.main()
