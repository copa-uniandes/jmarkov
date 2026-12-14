"""
test_sparse_disc_prob.py

Tests for the probability methods of SparseDiscPhaseVar.

Discrete counterpart of jMarkov's test/jphase/SparseContProbTest.java. As
in Java, where the Sparse test repeats the Dense one with a
FlexCompRowMatrix, every test of test_dense_disc_prob is re-run here
with the matrix stored sparsely - once per SciPy sparse API (csr_array
and the older csr_matrix) - against the same expected values.

Run with:
    python3 -m unittest test_sparse_disc_prob -v

Authors: Juanita Carrascal Mendez, Luciana Bacci Tarazona
Advisor: Juan Fernando Perez Bernal
Version: 1.0
"""

import unittest

import scipy.sparse as sp

import test_dense_disc_prob as dense
from jmarkov.phase.discrete import SparseDiscPhaseVar


class SparseDiscProbTest(dense.DenseDiscProbTest):
    """Mirror of SparseContProbTest.java (csr_array storage)."""

    @staticmethod
    def make(vector, matrix):
        return SparseDiscPhaseVar(vector, sp.csr_array(matrix))

    def test_storage_is_sparse(self):
        for var in (self.var1, self.var2, self.var3):
            self.assertTrue(sp.issparse(var.T))


class SparseDiscProbTestSpmatrix(SparseDiscProbTest):
    """Same tests with the legacy csr_matrix API."""

    @staticmethod
    def make(vector, matrix):
        return SparseDiscPhaseVar(vector, sp.csr_matrix(matrix))


if __name__ == "__main__":
    unittest.main()
