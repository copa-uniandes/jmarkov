"""
test_cont_moment.py

Tests of the moments of continuous phase-type distributions.

Translation of
    jMarkov/test/jphase/DenseContMomentTest.java
    jMarkov/test/jphase/SparseContMomentTest.java
(commit 6db8e7b). Both Java files use the same data, so every test runs with
DenseContPhaseVar and with SparseContPhaseVar.

Tolerance: Java's, 1.0E-5 (absolute).

Note: jPhase's CV() returns the SQUARED coefficient of variation (SCV); the
continuous cv() keeps that behavior for compatibility (scv() is an alias).

Authors: Juanita Carrascal Mendez, Luciana Bacci Tarazona
Advisor: Juan Fernando Perez Bernal
Version: 1.0
"""

import numpy as np
import pytest

from jmarkov.phase.continuous import DenseContPhaseVar, SparseContPhaseVar

TOL = 1.0e-5

MATRIX = [
    [-6,  2,  1,  2,  0,   0,  1,  0,  0,  0,  0],
    [ 1, -5,  1,  0,  2,   0,  1,  0,  0,  0,  0],
    [ 2,  1, -7,  0,  0,   2,  2,  0,  0,  0,  0],
    [ 2,  0,  0, -9,  2,   1,  0,  1,  3,  0,  0],
    [ 0,  2,  0,  1, -8,   1,  0,  1,  0,  3,  0],
    [ 0,  0,  2,  2,  1, -10,  0,  2,  0,  0,  3],
    [ 0,  0,  0,  0,  0,   0, -2,  2,  0,  0,  0],
    [ 0,  0,  0,  0,  0,   0,  2, -5,  0,  0,  0],
    [ 0,  0,  0,  0,  0,   0,  0,  0, -4,  2,  1],
    [ 0,  0,  0,  0,  0,   0,  0,  0,  1, -3,  1],
    [ 0,  0,  0,  0,  0,   0,  0,  0,  2,  1, -5],
]
VECTOR = [0.02, 0.04, 0.04, 0.04, 0.08, 0.08, 0.1, 0.2, 0.04, 0.08, 0.08]


def dense(M):
    """Matriz como arreglo denso (las variables Sparse guardan T en CSR)."""
    return M.toarray() if hasattr(M, "toarray") else np.asarray(M)


@pytest.fixture(params=[DenseContPhaseVar, SparseContPhaseVar], ids=["Dense", "Sparse"])
def var(request):
    """Equivalente a setUp(): var = new XxxContPhaseVar(vector, matrix)."""
    return request.param(VECTOR, MATRIX)


def assert_unchanged(var):
    """Equivalente a los assertTrue("Matrix changed"/"Vector changed") de Java."""
    assert np.max(np.abs(np.asarray(MATRIX, float) - dense(var.T))) < TOL, "Matrix changed"
    assert np.max(np.abs(np.asarray(VECTOR, float) - var.alpha)) < TOL, "Vector changed"


def test_expected_value(var):                      # Java: testExpectedValue
    assert var.expected_value() == pytest.approx(0.786212, abs=TOL), "Expected Value non equal"
    assert_unchanged(var)


def test_variance(var):                            # Java: testVariance
    assert var.variance() == pytest.approx(0.908712, abs=TOL), "Variance non equal"
    assert_unchanged(var)


def test_cv(var):                                  # Java: testCV (SCV value)
    assert var.cv() == pytest.approx(1.470101, abs=TOL), "Coefficient of Variance non equal"
    assert_unchanged(var)


def test_moment_2(var):                            # Java: testMoment2
    assert var.moment(2) == pytest.approx(1.526841, abs=TOL), "Second Moment non equal"
    assert_unchanged(var)


def test_moment_3(var):                            # Java: testMoment3
    assert var.moment(3) == pytest.approx(4.382719, abs=TOL), "Third Moment non equal"
    assert_unchanged(var)


def test_moment_4(var):                            # Java: testMoment4
    assert var.moment(4) == pytest.approx(16.677425, abs=TOL), "Fourth Moment non equal"
    assert_unchanged(var)
