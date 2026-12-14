"""
test_cont_phase_var.py

Compatibility tests for DenseContPhaseVar.

Reproduces the tests of jMarkov/test/jphase/DenseContMomentTest.java, to
check that the Python implementation gives the same numerical results as the
original Java implementation of jPhase.

Tolerance used by Java: 1e-5.

Authors: Juanita Carrascal Mendez, Luciana Bacci Tarazona
Advisor: Juan Fernando Perez Bernal
Version: 1.0
"""

import numpy as np
import pytest

from jmarkov.phase.continuous import DenseContPhaseVar


# ============================================================================
# ORIGINAL DATA OF DenseContMomentTest.java
# ============================================================================

# Sub-generator T used by the original jPhase test.
MATRIX = np.array([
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
], dtype=float)


# Initial vector alpha used by the original test.
VECTOR = np.array([
    0.02, 0.04, 0.04, 0.04, 0.08,
    0.08, 0.10, 0.20, 0.04, 0.08, 0.08
], dtype=float)


# Same tolerance as DenseContMomentTest.java.
TOL = 1e-5


# ============================================================================
# HELPERS
# ============================================================================

def create_var():
    """
    Create a new DenseContPhaseVar for each test.

    Equivalent to the setUp() of the Java test:

        var = new DenseContPhaseVar(vector, matrix);

    Copies are used so that the tests can check that the operations do not
    modify MATRIX or VECTOR.
    """
    return DenseContPhaseVar(VECTOR.copy(), MATRIX.copy())


def assert_representation_unchanged(var):
    """
    Check that the operation did not modify alpha or T.

    Reproduces the assertTrue("Matrix changed", ...) and
    assertTrue("Vector changed", ...) that follow each Java test.
    """
    np.testing.assert_allclose(var.alpha, VECTOR, atol=TOL, rtol=0)
    np.testing.assert_allclose(var.T, MATRIX, atol=TOL, rtol=0)


# ============================================================================
# TEST 1: EXPECTED VALUE
# Java: testExpectedValue()
# ============================================================================

def test_dense_expected_value():
    var = create_var()

    calculated = var.expected_value()
    java_expected = 0.786212

    assert calculated == pytest.approx(java_expected, abs=TOL)

    assert_representation_unchanged(var)


# ============================================================================
# TEST 2: VARIANCE
# Java: testVariance()
# ============================================================================

def test_dense_variance():
    var = create_var()

    calculated = var.variance()
    java_expected = 0.908712

    assert calculated == pytest.approx(java_expected, abs=TOL)

    assert_representation_unchanged(var)


# ============================================================================
# TEST 3: CV
# Java: testCV()
#
# IMPORTANT:
# jPhase's CV() actually computes the squared coefficient of variation
# (SCV), not the usual CV; the continuous cv() keeps that behavior for
# compatibility (scv() is an alias).
# ============================================================================

def test_dense_cv():
    var = create_var()

    calculated = var.cv()
    java_expected = 1.470101

    assert calculated == pytest.approx(java_expected, abs=TOL)

    assert_representation_unchanged(var)


# ============================================================================
# TEST 4: SECOND MOMENT
# Java: testMoment2()
# ============================================================================

def test_dense_moment_2():
    var = create_var()

    calculated = var.moment(2)
    java_expected = 1.526841

    assert calculated == pytest.approx(java_expected, abs=TOL)

    assert_representation_unchanged(var)


# ============================================================================
# TEST 5: THIRD MOMENT
# Java: testMoment3()
# ============================================================================

def test_dense_moment_3():
    var = create_var()

    calculated = var.moment(3)
    java_expected = 4.382719

    assert calculated == pytest.approx(java_expected, abs=TOL)

    assert_representation_unchanged(var)


# ============================================================================
# TEST 6: FOURTH MOMENT
# Java: testMoment4()
# ============================================================================

def test_dense_moment_4():
    var = create_var()

    calculated = var.moment(4)
    java_expected = 16.677425

    assert calculated == pytest.approx(java_expected, abs=TOL)

    assert_representation_unchanged(var)