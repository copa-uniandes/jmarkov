"""
test_cont_closure.py

Tests of the closure properties of continuous phase-type distributions.

Translation of
    jMarkov/test/jphase/DenseContClosureTest.java
    jMarkov/test/jphase/SparseContClosureTest.java
(commit 6db8e7b). Both Java files use the same data, so every test runs with
DenseContPhaseVar and with SparseContPhaseVar.

Java tolerances (absolute, maximum norm):
    1.0E-5 in general;
    1.0E-4 in testSumPH (Dense and Sparse) and in Sparse testWaitingQ.

testSumGeom and testSumPH use var2, which has alpha_0 = 0.5. Their expected
values in Java come from formulas that are wrong when alpha_0 > 0, and the
Python implementation corrects them on purpose. Therefore:
  * the comparison with Java's values is marked as an expected failure
    (strict xfail: if they ever matched, the test would turn red);
  * the *_corrected tests check the Python result against the exact
    Laplace-Stieltjes transform of the random sum;
  * the *_alpha0_zero tests check that, with alpha_0 = 0, Python matches
    Java's formula.

Authors: Juanita Carrascal Mendez, Luciana Bacci Tarazona
Advisor: Juan Fernando Perez Bernal
Version: 1.0
"""

import math

import numpy as np
import pytest

from jmarkov.phase.continuous import DenseContPhaseVar, SparseContPhaseVar

TOL = 1.0e-5
TOL_4 = 1.0e-4

MATRIX1 = [[-2, 2],
           [2, -5]]
VECTOR1 = [0.2, 0.4]
MATRIX2 = [[-4, 2, 1],
           [1, -3, 1],
           [2, 1, -5]]
VECTOR2 = [0.1, 0.2, 0.2]                    # alpha_0 = 0.5
MATRIX_D = [[0.76, 0.24],
            [0, 0.76]]
VECTOR_D = [0.15, 0.85]
# varD is a DenseDiscPhaseVar in Java. sum_ph accepts a discrete variable or
# the pair (beta, S); the pair is used here.
VAR_D = (np.array(VECTOR_D, float), np.array(MATRIX_D, float))

CLASSES = [DenseContPhaseVar, SparseContPhaseVar]
IDS = ["Dense", "Sparse"]


def dense(M):
    return M.toarray() if hasattr(M, "toarray") else np.asarray(M)


def max_norm(A, B):
    """Maximum norm of A - B (Java: Matrix.Norm.Maxvalue / Vector.Norm.Infinity)."""
    return float(np.max(np.abs(dense(A) - dense(B))))


def assert_unchanged(var, matrix, vector):
    """Java's assertTrue("Matrix changed") / assertTrue("Vector changed")."""
    assert max_norm(np.asarray(matrix, float), var.T) < TOL, "Matrix changed"
    assert max_norm(np.asarray(vector, float), var.alpha) < TOL, "Vector changed"


def assert_equal_representation(real, calc, tol, what):
    assert max_norm(real.T, calc.T) < tol, f"{what} non equal (Matrix)"
    assert max_norm(real.alpha, calc.alpha) < tol, f"{what} non equal (Vector)"


@pytest.fixture(params=CLASSES, ids=IDS)
def cls(request):
    return request.param


@pytest.fixture
def var1(cls):
    return cls(VECTOR1, MATRIX1)


@pytest.fixture
def var2(cls):
    return cls(VECTOR2, MATRIX2)


# ---------------------------------------------------------------------------
# Tests translated from Java
# ---------------------------------------------------------------------------
def test_sum(cls, var1, var2):                     # Java: testSum
    calc = var1.sum(var2)
    assert type(calc) is cls                       # Java: cast (XxxContPhaseVar)
    real = cls([0.2, 0.4, 0.04, 0.08, 0.08],
               [[-2, 2, 0, 0, 0],
                [2, -5, 0.3, 0.6, 0.6],
                [0, 0, -4, 2, 1],
                [0, 0, 1, -3, 1],
                [0, 0, 2, 1, -5]])
    assert_equal_representation(real, calc, TOL, "Sum of Variables")
    assert_unchanged(var1, MATRIX1, VECTOR1)
    assert_unchanged(var2, MATRIX2, VECTOR2)


def test_min(cls, var1, var2):                     # Java: testMin
    calc = var1.min(var2)
    assert type(calc) is cls
    real = cls([0.02, 0.04, 0.04, 0.04, 0.08, 0.08],
               [[-6, 2, 1, 2, 0, 0],
                [1, -5, 1, 0, 2, 0],
                [2, 1, -7, 0, 0, 2],
                [2, 0, 0, -9, 2, 1],
                [0, 2, 0, 1, -8, 1],
                [0, 0, 2, 2, 1, -10]])
    assert_equal_representation(real, calc, TOL, "Min of Variables")
    assert_unchanged(var1, MATRIX1, VECTOR1)
    assert_unchanged(var2, MATRIX2, VECTOR2)


def test_max(cls, var1, var2):                     # Java: testMax
    calc = var1.max(var2)
    assert type(calc) is cls
    real = cls([0.02, 0.04, 0.04, 0.04, 0.08, 0.08, 0.1, 0.2, 0.04, 0.08, 0.08],
               [[-6, 2, 1, 2, 0, 0, 1, 0, 0, 0, 0],
                [1, -5, 1, 0, 2, 0, 1, 0, 0, 0, 0],
                [2, 1, -7, 0, 0, 2, 2, 0, 0, 0, 0],
                [2, 0, 0, -9, 2, 1, 0, 1, 3, 0, 0],
                [0, 2, 0, 1, -8, 1, 0, 1, 0, 3, 0],
                [0, 0, 2, 2, 1, -10, 0, 2, 0, 0, 3],
                [0, 0, 0, 0, 0, 0, -2, 2, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 2, -5, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, -4, 2, 1],
                [0, 0, 0, 0, 0, 0, 0, 0, 1, -3, 1],
                [0, 0, 0, 0, 0, 0, 0, 0, 2, 1, -5]])
    assert_equal_representation(real, calc, TOL, "Max of Variables")
    assert_unchanged(var1, MATRIX1, VECTOR1)
    assert_unchanged(var2, MATRIX2, VECTOR2)


def test_mix(cls, var1, var2):                     # Java: testMix
    calc = var1.mix(0.2, var2)
    assert type(calc) is cls
    real = cls([0.04, 0.08, 0.08, 0.16, 0.16],
               [[-2, 2, 0, 0, 0],
                [2, -5, 0, 0, 0],
                [0, 0, -4, 2, 1],
                [0, 0, 1, -3, 1],
                [0, 0, 2, 1, -5]])
    assert_equal_representation(real, calc, TOL, "Mix of Variables")
    assert_unchanged(var1, MATRIX1, VECTOR1)
    assert_unchanged(var2, MATRIX2, VECTOR2)


def test_residual(cls, var2):                      # Java: testResidual
    calc = var2.residual_time(2)
    assert type(calc) is cls
    real = cls([0.318884557, 0.472382406, 0.208733037], dense(var2.T))
    assert max_norm(real.alpha, calc.alpha) < TOL, \
        "Residual Time Distribution non equal (Vector)"
    assert_unchanged(var2, MATRIX2, VECTOR2)


def test_eq_residual(cls, var2):                   # Java: testEqResidual
    calc = var2.eq_residual_time()
    assert type(calc) is cls
    real = cls([0.3, 0.45, 0.25], dense(var2.T))
    assert max_norm(real.alpha, calc.alpha) < TOL, \
        "Equilibrium Residual Time Distribution non equal (Vector)"
    assert_unchanged(var2, MATRIX2, VECTOR2)


def test_waiting_q(cls, var2):                     # Java: testWaitingQ
    calc = var2.waiting_q(0.5)
    assert type(calc) is cls
    real = cls([0.15, 0.225, 0.125],
               [[-3.85, 2.225, 1.125],
                [1.15, -2.775, 1.125],
                [2.3, 1.45, -4.75]])
    tol = TOL_4 if cls is SparseContPhaseVar else TOL   # as in each Java file
    assert_equal_representation(real, calc, tol, "Waiting in Queue Distribution")
    assert_unchanged(var2, MATRIX2, VECTOR2)


# testSumGeom and testSumPH: part that must hold (operands unchanged, type).
def test_sum_geom_operands(cls, var2):             # Java: testSumGeom (part 1)
    calc = var2.sum_geom(0.2)
    assert type(calc) is cls
    assert_unchanged(var2, MATRIX2, VECTOR2)


def test_sum_ph_operands(cls, var2):               # Java: testSumPH (part 1)
    calc = var2.sum_ph(VAR_D)
    assert type(calc) is cls
    assert calc.n_phases == 6
    assert_unchanged(var2, MATRIX2, VECTOR2)


# testSumGeom and testSumPH: comparison with Java's expected values.
JAVA_BUG = ("Deliberate difference: Java's values are wrong when alpha_0 > 0 "
            "(var2 has alpha_0 = 0.5). See the *_corrected tests.")


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=JAVA_BUG)
def test_sum_geom_java_values(cls, var2):          # Java: testSumGeom (part 2)
    calc = var2.sum_geom(0.2)
    real = cls([0.1, 0.2, 0.2],
               [[-3.92, 2.16, 1.16],
                [1.08, -2.84, 1.16],
                [2.16, 1.32, -4.68]])
    assert_equal_representation(real, calc, TOL, "Geometric Sum of Variables")


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=JAVA_BUG)
def test_sum_ph_java_values(cls, var2):            # Java: testSumPH (part 2)
    calc = var2.sum_ph(VAR_D)
    real = cls([0.0242, 0.1418, 0.0484, 0.2836, 0.0484, 0.2836],
               [[-3.9387, 0.0312, 2.1226, 0.0624, 1.1226, 0.0624],
                [0.0000, -3.9387, 0.0000, 2.1226, 0.0000, 1.1226],
                [1.0613, 0.0312, -2.8774, 0.0624, 1.1226, 0.0624],
                [0.0000, 1.0613, 0.0000, -2.8774, 0.0000, 1.1226],
                [2.1226, 0.0624, 1.2452, 0.1249, -4.7548, 0.1249],
                [0.0000, 2.1226, 0.0000, 1.2452, 0.0000, -4.7548]])
    assert_equal_representation(real, calc, TOL_4, "Sum of a discrete phase number")


# ---------------------------------------------------------------------------
# Checks of the corrections (not in Java)
# ---------------------------------------------------------------------------
def lst(var, s):
    """Laplace-Stieltjes transform: alpha_0 + alpha (sI - T)^{-1} t."""
    T = dense(var.T)
    return var.vec0 + var.alpha @ np.linalg.solve(s * np.eye(T.shape[0]) - T, var.mat0)


def pgf_dph(beta, S, z):
    """Probability generating function of N ~ DPH(beta, S): beta_0 + z beta (I - zS)^{-1} s."""
    s = 1.0 - S.sum(axis=1)
    return (1.0 - beta.sum()) + z * beta @ np.linalg.solve(np.eye(len(beta)) - z * S, s)


S_POINTS = [0.1, 0.7, 2.0, 10.0]


def test_sum_geom_corrected(var2):
    """E[e^{-sZ}] = G_N(phi(s)) with N geometric on {1, 2, ...}: G(z) = pz/(1-(1-p)z)."""
    p = 0.2
    calc = var2.sum_geom(p)
    for s in S_POINTS:
        phi = lst(var2, s)
        assert lst(calc, s) == pytest.approx(p * phi / (1 - (1 - p) * phi), abs=1e-12)


def test_sum_ph_corrected(var2):
    """E[e^{-sZ}] = G_N(phi(s)) with N ~ DPH(beta, S)."""
    beta, S = VAR_D
    calc = var2.sum_ph(VAR_D)
    for s in S_POINTS:
        assert lst(calc, s) == pytest.approx(pgf_dph(beta, S, lst(var2, s)), abs=1e-12)


def test_sum_geom_alpha0_zero(cls):
    """With alpha_0 = 0, Python matches Java's formula (alpha, T + (1-p) t alpha)."""
    alpha = np.array([0.2, 0.4, 0.4])
    var = cls(alpha, MATRIX2)
    calc = var.sum_geom(0.2)
    java_T = np.asarray(MATRIX2, float) + 0.8 * np.outer(var.mat0, alpha)
    assert max_norm(calc.T, java_T) < 1e-12
    assert max_norm(calc.alpha, alpha) < 1e-12


def test_sum_ph_alpha0_zero(cls):
    """With alpha_0 = 0, Python matches Java's formula (T kron I + t alpha kron S)."""
    alpha = np.array([0.2, 0.4, 0.4])
    var = cls(alpha, MATRIX2)
    beta, S = VAR_D
    calc = var.sum_ph(VAR_D)
    java_T = (np.kron(np.asarray(MATRIX2, float), np.eye(2))
              + np.kron(np.outer(var.mat0, alpha), S))
    assert max_norm(calc.T, java_T) < 1e-12
    assert max_norm(calc.alpha, np.kron(alpha, beta)) < 1e-12


def test_one_phase_analytic():
    """Closed-form case: X = 0 with prob. 0.5, Exp(1) with prob. 0.5; N ~ Geom(0.2).

    P(Z = 0) = G(alpha_0) = 1/6 and E[Z] = E[N] E[X] = 5 * 0.5 = 2.5 (Wald).
    """
    var = DenseContPhaseVar([0.5], [[-1.0]])
    calc = var.sum_geom(0.2)
    assert calc.vec0 == pytest.approx(1 / 6, abs=1e-12)
    assert calc.expected_value() == pytest.approx(2.5, abs=1e-12)
    assert math.isclose(-calc.T[0, 0], 1 / 3, abs_tol=1e-12)
