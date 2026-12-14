"""
test_cont_prob.py

Tests of the probabilities (pdf and cdf) of continuous phase-type
distributions.

Translation of
    jMarkov/test/jphase/DenseContProbTest.java
    jMarkov/test/jphase/SparseContProbTest.java
(commit 6db8e7b). Both Java files use the same data and reference values, so
every test runs with DenseContPhaseVar and with SparseContPhaseVar.

Tolerance: Java's, 1.0E-5 (absolute), at every point.

The loops accumulate x with x += step, as Java does, so the functions are
evaluated at exactly the same points. The extended validation (end of the
file) uses ALL the reference values of the Java arrays, not only those its
loops visit; it is not part of the original tests.

Authors: Juanita Carrascal Mendez, Luciana Bacci Tarazona
Advisor: Juan Fernando Perez Bernal
Version: 1.0
"""

import numpy as np
import pytest

import java_reference_values as ref
from jmarkov.phase.continuous import DenseContPhaseVar, SparseContPhaseVar

TOL = 1.0e-5

MATRIX1 = [[-2, 2],
           [2, -5]]
VECTOR1 = [0.2, 0.4]

MATRIX2 = [
    [-6,  2,  1,  2,  0,   0,  1,  0,  0,  0,  0],
    [ 1, -5,  1,  0,  2,   0,  1,  0,  0,  0,  0],
    [ 2,  1, -7,  0,  0,   2,  2,  0,  0,  0,  0],
    [ 2,  0,  0, -9,  2,   1,  0,  1,  3,  0,  0],
    [ 0,  2,  0,  1, -8,   1,  0,  1,  0,  3,  0],
    [ 0,  0,  2,  2,  1, -10,  2,  0,  0,  3,  0],
    [ 0,  0,  0,  0,  0,   0, -2,  2,  0,  0,  0],
    [ 0,  0,  0,  0,  0,   0,  2, -5,  0,  0,  0],
    [ 0,  0,  0,  0,  0,   0,  0,  0, -4,  2,  1],
    [ 0,  0,  0,  0,  0,   0,  0,  0,  1, -3,  1],
    [ 0,  0,  0,  0,  0,   0,  0,  0,  2,  1, -5],
]
VECTOR2 = [0.2, 0.3, 0.1, 0, 0, 0.1, 0, 0.1, 0, 0, 0]   # alpha_0 = 0.2

MATRIX3 = [[-0.1, 0.09,  0,     0],
           [0,   -0.01,  0.01,  0],
           [0,    0,    -0.01,  0.01],
           [0,    0,     0,    -0.01]]
VECTOR3 = [1, 0, 0, 0]

CLASSES = [DenseContPhaseVar, SparseContPhaseVar]
IDS = ["Dense", "Sparse"]


def dense(M):
    return M.toarray() if hasattr(M, "toarray") else np.asarray(M)


def assert_unchanged(var, matrix, vector):
    """Java's assertTrue("Matrix changed") / assertTrue("Vector changed")."""
    assert np.max(np.abs(np.asarray(matrix, float) - dense(var.T))) < TOL, "Matrix changed"
    assert np.max(np.abs(np.asarray(vector, float) - var.alpha)) < TOL, "Vector changed"


def run_java_loop(var, real_pdf, real_cdf, step, limit):
    """for(int i = 0; x <= limit; i++) { assertEquals(...); x += step; }"""
    x, i = 0.0, 0
    while x <= limit:
        assert var.pdf(x) == pytest.approx(real_pdf[i], abs=TOL), \
            f"Probability Density Function non equal (x = {x})"
        assert var.cdf(x) == pytest.approx(real_cdf[i], abs=TOL), \
            f"Cumulative Probability Function non equal (x = {x})"
        x += step
        i += 1
    return i


@pytest.mark.parametrize("cls", CLASSES, ids=IDS)
def test_prob_1(cls):                              # Java: testProb1
    var = cls(VECTOR1, MATRIX1)
    n = run_java_loop(var, ref.PROB1_PDF, ref.PROB1_CDF, step=0.1, limit=15)
    assert n == 151
    assert_unchanged(var, MATRIX1, VECTOR1)


@pytest.mark.parametrize("cls", CLASSES, ids=IDS)
def test_prob_2(cls):                              # Java: testProb2
    var = cls(VECTOR2, MATRIX2)
    n = run_java_loop(var, ref.PROB2_PDF, ref.PROB2_CDF, step=0.1, limit=1)
    assert n == 11
    assert_unchanged(var, MATRIX2, VECTOR2)


@pytest.mark.parametrize("cls", CLASSES, ids=IDS)
def test_prob_3(cls):                              # Java: testProb3
    var = cls(VECTOR3, MATRIX3)
    n = run_java_loop(var, ref.PROB3_PDF, ref.PROB3_CDF, step=0.25, limit=1)
    assert n == 5
    assert_unchanged(var, MATRIX3, VECTOR3)


# ---------------------------------------------------------------------------
# Extended validation (not in Java): every reference value.
# ---------------------------------------------------------------------------
EXTENDED = [
    ("prob1", VECTOR1, MATRIX1, 0.1, ref.PROB1_PDF, ref.PROB1_CDF),
    ("prob2", VECTOR2, MATRIX2, 0.1, ref.PROB2_PDF, ref.PROB2_CDF),
    ("prob3", VECTOR3, MATRIX3, 0.25, ref.PROB3_PDF, ref.PROB3_CDF),
]


@pytest.mark.parametrize("cls", CLASSES, ids=IDS)
@pytest.mark.parametrize("case", EXTENDED, ids=[c[0] for c in EXTENDED])
def test_all_reference_points(cls, case):
    _, vector, matrix, step, real_pdf, real_cdf = case
    xs, x = [], 0.0
    for _ in range(len(real_pdf)):          # same accumulation as Java's loop
        xs.append(x)
        x += step
    var = cls(vector, matrix)
    pdf = np.asarray(var.pdf(np.array(xs)))
    cdf = np.asarray(var.cdf(np.array(xs)))
    np.testing.assert_allclose(pdf, real_pdf, rtol=0, atol=TOL)
    np.testing.assert_allclose(cdf, real_cdf, rtol=0, atol=TOL)
