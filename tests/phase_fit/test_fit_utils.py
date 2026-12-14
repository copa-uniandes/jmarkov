"""
test_fit_utils.py

Tests for the helpers shared by the continuous and discrete fitters:
the sample moments and the order-two
solution of fitter_utils.py. The order-two solution is checked in
both cases: discrete (ADPH(2), factorial moments) and continuous (ACPH(2),
raw moments), each by recovering the moments of random representations.

Authors: Juanita Carrascal Mendez, Luciana Bacci Tarazona
Advisor: Juan Fernando Perez Bernal
Version: 1.0
"""

import math
import unittest
import warnings

import numpy as np
from numpy.testing import assert_allclose

from jmarkov.phase.discrete import DenseDiscPhaseVar
from jmarkov.phase.fit.fitter_utils import (ceil_tol, factorial_moment_k, floor_tol,
                                            power_moment_k, sqrt_tol)
from jmarkov.phase.fit.fitter_utils import clip_to_bounds, solve_order2


def acph2_raw_moments(p, l1, l2):
    """E[X^k] = k! alpha (-A)^(-k) 1 for alpha = [p, 1-p], A = [[-l1, l1], [0, -l2]]."""
    alpha = np.array([p, 1 - p])
    U = np.linalg.inv(-np.array([[-l1, l1], [0.0, -l2]]))
    return [math.factorial(k) * alpha @ np.linalg.matrix_power(U, k) @ np.ones(2)
            for k in (1, 2, 3)]


class TestSampleMoments(unittest.TestCase):
    def test_power_moment(self):
        data = [0.5, 1.0, 2.5, 4.0]
        for k in (1, 2, 3, 5):
            self.assertAlmostEqual(power_moment_k(data, k),
                                   np.mean(np.array(data) ** k), places=12)

    def test_factorial_moment(self):
        data = [0, 1, 2, 3, 5, 5, 8]
        for k in (1, 2, 3):
            expected = np.mean([math.prod(x - j for j in range(k)) for x in data])
            self.assertAlmostEqual(factorial_moment_k(data, k), expected, places=12)

    def test_invalid_input(self):
        for f in (power_moment_k, factorial_moment_k):
            with self.assertRaises(ValueError):
                f([1, 2], 0)
            with self.assertRaises(TypeError):
                f([1, 2], 1.0)
            with self.assertRaises(ValueError):
                f([], 1)


class TestRoundingWithTolerance(unittest.TestCase):
    def test_floor_and_ceil(self):
        self.assertEqual(floor_tol(2.9999999, 1e-6), 3)
        self.assertEqual(floor_tol(2.5, 1e-6), 2)
        self.assertEqual(floor_tol(-1.5, 1e-6), -2)   # Java truncates to -1
        self.assertEqual(ceil_tol(3.0000001, 1e-6), 3)
        self.assertEqual(ceil_tol(2.5, 1e-6), 3)
        self.assertEqual(ceil_tol(-1.5, 1e-6), -1)

    def test_sqrt(self):
        self.assertEqual(sqrt_tol(-1e-12, 1e-9), 0.0)
        self.assertAlmostEqual(sqrt_tol(4.0, 1e-9), 2.0)
        with self.assertRaises(ValueError):
            sqrt_tol(-1.0, 1e-9)


class TestSolveOrder2(unittest.TestCase):
    def test_continuous_acph2_is_recovered(self):
        rng = np.random.default_rng(5)
        for _ in range(300):
            p, l1, l2 = rng.uniform(0, 1), *rng.uniform(0.1, 5, 2)
            m1, m2, m3 = acph2_raw_moments(p, l1, l2)
            q, r1, r2 = solve_order2(m1, 3 * m1 * m2 - m3, 3 * m2 * m2 - 2 * m1 * m3,
                                     2 * m1 * m1 - m2)
            assert_allclose(acph2_raw_moments(q, r1, r2), [m1, m2, m3], rtol=1e-7)

    def test_discrete_adph2_is_recovered(self):
        rng = np.random.default_rng(6)
        for _ in range(300):
            p, b1, b2 = rng.uniform(0, 1), *rng.uniform(0.01, 1, 2)
            X = DenseDiscPhaseVar([p, 1 - p], [[1 - b1, b1], [0, 1 - b2]])
            f1, f2, f3 = (X.factorial_moment(k) for k in (1, 2, 3))
            q, r1, r2 = solve_order2(f1, 3 * f1 * f2 - 6 * (f1 + f2 - f1 * f1) - f3,
                                     3 * f2 * f2 - 2 * f1 * f3, 2 * f1 * f1 - 2 * f1 - f2)
            Y = DenseDiscPhaseVar([q, 1 - q], [[1 - r1, r1], [0, 1 - r2]])
            assert_allclose([Y.factorial_moment(k) for k in (1, 2, 3)], [f1, f2, f3],
                            rtol=1e-7)

    def test_degenerate_case_has_one_phase(self):
        self.assertEqual(solve_order2(2.0, 3 * 2 * 8 - 48, 0.0, 0.0), (0.0, 0.5, 0.5))


class TestClipToBounds(unittest.TestCase):
    def test_inside_and_rounding(self):
        self.assertEqual(clip_to_bounds(5.0, 1.0, 10.0), 5.0)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self.assertEqual(clip_to_bounds(10.0 + 1e-12, 1.0, 10.0), 10.0)

    def test_outside_warns(self):
        with self.assertWarns(RuntimeWarning):
            self.assertEqual(clip_to_bounds(0.5, 1.0, 10.0), 1.0)
        with self.assertWarns(RuntimeWarning):
            self.assertEqual(clip_to_bounds(20.0, 1.0, 10.0), 10.0)
        self.assertEqual(clip_to_bounds(20.0, 1.0, math.inf), 20.0)


if __name__ == "__main__":
    unittest.main()
