"""
jmarkov/phase/fit/moments_acph_fit.py

Three-moment matching with an acyclic continuous phase-type distribution of
minimal order, following Bobbio, Horvath and Telek (2005).
Java: jphase.fit.MomentsACPHFit.

With the normalized moments n2 = m2 / m1^2 and n3 = m3 / (m1 m2), the method
uses the smallest order n whose region contains (n2, n3) and fits one of two
structures with n phases:

  1. (n2 <= n / (n - 1) or n3 <= 2 n2 - 1) with probability p an Erlang of
     n - 1 phases and rate mu, followed by an exponential of rate lam; with
     probability 1 - p only the exponential.
  2. With probability p an exponential of rate lam followed by
     the Erlang; with probability 1 - p only the Erlang.

Authors: Juanita Carrascal Mendez, Luciana Bacci Tarazona
Advisor: Juan Fernando Perez Bernal
Version: 1.0
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
from scipy.optimize import brentq

from ..continuous.dense_cont_phase_var import DenseContPhaseVar
from .abstract_cont_phase_fitter import AbstractContPhaseFitter

__all__ = ["MomentsACPHFit"]


class MomentsACPHFit(AbstractContPhaseFitter):
    """
    Moment matching with a minimal-order ACPH (Bobbio, Horvath and Telek, 2005).

    Build it from data, MomentsACPHFit(data), or from the raw moments,
    MomentsACPHFit.from_moments(m1, m2, m3); fit() returns a
    DenseContPhaseVar and stores the order in n.
    """

    MOMENT_BASED = True

    #: Largest order searched (Java: 100).
    MAX_ORDER = 100
    #: Relative tolerance for the exponential case n3 = 3/2 n2.
    RTOL = 1e-9

    n: Optional[int] = None

    def fit(self) -> DenseContPhaseVar:
        """Return the fitted minimal-order ACPH."""
        n2, n3 = self.normalized_moments
        if self.m1 <= 0:
            raise ValueError(f"First moment not representable: {self.m1} <= 0.")
        self.n = n = self.order(n2, n3)
        if n == 1:
            # Exponential with mass 1 - 2/n2 at zero. 
            # Changes: Java uses the rate 1/m1, which matches the mean only when n2 = 2;
            # here the rate is 2 / (n2 m1) to match the mean for every n2 >= 2.
            q = 2.0 / n2
            self.var = DenseContPhaseVar([q], [[-q / self.m1]])
        elif n2 <= n / (n - 1.0) or n3 <= 2.0 * n2 - 1.0:
            self.var = self._erlang_then_expo(n, n2, n3)
        else:
            self.var = self._expo_then_erlang(n, n2, n3)
        return self.var

    # -----------------------------------------------------------------------------
    # Minimal Order (Java: getSize)
    # -----------------------------------------------------------------------------

    @classmethod
    def order(cls, n2: float, n3: float) -> int:
        """
        Smallest order n whose ACPH region contains (n2, n3).

        Raises ValueError if n3 <= n2 or n2 <= 1 (Java prints a message and
        fit() returns null) or if more than MAX_ORDER phases are needed (Java
        then continues with n = 101).

        Changes: 
        In Java, the bounds l_n and u_n are evaluated even where their square roots
        are of negative numbers and relies on NaN comparisons being false 
        Here, each bound is evaluated only in the case that uses it.
        """
        if n3 <= n2 or n2 <= 1.0:
            raise ValueError(f"The normalized moments (n2, n3) = ({n2}, {n3}) are "
                             f"not representable by a PH distribution.")
        if n2 >= 2.0 and abs(n3 - 1.5 * n2) <= cls.RTOL * n3:
            return 1
        tol = cls.RTOL * n3  # distributions on a border (e.g. the Erlang) stay inside
        for n in range(2, cls.MAX_ORDER + 1):
            if n2 < 1.0 + 1.0 / n - cls.RTOL:
                continue
            if n2 < (n + 4.0) / (n + 1.0):
                inside = n3 >= cls._lower_bound(n, n2) - tol
            else:
                inside = n3 > (n + 1.0) * n2 / n
            if inside and (n2 > n / (n - 1.0) or n3 <= cls._upper_bound(n, n2) + tol):
                return n
        raise ValueError(f"(n2, n3) = ({n2}, {n3}) needs more than "
                         f"{cls.MAX_ORDER} phases.")

    @staticmethod
    def _sqrt(x: float) -> float:
        """Square root; nan for clearly negative x (Java's NaN), 0 for rounding."""
        if x < 0.0:
            return 0.0 if x > -1e-12 else math.nan
        return math.sqrt(x)

    @classmethod
    def _upper_bound(cls, n: int, n2: float) -> float:
        return (2.0 * (n - 2) * (n * n2 - n - 1)
                * cls._sqrt(1.0 + n * (n2 - 2.0) / (n - 1))
                + (n + 2) * (3.0 * n * n2 - 2 * n - 2)) / (n * n * n2)

    @classmethod
    def _lower_bound(cls, n: int, n2: float) -> float:
        pn = ((n + 1) * (n2 - 2.0) / (3.0 * n2 * (n - 1))
              * (-2.0 * math.sqrt(n + 1) / cls._sqrt(4.0 * (n + 1) - 3.0 * n * n2) - 1.0))
        an = (n2 - 2.0) / (pn * (1.0 - n2) + cls._sqrt(pn * pn + pn * n * (n2 - 2.0) / (n - 1)))
        return (((3.0 + an) * (n - 1) + 2.0 * an) / ((n - 1) * (1.0 + an * pn))
                - 2.0 * an * (n + 1) / (2.0 * (n - 1) + an * pn * (n * an + 2 * n - 2)))

    # -----------------------------------------------------------------------------
    # Structures
    # -----------------------------------------------------------------------------

    @staticmethod
    def _chain(n: int, alpha: np.ndarray, rates) -> DenseContPhaseVar:
        rates = np.asarray(rates, dtype=float)
        T = np.diag(-rates) + np.diag(rates[:-1], 1)
        return DenseContPhaseVar(alpha, T)

    def _erlang_then_expo(self, n: int, n2: float, n3: float) -> DenseContPhaseVar:
        c = (12.0 * n2 * n2 * (n + 1) + 16.0 * n3 * (n + 1)
             + n2 * (n * (n3 - 15.0) * (n3 + 1.0) - 8.0 * (n3 + 3.0)))
        b = 2.0 * (4.0 - n * (3.0 * n2 - 4.0)) / (n2 * (4.0 + n - n * n3)
                                                + math.sqrt(max(n * n2 * c, 0.0)))
        a = (b * n2 - 2.0) * (n - 1.0) * b / ((b - 1.0) * n)
        p = (b - 1.0) / a
        lam = (1.0 + a * p) / self.m1
        mu = lam * (n - 1.0) / a
        alpha = np.zeros(n)
        alpha[0], alpha[-1] = p, 1.0 - p
        return self._chain(n, alpha, [mu] * (n - 1) + [lam])

    @staticmethod
    def _expo_erlang_parameters(n: int, n2: float, f: float) -> Tuple[float, float, float, float]:
        """(a, p, lam, mu) of structure 2 for unit mean as functions of f."""
        a = 2.0 * (f - 1.0) * (n - 1.0) / ((n - 1.0) * (n2 * f * f - 2.0 * f + 2.0) - n)
        p = (f - 1.0) * a
        lam = p + a
        return a, p, lam, lam * (n - 1.0) / a

    @classmethod
    def _expo_erlang_n3(cls, n: int, n2: float, f: float) -> float:
        """n3 of structure 2 for a given f (nan where the parameters are invalid)."""
        a, p, lam, mu = cls._expo_erlang_parameters(n, n2, f)
        if not (a > 0 and 0.0 < p <= 1.0 and lam > 0 and mu > 0):
            return math.nan
        k = n - 1
        y1, y2, y3 = k / mu, k * (k + 1) / mu ** 2, k * (k + 1) * (k + 2) / mu ** 3
        m1 = p / lam + y1
        m2 = 2.0 * p / lam ** 2 + 2.0 * p * y1 / lam + y2
        m3 = 6.0 * p / lam ** 3 + 6.0 * p * y1 / lam ** 2 + 3.0 * p * y2 / lam + y3
        return m3 / (m1 * m2)

    def _expo_then_erlang(self, n: int, n2: float, n3: float) -> DenseContPhaseVar:
        """
        Structure 2. 
        In Java, the parameter f is computed from a closed-form root of a quartic (calcF),
        which takes square roots of negative numbers for part of the
        representable region and then returns NaN parameters; it also writes
        Math.pow(2, 2/3), whose integer division gives 2^0. Here f is the root
        of n3(f) = n3, found by bracketing on a logarithmic grid and Brent's
        method; the structure already matches m1 and n2 for every f.
        """
        grid = 1.0 + np.logspace(-12, 8, 400)
        vals = np.array([self._expo_erlang_n3(n, n2, f) - n3 for f in grid])
        ok = np.isfinite(vals)
        sign = np.flatnonzero(ok[:-1] & ok[1:] & (np.sign(vals[:-1]) != np.sign(vals[1:])))
        if sign.size == 0:
            raise ValueError(f"The moments (n2, n3) = ({n2}, {n3}) cannot be matched "
                             f"with {n} phases.")
        i = sign[0]
        f = brentq(lambda z: self._expo_erlang_n3(n, n2, z) - n3, grid[i], grid[i + 1],
                   xtol=1e-14, rtol=1e-14)
        a, p, lam, mu = self._expo_erlang_parameters(n, n2, f)
        alpha = np.zeros(n)
        alpha[0], alpha[1] = p, 1.0 - p
        return self._chain(n, alpha, np.array([lam] + [mu] * (n - 1)) / self.m1)
