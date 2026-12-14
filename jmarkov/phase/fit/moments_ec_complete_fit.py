"""
jmarkov/phase/fit/moments_ec_complete_fit.py

Three-moment matching with an Erlang-Coxian (EC) distribution, complete
solution of Osogami and Harchol-Balter (2006). Java: jphase.fit.MomentsECCompleteFit.

With probability p the variable goes through an Erlang of n - 2 phases with
rate lY and then a two-phase Coxian (lX1, pX, lX2); with probability 1 - p it
is zero. The method chooses n itself.

Authors: Juanita Carrascal Mendez, Luciana Bacci Tarazona
Advisor: Juan Fernando Perez Bernal
Version: 1.0
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from ..continuous.dense_cont_phase_var import DenseContPhaseVar
from .abstract_cont_phase_fitter import AbstractContPhaseFitter
from .fitter_utils import ceil_tol, floor_tol, sqrt_tol

__all__ = ["ECParameters", "MomentsECCompleteFit", "ec_complete_parameters", "ec_variable"]

#: Tolerance of the integer tests and of sqrt_tol
PRECISION = 1e-5
#: Relative tolerance of the equality tests between normalized moments.
RTOL = 1e-9


@dataclass
class ECParameters:
    """Parameters of an Erlang-Coxian distribution."""

    n: int
    p: float
    lambda_y: float
    lambda_x1: float
    lambda_x2: float
    px: float


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= RTOL * max(1.0, abs(a), abs(b))


def ec_complete_parameters(m1: float, n2: float, n3: float) -> ECParameters:
    """
    Parameters of the complete solution for mean m1 and normalized moments
    n2 = m2 / m1^2, n3 = m3 / (m1 m2).

    Raises ValueError unless n2 > 1 and n3 > n2 (Java prints a message and
    returns zero parameters).
    """
    if m1 <= 0 or n2 <= 1.0 or n3 <= n2:
        raise ValueError(f"(m1, n2, n3) = ({m1}, {n2}, {n3}) is not representable: "
                         f"need m1 > 0, n2 > 1 and n3 > n2.")
    # Step 2: probability of a positive value.
    inv = 1.0 / (n2 - 1.0)
    on_line = _close(n3, 2.0 * n2 - 1.0)  # Java compares exactly
    if n3 > 2.0 * n2 - 1.0 and not on_line and abs(round(inv) - inv) <= PRECISION:
        p = (n2 * n2 + 2.0 * n2 - 1.0) / (2.0 * n2 * n2)
    elif n3 < 2.0 * n2 - 1.0 and not on_line:
        p = 1.0 / (2.0 * n2 - n3)
    else:
        p = 1.0
    # Step 3: positive part W and number of phases.
    m1w, n2w, n3w = m1 / p, p * n2, p * n3
    if _close(n3w, 2.0 * n2w - 1.0) and n2w <= 2.0 + 2.0 * RTOL:
        n = ceil_tol(n2w / (n2w - 1.0), PRECISION) - 1
    else:
        n = floor_tol(n2w / (n2w - 1.0) + 1.0, PRECISION)
    if n == 1:
        return ECParameters(1, p, 0.0, 1.0 / m1w, 0.0, 0.0)
    # Step 4: moments of the Coxian part X.
    n2x = ((n - 3) * n2w - (n - 2)) / ((n - 2) * n2w - (n - 1))
    m1x = m1w / ((n - 2) * n2x - (n - 3))
    a = (n - 2) * (n2x - 1.0) * (n * (n - 1) * n2x * n2x - n * (2 * n - 5) * n2x
                                 + (n - 1) * (n - 3))
    b = ((n - 1) * n2x - (n - 2)) * ((n - 2) * n2x - (n - 3)) ** 2
    n3x = (b * n3w - a) / n2x
    # Step 5: Coxian rates. Java treats |3 n2X - 2 n3X| < 0.01 as zero, which
    # moves the third moment; here only a relative difference of 1e-9 does.
    if _close(3.0 * n2x, 2.0 * n3x):
        u, v = 1.0, 0.0
    else:
        u = (6.0 - 2.0 * n3x) / (3.0 * n2x - 2.0 * n3x)
        v = (12.0 - 6.0 * n2x) / (n2x * (3.0 * n2x - 2.0 * n3x))
    root = sqrt_tol(u * u - 4.0 * v, PRECISION)
    lx1 = (u + root) / (2.0 * m1x)
    lx2 = (u - root) / (2.0 * m1x)
    px = lx2 * (lx1 * m1x - 1.0) / lx1
    ly = 1.0 / (m1x * (n2x - 1.0)) if n > 2 else 0.0
    return ECParameters(n, p, ly, lx1, lx2, px)


def ec_variable(par: ECParameters) -> DenseContPhaseVar:
    """
    DenseContPhaseVar of an Erlang-Coxian. When the Coxian part is a single
    exponential (pX = 0 or lX2 = 0) its second phase is dropped, which leaves
    n - 1 phases; Java does the same through Erlang(lY, n - 2).sum(expo(lX1)),
    which fails for n = 2 (an Erlang of zero phases) and for n = 1.
    """
    if par.n == 1:
        return DenseContPhaseVar([par.p], [[-par.lambda_x1]])
    if par.px <= 0.0 or par.lambda_x2 <= 0.0:
        rates = [par.lambda_y] * (par.n - 2) + [par.lambda_x1]
        T = np.diag(-np.asarray(rates)) + np.diag(rates[:-1], 1)
        alpha = np.zeros(len(rates))
        alpha[0] = par.p
        return DenseContPhaseVar(alpha, T)
    return DenseContPhaseVar.erlang_coxian(par.n, par.p, par.lambda_y,
                                           par.lambda_x1, par.lambda_x2, par.px)


class MomentsECCompleteFit(AbstractContPhaseFitter):
    """
    Erlang-Coxian moment matching, complete solution (Osogami and
    Harchol-Balter, 2006). The result may have a mass at zero; see
    MomentsECPositiveFit for a solution without it.

    Build it from data, MomentsECCompleteFit(data), or from the raw
    moments, MomentsECCompleteFit.from_moments(m1, m2, m3).
    params holds the ECParameters after fit().
    """

    MOMENT_BASED = True

    params: Optional[ECParameters] = None

    def fit(self) -> DenseContPhaseVar:
        """Return the fitted Erlang-Coxian distribution."""
        n2, n3 = self.normalized_moments
        self.params = ec_complete_parameters(self.m1, n2, n3)
        self.var = ec_variable(self.params)
        return self.var
