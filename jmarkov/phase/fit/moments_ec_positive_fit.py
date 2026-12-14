"""
jmarkov/phase/fit/moments_ec_positive_fit.py

Three-moment matching with an Erlang-Coxian distribution without mass at zero,
positive solution of Osogami and Harchol-Balter (2006).
Java: jphase.fit.MomentsECPositiveFit.

When the complete solution would put mass at zero, the EC distribution is
extended with an exponential: a mixture EC / exponential, or the convolution
EC + exponential, where the EC part lies on the boundary n3 = 2 n2 - 1 or has
n3 = (k + 3) / (k + 2) n2 and therefore no mass at zero.

Authors: Juanita Carrascal Mendez, Luciana Bacci Tarazona
Advisor: Juan Fernando Perez Bernal
Version: 1.0
"""

from __future__ import annotations

import math
from typing import Optional

from ..continuous.dense_cont_phase_var import DenseContPhaseVar
from .abstract_cont_phase_fitter import AbstractContPhaseFitter
from .fitter_utils import floor_tol, sqrt_tol
from .moments_ec_complete_fit import (PRECISION, ECParameters,
                                      ec_complete_parameters, ec_variable)

__all__ = ["MomentsECPositiveFit"]


class MomentsECPositiveFit(AbstractContPhaseFitter):
    """
    Erlang-Coxian moment matching without mass at zero (Osogami and
    Harchol-Balter, 2006).

    Build it from data, MomentsECPositiveFit(data), or from the raw
    moments, MomentsECPositiveFit.from_moments(m1, m2, m3). After fit(),
    params holds the ECParameters of the EC part, lam the rate of the
    added exponential (None if there is none) and p_mix the weight of
    the EC part in the mixture (None for a convolution).
    """

    MOMENT_BASED = True

    params: Optional[ECParameters] = None
    lam: Optional[float] = None
    p_mix: Optional[float] = None

    def fit(self) -> DenseContPhaseVar:
        """Return the fitted distribution (no mass at zero)."""
        m1 = self.m1
        n2, n3 = self.normalized_moments
        self.lam = self.p_mix = None
        complete = ec_complete_parameters(m1, n2, n3)  # validates m1, n2, n3
        if complete.p >= 1.0:
            # Changes: 
            # In Java, the complete solution is rejected when it has mass at zero (p < 1)
            # In this implementation, the complete solution is accepted when it has no mass at zero (p >= 1)
            self.params = complete
            self.var = ec_variable(complete)
            return self.var
        r = n3 / n2
        k = floor_tol((2.0 * n2 - n3) / (n3 - n2), PRECISION)
        if n3 >= ((k + 1) * n2 + (k + 4)) / (2.0 * (k + 2)) * n2:
            # Case A: mixture of an EC on the line n3X = 2 n2X - 1 and an exponential.
            w = (2.0 - n2) / (4.0 * (1.5 - r))
            a = (2.0 - n2) ** 2
            self.p_mix = a / (a + 4.0 * (2.0 * n2 - 1.0 - n3))
            m1x = m1 / (self.p_mix + (1.0 - self.p_mix) * w)
            n2x = 2.0 * w
            n3x = 2.0 * n2x - 1.0
            self.lam = 1.0 / (w * m1x)
        else:
            # Cases B and C: convolution of an EC and an exponential.
            if abs(n2 - 2.0) <= PRECISION:
                z = (n3 - 2.0 * (k + 3) / (k + 2)) / (3.0 - n3)
                n2x = 2.0 * (1.0 + z)
            else:
                a = 2.0 * (k + 3) / (k + 2) * (n2 - 2.0)
                z = ((n2 * (n3 - 3.0 - a)
                      + n2 * sqrt_tol((n3 - 3.0) ** 2 + 4.0 * a * (1.5 - r), PRECISION))
                     / (a * (n2 - 2.0)))
                n2x = (1.0 + z) * (n2 * (1.0 + z) - 2.0 * z)
            m1x = m1 / (1.0 + z)
            n3x = (k + 3.0) / (k + 2.0) * n2x
            self.lam = 1.0 / (z * m1x)
        if not (math.isfinite(self.lam) and self.lam > 0 and m1x > 0):
            raise ValueError(f"(n2, n3) = ({n2}, {n3}) has no positive solution: the "
                             f"complete solution has mass {1 - complete.p} at zero.")
        self.params = ec_complete_parameters(m1x, n2x, n3x)
        ec = ec_variable(self.params)
        expo = DenseContPhaseVar.expo(self.lam)
        if self.p_mix is not None:
            # Java calls EC.mix(lambda, expo(pMix)): the weight and the rate are swapped.
            self.var = DenseContPhaseVar.from_var(ec.mix(self.p_mix, expo))
        else:
            self.var = DenseContPhaseVar.from_var(ec.sum(expo))
        # Near (n2, n3) = (2, 3) the formulas divide 0 by 0 (w and z), so the
        # result is checked instead of returned blindly.
        target = (self.m1, self.m2, self.m3)
        matched = all(math.isclose(self.var.moment(j), target[j - 1], rel_tol=1e-6)
                      for j in (1, 2, 3))
        if self.var.vec0 > 1e-12 or not matched:
            raise ValueError(f"(n2, n3) = ({n2}, {n3}) has no numerically reliable "
                             f"positive solution (it is too close to (2, 3)).")
        return self.var
