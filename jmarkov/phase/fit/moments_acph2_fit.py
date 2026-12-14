"""
jmarkov/phase/fit/moments_acph2_fit.py

Three-moment matching with an acyclic continuous phase-type distribution of
order two, following Telek and Heindl (2002). Java: jphase.fit.MomentsACPH2Fit.

The fitted variable has the canonical form

    alpha = [p, 1 - p],    T = [[-l1,  l1],
                                [ 0,  -l2]].

Authors: Juanita Carrascal Mendez, Luciana Bacci Tarazona
Advisor: Juan Fernando Perez Bernal
Version: 1.0
"""

from __future__ import annotations

import math
import warnings
from typing import Tuple

from ..continuous.dense_cont_phase_var import DenseContPhaseVar
from .abstract_cont_phase_fitter import AbstractContPhaseFitter
from .fitter_utils import clip_to_bounds, solve_order2

__all__ = ["MomentsACPH2Fit"]


class MomentsACPH2Fit(AbstractContPhaseFitter):
    """
    Moment matching with an ACPH of order two (Telek and Heindl, 2002).

    Build it from data, MomentsACPH2Fit(data), or from the raw moments,
    MomentsACPH2Fit.from_moments(m1, m2, m3); then call fit().

    Changes:
    In Java, the third moment is replaced by the nearest representable value
    when it is outside the representable interval, and a message is printed.
    Here, the nearest bound is returned with a RuntimeWarning. If m1 <= 0
    or the squared coefficient of variation is below 1/2, ValueError is raised. 
    """

    MOMENT_BASED = True

    #: Relative threshold on |c| (see parameters). Java: absolute 10E-6 = 1e-5.
    PRECISION = 1e-12
    RTOL = 1e-9

    def fit(self) -> DenseContPhaseVar:
        """Return the fitted ACPH(2) as a DenseContPhaseVar."""
        m3 = self.feasible_third_moment(self.m1, self.m2, self.m3)
        p, l1, l2 = self.parameters(self.m1, self.m2, m3)
        self.var = DenseContPhaseVar([p, 1.0 - p], [[-l1, l1], [0.0, -l2]])
        matched = self.var.moment(3)
        if abs(matched - m3) > 1e-6 * max(1.0, abs(m3)):
            # Only when |c| is negligible and the exponential is returned.
            warnings.warn(f"The third moment could not be matched: the fitted value "
                          f"is {matched}, the target was {m3}.", RuntimeWarning,
                          stacklevel=2)
        return self.var

    @classmethod
    def bounds(cls, m1: float, m2: float) -> Tuple[float, float]:
        """
        Interval [lower, upper] of third moments representable by an ACPH(2)
        with first moments m1 and m2:

            1/2 <= c2 <= 1:  3 m1^3 (3 c2 - 1 + sqrt(2) (1 - c2)^(3/2)) <= m3 <= 6 m1^3 c2
            c2 > 1:          m3 >= 3/2 m1^3 (1 + c2)^2

        Raises ValueError when (m1, m2) itself is not representable.
        """
        m1, m2 = float(m1), float(m2)
        if m1 <= 0:
            raise ValueError(f"First moment not representable: {m1} <= 0.")
        c2 = m2 / (m1 * m1) - 1.0
        m13 = m1 ** 3
        if c2 < 0.5 - cls.RTOL:
            raise ValueError(f"Squared coefficient of variation {c2} < 1/2: not "
                             f"representable by an ACPH(2).")
        c2 = max(c2, 0.5)
        if c2 <= 1.0:
            lower = 3.0 * m13 * (3.0 * c2 - 1.0 + math.sqrt(2.0) * (1.0 - c2) ** 1.5)
            return lower, 6.0 * m13 * c2
        return 1.5 * m13 * (1.0 + c2) ** 2, math.inf

    @classmethod
    def feasible_third_moment(cls, m1: float, m2: float, m3: float) -> float:
        """Return m3, or the nearest representable value with a warning."""
        lower, upper = cls.bounds(m1, m2)
        return clip_to_bounds(m3, lower, upper, name="Third moment", rtol=cls.RTOL)

    @classmethod
    def parameters(cls, m1: float, m2: float, m3: float) -> Tuple[float, float, float]:
        """
        Parameters (p, l1, l2) of the ACPH(2) with raw moments m1, m2, m3, which
        must be representable.

        The solution is computed for the moments scaled to unit mean and the
        rates are divided by m1 afterwards. 
        Changes: 
        In Java, it compares |c| with an absolute
        1e-5, so whether it returns the exponential depends on the time unit
        (c scales as m1^4) and moments of a genuine ACPH(2) with very different
        rates are replaced by an exponential. 
        In Python, the exponential is returned only when |c| <= 1e-12 (3 n2^2 + 2 m3 / m1^3), 
        i.e. when c vanishes up to rounding; Java then leaves l1 = 0, which is not a sub-generator.
        """
        s2 = m2 / (m1 * m1)
        s3 = m3 / m1 ** 3
        d = 2.0 - s2
        c = 3.0 * s2 * s2 - 2.0 * s3
        b = 3.0 * s2 - s3
        p, l1, l2 = solve_order2(1.0, b, c, d,
                                 cls.PRECISION * (3.0 * s2 * s2 + 2.0 * s3))
        return min(max(p, 0.0), 1.0), l1 / m1, l2 / m1
