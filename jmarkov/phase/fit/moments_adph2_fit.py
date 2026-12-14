"""
jmarkov/phase/fit/moments_adph2_fit.py

Three-moment matching with an acyclic discrete phase-type distribution of
order two, following Telek and Heindl (2002). Java: jphase.fit.MomentsADPH2Fit.

The fitted variable has the canonical form

    alpha = [p, 1 - p],    T = [[1 - b1, b1],
                                [0,      1 - b2]],

and matches the factorial moments f1 = E[N], f2 = E[N(N-1)] and
f3 = E[N(N-1)(N-2)].

Authors: Juanita Carrascal Mendez, Luciana Bacci Tarazona
Advisor: Juan Fernando Perez Bernal
Version: 1.0
"""

from __future__ import annotations

import math
import warnings
from typing import Tuple

import numpy as np

from ..discrete.dense_disc_phase_var import DenseDiscPhaseVar
from .abstract_disc_phase_fitter import AbstractDiscPhaseFitter
from .fitter_utils import ORDER2_PRECISION, clip_to_bounds, solve_order2

__all__ = ["MomentsADPH2Fit"]


class MomentsADPH2Fit(AbstractDiscPhaseFitter):
    """
    Moment matching with an ADPH of order two (Telek and Heindl, 2002).

    Build it from data, MomentsADPH2Fit(data), or from the factorial
    moments, MomentsADPH2Fit.from_moments(f1, f2, f3); then call fit().

    If the third moment lies outside the region representable by an ADPH(2)
    for the given f1 and f2, it is replaced by the nearest bound and a
    RuntimeWarning is issued (Java prints a message). If f1 or f2 are not
    representable, ValueError is raised (Java prints a message and returns
    an invalid variable).
    """

    MOMENT_BASED = True

    #: Threshold on |c| below which the geometric solution is used (Java: precision).
    PRECISION = ORDER2_PRECISION

    #: Relative tolerance for the bound checks, so that moments computed from
    #: an exact ADPH(2) are not rejected or corrected because of rounding.
    RTOL = 1e-9

    def fit(self) -> DenseDiscPhaseVar:
        """Return the fitted ADPH(2) as a DenseDiscPhaseVar."""
        f3 = self.feasible_third_moment(self.m1, self.m2, self.m3)
        p, b1, b2 = self.parameters(self.m1, self.m2, f3)
        self.var = DenseDiscPhaseVar([p, 1.0 - p], [[1.0 - b1, b1], [0.0, 1.0 - b2]])
        matched = self.var.factorial_moment(3)
        if abs(matched - f3) > 1e-6 * max(1.0, abs(f3)):
            # Only on the boundary f2 = 2 f1^2 - 2 f1, where the ADPH(2) is geometric.
            warnings.warn(f"The third factorial moment could not be matched: the "
                          f"fitted value is {matched}, the target was {f3}.",
                          RuntimeWarning, stacklevel=2)
        return self.var

    # -----------------------------------------------------------------------------
    # Feasible region
    # -----------------------------------------------------------------------------

    @staticmethod
    def _lower_g(f1: float, f2: float) -> float:
        """Lower bound g(f1, f2) of f3 when f2 < 2 f1^2 - 2 f1."""
        d = math.sqrt(2.0 * (2.0 * f1 * f1 - 2.0 * f1 - f2))
        s = 2.0 * f1 + d
        return 6.0 / s ** 3 * (f1 * s * (3.0 * f2 + 2.0 * f1) * (f2 - 2.0 * f1 + 2.0)
                               - 2.0 * f2 * f2 * (f2 - d))

    @staticmethod
    def _bound_h(f1: float, f2: float) -> float:
        """Bound h(f1, f2) = 3 f2 (f2 - 2 f1 + 2) / (2 f1 - 2)."""
        return 3.0 * f2 * (f2 - 2.0 * f1 + 2.0) / (2.0 * f1 - 2.0)

    @classmethod
    def bounds(cls, f1: float, f2: float) -> Tuple[float, float]:
        """
        Interval [lower, upper] of third factorial moments representable by an
        ADPH(2) with first and second factorial moments f1 and f2.

        Raises ValueError when (f1, f2) itself is not representable.
        """
        f1, f2 = float(f1), float(f2)
        tol = cls.PRECISION
        if f1 < 1.0:
            raise ValueError(f"First factorial moment not representable: {f1} < 1.")
        if f1 - 1.0 <= tol:  # N = 1 almost surely
            if abs(f2) > tol:
                raise ValueError(f"With f1 = 1 the second factorial moment must be 0; "
                                 f"got {f2}.")
            return 0.0, 0.0
        f12 = f1 * f1
        lower_f2 = 2.0 * f1 - 2.0 if f1 < 2.0 else 1.5 * f12 - 2.0 * f1
        if f2 < lower_f2 - cls.RTOL * max(1.0, abs(lower_f2)):
            raise ValueError(f"Second factorial moment not representable: "
                             f"{f2} < {lower_f2}.")
        f2 = max(f2, lower_f2)
        if f2 >= 2.0 * f12 - 2.0 * f1:
            return cls._bound_h(f1, f2), math.inf
        # Java also has a branch for f1 >= 2 and f2 < 2 f1 - 2, with upper bound
        # 6 (f1 - 1)(f2 + f1 - f1^2). It is unreachable: for f1 >= 2,
        # 1.5 f1^2 - 2 f1 >= 2 f1 - 2, so f2 has already been rejected.
        return cls._lower_g(f1, f2), cls._bound_h(f1, f2)

    @classmethod
    def feasible_third_moment(cls, f1: float, f2: float, f3: float) -> float:
        """Return f3, or the nearest representable value with a warning."""
        lower, upper = cls.bounds(f1, f2)
        return clip_to_bounds(f3, lower, upper, name="Third factorial moment",
                              rtol=cls.RTOL)

    # -----------------------------------------------------------------------------
    # Closed-form solution
    # -----------------------------------------------------------------------------

    @classmethod
    def parameters(cls, f1: float, f2: float, f3: float) -> Tuple[float, float, float]:
        """
        Parameters (p, b1, b2) of the ADPH(2) with factorial moments f1, f2, f3,
        which must be representable. Uses the order-two solution shared with
        the continuous ACPH(2) fit (fitter_utils.solve_order2).
        """
        d = 2.0 * f1 * f1 - 2.0 * f1 - f2
        c = 3.0 * f2 * f2 - 2.0 * f1 * f3
        b = 3.0 * f1 * f2 - 6.0 * (f1 + f2 - f1 * f1) - f3
        p, b1, b2 = solve_order2(f1, b, c, d, cls.PRECISION)
        # Boundary points can leave p or b slightly outside [0, 1] by rounding.
        p, b1, b2 = (float(np.clip(v, 0.0, 1.0)) for v in (p, b1, b2))
        if p == 0.0:
            # The first phase is never visited; b1 = b2 keeps T transient
            # without changing the distribution (on d = 0 the result is geometric).
            b1 = b2
        return p, b1, b2
