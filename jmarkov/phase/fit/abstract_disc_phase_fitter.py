"""
jmarkov/phase/fit/abstract_disc_phase_fitter.py

Abstract fitting algorithm for discrete phase-type distributions.

Consolidates the Java hierarchy
PhaseFitter -> DiscPhaseFitter -> {MLDiscPhaseFitter, MomentsDiscPhaseFitter},
as AbstractDiscPhaseVar does for the distributions and
AbstractContPhaseFitter for the continuous fitters. MLDiscPhaseFitter has no
concrete subclass in jPhaseFit; its only attribute (logLH) is log_lh here.

Authors: Juanita Carrascal Mendez, Luciana Bacci Tarazona
Advisor: Juan Fernando Perez Bernal
Version: 1.0
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import numpy as np
import numpy.typing as npt

from ..discrete.abstract_disc_phase_var import AbstractDiscPhaseVar
from .fitter_utils import factorial_moment_k

__all__ = ["AbstractDiscPhaseFitter"]


class AbstractDiscPhaseFitter(ABC):
    """
    Fitting algorithm for a discrete phase-type distribution.

    Parameters
    ----------
    data : array_like of non-negative integers
        Observations from independent experiments. 
        In Java, it prints a message and stores the data when it has negative values
        In this implementation, negative or non-integer values raise ValueError. 
        Moment-matching fitters can be built without data through from_moments.

    Attributes
    ----------
    var : AbstractDiscPhaseVar or None
        Fitted variable, set by fit().
    log_lh : float or None
        Log-likelihood reached by a maximum-likelihood fit.
    m1, m2, m3 : float
        FACTORIAL moments to match, E[N], E[N(N-1)], E[N(N-1)(N-2)]
        (moment-matching fitters only; Java: MomentsDiscPhaseFitter).
    """

    #: True for moment-matching fitters (Java: subclasses of MomentsDiscPhaseFitter).
    MOMENT_BASED: bool = False

    def __init__(self, data: Optional[npt.ArrayLike]) -> None:
        if data is None:
            raise ValueError(f"{type(self).__name__} needs data"
                             + ("; use from_moments(m1, m2, m3) to fit moments."
                                if self.MOMENT_BASED else "."))
        flat = np.asarray(data).astype(float).ravel()
        if flat.size == 0:
            raise ValueError("data is empty.")
        if (not np.all(np.isfinite(flat)) or np.any(flat < 0)
                or np.any(flat != np.round(flat))):
            raise ValueError("data must contain non-negative integers.")
        self._data: Optional[np.ndarray] = flat.astype(np.int64)
        self.var: Optional[AbstractDiscPhaseVar] = None
        self.log_lh: Optional[float] = None
        if self.MOMENT_BASED:
            self.m1, self.m2, self.m3 = (factorial_moment_k(self._data, k)
                                         for k in (1, 2, 3))

    @classmethod
    def from_moments(cls, m1: float, m2: float, m3: float) -> "AbstractDiscPhaseFitter":
        """Moment-matching fitter without data that matches the given factorial moments."""
        if not cls.MOMENT_BASED:
            raise TypeError(f"{cls.__name__} fits data, not moments.")
        moments = [float(m1), float(m2), float(m3)]
        if not all(np.isfinite(moments)):
            raise ValueError(f"The moments must be finite; got {moments}.")
        fitter = cls.__new__(cls)
        fitter._data, fitter.var, fitter.log_lh = None, None, None
        fitter.m1, fitter.m2, fitter.m3 = moments
        return fitter

    @property
    def data(self) -> Optional[np.ndarray]:
        """Observations used by the fitter or None."""
        return None if self._data is None else self._data.copy()

    def log_likelihood(self) -> float:
        """
        Log-likelihood sum_i log P(N = x_i) of the fitted variable.

        Changes done: 
                In Java it returns -1 without data and 0 before fitting; 
                In this implementation, both cases raise an exception.
        """
        if self._data is None:
            raise ValueError("The fitter has no data.")
        if self.var is None:
            raise RuntimeError("No variable has been fitted yet; call fit().")
        if self.log_lh is not None:
            return self.log_lh
        with np.errstate(divide="ignore"):
            return float(np.log(self.var.pmf(self._data)).sum())

    def __repr__(self) -> str:
        n = "from moments" if self._data is None else f"{self._data.size} observations"
        if self.var is None:
            fitted = "not fitted"
        else:
            k = self.var.n_phases
            fitted = f"fitted: {k} phase{'' if k == 1 else 's'}"
        return f"{type(self).__name__}({n}, {fitted})"

    @abstractmethod
    def fit(self) -> AbstractDiscPhaseVar:
        """It runs the fitting procedure, and returns the fitted variable."""
