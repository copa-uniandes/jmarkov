"""
jmarkov/phase/fit/abstract_cont_phase_fitter.py

Abstract fitting algorithm for continuous phase-type distributions.

Consolidates the Java hierarchy
PhaseFitter -> ContPhaseFitter -> {MLContPhaseFitter, MomentsContPhaseFitter},
in the same way that AbstractContPhaseVar consolidates the hierarchy of the
distributions. The interfaces and intermediate classes of Java add one
attribute each (logLH for maximum likelihood; m1, m2, m3 for moment
matching), so a single abstract class holds them and a concrete fitter only
declares which kind it is (MOMENT_BASED) and implements fit().

Authors: Juanita Carrascal Mendez, Luciana Bacci Tarazona
Advisor: Juan Fernando Perez Bernal
Version: 1.0
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional, Tuple

import numpy as np
import numpy.typing as npt

from ..continuous.abstract_cont_phase_var import AbstractContPhaseVar
from .fitter_utils import power_moment_k

__all__ = ["AbstractContPhaseFitter"]


class AbstractContPhaseFitter(ABC):
    """
    Fitting algorithm for a continuous phase-type distribution.

    Parameters
    ----------
    data : array_like of non-negative floats
        Changes done to the original Java implementation:
        Java prints "Negative data. No data loaded" but keeps
        the data; In this implementation, negative or non-finite values raise ValueError.
        Moment-matching fitters can be built without data through
        from_moments; maximum-likelihood fitters always need data.

    Attributes
    ----------
    var : AbstractContPhaseVar or None
        Fitted variable, set by fit().
    log_lh : float or None
        Log-likelihood reached by a maximum-likelihood fit
    m1, m2, m3 : float
        Raw moments to match
    """

    #: True for moment-matching fitters
    MOMENT_BASED: bool = False

    def __init__(self, data: Optional[npt.ArrayLike]) -> None:
        if data is None:
            raise ValueError(f"{type(self).__name__} needs data"
                             + ("; use from_moments(m1, m2, m3) to fit moments."
                                if self.MOMENT_BASED else "."))
        x = np.array(data, dtype=float).ravel()
        if x.size == 0:
            raise ValueError("data is empty.")
        if not np.all(np.isfinite(x)) or np.any(x < 0):
            raise ValueError("data must contain finite, non-negative values.")
        self._data: Optional[np.ndarray] = x
        self.var: Optional[AbstractContPhaseVar] = None
        self.log_lh: Optional[float] = None
        if self.MOMENT_BASED:
            self.m1, self.m2, self.m3 = (power_moment_k(x, k) for k in (1, 2, 3))

    @classmethod
    def from_moments(cls, m1: float, m2: float, m3: float) -> "AbstractContPhaseFitter":
        """Moment-matching fitter without data that matches the given raw moments."""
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

    @property
    def normalized_moments(self) -> Tuple[float, float]:
        """Normalized moments (n2, n3) = (m2 / m1^2, m3 / (m1 m2))."""
        return self.m2 / (self.m1 * self.m1), self.m3 / (self.m1 * self.m2)

    def log_likelihood(self) -> float:
        """
        Log-likelihood sum_i log f(x_i) of the fitted variable: the value
        stored by a maximum-likelihood fit, or computed from the variable.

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
            return float(np.log(self.var.pdf(self._data)).sum())

    def __repr__(self) -> str:
        n = "from moments" if self._data is None else f"{self._data.size} observations"
        if self.var is None:
            fitted = "not fitted"
        else:
            k = self.var.n_phases
            fitted = f"fitted: {k} phase{'' if k == 1 else 's'}"
        return f"{type(self).__name__}({n}, {fitted})"

    @abstractmethod
    def fit(self) -> AbstractContPhaseVar:
        """It runs the fitting procedure, and returns the fitted variable."""
