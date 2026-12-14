"""
jmarkov/phase/discrete/dense_disc_phase_var.py

Discrete phase-type distribution with dense storage (Java: DenseDiscPhaseVar).

Authors: Juanita Carrascal Mendez, Luciana Bacci Tarazona
Advisor: Juan Fernando Perez Bernal
Version: 1.0
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..matrix_utils import to_dense
from .abstract_disc_phase_var import AbstractDiscPhaseVar, ArrayLike

__all__ = ["DenseDiscPhaseVar"]


class DenseDiscPhaseVar(AbstractDiscPhaseVar):
    """
    Discrete PH distribution DPH(alpha, T) with T stored as a dense ndarray.

    ``DenseDiscPhaseVar(alpha, T)`` accepts lists, NumPy arrays or
    scipy.sparse matrices (densified). Parameters and methods are those of
    AbstractDiscPhaseVar.
    """

    # =========================================================================
    # ABSTRACT CONTRACT
    # =========================================================================

    def _to_storage(self, T: Any) -> np.ndarray:
        """Return T as a dense float64 ndarray."""
        return to_dense(T)

    def new_var(self, alpha: ArrayLike, T: Any) -> "DenseDiscPhaseVar":
        """Return a DenseDiscPhaseVar for a closure result (valid by construction)."""
        return DenseDiscPhaseVar(alpha, T, validate=False, tol=self.tol)

    def copy(self) -> "DenseDiscPhaseVar":
        """Return an independent copy; the constructor makes the private copies."""
        return type(self)(self._alpha, self._T, validate=False, tol=self.tol)

    # =========================================================================
    # FACTORY METHODS (Java static constructors)
    # =========================================================================

    @staticmethod
    def _success_probability(p: Any) -> float:
        p = float(p)
        if not 0.0 < p <= 1.0:
            raise ValueError(f"p must be in (0, 1]; got {p}.")
        return p

    @classmethod
    def geom(cls, p: float) -> "DenseDiscPhaseVar":
        """
        Geometric distribution on {1, 2, ...} with success probability p:
        P(N = k) = (1 - p)^(k-1) p. Java: Geom(double).
        """
        return cls.negative_binomial(p, 1)

    @classmethod
    def negative_binomial(cls, p: float, r: int) -> "DenseDiscPhaseVar":
        """
        Number of Bernoulli(p) trials until the r-th success, on {r, r+1, ...}.
        Java: NegativeBinomial(double, int).
        """
        p = cls._success_probability(p)
        if isinstance(r, bool) or not isinstance(r, (int, np.integer)):
            raise TypeError(f"r must be an integer; got {type(r).__name__}.")
        if r < 1:
            raise ValueError(f"r must be >= 1; got {r}.")
        T = np.diag(np.full(r, 1.0 - p)) + np.diag(np.full(r - 1, p), 1)
        alpha = np.zeros(r)
        alpha[0] = 1.0
        return cls(alpha, T)

    @classmethod
    def from_var(cls, var: AbstractDiscPhaseVar) -> "DenseDiscPhaseVar":
        """Dense copy of any discrete PH variable (e.g. a sparse one or a fit)."""
        if not isinstance(var, AbstractDiscPhaseVar):
            raise TypeError(f"from_var: expected a discrete PH; "
                            f"got {type(var).__name__}.")
        return cls(var._alpha, var._T, validate=False, tol=var.tol)
