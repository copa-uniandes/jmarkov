"""
jmarkov/phase/discrete/sparse_disc_phase_var.py

Discrete phase-type distribution with sparse storage (Java: SparseDiscPhaseVar).

Authors: Juanita Carrascal Mendez, Luciana Bacci Tarazona
Advisor: Juan Fernando Perez Bernal
Version: 1.0
"""

from __future__ import annotations

from typing import Any

from scipy import sparse

from .abstract_disc_phase_var import AbstractDiscPhaseVar, ArrayLike

__all__ = ["SparseDiscPhaseVar"]

if not hasattr(sparse, "eye_array"):  # pragma: no cover
    raise ImportError("SparseDiscPhaseVar requires SciPy >= 1.12.")


class SparseDiscPhaseVar(AbstractDiscPhaseVar):
    """
    Discrete PH distribution DPH(alpha, T) with T stored as a canonical CSR
    sparse array (float64, sorted indices, no duplicates, no explicit zeros).

    ``SparseDiscPhaseVar(alpha, T)`` accepts lists, NumPy arrays or any
    scipy.sparse matrix/array. The vector alpha is always dense. Parameters
    and methods are those of AbstractDiscPhaseVar.
    """

    # =========================================================================
    # ABSTRACT CONTRACT
    # =========================================================================

    def _to_storage(self, T: Any) -> sparse.csr_array:
        """Return T as a new canonical float64 csr_array; never shares buffers."""
        M = sparse.csr_array(T, dtype=float, copy=True)
        M.sum_duplicates()
        M.eliminate_zeros()
        return M

    def new_var(self, alpha: ArrayLike, T: Any) -> "SparseDiscPhaseVar":
        """Return a SparseDiscPhaseVar for a closure result (valid by construction)."""
        return SparseDiscPhaseVar(alpha, T, validate=False, tol=self.tol)

    def copy(self) -> "SparseDiscPhaseVar":
        """Return an independent copy with no shared sparse buffers."""
        return type(self)(self._alpha, self._T, validate=False, tol=self.tol)
