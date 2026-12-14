"""Discrete phase-type distributions (Java: jphase DiscPhaseVar hierarchy)."""

from .abstract_disc_phase_var import AbstractDiscPhaseVar
from .dense_disc_phase_var import DenseDiscPhaseVar
from .sparse_disc_phase_var import SparseDiscPhaseVar

__all__ = ["AbstractDiscPhaseVar", "DenseDiscPhaseVar", "SparseDiscPhaseVar"]
