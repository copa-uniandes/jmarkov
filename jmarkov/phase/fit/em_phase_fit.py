"""
jmarkov/phase/fit/em_phase_fit.py

EM fit of a general continuous phase-type distribution (Asmussen, Nerman
and Olsson, 1996).

Java: jphase.fit.EMPhaseFit.

Complete data are the initial phase, the visited phases and the sojourn
times. For a representation (alpha, T) with exit vector t = -T 1, the E-step
needs, at every observation y,

    u(y) = alpha e^{Ty}                  (row vector)
    w(y) = e^{Ty} t                      (column vector)
    H(y), H_ij(y) = int_0^y u_i(s) [e^{T(y-s)} t]_j ds

and f(y) = alpha w(y) is the density. The expected statistics are

    B_i  = sum_k alpha_i w_i(y_k) / f(y_k)      starts in phase i
    Z_i  = sum_k H_ii(y_k) / f(y_k)             total time in phase i
    N_i0 = sum_k t_i u_i(y_k) / f(y_k)          absorptions from phase i
    N_ij = sum_k T_ij H_ij(y_k) / f(y_k)        jumps from phase i to phase j

and the M-step is alpha_i = B_i / K, t_i = N_i0 / Z_i, T_ij = N_ij / Z_i,
T_ii = -(t_i + sum_{j != i} T_ij).

Java solves the n(n + 2) differential equations satisfied by u, w and H with
a fourth-order Runge-Kutta method on a grid and interpolates linearly at the
observations. Here they are computed exactly with one block exponential
(Van Loan):

    exp([[T, t alpha], [0, T]] y) = [[e^{Ty}, K(y)], [0, e^{Ty}]],
    K(y) = int_0^y e^{T(y-s)} t alpha e^{Ts} ds,   H(y) = K(y)^T.

fit(n_phases) fits a representation of order n_phases. The number of phases
is a mandatory argument.

Differences from Java (deliberate)
----------------------------------
* The user must give the number of phases. Java's fit() fits the orders 1 to
  5 and keeps the largest log-likelihood, which can only grow with the
  order, so it tends to return the largest order tried.
* Exact E-step instead of Runge-Kutta. Java also starts the integration at
  the smallest observation with the initial conditions of y = 0, so it
  evaluates e^{T(y - min)} instead of e^{Ty}.
* The EM stops when the log-likelihood changes by less than tol (run_em);
  Java stops when max |T_new - T_old| < 1e-4. Both run at most max_iter
  iterations (Java: 10, plus one).
* Java sorts the caller's data array in place (Arrays.sort); here the data
  are not modified.
* Small expected statistics are set to zero (Java: precisionParam = 1e-5)
  only for the counts B, N_i0 and N_ij, not for the times Z_i, which depend
  on the time units. A phase whose expected departures become zero keeps
  its previous row, so T stays a valid sub-generator.

Authors: Juanita Carrascal Mendez, Luciana Bacci Tarazona
Advisor: Juan Fernando Perez Bernal
Version: 1.0
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
import numpy.typing as npt
from scipy.linalg import expm

from ..continuous.dense_cont_phase_var import DenseContPhaseVar
from .abstract_cont_phase_fitter import AbstractContPhaseFitter
from .fitter_utils import EMResult, run_em

__all__ = ["EMPhaseFit"]

#: Java: maxIter = 10.
MAX_ITER = 10
#: Java: logPrecision = 10E-5 (i.e. 1e-4); here on the log-likelihood.
EM_TOL = 1e-4
#: Java: precisionParam = 10E-6 (i.e. 1e-5); expected counts below it are set to 0.
ZERO_TOL = 1e-5


class EMPhaseFit(AbstractContPhaseFitter):
    """
    Maximum-likelihood fit of a general continuous PH distribution with EM.

    Parameters
    ----------
    data : array_like of non-negative floats
        Observations; their mean must be positive.
    tol : float
        Tolerance on the change of the log-likelihood between EM iterations.
    max_iter : int
        Maximum number of EM iterations.
    zero_tol : float
        Expected counts below this value are set to zero.

    Attributes (after fit)
    ----------------------
    em_result : EMResult
        EM run of the fit.
    """

    MOMENT_BASED = False

    def __init__(self, data: npt.ArrayLike, *, tol: float = EM_TOL,
                 max_iter: int = MAX_ITER, zero_tol: float = ZERO_TOL) -> None:
        super().__init__(data)
        if not self._data.mean() > 0.0:
            raise ValueError("data must have a positive mean.")
        if not tol >= 0.0 or not zero_tol >= 0.0:
            raise ValueError(f"Need tol >= 0 and zero_tol >= 0; got {tol}, {zero_tol}.")
        if max_iter < 1:
            raise ValueError(f"max_iter must be >= 1; got {max_iter}.")
        self.tol, self.max_iter, self.zero_tol = float(tol), int(max_iter), float(zero_tol)
        self.em_result: Optional[EMResult] = None

    # -----------------------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------------------

    def fit(self, n_phases: int) -> DenseContPhaseVar:
        """Fit a PH distribution of order n_phases (Java: doFitN)."""
        if isinstance(n_phases, bool) or not isinstance(n_phases, (int, np.integer)):
            raise TypeError(f"n_phases must be an integer; got {type(n_phases).__name__}.")
        if n_phases < 1:
            raise ValueError(f"n_phases must be >= 1; got {n_phases}.")
        alpha, T, ll, em = self._fit_order(int(n_phases))
        if not math.isfinite(ll):
            raise ValueError("The EM failed: some observation has zero density.")
        self.var = DenseContPhaseVar(alpha, T)
        self.log_lh, self.em_result = ll, em
        return self.var

    # -----------------------------------------------------------------------------
    # EM For one order
    # -----------------------------------------------------------------------------

    @staticmethod
    def _initial(n: int) -> Tuple[np.ndarray, np.ndarray]:
        """Java: T_ij = 10^-j (i != j), T_ii = -sum_j 10^-j, alpha_i = (i + 1) / n^2."""
        powers = 10.0 ** -np.arange(n, dtype=float)
        T = np.tile(powers, (n, 1))
        np.fill_diagonal(T, -powers.sum())
        alpha = np.arange(1, n + 1, dtype=float) / (n * n)
        return alpha, T

    def _expected_statistics(self, alpha: np.ndarray, T: np.ndarray):
        """E-step: (B, Z, N0, Nij, log-likelihood) for the current (alpha, T)."""
        x = self._data
        n = alpha.size
        t = -T.sum(axis=1)
        M = np.zeros((2 * n, 2 * n))
        M[:n, :n] = T
        M[:n, n:] = np.outer(t, alpha)
        M[n:, n:] = T
        E = expm(x[:, None, None] * M)                 # one block exponential per observation
        eT, K = E[:, :n, :n], E[:, :n, n:]
        u = np.einsum("i,kij->kj", alpha, eT)          # alpha e^{Ty}
        w = np.einsum("kij,j->ki", eT, t)              # e^{Ty} t
        f = w @ alpha                                  # density at each observation
        if not np.all(f > 0.0):
            raise FloatingPointError("Some observation has zero density under the "
                                     "current representation.")
        inv = 1.0 / f
        H = np.transpose(K, (0, 2, 1))                 # H[k, i, j] = int u_i(s) [e^{T(y-s)} t]_j ds
        B = alpha * (w * inv[:, None]).sum(axis=0)
        Z = np.einsum("kii,k->i", H, inv)
        N0 = t * (u * inv[:, None]).sum(axis=0)
        Nij = T * np.einsum("kij,k->ij", H, inv)
        np.fill_diagonal(Nij, 0.0)
        return B, Z, N0, Nij, float(np.log(f).sum())

    def _m_step(self, alpha, T, B, Z, N0, Nij) -> Tuple[np.ndarray, np.ndarray]:
        tol = self.zero_tol
        B, N0, Nij = (np.where(np.abs(v) < tol, 0.0, v) for v in (B, N0, Nij))
        new_alpha = B / self._data.size
        t = -T.sum(axis=1)
        departures = N0 + Nij.sum(axis=1)
        active = (Z > 0.0) & (departures > 0.0)
        safe_Z = np.where(active, Z, 1.0)
        new_t = np.where(active, N0 / safe_Z, t)
        off = Nij / safe_Z[:, None]
        old_off = T - np.diag(np.diag(T))
        new_T = np.where(active[:, None], off, old_off)
        np.fill_diagonal(new_T, -(new_t + new_T.sum(axis=1)))
        return new_alpha, new_T

    def _fit_order(self, n: int):
        def step(params):
            alpha, T = params
            B, Z, N0, Nij, ll = self._expected_statistics(alpha, T)
            return self._m_step(alpha, T, B, Z, N0, Nij), ll

        try:
            em = run_em(step, self._initial(n), tol=self.tol, max_iter=self.max_iter)
            alpha, T = em.params
            ll = self._expected_statistics(alpha, T)[4]   # log-likelihood of the result
        except FloatingPointError:
            alpha, T = self._initial(n)
            return alpha, T, -math.inf, None
        return alpha, T, ll, em
