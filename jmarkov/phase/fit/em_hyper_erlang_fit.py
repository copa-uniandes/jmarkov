"""
jmarkov/phase/fit/em_hyper_erlang_fit.py

EM fit of a hyper-Erlang distribution (Thummler, Buchholz and Telek).

Java: jphase.fit.EMHyperErlangFit.

A hyper-Erlang is a mixture of M Erlang branches: branch i has r_i phases,
rate lambda_i and weight p_i, with r_1 + ... + r_M = N phases in total. For a
fixed configuration r the EM iteration is

    E-step:  q_ki = p_i g_i(x_k) / sum_j p_j g_j(x_k),   g_i = Erlang(r_i, lambda_i) density
    M-step:  p_i = (1/K) sum_k q_ki,   lambda_i = r_i sum_k q_ki / sum_k q_ki x_k

(mixture_e_step, erlang_log_pdf and run_em of fitter_utils).

fit(n_phases) tries every configuration of n_phases phases in M = 1, ...,
n_phases branches and keeps the one with the largest log-likelihood
(Java: fit(int N)). The number of phases is a mandatory argument.

Differences from Java (deliberate)
----------------------------------
* The user must give the number of phases. Java's fit() without it searches
  N and M comparing only the squared coefficient of variation (SCV) of the
  fit and of the data (doFitHyperErlang); that search can stop at a much
  worse fit or never reach its tolerance, so it is not migrated.
* Java's searchAdd misses configurations from N = 6 on (e.g. it never tries
  (2, 2, 2) for N = 6, M = 3); here every split of N phases into M branches
  is tried.
* Java's M-step adds the posterior sums to the current weights
  (alphas[i] += Qm[i][j]), so the weights end up summing to K / (K - 1) > 1
  and the result is not a valid PH; here p_i = (1/K) sum_k q_ki.
* The E-step runs in log scale: no NaN for large observations or rates, nor
  for x = 0 with an exponential branch (Java computes 0 * log(0)).
* log_lh is the log-likelihood of the returned parameters; Java returns the
  one computed before the last M-step.
* fit returns a DenseContPhaseVar (Java's fit(int) returns a HyperErlangVar,
  which is not migrated).
* A configuration in which some observation has zero density under every
  branch (x = 0 with every r_i > 1) gets log-likelihood -inf.
* At most max_iter EM iterations are run; Java runs one more.

Authors: Juanita Carrascal Mendez, Luciana Bacci Tarazona
Advisor: Juan Fernando Perez Bernal
Version: 1.0
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np
import numpy.typing as npt

from ..continuous.dense_cont_phase_var import DenseContPhaseVar
from .abstract_cont_phase_fitter import AbstractContPhaseFitter
from .fitter_utils import EMResult, erlang_log_pdf, mixture_e_step, run_em

__all__ = ["EMHyperErlangFit", "branch_configurations"]

#: Java: precision = 10E-50 (i.e. 1e-49); in practice every EM run reaches max_iter.
EM_TOL = 1e-49
#: Java: maxIter = 200.
MAX_ITER = 200

Params = Tuple[Tuple[int, ...], np.ndarray, np.ndarray]   # (r, p, lambda)


def branch_configurations(n: int, m: int) -> List[Tuple[int, ...]]:
    """
    Every way of splitting n phases into m Erlang branches, as non-increasing
    tuples (r_1 >= ... >= r_m >= 1), starting with (n - m + 1, 1, ..., 1) as
    Java does. Branches are exchangeable, so the order inside a tuple does not
    change the distribution.
    """
    if not 1 <= m <= n:
        raise ValueError(f"Need 1 <= m <= n; got n = {n}, m = {m}.")
    out: List[Tuple[int, ...]] = []

    def build(remaining: int, parts: List[int], largest: int) -> None:
        slots = m - len(parts)
        if slots == 0:
            if remaining == 0:
                out.append(tuple(parts))
            return
        for r in range(min(largest, remaining - (slots - 1)), 0, -1):
            if r * slots < remaining:
                break
            build(remaining - r, parts + [r], r)

    build(n, [], n)
    return out


class EMHyperErlangFit(AbstractContPhaseFitter):
    """
    Maximum-likelihood fit of a hyper-Erlang distribution with the EM algorithm.

    Parameters
    ----------
    data : array_like of non-negative floats
        Observations; their mean must be positive.
    tol : float
        Tolerance on the change of the log-likelihood between EM iterations.
    max_iter : int
        Maximum number of EM iterations per configuration.

    Attributes (after fit)
    ----------------------
    phases : tuple of int
        Number of phases r_i of each branch.
    probs, rates : ndarray
        Weights p_i and rates lambda_i of the branches.
    em_result : EMResult or None
        EM run of the selected configuration (None when it has one branch,
        which is solved in closed form).
    """

    MOMENT_BASED = False

    def __init__(self, data: npt.ArrayLike, *, tol: float = EM_TOL,
                 max_iter: int = MAX_ITER) -> None:
        super().__init__(data)
        if not self._data.mean() > 0.0:
            raise ValueError("data must have a positive mean.")
        if not tol >= 0.0:
            raise ValueError(f"tol must be >= 0; got {tol}.")
        if max_iter < 1:
            raise ValueError(f"max_iter must be >= 1; got {max_iter}.")
        self.tol, self.max_iter = float(tol), int(max_iter)
        self.phases: Optional[Tuple[int, ...]] = None
        self.probs: Optional[np.ndarray] = None
        self.rates: Optional[np.ndarray] = None
        self.em_result: Optional[EMResult] = None

    # =========================================================================
    # PUBLIC API
    # =========================================================================

    def fit(self, n_phases: int) -> DenseContPhaseVar:
        """
        Fit a hyper-Erlang distribution with n_phases phases in total, trying
        every configuration of 1, ..., n_phases branches (Java: fit(int N)).
        """
        if isinstance(n_phases, bool) or not isinstance(n_phases, (int, np.integer)):
            raise TypeError(f"n_phases must be an integer; got {type(n_phases).__name__}.")
        if n_phases < 1:
            raise ValueError(f"n_phases must be >= 1; got {n_phases}.")
        (r, p, lam), ll, em = self._fit_n(int(n_phases))
        if not math.isfinite(ll):
            raise ValueError("No hyper-Erlang configuration gives positive density to "
                             "every observation (x = 0 needs an exponential branch).")
        self.phases, self.probs, self.rates, self.em_result = r, p, lam, em
        self.log_lh = ll
        self.var = DenseContPhaseVar.hyper_erlang(lam, list(r), p)
        return self.var

    # =========================================================================
    # SEARCH OVER CONFIGURATIONS
    # =========================================================================

    def _fit_n(self, n: int):
        """Java: fit(int N), best number of branches for n phases."""
        best = None
        for m in range(1, n + 1):
            candidate = self._fit_nm(n, m)
            if best is None or candidate[1] > best[1]:
                best = candidate
        return best

    def _fit_nm(self, n: int, m: int):
        """Java: doFitNM, best configuration of n phases in m branches."""
        best = None
        for r in branch_configurations(n, m):
            candidate = self._fit_configuration(r)
            if best is None or candidate[1] >= best[1]:   # Java keeps the last tie
                best = candidate
        return best

    # =========================================================================
    # EM FOR ONE CONFIGURATION (Java: doFitNMR and mStep)
    # =========================================================================

    def _log_densities(self, r: Tuple[int, ...], lam: np.ndarray) -> np.ndarray:
        return np.column_stack([erlang_log_pdf(self._data, ri, li)
                                for ri, li in zip(r, lam)])

    def _log_likelihood_of(self, r: Tuple[int, ...], p: np.ndarray,
                           lam: np.ndarray) -> float:
        try:
            with np.errstate(divide="ignore"):
                _, ll = mixture_e_step(np.log(p), self._log_densities(r, lam))
        except FloatingPointError:
            return -math.inf
        return ll

    def _fit_configuration(self, r: Tuple[int, ...]):
        x = self._data
        mean = float(x.mean())
        m = len(r)
        if m == 1:
            # One Erlang branch: closed-form maximum-likelihood rate n / mean.
            p, lam = np.ones(1), np.array([r[0] / mean])
            return (r, p, lam), float(erlang_log_pdf(x, r[0], lam[0]).sum()), None
        r_arr = np.asarray(r, dtype=float)
        # Java: equal weights, lambda_i = r_i / mean + 10^(i - 2).
        p0 = np.full(m, 1.0 / m)
        lam0 = r_arr / mean + 10.0 ** (np.arange(m) - 2.0)

        def step(params):
            p, lam = params
            with np.errstate(divide="ignore"):
                q, ll = mixture_e_step(np.log(p), self._log_densities(r, lam))
            sq = q.sum(axis=0)
            sqx = q.T @ x
            new_p = sq / x.size
            # An empty branch (sum q x = 0) keeps its rate.
            new_lam = np.where(sqx > 0.0, r_arr * sq / np.where(sqx > 0.0, sqx, 1.0), lam)
            return (new_p, new_lam), ll

        try:
            em = run_em(step, (p0, lam0), tol=self.tol, max_iter=self.max_iter)
        except FloatingPointError:
            return (r, p0, lam0), -math.inf, None
        p, lam = em.params
        return (r, p, lam), self._log_likelihood_of(r, p, lam), em
