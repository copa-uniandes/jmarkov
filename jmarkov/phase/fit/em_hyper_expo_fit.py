"""
jmarkov/phase/fit/em_hyper_expo_fit.py

Maximum-likelihood fit of a hyper-exponential distribution with the EM
algorithm (Khayari, Sadre and Haverkort, 2003). Java: jphase.fit.EMHyperExpoFit.

For each order n = 1, ..., max_phases the EM algorithm fits a mixture of n
exponentials, and the order with the largest log-likelihood is returned.

    E-step:  p_ni = w_i l_i exp(-l_i x_n) / sum_j w_j l_j exp(-l_j x_n)
    M-step:  w_i = (1/N) sum_n p_ni,    l_i = sum_n p_ni / sum_n p_ni x_n

Authors: Juanita Carrascal Mendez, Luciana Bacci Tarazona
Advisor: Juan Fernando Perez Bernal
Version: 1.0
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import numpy.typing as npt

from ..continuous.dense_cont_phase_var import DenseContPhaseVar
from .abstract_cont_phase_fitter import AbstractContPhaseFitter
from .fitter_utils import erlang_log_pdf, mixture_e_step, run_em

__all__ = ["EMHyperExpoFit", "OrderResult"]


@dataclass
class OrderResult:
    """EM result for one number of phases."""

    n: int
    log_lh: float
    n_iter: int
    converged: bool
    probs: np.ndarray
    rates: np.ndarray


class EMHyperExpoFit(AbstractContPhaseFitter):
    """
    Hyper-exponential fit by maximum likelihood (EM).

    Parameters
    ----------
    data : array_like of non-negative floats
        Observations
    max_phases : int
        Largest order tried
    tol : float
        Stop when the log-likelihood changes by less than tol between iterations (Java: 1e-4)
    max_iter : int
        Maximum EM iterations per order (Java: 300)

    Attributes (after fit)
    ----------------------
    n, probs, rates : selected order and its parameters.
    log_lh : log-likelihood of the returned variable.
    results : list of OrderResult, one per order tried.
    """

    def __init__(self, data: npt.ArrayLike, max_phases: int = 15, tol: float = 1e-4,
                 max_iter: int = 300) -> None:
        super().__init__(data)
        if max_phases < 1:
            raise ValueError(f"max_phases must be >= 1; got {max_phases}.")
        if np.all(self._data == 0):
            raise ValueError("All observations are zero; no exponential fits them.")
        self.max_phases = int(max_phases)
        self.tol = float(tol)
        self.max_iter = int(max_iter)
        self.n: Optional[int] = None
        self.probs: Optional[np.ndarray] = None
        self.rates: Optional[np.ndarray] = None
        self.results: List[OrderResult] = []

    # -------------------------------------------------------------------------
    # Fit
    # -------------------------------------------------------------------------

    def fit(self) -> DenseContPhaseVar:
        """Fit every order from 1 to max_phases and return the most likely one."""
        self.results = [self.fit_order(n) for n in range(1, self.max_phases + 1)]
        best = self.results[0]
        for res in self.results[1:]:
            if res.log_lh > best.log_lh:  # ties keep fewer phases
                best = res
        self.n, self.probs, self.rates = best.n, best.probs, best.rates
        self.log_lh = best.log_lh
        self.var = DenseContPhaseVar.hyper_expo(self.rates, self.probs)
        return self.var

    def fit_order(self, n: int) -> OrderResult:
        """Run the EM algorithm with n exponentials (Java: doFitN)."""
        probs, rates = self.initial_parameters(n)
        result = run_em(self._em_step, (probs, rates), tol=self.tol,
                        max_iter=self.max_iter)
        probs, rates = result.params
        keep = probs > 0  # branches that loses all its weight are removed
        return OrderResult(n, result.log_lh, result.n_iter, result.converged,
                           probs[keep], rates[keep])

    @staticmethod
    def initial_parameters(n: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Starting point: w_i = 0.9 * 10^(-i) / (1 - 10^(-n)) and
        l_i = 10^(1 - i), i = 0, ..., n - 1. 
        So the weights are added up to one and the
        rates span n orders of magnitude.
        """
        i = np.arange(n)
        return 0.9 * 10.0 ** (-i) / (1.0 - 10.0 ** (-n)), 10.0 ** (1 - i)

    # -----------------------------------------------------------------------------
    # EM STEP
    # -----------------------------------------------------------------------------

    def _log_densities(self, rates: np.ndarray) -> np.ndarray:
        return np.column_stack([erlang_log_pdf(self._data, 1, lam) for lam in rates])

    def _em_step(self, params: Tuple[np.ndarray, np.ndarray]
                 ) -> Tuple[Tuple[np.ndarray, np.ndarray], float]:
        probs, rates = params
        with np.errstate(divide="ignore"):
            log_w = np.log(probs)
        resp, _ = mixture_e_step(log_w, self._log_densities(rates))
        weight = resp.sum(axis=0)
        weighted_x = resp.T @ self._data
        new_probs = weight / self._data.size
        # A branch whose posterior weight underflows to zero keeps its rate and
        # weight 0 (Java divides 0 / 0).
        alive = weight > 0
        new_rates = rates.copy()
        new_rates[alive] = weight[alive] / weighted_x[alive]
        new_probs[~alive] = 0.0
        # Java returns the log-likelihood of the updated parameters.
        with np.errstate(divide="ignore"):
            _, log_lh = mixture_e_step(np.log(new_probs), self._log_densities(new_rates))
        return (new_probs, new_rates), log_lh
