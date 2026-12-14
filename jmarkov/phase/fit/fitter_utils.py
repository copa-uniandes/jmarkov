"""
jmarkov/phase/fit/fitter_utils.py

Functions shared by the fitting algorithms, continuous and discrete. In the Java
implementation, the sample statistics are in FitterUtils and 
the rest is reused in each fitter.
In this implementation, everything that is used by more than one fitter lives in this module.

Sections
--------
    Sample moments and rounding      (Java: FitterUtils)
    Order-two moment matching        (MomentsACPH2Fit, MomentsADPH2Fit)
    EM algorithm                     (EMHyperExpoFit, EMHyperErlangFit, EMPhaseFit)

Order-two moment matching
-------------------------
Telek and Heindl (2002) give the same closed form for the acyclic PH of order
two in both cases only the auxiliary quantities b and d
change:
    continuous (raw moments m1, m2, m3):
        d = 2 m1^2 - m2,            b = 3 m1 m2 - m3
    discrete (factorial moments f1, f2, f3):
        d = 2 f1^2 - 2 f1 - f2,     b = 3 f1 f2 - 6 (f1 + f2 - f1^2) - f3
    both:
        c = 3 m2^2 - 2 m1 m3

and the parameters (p, r1, r2) are the initial probability of the first phase
and the exit rates in the case of continuous or exit probabilities in the case of 
discrete of the two phases.

EM algorithm
------------
The hyper-exponential and hyper-Erlang fitters are mixtures, so both use
mixture_e_step with erlang_log_pdf (an exponential is an Erlang with
one phase). run_em drives any EM iteration, including the general PH fit.
Java evaluates the E-step in linear scale, p_ni = w_i f_i(x_n) / sum_j w_j f_j(x_n);
for large rates or observations every f_i(x_n) underflows to 0 and the
quotient is 0/0 = NaN. In log scale it is computed with log-sum-exp.

Authors: Juanita Carrascal Mendez, Luciana Bacci Tarazona
Advisor: Juan Fernando Perez Bernal
Version: 1.0
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, List, Tuple

import numpy as np
import numpy.typing as npt
from scipy.special import gammaln, logsumexp

__all__ = [
    "power_moment_k", "factorial_moment_k", "floor_tol", "ceil_tol", "sqrt_tol",
    "ORDER2_PRECISION", "solve_order2", "clip_to_bounds",
    "EMResult", "erlang_log_pdf", "mixture_e_step", "run_em",
]


# -----------------------------------------------------------------------------
# Sample moments and rounding (Java: FitterUtils)
# -----------------------------------------------------------------------------

def _sample(data: npt.ArrayLike) -> np.ndarray:
    x = np.asarray(data, dtype=float).ravel()
    if x.size == 0:
        raise ValueError("data is empty.")
    return x


def _order(k: int) -> int:
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise TypeError(f"k must be an integer; got {type(k).__name__}.")
    if k < 1:
        raise ValueError(f"k must be >= 1; got {k}.")
    return int(k)


def power_moment_k(data: npt.ArrayLike, k: int) -> float:
    """
    Sample k-th power moment, (1/N) sum_i x_i^k.

    Java: FitterUtils.powerMomentK(double[], int).
    """
    k = _order(k)
    return float(np.mean(_sample(data) ** k))


def factorial_moment_k(data: npt.ArrayLike, k: int) -> float:
    """
    Sample k-th descending factorial moment, (1/N) sum_i x_i (x_i - 1) ... (x_i - k + 1).

    Java: FitterUtils.factMomentK(int[], int).
    """
    k = _order(k)
    x = _sample(data)
    terms = np.ones_like(x)
    for j in range(k):
        terms *= x - j
    return float(terms.mean())


def floor_tol(x: float, eps: float) -> int:
    """
    Floor of x, rounding up when x is within eps of the next integer.

    Changes: 
    - Python: Uses math.floor instead of (int) for negative values.
    - Java: FitterUtils.floor(double, double), which truncates with (int)x and is
    therefore wrong for negative x.
    """
    f = math.floor(x)
    return f + 1 if abs(x - (f + 1)) < eps else f


def ceil_tol(x: float, eps: float) -> int:
    """
    Ceiling of x, rounding down when x is within eps of the previous integer.

    Java: FitterUtils.ceil(double, double); see floor_tol for negative x.
    """
    c = math.ceil(x)
    return c - 1 if abs(x - (c - 1)) < eps else c


def sqrt_tol(x: float, eps: float) -> float:
    """
    Square root that returns 0 when |x| < eps, so that a small negative
    rounding error does not produce NaN. 
    Java: FitterUtils.sqrt(double, double).
    """
    if abs(x) < eps:
        return 0.0
    if x < 0:
        raise ValueError(f"sqrt_tol: x = {x} is negative beyond the tolerance {eps}.")
    return math.sqrt(x)


# -----------------------------------------------------------------------------
# Order-two moment matching (MomentsACPH2Fit, MomentsADPH2Fit)
# -----------------------------------------------------------------------------

#: Threshold on |c| below which the order-two solution degenerates to one
#: phase.
ORDER2_PRECISION = 1e-5


def solve_order2(m1: float, b: float, c: float, d: float,
                 precision: float = ORDER2_PRECISION) -> Tuple[float, float, float]:
    """
    Closed-form parameters (p, r1, r2) of an acyclic PH of order two.

    The moments must be feasible; the caller computes b, c and d with the
    formulas of its case. When |c| <= precision the
    solution has one phase: p = 0 and r1 = r2 = 1 / m1.

    A discriminant b^2 - 6 c d that is negative only by rounding is set to 0.
    The roots (b -/+ sqrt(D)) / c are evaluated as 6 d / (b +/- sqrt(D)) when
    the numerator would cancel.
    """
    if abs(c) <= precision:
        r = 1.0 / m1
        return 0.0, r, r
    root = math.sqrt(max(b * b - 6.0 * c * d, 0.0))
    minus = 6.0 * d / (b + root) if b > 0 else (b - root) / c
    plus = 6.0 * d / (b - root) if b < 0 else (b + root) / c
    if c > 0:
        p = (-b + 6.0 * m1 * d + root) / (b + root)
        return p, minus, plus
    p = (b - 6.0 * m1 * d + root) / (-b + root)
    return p, plus, minus


def clip_to_bounds(value: float, lower: float, upper: float, *,
                   name: str = "Third moment", rtol: float = 1e-9) -> float:
    """
    Return value if it lies in [lower, upper]; otherwise the nearest bound,
    with a RuntimeWarning (Java prints a message).

    Values outside by less than rtol (relative) are erased so that
    moments computed from an exact distribution are not reported as corrected.
    """
    value = float(value)
    slack = rtol * max(1.0, abs(value))
    if value < lower - slack or value > upper + slack:
        fixed = lower if value < lower else upper
        warnings.warn(f"{name} {value} is not representable; it was replaced "
                      f"by {fixed}.", RuntimeWarning, stacklevel=3)
        return fixed
    return min(max(value, lower), upper)



# -----------------------------------------------------------------------------
# EM Algorithm
# -----------------------------------------------------------------------------

def erlang_log_pdf(x: npt.ArrayLike, r: int, lam: float) -> np.ndarray:
    """
    Log-density of an Erlang(r, lam) at the points x (x >= 0):
    r log(lam) + (r - 1) log(x) - lam x - log((r - 1)!).

    At x = 0 the density is lam for r = 1 and 0 (log = -inf) for r > 1.
    """
    x = np.asarray(x, dtype=float)
    if r < 1 or lam <= 0:
        raise ValueError(f"Erlang needs r >= 1 and lam > 0; got r = {r}, lam = {lam}.")
    with np.errstate(divide="ignore"):
        log_x = np.log(x) if r > 1 else np.zeros_like(x)
    return r * np.log(lam) + (r - 1) * log_x - lam * x - gammaln(r)


def mixture_e_step(log_weights: npt.ArrayLike, log_densities: np.ndarray
                   ) -> Tuple[np.ndarray, float]:
    """
    E-step of a finite mixture.

    Parameters
    ----------
    log_weights : shape (K,)
        log w_k of the mixture weights (-inf for an empty branch).
    log_densities : shape (N, K)
        log f_k(x_n) of each branch at each observation.

    Returns
    -------
    resp : shape (N, K)
        Posterior probabilities p_nk = w_k f_k(x_n) / sum_j w_j f_j(x_n).
    log_lh : float
        Log-likelihood sum_n log sum_k w_k f_k(x_n) of the current parameters.
    """
    log_terms = np.asarray(log_densities, dtype=float) + np.asarray(log_weights)
    log_mix = logsumexp(log_terms, axis=1)
    if not np.all(np.isfinite(log_mix)):
        raise FloatingPointError("Some observation has zero density under every "
                                 "branch of the mixture.")
    return np.exp(log_terms - log_mix[:, None]), float(log_mix.sum())


@dataclass
class EMResult:
    """Outcome of run_em."""

    params: Any
    log_lh: float
    n_iter: int
    converged: bool
    history: List[float] = field(default_factory=list)


def run_em(step: Callable[[Any], Tuple[Any, float]], params: Any, *,
           tol: float, max_iter: int) -> EMResult:
    """
    Iterate params, log_lh = step(params) until the log-likelihood changes
    by less than tol or max_iter iterations.

    step performs one E-step and one M-step and returns the new
    parameters together with their log-likelihood. 
    Changes: In the Java implementation, the algorithm runs one extra
    iteration (it stops when iter > maxIter)
    In this implementation, at most max_iter are run.
    """
    if max_iter < 1:
        raise ValueError(f"max_iter must be >= 1; got {max_iter}.")
    history: List[float] = []
    log_lh = -np.inf
    for it in range(1, max_iter + 1):
        params, new_lh = step(params)
        history.append(new_lh)
        if abs(new_lh - log_lh) < tol:
            return EMResult(params, new_lh, it, True, history)
        log_lh = new_lh
    return EMResult(params, log_lh, max_iter, False, history)
