"""
jmarkov/phase/discrete/abstract_disc_phase_var.py

Abstract discrete phase-type distribution N ~ DPH(alpha, T).

Consolidates the Java hierarchy
JMarkovElement -> PhaseVar -> DiscPhaseVar -> AbstractDiscPhaseVar.
Concrete classes implement the storage policy (``_to_storage``),
``new_var`` and ``copy``; the public interface mirrors AbstractContPhaseVar.

Conventions
-----------
    alpha_0 = 1 - alpha @ 1               P(N = 0)
    t       = 1 - T @ 1                   one-step absorption probabilities
    P(N = k) = alpha T^(k-1) t, k >= 1
    S(k) = P(N > k) = alpha T^k 1,        F(k) = 1 - S(k)
    E[N(N-1)...(N-k+1)] = k! alpha (I - T)^(-k) T^(k-1) 1

Authors: Juanita Carrascal Mendez, Luciana Bacci Tarazona
Advisor: Juan Fernando Perez Bernal
Version: 1.0
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Any, Tuple, Union

import numpy as np
import numpy.typing as npt
from scipy import sparse
from scipy.sparse import csgraph

from ..matrix_utils import (
    EPS,
    check_sub_stochastic_matrix,
    check_sub_stochastic_vector,
    coerce_representation,
    concat_cols,
    concat_quad,
    concat_vectors,
    eye_like,
    factorial_to_raw,
    format_representation,
    is_sparse,
    kronecker,
    kronecker_col_vector_mx,
    kronecker_mx_col_vector,
    kronecker_vectors,
    mat0,
    mult_vector,
    solve_power,
    to_dense,
    vec0,
)

ArrayLike = npt.ArrayLike
IntOrArray = Union[int, np.ndarray]
FloatOrArray = Union[float, np.ndarray]

__all__ = ["AbstractDiscPhaseVar"]


class AbstractDiscPhaseVar(ABC):
    """
    Abstract discrete phase-type distribution DPH(alpha, T).

    N is the number of steps until absorption of a discrete-time Markov chain
    with transient phases 1..n and one absorbing state.

    Parameters
    ----------
    alpha : array_like, shape (n,)
        Sub-stochastic initial vector; alpha_0 = 1 - sum(alpha) = P(N = 0).
    T : array_like or scipy.sparse matrix, shape (n, n)
        Sub-stochastic transition matrix among transient phases. Absorption
        must be reachable from every phase (spectral radius of T below one).
    validate : bool
        Validate the representation (default True).
    tol : float
        Validation tolerance.
    """

    __hash__ = None  # type: ignore[assignment]  # mutable, value-based equality

    # =========================================================================
    # CONSTRUCTION
    # =========================================================================

    def __init__(self, alpha: ArrayLike, T: Any, *, validate: bool = True,
                 tol: float = EPS) -> None:
        self._tol = float(tol)
        self._set_representation(alpha, T, validate)

    def _set_representation(self, alpha: ArrayLike, T: Any, validate: bool) -> None:
        a, M, n = coerce_representation(alpha, T)
        if n == 0:
            raise ValueError("A phase-type distribution needs at least one phase.")
        # Private float64 copies: no aliasing with caller arrays (Java stores references).
        a = np.array(a, dtype=float)
        M = M.astype(float) if is_sparse(M) else np.array(M, dtype=float)
        M = self._to_storage(M)
        if validate:
            self._validate(a, M, self._tol)
        a.setflags(write=False)
        if not is_sparse(M):
            M.setflags(write=False)
        self._alpha, self._T = a, M

    # =========================================================================
    # PROPERTIES
    # =========================================================================

    @property
    def alpha(self) -> np.ndarray:
        """Initial vector (read-only view). Assignment is validated."""
        return self._alpha

    @alpha.setter
    def alpha(self, value: ArrayLike) -> None:
        self._set_representation(value, self._T, True)

    @property
    def T(self):
        """Transition matrix: read-only if dense, a copy if sparse. Assignment is validated."""
        return self._T.copy() if is_sparse(self._T) else self._T

    @T.setter
    def T(self, value: Any) -> None:
        self._set_representation(self._alpha, value, True)

    def set_representation(self, alpha: ArrayLike, T: Any, *,
                           validate: bool = True) -> None:
        """Replace (alpha, T) at once; needed when the number of phases changes."""
        self._set_representation(alpha, T, validate)

    @property
    def n_phases(self) -> int:
        """Number of transient phases."""
        return int(self._alpha.shape[0])

    @property
    def vec0(self) -> float:
        """Probability mass at zero, alpha_0 = 1 - alpha @ 1 = P(N = 0)."""
        return vec0(self._alpha)

    @property
    def mat0(self) -> np.ndarray:
        """Absorption vector t = 1 - T @ 1."""
        return mat0(self._T, discrete=True)

    @property
    def tol(self) -> float:
        """Validation tolerance."""
        return self._tol

    # =========================================================================
    # VALIDATION
    # =========================================================================

    @staticmethod
    def _validate(alpha: np.ndarray, T: Any, tol: float) -> None:
        """Raise ValueError if (alpha, T) is not a valid discrete PH."""
        if not check_sub_stochastic_vector(alpha, tol):
            raise ValueError(
                f"alpha must satisfy alpha_i >= 0 and sum(alpha) <= 1 "
                f"(min = {alpha.min():.6g}, sum = {alpha.sum():.6g})."
            )
        # Java never validates the discrete matrix.
        if not check_sub_stochastic_matrix(T, tol):
            raise ValueError(
                "T must be sub-stochastic and transient: T_ij >= 0, row sums "
                "<= 1, and absorption reachable from every phase."
            )

    # =========================================================================
    # DISTRIBUTION FUNCTIONS
    # =========================================================================

    @staticmethod
    def _indices(k: ArrayLike, name: str = "k") -> Tuple[np.ndarray, Tuple[int, ...]]:
        """Flatten k into an int64 array; every entry must be integer-valued."""
        arr = np.asarray(k)
        if arr.dtype == bool:
            raise TypeError(f"{name} must contain integers, not booleans.")
        if not (np.issubdtype(arr.dtype, np.integer)
                or np.issubdtype(arr.dtype, np.floating)):
            raise TypeError(f"{name} must contain integers; got dtype {arr.dtype}.")
        flat = arr.ravel()
        if np.issubdtype(flat.dtype, np.floating):
            if not np.all(np.isfinite(flat)) or np.any(flat != np.round(flat)):
                raise ValueError(
                    f"{name} must be integer-valued; a DPH lives on the integers."
                )
        return flat.astype(np.int64), arr.shape

    @staticmethod
    def _restore(values: np.ndarray, shape: Tuple[int, ...]):
        if shape == ():
            value = values[0]
            return int(value) if np.issubdtype(values.dtype, np.integer) else float(value)
        return values.reshape(shape)

    def _alpha_power(self, ks: np.ndarray) -> np.ndarray:
        """Rows alpha T^k for every k in ks (k >= 0), sharing the products."""
        rows = np.zeros((ks.size, self.n_phases))
        if ks.size == 0:
            return rows
        order = np.argsort(ks, kind="stable")
        v = np.array(self._alpha, dtype=float)
        current = 0
        dense_T = None if is_sparse(self._T) else self._T
        for idx in order:
            gap = int(ks[idx]) - current
            if gap > 0:
                if dense_T is not None and gap > self.n_phases:
                    # Repeated squaring is cheaper than gap vector products.
                    v = v @ np.linalg.matrix_power(dense_T, gap)
                else:
                    for _ in range(gap):
                        v = np.asarray(self._T.T @ v).ravel()
                current = int(ks[idx])
            rows[idx] = v
        return rows

    def survival(self, k: ArrayLike) -> FloatOrArray:
        """Survival function S(k) = P(N > k) = alpha T^k 1; S(k) = 1 for k < 0."""
        ks, shape = self._indices(k)
        res = np.ones(ks.size)
        nonneg = ks >= 0
        res[nonneg] = self._alpha_power(ks[nonneg]).sum(axis=1)
        return self._restore(np.clip(res, 0.0, 1.0), shape)

    def cdf(self, k: ArrayLike) -> FloatOrArray:
        """Cumulative distribution F(k) = 1 - S(k); F(0) = alpha_0."""
        ks, shape = self._indices(k)
        return self._restore(1.0 - np.asarray(self.survival(ks), dtype=float), shape)

    def pmf(self, k: ArrayLike) -> FloatOrArray:
        """Probability mass P(N = k) = alpha T^(k-1) t; P(N = 0) = alpha_0."""
        ks, shape = self._indices(k)
        res = np.zeros(ks.size)
        res[ks == 0] = self.vec0
        positive = ks >= 1
        res[positive] = self._alpha_power(ks[positive] - 1) @ self.mat0
        return self._restore(np.clip(res, 0.0, 1.0), shape)

    def prob(self, a: ArrayLike, b: ArrayLike) -> FloatOrArray:
        """P(a < N <= b) = F(b) - F(a); zero when b <= a."""
        a_flat, a_shape = self._indices(a, "a")
        b_flat, b_shape = self._indices(b, "b")
        a_arr, b_arr = np.broadcast_arrays(a_flat.reshape(a_shape),
                                           b_flat.reshape(b_shape))
        diff = (np.asarray(self.cdf(b_arr), dtype=float)
                - np.asarray(self.cdf(a_arr), dtype=float))
        res = np.where(b_arr > a_arr, np.maximum(diff, 0.0), 0.0)
        return float(res) if res.ndim == 0 else res

    def quantile(self, p: ArrayLike, k_max: int = 10 ** 6):
        """
        Generalized inverse Q(p) = min{k >= 0 : F(k) >= p}.

        Q(p) = 0 for p <= alpha_0. Q(1) is the largest point of the support,
        or inf when the support is unbounded. k_max caps the search.
        """
        ps = np.asarray(p, dtype=float)
        flat = ps.ravel()
        if np.isnan(flat).any() or np.any((flat < 0.0) | (flat > 1.0)):
            raise ValueError("p must be in [0, 1].")
        values = [self._quantile_scalar(float(q), int(k_max)) for q in flat]
        if ps.shape == ():
            return values[0]
        if any(math.isinf(v) for v in values):
            return np.array(values, dtype=float).reshape(ps.shape)
        return np.array(values, dtype=np.int64).reshape(ps.shape)

    def _has_bounded_support(self) -> bool:
        """True when no cycle is reachable from alpha, i.e. alpha T^k = 0 for k >= n."""
        G = sparse.csr_array(self._T, dtype=float)
        G.eliminate_zeros()
        start = np.flatnonzero(self._alpha > 0.0)
        if start.size == 0:
            return True
        reached = np.zeros(self.n_phases, dtype=bool)
        for s in start:
            reached[csgraph.breadth_first_order(G, s, return_predecessors=False)] = True
        sub = G[reached][:, reached]
        if np.any(sub.diagonal() > 0.0):
            return False
        _, labels = csgraph.connected_components(sub, directed=True,
                                                 connection="strong")
        return np.bincount(labels).max() == 1

    def _quantile_scalar(self, p: float, k_max: int):
        # Java runs Newton on a step function; F is piecewise constant, so the
        # quantile is found by propagating S(k) until it drops to 1 - p.
        if self.vec0 >= p - EPS:
            return 0
        if p >= 1.0:
            if not self._has_bounded_support():
                return math.inf
            k_max = self.n_phases  # alpha T^n = 0 exactly
            target = 0.0
        else:
            target = 1.0 - p + EPS
        v = np.array(self._alpha, dtype=float)
        for k in range(1, k_max + 1):
            v = np.asarray(self._T.T @ v).ravel()
            if float(v.sum()) <= target:
                return k
        raise RuntimeError(
            f"Quantile for p = {p} not reached within k_max = {k_max} steps."
        )

    def median(self) -> int:
        """Median, Q(0.5)."""
        return self.quantile(0.5)

    # =========================================================================
    # MOMENTS
    # =========================================================================

    @staticmethod
    def _order(k: Any) -> int:
        if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
            raise TypeError(f"k must be an integer; got {type(k).__name__}.")
        if k < 0:
            raise ValueError(f"k must be >= 0; got {k}.")
        return int(k)

    def factorial_moment(self, k: int) -> float:
        """
        k-th descending factorial moment E[N(N-1)...(N-k+1)].

        Equals k! alpha (I - T)^(-k) T^(k-1) 1; it is the value that Java's
        moment(k) returns.
        """
        k = self._order(k)
        if k == 0:
            return 1.0
        v = np.ones(self.n_phases)
        for _ in range(k - 1):
            v = np.asarray(self._T @ v).ravel()
        # (I - T)^(-1) and T commute, so the solves can follow the products.
        v = solve_power(eye_like(self._T) - self._T, k, v)
        return float(math.factorial(k) * (self._alpha @ v))

    def moment(self, k: int) -> float:
        """
        k-th raw moment E[N^k].

        Obtained from the factorial moments with Stirling numbers of the second
        kind: E[N^k] = sum_j S(k, j) E[N(N-1)...(N-j+1)]. Java returns the
        factorial moment here and then uses it as a raw moment in variance().
        """
        k = self._order(k)
        if k == 0:
            return 1.0
        return factorial_to_raw([self.factorial_moment(j) for j in range(1, k + 1)])

    def expected_value(self) -> float:
        """Return E[N] = alpha (I - T)^(-1) 1."""
        return self.factorial_moment(1)

    def variance(self) -> float:
        """Return Var[N] = E[N(N-1)] + E[N] - E[N]^2."""
        m1 = self.factorial_moment(1)
        return self.factorial_moment(2) + m1 - m1 * m1

    def std_deviation(self) -> float:
        """Return the standard deviation."""
        return math.sqrt(max(self.variance(), 0.0))

    def scv(self) -> float:
        """Return the squared coefficient of variation, Var[N] / E[N]^2."""
        m1 = self.expected_value()
        if m1 == 0.0:  # only when alpha = 0 (N = 0 a.s.)
            raise ValueError("scv is undefined when E[N] = 0.")
        return self.variance() / (m1 * m1)

    def cv(self) -> float:
        """Return the coefficient of variation, std / E[N]."""
        return math.sqrt(max(self.scv(), 0.0))

    # =========================================================================
    # LOSS FUNCTIONS (left as TODO in Java)
    # =========================================================================

    def _loss_vectors(self) -> Tuple[np.ndarray, np.ndarray]:
        I_minus_T = eye_like(self._T) - self._T
        w1 = solve_power(I_minus_T, 1)
        w2 = solve_power(I_minus_T, 1, w1)
        return w1, w2

    def loss_function_1(self, k: ArrayLike) -> FloatOrArray:
        """
        First-order loss L1(k) = E[(N - k)^+] = sum_{j >= k} S(j).

        For k >= 0, L1(k) = alpha T^k (I - T)^(-1) 1; for k < 0, E[N] - k.
        """
        ks, shape = self._indices(k)
        w1, _ = self._loss_vectors()
        res = np.zeros(ks.size)
        nonneg = ks >= 0
        res[nonneg] = self._alpha_power(ks[nonneg]) @ w1
        neg = ~nonneg
        if neg.any():
            res[neg] = float(self._alpha @ w1) - ks[neg]
        return self._restore(res, shape)

    def loss_function_2(self, k: ArrayLike) -> FloatOrArray:
        """
        Second-order loss L2(k) = sum_{j >= k} L1(j) = E[Y (Y + 1)] / 2,
        with Y = (N - k)^+.

        For k >= 0, L2(k) = alpha T^k (I - T)^(-2) 1; for k < 0,
        L2(k) = L2(0) - k E[N] + (-k)(1 - k) / 2.
        """
        ks, shape = self._indices(k)
        w1, w2 = self._loss_vectors()
        res = np.zeros(ks.size)
        nonneg = ks >= 0
        res[nonneg] = self._alpha_power(ks[nonneg]) @ w2
        neg = ~nonneg
        if neg.any():
            m = -ks[neg].astype(float)
            res[neg] = float(self._alpha @ w2) + m * float(self._alpha @ w1) \
                + 0.5 * m * (m + 1.0)
        return self._restore(res, shape)

    # =========================================================================
    # CLOSURE OPERATIONS
    # =========================================================================

    @staticmethod
    def _require_disc(other: Any, op: str) -> "AbstractDiscPhaseVar":
        if not isinstance(other, AbstractDiscPhaseVar):
            raise TypeError(f"{op} requires a discrete phase-type variable; "
                            f"got {type(other).__name__}.")
        return other

    @staticmethod
    def _check_probability(p: float, name: str = "p") -> float:
        p = float(p)
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"{name} must be in [0, 1]; got {p}.")
        return p

    def sum(self, other: "AbstractDiscPhaseVar") -> "AbstractDiscPhaseVar":
        """
        Convolution N1 + N2 of independent variables.

            gamma = [alpha, alpha_0 beta],   C = [[T, t beta], [0, S]]
        """
        other = self._require_disc(other, "sum")
        if not np.any(self._alpha):  # N1 = 0 a.s.
            return self.new_var(other._alpha, other._T)
        if not np.any(other._alpha):  # N2 = 0 a.s.
            return self.copy()
        n1, n2 = self.n_phases, other.n_phases
        gamma = concat_vectors(self._alpha, self.vec0 * other._alpha)
        C = concat_quad(self._T, mult_vector(self.mat0, other._alpha),
                        np.zeros((n2, n1)), other._T)
        return self.new_var(gamma, C)

    def mix(self, p: float, other: "AbstractDiscPhaseVar") -> "AbstractDiscPhaseVar":
        """
        Mixture: N1 with probability p, N2 with probability 1 - p.

            gamma = [p alpha, (1 - p) beta],   C = diag(T, S)
        """
        other = self._require_disc(other, "mix")
        p = self._check_probability(p)
        n1, n2 = self.n_phases, other.n_phases
        gamma = concat_vectors(p * self._alpha, (1.0 - p) * other._alpha)
        C = concat_quad(self._T, np.zeros((n1, n2)), np.zeros((n2, n1)), other._T)
        return self.new_var(gamma, C)

    def min(self, other: "AbstractDiscPhaseVar") -> "AbstractDiscPhaseVar":
        """
        Minimum min(N1, N2): both chains move at every step.

            gamma = alpha (x) beta,   C = T (x) S
        """
        other = self._require_disc(other, "min")
        return self.new_var(kronecker_vectors(self._alpha, other._alpha),
                            kronecker(self._T, other._T))

    def max(self, other: "AbstractDiscPhaseVar") -> "AbstractDiscPhaseVar":
        """
        Maximum max(N1, N2), with n1 n2 + n1 + n2 phases.

            gamma = [alpha (x) beta, beta_0 alpha, alpha_0 beta]
            C = [[T (x) S, T (x) s, t (x) S],
                 [0,       T,       0      ],
                 [0,       0,       S      ]]

        Java copies the continuous construction (Kronecker sum and identity
        blocks), which assumes that only one chain moves at a time. In
        discrete time both chains move at every step, so the joint block is
        the Kronecker product and the surviving chain also moves in the step
        where the other one is absorbed. Java's rows can add up to more than one.
        """
        other = self._require_disc(other, "max")
        n1, n2 = self.n_phases, other.n_phases
        gamma = concat_vectors(
            kronecker_vectors(self._alpha, other._alpha),
            concat_vectors(other.vec0 * self._alpha, self.vec0 * other._alpha),
        )
        to_single = concat_cols(kronecker_mx_col_vector(self._T, other.mat0),
                                kronecker_col_vector_mx(self.mat0, other._T))
        singles = concat_quad(self._T, np.zeros((n1, n2)),
                              np.zeros((n2, n1)), other._T)
        C = concat_quad(kronecker(self._T, other._T), to_single,
                        np.zeros((n1 + n2, n1 * n2)), singles)
        return self.new_var(gamma, C)

    def sum_geom(self, p: float) -> "AbstractDiscPhaseVar":
        """
        Sum of M ~ Geometric(p) iid copies, M in {1, 2, ...}.

            c = 1 / (1 - (1 - p) alpha_0)
            gamma = c alpha,   C = T + (1 - p) c t alpha

        The factor c accounts for the copies that start absorbed (length zero).
        Java omits it, which is exact only when alpha_0 = 0.
        """
        p = float(p)
        if not 0.0 < p <= 1.0:
            raise ValueError(f"p must be in (0, 1]; got {p}.")
        c = 1.0 / (1.0 - (1.0 - p) * self.vec0)
        C = self._T + (1.0 - p) * c * mult_vector(self.mat0, self._alpha)
        return self.new_var(c * self._alpha, C)

    def sum_ph(self, B: Union["AbstractDiscPhaseVar", Tuple[ArrayLike, ArrayLike]]
               ) -> "AbstractDiscPhaseVar":
        """
        Sum of M ~ DPH(beta, S) iid copies of this variable.

            K     = (I - alpha_0 S)^(-1)
            gamma = alpha (x) (beta K)
            C     = T (x) I + (t alpha) (x) (K S)

        B is a discrete PH variable or a pair (beta, S). Java solves K against
        the identity of the wrong size (n1 instead of n2) and multiplies the
        restart term by an extra (1 - alpha_0).
        """
        if isinstance(B, AbstractDiscPhaseVar):
            beta, S = B._alpha, to_dense(B._T)
        else:
            beta, S, _ = coerce_representation(*B)
            S = to_dense(S)
        m = S.shape[0]
        K = np.linalg.inv(np.eye(m) - self.vec0 * S)
        gamma = kronecker_vectors(self._alpha, beta @ K)
        C = (kronecker(self._T, eye_like(self._T, m))
             + kronecker(mult_vector(self.mat0, self._alpha), K @ S))
        return self.new_var(gamma, C)

    # =========================================================================
    # TEXT AND EQUALITY
    # =========================================================================

    def label(self) -> str:
        """Short label (Java: label())."""
        return f"DPH - {self.n_phases} Phases"

    def description(self, include_stats: bool = False) -> str:
        """Multi-line representation; statistics are computed only on request."""
        stats = None
        if include_stats:
            stats = {"E[N]": self.expected_value(), "Var[N]": self.variance(),
                     "SCV": self.scv()}
        return format_representation("Discrete Phase-Type Distribution",
                                     self._alpha, self._T, "T", stats)

    def __str__(self) -> str:
        return self.description()

    def __repr__(self) -> str:
        return f"{type(self).__name__}(n_phases={self.n_phases})"

    def __eq__(self, other: object) -> bool:
        """Exact equality of representations (not of distributions)."""
        if not isinstance(other, AbstractDiscPhaseVar):
            return NotImplemented
        if self.n_phases != other.n_phases or not np.array_equal(self._alpha,
                                                                 other._alpha):
            return False
        A, B = self._T, other._T
        if is_sparse(A) or is_sparse(B):
            return (sparse.csr_matrix(A) != sparse.csr_matrix(B)).nnz == 0
        return bool(np.array_equal(A, B))

    def allclose(self, other: "AbstractDiscPhaseVar", rtol: float = 1e-9,
                 atol: float = 1e-12) -> bool:
        """Equality of representations up to a tolerance."""
        other = self._require_disc(other, "allclose")
        return (self.n_phases == other.n_phases
                and np.allclose(self._alpha, other._alpha, rtol=rtol, atol=atol)
                and np.allclose(to_dense(self._T), to_dense(other._T),
                                rtol=rtol, atol=atol))

    # =========================================================================
    # ABSTRACT CONTRACT
    # =========================================================================

    @abstractmethod
    def _to_storage(self, T: Any) -> Any:
        """Convert T to the storage format of the concrete class."""

    @abstractmethod
    def new_var(self, alpha: ArrayLike, T: Any) -> "AbstractDiscPhaseVar":
        """Build a variable of the same concrete class for a closure result."""

    @abstractmethod
    def copy(self) -> "AbstractDiscPhaseVar":
        """Return an independent copy of the same concrete class."""
