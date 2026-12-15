"""Non-negative least-squares (NNLS) solvers for spectral fitting."""

import os

import numpy as np
import scipy.optimize
from numba import jit
from numpy.typing import NDArray
from scipy import sparse as sp

from wfss_tools.config import resolve_n_cores
from wfss_tools.utils import float_dtype, limit_threadpools

__all__ = [
    "_nnls_gram_cd",
    "_polish_active_set_gram",
    "_solve_nnls",
]


@jit(nopython=True, fastmath=True, nogil=True, cache=True)
def _nnls_gram_cd(
    G: NDArray[np.float64],
    c: NDArray[np.float64],
    max_iters: int = 2000,
    tol: float = 1e-8,
) -> tuple[NDArray[np.float64], int]:
    """
    Solve normal-equation NNLS via active-set cyclic coordinate descent.

    Minimises :math:`\\frac{1}{2} \\beta^T G \\beta - c^T \\beta` subject
    to :math:`\\beta \\ge 0`.

    Parameters
    ----------
    G : ndarray of float, shape (p, p)
        Symmetric positive semi-definite Gram matrix :math:`X^T X`.
    c : ndarray of float, shape (p,)
        Right-hand side projection vector :math:`X^T y`.
    max_iters : int, optional
        Maximum number of coordinate descent sweeps, by default ``2000``.
    tol : float, optional
        Convergence tolerance on the maximum coordinate update during
        full KKT sweeps, by default ``1e-8``.

    Returns
    -------
    beta : ndarray of float, shape (p,)
        Non-negative solution vector.
    it : int
        Number of iterations executed.
    """
    p = len(c)
    beta = np.zeros(p, dtype=np.float64)
    grad = -c.copy()
    active = np.zeros(p, dtype=np.bool_)

    it = 0
    for it in range(1, max_iters + 1):
        max_diff = 0.0
        full_sweep = (it == 1) or (it % 10 == 0)
        for j in range(p):
            if not full_sweep and not active[j]:
                continue
            g_jj = G[j, j]
            if g_jj <= 0.0:
                continue
            old_b = beta[j]
            new_b = old_b - grad[j] / g_jj
            if new_b < 0.0:
                new_b = 0.0
            diff = new_b - old_b
            if diff != 0.0:
                beta[j] = new_b
                active[j] = new_b > 0.0
                if abs(diff) > max_diff:
                    max_diff = abs(diff)
                for i in range(p):
                    grad[i] += diff * G[j, i]

        if full_sweep and max_diff < tol:
            break

    return beta, it


def _polish_active_set_gram(
    X_csc: sp.csc_matrix,
    y_scaled: NDArray[np.floating],
    beta_init: NDArray[np.floating],
    ridge: float = 1e-12,
    kkt_tol: float = 1e-5,
    max_outer: int = 5,
) -> NDArray[np.float64]:
    """
    Refine a sparse BVLS solution using the active-support Gram matrix.

    Forms the small Gram system :math:`G_S = X_S^T X_S` restricted to the
    active support :math:`S = \\{j : \\beta_j > 0\\}` and iteratively pulls
    in any KKT-violating columns.

    Parameters
    ----------
    X_csc : scipy.sparse.csc_matrix, shape (n_active, p)
        Sparse column-compressed design matrix.
    y_scaled : ndarray of float, shape (n_active,)
        Target data vector.
    beta_init : ndarray of float, shape (p,)
        Initial non-negative coefficient estimate.
    ridge : float, optional
        Diagonal Tikhonov regularisation added to :math:`G_S` for
        numerical stability, by default ``1e-12``.
    kkt_tol : float, optional
        Tolerance on negative gradient violations when screening inactive
        columns, by default ``1e-5``.
    max_outer : int, optional
        Maximum number of outer active-set refinement rounds, by default
        ``5``.

    Returns
    -------
    beta : ndarray of float, shape (p,)
        Refined non-negative coefficient vector.
    """

    beta = np.asarray(beta_init, dtype=np.float64).copy()
    active = beta > 0.0

    for _ in range(max_outer):
        s_idx = np.flatnonzero(active)
        if len(s_idx) == 0:
            break

        X_s = X_csc[:, s_idx]
        G_s = (X_s.T @ X_s).toarray().astype(np.float64, copy=False)
        G_s[np.diag_indices_from(G_s)] += ridge
        c_s = np.asarray(X_s.T @ y_scaled, dtype=np.float64)

        beta_s, _ = _nnls_gram_cd(G_s, c_s, max_iters=2000, tol=1e-9)
        beta[:] = 0.0
        beta[s_idx] = beta_s
        active = beta > 0.0

        resid = y_scaled - X_s @ beta_s.astype(X_s.dtype)
        neg_grad = np.asarray(X_csc.T @ resid, dtype=np.float64)
        neg_grad[active] = -np.inf

        violators = np.flatnonzero(neg_grad > kkt_tol)
        if len(violators) == 0:
            break
        if len(violators) > 64:
            top = np.argpartition(neg_grad[violators], -64)[-64:]
            violators = violators[top]
        active[violators] = True

    return beta


def _solve_nnls(
    X: sp.csc_matrix | NDArray[np.floating],
    y: NDArray[np.floating],
    method: str,
    max_iters: int,
    tol: float,
    nnls_threads: int,
    gram_polish: bool = False,
) -> tuple[NDArray[np.float64], int]:
    """
    Solve non-negative least squares for sparse CSC or dense matrices.

    Minimises :math:`\\|X \\beta - y\\|_2^2` subject to
    :math:`\\beta \\ge 0`.

    Parameters
    ----------
    X : scipy.sparse.csc_matrix or ndarray of float, shape (n_active, n_cols)
        Sparse CSC or Fortran-contiguous dense design matrix.
    y : ndarray of float, shape (n_active,)
        Target observation vector.
    method : {"adelie", "scipy"}
        NNLS solver backend to use. Falls back to ``"scipy"`` if
        ``"adelie"`` is unavailable.
    max_iters : int
        Maximum number of solver iterations.
    tol : float
        Convergence tolerance for the solver.
    nnls_threads : int
        Number of OpenMP threads passed to `adelie`.
    gram_polish : bool, optional
        If ``True`` and ``X`` is sparse, polish the active support using
        `_polish_active_set_gram`, by default ``False``.

    Returns
    -------
    coeffs : ndarray of float, shape (n_cols,)
        Best-fit non-negative coefficient vector.
    iters : int
        Number of solver iterations performed (``0`` for ``"scipy"``).
    """
    eff_threads = resolve_n_cores(nnls_threads)
    is_sparse = sp.issparse(X)
    n_cols = X.shape[1]

    if method == "adelie":
        try:
            os.environ.setdefault("OMP_PROC_BIND", "FALSE")
            import adelie
        except ImportError:
            method = "scipy"
        else:
            with limit_threadpools(eff_threads):
                if is_sparse:
                    X_ad = adelie.matrix.sparse(X, n_threads=eff_threads)
                else:
                    X_ad = adelie.matrix.dense(X, n_threads=eff_threads)

                state = adelie.solver.bvls(
                    X_ad,
                    y,
                    lower=np.zeros(n_cols, dtype=y.dtype),
                    upper=np.full(n_cols, np.inf, dtype=y.dtype),
                    max_iters=max_iters,
                    tol=tol,
                    n_threads=eff_threads,
                )
                state.solve()
                coeffs = np.array(state.beta, dtype=np.float64, copy=True)
                iters = int(state.iters)
                del state, X_ad

                if gram_polish and is_sparse:
                    coeffs = _polish_active_set_gram(
                        X, y, coeffs, kkt_tol=min(float(tol), 1e-5)
                    )
                return coeffs, iters

    if method == "scipy":
        with limit_threadpools(eff_threads):
            X_dense = (
                np.asfortranarray(X.toarray(), dtype=float_dtype) if is_sparse else X
            )
            coeffs, _ = scipy.optimize.nnls(X_dense, y, maxiter=max_iters)
            return np.asarray(coeffs, dtype=np.float64), 0

    raise ValueError(
        f"Unsupported `nnls_method` '{method}'. Supported methods: 'scipy', 'adelie'."
    )
