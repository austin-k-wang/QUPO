"""Quantile Utility Policy Optimization (QUPO) advantages.

For a prompt group of ``G`` scalar rewards and largest optimized inference
budget ``T <= G-1``, QUPO uses objective weights
``q_k = c_alpha * k**alpha`` and terminal advantage

    A_i = sum_{k=1}^{T} c_alpha * k**(alpha + 1) a_i^{(k)}

where ``a_i^{(k)}`` is the leave-one-out difference between the average Best-of-k
reward over k-subsets that include rollout ``i`` and those that exclude it.
The default ``alpha=-1`` recovers the original harmonic objective and unit
effective advantage weights. Optional q_k normalization chooses ``c_alpha`` so
those effective weights average to one; otherwise ``c_alpha=1``. A positive
``single_k`` retains only that one term and its original coefficient.

Computation is exact via sorted-rank binomial prefix/suffix scans in
``O(G log G + G T)`` time. Combinatorial weights are evaluated in float64.
The result is a non-differentiable Monte Carlo coefficient: callers should not
backpropagate through it.
"""

from __future__ import annotations

import numpy as np


def build_binomial_table(G: int) -> np.ndarray:
    """Build a float64 Pascal triangle of binomial coefficients.

    Entries that are combinatorially undefined (``m > n``) remain 0.0, matching
    the convention ``C(n, m) = 0`` for ``m < 0``, ``m > n``, or ``n < 0``.

    Args:
        G: Maximum ``n`` for which ``C[n, m]`` is required. Typically the
            rollout group size. Must be a non-negative integer.

    Returns:
        C: Array of shape ``[G + 1, G + 1]`` with ``C[n, m] = binom(n, m)``
            in float64.
    """
    if G < 0:
        raise ValueError(f"G must be non-negative, got {G}")
    C = np.zeros((G + 1, G + 1), dtype=np.float64)
    C[:, 0] = 1.0
    for n in range(1, G + 1):
        C[n, n] = 1.0
        for m in range(1, n):
            C[n, m] = C[n - 1, m - 1] + C[n - 1, m]
    return C


def compute_best_of_k_advantage(
    rewards: np.ndarray,
    k: int,
    binomial: np.ndarray | None = None,
) -> np.ndarray:
    """Compute leave-one-out Best-of-k advantages for one prompt group.

    For each rollout ``i`` this returns

        a_i^{(k)} = E[Best@k | i included] - E[Best@k | i excluded]

    using the exact U-statistic over all k-subsets of the group, without
    enumerating those subsets.

    Args:
        rewards: Scalar terminal rewards of shape ``[G]``.
        k: Best-of-k inference budget. Must satisfy ``1 <= k <= G - 1``.
        binomial: Optional precomputed Pascal table of shape at least
            ``[G + 1, G + 1]``. Built internally when omitted.

    Returns:
        advantages: Array of shape ``[G]`` in the original rollout order.
            The values already sum to zero (up to float64 rounding).
    """
    r = np.asarray(rewards, dtype=np.float64).reshape(-1)
    G = int(r.shape[0])
    if G < 2:
        raise ValueError(f"Need at least 2 rollouts to form a leave-one-out group, got G={G}")
    if not (1 <= k <= G - 1):
        raise ValueError(f"k must satisfy 1 <= k <= G-1, got k={k}, G={G}")

    C = binomial if binomial is not None else build_binomial_table(G)
    order = np.argsort(r, kind="mergesort")
    r_sorted = r[order]

    # 0-index q corresponds to sorted rank j = q + 1.
    # own_term[q] = r_(j) * C(j-1, k-1)
    own_coeff = C[np.arange(G), k - 1]
    own_term = r_sorted * own_coeff

    # Exclusive prefix: P_j = sum_{l < j} r_l C(l-1, k-1)
    prefix = np.cumsum(own_term) - own_term

    # Exclusive included-case suffix: S_in_j = sum_{l > j} r_l C(l-2, k-2)
    suffix_in_term = np.zeros(G, dtype=np.float64)
    if k >= 2:
        # q >= 1: l = q+1 => l-2 = q-1
        suffix_in_term[1:] = r_sorted[1:] * C[np.arange(G - 1), k - 2]
    suffix_in = np.cumsum(suffix_in_term[::-1])[::-1] - suffix_in_term

    # Exclusive excluded-case suffix: S_out_j = sum_{l > j} r_l C(l-2, k-1)
    suffix_out_term = np.zeros(G, dtype=np.float64)
    suffix_out_term[1:] = r_sorted[1:] * C[np.arange(G - 1), k - 1]
    suffix_out = np.cumsum(suffix_out_term[::-1])[::-1] - suffix_out_term

    denom_in = C[G - 1, k - 1]
    denom_out = C[G - 1, k]
    u = (own_term + suffix_in) / denom_in
    v = (prefix + suffix_out) / denom_out
    a_sorted = u - v

    inverse_order = np.empty(G, dtype=np.int64)
    inverse_order[order] = np.arange(G)
    return a_sorted[inverse_order]


def compute_qupo_advantage(
    rewards: np.ndarray,
    T: int,
    normalize_weights: bool = False,
    advantage_scale: float = 1.0,
    alpha: float = -1.0,
    single_k: int = 0,
) -> np.ndarray:
    """Compute the QUPO advantage for one prompt group.

    Power-weighted objective:

        J_T = sum_{k=1}^{T} c_alpha * k**alpha B_k

    Corresponding terminal advantage:

        A_i = sum_{k=1}^{T} c_alpha * k**(alpha + 1) a_i^{(k)}

    The extra factor of ``k`` comes from the k-sample policy gradient. With
    the default ``alpha=-1``, this reduces exactly to the original objective
    ``sum B_k/k`` and advantage ``sum a_i^{(k)}``. Setting ``single_k`` to
    a positive budget keeps only that term, with the same coefficient it has
    inside this sum. For ``alpha=-0.5``, no normalization, and ``k=16``, that
    coefficient is exactly 4.

    ``T`` is clamped to ``G - 1`` so the same config works for smaller groups
    (for example 1-GPU OCR with ``G=8``). A requested single budget is not
    clamped: it must already lie in ``1..min(T, G-1)``. Advantages are not
    mean/std normalized; they are already centered for ``T <= G - 1``.

    Args:
        rewards: Scalar terminal rewards of shape ``[G]``.
        T: Largest Best-of-k budget included in the objective. Clamped to
            ``min(T, G - 1)``. Must be at least 1 before clamping.
        normalize_weights: If True, multiply every objective weight by
            ``c_alpha = T / sum_{j=1}^{T} j**(alpha + 1)``. This makes the
            average effective advantage weight
            ``w_k = c_alpha * k**(alpha + 1)`` equal to one. The constant is
            computed from the full ``1..T`` range even when only one budget
            is selected.
        advantage_scale: Global multiplier applied after the per-budget
            coefficients and optional q_k normalization. The default ``1``
            leaves those coefficients unchanged. For one selected budget
            ``k``, setting this to
            ``sum_{j=1}^{T} j**(alpha+1) / (k**(alpha+1))`` places the full
            mixture coefficient sum on ``a_i^{(k)}``. With ``alpha=-0.5``,
            ``T=16``, no normalization, and ``k=16``, the Python 3.10
            training environment uses multiplier ``11.117299150035652``,
            giving ``44.46919660014261 * a_i^{(16)}``.
        alpha: Exponent in the objective schedule
            ``q_k = k**alpha``. Must be finite. The default ``-1`` preserves
            the original ``q_k=1/k`` objective.
        single_k: Budget to retain. ``0`` sums every budget from 1 through
            ``T``. A positive value retains only ``a_i^{(single_k)}``
            multiplied by its mixture coefficient.

    Returns:
        advantage: Array of shape ``[G]`` in the original rollout order,
            suitable as a detached policy-gradient coefficient.

    Raises:
        ValueError: If the group is too small, ``T`` is below 1, ``alpha`` is
            non-finite, or ``single_k`` is outside ``0..min(T, G-1)``.
    """
    r = np.asarray(rewards, dtype=np.float64).reshape(-1)
    G = int(r.shape[0])
    if G < 2:
        raise ValueError(f"Need at least 2 rollouts to form a leave-one-out group, got G={G}")
    if T < 1:
        raise ValueError(f"T must be at least 1, got {T}")
    T = min(int(T), G - 1)
    single_k = int(single_k)
    if single_k < 0 or single_k > T:
        raise ValueError(
            "single_k must be 0 or satisfy "
            f"1 <= single_k <= min(T, G-1)={T}, got {single_k}"
        )
    budgets = range(1, T + 1) if single_k == 0 else (single_k,)
    alpha = float(alpha)
    if not np.isfinite(alpha):
        raise ValueError(f"alpha must be finite, got {alpha}")
    normalization_constant = 1.0
    if normalize_weights:
        effective_weight_sum = sum(
            k ** (alpha + 1.0)
            for k in range(1, T + 1)
        )
        if not np.isfinite(effective_weight_sum) or effective_weight_sum <= 0:
            raise ValueError(
                "Effective weight sum must be finite and positive, "
                f"got {effective_weight_sum}"
            )
        normalization_constant = T / effective_weight_sum

    C = build_binomial_table(G)
    order = np.argsort(r, kind="mergesort")
    r_sorted = r[order]
    ranks = np.arange(G)
    lower_ranks = np.arange(G - 1)

    total_sorted = np.zeros(G, dtype=np.float64)
    for k in budgets:
        own_term = r_sorted * C[ranks, k - 1]
        prefix = np.cumsum(own_term) - own_term

        suffix_in_term = np.zeros(G, dtype=np.float64)
        if k >= 2:
            suffix_in_term[1:] = r_sorted[1:] * C[lower_ranks, k - 2]
        suffix_in = np.cumsum(suffix_in_term[::-1])[::-1] - suffix_in_term

        suffix_out_term = np.zeros(G, dtype=np.float64)
        suffix_out_term[1:] = r_sorted[1:] * C[lower_ranks, k - 1]
        suffix_out = np.cumsum(suffix_out_term[::-1])[::-1] - suffix_out_term

        u = (own_term + suffix_in) / C[G - 1, k - 1]
        v = (prefix + suffix_out) / C[G - 1, k]
        effective_weight = (
            normalization_constant
            * k ** (alpha + 1.0)
        )
        total_sorted += effective_weight * (u - v)

    total_sorted = total_sorted * float(advantage_scale)

    inverse_order = np.empty(G, dtype=np.int64)
    inverse_order[order] = np.arange(G)
    return total_sorted[inverse_order]
