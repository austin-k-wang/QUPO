"""Shared paired distribution analyses for test-time-scaling experiments."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd


RewardValue = Callable[[Mapping[str, Any], str], float]
RANK_BANDS = (
    (0.0, 0.5, "0-50%"),
    (0.5, 0.75, "50-75%"),
    (0.75, 0.9, "75-90%"),
    (0.9, 0.95, "90-95%"),
    (0.95, 0.975, "95-97.5%"),
    (0.975, 0.99, "97.5-99%"),
    (0.99, 1.0, "99-100%"),
)


@dataclass(frozen=True)
class PairedDistributionAnalysis:
    """Hold common paired TTS analysis tables and dense order statistics.

    Attributes:
        prompt_ids: Integer prompt IDs in the row order used by dense arrays.
        reward_metrics: Reward metric names in the first array dimension.
        base_order_statistics: Sorted base rewards with shape
            ``[metrics, prompts, samples]``.
        candidate_order_statistics: Sorted candidate rewards with shape
            ``[metrics, prompts, samples]``.
        order_statistics: Long-form per-prompt, per-rank reward table.
        transfer_metrics: Aggregate Best-of-N transfer statistics and paired
            bootstrap intervals.
        quantile_shift: Raw same-rank candidate-minus-base shifts.
        centered_quantile_shift: Same-rank shifts after per-prompt mean
            centering.
        rank_band_contributions: Exact rank-band contributions to ``A_N``.
        base_difficulty_analysis: Transfer metrics within base-Best@1
            quintiles.
    """

    prompt_ids: np.ndarray
    reward_metrics: tuple[str, ...]
    base_order_statistics: np.ndarray
    candidate_order_statistics: np.ndarray
    order_statistics: pd.DataFrame
    transfer_metrics: pd.DataFrame
    quantile_shift: pd.DataFrame
    centered_quantile_shift: pd.DataFrame
    rank_band_contributions: pd.DataFrame
    base_difficulty_analysis: pd.DataFrame


def best_of_n_rank_weights(
    sample_count: int,
    n_values: Sequence[int],
) -> np.ndarray:
    """Build exact order-statistic weights for Best-of-N U-statistics.

    Args:
        sample_count: Number of IID rewards observed for each prompt.
        n_values: Positive sample budgets, each no greater than
            ``sample_count``.

    Returns:
        Float64 array with shape ``[sample_count, len(n_values)]``. Column
        ``k`` sums to one and weights sorted reward rank ``j`` by the
        probability that rank is the maximum of a uniformly selected subset.

    Raises:
        ValueError: If the sample count or any requested budget is invalid.
    """
    if sample_count <= 0:
        raise ValueError("sample_count must be positive")
    requested = [int(value) for value in n_values]
    if (
        not requested
        or len(requested) != len(set(requested))
        or any(value < 1 or value > sample_count for value in requested)
    ):
        raise ValueError(
            f"n_values must be unique values in [1, {sample_count}]"
        )
    weights = np.zeros((sample_count, len(requested)), dtype=np.float64)
    for column, n in enumerate(requested):
        denominator = math.comb(sample_count, n)
        for zero_based_rank in range(n - 1, sample_count):
            weights[zero_based_rank, column] = (
                math.comb(zero_based_rank, n - 1) / denominator
            )
        if not np.isclose(weights[:, column].sum(), 1.0, atol=1e-12):
            raise AssertionError(f"Best-of-{n} rank weights do not sum to one")
    return weights


def _bootstrap_weights(
    prompt_count: int,
    replicates: int,
    seed: int,
) -> np.ndarray:
    """Construct paired prompt-bootstrap averaging weights.

    Args:
        prompt_count: Number of shared prompts in the comparison.
        replicates: Positive number of bootstrap replicates.
        seed: Deterministic NumPy random seed.

    Returns:
        Float64 matrix with shape ``[replicates, prompt_count]``. Multiplying
        this matrix by any prompt-major statistic applies the same resampled
        prompt indices to both model conditions and every reward metric.

    Raises:
        ValueError: If prompt or replicate counts are not positive.
    """
    if prompt_count <= 0 or replicates <= 0:
        raise ValueError("prompt_count and replicates must be positive")
    rng = np.random.default_rng(seed)
    draws = rng.integers(
        0, prompt_count, size=(replicates, prompt_count)
    )
    weights = np.zeros((replicates, prompt_count), dtype=np.float64)
    np.add.at(
        weights,
        (
            np.repeat(np.arange(replicates), prompt_count),
            draws.reshape(-1),
        ),
        1.0 / prompt_count,
    )
    return weights


def _interval(values: np.ndarray) -> tuple[float, float]:
    """Return a finite-aware percentile bootstrap interval.

    Args:
        values: One-dimensional bootstrap estimates. Undefined ratio
            replicates may be represented by ``NaN``.

    Returns:
        The 2.5th and 97.5th finite percentiles, or ``(NaN, NaN)`` when no
        finite estimates are available.
    """
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return float("nan"), float("nan")
    return tuple(float(value) for value in np.percentile(finite, [2.5, 97.5]))


def _safe_ratio(numerator: Any, denominator: Any) -> np.ndarray:
    """Divide scaling gains while marking zero-denominator ratios undefined.

    Args:
        numerator: Scalar or array candidate scaling gains.
        denominator: Matching scalar or array base scaling gains.

    Returns:
        Float64 NumPy array with ``NaN`` where the absolute denominator is at
        most ``1e-12``.
    """
    top = np.asarray(numerator, dtype=np.float64)
    bottom = np.asarray(denominator, dtype=np.float64)
    result = np.full(np.broadcast_shapes(top.shape, bottom.shape), np.nan)
    np.divide(top, bottom, out=result, where=np.abs(bottom) > 1e-12)
    return result


def _difficulty_quintiles(
    prompt_ids: np.ndarray,
    base_best_at_one: np.ndarray,
) -> np.ndarray:
    """Assign deterministic equal-count quintiles from base prompt quality.

    Args:
        prompt_ids: Prompt IDs with shape ``[prompts]``.
        base_best_at_one: Per-prompt base mean rewards with shape ``[prompts]``.

    Returns:
        String labels ``Q1-hardest`` through ``Q5-easiest`` with shape
        ``[prompts]``. Ties are broken by prompt ID solely to keep bins stable.
    """
    prompt_ids = np.asarray(prompt_ids)
    values = np.asarray(base_best_at_one, dtype=np.float64)
    order = np.lexsort((prompt_ids, values))
    labels = np.empty(len(values), dtype=object)
    names = (
        "Q1-hardest",
        "Q2",
        "Q3",
        "Q4",
        "Q5-easiest",
    )
    for ordinal, prompt_index in enumerate(order):
        bin_index = min(4, ordinal * 5 // len(values))
        labels[prompt_index] = names[bin_index]
    return labels


def _paired_reward_arrays(
    base_grouped: Mapping[int, Sequence[Mapping[str, Any]]],
    candidate_grouped: Mapping[int, Sequence[Mapping[str, Any]]],
    reward_metrics: Sequence[str],
    reward_value: RewardValue,
) -> tuple[np.ndarray, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Load aligned finite reward matrices from two grouped score tables.

    Args:
        base_grouped: Base score records keyed by prompt ID.
        candidate_grouped: Candidate score records keyed by prompt ID.
        reward_metrics: Names passed to ``reward_value``.
        reward_value: Callback returning one finite scalar reward from a score
            record and metric name.

    Returns:
        Prompt IDs and a mapping from metric name to ``(base, candidate)``
        float64 arrays, each with shape ``[prompts, samples]`` and rows ordered
        by ``sample_idx``.

    Raises:
        ValueError: If prompt IDs, sample indices, sample counts, or reward
            values are not exactly paired and finite.
    """
    if set(base_grouped) != set(candidate_grouped) or not base_grouped:
        raise ValueError("Base and candidate prompt IDs must match and be non-empty")
    metrics = tuple(str(metric) for metric in reward_metrics)
    if not metrics or len(metrics) != len(set(metrics)):
        raise ValueError("reward_metrics must be non-empty and unique")
    prompt_ids = np.asarray(sorted(base_grouped), dtype=np.int64)
    arrays: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    expected_samples: int | None = None
    for metric in metrics:
        base_rows: list[list[float]] = []
        candidate_rows: list[list[float]] = []
        for prompt_id in prompt_ids:
            base = sorted(
                base_grouped[int(prompt_id)],
                key=lambda row: int(row["sample_idx"]),
            )
            candidate = sorted(
                candidate_grouped[int(prompt_id)],
                key=lambda row: int(row["sample_idx"]),
            )
            base_indices = [int(row["sample_idx"]) for row in base]
            candidate_indices = [int(row["sample_idx"]) for row in candidate]
            if base_indices != candidate_indices or base_indices != list(
                range(len(base_indices))
            ):
                raise ValueError(
                    f"Prompt {prompt_id} has unpaired sample indices"
                )
            if expected_samples is None:
                expected_samples = len(base)
            if len(base) != expected_samples or len(candidate) != expected_samples:
                raise ValueError("Every prompt must have the same sample count")
            base_rows.append(
                [float(reward_value(row, metric)) for row in base]
            )
            candidate_rows.append(
                [float(reward_value(row, metric)) for row in candidate]
            )
        base_array = np.asarray(base_rows, dtype=np.float64)
        candidate_array = np.asarray(candidate_rows, dtype=np.float64)
        if not np.isfinite(base_array).all() or not np.isfinite(
            candidate_array
        ).all():
            raise ValueError(f"Metric {metric} contains non-finite rewards")
        arrays[metric] = (base_array, candidate_array)
    return prompt_ids, arrays


def _transfer_rows(
    base_curves: np.ndarray,
    candidate_curves: np.ndarray,
    n_values: Sequence[int],
    bootstrap_weights: np.ndarray,
    reward_metric: str,
    difficulty_bin: str | None = None,
) -> list[dict[str, Any]]:
    """Compute aggregate transfer metrics and paired bootstrap intervals.

    Args:
        base_curves: Per-prompt base Best-of-N values with shape
            ``[prompts, len(n_values)]``.
        candidate_curves: Shape-matched candidate Best-of-N values.
        n_values: Sample budgets corresponding to curve columns.
        bootstrap_weights: Prompt-resampling weights with shape
            ``[replicates, prompts]``.
        reward_metric: Reward name copied to output rows.
        difficulty_bin: Optional base-difficulty label copied to output rows.

    Returns:
        One row per sample budget containing absolute curves, gains, ``A_N``,
        ``D_N``, ``R_N``, and percentile intervals for the three transfer
        statistics.
    """
    base_mean = base_curves.mean(axis=0)
    candidate_mean = candidate_curves.mean(axis=0)
    boot_base = bootstrap_weights @ base_curves
    boot_candidate = bootstrap_weights @ candidate_curves
    rows = []
    for index, n in enumerate(n_values):
        base_gain = base_mean[index] - base_mean[0]
        candidate_gain = candidate_mean[index] - candidate_mean[0]
        advantage = candidate_mean[index] - base_mean[index]
        scaling_difference = advantage - (
            candidate_mean[0] - base_mean[0]
        )
        ratio = float(_safe_ratio(candidate_gain, base_gain))
        boot_advantage = boot_candidate[:, index] - boot_base[:, index]
        boot_scaling_difference = boot_advantage - (
            boot_candidate[:, 0] - boot_base[:, 0]
        )
        boot_ratio = _safe_ratio(
            boot_candidate[:, index] - boot_candidate[:, 0],
            boot_base[:, index] - boot_base[:, 0],
        )
        a_low, a_high = _interval(boot_advantage)
        d_low, d_high = _interval(boot_scaling_difference)
        r_low, r_high = _interval(boot_ratio)
        rows.append(
            {
                "difficulty_bin": difficulty_bin or "all",
                "reward_metric": reward_metric,
                "n": int(n),
                "base_best_at_n": base_mean[index],
                "candidate_best_at_n": candidate_mean[index],
                "base_scaling_gain": base_gain,
                "candidate_scaling_gain": candidate_gain,
                "a_n": advantage,
                "a_n_ci_low": a_low,
                "a_n_ci_high": a_high,
                "d_n": scaling_difference,
                "d_n_ci_low": d_low,
                "d_n_ci_high": d_high,
                "r_n": ratio,
                "r_n_ci_low": r_low,
                "r_n_ci_high": r_high,
            }
        )
    return rows


def analyze_paired_distributions(
    base_grouped: Mapping[int, Sequence[Mapping[str, Any]]],
    candidate_grouped: Mapping[int, Sequence[Mapping[str, Any]]],
    reward_metrics: Sequence[str],
    reward_value: RewardValue,
    n_values: Sequence[int],
    bootstrap_replicates: int,
    bootstrap_seed: int,
    rank_band_n_values: Sequence[int] = (8, 32, 128),
) -> PairedDistributionAnalysis:
    """Compute the common paired reward-distribution analysis.

    Args:
        base_grouped: Complete base score rows keyed by prompt ID.
        candidate_grouped: Complete candidate score rows keyed by prompt ID.
        reward_metrics: Reward names analyzed independently.
        reward_value: Callback mapping a score row and reward name to a scalar.
        n_values: Best-of-N budgets to include in transfer outputs.
        bootstrap_replicates: Number of paired prompt-bootstrap replicates.
        bootstrap_seed: Deterministic bootstrap seed.
        rank_band_n_values: Budgets at which exact rank contributions are
            grouped into the seven paper rank bands.

    Returns:
        ``PairedDistributionAnalysis`` containing dense arrays and all common
        long-form result tables.

    Raises:
        ValueError: If score pairing, rewards, budgets, or bootstrap settings
            are invalid.
        AssertionError: If rank-band contributions fail to reconstruct
            candidate-minus-base Best-of-N differences.
    """
    prompt_ids, reward_arrays = _paired_reward_arrays(
        base_grouped,
        candidate_grouped,
        reward_metrics,
        reward_value,
    )
    sample_count = next(iter(reward_arrays.values()))[0].shape[1]
    n_values = tuple(int(value) for value in n_values)
    rank_weights = best_of_n_rank_weights(sample_count, n_values)
    selected_band_n = tuple(
        int(value)
        for value in rank_band_n_values
        if int(value) in set(n_values)
    )
    if not selected_band_n:
        selected_band_n = (max(n_values),)
    bootstrap = _bootstrap_weights(
        len(prompt_ids), bootstrap_replicates, bootstrap_seed
    )
    order_rows: list[dict[str, Any]] = []
    transfer_rows: list[dict[str, Any]] = []
    quantile_rows: list[dict[str, Any]] = []
    centered_rows: list[dict[str, Any]] = []
    contribution_rows: list[dict[str, Any]] = []
    difficulty_rows: list[dict[str, Any]] = []
    dense_base: list[np.ndarray] = []
    dense_candidate: list[np.ndarray] = []

    for metric_index, metric in enumerate(reward_metrics):
        base, candidate = reward_arrays[str(metric)]
        base_ordered = np.sort(base, axis=1)
        candidate_ordered = np.sort(candidate, axis=1)
        dense_base.append(base_ordered)
        dense_candidate.append(candidate_ordered)
        base_means = base.mean(axis=1)
        candidate_means = candidate.mean(axis=1)
        raw_shift = candidate_ordered - base_ordered
        base_centered = base_ordered - base_means[:, None]
        candidate_centered = candidate_ordered - candidate_means[:, None]
        centered_shift = candidate_centered - base_centered
        difficulty = _difficulty_quintiles(prompt_ids, base_means)

        base_curves = base_ordered @ rank_weights
        candidate_curves = candidate_ordered @ rank_weights
        transfer_rows.extend(
            _transfer_rows(
                base_curves,
                candidate_curves,
                n_values,
                bootstrap,
                str(metric),
            )
        )

        for rank_index in range(sample_count):
            rank = rank_index + 1
            raw_boot = bootstrap @ raw_shift[:, rank_index]
            centered_boot = bootstrap @ centered_shift[:, rank_index]
            raw_low, raw_high = _interval(raw_boot)
            centered_low, centered_high = _interval(centered_boot)
            quantile_rows.append(
                {
                    "reward_metric": str(metric),
                    "rank": rank,
                    "quantile": rank / sample_count,
                    "base_reward": base_ordered[:, rank_index].mean(),
                    "candidate_reward": candidate_ordered[:, rank_index].mean(),
                    "shift": raw_shift[:, rank_index].mean(),
                    "ci_low": raw_low,
                    "ci_high": raw_high,
                }
            )
            centered_rows.append(
                {
                    "reward_metric": str(metric),
                    "rank": rank,
                    "quantile": rank / sample_count,
                    "base_centered_reward": base_centered[
                        :, rank_index
                    ].mean(),
                    "candidate_centered_reward": candidate_centered[
                        :, rank_index
                    ].mean(),
                    "shift": centered_shift[:, rank_index].mean(),
                    "ci_low": centered_low,
                    "ci_high": centered_high,
                }
            )
            for prompt_index, prompt_id in enumerate(prompt_ids):
                order_rows.append(
                    {
                        "prompt_id": int(prompt_id),
                        "reward_metric": str(metric),
                        "difficulty_bin": difficulty[prompt_index],
                        "rank": rank,
                        "quantile": rank / sample_count,
                        "base_reward": base_ordered[
                            prompt_index, rank_index
                        ],
                        "candidate_reward": candidate_ordered[
                            prompt_index, rank_index
                        ],
                        "raw_shift": raw_shift[prompt_index, rank_index],
                        "base_centered_reward": base_centered[
                            prompt_index, rank_index
                        ],
                        "candidate_centered_reward": candidate_centered[
                            prompt_index, rank_index
                        ],
                        "centered_shift": centered_shift[
                            prompt_index, rank_index
                        ],
                    }
                )

        for n in selected_band_n:
            n_index = n_values.index(n)
            per_rank_contribution = raw_shift * rank_weights[:, n_index]
            reconstructed = per_rank_contribution.sum(axis=1)
            expected = candidate_curves[:, n_index] - base_curves[:, n_index]
            if not np.allclose(reconstructed, expected, atol=1e-12):
                raise AssertionError(
                    f"Rank contributions do not reconstruct A_{n}"
                )
            band_total = 0.0
            for lower, upper, label in RANK_BANDS:
                rank_fractions = (
                    np.arange(1, sample_count + 1, dtype=np.float64)
                    / sample_count
                )
                mask = (rank_fractions > lower) & (rank_fractions <= upper)
                prompt_contribution = per_rank_contribution[:, mask].sum(
                    axis=1
                )
                boot_values = bootstrap @ prompt_contribution
                ci_low, ci_high = _interval(boot_values)
                estimate = prompt_contribution.mean()
                band_total += estimate
                contribution_rows.append(
                    {
                        "reward_metric": str(metric),
                        "n": n,
                        "rank_band": label,
                        "rank_start_exclusive": lower,
                        "rank_end_inclusive": upper,
                        "contribution": estimate,
                        "ci_low": ci_low,
                        "ci_high": ci_high,
                    }
                )
            if not np.isclose(
                band_total,
                expected.mean(),
                atol=1e-12,
            ):
                raise AssertionError(
                    f"Rank bands do not sum to aggregate A_{n}"
                )

        for bin_index, bin_name in enumerate(
            ("Q1-hardest", "Q2", "Q3", "Q4", "Q5-easiest")
        ):
            mask = difficulty == bin_name
            if not mask.any():
                continue
            subgroup_bootstrap = _bootstrap_weights(
                int(mask.sum()),
                bootstrap_replicates,
                bootstrap_seed + 1000 * (metric_index + 1) + bin_index,
            )
            difficulty_rows.extend(
                _transfer_rows(
                    base_curves[mask],
                    candidate_curves[mask],
                    n_values,
                    subgroup_bootstrap,
                    str(metric),
                    difficulty_bin=bin_name,
                )
            )

    return PairedDistributionAnalysis(
        prompt_ids=prompt_ids,
        reward_metrics=tuple(str(metric) for metric in reward_metrics),
        base_order_statistics=np.stack(dense_base),
        candidate_order_statistics=np.stack(dense_candidate),
        order_statistics=pd.DataFrame(order_rows),
        transfer_metrics=pd.DataFrame(transfer_rows),
        quantile_shift=pd.DataFrame(quantile_rows),
        centered_quantile_shift=pd.DataFrame(centered_rows),
        rank_band_contributions=pd.DataFrame(contribution_rows),
        base_difficulty_analysis=pd.DataFrame(difficulty_rows),
    )


def _save_figure(figure: Any, destination: Path) -> None:
    """Save and close one shared analysis figure.

    Args:
        figure: Matplotlib figure to serialize.
        destination: PNG output path whose parent already exists.

    Returns:
        None. The figure is written at 200 DPI and then closed.
    """
    import matplotlib.pyplot as plt

    figure.savefig(
        destination,
        dpi=200,
        bbox_inches="tight",
        metadata={"Software": "flow_grpo.tts_distribution_analysis"},
    )
    plt.close(figure)


def _plot_shift(
    frame: pd.DataFrame,
    destination: Path,
    title: str,
    ylabel: str,
) -> None:
    """Plot one raw or centered rank-shift table with confidence bands.

    Args:
        frame: Shift DataFrame with reward, quantile, estimate, and interval
            columns as produced by ``analyze_paired_distributions``.
        destination: PNG output path.
        title: Figure title.
        ylabel: Vertical-axis label.

    Returns:
        None. A single multi-metric shift plot is written to ``destination``.
    """
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(8.5, 5.2))
    for metric, metric_frame in frame.groupby("reward_metric", sort=False):
        ordered = metric_frame.sort_values("quantile")
        axis.plot(
            ordered["quantile"],
            ordered["shift"],
            linewidth=2.0,
            label=metric,
        )
        axis.fill_between(
            ordered["quantile"],
            ordered["ci_low"],
            ordered["ci_high"],
            alpha=0.15,
        )
    axis.axhline(0.0, color="#6B7280", linewidth=1.0)
    axis.set_xlabel("Within-prompt reward rank")
    axis.set_ylabel(ylabel)
    axis.set_title(title, loc="left")
    axis.grid(axis="y", color="#D9DDE3", linewidth=0.8, alpha=0.7)
    axis.legend()
    figure.tight_layout()
    _save_figure(figure, destination)


def write_distribution_analysis(
    analysis: PairedDistributionAnalysis,
    output_dir: str | Path,
) -> list[str]:
    """Write shared distribution tables, dense arrays, and central plots.

    Args:
        analysis: Result returned by ``analyze_paired_distributions``.
        output_dir: Existing or new benchmark analysis directory. Metrics are
            written under ``metrics/`` and figures under ``plots/``.

    Returns:
        Relative artifact paths suitable for inclusion in an analysis
        manifest.
    """
    import matplotlib.pyplot as plt

    root = Path(output_dir)
    metrics_dir = root / "metrics"
    plots_dir = root / "plots"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    tables = {
        "per_prompt_order_statistics.csv": analysis.order_statistics,
        "transfer_metrics.csv": analysis.transfer_metrics,
        "quantile_shift.csv": analysis.quantile_shift,
        "centered_quantile_shift.csv": analysis.centered_quantile_shift,
        "rank_band_contributions.csv": analysis.rank_band_contributions,
        "base_difficulty_analysis.csv": analysis.base_difficulty_analysis,
    }
    for filename, frame in tables.items():
        frame.to_csv(metrics_dir / filename, index=False)
    np.save(
        metrics_dir / "per_prompt_order_statistics.npy",
        np.stack(
            (
                analysis.base_order_statistics,
                analysis.candidate_order_statistics,
            ),
            axis=0,
        ),
        allow_pickle=False,
    )

    _plot_shift(
        analysis.quantile_shift,
        plots_dir / "quantile_shift.png",
        "Raw per-prompt reward-rank shift",
        "Candidate − base reward",
    )
    _plot_shift(
        analysis.centered_quantile_shift,
        plots_dir / "centered_quantile_shift.png",
        "Mean-centered reward-rank shift",
        "Candidate − base centered reward",
    )

    figure, axis = plt.subplots(figsize=(8.5, 5.2))
    for metric, frame in analysis.transfer_metrics.groupby(
        "reward_metric", sort=False
    ):
        ordered = frame.sort_values("n")
        axis.plot(ordered["n"], ordered["a_n"], linewidth=2.0, label=metric)
        axis.fill_between(
            ordered["n"],
            ordered["a_n_ci_low"],
            ordered["a_n_ci_high"],
            alpha=0.15,
        )
    axis.axhline(0.0, color="#6B7280", linewidth=1.0)
    axis.set_xscale("log", base=2)
    axis.set_xlabel("Number of samples (N)")
    axis.set_ylabel("A_N = candidate − base")
    axis.set_title("Absolute post-training advantage", loc="left")
    axis.grid(axis="y", color="#D9DDE3", linewidth=0.8, alpha=0.7)
    axis.legend()
    figure.tight_layout()
    _save_figure(figure, plots_dir / "transfer_advantage.png")

    metrics = list(analysis.reward_metrics)
    figure, axes = plt.subplots(
        len(metrics),
        1,
        figsize=(8.5, max(3.6, 3.2 * len(metrics))),
        squeeze=False,
    )
    for axis, metric in zip(axes.flat, metrics):
        frame = analysis.rank_band_contributions[
            analysis.rank_band_contributions["reward_metric"] == metric
        ]
        n_values = sorted(frame["n"].unique())
        positive_bottom = np.zeros(len(n_values))
        negative_bottom = np.zeros(len(n_values))
        for _, _, label in RANK_BANDS:
            values = (
                frame[frame["rank_band"] == label]
                .set_index("n")
                .loc[n_values, "contribution"]
                .to_numpy()
            )
            bottoms = np.where(values >= 0, positive_bottom, negative_bottom)
            axis.bar(
                np.arange(len(n_values)),
                values,
                bottom=bottoms,
                label=label,
            )
            positive_bottom += np.where(values >= 0, values, 0.0)
            negative_bottom += np.where(values < 0, values, 0.0)
        axis.axhline(0.0, color="#6B7280", linewidth=1.0)
        axis.set_xticks(np.arange(len(n_values)), [str(n) for n in n_values])
        axis.set_ylabel("Contribution to A_N")
        axis.set_title(metric, loc="left")
    axes.flat[-1].set_xlabel("N")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=4)
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    _save_figure(figure, plots_dir / "rank_band_contributions.png")

    return [
        *[f"metrics/{filename}" for filename in tables],
        "metrics/per_prompt_order_statistics.npy",
        "plots/quantile_shift.png",
        "plots/centered_quantile_shift.png",
        "plots/transfer_advantage.png",
        "plots/rank_band_contributions.png",
    ]


def selection_transfer_analysis(
    base_grouped: Mapping[int, Sequence[Mapping[str, Any]]],
    candidate_grouped: Mapping[int, Sequence[Mapping[str, Any]]],
    base_condition: str,
    candidate_condition: str,
    selector_metric: str,
    target_metrics: Sequence[str],
    reward_value: RewardValue,
    n_values: Sequence[int],
    bootstrap_replicates: int,
    bootstrap_seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate independent rewards after exact subset-averaged selection.

    Images are sorted by the selector reward. The same Best-of-N rank weights
    then give the exact average target reward of the selector-maximizing image
    over all size-N subsets, avoiding dependence on arbitrary sample ordering.

    Args:
        base_grouped: Complete base score rows keyed by prompt.
        candidate_grouped: Complete candidate score rows keyed by prompt.
        base_condition: Base output label.
        candidate_condition: Candidate output label.
        selector_metric: Reward used to choose an image within each subset.
        target_metrics: Rewards used to evaluate the chosen image. The selector
            itself may be included.
        reward_value: Callback extracting a named reward from a score row.
        n_values: Sample budgets to analyze.
        bootstrap_replicates: Number of paired prompt-bootstrap replicates.
        bootstrap_seed: Deterministic bootstrap seed.

    Returns:
        A pair ``(per_prompt, aggregate)``. The first table stores selected
        target rewards per prompt/condition/N; the second stores condition
        means and paired candidate-minus-base confidence intervals.

    Raises:
        ValueError: If score records are not exactly paired or rewards are
            non-finite.
    """
    all_metrics = tuple(dict.fromkeys((selector_metric, *target_metrics)))
    prompt_ids, arrays = _paired_reward_arrays(
        base_grouped,
        candidate_grouped,
        all_metrics,
        reward_value,
    )
    sample_count = arrays[selector_metric][0].shape[1]
    n_values = tuple(int(value) for value in n_values)
    rank_weights = best_of_n_rank_weights(sample_count, n_values)
    bootstrap = _bootstrap_weights(
        len(prompt_ids), bootstrap_replicates, bootstrap_seed
    )
    per_prompt_rows: list[dict[str, Any]] = []
    aggregate_rows: list[dict[str, Any]] = []
    condition_arrays: dict[tuple[str, str], np.ndarray] = {}

    for condition_index, condition in enumerate(
        (base_condition, candidate_condition)
    ):
        selector = arrays[selector_metric][condition_index]
        order = np.argsort(selector, axis=1, kind="stable")
        for target_metric in target_metrics:
            target = arrays[target_metric][condition_index]
            ordered_target = np.take_along_axis(target, order, axis=1)
            selected = ordered_target @ rank_weights
            condition_arrays[(condition, target_metric)] = selected
            for prompt_index, prompt_id in enumerate(prompt_ids):
                for n_index, n in enumerate(n_values):
                    per_prompt_rows.append(
                        {
                            "condition": condition,
                            "prompt_id": int(prompt_id),
                            "selector_metric": selector_metric,
                            "target_metric": target_metric,
                            "n": n,
                            "selected_reward": selected[
                                prompt_index, n_index
                            ],
                        }
                    )

    for target_metric in target_metrics:
        base = condition_arrays[(base_condition, target_metric)]
        candidate = condition_arrays[(candidate_condition, target_metric)]
        boot_base = bootstrap @ base
        boot_candidate = bootstrap @ candidate
        for n_index, n in enumerate(n_values):
            difference = boot_candidate[:, n_index] - boot_base[:, n_index]
            ci_low, ci_high = _interval(difference)
            aggregate_rows.append(
                {
                    "selector_metric": selector_metric,
                    "target_metric": target_metric,
                    "n": n,
                    "base_selected_reward": base[:, n_index].mean(),
                    "candidate_selected_reward": candidate[:, n_index].mean(),
                    "candidate_minus_base": (
                        candidate[:, n_index].mean()
                        - base[:, n_index].mean()
                    ),
                    "difference_ci_low": ci_low,
                    "difference_ci_high": ci_high,
                }
            )
    return pd.DataFrame(per_prompt_rows), pd.DataFrame(aggregate_rows)
