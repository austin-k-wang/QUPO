"""Shared deterministic utilities for the GenEval2 scaling experiment."""

from __future__ import annotations

import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence


N_VALUES = tuple(range(1, 129))
ATOMICITY_BINS = ((3, 4), (5, 6), (7, 8), (9, 10))


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read a JSONL file.

    Args:
        path: Input JSONL path.

    Returns:
        Parsed JSON objects in file order.
    """
    with Path(path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def atomic_write_json(path: str | Path, value: Any) -> None:
    """Atomically write a JSON value, creating parent directories as needed.

    Args:
        path: Destination path.
        value: JSON-serializable value.

    Returns:
        None.
    """
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, destination)


def atomic_write_jsonl(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> None:
    """Atomically write JSON objects as JSONL.

    Args:
        path: Destination path.
        rows: JSON-serializable mappings in desired output order.

    Returns:
        None.
    """
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(dict(row), sort_keys=True) + "\n")
    os.replace(temporary, destination)


def append_run_log(path: str | Path, message: str) -> None:
    """Append one timestamped line to a persistent stage log.

    Args:
        path: Log file path.
        message: Human-readable event text without a trailing newline.

    Returns:
        None.
    """
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).isoformat()
    with destination.open("a", encoding="utf-8") as handle:
        handle.write(f"{timestamp} {message}\n")


def load_geneval2_prompts(
    path: str | Path, prompt_limit: int | None = None
) -> list[dict[str, Any]]:
    """Load GenEval2 records and attach stable source-row prompt IDs.

    Args:
        path: GenEval2 ``geneval2_data.jsonl`` path.
        prompt_limit: Optional positive prefix length for smoke tests.

    Returns:
        Benchmark records with an integer ``prompt_id`` field.

    Raises:
        ValueError: If the limit or required benchmark fields are invalid.
    """
    records = read_jsonl(path)
    if prompt_limit is not None:
        if prompt_limit <= 0:
            raise ValueError("prompt_limit must be positive")
        records = records[:prompt_limit]
    required = {"prompt", "atom_count", "vqa_list", "skills"}
    prompts = []
    for prompt_id, record in enumerate(records):
        missing = required.difference(record)
        if missing:
            raise ValueError(f"Prompt {prompt_id} is missing fields: {sorted(missing)}")
        prompt = dict(record)
        prompt["prompt_id"] = prompt_id
        prompts.append(prompt)
    return prompts


def derive_sample_seed(global_seed: int, prompt_id: int, sample_idx: int) -> int:
    """Derive a stable PyTorch seed for one prompt/sample pair.

    Args:
        global_seed: User-supplied experiment seed.
        prompt_id: Stable non-negative GenEval2 row index.
        sample_idx: Non-negative sample index within the prompt.

    Returns:
        A non-negative 63-bit integer accepted by ``torch.Generator``.
    """
    payload = f"{global_seed}:{prompt_id}:{sample_idx}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % (2**63)


def build_jobs(
    prompts: Sequence[Mapping[str, Any]], samples_per_prompt: int
) -> list[dict[str, Any]]:
    """Build the canonical prompt-major generation/evaluation job list.

    Args:
        prompts: GenEval2 records containing ``prompt_id``.
        samples_per_prompt: Number of independent samples for every prompt.

    Returns:
        Jobs sorted by ``(prompt_id, sample_idx)``.

    Raises:
        ValueError: If ``samples_per_prompt`` is not positive.
    """
    if samples_per_prompt <= 0:
        raise ValueError("samples_per_prompt must be positive")
    return [
        {"prompt_id": int(prompt["prompt_id"]), "sample_idx": sample_idx}
        for prompt in prompts
        for sample_idx in range(samples_per_prompt)
    ]


def fixed_batches(
    jobs: Sequence[Mapping[str, Any]], batch_size: int
) -> list[list[dict[str, Any]]]:
    """Split canonical jobs into fixed batches independent of world size.

    Args:
        jobs: Canonically ordered jobs.
        batch_size: Positive per-device inference batch size.

    Returns:
        Consecutive job batches; only the final batch may be short.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    return [
        [dict(job) for job in jobs[start : start + batch_size]]
        for start in range(0, len(jobs), batch_size)
    ]


def batches_for_rank(
    batches: Sequence[Sequence[Mapping[str, Any]]], rank: int, world_size: int
) -> list[list[dict[str, Any]]]:
    """Assign whole fixed batches to a distributed rank by round robin.

    Args:
        batches: Globally fixed batches.
        rank: Zero-based process rank.
        world_size: Positive number of distributed processes.

    Returns:
        Batches whose global index is congruent to ``rank`` modulo world size.
    """
    if world_size <= 0 or rank < 0 or rank >= world_size:
        raise ValueError("rank/world_size are inconsistent")
    return [
        [dict(job) for job in batch]
        for index, batch in enumerate(batches)
        if index % world_size == rank
    ]


def image_path(output_dir: str | Path, prompt_id: int, sample_idx: int) -> Path:
    """Return the deterministic PNG path for one generated sample.

    Args:
        output_dir: Condition output root.
        prompt_id: Stable prompt index.
        sample_idx: Sample index within the prompt.

    Returns:
        ``output_dir/images/PPPPPP/SSS.png``.
    """
    return Path(output_dir) / "images" / f"{prompt_id:06d}" / f"{sample_idx:03d}.png"


def sidecar_path(
    output_dir: str | Path, kind: str, prompt_id: int, sample_idx: int
) -> Path:
    """Return a deterministic per-job metadata sidecar path.

    Args:
        output_dir: Stage output root.
        kind: Metadata namespace, such as ``generation_records`` or ``score_records``.
        prompt_id: Stable prompt index.
        sample_idx: Sample index within the prompt.

    Returns:
        A namespaced JSON sidecar path.
    """
    return (
        Path(output_dir)
        / kind
        / f"{prompt_id:06d}"
        / f"{sample_idx:03d}.json"
    )


def is_valid_png(path: str | Path, expected_size: tuple[int, int] = (512, 512)) -> bool:
    """Check that a path contains a decodable PNG of the expected dimensions.

    Args:
        path: Candidate image path.
        expected_size: Expected ``(width, height)``.

    Returns:
        ``True`` only for a valid PNG with the requested dimensions.
    """
    try:
        from PIL import Image

        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            return image.format == "PNG" and image.size == expected_size
    except (FileNotFoundError, OSError, ValueError):
        return False


def sha256_file(path: str | Path) -> str:
    """Compute the SHA-256 digest of a file without loading it all in memory.

    Args:
        path: Input file path.

    Returns:
        Lowercase hexadecimal SHA-256 digest.
    """
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def iter_sidecars(root: str | Path, kind: str) -> Iterator[dict[str, Any]]:
    """Yield parsed sidecars in deterministic path order.

    Args:
        root: Stage output root.
        kind: Sidecar namespace beneath ``root``.

    Yields:
        Parsed JSON objects.
    """
    for path in sorted((Path(root) / kind).glob("*/*.json")):
        with path.open("r", encoding="utf-8") as handle:
            yield json.load(handle)


def geometric_mean(values: Sequence[float]) -> float:
    """Compute the geometric mean with SciPy-compatible zero behavior.

    Args:
        values: Non-empty sequence of non-negative atom scores.

    Returns:
        Geometric mean, or zero if any score is zero.

    Raises:
        ValueError: If values are empty or contain a negative score.
    """
    if not values:
        raise ValueError("geometric_mean requires at least one value")
    if any(value < 0 for value in values):
        raise ValueError("geometric_mean does not accept negative values")
    if any(value == 0 for value in values):
        return 0.0
    return math.exp(sum(math.log(value) for value in values) / len(values))


def best_of_n_u_statistic(rewards: Sequence[float], n: int) -> float:
    """Estimate expected Best-of-N from all sampled rewards without replacement.

    For ``G`` IID observed rewards, this computes the unbiased U-statistic that
    averages the maximum over all size-``n`` subsets.

    Args:
        rewards: One prompt's ``G`` sampled image rewards.
        n: Requested Best-of-N value, with ``1 <= n <= G``.

    Returns:
        The per-prompt expected maximum U-statistic.
    """
    ordered = sorted(float(reward) for reward in rewards)
    sample_count = len(ordered)
    if n < 1 or n > sample_count:
        raise ValueError(f"n must be in [1, {sample_count}], got {n}")
    denominator = math.comb(sample_count, n)
    return sum(
        reward * math.comb(index, n - 1) / denominator
        for index, reward in enumerate(ordered)
        if index >= n - 1
    )


def atomicity_bin(atom_count: int) -> str:
    """Map a GenEval2 atomicity value to the experiment's four bins.

    Args:
        atom_count: GenEval2 compositionality count in the range 3 through 10.

    Returns:
        A label such as ``\"3-4\"``.

    Raises:
        ValueError: If the count is outside the benchmark's supported range.
    """
    for lower, upper in ATOMICITY_BINS:
        if lower <= atom_count <= upper:
            return f"{lower}-{upper}"
    raise ValueError(f"Unsupported atom_count: {atom_count}")
