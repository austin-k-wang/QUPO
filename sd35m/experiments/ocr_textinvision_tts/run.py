#!/usr/bin/env python3
"""Generate, OCR-score, and analyze TextInVision Best-of-N scaling."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
import platform
import re
import subprocess
import sys
from collections import defaultdict
from datetime import timedelta
from pathlib import Path
from typing import Any, Mapping, Sequence

from experiments.tts_distribution_analysis import (
    analyze_paired_distributions,
    write_distribution_analysis,
)

try:
    from .utils import (
        N_VALUES,
        append_run_log,
        atomic_write_json,
        atomic_write_jsonl,
        batches_for_rank,
        best_of_n_u_statistic,
        build_jobs,
        derive_sample_seed,
        fixed_batches,
        image_path,
        is_valid_png,
        iter_sidecars,
        load_textinvision_prompts,
        read_jsonl,
        sha256_file,
        sidecar_path,
    )
except ImportError:
    from utils import (  # type: ignore[no-redef]
        N_VALUES,
        append_run_log,
        atomic_write_json,
        atomic_write_jsonl,
        batches_for_rank,
        best_of_n_u_statistic,
        build_jobs,
        derive_sample_seed,
        fixed_batches,
        image_path,
        is_valid_png,
        iter_sidecars,
        load_textinvision_prompts,
        read_jsonl,
        sha256_file,
        sidecar_path,
    )


DEFAULT_BASE_MODEL = "stabilityai/stable-diffusion-3.5-medium"
DEFAULT_BENCHMARK = "dataset/textinvision/heldout_800.jsonl"
OCR_ANALYSIS_REWARDS = (
    "ocr_reward",
    "char_accuracy",
    "normalized_edit_similarity",
    "exact_match",
)
OCR_SCORE_SCHEMA_VERSION = 2


def _distributed_timeout() -> timedelta:
    """Return the configurable process-group timeout for distributed stages.

    The timeout uses ``TTS_DISTRIBUTED_TIMEOUT_SECONDS`` and defaults to two
    hours so rank zero can consolidate large shared-storage manifests.

    Returns:
        Positive distributed timeout.

    Raises:
        ValueError: If the environment value is not a positive integer.
    """
    value = os.environ.get("TTS_DISTRIBUTED_TIMEOUT_SECONDS", "7200")
    try:
        seconds = int(value)
    except ValueError as error:
        raise ValueError(
            "TTS_DISTRIBUTED_TIMEOUT_SECONDS must be a positive integer"
        ) from error
    if seconds <= 0:
        raise ValueError(
            "TTS_DISTRIBUTED_TIMEOUT_SECONDS must be a positive integer"
        )
    return timedelta(seconds=seconds)


def _git_commit(repo_root: Path) -> str | None:
    """Return the repository's current Git commit for provenance.

    Args:
        repo_root: Repository working tree.

    Returns:
        Full commit SHA, or ``None`` when Git metadata is unavailable.
    """
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _resolved_hf_revision(
    model_or_path: str, revision: str | None
) -> str | None:
    """Resolve a Hub model revision while preserving local-path provenance.

    Args:
        model_or_path: Local model/adapter path or Hugging Face repository ID.
        revision: Optional requested Hub revision.

    Returns:
        ``local:<absolute path>`` for local inputs, a resolved Hub commit SHA,
        or the requested revision when online resolution fails.
    """
    local_path = Path(model_or_path).expanduser()
    if local_path.exists():
        return f"local:{local_path.resolve()}"
    try:
        from huggingface_hub import HfApi

        return HfApi().model_info(model_or_path, revision=revision).sha
    except Exception as error:
        print(f"Warning: could not resolve revision for {model_or_path}: {error}")
        return revision


def _generation_runtime_metadata() -> dict[str, Any]:
    """Collect package, CUDA, and GPU metadata for generation provenance.

    Returns:
        JSON-serializable runtime metadata.
    """
    import accelerate
    import diffusers
    import peft
    import torch
    import transformers

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "diffusers": diffusers.__version__,
        "transformers": transformers.__version__,
        "accelerate": accelerate.__version__,
        "peft": peft.__version__,
        "cuda": torch.version.cuda,
        "cudnn": (
            torch.backends.cudnn.version() if torch.cuda.is_available() else None
        ),
        "gpu": (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        ),
    }


def _ocr_runtime_metadata() -> dict[str, Any]:
    """Collect PaddleOCR runtime metadata for score provenance.

    Returns:
        JSON-serializable Python, Paddle, OCR, and Levenshtein versions.
    """
    import paddle
    import torch

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "paddlepaddle": paddle.__version__,
        "paddleocr": importlib.metadata.version("paddleocr"),
        "python_levenshtein": importlib.metadata.version("python-Levenshtein"),
    }


def _local_adapter_metadata(adapter: str | None) -> dict[str, Any] | None:
    """Record immutable file metadata for a locally staged PEFT adapter.

    Args:
        adapter: Local adapter directory, Hugging Face repository ID, or
            ``None`` for the base condition.

    Returns:
        Adapter path, config and tensor SHA-256 digests, and optional
        ``MODEL_SOURCE`` text for a local adapter; otherwise ``None``.

    Raises:
        ValueError: If a local adapter directory is missing required PEFT
            files.
    """
    if not adapter:
        return None
    adapter_path = Path(adapter).expanduser()
    if not adapter_path.exists():
        return None
    config_path = adapter_path / "adapter_config.json"
    weights_path = adapter_path / "adapter_model.safetensors"
    missing = [
        str(path)
        for path in (config_path, weights_path)
        if not path.is_file()
    ]
    if missing:
        raise ValueError(
            "Local adapter is incomplete; missing: " + ", ".join(missing)
        )
    source_path = adapter_path / "MODEL_SOURCE"
    return {
        "path": str(adapter_path.resolve()),
        "adapter_config_sha256": sha256_file(config_path),
        "adapter_model_sha256": sha256_file(weights_path),
        "model_source": (
            source_path.read_text(encoding="utf-8").strip()
            if source_path.is_file()
            else None
        ),
    }


def _write_or_validate_manifest(
    path: Path,
    manifest: Mapping[str, Any],
    extension_key: str | None = None,
    replaceable_configuration_keys: Sequence[str] = (),
) -> None:
    """Create a run manifest or validate a compatible resumable extension.

    Args:
        path: Manifest path.
        manifest: Complete proposed manifest.
        extension_key: Optional integer configuration field allowed to increase.
        replaceable_configuration_keys: Fields allowed to change while all
            other experiment semantics remain fixed.

    Returns:
        None. Compatible extensions retain prior configurations in
        ``configuration_history``.

    Raises:
        ValueError: If an existing output directory has incompatible
            experiment semantics.
    """
    if path.exists():
        with path.open("r", encoding="utf-8") as handle:
            existing = json.load(handle)
        existing_configuration = existing.get("configuration", {})
        proposed_configuration = manifest.get("configuration", {})
        if existing_configuration == proposed_configuration:
            return
        changed_keys = {
            key
            for key in set(existing_configuration) | set(proposed_configuration)
            if existing_configuration.get(key) != proposed_configuration.get(key)
        }
        allowed_keys = set(replaceable_configuration_keys)
        extension_is_valid = True
        if extension_key is not None:
            allowed_keys.add(extension_key)
            if extension_key in changed_keys:
                previous = existing_configuration.get(extension_key)
                proposed = proposed_configuration.get(extension_key)
                extension_is_valid = (
                    isinstance(previous, int)
                    and isinstance(proposed, int)
                    and proposed > previous
                )
        if changed_keys.issubset(allowed_keys) and extension_is_valid:
            updated = dict(manifest)
            updated["configuration_history"] = [
                *existing.get("configuration_history", []),
                existing_configuration,
            ]
            atomic_write_json(path, updated)
            return
        raise ValueError(
            f"Existing run at {path.parent} has incompatible configuration"
        )
    atomic_write_json(path, manifest)


def _save_png_atomic(image: Any, destination: Path) -> None:
    """Save one PIL-compatible image through an atomic rename.

    Args:
        image: PIL-compatible image object.
        destination: Final PNG path.

    Returns:
        None.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(
        f".{destination.stem}.{os.getpid()}.tmp.png"
    )
    image.save(temporary, format="PNG")
    os.replace(temporary, destination)


def _generation_record(
    args: argparse.Namespace,
    benchmark: Mapping[str, Any],
    sample_idx: int,
    seed: int,
    destination: Path,
) -> dict[str, Any]:
    """Build the generation manifest record for one image.

    Args:
        args: Parsed generation arguments.
        benchmark: Validated TextInVision prompt record.
        sample_idx: Sample index within the prompt.
        seed: Deterministic per-image seed.
        destination: Generated image path.

    Returns:
        JSON-serializable generation metadata.
    """
    return {
        "model_condition": args.condition,
        "prompt_id": int(benchmark["prompt_id"]),
        "benchmark_id": benchmark["id"],
        "sample_idx": sample_idx,
        "prompt": benchmark["prompt"],
        "target": benchmark["target"],
        "context_type": benchmark["context_type"],
        "target_class": benchmark["target_class"],
        "difficulty": benchmark["difficulty"],
        "seed": seed,
        "image_path": str(destination.resolve()),
        "height": 512,
        "width": 512,
        "num_inference_steps": 40,
        "guidance_scale": args.guidance_scale,
        "negative_prompt": "",
    }


def run_generate(args: argparse.Namespace) -> None:
    """Generate deterministic SD3.5-M samples for TextInVision prompts.

    Args:
        args: ``generate`` arguments. ``adapter`` is omitted for base SD3.5-M
            and points to a PEFT LoRA directory or Hub repository for each
            candidate condition.

    Returns:
        None. Images, per-image sidecars, a consolidated manifest, provenance,
        and a persistent log are written under ``output_dir``.
    """
    import torch
    from accelerate import Accelerator
    from accelerate.utils import InitProcessGroupKwargs
    from diffusers import StableDiffusion3Pipeline
    from peft import PeftModel
    from tqdm.auto import tqdm

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.condition):
        raise ValueError(
            "condition must be a filesystem-safe non-empty label"
        )
    if args.condition == "base" and args.adapter:
        raise ValueError("The base condition must not load an adapter")
    if args.condition != "base" and not args.adapter:
        raise ValueError(
            f"The {args.condition} condition requires --adapter"
        )
    if args.samples_per_prompt > 128:
        raise ValueError("samples_per_prompt cannot exceed 128")
    if not math.isfinite(args.guidance_scale) or args.guidance_scale < 0:
        raise ValueError("guidance_scale must be a finite non-negative number")
    accelerator = Accelerator(
        kwargs_handlers=[InitProcessGroupKwargs(timeout=_distributed_timeout())]
    )
    output_dir = Path(args.output_dir)
    prompts = load_textinvision_prompts(
        args.benchmark_data, args.prompt_limit
    )
    prompt_by_id = {
        int(prompt["prompt_id"]): prompt for prompt in prompts
    }
    jobs = build_jobs(prompts, args.samples_per_prompt)
    global_batches = fixed_batches(jobs, args.batch_size)
    local_batches = batches_for_rank(
        global_batches,
        accelerator.process_index,
        accelerator.num_processes,
    )

    configuration = {
        "stage": "generate",
        "condition": args.condition,
        "base_model": args.base_model,
        "base_revision": args.base_revision,
        "adapter": args.adapter,
        "adapter_revision": args.adapter_revision,
        "benchmark_data_sha256": sha256_file(args.benchmark_data),
        "prompt_limit": args.prompt_limit,
        "samples_per_prompt": args.samples_per_prompt,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "height": 512,
        "width": 512,
        "num_inference_steps": 40,
        "guidance_scale": args.guidance_scale,
        "negative_prompt": "",
        "dtype": "float16",
    }
    if accelerator.is_main_process:
        manifest = {
            "configuration": configuration,
            "resolved_base_revision": _resolved_hf_revision(
                args.base_model, args.base_revision
            ),
            "resolved_adapter_revision": (
                _resolved_hf_revision(args.adapter, args.adapter_revision)
                if args.adapter
                else None
            ),
            "local_adapter": _local_adapter_metadata(args.adapter),
            "source_git_commit": _git_commit(
                Path(__file__).resolve().parents[2]
            ),
            "runtime": _generation_runtime_metadata(),
            "world_size_used": accelerator.num_processes,
            "command": sys.argv,
        }
        _write_or_validate_manifest(
            output_dir / "run_manifest.json",
            manifest,
            extension_key="samples_per_prompt",
        )
        append_run_log(
            output_dir / "run.log",
            f"generation started: condition={args.condition}, "
            f"world_size={accelerator.num_processes}, jobs={len(jobs)}",
        )
    accelerator.wait_for_everyone()

    load_kwargs: dict[str, Any] = {"torch_dtype": torch.float16}
    if args.base_revision:
        load_kwargs["revision"] = args.base_revision
    pipeline = StableDiffusion3Pipeline.from_pretrained(
        args.base_model, **load_kwargs
    )
    if args.adapter:
        adapter_kwargs: dict[str, Any] = {}
        if args.adapter_revision:
            adapter_kwargs["revision"] = args.adapter_revision
        pipeline.transformer = PeftModel.from_pretrained(
            pipeline.transformer,
            args.adapter,
            **adapter_kwargs,
        )
        pipeline.transformer = pipeline.transformer.merge_and_unload()
    pipeline = pipeline.to(accelerator.device)
    pipeline.set_progress_bar_config(disable=True)

    for batch in tqdm(
        local_batches,
        desc=f"Generate rank {accelerator.process_index}",
        position=accelerator.local_process_index,
        leave=True,
    ):
        destinations = [
            image_path(output_dir, job["prompt_id"], job["sample_idx"])
            for job in batch
        ]
        if all(is_valid_png(path) for path in destinations):
            for job, destination in zip(batch, destinations):
                benchmark = prompt_by_id[job["prompt_id"]]
                seed = derive_sample_seed(
                    args.seed, job["prompt_id"], job["sample_idx"]
                )
                atomic_write_json(
                    sidecar_path(
                        output_dir,
                        "generation_records",
                        job["prompt_id"],
                        job["sample_idx"],
                    ),
                    _generation_record(
                        args,
                        benchmark,
                        job["sample_idx"],
                        seed,
                        destination,
                    ),
                )
            continue

        batch_prompts = [
            prompt_by_id[job["prompt_id"]]["prompt"] for job in batch
        ]
        seeds = [
            derive_sample_seed(
                args.seed, job["prompt_id"], job["sample_idx"]
            )
            for job in batch
        ]
        generators = [
            torch.Generator(device=accelerator.device).manual_seed(seed)
            for seed in seeds
        ]
        with torch.inference_mode():
            result = pipeline(
                prompt=batch_prompts,
                negative_prompt=[""] * len(batch),
                height=512,
                width=512,
                num_inference_steps=40,
                guidance_scale=args.guidance_scale,
                generator=generators,
            )
        for job, generated_image, destination, seed in zip(
            batch, result.images, destinations, seeds
        ):
            if not is_valid_png(destination):
                _save_png_atomic(generated_image, destination)
            benchmark = prompt_by_id[job["prompt_id"]]
            atomic_write_json(
                sidecar_path(
                    output_dir,
                    "generation_records",
                    job["prompt_id"],
                    job["sample_idx"],
                ),
                _generation_record(
                    args,
                    benchmark,
                    job["sample_idx"],
                    seed,
                    destination,
                ),
            )

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        records = sorted(
            iter_sidecars(output_dir, "generation_records"),
            key=lambda row: (row["prompt_id"], row["sample_idx"]),
        )
        valid = [is_valid_png(row["image_path"]) for row in records]
        if len(records) != len(jobs) or not all(valid):
            raise RuntimeError(
                f"Generation incomplete: {len(records)}/{len(jobs)} records, "
                f"{sum(valid)}/{len(jobs)} valid images"
            )
        atomic_write_jsonl(output_dir / "manifest.jsonl", records)
        append_run_log(
            output_dir / "run.log",
            f"generation completed: records={len(records)}, "
            f"valid_images={sum(valid)}",
        )
    accelerator.wait_for_everyone()
    accelerator.end_training()


def _valid_score_sidecar(
    path: Path, prompt_id: int, sample_idx: int
) -> bool:
    """Check whether one OCR score sidecar is complete and in range.

    Args:
        path: Candidate score sidecar.
        prompt_id: Expected prompt index.
        sample_idx: Expected sample index.

    Returns:
        ``True`` only when the record key matches, schema-v2 recognized text
        is present, and every OCR analysis reward is finite and in ``[0, 1]``.
    """
    try:
        with path.open("r", encoding="utf-8") as handle:
            record = json.load(handle)
        rewards = [float(record[metric]) for metric in OCR_ANALYSIS_REWARDS]
        return (
            int(record["prompt_id"]) == prompt_id
            and int(record["sample_idx"]) == sample_idx
            and int(record["score_schema_version"])
            == OCR_SCORE_SCHEMA_VERSION
            and isinstance(record["ocr_text"], str)
            and isinstance(record["normalized_ocr_text"], str)
            and all(
                math.isfinite(reward) and 0.0 <= reward <= 1.0
                for reward in rewards
            )
        )
    except (
        FileNotFoundError,
        OSError,
        KeyError,
        TypeError,
        ValueError,
        json.JSONDecodeError,
    ):
        return False


def run_evaluate(args: argparse.Namespace) -> None:
    """Score every generated image with the released PaddleOCR reward.

    Args:
        args: ``evaluate`` arguments naming a complete generation directory,
            matching benchmark, output directory, and PaddleOCR device choice.

    Returns:
        None. Per-image score sidecars, a consolidated ``scores.jsonl``,
        provenance, and a persistent log are written under ``output_dir``.
    """
    from accelerate import Accelerator
    from accelerate.utils import InitProcessGroupKwargs
    from PIL import Image
    from tqdm.auto import tqdm

    from flow_grpo.ocr import OcrScorer

    accelerator = Accelerator(
        kwargs_handlers=[InitProcessGroupKwargs(timeout=_distributed_timeout())]
    )
    generation_dir = Path(args.generation_dir)
    output_dir = Path(args.output_dir)
    generation_manifest = generation_dir / "manifest.jsonl"
    generation_run_manifest = generation_dir / "run_manifest.json"
    generation_records = read_jsonl(generation_manifest)
    with generation_run_manifest.open("r", encoding="utf-8") as handle:
        generation_provenance = json.load(handle)
    generation_configuration = dict(
        generation_provenance.get("configuration", {})
    )
    generation_configuration.pop("samples_per_prompt", None)
    prompts = load_textinvision_prompts(
        args.benchmark_data, args.prompt_limit
    )
    prompt_by_id = {
        int(prompt["prompt_id"]): prompt for prompt in prompts
    }
    jobs = sorted(
        generation_records,
        key=lambda row: (row["prompt_id"], row["sample_idx"]),
    )
    expected_prompt_ids = set(prompt_by_id)
    if {int(job["prompt_id"]) for job in jobs} != expected_prompt_ids:
        raise ValueError(
            "Generation manifest prompt IDs do not match the benchmark"
        )
    local_jobs = [
        job
        for index, job in enumerate(jobs)
        if index % accelerator.num_processes == accelerator.process_index
    ]

    configuration = {
        "stage": "evaluate",
        "generation_manifest_sha256": sha256_file(generation_manifest),
        "generation_configuration_without_sample_count": (
            generation_configuration
        ),
        "benchmark_data_sha256": sha256_file(args.benchmark_data),
        "prompt_limit": args.prompt_limit,
        "method": "flowgrpo_paddleocr_text_metrics_v2",
        "ocr_use_gpu": args.ocr_use_gpu,
        "score_schema_version": OCR_SCORE_SCHEMA_VERSION,
    }
    if accelerator.is_main_process:
        manifest = {
            "configuration": configuration,
            "runtime": _ocr_runtime_metadata(),
            "world_size_used": accelerator.num_processes,
            "command": sys.argv,
        }
        _write_or_validate_manifest(
            output_dir / "score_manifest.json",
            manifest,
            replaceable_configuration_keys=(
                "generation_manifest_sha256",
            ),
        )
        append_run_log(
            output_dir / "run.log",
            f"OCR evaluation started: world_size={accelerator.num_processes}, "
            f"jobs={len(jobs)}, ocr_use_gpu={args.ocr_use_gpu}",
        )
    accelerator.wait_for_everyone()

    scorer = OcrScorer(use_gpu=args.ocr_use_gpu)
    for job in tqdm(
        local_jobs,
        desc=f"OCR rank {accelerator.process_index}",
        position=accelerator.local_process_index,
        leave=True,
    ):
        prompt_id = int(job["prompt_id"])
        sample_idx = int(job["sample_idx"])
        destination = sidecar_path(
            output_dir, "score_records", prompt_id, sample_idx
        )
        if _valid_score_sidecar(destination, prompt_id, sample_idx):
            continue
        benchmark = prompt_by_id[prompt_id]
        if (
            job["prompt"] != benchmark["prompt"]
            or job["target"] != benchmark["target"]
        ):
            raise ValueError(
                f"Generation metadata mismatch for prompt {prompt_id}"
            )
        with Image.open(job["image_path"]) as image:
            rgb_image = image.convert("RGB")
        details = scorer.score_details(
            [rgb_image],
            [benchmark["prompt"]],
        )[0]
        if any(
            not math.isfinite(float(details[metric]))
            or not 0.0 <= float(details[metric]) <= 1.0
            for metric in OCR_ANALYSIS_REWARDS
        ):
            raise ValueError(
                f"Invalid OCR metrics for prompt {prompt_id}, "
                f"sample {sample_idx}: {details}"
            )
        atomic_write_json(
            destination,
            {
                "model_condition": job["model_condition"],
                "prompt_id": prompt_id,
                "benchmark_id": benchmark["id"],
                "sample_idx": sample_idx,
                "prompt": benchmark["prompt"],
                "target": benchmark["target"],
                "context_type": benchmark["context_type"],
                "target_class": benchmark["target_class"],
                "difficulty": benchmark["difficulty"],
                "image_path": job["image_path"],
                "score_schema_version": OCR_SCORE_SCHEMA_VERSION,
                **details,
            },
        )

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        score_rows = sorted(
            iter_sidecars(output_dir, "score_records"),
            key=lambda row: (row["prompt_id"], row["sample_idx"]),
        )
        if len(score_rows) != len(jobs):
            raise RuntimeError(
                f"OCR evaluation incomplete: "
                f"{len(score_rows)}/{len(jobs)} scores"
            )
        atomic_write_jsonl(output_dir / "scores.jsonl", score_rows)
        append_run_log(
            output_dir / "run.log",
            f"OCR evaluation completed: scores={len(score_rows)}",
        )
    accelerator.wait_for_everyone()
    accelerator.end_training()


def _load_complete_scores(
    path: str | Path, required_samples: int
) -> tuple[str, dict[int, list[dict[str, Any]]]]:
    """Load and validate one condition's complete OCR score file.

    Args:
        path: Consolidated ``scores.jsonl``.
        required_samples: Exact samples required for every prompt.

    Returns:
        Condition label and score rows grouped by prompt ID.

    Raises:
        ValueError: If conditions, sample indices, rewards, or prompt metadata
            are incomplete or invalid.
    """
    rows = read_jsonl(path)
    if not rows:
        raise ValueError(f"No scores found in {path}")
    conditions = {row["model_condition"] for row in rows}
    if len(conditions) != 1:
        raise ValueError(f"Expected one condition in {path}, got {conditions}")
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[int(row["prompt_id"])].append(row)
    expected_indices = set(range(required_samples))
    for prompt_id, prompt_rows in grouped.items():
        indices = {int(row["sample_idx"]) for row in prompt_rows}
        if len(prompt_rows) != required_samples or indices != expected_indices:
            raise ValueError(
                f"Prompt {prompt_id} has sample indices {sorted(indices)}, "
                f"expected 0..{required_samples - 1}"
            )
        for row in prompt_rows:
            reward = row.get("ocr_reward")
            if (
                not isinstance(reward, (int, float))
                or not math.isfinite(float(reward))
                or not 0.0 <= float(reward) <= 1.0
            ):
                raise ValueError(
                    f"Prompt {prompt_id} contains an invalid OCR reward"
                )
        prompt_rows.sort(key=lambda row: row["sample_idx"])
    return next(iter(conditions)), dict(grouped)


def _available_ocr_analysis_rewards(
    *grouped_conditions: Mapping[int, Sequence[Mapping[str, Any]]],
) -> tuple[str, ...]:
    """Return OCR metrics that are complete in every supplied score record.

    Args:
        grouped_conditions: One or more complete condition mappings keyed by
            prompt ID. Legacy score files may contain only ``ocr_reward``.

    Returns:
        Ordered subset of ``OCR_ANALYSIS_REWARDS`` present as finite values in
        every row. The historical ``ocr_reward`` is always required.

    Raises:
        ValueError: If ``ocr_reward`` is absent or non-finite in any row.
    """
    available = []
    for metric in OCR_ANALYSIS_REWARDS:
        complete = all(
            isinstance(row.get(metric), (int, float))
            and math.isfinite(float(row[metric]))
            for grouped in grouped_conditions
            for rows in grouped.values()
            for row in rows
        )
        if complete:
            available.append(metric)
    if "ocr_reward" not in available:
        raise ValueError("OCR analysis requires a complete ocr_reward field")
    return tuple(available)


def _ocr_analysis_reward(
    row: Mapping[str, Any],
    metric: str,
) -> float:
    """Read one bounded OCR analysis reward from a score record.

    Args:
        row: OCR score record, either legacy scalar-only or schema v2.
        metric: Available name from ``OCR_ANALYSIS_REWARDS``.

    Returns:
        Finite scalar reward in ``[0, 1]``.

    Raises:
        ValueError: If the metric is unsupported, missing, or out of range.
    """
    if metric not in OCR_ANALYSIS_REWARDS:
        raise ValueError(f"Unsupported OCR analysis reward: {metric}")
    value = float(row[metric])
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"OCR reward {metric} must be finite and in [0, 1]")
    return value


def _ocr_length_rows(
    base_grouped: Mapping[int, Sequence[Mapping[str, Any]]],
    candidate_grouped: Mapping[int, Sequence[Mapping[str, Any]]],
    reward_metrics: Sequence[str],
) -> list[dict[str, Any]]:
    """Compute per-prompt endpoint transfer versus OCR target difficulty.

    Args:
        base_grouped: Complete base OCR score rows keyed by prompt.
        candidate_grouped: Complete candidate OCR rows keyed by prompt.
        reward_metrics: Metrics complete in both conditions.

    Returns:
        One row per prompt and metric with target length/category metadata,
        Best@1, Best@128 (or Best@G for a smoke run), ``A_1``, endpoint
        ``A_G``, and per-prompt ``D_G``.
    """
    output = []
    for prompt_id in sorted(base_grouped):
        metadata = base_grouped[prompt_id][0]
        difficulty = dict(metadata["difficulty"])
        for metric in reward_metrics:
            base = [
                _ocr_analysis_reward(row, metric)
                for row in base_grouped[prompt_id]
            ]
            candidate = [
                _ocr_analysis_reward(row, metric)
                for row in candidate_grouped[prompt_id]
            ]
            base_one = sum(base) / len(base)
            candidate_one = sum(candidate) / len(candidate)
            a_one = candidate_one - base_one
            a_endpoint = max(candidate) - max(base)
            output.append(
                {
                    "prompt_id": int(prompt_id),
                    "reward_metric": metric,
                    "sample_count": len(base),
                    "char_count": int(difficulty["char_count"]),
                    "word_count": int(difficulty["word_count"]),
                    "context_type": metadata["context_type"],
                    "target_class": metadata["target_class"],
                    "rare": bool(difficulty.get("rare", False)),
                    "gibberish": bool(difficulty.get("gibberish", False)),
                    "number": bool(difficulty.get("number", False)),
                    "special_character": bool(
                        difficulty.get("special_character", False)
                    ),
                    "base_best_at_1": base_one,
                    "candidate_best_at_1": candidate_one,
                    "base_best_at_endpoint": max(base),
                    "candidate_best_at_endpoint": max(candidate),
                    "a_1": a_one,
                    "a_endpoint": a_endpoint,
                    "d_endpoint": a_endpoint - a_one,
                }
            )
    return output


def _prompt_curve_rows(
    condition: str,
    grouped: Mapping[int, Sequence[Mapping[str, Any]]],
    n_values: Sequence[int],
) -> list[dict[str, Any]]:
    """Compute every prompt's OCR Best-of-N U-statistic curve.

    Args:
        condition: Model-condition label.
        grouped: Complete score records grouped by prompt ID.
        n_values: Requested sample budgets.

    Returns:
        Long-form records with one prompt, condition, and ``N`` per row.
    """
    rows = []
    for prompt_id, prompt_rows in grouped.items():
        rewards = [float(row["ocr_reward"]) for row in prompt_rows]
        values = {
            n: best_of_n_u_statistic(rewards, n) for n in n_values
        }
        if abs(values[1] - sum(rewards) / len(rewards)) > 1e-12:
            raise AssertionError("Best@1 must equal the sample mean")
        if len(rewards) in values and abs(
            values[len(rewards)] - max(rewards)
        ) > 1e-12:
            raise AssertionError("Best@G must equal the sample maximum")
        if any(
            values[left] > values[right] + 1e-12
            for left, right in zip(n_values, n_values[1:])
        ):
            raise AssertionError("Best-of-N curve must be non-decreasing")
        metadata = prompt_rows[0]
        for n in n_values:
            rows.append(
                {
                    "condition": condition,
                    "prompt_id": prompt_id,
                    "benchmark_id": metadata["benchmark_id"],
                    "context_type": metadata["context_type"],
                    "target_class": metadata["target_class"],
                    "n": n,
                    "best_at_n": values[n],
                }
            )
    return rows


def _analysis_groups(prompt_frame: Any) -> list[tuple[str, str, Any]]:
    """Enumerate overall and benchmark-difficulty analysis groups.

    Args:
        prompt_frame: Per-prompt Best-of-N pandas DataFrame.

    Returns:
        Ordered tuples of ``(group_type, group, filtered_frame)`` for overall,
        context-type, and target-class analyses.
    """
    groups = [("overall", "all", prompt_frame)]
    groups.extend(
        ("context_type", str(name), frame)
        for name, frame in prompt_frame.groupby("context_type", sort=True)
    )
    groups.extend(
        ("target_class", str(name), frame)
        for name, frame in prompt_frame.groupby("target_class", sort=True)
    )
    return groups


def _safe_normalized_gain(best_at_n: Any, best_at_one: Any) -> Any:
    """Compute headroom-normalized gain with stable perfect-score behavior.

    Args:
        best_at_n: Scalar or NumPy array of Best-of-N values.
        best_at_one: Matching scalar or array of Best@1 values.

    Returns:
        Gain divided by remaining Best@1 headroom. Entries with no headroom
        and no gain are defined as zero.
    """
    import numpy as np

    numerator = np.asarray(best_at_n) - np.asarray(best_at_one)
    denominator = 1.0 - np.asarray(best_at_one)
    result = np.zeros_like(numerator, dtype=float)
    np.divide(
        numerator,
        denominator,
        out=result,
        where=np.abs(denominator) > 1e-12,
    )
    return result


def _aggregate_curves(prompt_frame: Any) -> Any:
    """Aggregate per-prompt curves overall and by TextInVision difficulty.

    Args:
        prompt_frame: Long-form per-prompt Best-of-N DataFrame.

    Returns:
        Aggregate DataFrame containing Best@N, raw gain, and
        headroom-normalized gain for every condition and analysis group.
    """
    import pandas as pd

    frames = []
    for group_type, group, frame in _analysis_groups(prompt_frame):
        aggregate = (
            frame.groupby(["condition", "n"], as_index=False)["best_at_n"]
            .mean()
            .sort_values(["condition", "n"])
        )
        aggregate["group_type"] = group_type
        aggregate["group"] = group
        aggregate["best_at_1"] = aggregate.groupby("condition")[
            "best_at_n"
        ].transform("first")
        aggregate["raw_gain"] = (
            aggregate["best_at_n"] - aggregate["best_at_1"]
        )
        aggregate["normalized_gain"] = _safe_normalized_gain(
            aggregate["best_at_n"].to_numpy(),
            aggregate["best_at_1"].to_numpy(),
        )
        frames.append(aggregate)
    return pd.concat(frames, ignore_index=True)


def _bootstrap_differences(
    prompt_frame: Any,
    base_condition: str,
    candidate_condition: str,
    replicates: int,
    seed: int,
) -> Any:
    """Compute paired prompt-bootstrap intervals for model differences.

    Args:
        prompt_frame: Long-form per-prompt Best-of-N DataFrame.
        base_condition: Base SD3.5-M condition.
        candidate_condition: Candidate model condition.
        replicates: Number of paired prompt resamples.
        seed: NumPy bootstrap seed.

    Returns:
        DataFrame of candidate-minus-base Best@N, raw-gain, and normalized-gain
        estimates with percentile 95% confidence intervals.
    """
    import numpy as np
    import pandas as pd

    output = []
    for group_index, (group_type, group, frame) in enumerate(
        _analysis_groups(prompt_frame)
    ):
        prompt_ids = sorted(frame["prompt_id"].unique())
        n_values = sorted(frame["n"].unique())
        by_condition_n = {
            (condition, n): (
                frame[
                    (frame["condition"] == condition) & (frame["n"] == n)
                ]
                .set_index("prompt_id")
                .loc[prompt_ids, "best_at_n"]
                .to_numpy()
            )
            for condition in (base_condition, candidate_condition)
            for n in n_values
        }
        rng = np.random.default_rng(seed + group_index)
        draws = rng.integers(
            0, len(prompt_ids), size=(replicates, len(prompt_ids))
        )
        bootstrap_means = {
            key: values[draws].mean(axis=1)
            for key, values in by_condition_n.items()
        }
        base_b1 = by_condition_n[(base_condition, 1)].mean()
        candidate_b1 = by_condition_n[(candidate_condition, 1)].mean()
        bootstrap_base_b1 = bootstrap_means[(base_condition, 1)]
        bootstrap_candidate_b1 = bootstrap_means[(candidate_condition, 1)]
        for n in n_values:
            base = by_condition_n[(base_condition, n)]
            candidate = by_condition_n[(candidate_condition, n)]
            bootstrap_base = bootstrap_means[(base_condition, n)]
            bootstrap_candidate = bootstrap_means[(candidate_condition, n)]
            observed_best = candidate.mean() - base.mean()
            bootstrap_best = bootstrap_candidate - bootstrap_base
            observed_raw = (
                candidate.mean()
                - candidate_b1
                - (base.mean() - base_b1)
            )
            bootstrap_raw = (
                bootstrap_candidate
                - bootstrap_candidate_b1
                - (bootstrap_base - bootstrap_base_b1)
            )
            observed_normalized = float(
                _safe_normalized_gain(candidate.mean(), candidate_b1)
                - _safe_normalized_gain(base.mean(), base_b1)
            )
            bootstrap_normalized = _safe_normalized_gain(
                bootstrap_candidate, bootstrap_candidate_b1
            ) - _safe_normalized_gain(
                bootstrap_base, bootstrap_base_b1
            )
            for metric, estimate, bootstrap_values in (
                ("best_at_n_difference", observed_best, bootstrap_best),
                ("raw_gain_difference", observed_raw, bootstrap_raw),
                (
                    "normalized_gain_difference",
                    observed_normalized,
                    bootstrap_normalized,
                ),
            ):
                output.append(
                    {
                        "group_type": group_type,
                        "group": group,
                        "n": n,
                        "metric": metric,
                        "estimate": estimate,
                        "ci_low": np.percentile(bootstrap_values, 2.5),
                        "ci_high": np.percentile(bootstrap_values, 97.5),
                    }
                )
    return pd.DataFrame(output)


def _condition_label(condition: str) -> str:
    """Return the plot label for a known OCR experiment condition.

    Args:
        condition: Condition identifier stored in score records.

    Returns:
        Human-readable label, preserving unknown identifiers.
    """
    labels = {
        "base": "Base SD3.5-M",
    }
    return labels.get(condition, condition)


def _plot_analysis(
    metrics: Any,
    differences: Any,
    output_dir: Path,
    condition_order: Sequence[str],
) -> None:
    """Write overall and stratified TextInVision scaling plots.

    Args:
        metrics: Aggregate scaling metrics DataFrame.
        differences: Paired-bootstrap difference DataFrame.
        output_dir: Analysis output root.
        condition_order: Base then candidate condition identifiers.

    Returns:
        None. PNG plots are written under ``output_dir/plots``.
    """
    import matplotlib.pyplot as plt

    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    colors = {
        condition_order[0]: "#35618F",
        condition_order[1]: "#D67532",
    }
    major_ticks = [1, 2, 4, 8, 16, 32, 64, 128]
    available_ticks = [
        value for value in major_ticks if value in set(metrics["n"])
    ]
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "semibold",
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )

    def style_axis(axis: Any) -> None:
        """Apply shared restrained styling to one Matplotlib axis.

        Args:
            axis: Matplotlib axis modified in place.

        Returns:
            None.
        """
        axis.set_xscale("log", base=2)
        axis.set_xticks(available_ticks, labels=[str(n) for n in available_ticks])
        axis.grid(axis="y", color="#D9DDE3", linewidth=0.8, alpha=0.7)
        axis.set_axisbelow(True)
        axis.tick_params(length=0)

    overall = metrics[
        (metrics["group_type"] == "overall") & (metrics["group"] == "all")
    ]
    overall_difference = differences[
        (differences["group_type"] == "overall")
        & (differences["group"] == "all")
        & (differences["metric"] == "best_at_n_difference")
    ].sort_values("n")
    figure, (axis, difference_axis) = plt.subplots(
        2,
        1,
        figsize=(7.4, 6.8),
        sharex=True,
        gridspec_kw={"height_ratios": [2.4, 1.0]},
    )
    for condition in condition_order:
        frame = overall[overall["condition"] == condition].sort_values("n")
        axis.plot(
            frame["n"],
            frame["best_at_n"],
            color=colors[condition],
            linewidth=2.3,
            label=_condition_label(condition),
        )
    axis.set_ylabel("Mean OCR Best@N")
    axis.set_title("TextInVision OCR Best-of-N scaling", loc="left")
    axis.legend()
    style_axis(axis)
    difference_axis.fill_between(
        overall_difference["n"].to_numpy(),
        overall_difference["ci_low"].to_numpy(),
        overall_difference["ci_high"].to_numpy(),
        color="#6B5B95",
        alpha=0.18,
        linewidth=0,
    )
    difference_axis.plot(
        overall_difference["n"],
        overall_difference["estimate"],
        color="#6B5B95",
        linewidth=2.1,
    )
    difference_axis.axhline(0, color="#5D636D", linewidth=1, linestyle="--")
    difference_axis.set_xlabel("Number of samples (N)")
    difference_axis.set_ylabel("candidate − base")
    style_axis(difference_axis)
    figure.tight_layout()
    figure.savefig(
        plots_dir / "best_at_n.png", dpi=200, bbox_inches="tight"
    )
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharex=True)
    for axis, (metric, ylabel, title) in zip(
        axes,
        (
            ("raw_gain", "Best@N − Best@1", "Raw scaling gain"),
            (
                "normalized_gain",
                "Headroom-normalized gain",
                "Normalized scaling gain",
            ),
        ),
    ):
        for condition in condition_order:
            frame = overall[overall["condition"] == condition].sort_values("n")
            axis.plot(
                frame["n"],
                frame[metric],
                color=colors[condition],
                linewidth=2.2,
                label=_condition_label(condition),
            )
        axis.set_xlabel("Number of samples (N)")
        axis.set_ylabel(ylabel)
        axis.set_title(title, loc="left")
        style_axis(axis)
    axes[0].legend()
    figure.tight_layout()
    figure.savefig(
        plots_dir / "scaling_gain.png", dpi=200, bbox_inches="tight"
    )
    plt.close(figure)

    for group_type, filename, title in (
        (
            "context_type",
            "best_at_n_by_context.png",
            "Best-of-N by prompt context",
        ),
        (
            "target_class",
            "best_at_n_by_target_class.png",
            "Best-of-N by target class",
        ),
    ):
        groups = sorted(
            metrics.loc[metrics["group_type"] == group_type, "group"].unique()
        )
        columns = 2 if len(groups) <= 2 else 3
        rows = math.ceil(len(groups) / columns)
        figure, axes = plt.subplots(
            rows,
            columns,
            figsize=(5.2 * columns, 3.8 * rows),
            squeeze=False,
        )
        for axis, group in zip(axes.flat, groups):
            group_frame = metrics[
                (metrics["group_type"] == group_type)
                & (metrics["group"] == group)
            ]
            for condition in condition_order:
                frame = group_frame[
                    group_frame["condition"] == condition
                ].sort_values("n")
                axis.plot(
                    frame["n"],
                    frame["best_at_n"],
                    color=colors[condition],
                    linewidth=2.0,
                    label=_condition_label(condition),
                )
            axis.set_title(group, loc="left")
            axis.set_xlabel("N")
            axis.set_ylabel("Mean OCR Best@N")
            style_axis(axis)
        for axis in axes.flat[len(groups) :]:
            axis.set_visible(False)
        handles, labels = axes.flat[0].get_legend_handles_labels()
        figure.legend(handles, labels, loc="upper center", ncol=2)
        figure.suptitle(title, x=0.06, ha="left", fontweight="semibold")
        figure.tight_layout(rect=(0, 0, 1, 0.94))
        figure.savefig(plots_dir / filename, dpi=200, bbox_inches="tight")
        plt.close(figure)


def run_analyze(args: argparse.Namespace) -> None:
    """Analyze paired base and candidate OCR Best-of-N curves.

    Args:
        args: ``analyze`` arguments naming complete score files, sample count,
            output directory, and bootstrap configuration.

    Returns:
        None. Long-form per-prompt curves, aggregate metrics, paired bootstrap
        intervals, plots, provenance, and a Markdown summary are written under
        ``output_dir``.
    """
    import matplotlib.pyplot as plt
    import pandas as pd

    if args.samples_per_prompt > 128:
        raise ValueError("samples_per_prompt cannot exceed 128")
    n_values = [n for n in N_VALUES if n <= args.samples_per_prompt]
    base_condition, base_grouped = _load_complete_scores(
        args.base_scores, args.samples_per_prompt
    )
    candidate_condition, candidate_grouped = _load_complete_scores(
        args.candidate_scores, args.samples_per_prompt
    )
    if set(base_grouped) != set(candidate_grouped):
        raise ValueError("Base and candidate prompt IDs do not match")
    if base_condition == candidate_condition:
        raise ValueError("Base and candidate condition labels must differ")
    metadata_fields = (
        "benchmark_id",
        "prompt",
        "target",
        "context_type",
        "target_class",
    )
    for prompt_id in base_grouped:
        base_metadata = tuple(
            base_grouped[prompt_id][0][field] for field in metadata_fields
        )
        candidate_metadata = tuple(
            candidate_grouped[prompt_id][0][field] for field in metadata_fields
        )
        if base_metadata != candidate_metadata:
            raise ValueError(
                f"Base/candidate metadata mismatch for prompt {prompt_id}"
            )

    prompt_rows = _prompt_curve_rows(
        base_condition, base_grouped, n_values
    )
    prompt_rows += _prompt_curve_rows(
        candidate_condition, candidate_grouped, n_values
    )
    prompt_frame = pd.DataFrame(prompt_rows)
    metrics = _aggregate_curves(prompt_frame)
    differences = _bootstrap_differences(
        prompt_frame,
        base_condition,
        candidate_condition,
        args.bootstrap_replicates,
        args.bootstrap_seed,
    )
    available_rewards = _available_ocr_analysis_rewards(
        base_grouped,
        candidate_grouped,
    )
    distribution_analysis = analyze_paired_distributions(
        base_grouped,
        candidate_grouped,
        available_rewards,
        _ocr_analysis_reward,
        n_values,
        args.bootstrap_replicates,
        args.bootstrap_seed,
    )
    length_analysis = pd.DataFrame(
        _ocr_length_rows(
            base_grouped,
            candidate_grouped,
            available_rewards,
        )
    )

    output_dir = Path(args.output_dir)
    metrics_dir = output_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    prompt_frame.to_csv(
        metrics_dir / "per_prompt_best_at_n.csv", index=False
    )
    metrics.to_csv(metrics_dir / "scaling_metrics.csv", index=False)
    differences.to_csv(
        metrics_dir / "paired_bootstrap_ci.csv", index=False
    )
    distribution_artifacts = write_distribution_analysis(
        distribution_analysis,
        output_dir,
    )
    distribution_analysis.transfer_metrics.to_csv(
        metrics_dir / "ocr_metric_analysis.csv",
        index=False,
    )
    length_analysis.to_csv(
        metrics_dir / "ocr_length_analysis.csv",
        index=False,
    )
    figure, axis = plt.subplots(figsize=(8.5, 5.2))
    for metric, frame in length_analysis.groupby(
        "reward_metric", sort=False
    ):
        binned = (
            frame.groupby("char_count", as_index=False)["d_endpoint"]
            .mean()
            .sort_values("char_count")
        )
        axis.plot(
            binned["char_count"],
            binned["d_endpoint"],
            linewidth=1.8,
            label=metric,
        )
    axis.axhline(0.0, color="#6B7280", linewidth=1.0)
    axis.set_xlabel("Normalized target character count")
    axis.set_ylabel("Per-prompt D at maximum N")
    axis.set_title("OCR scaling transfer versus target length", loc="left")
    axis.grid(axis="y", color="#D9DDE3", linewidth=0.8, alpha=0.7)
    axis.legend()
    figure.tight_layout()
    figure.savefig(
        output_dir / "plots" / "d_endpoint_by_length.png",
        dpi=200,
        bbox_inches="tight",
    )
    plt.close(figure)
    _plot_analysis(
        metrics,
        differences,
        output_dir,
        (base_condition, candidate_condition),
    )

    overall = metrics[
        (metrics["group_type"] == "overall") & (metrics["group"] == "all")
    ]
    endpoint_rows = overall[
        overall["n"].isin({1, args.samples_per_prompt})
    ]
    summary_lines = [
        "# TextInVision OCR Test-Time Scaling Summary",
        "",
        f"- Base condition: `{base_condition}`",
        f"- Candidate condition: `{candidate_condition}`",
        f"- Prompts: {len(base_grouped)}",
        f"- Samples per prompt: {args.samples_per_prompt}",
        f"- Best-of-N budgets: 1 through {args.samples_per_prompt}",
        f"- Paired bootstrap replicates: {args.bootstrap_replicates}",
        "",
        "## Endpoints",
        "",
        "| condition | N | mean OCR Best@N | raw gain | normalized gain |",
        "|---|---:|---:|---:|---:|",
    ]
    summary_lines.extend(
        "| {condition} | {n} | {best_at_n:.6f} | {raw_gain:.6f} | "
        "{normalized_gain:.6f} |".format(**row)
        for row in endpoint_rows.to_dict(orient="records")
    )
    summary_lines.extend(
        [
            "",
            "The primary comparison is candidate minus base in "
            "`metrics/paired_bootstrap_ci.csv`. OCR reward matches the existing "
            "PaddleOCR plus normalized-Levenshtein training metric.",
            "",
            "The common distribution analysis uses all OCR metrics present in "
            "both score files. Exact match, character accuracy, and strict "
            "edit similarity require schema-v2 scores produced by rescoring "
            "the existing images.",
        ]
    )
    (output_dir / "summary.md").write_text(
        "\n".join(summary_lines) + "\n", encoding="utf-8"
    )
    atomic_write_json(
        output_dir / "analysis_manifest.json",
        {
            "configuration": {
                "base_scores_sha256": sha256_file(args.base_scores),
                "candidate_scores_sha256": sha256_file(
                    args.candidate_scores
                ),
                "samples_per_prompt": args.samples_per_prompt,
                "n_values": n_values,
                "bootstrap_replicates": args.bootstrap_replicates,
                "bootstrap_seed": args.bootstrap_seed,
                "reward_metrics": list(available_rewards),
            },
            "artifacts": {
                "distribution_analysis": distribution_artifacts,
                "ocr_metrics": "metrics/ocr_metric_analysis.csv",
                "ocr_length": "metrics/ocr_length_analysis.csv",
                "ocr_length_plot": "plots/d_endpoint_by_length.png",
            },
            "source_git_commit": _git_commit(
                Path(__file__).resolve().parents[2]
            ),
            "command": sys.argv,
        },
    )
    append_run_log(
        output_dir / "run.log",
        f"analysis completed: prompts={len(base_grouped)}, "
        f"samples_per_prompt={args.samples_per_prompt}",
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the stage-based TextInVision OCR experiment CLI.

    Returns:
        Parser with ``generate``, ``evaluate``, and ``analyze`` subcommands.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Reproducible TextInVision OCR Best-of-N scaling for SD3.5-M"
        )
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate = subparsers.add_parser(
        "generate", help="Generate base or adapter-tuned SD3.5-M images"
    )
    generate.add_argument(
        "--condition",
        required=True,
        help=(
            "Filesystem-safe condition label; 'base' forbids an adapter and "
            "all other labels require one."
        ),
    )
    generate.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    generate.add_argument("--base-revision")
    generate.add_argument("--adapter")
    generate.add_argument("--adapter-revision")
    generate.add_argument("--benchmark-data", default=DEFAULT_BENCHMARK)
    generate.add_argument("--output-dir", required=True)
    generate.add_argument("--prompt-limit", type=int)
    generate.add_argument("--samples-per-prompt", type=int, default=128)
    generate.add_argument("--batch-size", type=int, default=1)
    generate.add_argument("--seed", type=int, default=12345)
    generate.add_argument("--guidance-scale", type=float, default=4.5)
    generate.set_defaults(function=run_generate)

    evaluate = subparsers.add_parser(
        "evaluate", help="Score a generation manifest with PaddleOCR"
    )
    evaluate.add_argument("--generation-dir", required=True)
    evaluate.add_argument("--benchmark-data", default=DEFAULT_BENCHMARK)
    evaluate.add_argument("--output-dir", required=True)
    evaluate.add_argument("--prompt-limit", type=int)
    evaluate.add_argument(
        "--ocr-use-gpu",
        action="store_true",
        help="Run PaddleOCR on GPU instead of the existing CPU default.",
    )
    evaluate.set_defaults(function=run_evaluate)

    analyze = subparsers.add_parser(
        "analyze", help="Compute paired OCR Best-of-N metrics"
    )
    analyze.add_argument("--base-scores", required=True)
    analyze.add_argument("--candidate-scores", required=True)
    analyze.add_argument("--output-dir", required=True)
    analyze.add_argument("--samples-per-prompt", type=int, default=128)
    analyze.add_argument("--bootstrap-replicates", type=int, default=2000)
    analyze.add_argument("--bootstrap-seed", type=int, default=20260901)
    analyze.set_defaults(function=run_analyze)
    return parser


def main() -> None:
    """Parse CLI arguments and execute the selected experiment stage.

    Returns:
        None.
    """
    args = build_parser().parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
