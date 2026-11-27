#!/usr/bin/env python3
"""Generate, reward-score, and analyze Parti Prompts Best-of-N scaling."""

from __future__ import annotations

import argparse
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
    selection_transfer_analysis,
    write_distribution_analysis,
)

try:
    from .reward_models import HPSv21, ImageReward, PickScore
    from .utils import (
        MAX_SAMPLES_PER_PROMPT,
        N_VALUES,
        append_run_log,
        atomic_write_json,
        atomic_write_jsonl,
        batches_for_rank,
        build_jobs,
        derive_sample_seed,
        finite_best_of_n_u_statistic,
        fixed_batches,
        image_path,
        is_valid_png,
        load_parti_prompts,
        load_valid_rank_records,
        merge_rank_shards,
        rank_shard_path,
        read_jsonl,
        sha256_directory,
        sha256_file,
    )
except ImportError:
    from reward_models import HPSv21, ImageReward, PickScore  # type: ignore
    from utils import (  # type: ignore
        MAX_SAMPLES_PER_PROMPT,
        N_VALUES,
        append_run_log,
        atomic_write_json,
        atomic_write_jsonl,
        batches_for_rank,
        build_jobs,
        derive_sample_seed,
        finite_best_of_n_u_statistic,
        fixed_batches,
        image_path,
        is_valid_png,
        load_parti_prompts,
        load_valid_rank_records,
        merge_rank_shards,
        rank_shard_path,
        read_jsonl,
        sha256_directory,
        sha256_file,
    )


DEFAULT_BASE_MODEL = "stabilityai/stable-diffusion-3.5-medium"
DEFAULT_BENCHMARK = "dataset/parti-prompts/parti-prompts.tsv"
REWARD_METRICS = ("pickscore", "image_reward", "hpsv2")
GENERATION_CHECKPOINT_RECORDS = 256
EVALUATION_CHECKPOINT_RECORDS = 64
IMAGE_SIZE = 512
INFERENCE_STEPS = 40
PLOT_FILENAMES = {
    metric: {
        "best_at_n": f"best_at_n_{metric}.png",
        "raw_gain": f"raw_gain_{metric}.png",
        "endpoint_normalized_gain": (
            f"endpoint_normalized_gain_{metric}.png"
        ),
        "paired_gap": f"paired_gap_{metric}.png",
    }
    for metric in REWARD_METRICS
}


def _distributed_timeout() -> timedelta:
    """Return the positive Accelerate process-group timeout.

    Returns:
        Timeout configured by ``TTS_DISTRIBUTED_TIMEOUT_SECONDS``, defaulting
        to two hours.

    Raises:
        ValueError: If the environment value is not a positive integer.
    """
    raw_value = os.environ.get("TTS_DISTRIBUTED_TIMEOUT_SECONDS", "7200")
    try:
        seconds = int(raw_value)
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
    """Return a Git commit for run provenance when available.

    Args:
        repo_root: Repository working tree.

    Returns:
        Full commit SHA, or ``None`` if Git metadata cannot be read.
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


def _runtime_metadata(kind: str) -> dict[str, Any]:
    """Collect lightweight package and accelerator provenance.

    Args:
        kind: ``"generation"`` or ``"evaluation"``.

    Returns:
        JSON-serializable runtime versions and active GPU details.
    """
    import accelerate
    import torch

    metadata: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "accelerate": accelerate.__version__,
        "cuda": torch.version.cuda,
        "gpu": (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        ),
    }
    if kind == "generation":
        import diffusers
        import peft
        import transformers

        metadata.update(
            {
                "diffusers": diffusers.__version__,
                "peft": peft.__version__,
                "transformers": transformers.__version__,
            }
        )
    return metadata


def _local_adapter_metadata(adapter: str | None) -> dict[str, Any] | None:
    """Describe a local PEFT adapter and validate its required files.

    Args:
        adapter: Local adapter directory, Hub repository ID, or ``None``.

    Returns:
        Absolute path and file hashes for a local adapter, otherwise ``None``.

    Raises:
        ValueError: If a local adapter is incomplete.
    """
    if not adapter:
        return None
    root = Path(adapter).expanduser()
    if not root.exists():
        return None
    config = root / "adapter_config.json"
    weights = root / "adapter_model.safetensors"
    if not config.is_file() or not weights.is_file():
        raise ValueError(
            f"Local adapter must contain {config.name} and {weights.name}: {root}"
        )
    return {
        "path": str(root.resolve()),
        "adapter_config_sha256": sha256_file(config),
        "adapter_model_sha256": sha256_file(weights),
    }


def _model_identity(
    model_or_path: str,
    revision: str | None,
) -> dict[str, Any]:
    """Resolve an immutable local or Hugging Face model identity.

    Args:
        model_or_path: Local model path or Hugging Face repository ID.
        revision: Optional requested Hub revision.

    Returns:
        Identity containing a complete local digest or a resolved Hub commit.
        If Hub resolution fails, the requested revision is retained and
        ``resolution_error`` records why provenance is not fully immutable.
    """
    local = Path(model_or_path).expanduser()
    if local.is_dir():
        return {
            "source": "local_directory",
            "path": str(local.resolve()),
            "sha256": sha256_directory(local),
        }
    if local.is_file():
        return {
            "source": "local_file",
            "path": str(local.resolve()),
            "sha256": sha256_file(local),
        }
    identity: dict[str, Any] = {
        "source": "huggingface",
        "model_id": model_or_path,
        "requested_revision": revision,
    }
    try:
        from huggingface_hub import HfApi

        identity["resolved_revision"] = HfApi().model_info(
            model_or_path, revision=revision
        ).sha
    except Exception as error:
        identity["resolved_revision"] = revision
        identity["resolution_error"] = f"{type(error).__name__}: {error}"
    return identity


def _local_asset_identity(
    path: str | Path,
    is_directory: bool,
) -> dict[str, Any]:
    """Build a complete immutable identity for one evaluation asset.

    Args:
        path: Validated local model file or directory.
        is_directory: Whether to hash the complete directory tree.

    Returns:
        Absolute path, asset kind, and SHA-256 digest.
    """
    resolved = Path(path).expanduser().resolve()
    return {
        "path": str(resolved),
        "kind": "directory" if is_directory else "file",
        "sha256": (
            sha256_directory(resolved)
            if is_directory
            else sha256_file(resolved)
        ),
    }


def _write_or_validate_manifest(
    path: Path,
    manifest: Mapping[str, Any],
    extension_key: str | None = None,
    replaceable_keys: Sequence[str] = (),
) -> None:
    """Write a stage manifest or validate a compatible resumed run.

    Args:
        path: Manifest destination.
        manifest: Proposed complete manifest.
        extension_key: Optional integer field allowed only to increase.
        replaceable_keys: Configuration fields allowed to change on resume.

    Returns:
        None.

    Raises:
        ValueError: If existing and proposed experiment semantics differ.
    """
    if not path.is_file():
        atomic_write_json(path, manifest)
        return
    existing = json.loads(path.read_text(encoding="utf-8"))
    old = existing.get("configuration", {})
    new = manifest.get("configuration", {})
    if old == new:
        return
    changed = {
        key for key in set(old) | set(new) if old.get(key) != new.get(key)
    }
    allowed = set(replaceable_keys)
    valid_extension = True
    if extension_key is not None:
        allowed.add(extension_key)
        if extension_key in changed:
            valid_extension = (
                isinstance(old.get(extension_key), int)
                and isinstance(new.get(extension_key), int)
                and new[extension_key] > old[extension_key]
            )
    if not changed.issubset(allowed) or not valid_extension:
        raise ValueError(
            f"Existing run at {path.parent} has incompatible configuration"
        )
    updated = dict(manifest)
    updated["configuration_history"] = [
        *existing.get("configuration_history", []),
        old,
    ]
    atomic_write_json(path, updated)


def _save_png_atomic(image: Any, destination: Path) -> None:
    """Atomically save a PIL-compatible image as PNG.

    Args:
        image: PIL-compatible image object.
        destination: Final image path.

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
    prompt: Mapping[str, Any],
    sample_idx: int,
    seed: int,
    destination: Path,
) -> dict[str, Any]:
    """Build one complete generated-image manifest record.

    Args:
        args: Parsed generation configuration.
        prompt: Validated Parti benchmark record.
        sample_idx: Zero-based sample index.
        seed: Deterministic per-image seed.
        destination: Generated PNG path.

    Returns:
        JSON-serializable generation metadata.
    """
    return {
        "model_condition": args.condition,
        **dict(prompt),
        "sample_idx": sample_idx,
        "seed": seed,
        "image_path": str(destination.resolve()),
        "height": IMAGE_SIZE,
        "width": IMAGE_SIZE,
        "num_inference_steps": INFERENCE_STEPS,
        "guidance_scale": args.guidance_scale,
        "negative_prompt": "",
    }


def _valid_generation_record(
    record: Mapping[str, Any],
    expected: Mapping[str, Any] | None = None,
) -> bool:
    """Check one generation record and optional exact expected metadata.

    Args:
        record: Candidate generation mapping.
        expected: Optional canonical record whose generation semantics and
            prompt/sample metadata must match exactly.

    Returns:
        ``True`` only when required metadata exists and the PNG is valid.
    """
    try:
        valid = (
            int(record["prompt_id"]) >= 0
            and int(record["sample_idx"]) >= 0
            and isinstance(record["prompt"], str)
            and is_valid_png(record["image_path"], (IMAGE_SIZE, IMAGE_SIZE))
        )
        if not valid or expected is None:
            return valid
        identity_fields = (
            "model_condition",
            "prompt_id",
            "benchmark_id",
            "sample_idx",
            "prompt",
            "category",
            "challenge",
            "note",
            "seed",
            "image_path",
            "height",
            "width",
            "num_inference_steps",
            "guidance_scale",
            "negative_prompt",
        )
        return all(record.get(field) == expected.get(field) for field in identity_fields)
    except (KeyError, TypeError, ValueError):
        return False


def run_generate(args: argparse.Namespace) -> None:
    """Generate deterministic SD3.5-M base or PEFT-LoRA samples.

    Args:
        args: ``generate`` CLI arguments.

    Returns:
        None. Images, rank shards, consolidated manifest, run manifest, and
        persistent log are written under ``output_dir``.
    """
    import torch
    from accelerate import Accelerator
    from accelerate.utils import InitProcessGroupKwargs
    from diffusers import StableDiffusion3Pipeline
    from peft import PeftModel
    from tqdm.auto import tqdm

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.condition):
        raise ValueError("condition must be a filesystem-safe label")
    if args.condition == "base" and args.adapter:
        raise ValueError("The base condition must not load an adapter")
    if args.condition != "base" and not args.adapter:
        raise ValueError("Every non-base condition requires --adapter")
    if args.batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if not math.isfinite(args.guidance_scale) or args.guidance_scale <= 0:
        raise ValueError("guidance_scale must be a positive finite value")

    accelerator = Accelerator(
        kwargs_handlers=[InitProcessGroupKwargs(timeout=_distributed_timeout())]
    )
    output_dir = Path(args.output_dir)
    prompts = load_parti_prompts(args.benchmark_data, args.prompt_limit)
    prompt_by_id = {int(row["prompt_id"]): row for row in prompts}
    jobs = build_jobs(prompts, args.samples_per_prompt)
    local_batches = batches_for_rank(
        fixed_batches(jobs, args.batch_size),
        accelerator.process_index,
        accelerator.num_processes,
    )
    local_jobs = [job for batch in local_batches for job in batch]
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
        "height": IMAGE_SIZE,
        "width": IMAGE_SIZE,
        "num_inference_steps": INFERENCE_STEPS,
        "guidance_scale": args.guidance_scale,
        "negative_prompt": "",
        "dtype": "float16",
        "record_storage_layout": "rank_sharded_jsonl_v1",
    }
    if accelerator.is_main_process:
        base_model_identity = _model_identity(
            args.base_model, args.base_revision
        )
        adapter_identity = (
            _model_identity(args.adapter, args.adapter_revision)
            if args.adapter
            else None
        )
        _write_or_validate_manifest(
            output_dir / "run_manifest.json",
            {
                "configuration": configuration,
                "base_model_identity": base_model_identity,
                "adapter_identity": adapter_identity,
                "local_adapter": _local_adapter_metadata(args.adapter),
                "source_git_commit": _git_commit(
                    Path(__file__).resolve().parents[2]
                ),
                "runtime": _runtime_metadata("generation"),
                "world_size_used": accelerator.num_processes,
                "command": sys.argv,
            },
            extension_key="samples_per_prompt",
        )
        append_run_log(
            output_dir / "run.log",
            f"generation started: condition={args.condition}, "
            f"world_size={accelerator.num_processes}, jobs={len(jobs)}",
        )
    accelerator.wait_for_everyone()

    shard = rank_shard_path(
        output_dir, len(jobs), accelerator.num_processes, accelerator.process_index
    )
    expected_local_records = {
        (int(job["prompt_id"]), int(job["sample_idx"])): _generation_record(
            args,
            prompt_by_id[int(job["prompt_id"])],
            int(job["sample_idx"]),
            derive_sample_seed(
                args.seed, int(job["prompt_id"]), int(job["sample_idx"])
            ),
            image_path(
                output_dir, int(job["prompt_id"]), int(job["sample_idx"])
            ),
        )
        for job in local_jobs
    }
    cached = load_valid_rank_records(
        shard,
        local_jobs,
        lambda record: _valid_generation_record(
            record,
            expected_local_records.get(
                (int(record["prompt_id"]), int(record["sample_idx"]))
            ),
        ),
        "Generation",
    )
    local_records: list[dict[str, Any]] = []
    pipeline: Any | None = None
    checkpoint_size = len(cached)
    for batch in tqdm(
        local_batches,
        desc=f"Generate rank {accelerator.process_index}",
        position=accelerator.local_process_index,
        leave=True,
    ):
        pending: list[tuple[Mapping[str, Any], Path, int]] = []
        batch_records: dict[tuple[int, int], dict[str, Any]] = {}
        for job in batch:
            prompt_id = int(job["prompt_id"])
            sample_idx = int(job["sample_idx"])
            key = (prompt_id, sample_idx)
            destination = image_path(output_dir, prompt_id, sample_idx)
            seed = derive_sample_seed(args.seed, prompt_id, sample_idx)
            cached_record = cached.get(key)
            if cached_record is not None:
                batch_records[key] = cached_record
            elif is_valid_png(destination, (IMAGE_SIZE, IMAGE_SIZE)):
                batch_records[key] = _generation_record(
                    args, prompt_by_id[prompt_id], sample_idx, seed, destination
                )
            else:
                pending.append((job, destination, seed))
        if pending:
            if pipeline is None:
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
                        pipeline.transformer, args.adapter, **adapter_kwargs
                    )
                    pipeline.transformer = (
                        pipeline.transformer.merge_and_unload()
                    )
                pipeline = pipeline.to(accelerator.device)
                pipeline.set_progress_bar_config(disable=True)
            generators = [
                torch.Generator(device=accelerator.device).manual_seed(seed)
                for _, _, seed in pending
            ]
            with torch.inference_mode():
                result = pipeline(
                    prompt=[
                        prompt_by_id[int(job["prompt_id"])]["prompt"]
                        for job, _, _ in pending
                    ],
                    negative_prompt=[""] * len(pending),
                    height=IMAGE_SIZE,
                    width=IMAGE_SIZE,
                    num_inference_steps=INFERENCE_STEPS,
                    guidance_scale=args.guidance_scale,
                    generator=generators,
                )
            for (job, destination, seed), generated in zip(
                pending, result.images
            ):
                _save_png_atomic(generated, destination)
                if not is_valid_png(destination, (IMAGE_SIZE, IMAGE_SIZE)):
                    raise RuntimeError(f"Invalid generated PNG: {destination}")
                prompt_id = int(job["prompt_id"])
                sample_idx = int(job["sample_idx"])
                batch_records[(prompt_id, sample_idx)] = _generation_record(
                    args, prompt_by_id[prompt_id], sample_idx, seed, destination
                )
        local_records.extend(
            batch_records[(int(job["prompt_id"]), int(job["sample_idx"]))]
            for job in batch
        )
        if len(local_records) - checkpoint_size >= GENERATION_CHECKPOINT_RECORDS:
            atomic_write_jsonl(shard, local_records)
            checkpoint_size = len(local_records)
    if len(local_records) != len(local_jobs):
        raise RuntimeError("Generation rank produced incomplete records")
    atomic_write_jsonl(shard, local_records)

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        records = merge_rank_shards(
            output_dir, jobs, accelerator.num_processes, "Generation"
        )
        _validate_generation_manifest(
            output_dir,
            records,
            {"configuration": configuration},
            prompts,
            str(configuration["benchmark_data_sha256"]),
            args.prompt_limit,
        )
        atomic_write_jsonl(output_dir / "manifest.jsonl", records)
        append_run_log(
            output_dir / "run.log",
            f"generation completed: records={len(records)}",
        )
    accelerator.wait_for_everyone()
    accelerator.end_training()


def _valid_score_record(
    record: Mapping[str, Any],
    expected_generation: Mapping[str, Any] | None = None,
) -> bool:
    """Check finite rewards and exact generation identity for one score row.

    Args:
        record: Candidate score mapping.
        expected_generation: Optional generation row whose condition,
            prompt/sample metadata, and image path must match exactly.

    Returns:
        ``True`` when all rewards are finite and, when supplied, all reusable
        score identity fields match ``expected_generation``.
    """
    try:
        finite = (
            int(record["prompt_id"]) >= 0
            and int(record["sample_idx"]) >= 0
            and all(
                math.isfinite(float(record[metric]))
                for metric in REWARD_METRICS
            )
        )
        if not finite:
            return False
        if expected_generation is None:
            return True
        identity_fields = (
            "model_condition",
            "prompt_id",
            "benchmark_id",
            "sample_idx",
            "prompt",
            "category",
            "challenge",
            "note",
            "image_path",
        )
        return all(
            record.get(field) == expected_generation.get(field)
            for field in identity_fields
        )
    except (KeyError, TypeError, ValueError):
        return False


def _validate_generation_manifest(
    generation_dir: Path,
    records: Sequence[Mapping[str, Any]],
    provenance: Mapping[str, Any],
    prompts: Sequence[Mapping[str, Any]],
    benchmark_sha256: str,
    prompt_limit: int | None,
) -> dict[str, Any]:
    """Validate generation semantics and exact prompt/sample coverage.

    Args:
        generation_dir: Generation output root used to derive canonical images.
        records: Parsed consolidated generation manifest rows.
        provenance: Parsed generation ``run_manifest.json``.
        prompts: Strictly loaded Parti benchmark selection.
        benchmark_sha256: Digest of the current benchmark TSV.
        prompt_limit: Current benchmark prefix selection.

    Returns:
        Validated generation configuration dictionary.

    Raises:
        ValueError: If semantics, metadata, image paths, or exact job coverage
            differ from the expected benchmark and sample plan. Image payloads
            are deliberately decoded only by their assigned evaluation rank.
    """
    configuration = provenance.get("configuration")
    if not isinstance(configuration, dict) or configuration.get("stage") != "generate":
        raise ValueError("Generation run manifest has invalid configuration")
    if configuration.get("benchmark_data_sha256") != benchmark_sha256:
        raise ValueError("Generation benchmark digest does not match")
    if configuration.get("prompt_limit") != prompt_limit:
        raise ValueError("Generation prompt_limit does not match evaluation")
    try:
        samples_per_prompt = int(configuration["samples_per_prompt"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Generation sample count is invalid") from error
    expected_jobs = build_jobs(prompts, samples_per_prompt)
    expected_keys = [
        (int(job["prompt_id"]), int(job["sample_idx"])) for job in expected_jobs
    ]
    try:
        actual_keys = [
            (int(row["prompt_id"]), int(row["sample_idx"])) for row in records
        ]
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Generation manifest contains an invalid job key") from error
    if (
        len(actual_keys) != len(expected_keys)
        or len(actual_keys) != len(set(actual_keys))
        or set(actual_keys) != set(expected_keys)
    ):
        raise ValueError(
            "Generation manifest does not have exact expected sample coverage"
        )
    prompt_by_id = {int(prompt["prompt_id"]): prompt for prompt in prompts}
    condition = configuration.get("condition")
    canonical_generation_dir = Path(os.path.abspath(generation_dir))
    for row in records:
        prompt_id = int(row["prompt_id"])
        sample_idx = int(row["sample_idx"])
        prompt = prompt_by_id[prompt_id]
        expected_image = image_path(
            canonical_generation_dir, prompt_id, sample_idx
        )
        if row.get("model_condition") != condition or any(
            row.get(field) != prompt[field]
            for field in ("benchmark_id", "prompt", "category", "challenge", "note")
        ):
            raise ValueError(
                f"Generation metadata mismatch for prompt {prompt_id}"
            )
        actual_image = Path(
            os.path.abspath(str(row.get("image_path", "")))
        )
        if actual_image != expected_image:
            raise ValueError(
                f"Generation image path mismatch for prompt {prompt_id}, "
                f"sample {sample_idx}"
            )
        if (
            row.get("seed")
            != derive_sample_seed(
                int(configuration["seed"]), prompt_id, sample_idx
            )
            or row.get("guidance_scale") != configuration.get("guidance_scale")
            or row.get("num_inference_steps") != INFERENCE_STEPS
            or row.get("height") != IMAGE_SIZE
            or row.get("width") != IMAGE_SIZE
        ):
            raise ValueError(
                f"Generation semantics mismatch for prompt {prompt_id}, "
                f"sample {sample_idx}"
            )
    return dict(configuration)


def _require_local_evaluation_assets(args: argparse.Namespace) -> None:
    """Validate every evaluate-stage model argument as a local path.

    Args:
        args: Parsed evaluation arguments.

    Returns:
        None.

    Raises:
        ValueError: If any model path is not the required local file kind.
    """
    requirements = (
        ("pickscore_processor", True),
        ("pickscore_model", True),
        ("imagereward_checkpoint", False),
        ("imagereward_med_config", False),
        ("imagereward_bert_tokenizer", True),
        ("hpsv2_checkpoint", False),
    )
    for name, is_directory in requirements:
        path = Path(getattr(args, name)).expanduser()
        valid = path.is_dir() if is_directory else path.is_file()
        if not valid:
            kind = "directory" if is_directory else "file"
            raise ValueError(f"--{name.replace('_', '-')} must be a local {kind}")


def run_evaluate(args: argparse.Namespace) -> None:
    """Evaluate each image with PickScore, ImageReward, and HPS v2.1.

    Args:
        args: ``evaluate`` CLI arguments with explicit local model assets.

    Returns:
        None. A single score row containing all three metrics is emitted per
        image through resumable rank shards and consolidated ``scores.jsonl``.
    """
    import torch
    from accelerate import Accelerator
    from accelerate.utils import InitProcessGroupKwargs
    from PIL import Image
    from tqdm.auto import tqdm

    if args.batch_size <= 0:
        raise ValueError("batch_size must be positive")
    _require_local_evaluation_assets(args)
    accelerator = Accelerator(
        kwargs_handlers=[InitProcessGroupKwargs(timeout=_distributed_timeout())]
    )
    generation_dir = Path(args.generation_dir)
    output_dir = Path(args.output_dir)
    generation_manifest = generation_dir / "manifest.jsonl"
    generation_run_manifest = generation_dir / "run_manifest.json"
    jobs = sorted(
        read_jsonl(generation_manifest),
        key=lambda row: (int(row["prompt_id"]), int(row["sample_idx"])),
    )
    generation_provenance = json.loads(
        generation_run_manifest.read_text(encoding="utf-8")
    )
    prompts = load_parti_prompts(args.benchmark_data, args.prompt_limit)
    benchmark_sha256 = sha256_file(args.benchmark_data)
    generation_configuration = _validate_generation_manifest(
        generation_dir,
        jobs,
        generation_provenance,
        prompts,
        benchmark_sha256,
        args.prompt_limit,
    )
    generation_by_key = {
        (int(job["prompt_id"]), int(job["sample_idx"])): job for job in jobs
    }

    local_batches = batches_for_rank(
        fixed_batches(jobs, args.batch_size),
        accelerator.process_index,
        accelerator.num_processes,
    )
    local_jobs = [job for batch in local_batches for job in batch]
    if accelerator.is_main_process:
        reward_model_identities = {
            "pickscore_processor": _local_asset_identity(
                args.pickscore_processor, True
            ),
            "pickscore_model": _local_asset_identity(
                args.pickscore_model, True
            ),
            "imagereward_checkpoint": _local_asset_identity(
                args.imagereward_checkpoint, False
            ),
            "imagereward_med_config": _local_asset_identity(
                args.imagereward_med_config, False
            ),
            "imagereward_bert_tokenizer": _local_asset_identity(
                args.imagereward_bert_tokenizer, True
            ),
            "hpsv2_checkpoint": _local_asset_identity(
                args.hpsv2_checkpoint, False
            ),
        }
        base_model_identity = generation_provenance.get(
            "base_model_identity"
        ) or {
            "source": "generation_configuration",
            "model_id_or_path": generation_configuration.get("base_model"),
            "requested_revision": generation_configuration.get("base_revision"),
        }
        adapter_identity = generation_provenance.get(
            "adapter_identity",
            generation_provenance.get("local_adapter"),
        )
        score_semantics = {
            "pickscore": (
                "normalized paired CLIP diagonal logit: "
                "exp(logit_scale)*cosine/26"
            ),
            "image_reward": (
                "official standardized ImageReward BLIP reward head"
            ),
            "hpsv2": (
                "official HPS v2.1 paired OpenCLIP ViT-H/14 cosine similarity"
            ),
        }
        configuration = {
            "stage": "evaluate",
            "generation_manifest_sha256": sha256_file(generation_manifest),
            "generation_condition": generation_configuration["condition"],
            "samples_per_prompt": generation_configuration[
                "samples_per_prompt"
            ],
            "seed": generation_configuration["seed"],
            "guidance_scale": generation_configuration["guidance_scale"],
            "benchmark_data_sha256": benchmark_sha256,
            "base_model_identity": base_model_identity,
            "adapter_identity": adapter_identity,
            "prompt_limit": args.prompt_limit,
            "batch_size": args.batch_size,
            "reward_metrics": list(REWARD_METRICS),
            "reward_model_identities": reward_model_identities,
            "score_semantics": score_semantics,
            "record_storage_layout": "rank_sharded_jsonl_v1",
        }
        _write_or_validate_manifest(
            output_dir / "score_manifest.json",
            {
                "configuration": configuration,
                "source_git_commit": _git_commit(
                    Path(__file__).resolve().parents[2]
                ),
                "runtime": _runtime_metadata("evaluation"),
                "world_size_used": accelerator.num_processes,
                "command": sys.argv,
            },
            replaceable_keys=("generation_manifest_sha256",),
        )
        append_run_log(
            output_dir / "run.log",
            f"evaluation started: world_size={accelerator.num_processes}, "
            f"jobs={len(jobs)}, batch_size={args.batch_size}",
        )
    accelerator.wait_for_everyone()

    shard = rank_shard_path(
        output_dir, len(jobs), accelerator.num_processes, accelerator.process_index
    )
    cached = load_valid_rank_records(
        shard,
        local_jobs,
        lambda record: _valid_score_record(
            record,
            generation_by_key.get(
                (int(record["prompt_id"]), int(record["sample_idx"]))
            ),
        ),
        "Reward evaluation",
    )
    scorers: tuple[PickScore, ImageReward, HPSv21] | None = None
    local_records: list[dict[str, Any]] = []
    checkpoint_size = len(cached)
    for batch in tqdm(
        local_batches,
        desc=f"Reward rank {accelerator.process_index}",
        position=accelerator.local_process_index,
        leave=True,
    ):
        uncached = [
            job
            for job in batch
            if (int(job["prompt_id"]), int(job["sample_idx"])) not in cached
        ]
        computed: dict[tuple[int, int], dict[str, Any]] = {}
        if uncached:
            if scorers is None:
                scorers = (
                    PickScore(
                        args.pickscore_processor,
                        args.pickscore_model,
                        accelerator.device,
                        torch.float32,
                    ),
                    ImageReward(
                        args.imagereward_checkpoint,
                        args.imagereward_med_config,
                        args.imagereward_bert_tokenizer,
                        accelerator.device,
                    ),
                    HPSv21(
                        args.hpsv2_checkpoint,
                        accelerator.device,
                        precision="fp32",
                    ),
                )
            images = []
            for job in uncached:
                with Image.open(job["image_path"]) as image:
                    images.append(image.convert("RGB").copy())
            prompt_texts = [str(job["prompt"]) for job in uncached]
            pick_scores = scorers[0].score_batch(prompt_texts, images)
            image_rewards = scorers[1].score_batch(prompt_texts, images)
            hps_scores = scorers[2].score_batch(prompt_texts, images)
            for job, pick, image_reward, hps in zip(
                uncached, pick_scores, image_rewards, hps_scores
            ):
                key = (int(job["prompt_id"]), int(job["sample_idx"]))
                computed[key] = {
                    "model_condition": job["model_condition"],
                    "prompt_id": key[0],
                    "benchmark_id": job["benchmark_id"],
                    "sample_idx": key[1],
                    "prompt": job["prompt"],
                    "category": job["category"],
                    "challenge": job["challenge"],
                    "note": job["note"],
                    "image_path": job["image_path"],
                    "pickscore": pick,
                    "image_reward": image_reward,
                    "hpsv2": hps,
                }
        for job in batch:
            key = (int(job["prompt_id"]), int(job["sample_idx"]))
            record = cached.get(key)
            if record is None:
                record = computed.get(key)
            if record is None:
                raise RuntimeError(f"Evaluation did not produce score job {key}")
            local_records.append(record)
        if not all(
            isinstance(row, dict)
            and _valid_score_record(
                row,
                generation_by_key[
                    (int(row["prompt_id"]), int(row["sample_idx"]))
                ],
            )
            for row in local_records
        ):
            raise RuntimeError("Evaluation produced an invalid score row")
        if len(local_records) - checkpoint_size >= EVALUATION_CHECKPOINT_RECORDS:
            atomic_write_jsonl(shard, local_records)
            checkpoint_size = len(local_records)
    if len(local_records) != len(local_jobs):
        raise RuntimeError("Evaluation rank produced incomplete records")
    atomic_write_jsonl(shard, local_records)

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        score_rows = merge_rank_shards(
            output_dir, jobs, accelerator.num_processes, "Reward evaluation"
        )
        if not all(
            _valid_score_record(
                row,
                generation_by_key[
                    (int(row["prompt_id"]), int(row["sample_idx"]))
                ],
            )
            for row in score_rows
        ):
            raise RuntimeError("Merged evaluation contains invalid rewards")
        atomic_write_jsonl(output_dir / "scores.jsonl", score_rows)
        append_run_log(
            output_dir / "run.log",
            f"evaluation completed: scores={len(score_rows)}",
        )
    accelerator.wait_for_everyone()
    accelerator.end_training()


def _load_complete_scores(
    path: str | Path,
    required_samples: int,
) -> tuple[str, dict[int, list[dict[str, Any]]]]:
    """Load one condition and enforce complete finite prompt/sample coverage.

    Args:
        path: Consolidated ``scores.jsonl`` path.
        required_samples: Exact sample count required for every prompt.

    Returns:
        Condition label and score rows grouped by prompt ID.

    Raises:
        ValueError: If conditions, indices, metadata, or metrics are invalid.
    """
    rows = read_jsonl(path)
    if not rows:
        raise ValueError(f"No score rows found in {path}")
    conditions = {row.get("model_condition") for row in rows}
    if len(conditions) != 1 or not next(iter(conditions)):
        raise ValueError(f"Expected exactly one model condition in {path}")
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if not _valid_score_record(row):
            raise ValueError(f"Invalid score record in {path}")
        grouped[int(row["prompt_id"])].append(row)
    expected_indices = set(range(required_samples))
    for prompt_id, prompt_rows in grouped.items():
        indices = {int(row["sample_idx"]) for row in prompt_rows}
        if len(prompt_rows) != required_samples or indices != expected_indices:
            raise ValueError(
                f"Prompt {prompt_id} does not contain samples "
                f"0..{required_samples - 1}"
            )
        prompt_rows.sort(key=lambda row: int(row["sample_idx"]))
    return str(next(iter(conditions))), dict(grouped)


def _parti_analysis_reward(
    row: Mapping[str, Any],
    metric: str,
) -> float:
    """Read one named preference reward from a Parti score record.

    Args:
        row: Complete Parti score record containing PickScore, ImageReward,
            and HPS v2.1 values for one generated image.
        metric: Reward name from ``REWARD_METRICS``.

    Returns:
        Finite scalar reward on the evaluator's native scale.

    Raises:
        ValueError: If the metric is unsupported or its value is non-finite.
    """
    if metric not in REWARD_METRICS:
        raise ValueError(f"Unsupported Parti reward metric: {metric}")
    value = float(row[metric])
    if not math.isfinite(value):
        raise ValueError(f"Parti reward {metric} must be finite")
    return value


def _parti_reward_agreement_rows(
    base_grouped: Mapping[int, Sequence[Mapping[str, Any]]],
    candidate_grouped: Mapping[int, Sequence[Mapping[str, Any]]],
    base_condition: str,
    candidate_condition: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Measure per-prompt evaluator agreement and its relation to ``D_128``.

    Args:
        base_grouped: Complete base score rows keyed by prompt ID.
        candidate_grouped: Complete candidate score rows keyed by prompt ID.
        base_condition: Base condition label.
        candidate_condition: Candidate condition label.

    Returns:
        A pair of row lists. The first contains per-prompt Spearman and Kendall
        agreement for every evaluator pair and condition, plus target-reward
        ``D_128`` for PickScore-versus-independent-evaluator candidate rows.
        The second contains candidate agreement-quintile summaries.
    """
    import numpy as np
    from scipy.stats import kendalltau, spearmanr

    pairs = (
        ("pickscore", "image_reward"),
        ("pickscore", "hpsv2"),
        ("image_reward", "hpsv2"),
    )
    d128: dict[tuple[int, str], float] = {}
    for prompt_id in sorted(base_grouped):
        for target in ("image_reward", "hpsv2"):
            base = np.asarray(
                [
                    _parti_analysis_reward(row, target)
                    for row in base_grouped[prompt_id]
                ],
                dtype=np.float64,
            )
            candidate = np.asarray(
                [
                    _parti_analysis_reward(row, target)
                    for row in candidate_grouped[prompt_id]
                ],
                dtype=np.float64,
            )
            d128[(prompt_id, target)] = float(
                (candidate.max() - candidate.mean())
                - (base.max() - base.mean())
            )

    rows: list[dict[str, Any]] = []
    for condition, grouped in (
        (base_condition, base_grouped),
        (candidate_condition, candidate_grouped),
    ):
        for prompt_id, prompt_rows in grouped.items():
            for left, right in pairs:
                left_values = [
                    _parti_analysis_reward(row, left) for row in prompt_rows
                ]
                right_values = [
                    _parti_analysis_reward(row, right) for row in prompt_rows
                ]
                spearman = float(
                    spearmanr(left_values, right_values).statistic
                )
                kendall = float(kendalltau(left_values, right_values).statistic)
                target_d128 = (
                    d128[(prompt_id, right)]
                    if condition == candidate_condition
                    and left == "pickscore"
                    and right in {"image_reward", "hpsv2"}
                    else float("nan")
                )
                rows.append(
                    {
                        "condition": condition,
                        "prompt_id": int(prompt_id),
                        "left_metric": left,
                        "right_metric": right,
                        "spearman": spearman,
                        "kendall_tau": kendall,
                        "target_d_128": target_d128,
                    }
                )

    summaries: list[dict[str, Any]] = []
    candidate_rows = [
        row
        for row in rows
        if row["condition"] == candidate_condition
        and row["left_metric"] == "pickscore"
        and row["right_metric"] in {"image_reward", "hpsv2"}
    ]
    for target in ("image_reward", "hpsv2"):
        selected = [
            row for row in candidate_rows if row["right_metric"] == target
        ]
        ordered = sorted(
            selected,
            key=lambda row: (row["spearman"], row["prompt_id"]),
        )
        for index, row in enumerate(ordered):
            row["agreement_quintile"] = min(
                5, index * 5 // len(ordered) + 1
            )
        for quintile in range(1, 6):
            group = [
                row
                for row in ordered
                if row["agreement_quintile"] == quintile
            ]
            if not group:
                continue
            summaries.append(
                {
                    "selector_metric": "pickscore",
                    "target_metric": target,
                    "agreement_quintile": quintile,
                    "prompt_count": len(group),
                    "mean_spearman": float(
                        np.mean([row["spearman"] for row in group])
                    ),
                    "mean_target_d_128": float(
                        np.mean([row["target_d_128"] for row in group])
                    ),
                }
            )
    return rows, summaries


def _prompt_curve_rows(
    condition: str,
    grouped: Mapping[int, Sequence[Mapping[str, Any]]],
    n_values: Sequence[int],
) -> list[dict[str, Any]]:
    """Compute independent per-metric Best-of-N curves for every prompt.

    Args:
        condition: Display/storage condition label.
        grouped: Complete score rows keyed by prompt ID.
        n_values: Ordered sample budgets.

    Returns:
        Long-form rows spanning prompt, metric, condition, and ``N``.
    """
    output: list[dict[str, Any]] = []
    for prompt_id, rows in grouped.items():
        metadata = rows[0]
        for metric in REWARD_METRICS:
            rewards = [float(row[metric]) for row in rows]
            values = {
                n: finite_best_of_n_u_statistic(rewards, n) for n in n_values
            }
            if abs(values[1] - sum(rewards) / len(rewards)) > 1e-12:
                raise AssertionError("Best@1 must equal the sample mean")
            if len(rewards) in values and abs(
                values[len(rewards)] - max(rewards)
            ) > 1e-12:
                raise AssertionError("Best@G must equal the sample maximum")
            for n in n_values:
                output.append(
                    {
                        "condition": condition,
                        "prompt_id": prompt_id,
                        "benchmark_id": metadata["benchmark_id"],
                        "category": metadata["category"],
                        "challenge": metadata["challenge"],
                        "reward_metric": metric,
                        "n": n,
                        "best_at_n": values[n],
                    }
                )
    return output


def _analysis_groups(frame: Any) -> list[tuple[str, str, Any]]:
    """Enumerate overall, category, and challenge prompt groups.

    Args:
        frame: Long-form per-prompt pandas DataFrame.

    Returns:
        Ordered ``(group_type, group, filtered_frame)`` tuples.
    """
    groups = [("overall", "all", frame)]
    groups.extend(
        ("category", str(name), group)
        for name, group in frame.groupby("category", sort=True)
    )
    groups.extend(
        ("challenge", str(name), group)
        for name, group in frame.groupby("challenge", sort=True)
    )
    return groups


def _add_endpoint_normalized_gain(metrics: Any) -> Any:
    """Add gain normalized by each curve's value at its maximum sample budget.

    Args:
        metrics: Aggregate scaling DataFrame containing condition, reward,
            analysis-group, sample-budget, and raw-gain columns.

    Returns:
        A copied DataFrame with ``endpoint_normalized_gain``. Curves with zero
        gain at their maximum N receive zero normalized gain at every budget.
    """
    output = metrics.copy()
    group_columns = [
        "condition",
        "reward_metric",
        "group_type",
        "group",
    ]
    ordered = output.sort_values([*group_columns, "n"])
    endpoint_gain = ordered.groupby(group_columns)["raw_gain"].transform("last")
    ordered["endpoint_normalized_gain"] = ordered["raw_gain"].where(
        endpoint_gain == 0.0,
        ordered["raw_gain"] / endpoint_gain,
    )
    return ordered.sort_index()


def _aggregate_curves(prompt_frame: Any) -> Any:
    """Aggregate Best@N and scaling gains for every group and metric.

    Args:
        prompt_frame: Long-form per-prompt Best-of-N DataFrame.

    Returns:
        Aggregate DataFrame with ``best_at_n``, ``best_at_1``, ``raw_gain``,
        and ``endpoint_normalized_gain``. The normalized gain divides each
        curve's raw gain by its gain at the largest analyzed sample budget.
    """
    import pandas as pd

    outputs = []
    for group_type, group, frame in _analysis_groups(prompt_frame):
        aggregate = (
            frame.groupby(
                ["condition", "reward_metric", "n"], as_index=False
            )["best_at_n"]
            .mean()
            .sort_values(["reward_metric", "condition", "n"])
        )
        aggregate["group_type"] = group_type
        aggregate["group"] = group
        aggregate["best_at_1"] = aggregate.groupby(
            ["condition", "reward_metric"]
        )["best_at_n"].transform("first")
        aggregate["raw_gain"] = (
            aggregate["best_at_n"] - aggregate["best_at_1"]
        )
        outputs.append(aggregate)
    return _add_endpoint_normalized_gain(
        pd.concat(outputs, ignore_index=True)
    )


def _bootstrap_differences(
    prompt_frame: Any,
    base_condition: str,
    candidate_condition: str,
    replicates: int,
    seed: int,
) -> Any:
    """Compute paired prompt-bootstrap CIs for Best@N and raw-gain differences.

    Args:
        prompt_frame: Long-form paired per-prompt curves.
        base_condition: Baseline condition label.
        candidate_condition: Candidate condition label.
        replicates: Positive number of bootstrap prompt resamples.
        seed: Deterministic NumPy seed.

    Returns:
        Candidate-minus-base estimates and percentile 95% intervals.

    Raises:
        ValueError: If ``replicates`` is not positive.
    """
    import numpy as np
    import pandas as pd

    if replicates <= 0:
        raise ValueError("bootstrap_replicates must be positive")
    output = []
    for group_index, (group_type, group, frame) in enumerate(
        _analysis_groups(prompt_frame)
    ):
        prompt_ids = sorted(frame["prompt_id"].unique())
        n_values = sorted(frame["n"].unique())
        rng = np.random.default_rng(seed + group_index)
        draws = rng.integers(
            0, len(prompt_ids), size=(replicates, len(prompt_ids))
        )
        bootstrap_weights = np.zeros(
            (replicates, len(prompt_ids)), dtype=np.float64
        )
        np.add.at(
            bootstrap_weights,
            (
                np.repeat(np.arange(replicates), len(prompt_ids)),
                draws.reshape(-1),
            ),
            1.0 / len(prompt_ids),
        )
        for metric in REWARD_METRICS:
            metric_frame = frame[frame["reward_metric"] == metric]
            condition_matrices = {}
            for condition in (base_condition, candidate_condition):
                matrix = (
                    metric_frame[metric_frame["condition"] == condition]
                    .pivot(index="prompt_id", columns="n", values="best_at_n")
                    .loc[prompt_ids, n_values]
                    .to_numpy()
                )
                condition_matrices[condition] = matrix
            base_matrix = condition_matrices[base_condition]
            candidate_matrix = condition_matrices[candidate_condition]
            boot_base = bootstrap_weights @ base_matrix
            boot_candidate = bootstrap_weights @ candidate_matrix
            base_means = base_matrix.mean(axis=0)
            candidate_means = candidate_matrix.mean(axis=0)
            base_one = base_means[0]
            candidate_one = candidate_means[0]
            boot_base_one = boot_base[:, 0]
            boot_candidate_one = boot_candidate[:, 0]
            for n_index, n in enumerate(n_values):
                base = base_means[n_index]
                candidate = candidate_means[n_index]
                boot_base_n = boot_base[:, n_index]
                boot_candidate_n = boot_candidate[:, n_index]
                comparisons = (
                    (
                        "best_at_n_difference",
                        candidate - base,
                        boot_candidate_n - boot_base_n,
                    ),
                    (
                        "raw_gain_difference",
                        (candidate - candidate_one) - (base - base_one),
                        (boot_candidate_n - boot_candidate_one)
                        - (boot_base_n - boot_base_one),
                    ),
                )
                for comparison, estimate, values in comparisons:
                    output.append(
                        {
                            "group_type": group_type,
                            "group": group,
                            "reward_metric": metric,
                            "n": n,
                            "metric": comparison,
                            "estimate": estimate,
                            "ci_low": np.percentile(values, 2.5),
                            "ci_high": np.percentile(values, 97.5),
                        }
                    )
    return pd.DataFrame(output)


def _style_axis(axis: Any, ticks: Sequence[int]) -> None:
    """Apply shared logarithmic Best-of-N plot styling.

    Args:
        axis: Matplotlib axis modified in place.
        ticks: Available power-of-two sample budgets.

    Returns:
        None.
    """
    axis.set_xscale("log", base=2)
    axis.set_xticks(ticks, labels=[str(value) for value in ticks])
    axis.grid(axis="y", color="#D9DDE3", linewidth=0.8, alpha=0.7)
    axis.tick_params(length=0)


def _save_figure(figure: Any, destination: Path) -> None:
    """Save one plot with stable metadata and close it.

    Args:
        figure: Matplotlib figure to serialize.
        destination: Deterministic PNG output path.

    Returns:
        None.
    """
    import matplotlib.pyplot as plt

    figure.savefig(
        destination,
        dpi=200,
        bbox_inches="tight",
        metadata={"Software": "flow_grpo.parti_prompts_tts"},
    )
    plt.close(figure)


def _plot_endpoint_normalized_gain(
    metrics: Any,
    output_dir: Path,
    conditions: Sequence[str],
) -> None:
    """Write per-reward and combined endpoint-normalized scaling-gain plots.

    Args:
        metrics: Aggregate scaling DataFrame. It may omit
            ``endpoint_normalized_gain`` when loaded from a legacy analysis;
            the column is then derived from ``raw_gain``.
        output_dir: Analysis or materialized-result root receiving ``plots/``.
        conditions: Ordered base and candidate labels displayed in legends.

    Returns:
        None. One PNG per reward and one combined PNG are written under
        ``output_dir/plots``.
    """
    import matplotlib.pyplot as plt

    if "endpoint_normalized_gain" not in metrics.columns:
        metrics = _add_endpoint_normalized_gain(metrics)
    plots = output_dir / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    colors = {conditions[0]: "#35618F", conditions[1]: "#D67532"}
    ticks = [
        n
        for n in (1, 2, 4, 8, 16, 32, 64, 128)
        if n in set(int(value) for value in metrics["n"])
    ]
    overall = metrics[
        (metrics["group_type"] == "overall") & (metrics["group"] == "all")
    ]
    endpoint_n = int(overall["n"].max())

    for metric in REWARD_METRICS:
        figure, axis = plt.subplots(figsize=(7.2, 4.8))
        for condition in conditions:
            frame = overall[
                (overall["reward_metric"] == metric)
                & (overall["condition"] == condition)
            ].sort_values("n")
            axis.plot(
                frame["n"],
                frame["endpoint_normalized_gain"],
                color=colors[condition],
                linewidth=2.2,
                label=condition,
            )
        axis.set_title(
            f"{metric} endpoint-normalized scaling gain",
            loc="left",
        )
        axis.set_xlabel("Number of samples (N)")
        axis.set_ylabel(f"Fraction of N={endpoint_n} gain")
        axis.legend()
        _style_axis(axis, ticks)
        figure.tight_layout()
        _save_figure(
            figure,
            plots / PLOT_FILENAMES[metric]["endpoint_normalized_gain"],
        )

    figure, axes = plt.subplots(1, 3, figsize=(15, 4.4), squeeze=False)
    for axis, metric in zip(axes.flat, REWARD_METRICS):
        for condition in conditions:
            frame = overall[
                (overall["reward_metric"] == metric)
                & (overall["condition"] == condition)
            ].sort_values("n")
            axis.plot(
                frame["n"],
                frame["endpoint_normalized_gain"],
                color=colors[condition],
                linewidth=2.1,
                label=condition,
            )
        axis.set_title(metric)
        axis.set_xlabel("N")
        axis.set_ylabel(f"Fraction of N={endpoint_n} gain")
        _style_axis(axis, ticks)
    axes.flat[0].legend()
    figure.tight_layout()
    _save_figure(figure, plots / "endpoint_normalized_scaling_gain.png")


def _plot_analysis(
    metrics: Any,
    differences: Any,
    output_dir: Path,
    conditions: Sequence[str],
    primary_metric: str,
) -> None:
    """Write overall, metric, category, and challenge scaling plots.

    Args:
        metrics: Aggregate scaling metrics DataFrame.
        differences: Paired-bootstrap differences DataFrame.
        output_dir: Analysis root.
        conditions: Base then candidate labels.
        primary_metric: Metric used for detailed stratified plots.

    Returns:
        None. PNGs are written beneath ``output_dir/plots`` using the names in
        ``PLOT_FILENAMES`` plus stable combined and stratified plot names.
    """
    import matplotlib.pyplot as plt

    plots = output_dir / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    colors = {conditions[0]: "#35618F", conditions[1]: "#D67532"}
    ticks = [
        n
        for n in (1, 2, 4, 8, 16, 32, 64, 128)
        if n in set(int(value) for value in metrics["n"])
    ]
    overall = metrics[
        (metrics["group_type"] == "overall") & (metrics["group"] == "all")
    ]
    for metric in REWARD_METRICS:
        metric_frame = overall[overall["reward_metric"] == metric]
        metric_difference = differences[
            (differences["group_type"] == "overall")
            & (differences["group"] == "all")
            & (differences["reward_metric"] == metric)
            & (differences["metric"] == "best_at_n_difference")
        ].sort_values("n")

        figure, axis = plt.subplots(figsize=(7.2, 4.8))
        for condition in conditions:
            frame = metric_frame[
                metric_frame["condition"] == condition
            ].sort_values("n")
            axis.plot(
                frame["n"],
                frame["best_at_n"],
                color=colors[condition],
                linewidth=2.2,
                label=condition,
            )
        axis.set_title(f"{metric} Best-of-N", loc="left")
        axis.set_xlabel("Number of samples (N)")
        axis.set_ylabel("Mean Best@N")
        axis.legend()
        _style_axis(axis, ticks)
        figure.tight_layout()
        _save_figure(
            figure, plots / PLOT_FILENAMES[metric]["best_at_n"]
        )

        figure, axis = plt.subplots(figsize=(7.2, 4.8))
        for condition in conditions:
            frame = metric_frame[
                metric_frame["condition"] == condition
            ].sort_values("n")
            axis.plot(
                frame["n"],
                frame["raw_gain"],
                color=colors[condition],
                linewidth=2.2,
                label=condition,
            )
        axis.set_title(f"{metric} raw scaling gain", loc="left")
        axis.set_xlabel("Number of samples (N)")
        axis.set_ylabel("Best@N − Best@1")
        axis.legend()
        _style_axis(axis, ticks)
        figure.tight_layout()
        _save_figure(figure, plots / PLOT_FILENAMES[metric]["raw_gain"])

        figure, axis = plt.subplots(figsize=(7.2, 4.8))
        axis.fill_between(
            metric_difference["n"].to_numpy(),
            metric_difference["ci_low"].to_numpy(),
            metric_difference["ci_high"].to_numpy(),
            color="#6B5B95",
            alpha=0.18,
        )
        axis.plot(
            metric_difference["n"],
            metric_difference["estimate"],
            color="#6B5B95",
            linewidth=2.2,
        )
        axis.axhline(0, color="#5D636D", linestyle="--", linewidth=1)
        axis.set_title(f"{metric} paired candidate − base gap", loc="left")
        axis.set_xlabel("Number of samples (N)")
        axis.set_ylabel("Candidate − base Best@N")
        _style_axis(axis, ticks)
        figure.tight_layout()
        _save_figure(
            figure, plots / PLOT_FILENAMES[metric]["paired_gap"]
        )

    figure, axes = plt.subplots(1, 3, figsize=(15, 4.4), squeeze=False)
    for axis, metric in zip(axes.flat, REWARD_METRICS):
        for condition in conditions:
            frame = overall[
                (overall["reward_metric"] == metric)
                & (overall["condition"] == condition)
            ].sort_values("n")
            axis.plot(
                frame["n"],
                frame["best_at_n"],
                color=colors[condition],
                linewidth=2.1,
                label=condition,
            )
        axis.set_title(metric)
        axis.set_xlabel("N")
        axis.set_ylabel("Mean Best@N")
        _style_axis(axis, ticks)
    axes.flat[0].legend()
    figure.tight_layout()
    _save_figure(figure, plots / "best_at_n_by_metric.png")

    primary = overall[overall["reward_metric"] == primary_metric]
    difference = differences[
        (differences["group_type"] == "overall")
        & (differences["group"] == "all")
        & (differences["reward_metric"] == primary_metric)
        & (differences["metric"] == "best_at_n_difference")
    ].sort_values("n")
    figure, (axis, delta_axis) = plt.subplots(
        2, 1, figsize=(7.4, 6.8), sharex=True,
        gridspec_kw={"height_ratios": [2.4, 1.0]},
    )
    for condition in conditions:
        frame = primary[primary["condition"] == condition].sort_values("n")
        axis.plot(
            frame["n"], frame["best_at_n"], color=colors[condition],
            linewidth=2.2, label=condition,
        )
    axis.set_title(f"Parti Prompts {primary_metric} Best-of-N", loc="left")
    axis.set_ylabel("Mean Best@N")
    axis.legend()
    _style_axis(axis, ticks)
    delta_axis.fill_between(
        difference["n"].to_numpy(),
        difference["ci_low"].to_numpy(),
        difference["ci_high"].to_numpy(),
        color="#6B5B95", alpha=0.18,
    )
    delta_axis.plot(
        difference["n"], difference["estimate"], color="#6B5B95", linewidth=2.0
    )
    delta_axis.axhline(0, color="#5D636D", linestyle="--", linewidth=1)
    delta_axis.set_xlabel("N")
    delta_axis.set_ylabel("Candidate − base")
    _style_axis(delta_axis, ticks)
    figure.tight_layout()
    _save_figure(figure, plots / "best_at_n.png")

    figure, axes = plt.subplots(1, 3, figsize=(15, 4.4), squeeze=False)
    for axis, metric in zip(axes.flat, REWARD_METRICS):
        for condition in conditions:
            frame = overall[
                (overall["reward_metric"] == metric)
                & (overall["condition"] == condition)
            ].sort_values("n")
            axis.plot(
                frame["n"], frame["raw_gain"], color=colors[condition],
                linewidth=2.1, label=condition,
            )
        axis.set_title(metric)
        axis.set_xlabel("N")
        axis.set_ylabel("Best@N − Best@1")
        _style_axis(axis, ticks)
    axes.flat[0].legend()
    figure.tight_layout()
    _save_figure(figure, plots / "scaling_gain.png")

    _plot_endpoint_normalized_gain(metrics, output_dir, conditions)

    for group_type in ("category", "challenge"):
        names = sorted(
            metrics.loc[metrics["group_type"] == group_type, "group"].unique()
        )
        columns = min(4, max(1, len(names)))
        rows = math.ceil(len(names) / columns)
        figure, axes = plt.subplots(
            rows, columns, figsize=(4.3 * columns, 3.4 * rows), squeeze=False
        )
        for axis, name in zip(axes.flat, names):
            group_frame = metrics[
                (metrics["group_type"] == group_type)
                & (metrics["group"] == name)
                & (metrics["reward_metric"] == primary_metric)
            ]
            for condition in conditions:
                frame = group_frame[
                    group_frame["condition"] == condition
                ].sort_values("n")
                axis.plot(
                    frame["n"], frame["best_at_n"], color=colors[condition],
                    linewidth=1.9, label=condition,
                )
            axis.set_title(name, loc="left")
            axis.set_xlabel("N")
            axis.set_ylabel("Mean Best@N")
            _style_axis(axis, ticks)
        for axis in axes.flat[len(names):]:
            axis.set_visible(False)
        handles, labels = axes.flat[0].get_legend_handles_labels()
        figure.legend(handles, labels, loc="upper center", ncol=2)
        figure.tight_layout(rect=(0, 0, 1, 0.96))
        _save_figure(
            figure,
            plots / f"best_at_n_by_{group_type}.png",
        )


def run_analyze(args: argparse.Namespace) -> None:
    """Analyze paired base/candidate Parti Prompts Best-of-N curves.

    Args:
        args: ``analyze`` CLI arguments.

    Returns:
        None. Per-prompt curves, aggregates, paired CIs, plots, summary, logs,
        and an analysis manifest are written beneath ``output_dir``.
    """
    import matplotlib.pyplot as plt
    import pandas as pd

    if not 1 <= args.samples_per_prompt <= MAX_SAMPLES_PER_PROMPT:
        raise ValueError(
            f"samples_per_prompt must be in [1, {MAX_SAMPLES_PER_PROMPT}]"
        )
    n_values = [n for n in N_VALUES if n <= args.samples_per_prompt]
    base_source, base_grouped = _load_complete_scores(
        args.base_scores, args.samples_per_prompt
    )
    candidate_source, candidate_grouped = _load_complete_scores(
        args.candidate_scores, args.samples_per_prompt
    )
    if set(base_grouped) != set(candidate_grouped):
        raise ValueError("Base and candidate prompt IDs do not match")
    base_condition = args.base_condition or base_source
    candidate_condition = args.candidate_condition or candidate_source
    if base_condition == candidate_condition:
        raise ValueError("Base and candidate condition labels must differ")
    metadata_fields = (
        "benchmark_id", "prompt", "category", "challenge", "note"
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

    prompt_frame = pd.DataFrame(
        _prompt_curve_rows(base_condition, base_grouped, n_values)
        + _prompt_curve_rows(candidate_condition, candidate_grouped, n_values)
    )
    metrics = _aggregate_curves(prompt_frame)
    differences = _bootstrap_differences(
        prompt_frame,
        base_condition,
        candidate_condition,
        args.bootstrap_replicates,
        args.bootstrap_seed,
    )
    distribution_analysis = analyze_paired_distributions(
        base_grouped,
        candidate_grouped,
        REWARD_METRICS,
        _parti_analysis_reward,
        n_values,
        args.bootstrap_replicates,
        args.bootstrap_seed,
    )
    selection_per_prompt, selection_transfer = selection_transfer_analysis(
        base_grouped,
        candidate_grouped,
        base_condition,
        candidate_condition,
        "pickscore",
        REWARD_METRICS,
        _parti_analysis_reward,
        n_values,
        args.bootstrap_replicates,
        args.bootstrap_seed,
    )
    agreement_rows, agreement_bins = _parti_reward_agreement_rows(
        base_grouped,
        candidate_grouped,
        base_condition,
        candidate_condition,
    )
    agreement = pd.DataFrame(agreement_rows)
    agreement_summary = pd.DataFrame(agreement_bins)
    output_dir = Path(args.output_dir)
    metrics_dir = output_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    prompt_frame.to_csv(metrics_dir / "per_prompt_best_at_n.csv", index=False)
    metrics.to_csv(metrics_dir / "scaling_metrics.csv", index=False)
    differences.to_csv(metrics_dir / "paired_bootstrap_ci.csv", index=False)
    distribution_artifacts = write_distribution_analysis(
        distribution_analysis,
        output_dir,
    )
    selection_per_prompt.to_csv(
        metrics_dir / "per_prompt_selection_transfer.csv",
        index=False,
    )
    selection_transfer.to_csv(
        metrics_dir / "selection_transfer.csv",
        index=False,
    )
    agreement.to_csv(
        metrics_dir / "preference_reward_agreement.csv",
        index=False,
    )
    agreement_summary.to_csv(
        metrics_dir / "preference_reward_agreement_bins.csv",
        index=False,
    )
    figure, axis = plt.subplots(figsize=(8.5, 5.2))
    for target_metric, frame in selection_transfer.groupby(
        "target_metric", sort=False
    ):
        ordered = frame.sort_values("n")
        axis.plot(
            ordered["n"],
            ordered["candidate_selected_reward"],
            linewidth=2.0,
            label=target_metric,
        )
    axis.set_xscale("log", base=2)
    axis.set_xlabel("Number of samples selected by PickScore (N)")
    axis.set_ylabel("Reward of PickScore-selected image")
    axis.set_title("Parti test-time selection transfer", loc="left")
    axis.grid(axis="y", color="#D9DDE3", linewidth=0.8, alpha=0.7)
    axis.legend()
    figure.tight_layout()
    _save_figure(figure, output_dir / "plots" / "selection_transfer.png")
    _plot_analysis(
        metrics,
        differences,
        output_dir,
        (base_condition, candidate_condition),
        args.primary_metric,
    )
    plot_files = [
        "plots/best_at_n_by_metric.png",
        "plots/best_at_n.png",
        "plots/scaling_gain.png",
        "plots/endpoint_normalized_scaling_gain.png",
        "plots/best_at_n_by_category.png",
        "plots/best_at_n_by_challenge.png",
        "plots/selection_transfer.png",
        *[
            artifact
            for artifact in distribution_artifacts
            if artifact.startswith("plots/")
        ],
        *[
            f"plots/{PLOT_FILENAMES[metric][plot_kind]}"
            for metric in REWARD_METRICS
            for plot_kind in (
                "best_at_n",
                "raw_gain",
                "endpoint_normalized_gain",
                "paired_gap",
            )
        ],
    ]
    atomic_write_json(
        output_dir / "analysis_manifest.json",
        {
            "configuration": {
                "base_scores_sha256": sha256_file(args.base_scores),
                "candidate_scores_sha256": sha256_file(args.candidate_scores),
                "base_source_condition": base_source,
                "candidate_source_condition": candidate_source,
                "base_condition": base_condition,
                "candidate_condition": candidate_condition,
                "samples_per_prompt": args.samples_per_prompt,
                "n_values": n_values,
                "reward_metrics": list(REWARD_METRICS),
                "primary_metric": args.primary_metric,
                "gain": "raw_best_at_n_minus_best_at_1",
                "endpoint_normalized_gain": (
                    "raw_gain_divided_by_gain_at_maximum_n"
                ),
                "bootstrap_replicates": args.bootstrap_replicates,
                "bootstrap_seed": args.bootstrap_seed,
            },
            "artifacts": {
                "metrics": [
                    "metrics/per_prompt_best_at_n.csv",
                    "metrics/scaling_metrics.csv",
                    "metrics/paired_bootstrap_ci.csv",
                *[
                    artifact
                    for artifact in distribution_artifacts
                    if artifact.startswith("metrics/")
                ],
                "metrics/per_prompt_selection_transfer.csv",
                "metrics/selection_transfer.csv",
                "metrics/preference_reward_agreement.csv",
                "metrics/preference_reward_agreement_bins.csv",
                ],
                "plots": plot_files,
                "summary": "summary.md",
            },
            "plot_filenames_by_reward": PLOT_FILENAMES,
            "source_git_commit": _git_commit(
                Path(__file__).resolve().parents[2]
            ),
            "command": sys.argv,
        },
    )

    endpoints = metrics[
        (metrics["group_type"] == "overall")
        & (metrics["group"] == "all")
        & (metrics["n"].isin({1, args.samples_per_prompt}))
    ].sort_values(["reward_metric", "condition", "n"])
    lines = [
        "# Parti Prompts Test-Time Scaling Summary",
        "",
        f"- Base condition: `{base_condition}`",
        f"- Candidate condition: `{candidate_condition}`",
        f"- Prompts: {len(base_grouped)}",
        f"- Samples per prompt: {args.samples_per_prompt}",
        f"- Best-of-N budgets: 1 through {args.samples_per_prompt}",
        f"- Paired bootstrap replicates: {args.bootstrap_replicates}",
        "",
        "## Overall endpoints",
        "",
        "| metric | condition | N | mean Best@N | raw gain |",
        "|---|---|---:|---:|---:|",
    ]
    lines.extend(
        "| {reward_metric} | {condition} | {n} | {best_at_n:.6f} | "
        "{raw_gain:.6f} |".format(**row)
        for row in endpoints.to_dict(orient="records")
    )
    lines.extend(
        [
            "",
            "Each reward is ranked and analyzed independently. Gains are raw "
            "Best@N minus Best@1. Endpoint-normalized gain divides each "
            "condition and metric by its own gain at the maximum N; no "
            "unit-headroom normalization is applied.",
            "",
            "Candidate-minus-base paired prompt-bootstrap intervals are in "
            "`metrics/paired_bootstrap_ci.csv`.",
            "",
            "Distributional shifts and rank-band contributions are reported "
            "with prompt-paired intervals. `selection_transfer.csv` evaluates "
            "PickScore-selected images under all three rewards, and "
            "`preference_reward_agreement.csv` relates evaluator agreement to "
            "independent-reward D_128.",
        ]
    )
    (output_dir / "summary.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    append_run_log(
        output_dir / "run.log",
        f"analysis completed: prompts={len(base_grouped)}, "
        f"samples_per_prompt={args.samples_per_prompt}",
    )


def _add_benchmark_arguments(parser: argparse.ArgumentParser) -> None:
    """Add shared benchmark path and smoke-prefix arguments.

    Args:
        parser: Generation or evaluation subparser modified in place.

    Returns:
        None.
    """
    parser.add_argument("--benchmark-data", default=DEFAULT_BENCHMARK)
    parser.add_argument("--prompt-limit", type=int)


def build_parser() -> argparse.ArgumentParser:
    """Build the generate/evaluate/analyze Parti Prompts CLI.

    Returns:
        Configured argument parser with three required subcommands.
    """
    parser = argparse.ArgumentParser(
        description="Parti Prompts SD3.5-M test-time-scaling experiment"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate = subparsers.add_parser(
        "generate", help="Generate base or PEFT-LoRA SD3.5-M images"
    )
    generate.add_argument("--condition", required=True)
    generate.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    generate.add_argument("--base-revision")
    generate.add_argument("--adapter")
    generate.add_argument("--adapter-revision")
    generate.add_argument("--output-dir", required=True)
    generate.add_argument("--samples-per-prompt", type=int, default=128)
    generate.add_argument("--batch-size", type=int, default=1)
    generate.add_argument("--guidance-scale", type=float, default=4.5)
    generate.add_argument("--seed", type=int, default=12345)
    _add_benchmark_arguments(generate)
    generate.set_defaults(function=run_generate)

    evaluate = subparsers.add_parser(
        "evaluate", help="Score every image with all three local rewards"
    )
    evaluate.add_argument("--generation-dir", required=True)
    evaluate.add_argument("--output-dir", required=True)
    evaluate.add_argument("--batch-size", type=int, default=8)
    evaluate.add_argument("--pickscore-processor", required=True)
    evaluate.add_argument("--pickscore-model", required=True)
    evaluate.add_argument("--imagereward-checkpoint", required=True)
    evaluate.add_argument("--imagereward-med-config", required=True)
    evaluate.add_argument("--imagereward-bert-tokenizer", required=True)
    evaluate.add_argument("--hpsv2-checkpoint", required=True)
    _add_benchmark_arguments(evaluate)
    evaluate.set_defaults(function=run_evaluate)

    analyze = subparsers.add_parser(
        "analyze", help="Compute paired per-reward Best-of-N metrics"
    )
    analyze.add_argument("--base-scores", required=True)
    analyze.add_argument("--candidate-scores", required=True)
    analyze.add_argument("--base-condition")
    analyze.add_argument("--candidate-condition")
    analyze.add_argument("--output-dir", required=True)
    analyze.add_argument("--samples-per-prompt", type=int, default=128)
    analyze.add_argument(
        "--primary-metric",
        choices=REWARD_METRICS,
        default="pickscore",
    )
    analyze.add_argument("--bootstrap-replicates", type=int, default=2000)
    analyze.add_argument("--bootstrap-seed", type=int, default=20260908)
    analyze.set_defaults(function=run_analyze)
    return parser


def main() -> None:
    """Parse CLI arguments and execute the selected stage.

    Returns:
        None.
    """
    args = build_parser().parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
