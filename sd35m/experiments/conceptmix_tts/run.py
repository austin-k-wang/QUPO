#!/usr/bin/env python3
"""Generate, Qwen-score, and analyze ConceptMix Best-of-N scaling."""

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

try:
    from .utils import (
        CONCEPTMIX_K_VALUES,
        MAX_SAMPLES_PER_PROMPT,
        N_VALUES,
        append_run_log,
        atomic_write_json,
        atomic_write_jsonl,
        batches_for_rank,
        best_of_n_u_statistic,
        build_jobs,
        conceptmix_benchmark_sha256,
        derive_sample_seed,
        fixed_batches,
        geometric_mean,
        image_path,
        is_valid_png,
        load_conceptmix_prompts,
        merge_rank_shards,
        rank_shard_path,
        read_jsonl,
        sha256_file,
        sidecar_path,
    )
except ImportError:
    from utils import (  # type: ignore[no-redef]
        CONCEPTMIX_K_VALUES,
        MAX_SAMPLES_PER_PROMPT,
        N_VALUES,
        append_run_log,
        atomic_write_json,
        atomic_write_jsonl,
        batches_for_rank,
        best_of_n_u_statistic,
        build_jobs,
        conceptmix_benchmark_sha256,
        derive_sample_seed,
        fixed_batches,
        geometric_mean,
        image_path,
        is_valid_png,
        load_conceptmix_prompts,
        merge_rank_shards,
        rank_shard_path,
        read_jsonl,
        sha256_file,
        sidecar_path,
    )


DEFAULT_BASE_MODEL = "stabilityai/stable-diffusion-3.5-medium"
DEFAULT_QWEN_MODEL = "Qwen/Qwen3-VL-8B-Instruct"
DEFAULT_BENCHMARK_DIR = "third_party/ConceptMix/sentence_collection"
REWARD_METRICS = (
    "soft_concept_gm",
    "soft_concept_fraction",
    "hard_concept_fraction",
    "hard_full_mark",
)
ANSWER_VARIANTS = {
    "yes": ("Yes", "yes", " Yes", " yes"),
    "no": ("No", "no", " No", " no"),
}
GENERATION_SHARD_CHECKPOINT_RECORDS = 256
EVALUATION_SHARD_CHECKPOINT_RECORDS = 32
RANK_SHARD_LAYOUT = "rank_sharded_jsonl_v1"
RUNTIME_ENVIRONMENT_ISOLATION = "exact_prefix_python_module_v1"


def _distributed_timeout() -> timedelta:
    """Return the configurable process-group timeout for distributed stages.

    The timeout uses ``TTS_DISTRIBUTED_TIMEOUT_SECONDS`` and defaults to two
    hours, accommodating model startup and distributed worker stragglers.

    Returns:
        Positive process-group timeout.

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
    """Return a repository's current Git commit for provenance.

    Args:
        repo_root: Git working tree.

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
    """Resolve Hub model provenance while preserving local checkpoint paths.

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
    """Collect generation package and accelerator metadata.

    Returns:
        JSON-serializable Python, package, CUDA, and GPU versions.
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


def _evaluation_runtime_metadata() -> dict[str, Any]:
    """Collect Qwen evaluation package and accelerator metadata.

    Returns:
        JSON-serializable Python, Transformers, PyTorch, CUDA, and GPU versions.
    """
    import accelerate
    import torch
    import transformers

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "accelerate": accelerate.__version__,
        "cuda": torch.version.cuda,
        "gpu": (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        ),
    }


def _local_adapter_metadata(adapter: str | None) -> dict[str, Any] | None:
    """Record immutable metadata for a locally staged PEFT adapter.

    Args:
        adapter: Local adapter directory, Hub repository ID, or ``None``.

    Returns:
        Absolute path and SHA-256 digests for local adapter files, or ``None``
        for Hub IDs and the base condition.

    Raises:
        ValueError: If a local adapter is missing required PEFT files.
    """
    if not adapter:
        return None
    adapter_path = Path(adapter).expanduser()
    if not adapter_path.exists():
        return None
    config_path = adapter_path / "adapter_config.json"
    weights_path = adapter_path / "adapter_model.safetensors"
    missing = [
        str(path) for path in (config_path, weights_path) if not path.is_file()
    ]
    if missing:
        raise ValueError(
            "Local adapter is incomplete; missing: " + ", ".join(missing)
        )
    return {
        "path": str(adapter_path.resolve()),
        "adapter_config_sha256": sha256_file(config_path),
        "adapter_model_sha256": sha256_file(weights_path),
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
        None. Compatible changes retain prior configurations in
        ``configuration_history``.

    Raises:
        ValueError: If an existing output has incompatible semantics.
    """
    if path.exists():
        with path.open("r", encoding="utf-8") as handle:
            existing = json.load(handle)
        old_configuration = existing.get("configuration", {})
        new_configuration = manifest.get("configuration", {})
        if old_configuration == new_configuration:
            return
        changed = {
            key
            for key in set(old_configuration) | set(new_configuration)
            if old_configuration.get(key) != new_configuration.get(key)
        }
        allowed = set(replaceable_configuration_keys)
        extension_is_valid = True
        if extension_key is not None:
            allowed.add(extension_key)
            if extension_key in changed:
                old_value = old_configuration.get(extension_key)
                new_value = new_configuration.get(extension_key)
                extension_is_valid = (
                    isinstance(old_value, int)
                    and isinstance(new_value, int)
                    and new_value > old_value
                )
        if changed.issubset(allowed) and extension_is_valid:
            updated = dict(manifest)
            updated["configuration_history"] = [
                *existing.get("configuration_history", []),
                old_configuration,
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
    """Build one generated-image manifest record.

    Args:
        args: Parsed generation arguments.
        benchmark: Validated ConceptMix prompt record.
        sample_idx: Sample index within the prompt.
        seed: Deterministic per-image seed.
        destination: Generated PNG path.

    Returns:
        JSON-serializable generation metadata.
    """
    return {
        "model_condition": args.condition,
        "prompt_id": int(benchmark["prompt_id"]),
        "benchmark_id": benchmark["benchmark_id"],
        "source_index": int(benchmark["source_index"]),
        "difficulty_k": int(benchmark["difficulty_k"]),
        "sample_idx": sample_idx,
        "prompt": benchmark["prompt"],
        "question_count": int(benchmark["question_count"]),
        "seed": seed,
        "image_path": str(destination.resolve()),
        "height": 512,
        "width": 512,
        "num_inference_steps": 40,
        "guidance_scale": args.guidance_scale,
        "negative_prompt": "",
    }


def run_generate(args: argparse.Namespace) -> None:
    """Generate deterministic SD3.5-M samples for ConceptMix prompts.

    Args:
        args: ``generate`` arguments. The base condition omits ``adapter`` and
            each candidate condition requires a PEFT LoRA adapter.

    Returns:
        None. Images, resumable per-rank manifest shards, a consolidated
        manifest, provenance, and a persistent log are written beneath
        ``output_dir``.
    """
    import torch
    from accelerate import Accelerator
    from accelerate.utils import InitProcessGroupKwargs
    from diffusers import StableDiffusion3Pipeline
    from peft import PeftModel
    from tqdm.auto import tqdm

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.condition):
        raise ValueError(
            "condition must be a filesystem-safe label beginning with a letter "
            "or number"
        )
    if args.condition == "base" and args.adapter:
        raise ValueError("The base condition must not load an adapter")
    if args.condition != "base" and not args.adapter:
        raise ValueError(f"The {args.condition} condition requires --adapter")
    if not math.isfinite(args.guidance_scale) or args.guidance_scale < 0:
        raise ValueError(
            "guidance_scale must be a finite non-negative number, "
            f"got {args.guidance_scale}"
        )
    accelerator = Accelerator(
        kwargs_handlers=[InitProcessGroupKwargs(timeout=_distributed_timeout())]
    )
    output_dir = Path(args.output_dir)
    prompts = load_conceptmix_prompts(
        args.benchmark_dir, args.k_values, args.prompts_per_k
    )
    prompt_by_id = {int(prompt["prompt_id"]): prompt for prompt in prompts}
    jobs = build_jobs(prompts, args.samples_per_prompt)
    local_batches = batches_for_rank(
        fixed_batches(jobs, args.batch_size),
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
        "benchmark_sha256": conceptmix_benchmark_sha256(
            args.benchmark_dir, args.k_values
        ),
        "k_values": sorted(set(args.k_values)),
        "prompts_per_k": args.prompts_per_k,
        "samples_per_prompt": args.samples_per_prompt,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "height": 512,
        "width": 512,
        "num_inference_steps": 40,
        "guidance_scale": args.guidance_scale,
        "negative_prompt": "",
        "dtype": "float16",
        "record_storage_layout": RANK_SHARD_LAYOUT,
        "runtime_environment_isolation": RUNTIME_ENVIRONMENT_ISOLATION,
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
            "conceptmix_git_commit": _git_commit(
                Path(args.benchmark_dir).resolve().parent
            ),
            "runtime": _generation_runtime_metadata(),
            "world_size_used": accelerator.num_processes,
            "command": sys.argv,
        }
        _write_or_validate_manifest(
            output_dir / "run_manifest.json",
            manifest,
            extension_key="samples_per_prompt",
            replaceable_configuration_keys=(
                "record_storage_layout",
                "runtime_environment_isolation",
            ),
        )
        append_run_log(
            output_dir / "run.log",
            f"generation started: condition={args.condition}, "
            f"world_size={accelerator.num_processes}, jobs={len(jobs)}",
        )
    accelerator.wait_for_everyone()

    local_shard = rank_shard_path(
        output_dir,
        total_jobs=len(jobs),
        world_size=accelerator.num_processes,
        rank=accelerator.process_index,
    )
    local_records: list[dict[str, Any]] = []
    last_checkpoint_count = 0
    pipeline: Any | None = None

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
        valid_before_generation = [
            is_valid_png(path) for path in destinations
        ]
        seeds = [
            derive_sample_seed(args.seed, job["prompt_id"], job["sample_idx"])
            for job in batch
        ]
        if not all(valid_before_generation):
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
                        pipeline.transformer,
                        args.adapter,
                        **adapter_kwargs,
                    )
                    pipeline.transformer = (
                        pipeline.transformer.merge_and_unload()
                    )
                pipeline = pipeline.to(accelerator.device)
                pipeline.set_progress_bar_config(disable=True)
            generators = [
                torch.Generator(device=accelerator.device).manual_seed(seed)
                for seed in seeds
            ]
            with torch.inference_mode():
                result = pipeline(
                    prompt=[
                        prompt_by_id[job["prompt_id"]]["prompt"]
                        for job in batch
                    ],
                    negative_prompt=[""] * len(batch),
                    height=512,
                    width=512,
                    num_inference_steps=40,
                    guidance_scale=args.guidance_scale,
                    generator=generators,
                )
            for generated_image, destination, was_valid in zip(
                result.images, destinations, valid_before_generation
            ):
                if not was_valid:
                    _save_png_atomic(generated_image, destination)
                    if not is_valid_png(destination):
                        raise RuntimeError(
                            f"Generated image failed PNG validation: "
                            f"{destination}"
                        )

        for job, destination, seed in zip(batch, destinations, seeds):
            local_records.append(
                _generation_record(
                    args,
                    prompt_by_id[job["prompt_id"]],
                    job["sample_idx"],
                    seed,
                    destination,
                )
            )
        if (
            len(local_records) - last_checkpoint_count
            >= GENERATION_SHARD_CHECKPOINT_RECORDS
        ):
            atomic_write_jsonl(local_shard, local_records)
            last_checkpoint_count = len(local_records)

    expected_local_records = sum(len(batch) for batch in local_batches)
    if len(local_records) != expected_local_records:
        raise RuntimeError(
            f"Generation rank {accelerator.process_index} produced "
            f"{len(local_records)}/{expected_local_records} records"
        )
    atomic_write_jsonl(local_shard, local_records)

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        records = merge_rank_shards(
            output_dir,
            expected_jobs=jobs,
            world_size=accelerator.num_processes,
            stage_label="Generation",
        )
        atomic_write_jsonl(output_dir / "manifest.jsonl", records)
        append_run_log(
            output_dir / "run.log",
            f"generation completed: records={len(records)}, "
            f"valid_images={len(records)}, "
            f"rank_shards={accelerator.num_processes}",
        )
    accelerator.wait_for_everyone()
    accelerator.end_training()


def _single_token_variant_ids(
    tokenizer: Any, variants: Sequence[str], answer: str
) -> list[int]:
    """Resolve unique single-token IDs for answer spelling variants.

    Args:
        tokenizer: Qwen tokenizer exposing ``encode``.
        variants: Capitalization and leading-space variants.
        answer: Human-readable answer label used in validation errors.

    Returns:
        Ordered unique token IDs for variants represented by one token.

    Raises:
        ValueError: If no supplied variant is represented by exactly one token.
    """
    token_ids = []
    for variant in variants:
        encoded = tokenizer.encode(variant, add_special_tokens=False)
        if len(encoded) == 1 and int(encoded[0]) not in token_ids:
            token_ids.append(int(encoded[0]))
    if not token_ids:
        raise ValueError(f"Qwen tokenizer has no single-token {answer} variant")
    return token_ids


def _binary_answer_token_ids(processor: Any) -> tuple[list[int], list[int]]:
    """Resolve disjoint Qwen token classes for Yes and No.

    Args:
        processor: Qwen processor exposing a tokenizer.

    Returns:
        Tuple of unique Yes token IDs and unique No token IDs.

    Raises:
        ValueError: If either class is empty or the classes overlap.
    """
    yes_ids = _single_token_variant_ids(
        processor.tokenizer, ANSWER_VARIANTS["yes"], "Yes"
    )
    no_ids = _single_token_variant_ids(
        processor.tokenizer, ANSWER_VARIANTS["no"], "No"
    )
    overlap = set(yes_ids).intersection(no_ids)
    if overlap:
        raise ValueError(f"Yes/No token classes overlap: {sorted(overlap)}")
    return yes_ids, no_ids


def _qwen_concept_probabilities(
    model: Any,
    processor: Any,
    image_file: str,
    questions: Sequence[str],
    question_batch_size: int,
    answer_token_ids: tuple[Sequence[int], Sequence[int]] | None = None,
) -> list[float]:
    """Compute normalized Qwen Yes probabilities for ConceptMix questions.

    Each question is presented independently with the same image and the
    official ConceptMix instruction to respond Yes or No. The first generated
    token logits are restricted to unique Yes/No spelling variants, and
    ``p_yes`` is normalized over those two token classes.

    Args:
        model: Loaded ``Qwen3VLForConditionalGeneration`` on one accelerator.
        processor: Matching Qwen processor.
        image_file: Generated image path.
        questions: Non-empty ConceptMix yes/no questions.
        question_batch_size: Positive number of questions per model call.
        answer_token_ids: Optional precomputed ``(yes_ids, no_ids)`` tuple.

    Returns:
        One finite probability in ``[0, 1]`` per input question, in order.

    Raises:
        ValueError: If inputs are empty, batch size is invalid, or output
            cardinality/probabilities are invalid.
    """
    import torch

    if not questions or any(not question.strip() for question in questions):
        raise ValueError("questions must contain non-empty strings")
    if question_batch_size <= 0:
        raise ValueError("question_batch_size must be positive")
    yes_ids, no_ids = (
        answer_token_ids
        if answer_token_ids is not None
        else _binary_answer_token_ids(processor)
    )
    scores: list[float] = []
    for start in range(0, len(questions), question_batch_size):
        batch = questions[start : start + question_batch_size]
        conversations = [
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image_file},
                        {
                            "type": "text",
                            "text": (
                                f'{question} Respond "Yes" or "No".'
                            ),
                        },
                    ],
                }
            ]
            for question in batch
        ]
        inputs = processor.apply_chat_template(
            conversations,
            tokenize=True,
            add_generation_prompt=True,
            padding=True,
            return_dict=True,
            return_tensors="pt",
        )
        inputs = inputs.to(model.device)
        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=1,
                do_sample=False,
                output_scores=True,
                return_dict_in_generate=True,
            )
        logits = outputs.scores[0].float()
        yes_log_mass = torch.logsumexp(logits[:, list(yes_ids)], dim=-1)
        no_log_mass = torch.logsumexp(logits[:, list(no_ids)], dim=-1)
        probabilities = torch.sigmoid(yes_log_mass - no_log_mass)
        scores.extend(float(value) for value in probabilities.cpu().tolist())
    if len(scores) != len(questions) or any(
        not math.isfinite(score) or not 0.0 <= score <= 1.0
        for score in scores
    ):
        raise ValueError("Qwen returned invalid ConceptMix probabilities")
    return scores


def _concept_metrics(
    probabilities: Sequence[float], hard_threshold: float
) -> dict[str, float]:
    """Aggregate question-level probabilities into ConceptMix image metrics.

    Args:
        probabilities: Non-empty per-question Yes probabilities in ``[0, 1]``.
        hard_threshold: Probability threshold used for binary concept decisions.

    Returns:
        Soft geometric mean, soft arithmetic concept fraction, hard concept
        fraction, and hard all-concepts-correct full-mark score.

    Raises:
        ValueError: If the threshold or probabilities are invalid.
    """
    values = [float(value) for value in probabilities]
    if not 0.0 <= hard_threshold <= 1.0:
        raise ValueError("hard_threshold must be in [0, 1]")
    if not values or any(
        not math.isfinite(value) or not 0.0 <= value <= 1.0
        for value in values
    ):
        raise ValueError("probabilities must be finite values in [0, 1]")
    hard = [value >= hard_threshold for value in values]
    return {
        "soft_concept_gm": geometric_mean(values),
        "soft_concept_fraction": sum(values) / len(values),
        "hard_concept_fraction": sum(hard) / len(hard),
        "hard_full_mark": float(all(hard)),
    }


def _valid_score_record(
    record: Mapping[str, Any],
    prompt_id: int,
    sample_idx: int,
    questions: Sequence[str],
) -> bool:
    """Check whether one Qwen score record is complete and reusable.

    Args:
        record: Candidate score mapping loaded from a shard or legacy sidecar.
        prompt_id: Expected benchmark prompt ID.
        sample_idx: Expected sample index.
        questions: Expected sanitized ConceptMix questions.

    Returns:
        ``True`` only when keys, questions, probabilities, and all reward
        metrics are complete and finite in ``[0, 1]``.
    """
    try:
        probabilities = [float(value) for value in record["question_p_yes"]]
        metrics = [float(record[name]) for name in REWARD_METRICS]
        return (
            int(record["prompt_id"]) == prompt_id
            and int(record["sample_idx"]) == sample_idx
            and record["questions"] == list(questions)
            and len(probabilities) == len(questions)
            and all(
                math.isfinite(value) and 0.0 <= value <= 1.0
                for value in [*probabilities, *metrics]
            )
        )
    except (
        KeyError,
        TypeError,
        ValueError,
    ):
        return False


def _load_valid_score_sidecar(
    path: Path,
    prompt_id: int,
    sample_idx: int,
    questions: Sequence[str],
) -> dict[str, Any] | None:
    """Load one reusable score from the legacy per-image sidecar layout.

    This compatibility path allows runs started by the previous implementation
    to resume without rescoring completed images. New scores are checkpointed
    in rank-level JSONL shards instead of creating additional small files.

    Args:
        path: Candidate legacy score-sidecar path.
        prompt_id: Expected benchmark prompt ID.
        sample_idx: Expected sample index.
        questions: Expected sanitized ConceptMix questions.

    Returns:
        Parsed valid score record, or ``None`` when the file is absent,
        malformed, or incomplete.
    """
    try:
        with path.open("r", encoding="utf-8") as handle:
            record = json.load(handle)
    except (
        FileNotFoundError,
        OSError,
        TypeError,
        ValueError,
        json.JSONDecodeError,
    ):
        return None
    if not isinstance(record, dict) or not _valid_score_record(
        record, prompt_id, sample_idx, questions
    ):
        return None
    return record


def _evaluation_generation_configuration(
    generation_provenance: Mapping[str, Any],
) -> dict[str, Any]:
    """Return generation semantics used to validate a resumable evaluation.

    Sample count is represented by the generation manifest itself and may grow
    during a supported extension. Runtime environment isolation affects how
    packages are selected, not image-generation semantics, so it is excluded
    to permit migration from a score manifest created before that operational
    fix. All model, adapter, benchmark, seed, and inference fields remain
    strict.

    Args:
        generation_provenance: Parsed generation ``run_manifest.json`` mapping
            containing a ``configuration`` object.

    Returns:
        Copy of the generation configuration without sample-count and runtime
        environment bookkeeping fields.
    """
    configuration = dict(generation_provenance.get("configuration", {}))
    configuration.pop("samples_per_prompt", None)
    configuration.pop("runtime_environment_isolation", None)
    return configuration


def run_evaluate(args: argparse.Namespace) -> None:
    """Score generated ConceptMix images with local Qwen Yes probabilities.

    Args:
        args: ``evaluate`` arguments naming a generation directory, fixed
            benchmark, Qwen checkpoint, question batch size, and hard threshold.

    Returns:
        None. Periodically checkpointed per-rank score shards, a consolidated
        JSONL, provenance, and a persistent log are written beneath
        ``output_dir``.
    """
    from accelerate import Accelerator
    from accelerate.utils import InitProcessGroupKwargs
    from tqdm.auto import tqdm
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    if args.question_batch_size <= 0:
        raise ValueError("question_batch_size must be positive")
    if not 0.0 <= args.hard_threshold <= 1.0:
        raise ValueError("hard_threshold must be in [0, 1]")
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
    generation_configuration = _evaluation_generation_configuration(
        generation_provenance
    )
    prompts = load_conceptmix_prompts(
        args.benchmark_dir, args.k_values, args.prompts_per_k
    )
    prompt_by_id = {int(prompt["prompt_id"]): prompt for prompt in prompts}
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
        "benchmark_sha256": conceptmix_benchmark_sha256(
            args.benchmark_dir, args.k_values
        ),
        "k_values": sorted(set(args.k_values)),
        "prompts_per_k": args.prompts_per_k,
        "qwen_model": args.qwen_model,
        "qwen_revision": args.qwen_revision,
        "question_batch_size": args.question_batch_size,
        "hard_threshold": args.hard_threshold,
        "method": "qwen_yes_no_class_normalized_first_token",
        "record_storage_layout": RANK_SHARD_LAYOUT,
        "runtime_environment_isolation": RUNTIME_ENVIRONMENT_ISOLATION,
    }
    if accelerator.is_main_process:
        manifest = {
            "configuration": configuration,
            "resolved_qwen_revision": _resolved_hf_revision(
                args.qwen_model, args.qwen_revision
            ),
            "source_git_commit": _git_commit(
                Path(__file__).resolve().parents[2]
            ),
            "runtime": _evaluation_runtime_metadata(),
            "world_size_used": accelerator.num_processes,
            "command": sys.argv,
        }
        _write_or_validate_manifest(
            output_dir / "score_manifest.json",
            manifest,
            replaceable_configuration_keys=(
                "generation_manifest_sha256",
                "record_storage_layout",
                "runtime_environment_isolation",
            ),
        )
        append_run_log(
            output_dir / "run.log",
            f"Qwen evaluation started: world_size={accelerator.num_processes}, "
            f"jobs={len(jobs)}, question_batch_size={args.question_batch_size}",
        )
    accelerator.wait_for_everyone()

    local_shard = rank_shard_path(
        output_dir,
        total_jobs=len(jobs),
        world_size=accelerator.num_processes,
        rank=accelerator.process_index,
    )
    local_job_keys = {
        (int(job["prompt_id"]), int(job["sample_idx"])) for job in local_jobs
    }
    cached_scores: dict[tuple[int, int], dict[str, Any]] = {}
    if local_shard.is_file():
        for record in read_jsonl(local_shard):
            try:
                key = (int(record["prompt_id"]), int(record["sample_idx"]))
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid score key in rank shard: {local_shard}"
                ) from error
            if key not in local_job_keys:
                raise ValueError(
                    f"Score rank shard contains an unassigned job {key}: "
                    f"{local_shard}"
                )
            if key in cached_scores:
                raise ValueError(
                    f"Score rank shard contains duplicate job {key}: "
                    f"{local_shard}"
                )
            benchmark = prompt_by_id[key[0]]
            if _valid_score_record(
                record, key[0], key[1], benchmark["questions"]
            ):
                cached_scores[key] = record

    legacy_score_root = output_dir / "score_records"
    if legacy_score_root.is_dir():
        for job in local_jobs:
            prompt_id = int(job["prompt_id"])
            sample_idx = int(job["sample_idx"])
            key = (prompt_id, sample_idx)
            if key in cached_scores:
                continue
            legacy_record = _load_valid_score_sidecar(
                sidecar_path(
                    output_dir, "score_records", prompt_id, sample_idx
                ),
                prompt_id,
                sample_idx,
                prompt_by_id[prompt_id]["questions"],
            )
            if legacy_record is not None:
                cached_scores[key] = legacy_record

    processor: Any | None = None
    model: Any | None = None
    answer_token_ids: tuple[list[int], list[int]] | None = None
    if len(cached_scores) < len(local_jobs):
        processor_kwargs: dict[str, Any] = {}
        model_kwargs: dict[str, Any] = {"dtype": "auto"}
        if args.qwen_revision:
            processor_kwargs["revision"] = args.qwen_revision
            model_kwargs["revision"] = args.qwen_revision
        processor = AutoProcessor.from_pretrained(
            args.qwen_model, **processor_kwargs
        )
        processor.tokenizer.padding_side = "left"
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            args.qwen_model, **model_kwargs
        ).to(accelerator.device)
        model.eval()
        answer_token_ids = _binary_answer_token_ids(processor)

    local_score_rows: list[dict[str, Any]] = []
    new_scores_since_checkpoint = 0
    for job in tqdm(
        local_jobs,
        desc=f"ConceptMix Qwen rank {accelerator.process_index}",
        position=accelerator.local_process_index,
        leave=True,
    ):
        prompt_id = int(job["prompt_id"])
        sample_idx = int(job["sample_idx"])
        benchmark = prompt_by_id[prompt_id]
        questions = benchmark["questions"]
        cached_record = cached_scores.get((prompt_id, sample_idx))
        if cached_record is not None:
            local_score_rows.append(cached_record)
            continue
        if (
            job["prompt"] != benchmark["prompt"]
            or job["benchmark_id"] != benchmark["benchmark_id"]
            or int(job["difficulty_k"]) != int(benchmark["difficulty_k"])
        ):
            raise ValueError(
                f"Generation metadata mismatch for prompt {prompt_id}"
            )
        if processor is None or model is None or answer_token_ids is None:
            raise RuntimeError("Qwen scorer was not initialized")
        probabilities = _qwen_concept_probabilities(
            model,
            processor,
            job["image_path"],
            questions,
            args.question_batch_size,
            answer_token_ids,
        )
        metrics = _concept_metrics(probabilities, args.hard_threshold)
        local_score_rows.append(
            {
                "model_condition": job["model_condition"],
                "prompt_id": prompt_id,
                "benchmark_id": benchmark["benchmark_id"],
                "source_index": int(benchmark["source_index"]),
                "difficulty_k": int(benchmark["difficulty_k"]),
                "sample_idx": sample_idx,
                "prompt": benchmark["prompt"],
                "categories": benchmark["categories"],
                "skills": benchmark["skills"],
                "questions": questions,
                "question_p_yes": probabilities,
                "question_hard_yes": [
                    value >= args.hard_threshold for value in probabilities
                ],
                "question_count": len(questions),
                "declared_concept_count": int(
                    benchmark["declared_concept_count"]
                ),
                "image_path": job["image_path"],
                **metrics,
            }
        )
        new_scores_since_checkpoint += 1
        if (
            new_scores_since_checkpoint
            >= EVALUATION_SHARD_CHECKPOINT_RECORDS
        ):
            atomic_write_jsonl(local_shard, local_score_rows)
            new_scores_since_checkpoint = 0

    if len(local_score_rows) != len(local_jobs):
        raise RuntimeError(
            f"Qwen rank {accelerator.process_index} produced "
            f"{len(local_score_rows)}/{len(local_jobs)} scores"
        )
    atomic_write_jsonl(local_shard, local_score_rows)

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        score_rows = merge_rank_shards(
            output_dir,
            expected_jobs=jobs,
            world_size=accelerator.num_processes,
            stage_label="Qwen evaluation",
        )
        atomic_write_jsonl(output_dir / "scores.jsonl", score_rows)
        append_run_log(
            output_dir / "run.log",
            f"Qwen evaluation completed: scores={len(score_rows)}, "
            f"rank_shards={accelerator.num_processes}",
        )
    accelerator.wait_for_everyone()
    accelerator.end_training()


def _load_complete_scores(
    path: str | Path, required_samples: int
) -> tuple[str, dict[int, list[dict[str, Any]]]]:
    """Load and validate one condition's complete ConceptMix scores.

    Args:
        path: Consolidated ``scores.jsonl`` path.
        required_samples: Exact sample count required for every prompt.

    Returns:
        Condition label and score rows grouped by prompt ID.

    Raises:
        ValueError: If conditions, sample indices, metadata, or rewards are
            incomplete or invalid.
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
            for metric in REWARD_METRICS:
                reward = row.get(metric)
                if (
                    not isinstance(reward, (int, float))
                    or not math.isfinite(float(reward))
                    or not 0.0 <= float(reward) <= 1.0
                ):
                    raise ValueError(
                        f"Prompt {prompt_id} contains invalid {metric}"
                    )
            if len(row.get("question_p_yes", [])) != int(
                row.get("question_count", -1)
            ):
                raise ValueError(
                    f"Prompt {prompt_id} has incomplete question scores"
                )
        prompt_rows.sort(key=lambda row: int(row["sample_idx"]))
    return next(iter(conditions)), dict(grouped)


def _prompt_curve_rows(
    condition: str,
    grouped: Mapping[int, Sequence[Mapping[str, Any]]],
    n_values: Sequence[int],
) -> list[dict[str, Any]]:
    """Compute per-prompt Best-of-N curves for every ConceptMix reward.

    Args:
        condition: Model-condition label.
        grouped: Complete score rows grouped by prompt ID.
        n_values: Requested sample budgets.

    Returns:
        Long-form rows with one prompt, reward metric, condition, and ``N`` per
        record.
    """
    rows = []
    for prompt_id, prompt_rows in grouped.items():
        metadata = prompt_rows[0]
        for reward_metric in REWARD_METRICS:
            rewards = [float(row[reward_metric]) for row in prompt_rows]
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
            for n in n_values:
                rows.append(
                    {
                        "condition": condition,
                        "prompt_id": prompt_id,
                        "benchmark_id": metadata["benchmark_id"],
                        "difficulty_k": int(metadata["difficulty_k"]),
                        "question_count": int(metadata["question_count"]),
                        "reward_metric": reward_metric,
                        "n": n,
                        "best_at_n": values[n],
                    }
                )
    return rows


def _analysis_groups(prompt_frame: Any) -> list[tuple[str, str, Any]]:
    """Enumerate overall and ConceptMix-difficulty analysis groups.

    Args:
        prompt_frame: Per-prompt Best-of-N pandas DataFrame.

    Returns:
        Ordered ``(group_type, group, frame)`` tuples for all prompts and every
        selected nominal ``k`` value.
    """
    groups = [("overall", "all", prompt_frame)]
    groups.extend(
        ("difficulty_k", str(int(k)), frame)
        for k, frame in prompt_frame.groupby("difficulty_k", sort=True)
    )
    return groups


def _safe_normalized_gain(best_at_n: Any, best_at_one: Any) -> Any:
    """Compute headroom-normalized gain with stable perfect-score behavior.

    Args:
        best_at_n: Scalar or NumPy array of Best-of-N values.
        best_at_one: Matching scalar or array of Best@1 values.

    Returns:
        Gain divided by remaining Best@1 headroom, with no-headroom entries
        defined as zero.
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
    """Aggregate per-prompt curves overall and by ConceptMix difficulty.

    Args:
        prompt_frame: Long-form per-prompt Best-of-N DataFrame.

    Returns:
        Aggregate DataFrame containing Best@N, raw gain, and normalized gain
        for every reward, condition, and analysis group.
    """
    import pandas as pd

    frames = []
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
    """Compute paired prompt-bootstrap intervals for all reward differences.

    Args:
        prompt_frame: Long-form per-prompt Best-of-N DataFrame.
        base_condition: Base model condition label.
        candidate_condition: Candidate model condition label.
        replicates: Positive number of paired bootstrap resamples.
        seed: NumPy bootstrap seed.

    Returns:
        Candidate-minus-base Best@N, raw-gain, and normalized-gain estimates
        with percentile 95% confidence intervals.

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
        for reward_metric in REWARD_METRICS:
            metric_frame = frame[frame["reward_metric"] == reward_metric]
            by_condition_n = {
                (condition, n): (
                    metric_frame[
                        (metric_frame["condition"] == condition)
                        & (metric_frame["n"] == n)
                    ]
                    .set_index("prompt_id")
                    .loc[prompt_ids, "best_at_n"]
                    .to_numpy()
                )
                for condition in (base_condition, candidate_condition)
                for n in n_values
            }
            bootstrap_means = {
                key: values[draws].mean(axis=1)
                for key, values in by_condition_n.items()
            }
            base_b1 = by_condition_n[(base_condition, 1)].mean()
            candidate_b1 = by_condition_n[(candidate_condition, 1)].mean()
            boot_base_b1 = bootstrap_means[(base_condition, 1)]
            boot_candidate_b1 = bootstrap_means[(candidate_condition, 1)]
            for n in n_values:
                base = by_condition_n[(base_condition, n)]
                candidate = by_condition_n[(candidate_condition, n)]
                boot_base = bootstrap_means[(base_condition, n)]
                boot_candidate = bootstrap_means[(candidate_condition, n)]
                observed_best = candidate.mean() - base.mean()
                boot_best = boot_candidate - boot_base
                observed_raw = (
                    candidate.mean()
                    - candidate_b1
                    - (base.mean() - base_b1)
                )
                boot_raw = (
                    boot_candidate
                    - boot_candidate_b1
                    - (boot_base - boot_base_b1)
                )
                observed_normalized = float(
                    _safe_normalized_gain(candidate.mean(), candidate_b1)
                    - _safe_normalized_gain(base.mean(), base_b1)
                )
                boot_normalized = _safe_normalized_gain(
                    boot_candidate, boot_candidate_b1
                ) - _safe_normalized_gain(boot_base, boot_base_b1)
                for metric, estimate, values in (
                    ("best_at_n_difference", observed_best, boot_best),
                    ("raw_gain_difference", observed_raw, boot_raw),
                    (
                        "normalized_gain_difference",
                        observed_normalized,
                        boot_normalized,
                    ),
                ):
                    output.append(
                        {
                            "group_type": group_type,
                            "group": group,
                            "reward_metric": reward_metric,
                            "n": n,
                            "metric": metric,
                            "estimate": estimate,
                            "ci_low": np.percentile(values, 2.5),
                            "ci_high": np.percentile(values, 97.5),
                        }
                    )
    return pd.DataFrame(output)


def _condition_label(condition: str) -> str:
    """Return a concise display label for one model condition.

    Args:
        condition: Condition identifier stored in score records.

    Returns:
        Human-readable label, preserving unknown identifiers.
    """
    labels = {
        "base": "Base SD3.5-M",
    }
    return labels.get(condition, condition)


def _reward_label(reward_metric: str) -> str:
    """Return a readable plot label for one ConceptMix reward.

    Args:
        reward_metric: Internal reward field name.

    Returns:
        Human-readable metric label.
    """
    labels = {
        "soft_concept_gm": "Soft concept GM",
        "soft_concept_fraction": "Soft concept fraction",
        "hard_concept_fraction": "Hard concept fraction",
        "hard_full_mark": "Hard full-mark",
    }
    return labels.get(reward_metric, reward_metric)


def _style_axis(axis: Any, available_ticks: Sequence[int]) -> None:
    """Apply shared styling to one logarithmic Best-of-N axis.

    Args:
        axis: Matplotlib axis modified in place.
        available_ticks: Power-of-two sample budgets to label.

    Returns:
        None.
    """
    axis.set_xscale("log", base=2)
    axis.set_xticks(available_ticks, labels=[str(n) for n in available_ticks])
    axis.grid(axis="y", color="#D9DDE3", linewidth=0.8, alpha=0.7)
    axis.set_axisbelow(True)
    axis.tick_params(length=0)


def _plot_analysis(
    metrics: Any,
    differences: Any,
    output_dir: Path,
    condition_order: Sequence[str],
    primary_metric: str,
) -> None:
    """Write overall and difficulty-stratified ConceptMix scaling plots.

    Args:
        metrics: Aggregate scaling metrics DataFrame.
        differences: Paired-bootstrap candidate-minus-base DataFrame.
        output_dir: Analysis output root.
        condition_order: Base then candidate condition identifiers.
        primary_metric: Reward highlighted in detailed scaling plots.

    Returns:
        None. PNG plots are written beneath ``output_dir/plots``.
    """
    import matplotlib.pyplot as plt

    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    difference_names = {
        "base": "base",
    }
    difference_label = (
        f"{difference_names.get(condition_order[1], condition_order[1])} − "
        f"{difference_names.get(condition_order[0], condition_order[0])}"
    )
    colors = {
        condition_order[0]: "#35618F",
        condition_order[1]: "#D67532",
    }
    available_n = set(int(value) for value in metrics["n"].unique())
    available_ticks = [
        value
        for value in (1, 2, 4, 8, 16, 32, 64, 128)
        if value in available_n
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
    overall = metrics[
        (metrics["group_type"] == "overall") & (metrics["group"] == "all")
    ]

    figure, axes = plt.subplots(2, 2, figsize=(11, 8), squeeze=False)
    for axis, reward_metric in zip(axes.flat, REWARD_METRICS):
        metric_frame = overall[
            overall["reward_metric"] == reward_metric
        ]
        for condition in condition_order:
            frame = metric_frame[
                metric_frame["condition"] == condition
            ].sort_values("n")
            axis.plot(
                frame["n"],
                frame["best_at_n"],
                color=colors[condition],
                linewidth=2.2,
                label=_condition_label(condition),
            )
        axis.set_title(_reward_label(reward_metric), loc="left")
        axis.set_xlabel("Number of samples (N)")
        axis.set_ylabel("Mean Best@N")
        _style_axis(axis, available_ticks)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=2)
    figure.suptitle(
        "ConceptMix Best-of-N scaling by reward",
        x=0.07,
        ha="left",
        fontweight="semibold",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    figure.savefig(
        plots_dir / "best_at_n_by_metric.png",
        dpi=200,
        bbox_inches="tight",
    )
    plt.close(figure)

    primary = overall[overall["reward_metric"] == primary_metric]
    primary_difference = differences[
        (differences["group_type"] == "overall")
        & (differences["group"] == "all")
        & (differences["reward_metric"] == primary_metric)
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
        frame = primary[primary["condition"] == condition].sort_values("n")
        axis.plot(
            frame["n"],
            frame["best_at_n"],
            color=colors[condition],
            linewidth=2.3,
            label=_condition_label(condition),
        )
    axis.set_ylabel(f"Mean {_reward_label(primary_metric)} Best@N")
    axis.set_title("ConceptMix Best-of-N scaling", loc="left")
    axis.legend()
    _style_axis(axis, available_ticks)
    difference_axis.fill_between(
        primary_difference["n"].to_numpy(),
        primary_difference["ci_low"].to_numpy(),
        primary_difference["ci_high"].to_numpy(),
        color="#6B5B95",
        alpha=0.18,
        linewidth=0,
    )
    difference_axis.plot(
        primary_difference["n"],
        primary_difference["estimate"],
        color="#6B5B95",
        linewidth=2.1,
    )
    difference_axis.axhline(
        0, color="#5D636D", linewidth=1, linestyle="--"
    )
    difference_axis.set_xlabel("Number of samples (N)")
    difference_axis.set_ylabel(difference_label)
    _style_axis(difference_axis, available_ticks)
    figure.tight_layout()
    figure.savefig(plots_dir / "best_at_n.png", dpi=200, bbox_inches="tight")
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
            frame = primary[primary["condition"] == condition].sort_values("n")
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
        _style_axis(axis, available_ticks)
    axes[0].legend()
    figure.tight_layout()
    figure.savefig(
        plots_dir / "scaling_gain.png", dpi=200, bbox_inches="tight"
    )
    plt.close(figure)

    difficulty_groups = sorted(
        metrics.loc[
            metrics["group_type"] == "difficulty_k", "group"
        ].unique(),
        key=int,
    )
    columns = 4
    rows = math.ceil(len(difficulty_groups) / columns)
    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(4.3 * columns, 3.5 * rows),
        squeeze=False,
    )
    for axis, group in zip(axes.flat, difficulty_groups):
        group_frame = metrics[
            (metrics["group_type"] == "difficulty_k")
            & (metrics["group"] == group)
            & (metrics["reward_metric"] == primary_metric)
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
        axis.set_title(f"k = {group}", loc="left")
        axis.set_xlabel("N")
        axis.set_ylabel("Mean Best@N")
        _style_axis(axis, available_ticks)
    for axis in axes.flat[len(difficulty_groups) :]:
        axis.set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=2)
    figure.suptitle(
        f"{_reward_label(primary_metric)} Best-of-N by ConceptMix difficulty",
        x=0.04,
        ha="left",
        fontweight="semibold",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    figure.savefig(
        plots_dir / "best_at_n_by_difficulty.png",
        dpi=200,
        bbox_inches="tight",
    )
    plt.close(figure)

    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(4.3 * columns, 3.5 * rows),
        squeeze=False,
    )
    for axis, group in zip(axes.flat, difficulty_groups):
        frame = differences[
            (differences["group_type"] == "difficulty_k")
            & (differences["group"] == group)
            & (differences["reward_metric"] == primary_metric)
            & (differences["metric"] == "best_at_n_difference")
        ].sort_values("n")
        axis.fill_between(
            frame["n"].to_numpy(),
            frame["ci_low"].to_numpy(),
            frame["ci_high"].to_numpy(),
            color="#6B5B95",
            alpha=0.18,
            linewidth=0,
        )
        axis.plot(
            frame["n"],
            frame["estimate"],
            color="#6B5B95",
            linewidth=2.0,
        )
        axis.axhline(0, color="#5D636D", linewidth=1, linestyle="--")
        axis.set_title(f"k = {group}", loc="left")
        axis.set_xlabel("N")
        axis.set_ylabel(difference_label)
        _style_axis(axis, available_ticks)
    for axis in axes.flat[len(difficulty_groups) :]:
        axis.set_visible(False)
    figure.suptitle(
        "Paired Best@N differences by ConceptMix difficulty",
        x=0.04,
        ha="left",
        fontweight="semibold",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    figure.savefig(
        plots_dir / "best_at_n_difference_by_difficulty.png",
        dpi=200,
        bbox_inches="tight",
    )
    plt.close(figure)


def run_analyze(args: argparse.Namespace) -> None:
    """Analyze paired base and candidate ConceptMix Best-of-N curves.

    Args:
        args: ``analyze`` arguments naming complete score files, sample count,
            primary plot reward, output directory, and bootstrap configuration.

    Returns:
        None. Per-prompt curves, aggregate metrics, paired confidence intervals,
        plots, provenance, and a Markdown summary are written to ``output_dir``.
    """
    import pandas as pd

    if not 1 <= args.samples_per_prompt <= MAX_SAMPLES_PER_PROMPT:
        raise ValueError(
            "samples_per_prompt must be in "
            f"[1, {MAX_SAMPLES_PER_PROMPT}]"
        )
    if args.primary_metric not in REWARD_METRICS:
        raise ValueError(f"Unsupported primary metric: {args.primary_metric}")
    n_values = [n for n in N_VALUES if n <= args.samples_per_prompt]
    base_source_condition, base_grouped = _load_complete_scores(
        args.base_scores, args.samples_per_prompt
    )
    candidate_source_condition, candidate_grouped = _load_complete_scores(
        args.candidate_scores, args.samples_per_prompt
    )
    base_condition = (
        getattr(args, "base_condition", None) or base_source_condition
    )
    candidate_condition = (
        getattr(args, "candidate_condition", None)
        or candidate_source_condition
    )
    if set(base_grouped) != set(candidate_grouped):
        raise ValueError("Base and candidate prompt IDs do not match")
    if base_condition == candidate_condition:
        raise ValueError("Base and candidate condition labels must differ")
    metadata_fields = (
        "benchmark_id",
        "prompt",
        "difficulty_k",
        "question_count",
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
        + _prompt_curve_rows(
            candidate_condition, candidate_grouped, n_values
        )
    )
    metrics = _aggregate_curves(prompt_frame)
    differences = _bootstrap_differences(
        prompt_frame,
        base_condition,
        candidate_condition,
        args.bootstrap_replicates,
        args.bootstrap_seed,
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
    _plot_analysis(
        metrics,
        differences,
        output_dir,
        (base_condition, candidate_condition),
        args.primary_metric,
    )

    overall = metrics[
        (metrics["group_type"] == "overall") & (metrics["group"] == "all")
    ]
    endpoints = overall[
        overall["n"].isin({1, args.samples_per_prompt})
    ].sort_values(["reward_metric", "condition", "n"])
    summary_lines = [
        "# ConceptMix Test-Time Scaling Summary",
        "",
        f"- Base condition: `{base_condition}`",
        f"- Candidate condition: `{candidate_condition}`",
        f"- Prompts: {len(base_grouped)}",
        f"- Samples per prompt: {args.samples_per_prompt}",
        f"- Best-of-N budgets: 1 through {args.samples_per_prompt}",
        f"- Primary plot reward: `{args.primary_metric}`",
        f"- Paired bootstrap replicates: {args.bootstrap_replicates}",
        "",
        "## Overall endpoints",
        "",
        "| reward | condition | N | mean Best@N | raw gain | normalized gain |",
        "|---|---|---:|---:|---:|---:|",
    ]
    summary_lines.extend(
        "| {reward_metric} | {condition} | {n} | {best_at_n:.6f} | "
        "{raw_gain:.6f} | {normalized_gain:.6f} |".format(**row)
        for row in endpoints.to_dict(orient="records")
    )
    summary_lines.extend(
        [
            "",
            "All four rewards are analyzed independently. The primary soft "
            "geometric mean requires every concept to score well, while "
            "`hard_full_mark` is the thresholded analogue of ConceptMix's "
            "official all-questions-correct metric.",
            "",
            "Candidate-minus-base paired intervals are in "
            "`metrics/paired_bootstrap_ci.csv` and resample identical prompt "
            "indices across both model conditions.",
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
                "base_source_condition": base_source_condition,
                "candidate_source_condition": candidate_source_condition,
                "base_condition": base_condition,
                "candidate_condition": candidate_condition,
                "samples_per_prompt": args.samples_per_prompt,
                "n_values": n_values,
                "reward_metrics": list(REWARD_METRICS),
                "primary_metric": args.primary_metric,
                "bootstrap_replicates": args.bootstrap_replicates,
                "bootstrap_seed": args.bootstrap_seed,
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


def _add_benchmark_arguments(parser: argparse.ArgumentParser) -> None:
    """Add shared fixed-ConceptMix selection arguments to a subparser.

    Args:
        parser: Generation or evaluation argument parser modified in place.

    Returns:
        None.
    """
    parser.add_argument("--benchmark-dir", default=DEFAULT_BENCHMARK_DIR)
    parser.add_argument(
        "--k-values",
        type=int,
        nargs="+",
        default=list(CONCEPTMIX_K_VALUES),
    )
    parser.add_argument(
        "--prompts-per-k",
        type=int,
        help="Balanced prefix size per selected k; default uses all 300.",
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the stage-based ConceptMix experiment CLI.

    Returns:
        Parser with ``generate``, ``evaluate``, and ``analyze`` subcommands.
    """
    parser = argparse.ArgumentParser(
        description="Reproducible ConceptMix Best-of-N scaling for SD3.5-M"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate = subparsers.add_parser(
        "generate", help="Generate base or adapter-tuned SD3.5-M images"
    )
    generate.add_argument(
        "--condition",
        required=True,
        help=(
            "Filesystem-safe model condition label; 'base' forbids an adapter "
            "and every other label requires one"
        ),
    )
    generate.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    generate.add_argument("--base-revision")
    generate.add_argument("--adapter")
    generate.add_argument("--adapter-revision")
    generate.add_argument("--output-dir", required=True)
    generate.add_argument("--samples-per-prompt", type=int, default=128)
    generate.add_argument("--batch-size", type=int, default=1)
    generate.add_argument("--seed", type=int, default=12345)
    generate.add_argument("--guidance-scale", type=float, default=4.5)
    _add_benchmark_arguments(generate)
    generate.set_defaults(function=run_generate)

    evaluate = subparsers.add_parser(
        "evaluate", help="Score ConceptMix images with Qwen"
    )
    evaluate.add_argument("--generation-dir", required=True)
    evaluate.add_argument("--output-dir", required=True)
    evaluate.add_argument("--qwen-model", default=DEFAULT_QWEN_MODEL)
    evaluate.add_argument("--qwen-revision")
    evaluate.add_argument("--question-batch-size", type=int, default=4)
    evaluate.add_argument("--hard-threshold", type=float, default=0.5)
    _add_benchmark_arguments(evaluate)
    evaluate.set_defaults(function=run_evaluate)

    analyze = subparsers.add_parser(
        "analyze", help="Compute paired ConceptMix Best-of-N metrics"
    )
    analyze.add_argument("--base-scores", required=True)
    analyze.add_argument("--candidate-scores", required=True)
    analyze.add_argument(
        "--base-condition",
        help="Optional condition identifier used for baseline analysis outputs",
    )
    analyze.add_argument(
        "--candidate-condition",
        help="Optional condition identifier used for candidate analysis outputs",
    )
    analyze.add_argument("--output-dir", required=True)
    analyze.add_argument("--samples-per-prompt", type=int, default=128)
    analyze.add_argument(
        "--primary-metric",
        choices=REWARD_METRICS,
        default="soft_concept_gm",
    )
    analyze.add_argument("--bootstrap-replicates", type=int, default=2000)
    analyze.add_argument("--bootstrap-seed", type=int, default=20260903)
    analyze.set_defaults(function=run_analyze)
    return parser


def main() -> None:
    """Parse command-line arguments and execute one experiment stage.

    Returns:
        None.
    """
    args = build_parser().parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
