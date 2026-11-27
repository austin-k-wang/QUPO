#!/usr/bin/env python3
"""Run generation, Soft-TIFA evaluation, and Best-of-N analysis for GenEval2."""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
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
        atomicity_bin,
        batches_for_rank,
        best_of_n_u_statistic,
        build_jobs,
        derive_sample_seed,
        fixed_batches,
        geometric_mean,
        image_path,
        is_valid_png,
        iter_sidecars,
        load_geneval2_prompts,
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
        atomicity_bin,
        batches_for_rank,
        best_of_n_u_statistic,
        build_jobs,
        derive_sample_seed,
        fixed_batches,
        geometric_mean,
        image_path,
        is_valid_png,
        iter_sidecars,
        load_geneval2_prompts,
        read_jsonl,
        sha256_file,
        sidecar_path,
    )


DEFAULT_BASE_MODEL = "stabilityai/stable-diffusion-3.5-medium"
DEFAULT_QWEN_MODEL = "Qwen/Qwen3-VL-8B-Instruct"
GENEVAL_ANALYSIS_REWARDS = (
    "soft_tifa_gm",
    "mean_atom_score",
    "hard_atom_fraction",
    "hard_full_mark",
)
GENEVAL_HARD_THRESHOLD = 0.5


def _distributed_timeout() -> timedelta:
    """Return the process-group timeout for distributed TTS stages.

    The timeout is read from ``TTS_DISTRIBUTED_TIMEOUT_SECONDS`` and defaults
    to two hours. Large distributed runs need substantially longer than
    PyTorch's default ten minutes while rank zero consolidates sidecars on
    shared storage.

    Returns:
        Positive process-group timeout represented as ``datetime.timedelta``.

    Raises:
        ValueError: If ``TTS_DISTRIBUTED_TIMEOUT_SECONDS`` is not a positive
            integer.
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
    """Return the current Git commit for provenance.

    Args:
        repo_root: Repository directory.

    Returns:
        Full commit SHA, or ``None`` when unavailable.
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


def _resolved_hf_revision(model_or_path: str, revision: str | None) -> str | None:
    """Resolve a Hugging Face model revision without altering local checkpoints.

    Args:
        model_or_path: Local path or Hugging Face repository ID.
        revision: Optional requested revision.

    Returns:
        Local-path marker or resolved Hub commit SHA; ``None`` if resolution fails.
    """
    local_path = Path(model_or_path).expanduser()
    if local_path.exists():
        return f"local:{local_path.resolve()}"
    try:
        from huggingface_hub import HfApi

        return HfApi().model_info(model_or_path, revision=revision).sha
    except Exception as error:  # Network/auth failures should not hide a runnable cache.
        print(f"Warning: could not resolve revision for {model_or_path}: {error}")
        return revision


def _runtime_metadata() -> dict[str, Any]:
    """Collect lightweight runtime metadata for reproducibility manifests.

    Returns:
        JSON-serializable Python, package, CUDA, and GPU metadata.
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
        "cudnn": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def _write_or_validate_manifest(
    path: Path,
    manifest: Mapping[str, Any],
    extension_key: str | None = None,
    replaceable_configuration_keys: Sequence[str] = (),
) -> None:
    """Create a run manifest or validate and record a compatible extension.

    Args:
        path: Manifest path.
        manifest: Complete proposed run manifest.
        extension_key: Optional integer configuration field that may increase
            while every other non-replaceable field remains unchanged.
        replaceable_configuration_keys: Configuration fields permitted to
            change during a compatible extension, such as the hash of an
            extended generation manifest.

    Returns:
        None. A compatible extension atomically updates the manifest while
        retaining prior configurations in ``configuration_history``.

    Raises:
        ValueError: If an existing manifest's experiment configuration changes
            incompatibly or the extension field does not strictly increase.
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
        if extension_key is not None:
            allowed_keys.add(extension_key)
        extension_is_valid = True
        if extension_key in changed_keys:
            previous_value = existing_configuration.get(extension_key)
            proposed_value = proposed_configuration.get(extension_key)
            extension_is_valid = (
                isinstance(previous_value, int)
                and isinstance(proposed_value, int)
                and proposed_value > previous_value
            )
        if changed_keys.issubset(allowed_keys) and extension_is_valid:
            updated_manifest = dict(manifest)
            updated_manifest["configuration_history"] = [
                *existing.get("configuration_history", []),
                existing_configuration,
            ]
            atomic_write_json(path, updated_manifest)
            return
        raise ValueError(
            f"Existing run at {path.parent} has incompatible configuration"
        )
    atomic_write_json(path, manifest)


def _save_png_atomic(image: Any, destination: Path) -> None:
    """Atomically save one PIL image as lossless PNG.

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
    prompt: Mapping[str, Any],
    sample_idx: int,
    seed: int,
    destination: Path,
) -> dict[str, Any]:
    """Build one generated-image manifest record.

    Args:
        args: Parsed generation arguments.
        prompt: GenEval2 prompt record.
        sample_idx: Sample index within the prompt.
        seed: Deterministic per-image seed.
        destination: Generated PNG path.

    Returns:
        JSON-serializable generation metadata.
    """
    return {
        "model_condition": args.condition,
        "prompt_id": int(prompt["prompt_id"]),
        "sample_idx": sample_idx,
        "prompt": prompt["prompt"],
        "atom_count": int(prompt["atom_count"]),
        "seed": seed,
        "image_path": str(destination.resolve()),
        "height": 512,
        "width": 512,
        "num_inference_steps": 40,
        "guidance_scale": args.guidance_scale,
        "negative_prompt": "",
    }


def run_generate(args: argparse.Namespace) -> None:
    """Generate deterministic SD3.5-M samples per GenEval2 prompt.

    Args:
        args: ``generate`` CLI arguments. ``samples_per_prompt`` controls smoke
            runs and supports extending a completed run to a larger sample
            count without replacing valid existing images.

    Returns:
        None. Images and deterministic manifests are written under ``output_dir``.
    """
    import torch
    from accelerate import Accelerator
    from accelerate.utils import InitProcessGroupKwargs
    from diffusers import StableDiffusion3Pipeline
    from peft import PeftModel
    from tqdm.auto import tqdm

    if not math.isfinite(args.guidance_scale) or args.guidance_scale < 0:
        raise ValueError(
            "guidance_scale must be a finite non-negative number, "
            f"got {args.guidance_scale}"
        )

    accelerator = Accelerator(
        kwargs_handlers=[InitProcessGroupKwargs(timeout=_distributed_timeout())]
    )
    output_dir = Path(args.output_dir)
    prompts = load_geneval2_prompts(args.benchmark_data, args.prompt_limit)
    prompt_by_id = {int(prompt["prompt_id"]): prompt for prompt in prompts}
    jobs = build_jobs(prompts, args.samples_per_prompt)
    global_batches = fixed_batches(jobs, args.batch_size)
    local_batches = batches_for_rank(
        global_batches, accelerator.process_index, accelerator.num_processes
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
            "source_git_commit": _git_commit(
                Path(__file__).resolve().parents[2]
            ),
            "runtime": _runtime_metadata(),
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
            pipeline.transformer, args.adapter, **adapter_kwargs
        )
        pipeline.transformer = pipeline.transformer.merge_and_unload()
    pipeline = pipeline.to(accelerator.device)
    pipeline.set_progress_bar_config(disable=True)

    progress = tqdm(
        local_batches,
        desc=f"Generate rank {accelerator.process_index}",
        position=accelerator.local_process_index,
        leave=True,
    )
    for batch in progress:
        destinations = [
            image_path(output_dir, job["prompt_id"], job["sample_idx"])
            for job in batch
        ]
        if all(is_valid_png(path) for path in destinations):
            for job, destination in zip(batch, destinations):
                prompt = prompt_by_id[job["prompt_id"]]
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
                        args, prompt, job["sample_idx"], seed, destination
                    ),
                )
            continue

        batch_prompts = [prompt_by_id[job["prompt_id"]]["prompt"] for job in batch]
        seeds = [
            derive_sample_seed(args.seed, job["prompt_id"], job["sample_idx"])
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
            prompt = prompt_by_id[job["prompt_id"]]
            record = _generation_record(
                args, prompt, job["sample_idx"], seed, destination
            )
            atomic_write_json(
                sidecar_path(
                    output_dir,
                    "generation_records",
                    job["prompt_id"],
                    job["sample_idx"],
                ),
                record,
            )

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        records = sorted(
            iter_sidecars(output_dir, "generation_records"),
            key=lambda row: (row["prompt_id"], row["sample_idx"]),
        )
        expected = len(jobs)
        valid = [is_valid_png(row["image_path"]) for row in records]
        if len(records) != expected or not all(valid):
            raise RuntimeError(
                f"Generation incomplete: {len(records)}/{expected} records, "
                f"{sum(valid)}/{expected} valid images"
            )
        atomic_write_jsonl(output_dir / "manifest.jsonl", records)
        append_run_log(
            output_dir / "run.log",
            f"generation completed: records={len(records)}, valid_images={sum(valid)}",
        )
    accelerator.wait_for_everyone()
    accelerator.end_training()


def _numeric_answer(answer: str) -> str:
    """Convert GenEval2's English count answers to digit strings.

    Args:
        answer: Expected count word.

    Returns:
        Digit string for one through ten, otherwise ``\"other\"``.
    """
    words = {
        "one": "1",
        "two": "2",
        "three": "3",
        "four": "4",
        "five": "5",
        "six": "6",
        "seven": "7",
        "eight": "8",
        "nine": "9",
        "ten": "10",
    }
    return words.get(answer, "other")


def _answer_variants(question: str, answer: str) -> list[str]:
    """Return the exact answer spellings used by official GenEval2 Soft-TIFA.

    Args:
        question: GenEval2 VQA question.
        answer: GenEval2 expected answer.

    Returns:
        Ordered answer variants, including duplicates exactly as official code.
    """
    if question.startswith("How many"):
        numeric = _numeric_answer(answer)
        return [
            answer,
            answer.capitalize(),
            f" {answer}",
            f" {answer.capitalize()}",
            numeric,
            f" {numeric}",
        ]
    return ["Yes", "yes", " yes", " Yes"]


def _soft_tifa_atom_score(
    model: Any,
    processor: Any,
    image_file: str,
    question: str,
    answer: str,
) -> float:
    """Compute one official-semantics Soft-TIFA atom probability.

    Args:
        model: Loaded ``Qwen3VLForConditionalGeneration``.
        processor: Matching Qwen AutoProcessor.
        image_file: Generated image path.
        question: GenEval2 VQA question.
        answer: Expected answer.

    Returns:
        Sum of first-token probabilities over official answer variants.
    """
    import torch

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_file},
                {"type": "text", "text": f"{question} Answer in one word."},
            ],
        }
    ]
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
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
    probabilities = torch.nn.functional.softmax(outputs.scores[0], dim=-1)
    score = 0.0
    for variant in _answer_variants(question, answer):
        token_id = processor.tokenizer.encode(variant)[0]
        score += probabilities[0, token_id].item()
    return score


def _soft_tifa_image_score(
    model: Any,
    processor: Any,
    image_file: str,
    vqa_list: Sequence[Sequence[str]],
) -> tuple[list[float], float]:
    """Score all visual atoms for one image and compute Soft-TIFA GM.

    Args:
        model: Loaded Qwen3-VL model.
        processor: Matching processor.
        image_file: Generated image path.
        vqa_list: GenEval2 ``[question, answer]`` pairs.

    Returns:
        Tuple of raw atom scores and their geometric mean.
    """
    atom_scores = [
        _soft_tifa_atom_score(
            model, processor, image_file, question, answer
        )
        for question, answer in vqa_list
    ]
    return atom_scores, geometric_mean(atom_scores)


def run_evaluate(args: argparse.Namespace) -> None:
    """Evaluate a generation manifest with official-semantics Soft-TIFA GM.

    Args:
        args: ``evaluate`` CLI arguments, including a generated condition
            directory and a score output directory.

    Returns:
        None. Per-image score sidecars and a consolidated JSONL are written.
    """
    import torch
    import transformers
    from accelerate import Accelerator
    from accelerate.utils import InitProcessGroupKwargs
    from tqdm.auto import tqdm
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    try:
        import torchvision  # noqa: F401
    except Exception as error:
        raise RuntimeError(
            "Soft-TIFA requires a torchvision build compatible with the "
            "evaluation environment's PyTorch installation"
        ) from error

    accelerator = Accelerator(
        kwargs_handlers=[InitProcessGroupKwargs(timeout=_distributed_timeout())]
    )
    generation_dir = Path(args.generation_dir)
    output_dir = Path(args.output_dir)
    generation_records = read_jsonl(generation_dir / "manifest.jsonl")
    prompts = load_geneval2_prompts(args.benchmark_data, args.prompt_limit)
    prompt_by_id = {int(prompt["prompt_id"]): prompt for prompt in prompts}
    jobs = sorted(
        generation_records, key=lambda row: (row["prompt_id"], row["sample_idx"])
    )
    local_jobs = [
        job
        for index, job in enumerate(jobs)
        if index % accelerator.num_processes == accelerator.process_index
    ]

    configuration = {
        "stage": "evaluate",
        "generation_manifest_sha256": sha256_file(
            generation_dir / "manifest.jsonl"
        ),
        "benchmark_data_sha256": sha256_file(args.benchmark_data),
        "prompt_limit": args.prompt_limit,
        "qwen_model": args.qwen_model,
        "qwen_revision": args.qwen_revision,
        "transformers": transformers.__version__,
        "method": "soft_tifa_gm",
    }
    if accelerator.is_main_process:
        manifest = {
            "configuration": configuration,
            "resolved_qwen_revision": _resolved_hf_revision(
                args.qwen_model, args.qwen_revision
            ),
            "runtime": {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "cuda": torch.version.cuda,
                "gpu": (
                    torch.cuda.get_device_name(0)
                    if torch.cuda.is_available()
                    else None
                ),
            },
            "world_size_used": accelerator.num_processes,
            "command": sys.argv,
        }
        _write_or_validate_manifest(
            output_dir / "score_manifest.json",
            manifest,
            replaceable_configuration_keys=("generation_manifest_sha256",),
        )
        append_run_log(
            output_dir / "run.log",
            f"evaluation started: world_size={accelerator.num_processes}, "
            f"jobs={len(jobs)}",
        )
    accelerator.wait_for_everyone()

    model_kwargs: dict[str, Any] = {"dtype": "auto"}
    processor_kwargs: dict[str, Any] = {}
    if args.qwen_revision:
        model_kwargs["revision"] = args.qwen_revision
        processor_kwargs["revision"] = args.qwen_revision
    processor = AutoProcessor.from_pretrained(args.qwen_model, **processor_kwargs)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.qwen_model, **model_kwargs
    ).to(accelerator.device)
    model.eval()

    for job in tqdm(
        local_jobs,
        desc=f"Soft-TIFA rank {accelerator.process_index}",
        position=accelerator.local_process_index,
        leave=True,
    ):
        prompt_id = int(job["prompt_id"])
        sample_idx = int(job["sample_idx"])
        destination = sidecar_path(
            output_dir, "score_records", prompt_id, sample_idx
        )
        if destination.exists():
            try:
                with destination.open("r", encoding="utf-8") as handle:
                    existing = json.load(handle)
                if (
                    len(existing["soft_tifa_atom_scores"])
                    == len(prompt_by_id[prompt_id]["vqa_list"])
                ):
                    continue
            except (KeyError, ValueError, json.JSONDecodeError):
                pass
        prompt = prompt_by_id[prompt_id]
        atom_scores, gm_score = _soft_tifa_image_score(
            model, processor, job["image_path"], prompt["vqa_list"]
        )
        atomic_write_json(
            destination,
            {
                "model_condition": job["model_condition"],
                "prompt_id": prompt_id,
                "sample_idx": sample_idx,
                "prompt": prompt["prompt"],
                "atom_count": int(prompt["atom_count"]),
                "image_path": job["image_path"],
                "soft_tifa_atom_scores": atom_scores,
                "soft_tifa_gm": gm_score,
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
                f"Evaluation incomplete: {len(score_rows)}/{len(jobs)} scores"
            )
        atomic_write_jsonl(output_dir / "scores.jsonl", score_rows)
        append_run_log(
            output_dir / "run.log",
            f"evaluation completed: scores={len(score_rows)}",
        )
    accelerator.wait_for_everyone()
    accelerator.end_training()


def run_verify(args: argparse.Namespace) -> None:
    """Compare one wrapper score against official GenEval2 atom-score output.

    Args:
        args: ``verify`` arguments naming the wrapper JSONL, official JSON file,
            prompt/sample key, and tolerance.

    Returns:
        None. Raises on numerical mismatch and prints the matching GM otherwise.
    """
    import numpy as np

    row = next(
        (
            score
            for score in read_jsonl(args.scores)
            if score["prompt_id"] == args.prompt_id
            and score["sample_idx"] == args.sample_idx
        ),
        None,
    )
    if row is None:
        raise ValueError("Requested prompt/sample key is absent from wrapper scores")
    with Path(args.official_scores).open("r", encoding="utf-8") as handle:
        official = json.load(handle)
    official_atoms = official[0] if official and isinstance(official[0], list) else official
    np.testing.assert_allclose(
        row["soft_tifa_atom_scores"],
        official_atoms,
        rtol=args.tolerance,
        atol=args.tolerance,
    )
    official_gm = geometric_mean(official_atoms)
    if abs(row["soft_tifa_gm"] - official_gm) > args.tolerance:
        raise AssertionError("Soft-TIFA GM differs from official output")
    print(f"Official equivalence verified; Soft-TIFA GM={official_gm:.8f}")


def _load_complete_scores(
    path: str | Path, required_samples: int
) -> tuple[str, dict[int, list[dict[str, Any]]]]:
    """Load and validate a complete per-condition score JSONL.

    Args:
        path: Consolidated ``scores.jsonl`` path.
        required_samples: Exact samples required for every prompt.

    Returns:
        Condition label and rows grouped by prompt ID.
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
        if any(
            not isinstance(row.get("soft_tifa_gm"), (int, float))
            or not math.isfinite(float(row["soft_tifa_gm"]))
            or float(row["soft_tifa_gm"]) < 0
            for row in prompt_rows
        ):
            raise ValueError(f"Prompt {prompt_id} contains invalid Soft-TIFA scores")
        prompt_rows.sort(key=lambda row: row["sample_idx"])
    return next(iter(conditions)), dict(grouped)


def _geneval_analysis_reward(
    row: Mapping[str, Any],
    metric: str,
) -> float:
    """Derive one compositional reward from a GenEval2 score record.

    Args:
        row: Score record containing ``soft_tifa_gm`` and the complete
            ``soft_tifa_atom_scores`` vector for one generated image.
        metric: One of ``GENEVAL_ANALYSIS_REWARDS``. Hard rewards threshold
            each atom at ``GENEVAL_HARD_THRESHOLD``.

    Returns:
        Finite image-level reward. ``mean_atom_score`` and
        ``hard_atom_fraction`` measure marginal satisfaction, while
        ``soft_tifa_gm`` and ``hard_full_mark`` require joint satisfaction.

    Raises:
        ValueError: If the metric name or atom-score vector is invalid.
    """
    if metric == "soft_tifa_gm":
        return float(row["soft_tifa_gm"])
    atoms = [float(value) for value in row["soft_tifa_atom_scores"]]
    if not atoms or any(not math.isfinite(value) for value in atoms):
        raise ValueError("GenEval2 atom scores must be non-empty and finite")
    if metric == "mean_atom_score":
        return sum(atoms) / len(atoms)
    hard = [value >= GENEVAL_HARD_THRESHOLD for value in atoms]
    if metric == "hard_atom_fraction":
        return sum(hard) / len(hard)
    if metric == "hard_full_mark":
        return float(all(hard))
    raise ValueError(f"Unsupported GenEval2 analysis reward: {metric}")


def _geneval_pattern_rows(
    condition: str,
    grouped: Mapping[int, Sequence[Mapping[str, Any]]],
) -> list[dict[str, Any]]:
    """Summarize per-prompt hard atom co-satisfaction patterns.

    Args:
        condition: Model condition copied to every output row.
        grouped: Complete GenEval2 score rows keyed by prompt ID. Every sample
            for a prompt must contain the same non-empty atom-score length.

    Returns:
        One row per prompt with marginal and joint success probabilities,
        near-complete success rates, unique pattern count, natural-log pattern
        entropy, and a smoothed log joint-versus-independent statistic.

    Raises:
        ValueError: If a prompt has inconsistent or empty atom vectors.
    """
    import numpy as np

    output = []
    for prompt_id, rows in grouped.items():
        atom_rows = [
            [float(value) for value in row["soft_tifa_atom_scores"]]
            for row in rows
        ]
        widths = {len(values) for values in atom_rows}
        if len(widths) != 1 or not next(iter(widths)):
            raise ValueError(
                f"Prompt {prompt_id} has inconsistent GenEval2 atom vectors"
            )
        hard = np.asarray(atom_rows, dtype=np.float64) >= GENEVAL_HARD_THRESHOLD
        successes = hard.sum(axis=1)
        atom_count = hard.shape[1]
        patterns, counts = np.unique(hard, axis=0, return_counts=True)
        del patterns
        probabilities = counts / counts.sum()
        marginal = hard.mean(axis=0)
        joint = float(np.mean(successes == atom_count))
        smoothing = 0.5 / len(rows)
        co_satisfaction = math.log(max(joint, smoothing)) - float(
            np.log(np.maximum(marginal, smoothing)).sum()
        )
        output.append(
            {
                "condition": condition,
                "prompt_id": int(prompt_id),
                "atom_count": atom_count,
                "mean_marginal_success": float(marginal.mean()),
                "joint_success_probability": joint,
                "exactly_m_minus_1_probability": float(
                    np.mean(successes == atom_count - 1)
                ),
                "exactly_m_minus_2_probability": float(
                    np.mean(successes == max(0, atom_count - 2))
                ),
                "unique_satisfaction_patterns": int(len(counts)),
                "pattern_entropy": float(
                    -(probabilities * np.log(probabilities)).sum()
                ),
                "co_satisfaction": co_satisfaction,
                "marginal_success_probabilities": json.dumps(
                    marginal.tolist()
                ),
            }
        )
    return output


def _bootstrap_geneval_pattern_differences(
    pattern_frame: Any,
    base_condition: str,
    candidate_condition: str,
    replicates: int,
    seed: int,
) -> Any:
    """Bootstrap paired candidate-minus-base satisfaction-pattern statistics.

    Args:
        pattern_frame: Per-prompt output of ``_geneval_pattern_rows`` for both
            conditions.
        base_condition: Baseline model label.
        candidate_condition: Candidate model label.
        replicates: Positive number of prompt-bootstrap replicates.
        seed: Deterministic NumPy random seed.

    Returns:
        Pandas DataFrame with aggregate differences and percentile 95%
        intervals for marginal, joint, near-complete, pattern-diversity, and
        co-satisfaction statistics.

    Raises:
        ValueError: If prompt pairing or the replicate count is invalid.
    """
    import numpy as np
    import pandas as pd

    if replicates <= 0:
        raise ValueError("bootstrap_replicates must be positive")
    prompt_ids = sorted(pattern_frame["prompt_id"].unique())
    metrics = (
        "mean_marginal_success",
        "joint_success_probability",
        "exactly_m_minus_1_probability",
        "exactly_m_minus_2_probability",
        "unique_satisfaction_patterns",
        "pattern_entropy",
        "co_satisfaction",
    )
    rng = np.random.default_rng(seed)
    draws = rng.integers(
        0, len(prompt_ids), size=(replicates, len(prompt_ids))
    )
    output = []
    for metric in metrics:
        values = {}
        for condition in (base_condition, candidate_condition):
            condition_values = (
                pattern_frame[pattern_frame["condition"] == condition]
                .set_index("prompt_id")
                .reindex(prompt_ids)[metric]
            )
            if condition_values.isna().any():
                raise ValueError(
                    "Composition pattern prompt IDs are not exactly paired"
                )
            values[condition] = condition_values.to_numpy(dtype=np.float64)
        paired = values[candidate_condition] - values[base_condition]
        bootstrap = paired[draws].mean(axis=1)
        output.append(
            {
                "metric": metric,
                "estimate": paired.mean(),
                "ci_low": np.percentile(bootstrap, 2.5),
                "ci_high": np.percentile(bootstrap, 97.5),
            }
        )
    return pd.DataFrame(output)


def _prompt_curve_rows(
    condition: str,
    grouped: Mapping[int, Sequence[Mapping[str, Any]]],
    n_values: Sequence[int],
) -> list[dict[str, Any]]:
    """Compute per-prompt Best-of-N U-statistics.

    Args:
        condition: Model condition label.
        grouped: Complete score rows grouped by prompt ID.
        n_values: Requested Best-of-N values.

    Returns:
        Long-form rows with one prompt/condition/N estimate each.
    """
    rows = []
    for prompt_id, prompt_rows in grouped.items():
        rewards = [float(row["soft_tifa_gm"]) for row in prompt_rows]
        values = {
            n: best_of_n_u_statistic(rewards, n) for n in n_values
        }
        if abs(values[1] - sum(rewards) / len(rewards)) > 1e-12:
            raise AssertionError("Best@1 must equal the sample mean")
        if len(rewards) in values and abs(values[len(rewards)] - max(rewards)) > 1e-12:
            raise AssertionError("Best@G must equal the sample maximum")
        if any(values[left] > values[right] + 1e-12 for left, right in zip(n_values, n_values[1:])):
            raise AssertionError("Best-of-N curve must be non-decreasing")
        for n in n_values:
            rows.append(
                {
                    "condition": condition,
                    "prompt_id": prompt_id,
                    "atom_count": int(prompt_rows[0]["atom_count"]),
                    "atomicity_bin": atomicity_bin(
                        int(prompt_rows[0]["atom_count"])
                    ),
                    "n": n,
                    "best_at_n": values[n],
                }
            )
    return rows


def _aggregate_curves(prompt_frame: Any) -> Any:
    """Aggregate per-prompt curves and derive scaling metrics.

    Args:
        prompt_frame: Pandas DataFrame from ``_prompt_curve_rows``.

    Returns:
        DataFrame containing overall and atomicity-stratified metrics.
    """
    import pandas as pd

    frames = []
    for group_name, group_frame in [("all", prompt_frame), *prompt_frame.groupby("atomicity_bin")]:
        aggregate = (
            group_frame.groupby(["condition", "n"], as_index=False)["best_at_n"]
            .mean()
            .sort_values(["condition", "n"])
        )
        aggregate["group"] = group_name
        aggregate["b1"] = aggregate.groupby("condition")["best_at_n"].transform(
            "first"
        )
        aggregate["raw_gain"] = aggregate["best_at_n"] - aggregate["b1"]
        aggregate["normalized_gain"] = aggregate["raw_gain"] / (
            1.0 - aggregate["b1"]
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
    """Compute paired prompt-bootstrap CIs for curve and scaling-gain gaps.

    Args:
        prompt_frame: Long-form per-prompt curve DataFrame.
        base_condition: Baseline condition label.
        candidate_condition: Adapter condition label.
        replicates: Number of paired bootstrap resamples.
        seed: NumPy random seed.

    Returns:
        DataFrame of observed differences and percentile 95% intervals.
    """
    import numpy as np
    import pandas as pd

    output = []
    group_names = ["all", *sorted(prompt_frame["atomicity_bin"].unique())]
    for group_name in group_names:
        frame = (
            prompt_frame
            if group_name == "all"
            else prompt_frame[prompt_frame["atomicity_bin"] == group_name]
        )
        prompt_ids = sorted(frame["prompt_id"].unique())
        by_condition_n = {
            (condition, n): (
                frame[(frame["condition"] == condition) & (frame["n"] == n)]
                .set_index("prompt_id")
                .loc[prompt_ids, "best_at_n"]
                .to_numpy()
            )
            for condition in (base_condition, candidate_condition)
            for n in sorted(frame["n"].unique())
        }
        rng = np.random.default_rng(seed)
        draws = rng.integers(0, len(prompt_ids), size=(replicates, len(prompt_ids)))
        n_values = sorted(frame["n"].unique())
        bootstrap_means = {
            key: values[draws].mean(axis=1)
            for key, values in by_condition_n.items()
        }
        for n in n_values:
            base = by_condition_n[(base_condition, n)]
            candidate = by_condition_n[(candidate_condition, n)]
            observed_best = candidate.mean() - base.mean()
            boot_best = (
                bootstrap_means[(candidate_condition, n)]
                - bootstrap_means[(base_condition, n)]
            )
            base_b1 = by_condition_n[(base_condition, 1)].mean()
            candidate_b1 = by_condition_n[(candidate_condition, 1)].mean()
            observed_raw = (
                candidate.mean()
                - candidate_b1
                - (base.mean() - base_b1)
            )
            observed_norm = (
                (candidate.mean() - candidate_b1) / (1.0 - candidate_b1)
                - (base.mean() - base_b1) / (1.0 - base_b1)
            )
            boot_base_b1 = bootstrap_means[(base_condition, 1)]
            boot_candidate_b1 = bootstrap_means[(candidate_condition, 1)]
            boot_raw = (
                bootstrap_means[(candidate_condition, n)]
                - boot_candidate_b1
                - (
                    bootstrap_means[(base_condition, n)]
                    - boot_base_b1
                )
            )
            boot_norm = (
                (bootstrap_means[(candidate_condition, n)] - boot_candidate_b1)
                / (1.0 - boot_candidate_b1)
                - (bootstrap_means[(base_condition, n)] - boot_base_b1)
                / (1.0 - boot_base_b1)
            )
            output.extend(
                [
                    {
                        "group": group_name,
                        "n": n,
                        "metric": "best_at_n_difference",
                        "estimate": observed_best,
                        "ci_low": np.percentile(boot_best, 2.5),
                        "ci_high": np.percentile(boot_best, 97.5),
                    },
                    {
                        "group": group_name,
                        "n": n,
                        "metric": "raw_gain_difference",
                        "estimate": observed_raw,
                        "ci_low": np.percentile(boot_raw, 2.5),
                        "ci_high": np.percentile(boot_raw, 97.5),
                    },
                    {
                        "group": group_name,
                        "n": n,
                        "metric": "normalized_gain_difference",
                        "estimate": observed_norm,
                        "ci_low": np.percentile(boot_norm, 2.5),
                        "ci_high": np.percentile(boot_norm, 97.5),
                    },
                ]
            )
    return pd.DataFrame(output)


def _bootstrap_condition_intervals(
    prompt_frame: Any,
    replicates: int,
    seed: int,
) -> Any:
    """Compute prompt-bootstrap intervals for each condition's scaling curves.

    The bootstrap sampling unit is a GenEval2 prompt. Within each atomicity
    group, prompt indices are sampled with replacement and reused across all
    values of ``N`` and all model conditions. This preserves the dependence
    structure needed for visually comparable uncertainty bands.

    Args:
        prompt_frame: Long-form DataFrame with one Best@N estimate per prompt,
            condition, and N.
        replicates: Number of bootstrap prompt resamples.
        seed: NumPy random seed controlling the resampled prompt indices.

    Returns:
        DataFrame containing observed estimates and percentile 95% confidence
        intervals for Best@N, raw scaling gain, and headroom-normalized scaling
        gain. Rows are indexed by group, condition, N, and metric.
    """
    import numpy as np
    import pandas as pd

    output = []
    group_names = ["all", *sorted(prompt_frame["atomicity_bin"].unique())]
    for group_name in group_names:
        frame = (
            prompt_frame
            if group_name == "all"
            else prompt_frame[prompt_frame["atomicity_bin"] == group_name]
        )
        prompt_ids = sorted(frame["prompt_id"].unique())
        n_values = sorted(frame["n"].unique())
        conditions = sorted(frame["condition"].unique())
        by_condition_n = {
            (condition, n): (
                frame[(frame["condition"] == condition) & (frame["n"] == n)]
                .set_index("prompt_id")
                .loc[prompt_ids, "best_at_n"]
                .to_numpy()
            )
            for condition in conditions
            for n in n_values
        }
        rng = np.random.default_rng(seed)
        draws = rng.integers(0, len(prompt_ids), size=(replicates, len(prompt_ids)))
        bootstrap_means = {
            key: values[draws].mean(axis=1)
            for key, values in by_condition_n.items()
        }
        for condition in conditions:
            observed_b1 = by_condition_n[(condition, 1)].mean()
            bootstrap_b1 = bootstrap_means[(condition, 1)]
            for n in n_values:
                observed_best = by_condition_n[(condition, n)].mean()
                bootstrap_best = bootstrap_means[(condition, n)]
                observed_raw = observed_best - observed_b1
                bootstrap_raw = bootstrap_best - bootstrap_b1
                observed_normalized = observed_raw / (1.0 - observed_b1)
                bootstrap_normalized = bootstrap_raw / (1.0 - bootstrap_b1)
                for metric, estimate, bootstrap_values in (
                    ("best_at_n", observed_best, bootstrap_best),
                    ("raw_gain", observed_raw, bootstrap_raw),
                    (
                        "normalized_gain",
                        observed_normalized,
                        bootstrap_normalized,
                    ),
                ):
                    output.append(
                        {
                            "group": group_name,
                            "condition": condition,
                            "n": n,
                            "metric": metric,
                            "estimate": estimate,
                            "ci_low": np.percentile(bootstrap_values, 2.5),
                            "ci_high": np.percentile(bootstrap_values, 97.5),
                        }
                    )
    return pd.DataFrame(output)


def _bootstrap_marginal_intervals(
    prompt_frame: Any,
    replicates: int,
    seed: int,
) -> Any:
    """Compute prompt-bootstrap intervals for marginal doubling gains.

    Args:
        prompt_frame: Long-form DataFrame with one Best@N estimate per prompt,
            condition, and N.
        replicates: Number of bootstrap prompt resamples.
        seed: NumPy random seed controlling the resampled prompt indices.

    Returns:
        DataFrame with the observed mean and percentile 95% confidence interval
        for each condition and adjacent doubling transition.
    """
    import numpy as np
    import pandas as pd

    prompt_ids = sorted(prompt_frame["prompt_id"].unique())
    n_values = sorted(prompt_frame["n"].unique())
    transitions = _doubling_transitions(n_values)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(prompt_ids), size=(replicates, len(prompt_ids)))
    output = []
    for condition in sorted(prompt_frame["condition"].unique()):
        condition_frame = prompt_frame[prompt_frame["condition"] == condition]
        by_n = {
            n: (
                condition_frame[condition_frame["n"] == n]
                .set_index("prompt_id")
                .loc[prompt_ids, "best_at_n"]
                .to_numpy()
            )
            for n in n_values
        }
        for left, right in transitions:
            prompt_gains = by_n[right] - by_n[left]
            bootstrap_values = prompt_gains[draws].mean(axis=1)
            output.append(
                {
                    "condition": condition,
                    "from_n": left,
                    "to_n": right,
                    "transition": f"{left}->{right}",
                    "estimate": prompt_gains.mean(),
                    "ci_low": np.percentile(bootstrap_values, 2.5),
                    "ci_high": np.percentile(bootstrap_values, 97.5),
                }
            )
    return pd.DataFrame(output)


def _doubling_transitions(n_values: Sequence[int]) -> list[tuple[int, int]]:
    """Return available power-of-two compute-doubling transitions.

    Args:
        n_values: Available positive Best-of-N sample counts.

    Returns:
        Ordered ``(N, 2N)`` pairs whose endpoints are both available and whose
        lower endpoint is a power of two.
    """
    available = set(n_values)
    return [
        (left, 2 * left)
        for left in sorted(available)
        if left > 0
        and left & (left - 1) == 0
        and 2 * left in available
    ]


def _bootstrap_quantile_intervals(
    prompt_quantile_frame: Any,
    replicates: int,
    seed: int,
) -> Any:
    """Compute prompt-bootstrap intervals for mean within-prompt quantiles.

    Args:
        prompt_quantile_frame: Long-form DataFrame containing one within-prompt
            reward quantile per prompt, condition, and quantile level.
        replicates: Number of bootstrap prompt resamples.
        seed: NumPy random seed controlling the resampled prompt indices.

    Returns:
        DataFrame with observed means and percentile 95% confidence intervals
        for every condition and quantile level.
    """
    import numpy as np
    import pandas as pd

    prompt_ids = sorted(prompt_quantile_frame["prompt_id"].unique())
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(prompt_ids), size=(replicates, len(prompt_ids)))
    output = []
    for condition in sorted(prompt_quantile_frame["condition"].unique()):
        condition_frame = prompt_quantile_frame[
            prompt_quantile_frame["condition"] == condition
        ]
        for quantile in sorted(condition_frame["quantile"].unique()):
            values = (
                condition_frame[condition_frame["quantile"] == quantile]
                .set_index("prompt_id")
                .loc[prompt_ids, "score"]
                .to_numpy()
            )
            bootstrap_values = values[draws].mean(axis=1)
            output.append(
                {
                    "condition": condition,
                    "quantile": quantile,
                    "estimate": values.mean(),
                    "ci_low": np.percentile(bootstrap_values, 2.5),
                    "ci_high": np.percentile(bootstrap_values, 97.5),
                }
            )
    return pd.DataFrame(output)


def _condition_display_label(condition: str) -> str:
    """Return a concise plot label for one model condition.

    Args:
        condition: Condition identifier stored in the score records.

    Returns:
        Human-readable label that preserves unknown condition identifiers.
    """
    if condition == "base":
        return "Base SD3.5-M"
    if condition.startswith("qupo_step"):
        step = condition.removeprefix("qupo_step")
        if step.isdigit():
            return f"QUPO checkpoint {step}"
    return condition


def _difference_display_label(
    candidate_condition: str,
    baseline_condition: str = "base",
) -> str:
    """Return a compact candidate-minus-baseline axis label.

    Args:
        candidate_condition: Candidate identifier stored in score records.
        baseline_condition: Baseline identifier stored in score records.

    Returns:
        Short label suitable for repeated plot axes.
    """
    compact_labels = {
        "base": "base",
    }
    candidate_label = compact_labels.get(candidate_condition)
    if candidate_label is None:
        candidate_label = (
            "QUPO"
            if candidate_condition.startswith("qupo_step")
            else "Candidate"
        )
    baseline_label = compact_labels.get(baseline_condition)
    if baseline_label is None:
        baseline_label = (
            "QUPO"
            if baseline_condition.startswith("qupo_step")
            else "baseline"
        )
    return f"{candidate_label} − {baseline_label}"


def _write_analysis_plots(
    metrics: Any,
    quantiles: Any,
    marginal: Any,
    condition_intervals: Any,
    difference_intervals: Any,
    quantile_intervals: Any,
    marginal_intervals: Any,
    output_dir: Path,
) -> None:
    """Write styled analysis plots with bootstrap uncertainty bands.

    Args:
        metrics: Aggregate scaling metrics DataFrame.
        quantiles: Reward quantile DataFrame.
        marginal: Available doubling-gain DataFrame.
        condition_intervals: Per-condition percentile bootstrap intervals.
        difference_intervals: Paired candidate-minus-base bootstrap intervals.
        quantile_intervals: Bootstrap intervals for mean reward quantiles.
        marginal_intervals: Bootstrap intervals for marginal doubling gains.
        output_dir: Analysis output root.

    Returns:
        None.
    """
    import matplotlib.pyplot as plt

    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    plot_n_values = sorted(metrics["n"].unique())
    major_n_ticks = [
        n for n in plot_n_values if n & (n - 1) == 0
    ]

    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "semibold",
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "font.size": 10,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )
    condition_order = list(dict.fromkeys(metrics["condition"]))
    colors = ["#35618F", "#D67532"]
    markers = ["o", "s"]
    color_by_condition = {
        condition: colors[index % len(colors)]
        for index, condition in enumerate(condition_order)
    }
    marker_by_condition = {
        condition: markers[index % len(markers)]
        for index, condition in enumerate(condition_order)
    }
    label_by_condition = {
        condition: _condition_display_label(condition)
        for condition in condition_order
    }
    base_label = label_by_condition[condition_order[0]]
    candidate_label = label_by_condition[condition_order[1]]
    difference_label = _difference_display_label(
        condition_order[1],
        condition_order[0],
    )

    def style_axis(axis: Any) -> None:
        """Apply shared restrained styling to one Matplotlib axis.

        Args:
            axis: Matplotlib axis to style in place.

        Returns:
            None.
        """
        axis.grid(axis="y", color="#D9DDE3", linewidth=0.8, alpha=0.7)
        axis.set_axisbelow(True)
        axis.tick_params(length=0)

    def line_plot(
        frame: Any,
        y: str,
        ylabel: str,
        title: str,
        filename: str,
        difference_metric: str | None = None,
    ) -> None:
        """Render a scaling curve and optional tightly scaled paired-gap panel.

        Args:
            frame: Aggregate DataFrame containing ``condition``, ``n``, and ``y``.
            y: Metric column name.
            ylabel: Human-readable vertical-axis label.
            title: Figure title.
            filename: PNG filename beneath the plots directory.
            difference_metric: Optional paired-bootstrap metric to show beneath
                the absolute curves using its own y-axis scale.

        Returns:
            None.
        """
        if difference_metric is None:
            figure, axis = plt.subplots(figsize=(7.2, 4.6))
            difference_axis = None
        else:
            figure, (axis, difference_axis) = plt.subplots(
                2,
                1,
                figsize=(7.2, 6.8),
                sharex=True,
                gridspec_kw={"height_ratios": [2.4, 1.0]},
            )
        for condition in condition_order:
            group = frame[frame["condition"] == condition].sort_values("n")
            intervals = condition_intervals[
                (condition_intervals["group"] == "all")
                & (condition_intervals["condition"] == condition)
                & (condition_intervals["metric"] == y)
            ].sort_values("n")
            color = color_by_condition[condition]
            axis.fill_between(
                intervals["n"].to_numpy(),
                intervals["ci_low"].to_numpy(),
                intervals["ci_high"].to_numpy(),
                color=color,
                alpha=0.16,
                linewidth=0,
            )
            axis.plot(
                group["n"],
                group[y],
                color=color,
                marker=None,
                linewidth=2.3,
                label=label_by_condition.get(condition, condition),
            )
        axis.set_xscale("log", base=2)
        axis.set_xticks(major_n_ticks, labels=[str(n) for n in major_n_ticks])
        if difference_axis is None:
            axis.set_xlabel("Number of samples (N)")
        axis.set_ylabel(ylabel)
        axis.set_title(title, loc="left", pad=12)
        axis.legend(title="Mean with 95% bootstrap CI")
        style_axis(axis)
        if difference_axis is not None:
            difference_frame = difference_intervals[
                (difference_intervals["group"] == "all")
                & (difference_intervals["metric"] == difference_metric)
            ].sort_values("n")
            difference_axis.fill_between(
                difference_frame["n"].to_numpy(),
                difference_frame["ci_low"].to_numpy(),
                difference_frame["ci_high"].to_numpy(),
                color="#6B5B95",
                alpha=0.18,
                linewidth=0,
            )
            difference_axis.plot(
                difference_frame["n"],
                difference_frame["estimate"],
                color="#6B5B95",
                marker="o",
                linewidth=2.1,
                markersize=5,
                markeredgecolor="white",
                markeredgewidth=0.7,
            )
            difference_axis.axhline(
                0,
                color="#5D636D",
                linewidth=1,
                linestyle="--",
            )
            difference_axis.set_xscale("log", base=2)
            difference_axis.set_xticks(
                major_n_ticks,
                labels=[str(n) for n in major_n_ticks],
            )
            difference_axis.set_xlabel("Number of samples (N)")
            difference_axis.set_ylabel(difference_label)
            difference_axis.set_title(
                "Paired gap · independently scaled y-axis",
                loc="left",
                fontsize=11,
            )
            style_axis(difference_axis)
        figure.tight_layout()
        figure.savefig(plots_dir / filename, dpi=200, bbox_inches="tight")
        plt.close(figure)

    overall = metrics[metrics["group"] == "all"]
    line_plot(
        overall,
        "best_at_n",
        "Mean Soft-TIFA GM Best@N",
        "GenEval2 Best-of-N scaling",
        "best_at_n.png",
        difference_metric="best_at_n_difference",
    )
    line_plot(
        overall,
        "raw_gain",
        "Best@N − Best@1",
        "Raw test-time scaling gain",
        "scaling_gain.png",
    )
    line_plot(
        overall,
        "normalized_gain",
        "Headroom-normalized scaling gain",
        "Headroom-normalized test-time scaling",
        "normalized_scaling_gain.png",
    )

    figure, axes = plt.subplots(2, 2, figsize=(11, 8.2), sharex=True, sharey=False)
    for axis, (group_name, frame) in zip(
        axes.flat, metrics[metrics["group"] != "all"].groupby("group")
    ):
        for condition in condition_order:
            condition_frame = frame[
                frame["condition"] == condition
            ].sort_values("n")
            intervals = condition_intervals[
                (condition_intervals["group"] == group_name)
                & (condition_intervals["condition"] == condition)
                & (condition_intervals["metric"] == "best_at_n")
            ].sort_values("n")
            color = color_by_condition[condition]
            axis.fill_between(
                intervals["n"].to_numpy(),
                intervals["ci_low"].to_numpy(),
                intervals["ci_high"].to_numpy(),
                color=color,
                alpha=0.16,
                linewidth=0,
            )
            axis.plot(
                condition_frame["n"],
                condition_frame["best_at_n"],
                color=color,
                marker=None,
                linewidth=2.1,
                label=label_by_condition.get(condition, condition),
            )
        axis.set_xscale("log", base=2)
        axis.set_title(f"Atomicity {group_name}", loc="left")
        axis.set_xticks(major_n_ticks, labels=[str(n) for n in major_n_ticks])
        group_intervals = condition_intervals[
            (condition_intervals["group"] == group_name)
            & (condition_intervals["metric"] == "best_at_n")
        ]
        lower = float(group_intervals["ci_low"].min())
        upper = float(group_intervals["ci_high"].max())
        padding = max(0.02, 0.04 * (upper - lower))
        axis.set_ylim(lower - padding, upper + padding)
        style_axis(axis)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        ncol=len(condition_order),
        bbox_to_anchor=(0.5, 1.01),
        title="Mean with 95% bootstrap CI",
    )
    figure.suptitle(
        "GenEval2 Best-of-N scaling by prompt atomicity · panel-specific y-axes",
        x=0.08,
        y=1.04,
        ha="left",
        fontsize=14,
        fontweight="semibold",
    )
    figure.supxlabel("Number of samples (N)")
    figure.supylabel("Mean Soft-TIFA GM Best@N")
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    figure.savefig(
        plots_dir / "best_at_n_by_atomicity.png",
        dpi=200,
        bbox_inches="tight",
    )
    plt.close(figure)

    figure, axes = plt.subplots(2, 2, figsize=(11, 8.2), sharex=True, sharey=False)
    atomicity_differences = difference_intervals[
        (difference_intervals["group"] != "all")
        & (difference_intervals["metric"] == "best_at_n_difference")
    ]
    for axis, (group_name, frame) in zip(
        axes.flat,
        atomicity_differences.groupby("group"),
    ):
        frame = frame.sort_values("n")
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
            marker="o",
            linewidth=2.1,
            markersize=5,
            markeredgecolor="white",
            markeredgewidth=0.7,
        )
        axis.axhline(0, color="#5D636D", linewidth=1, linestyle="--")
        axis.set_xscale("log", base=2)
        axis.set_xticks(major_n_ticks, labels=[str(n) for n in major_n_ticks])
        axis.set_title(f"Atomicity {group_name}", loc="left")
        lower = min(0.0, float(frame["ci_low"].min()))
        upper = max(0.0, float(frame["ci_high"].max()))
        padding = max(0.005, 0.08 * (upper - lower))
        axis.set_ylim(lower - padding, upper + padding)
        style_axis(axis)
    figure.suptitle(
        "Zoomed paired Best@N gaps by prompt atomicity",
        x=0.08,
        y=1.01,
        ha="left",
        fontsize=14,
        fontweight="semibold",
    )
    figure.supxlabel("Number of samples (N)", y=0.045)
    figure.supylabel(f"{difference_label} Best@N")
    figure.text(
        0.5,
        0.012,
        f"Positive favors {candidate_label}; negative favors {base_label}.",
        ha="center",
        fontsize=9,
        color="#5D636D",
    )
    figure.tight_layout(rect=(0, 0.075, 1, 0.97))
    figure.savefig(
        plots_dir / "best_at_n_difference_by_atomicity.png",
        dpi=200,
        bbox_inches="tight",
    )
    plt.close(figure)

    paired_metrics = [
        ("best_at_n_difference", "Best@N difference"),
        ("raw_gain_difference", "Raw-gain difference"),
        ("normalized_gain_difference", "Normalized-gain difference"),
    ]
    figure, axes = plt.subplots(1, 3, figsize=(13.2, 4), sharex=True)
    overall_differences = difference_intervals[
        difference_intervals["group"] == "all"
    ]
    for axis, (metric, title) in zip(axes, paired_metrics):
        frame = overall_differences[
            overall_differences["metric"] == metric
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
            marker="o",
            linewidth=2.2,
            markersize=5.5,
            markeredgecolor="white",
            markeredgewidth=0.7,
        )
        axis.axhline(0, color="#5D636D", linewidth=1, linestyle="--")
        axis.set_xscale("log", base=2)
        axis.set_xticks(major_n_ticks, labels=[str(n) for n in major_n_ticks])
        axis.set_xlabel("Number of samples (N)")
        axis.set_title(title, loc="left")
        style_axis(axis)
    axes[0].set_ylabel(difference_label)
    figure.suptitle(
        "Paired model differences with 95% bootstrap confidence intervals",
        x=0.055,
        ha="left",
        fontsize=14,
        fontweight="semibold",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.93))
    figure.savefig(
        plots_dir / "paired_differences.png",
        dpi=200,
        bbox_inches="tight",
    )
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(7.2, 4.6))
    for condition in condition_order:
        frame = quantiles[quantiles["condition"] == condition]
        intervals = quantile_intervals[
            quantile_intervals["condition"] == condition
        ].sort_values("quantile")
        color = color_by_condition[condition]
        axis.fill_between(
            intervals["quantile"].to_numpy(),
            intervals["ci_low"].to_numpy(),
            intervals["ci_high"].to_numpy(),
            color=color,
            alpha=0.16,
            linewidth=0,
        )
        axis.plot(
            frame["quantile"],
            frame["score"],
            color=color,
            marker=marker_by_condition[condition],
            linewidth=2.3,
            markersize=6,
            markeredgecolor="white",
            markeredgewidth=0.8,
            label=label_by_condition.get(condition, condition),
        )
    axis.set_xlabel("Within-prompt reward quantile")
    axis.set_ylabel("Mean Soft-TIFA GM")
    axis.set_title("Within-prompt reward distribution", loc="left", pad=12)
    axis.legend(title="Mean with 95% bootstrap CI")
    style_axis(axis)
    figure.tight_layout()
    figure.savefig(
        plots_dir / "reward_quantiles.png",
        dpi=200,
        bbox_inches="tight",
    )
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(7.5, 4.6))
    labels = list(dict.fromkeys(marginal["transition"]))
    x_positions = list(range(len(labels)))
    width = 0.35
    for offset, condition in enumerate(condition_order):
        frame = marginal[marginal["condition"] == condition]
        intervals = marginal_intervals[
            marginal_intervals["condition"] == condition
        ].set_index("transition")
        values = [
            float(frame.loc[frame["transition"] == label, "marginal_gain"].iloc[0])
            for label in labels
        ]
        lower_errors = [
            value - float(intervals.loc[label, "ci_low"])
            for label, value in zip(labels, values)
        ]
        upper_errors = [
            float(intervals.loc[label, "ci_high"]) - value
            for label, value in zip(labels, values)
        ]
        axis.bar(
            [x + (offset - 0.5) * width for x in x_positions],
            values,
            width=width,
            color=color_by_condition[condition],
            alpha=0.9,
            yerr=[lower_errors, upper_errors],
            capsize=3,
            error_kw={"elinewidth": 1, "capthick": 1},
            label=label_by_condition.get(condition, condition),
        )
    axis.set_xticks(x_positions, labels=labels)
    axis.set_xlabel("Compute transition")
    axis.set_ylabel("Marginal Best@N gain")
    axis.set_title("Return from each doubling of inference compute", loc="left", pad=12)
    axis.legend(title="Mean with 95% bootstrap CI")
    style_axis(axis)
    figure.tight_layout()
    figure.savefig(
        plots_dir / "marginal_gain.png",
        dpi=200,
        bbox_inches="tight",
    )
    plt.close(figure)


def _write_linear_best_at_n_plot(
    metrics: Any,
    output_dir: Path,
    condition_labels: Mapping[str, str] | None = None,
    condition_order: Sequence[str] | None = None,
) -> None:
    """Write a non-logarithmic Best-of-N comparison plot.

    Args:
        metrics: Aggregate scaling metrics DataFrame containing ``group``,
            ``condition``, ``n``, and ``best_at_n`` columns.
        output_dir: Analysis output root beneath which ``plots/`` is created.
        condition_labels: Optional human-readable labels keyed by condition
            identifier. Missing entries use the standard display-label helper.
        condition_order: Optional condition identifiers in the order they
            should be plotted. Defaults to first appearance in ``metrics``.

    Returns:
        None. ``plots/best_at_n_linear.png`` is written at 200 DPI.

    Raises:
        ValueError: If overall metrics contain fewer than two conditions or do
            not span a positive Best-of-N range.
    """
    import matplotlib.pyplot as plt

    overall = metrics[metrics["group"] == "all"].copy()
    ordered_conditions = (
        list(condition_order)
        if condition_order is not None
        else list(dict.fromkeys(overall["condition"]))
    )
    if len(ordered_conditions) < 2:
        raise ValueError(
            "Linear Best-of-N comparison requires at least two conditions"
        )
    available_conditions = set(overall["condition"])
    missing_conditions = [
        condition
        for condition in ordered_conditions
        if condition not in available_conditions
    ]
    if missing_conditions:
        raise ValueError(
            "Linear Best-of-N comparison is missing conditions: "
            + ", ".join(missing_conditions)
        )
    maximum_n = int(overall["n"].max())
    if maximum_n < 1:
        raise ValueError(f"Best-of-N range must be positive, got {maximum_n}")

    labels = condition_labels or {}
    colors = ["#35618F", "#D67532", "#6B5B95", "#438A6C"]
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "semibold",
            "font.size": 10,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )
    figure, axis = plt.subplots(figsize=(8.2, 5.0))
    for index, condition in enumerate(ordered_conditions):
        frame = overall[overall["condition"] == condition].sort_values("n")
        axis.plot(
            frame["n"],
            frame["best_at_n"],
            color=colors[index % len(colors)],
            linewidth=2.4,
            label=labels.get(condition, _condition_display_label(condition)),
        )
    axis.set_xlim(1, maximum_n)
    axis.set_xlabel("Number of samples (N)")
    axis.set_ylabel("Mean Soft-TIFA GM Best@N")
    axis.set_title("GenEval2 Best-of-N scaling", loc="left", pad=12)
    axis.grid(axis="y", color="#D9DDE3", linewidth=0.8, alpha=0.7)
    axis.set_axisbelow(True)
    axis.tick_params(length=0)
    axis.legend()
    figure.tight_layout()
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        plots_dir / "best_at_n_linear.png",
        dpi=200,
        bbox_inches="tight",
    )
    plt.close(figure)


def run_analyze(args: argparse.Namespace) -> None:
    """Analyze paired base/adapter scores and write curves, CIs, and plots.

    Args:
        args: ``analyze`` CLI arguments. Production analysis supports up to
            128 samples per prompt; smaller values are supported for smoke tests.

    Returns:
        None. Analysis artifacts are written under ``output_dir``.
    """
    import numpy as np
    import pandas as pd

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
    for prompt_id in base_grouped:
        base_metadata = (
            base_grouped[prompt_id][0]["prompt"],
            int(base_grouped[prompt_id][0]["atom_count"]),
        )
        candidate_metadata = (
            candidate_grouped[prompt_id][0]["prompt"],
            int(candidate_grouped[prompt_id][0]["atom_count"]),
        )
        if base_metadata != candidate_metadata:
            raise ValueError(
                f"Base/candidate metadata mismatch for prompt {prompt_id}"
            )

    prompt_rows = _prompt_curve_rows(base_condition, base_grouped, n_values)
    prompt_rows += _prompt_curve_rows(
        candidate_condition, candidate_grouped, n_values
    )
    prompt_frame = pd.DataFrame(prompt_rows)
    metrics = _aggregate_curves(prompt_frame)

    marginal_rows = []
    available_transitions = _doubling_transitions(n_values)
    overall = metrics[metrics["group"] == "all"]
    for condition, frame in overall.groupby("condition"):
        indexed = frame.set_index("n")
        for left, right in available_transitions:
            marginal_rows.append(
                {
                    "condition": condition,
                    "from_n": left,
                    "to_n": right,
                    "transition": f"{left}->{right}",
                    "marginal_gain": (
                        indexed.loc[right, "best_at_n"]
                        - indexed.loc[left, "best_at_n"]
                    ),
                }
            )
    marginal = pd.DataFrame(marginal_rows)

    prompt_quantile_rows = []
    for condition, grouped in (
        (base_condition, base_grouped),
        (candidate_condition, candidate_grouped),
    ):
        for prompt_id, prompt_rows_ in grouped.items():
            rewards = [
                float(row["soft_tifa_gm"]) for row in prompt_rows_
            ]
            for quantile in (0.5, 0.75, 0.9, 0.95):
                prompt_quantile_rows.append(
                    {
                        "condition": condition,
                        "prompt_id": prompt_id,
                        "quantile": quantile,
                        "score": float(np.quantile(rewards, quantile)),
                    }
                )
    prompt_quantile_frame = pd.DataFrame(prompt_quantile_rows)
    quantiles = (
        prompt_quantile_frame.groupby(
            ["condition", "quantile"],
            as_index=False,
        )["score"]
        .mean()
        .sort_values(["condition", "quantile"])
    )
    bootstrap = _bootstrap_differences(
        prompt_frame,
        base_condition,
        candidate_condition,
        args.bootstrap_replicates,
        args.bootstrap_seed,
    )
    condition_intervals = _bootstrap_condition_intervals(
        prompt_frame,
        args.bootstrap_replicates,
        args.bootstrap_seed,
    )
    quantile_intervals = _bootstrap_quantile_intervals(
        prompt_quantile_frame,
        args.bootstrap_replicates,
        args.bootstrap_seed,
    )
    marginal_intervals = _bootstrap_marginal_intervals(
        prompt_frame,
        args.bootstrap_replicates,
        args.bootstrap_seed,
    )
    distribution_analysis = analyze_paired_distributions(
        base_grouped,
        candidate_grouped,
        GENEVAL_ANALYSIS_REWARDS,
        _geneval_analysis_reward,
        n_values,
        args.bootstrap_replicates,
        args.bootstrap_seed,
    )
    composition_patterns = pd.DataFrame(
        _geneval_pattern_rows(base_condition, base_grouped)
        + _geneval_pattern_rows(candidate_condition, candidate_grouped)
    )
    composition_pattern_intervals = (
        _bootstrap_geneval_pattern_differences(
            composition_patterns,
            base_condition,
            candidate_condition,
            args.bootstrap_replicates,
            args.bootstrap_seed,
        )
    )

    output_dir = Path(args.output_dir)
    metrics_dir = output_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    prompt_frame.to_csv(metrics_dir / "per_prompt_best_at_n.csv", index=False)
    metrics.to_csv(metrics_dir / "scaling_metrics.csv", index=False)
    metrics[metrics["group"] != "all"].to_csv(
        metrics_dir / "atomicity_metrics.csv", index=False
    )
    marginal.to_csv(metrics_dir / "marginal_gain.csv", index=False)
    quantiles.to_csv(metrics_dir / "reward_quantiles.csv", index=False)
    bootstrap.to_csv(metrics_dir / "paired_bootstrap_ci.csv", index=False)
    condition_intervals.to_csv(
        metrics_dir / "condition_bootstrap_ci.csv",
        index=False,
    )
    quantile_intervals.to_csv(
        metrics_dir / "quantile_bootstrap_ci.csv",
        index=False,
    )
    marginal_intervals.to_csv(
        metrics_dir / "marginal_bootstrap_ci.csv",
        index=False,
    )
    distribution_artifacts = write_distribution_analysis(
        distribution_analysis,
        output_dir,
    )
    distribution_analysis.transfer_metrics.to_csv(
        metrics_dir / "composition_atom_analysis.csv",
        index=False,
    )
    composition_patterns.to_csv(
        metrics_dir / "composition_pattern_analysis.csv",
        index=False,
    )
    composition_pattern_intervals.to_csv(
        metrics_dir / "composition_pattern_bootstrap_ci.csv",
        index=False,
    )
    distribution_artifacts.extend(
        (
            "metrics/composition_atom_analysis.csv",
            "metrics/composition_pattern_analysis.csv",
            "metrics/composition_pattern_bootstrap_ci.csv",
        )
    )
    _write_analysis_plots(
        metrics,
        quantiles,
        marginal,
        condition_intervals,
        bootstrap,
        quantile_intervals,
        marginal_intervals,
        output_dir,
    )
    _write_linear_best_at_n_plot(
        metrics,
        output_dir,
        condition_order=(base_condition, candidate_condition),
    )
    atomic_write_json(
        output_dir / "analysis_manifest.json",
        {
            "configuration": {
                "base_scores_sha256": sha256_file(args.base_scores),
                "candidate_scores_sha256": sha256_file(
                    args.candidate_scores
                ),
                "base_condition": base_condition,
                "candidate_condition": candidate_condition,
                "samples_per_prompt": args.samples_per_prompt,
                "n_values": n_values,
                "reward_metrics": list(GENEVAL_ANALYSIS_REWARDS),
                "hard_atom_threshold": GENEVAL_HARD_THRESHOLD,
                "bootstrap_replicates": args.bootstrap_replicates,
                "bootstrap_seed": args.bootstrap_seed,
            },
            "artifacts": {
                "distribution_analysis": distribution_artifacts,
            },
            "source_git_commit": _git_commit(
                Path(__file__).resolve().parents[2]
            ),
            "command": sys.argv,
        },
    )

    overall_table = overall[
        ["condition", "n", "best_at_n", "raw_gain", "normalized_gain"]
    ]
    table_lines = [
        "| condition | N | Best@N | raw gain | normalized gain |",
        "|---|---:|---:|---:|---:|",
    ]
    table_lines.extend(
        "| {condition} | {n} | {best_at_n:.6f} | {raw_gain:.6f} | "
        "{normalized_gain:.6f} |".format(**row)
        for row in overall_table.to_dict(orient="records")
    )
    bootstrap_labels = {
        "best_at_n_difference": "B_N(candidate) - B_N(base)",
        "raw_gain_difference": "D_N",
        "normalized_gain_difference": "D_N(normalized)",
    }
    overall_bootstrap = bootstrap[bootstrap["group"] == "all"].copy()
    overall_bootstrap["metric"] = overall_bootstrap["metric"].map(
        bootstrap_labels
    )
    bootstrap_table_lines = [
        "| N | metric | estimate | 95% CI low | 95% CI high |",
        "|---:|---|---:|---:|---:|",
    ]
    bootstrap_table_lines.extend(
        "| {n} | {metric} | {estimate:.6f} | {ci_low:.6f} | "
        "{ci_high:.6f} |".format(**row)
        for row in overall_bootstrap.to_dict(orient="records")
    )
    summary_lines = [
        "# GenEval2 Test-Time Scaling Summary",
        "",
        f"- Base condition: `{base_condition}`",
        f"- Candidate condition: `{candidate_condition}`",
        f"- Prompts: {len(base_grouped)}",
        f"- Samples per prompt: {args.samples_per_prompt}",
        f"- Paired bootstrap replicates: {args.bootstrap_replicates}",
        "",
        "## Overall metrics",
        "",
        *table_lines,
        "",
        "## Overall paired 95% bootstrap confidence intervals",
        "",
        "All differences are candidate minus base and resample the same prompt "
        "indices for both conditions.",
        "",
        *bootstrap_table_lines,
        "",
        "Interpret model differences using `paired_bootstrap_ci.csv`, especially "
        "the normalized-gain differences and high-atomicity groups.",
        "",
        "Distributional transfer, centered upper-tail shifts, exact rank-band "
        "contributions, base-difficulty quintiles, and marginal-versus-joint "
        "atom rewards are reported in the additional metrics CSVs.",
    ]
    (output_dir / "summary.md").write_text(
        "\n".join(summary_lines) + "\n", encoding="utf-8"
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the stage-based command-line parser.

    Returns:
        Configured top-level parser with generation, evaluation, verification,
        and analysis subcommands.
    """
    parser = argparse.ArgumentParser(
        description="Reproducible GenEval2 test-time scaling for SD3.5-M"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate = subparsers.add_parser("generate", help="Generate SD3.5-M images")
    generate.add_argument("--condition", required=True)
    generate.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    generate.add_argument("--base-revision")
    generate.add_argument("--adapter")
    generate.add_argument("--adapter-revision")
    generate.add_argument("--benchmark-data", required=True)
    generate.add_argument("--output-dir", required=True)
    generate.add_argument("--prompt-limit", type=int)
    generate.add_argument("--samples-per-prompt", type=int, default=128)
    generate.add_argument("--batch-size", type=int, default=1)
    generate.add_argument("--seed", type=int, default=12345)
    generate.add_argument("--guidance-scale", type=float, default=4.5)
    generate.set_defaults(function=run_generate)

    evaluate = subparsers.add_parser("evaluate", help="Run Soft-TIFA GM")
    evaluate.add_argument("--generation-dir", required=True)
    evaluate.add_argument("--benchmark-data", required=True)
    evaluate.add_argument("--output-dir", required=True)
    evaluate.add_argument("--prompt-limit", type=int)
    evaluate.add_argument("--qwen-model", default=DEFAULT_QWEN_MODEL)
    evaluate.add_argument("--qwen-revision")
    evaluate.set_defaults(function=run_evaluate)

    verify = subparsers.add_parser(
        "verify", help="Compare one score against official GenEval2 output"
    )
    verify.add_argument("--scores", required=True)
    verify.add_argument("--official-scores", required=True)
    verify.add_argument("--prompt-id", type=int, required=True)
    verify.add_argument("--sample-idx", type=int, required=True)
    verify.add_argument("--tolerance", type=float, default=1e-6)
    verify.set_defaults(function=run_verify)

    analyze = subparsers.add_parser("analyze", help="Analyze paired Best-of-N")
    analyze.add_argument("--base-scores", required=True)
    analyze.add_argument("--candidate-scores", required=True)
    analyze.add_argument("--output-dir", required=True)
    analyze.add_argument("--samples-per-prompt", type=int, default=128)
    analyze.add_argument("--bootstrap-replicates", type=int, default=2000)
    analyze.add_argument("--bootstrap-seed", type=int, default=20260825)
    analyze.set_defaults(function=run_analyze)
    return parser


def main() -> None:
    """Parse CLI arguments and dispatch the selected experiment stage.

    Returns:
        None.
    """
    args = build_parser().parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
