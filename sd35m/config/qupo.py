"""Public SD3.5-M configurations for Quantile Utility Policy Optimization."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import ml_collections


_BASE_PATH = Path(__file__).with_name("base.py")
_BASE_SPEC = importlib.util.spec_from_file_location("qupo_sd35m_base", _BASE_PATH)
if _BASE_SPEC is None or _BASE_SPEC.loader is None:
    raise ImportError(f"Could not load base configuration from {_BASE_PATH}")
_BASE_MODULE = importlib.util.module_from_spec(_BASE_SPEC)
_BASE_SPEC.loader.exec_module(_BASE_MODULE)


def _training_world_size() -> int:
    """Resolve the distributed world size used to build the training schedule.

    ``accelerate launch`` exports ``WORLD_SIZE`` in every worker before loading
    this configuration. ``QUPO_WORLD_SIZE`` is an explicit override for config
    inspection or non-Accelerate launchers, and 32 retains the paper setting
    when neither variable is present.

    Returns:
        Positive number of training processes participating in data parallelism.

    Raises:
        ValueError: If the selected environment variable is not a positive
            integer.
    """
    raw_world_size = os.environ.get(
        "QUPO_WORLD_SIZE",
        os.environ.get("WORLD_SIZE", "32"),
    )
    try:
        world_size = int(raw_world_size)
    except ValueError as error:
        raise ValueError(
            f"Training world size must be an integer, got {raw_world_size!r}"
        ) from error
    if world_size <= 0:
        raise ValueError(
            f"Training world size must be positive, got {world_size}"
        )
    return world_size


def _batches_for_prompt_groups(
    world_size: int,
    per_device_batch_size: int,
    group_size: int,
    target_prompt_groups: int,
) -> int:
    """Compute batches that preserve a fixed number of prompt groups per epoch.

    Args:
        world_size: Number of distributed data-parallel processes.
        per_device_batch_size: Number of generated images per process and batch.
        group_size: Number of rollouts generated for each distinct prompt.
        target_prompt_groups: Required distinct prompt groups in one epoch.

    Returns:
        Positive even number of sampling batches that produces exactly
        ``target_prompt_groups * group_size`` images globally.

    Raises:
        ValueError: If the world size cannot form complete prompt groups, does
            not divide the target epoch size, or yields an odd batch count that
            is incompatible with the released gradient-accumulation schedule.
    """
    global_batch_size = world_size * per_device_batch_size
    if global_batch_size % group_size:
        raise ValueError(
            "QUPO requires complete prompt groups in every distributed batch: "
            f"world_size({world_size}) * per_device_batch_size"
            f"({per_device_batch_size}) must be divisible by "
            f"group_size({group_size})."
        )
    groups_per_batch = global_batch_size // group_size
    if target_prompt_groups % groups_per_batch:
        raise ValueError(
            f"{target_prompt_groups} prompt groups per epoch cannot be divided "
            f"across {groups_per_batch} groups per batch."
        )
    num_batches = target_prompt_groups // groups_per_batch
    if num_batches <= 0 or num_batches % 2:
        raise ValueError(
            "The released optimizer schedule requires a positive even number "
            f"of sampling batches, got {num_batches}."
        )
    return num_batches


def _build_sd35m_config(
    dataset_name: str,
    prompt_fn: str,
    reward_name: str,
    test_batch_size: int,
    beta: float,
) -> ml_collections.ConfigDict:
    """Build the shared SD3.5-M training configuration.

    Args:
        dataset_name: Directory name under ``dataset/`` containing the training
            and evaluation prompts.
        prompt_fn: Dataset adapter selected by ``scripts/train_sd3.py``.
        reward_name: Reward factory key consumed by
            ``flow_grpo.rewards.multi_score``.
        test_batch_size: Per-device evaluation batch size.
        beta: KL regularization coefficient used during policy optimization.

    Returns:
        A complete ``ml_collections.ConfigDict`` matching the SD3.5-M
        experiments reported in the paper before QUPO is enabled. The sampling
        schedule adapts to the launch world size while preserving 48 prompt
        groups and 24 rollouts per group in every epoch.
    """
    world_size = _training_world_size()
    config = _BASE_MODULE.get_config()
    config.expected_world_size = world_size
    config.dataset = os.path.join(os.getcwd(), "dataset", dataset_name)
    config.pretrained.model = "stabilityai/stable-diffusion-3.5-medium"

    config.seed = 42
    config.mixed_precision = "fp16"
    config.allow_tf32 = True
    config.use_lora = True

    config.sample.num_steps = 10
    config.sample.eval_num_steps = 40
    config.sample.guidance_scale = 4.5
    config.sample.eval_guidance_scale = 4.5
    config.sample.train_batch_size = 9
    config.sample.num_image_per_prompt = 24
    config.sample.num_batches_per_epoch = _batches_for_prompt_groups(
        world_size=world_size,
        per_device_batch_size=config.sample.train_batch_size,
        group_size=config.sample.num_image_per_prompt,
        target_prompt_groups=48,
    )
    config.sample.test_batch_size = test_batch_size
    config.sample.global_std = True
    config.sample.same_latent = False
    config.sample.noise_level = 0.7
    config.sample.sde_window_size = 2
    config.sample.sde_window_range = (0, 10)

    config.resolution = 512
    config.train.batch_size = config.sample.train_batch_size
    config.train.gradient_accumulation_steps = (
        config.sample.num_batches_per_epoch // 2
    )
    config.train.num_inner_epochs = 1
    config.train.timestep_fraction = 0.99
    config.train.learning_rate = 3e-4
    config.train.adam_beta1 = 0.9
    config.train.adam_beta2 = 0.999
    config.train.adam_weight_decay = 1e-4
    config.train.adam_epsilon = 1e-8
    config.train.max_grad_norm = 1.0
    config.train.use_8bit_adam = False
    config.train.cfg = True
    config.train.adv_clip_max = 5
    config.train.clip_range = 1e-4
    config.train.clip_range_lt = 1e-4
    config.train.clip_range_gt = 1e-4
    config.train.beta = beta
    config.train.ema = True

    config.save_freq = 25
    config.eval_freq = 25
    config.save_dir = f"logs/{dataset_name}/sd3.5-M"
    config.reward_fn = {reward_name: 1.0}
    config.prompt_fn = prompt_fn
    config.per_prompt_stat_tracking = True
    return config


def _enable_qupo(
    config: ml_collections.ConfigDict,
) -> ml_collections.ConfigDict:
    """Enable the best run's unnormalized multi-budget QUPO objective.

    Args:
        config: SD3.5-M training configuration produced by
            ``_build_sd35m_config``.

    Returns:
        The same configuration with QUPO enabled for budgets one through
        sixteen and objective weights ``q_k = k**-0.5``.
    """
    config.train.advantage_type = "qupo"
    config.train.qupo_T = 16
    config.train.qupo_normalize_weights = False
    config.train.qupo_advantage_scale = 1.0
    config.train.qupo_alpha = -0.5
    config.train.qupo_single_k = 0
    return config


def geneval_sd3_qupo() -> ml_collections.ConfigDict:
    """Return the paper's SD3.5-M QUPO configuration for GenEval training.

    Returns:
        A world-size-aware configuration using 48 groups of 24 generations per
        epoch, the local GenEval reward service, learning rate ``3e-4``, KL
        coefficient ``beta=0.04``, and unnormalized QUPO budgets one through
        sixteen with ``alpha=-0.5``.
    """
    return _enable_qupo(
        _build_sd35m_config(
            dataset_name="geneval",
            prompt_fn="geneval",
            reward_name="geneval",
            test_batch_size=14,
            beta=0.04,
        )
    )


def get_config(
    name: str = "geneval_sd3_qupo",
) -> ml_collections.ConfigDict:
    """Resolve the public GenEval QUPO configuration for ``ml_collections``.

    Args:
        name: Configuration entrypoint requested after the colon in
            ``config/qupo.py:<name>``. The public release intentionally
            supports only ``geneval_sd3_qupo``.

    Returns:
        A complete SD3.5-M GenEval QUPO training configuration. It defaults to
        the paper's 32-GPU schedule when loaded outside a distributed launcher.

    Raises:
        ValueError: If ``name`` requests an unsupported training entrypoint.
    """
    if name != "geneval_sd3_qupo":
        raise ValueError(
            "Unsupported QUPO configuration "
            f"{name!r}; expected 'geneval_sd3_qupo'."
        )
    return geneval_sd3_qupo()
