import numpy as np
from collections import deque
import torch

from flow_grpo.qupo import compute_qupo_advantage


def pad_training_mask(mask, num_batches):
    """Pad a local rollout-selection mask to a safe distributed batch count.

    Zero-advantage rollouts are normally removed before policy optimization.
    A rank can nevertheless receive only zero-advantage rollouts, especially
    when a discrete reward assigns the same value to every sample in several
    prompt groups. Distributed training still requires every rank to execute
    the same number of optimizer microbatches, so this function re-enables
    enough zero-advantage entries to select at least one sample per batch and
    to make the selected count divisible by ``num_batches``.

    Args:
        mask: One-dimensional boolean ``torch.Tensor`` of shape ``[N]`` where
            ``True`` marks a rollout retained for local training.
        num_batches: Positive number of synchronized training batches each
            rank must execute.

    Returns:
        A cloned boolean tensor of shape ``[N]``. Its number of ``True``
        entries is at least ``num_batches`` and divisible by ``num_batches``.

    Raises:
        TypeError: If ``mask`` is not a boolean ``torch.Tensor``.
        ValueError: If the mask is not one-dimensional, ``num_batches`` is not
            positive, or ``N`` cannot supply one sample per batch.
    """
    if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool:
        raise TypeError("mask must be a boolean torch.Tensor")
    if mask.ndim != 1:
        raise ValueError(f"mask must be one-dimensional, got shape {tuple(mask.shape)}")
    if num_batches < 1:
        raise ValueError(f"num_batches must be positive, got {num_batches}")
    if mask.numel() < num_batches:
        raise ValueError(
            f"Need at least {num_batches} local rollouts, got {mask.numel()}"
        )

    padded = mask.clone()
    selected = int(padded.sum().item())
    target = max(selected, num_batches)
    target = ((target + num_batches - 1) // num_batches) * num_batches
    if target > padded.numel():
        raise ValueError(
            f"Cannot pad {selected} selected rollouts to a multiple of "
            f"{num_batches} with only {padded.numel()} local rollouts"
        )

    num_to_enable = target - selected
    if num_to_enable:
        false_indices = torch.where(~padded)[0]
        random_order = torch.randperm(
            len(false_indices), device=false_indices.device
        )
        padded[false_indices[random_order[:num_to_enable]]] = True
    return padded


class PerPromptStatTracker:
    def __init__(self, global_std=False):
        self.global_std = global_std
        self.stats = {}
        self.history_prompts = set()

    def update(
        self,
        prompts,
        rewards,
        advantage_type="grpo",
        qupo_T=16,
        qupo_normalize_weights=False,
        qupo_advantage_scale=1.0,
        qupo_alpha=-1.0,
        expected_group_size=None,
        qupo_single_k=0,
    ):
        """Compute per-prompt group advantages from gathered rewards.

        Args:
            prompts: Prompt strings of length ``N``, already gathered across
                processes so each prompt's full group is present.
            rewards: Array of shape ``[N]`` or ``[N, num_timesteps]``. When
                2-D, column 0 is treated as the scalar terminal reward.
            advantage_type: Advantage estimator. ``"grpo"`` is group mean/std
                normalization (default). ``"qupo"`` is the QUPO multi-budget
                advantage. ``"rwr"``, ``"sft"``, and ``"dpo"`` retain their
                existing semantics.
            qupo_T: Largest inference budget optimized by QUPO. It is clamped
                to ``G - 1`` and used only for ``advantage_type="qupo"``.
            qupo_normalize_weights: Whether to normalize QUPO's effective
                objective weights to average one.
            qupo_advantage_scale: Extra global multiplier applied to QUPO
                advantages.
            qupo_alpha: Exponent in the QUPO objective weights
                ``q_k = k**alpha``. The default ``-1`` gives ``q_k=1/k``.
            expected_group_size: Required rollout count for each QUPO prompt
                group. Mismatched groups raise instead of silently optimizing
                a different objective.
            qupo_single_k: Single inference budget to retain. ``0`` keeps the
                mixture from 1 through ``qupo_T``.

        Returns:
            advantages: Array with the same shape as ``rewards``. For QUPO,
                scalar ``A_i`` is broadcast across the timestep axis when
                ``rewards`` is 2-D.
        """
        prompts = np.array(prompts)
        rewards = np.array(rewards, dtype=np.float64)
        unique = np.unique(prompts)
        advantages = np.empty_like(rewards)*0.0
        for prompt in unique:
            prompt_rewards = rewards[prompts == prompt]
            if prompt not in self.stats:
                self.stats[prompt] = []
            self.stats[prompt].extend(prompt_rewards)
            self.history_prompts.add(hash(prompt))  # Add hash of prompt to history_prompts
        for prompt in unique:
            self.stats[prompt] = np.stack(self.stats[prompt])
            prompt_rewards = rewards[prompts == prompt]  # Fix: Recalculate prompt_rewards for each prompt
            mean = np.mean(self.stats[prompt], axis=0, keepdims=True)
            if self.global_std:
                std = np.std(rewards, axis=0, keepdims=True) + 1e-4  # Use global std of all rewards
            else:
                std = np.std(self.stats[prompt], axis=0, keepdims=True) + 1e-4
            if advantage_type == "grpo":
                advantages[prompts == prompt] = (prompt_rewards - mean) / std
            elif advantage_type == "qupo":
                scalar_rewards = (
                    prompt_rewards[:, 0] if prompt_rewards.ndim > 1 else prompt_rewards
                )
                if (
                    expected_group_size is not None
                    and len(scalar_rewards) != expected_group_size
                ):
                    raise ValueError(
                        f"Expected {expected_group_size} rollouts for QUPO "
                        f"group {prompt!r}, got {len(scalar_rewards)}"
                    )
                qupo_advantage = compute_qupo_advantage(
                    scalar_rewards,
                    T=qupo_T,
                    normalize_weights=qupo_normalize_weights,
                    advantage_scale=qupo_advantage_scale,
                    alpha=qupo_alpha,
                    single_k=qupo_single_k,
                )
                if prompt_rewards.ndim > 1:
                    qupo_advantage = np.broadcast_to(
                        qupo_advantage[:, None], prompt_rewards.shape
                    )
                advantages[prompts == prompt] = qupo_advantage
            elif advantage_type == "rwr":
                # advantages[prompts == prompt] = (prompt_rewards - mean) / std
                advantages[prompts == prompt] = prompt_rewards
                # advantages[prompts == prompt] = torch.softmax(torch.tensor(prompt_rewards), dim=0).numpy()
            elif advantage_type == "sft":
                advantages[prompts == prompt] = (torch.tensor(prompt_rewards) == torch.max(torch.tensor(prompt_rewards))).float().numpy()
            elif advantage_type == "dpo":
                # Get the advantages of the current prompt
                prompt_advantages = torch.tensor(prompt_rewards)
                # Find the indices of the maximum and minimum values
                max_idx = torch.argmax(prompt_advantages)
                min_idx = torch.argmin(prompt_advantages)
                # If all rewards in a group are the same
                if max_idx == min_idx:
                    min_idx = 0
                    max_idx = 1
                result = torch.zeros_like(prompt_advantages).float()
                # Set the maximum index to 1, minimum index to -1
                result[max_idx] = 1.0
                result[min_idx] = -1.0
                advantages[prompts == prompt] = result.numpy()
                # print("reward difference one group", prompt_advantages[max_idx]-prompt_advantages[min_idx])
            
        return advantages

    def get_stats(self):
        avg_group_size = sum(len(v) for v in self.stats.values()) / len(self.stats) if self.stats else 0
        history_prompts = len(self.history_prompts)
        return avg_group_size, history_prompts
    
    def clear(self):
        self.stats = {}

def main():
    tracker = PerPromptStatTracker()
    prompts = ['a', 'b', 'a', 'c', 'b', 'a']
    rewards = [1, 2, 3, 4, 5, 6]
    advantages = tracker.update(prompts, rewards)
    print("Advantages:", advantages)
    avg_group_size, history_prompts = tracker.get_stats()
    print("Average Group Size:", avg_group_size)
    print("History Prompts:", history_prompts)
    tracker.clear()
    print("Stats after clear:", tracker.stats)

if __name__ == "__main__":
    main()