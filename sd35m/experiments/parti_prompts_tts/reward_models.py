"""Offline batch wrappers for the three Parti Prompts reward models."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence


def _require_local_path(path: str | Path, label: str, directory: bool) -> Path:
    """Validate one local model asset without attempting a network lookup.

    Args:
        path: Candidate local filesystem path.
        label: Human-readable asset name used in errors.
        directory: Whether the asset must be a directory rather than a file.

    Returns:
        Absolute, expanded path to the validated asset.

    Raises:
        ValueError: If the path is missing or has the wrong kind.
    """
    resolved = Path(path).expanduser().resolve()
    valid = resolved.is_dir() if directory else resolved.is_file()
    if not valid:
        kind = "directory" if directory else "file"
        raise ValueError(f"{label} must be an existing local {kind}: {resolved}")
    return resolved


def _validate_batch(
    prompts: Sequence[str],
    images: Sequence[Any],
) -> tuple[list[str], list[Any]]:
    """Validate a paired prompt/image batch.

    Args:
        prompts: Non-empty text prompts with batch dimension ``B``.
        images: PIL-compatible RGB images with matching batch dimension ``B``.

    Returns:
        Materialized prompt and image lists, each of length ``B``.

    Raises:
        ValueError: If the batch is empty, mismatched, or contains empty text.
    """
    prompt_list = list(prompts)
    image_list = list(images)
    if not prompt_list or len(prompt_list) != len(image_list):
        raise ValueError("prompts and images must have the same non-zero length")
    if any(not isinstance(prompt, str) or not prompt for prompt in prompt_list):
        raise ValueError("prompts must contain non-empty strings")
    return prompt_list, image_list


def _finite_scores(values: Any, expected: int, label: str) -> list[float]:
    """Convert a model output to a finite list with exact batch cardinality.

    Args:
        values: Tensor, NumPy array, or sequence containing scalar scores.
        expected: Required number of output scores.
        label: Metric name used in validation errors.

    Returns:
        Python floats of length ``expected``.

    Raises:
        ValueError: If cardinality differs or any value is non-finite.
    """
    if hasattr(values, "detach"):
        values = values.detach().float().cpu().reshape(-1).tolist()
    result = [float(value) for value in values]
    if len(result) != expected or any(
        not math.isfinite(value) for value in result
    ):
        raise ValueError(f"{label} returned invalid batch scores")
    return result


class PickScore:
    """Offline PickScore scorer using separately staged processor and weights."""

    def __init__(
        self,
        processor_path: str | Path,
        model_path: str | Path,
        device: Any,
        dtype: Any,
    ) -> None:
        """Load PickScore without allowing Hugging Face network access.

        Args:
            processor_path: Local staged
                ``LAION/CLIP-ViT-H-14-laion2B-s32B-b79K`` processor directory.
            model_path: Local staged PickScore ``CLIPModel`` directory.
            device: PyTorch inference device.
            dtype: Floating-point dtype for model parameters and activations.

        Returns:
            None.

        Raises:
            ValueError: If either staged model directory is absent.
        """
        from transformers import CLIPModel, CLIPProcessor

        processor_dir = _require_local_path(
            processor_path, "PickScore processor", directory=True
        )
        model_dir = _require_local_path(
            model_path, "PickScore model", directory=True
        )
        self.device = device
        self.processor = CLIPProcessor.from_pretrained(
            str(processor_dir), local_files_only=True
        )
        self.model = CLIPModel.from_pretrained(
            str(model_dir),
            local_files_only=True,
            torch_dtype=dtype,
        ).to(device)
        self.model.eval().requires_grad_(False)

    def score_batch(
        self,
        prompts: Sequence[str],
        images: Sequence[Any],
    ) -> list[float]:
        """Score paired prompts and images with the training-time normalization.

        Args:
            prompts: Text prompts with batch shape ``[B]``.
            images: PIL images with batch shape ``[B]``.

        Returns:
            ``B`` finite diagonal PickScore logits divided by exactly ``26``.
        """
        import torch

        prompt_list, image_list = _validate_batch(prompts, images)
        image_inputs = self.processor(
            images=image_list,
            padding=True,
            truncation=True,
            max_length=77,
            return_tensors="pt",
        )
        text_inputs = self.processor(
            text=prompt_list,
            padding=True,
            truncation=True,
            max_length=77,
            return_tensors="pt",
        )
        image_inputs = {
            key: value.to(self.device) for key, value in image_inputs.items()
        }
        text_inputs = {
            key: value.to(self.device) for key, value in text_inputs.items()
        }
        with torch.inference_mode():
            image_features = self.model.get_image_features(**image_inputs)
            text_features = self.model.get_text_features(**text_inputs)
            image_features = image_features / image_features.norm(
                p=2, dim=-1, keepdim=True
            )
            text_features = text_features / text_features.norm(
                p=2, dim=-1, keepdim=True
            )
            scores = (
                self.model.logit_scale.exp()
                * (text_features @ image_features.T).diag()
                / 26.0
            )
        return _finite_scores(scores, len(prompt_list), "PickScore")


class ImageReward:
    """Offline ImageReward scorer with a forced local BERT tokenizer."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        med_config_path: str | Path,
        bert_tokenizer_path: str | Path,
        device: Any,
    ) -> None:
        """Load ImageReward from explicit local assets.

        Upstream ImageReward's ``BLIP_Pretrain`` resolves a module-level
        ``init_tokenizer`` imported into ``blip_pretrain``. That exact symbol
        is temporarily replaced with a local-only initializer that reproduces
        BLIP's ``[DEC]`` and ``[ENC]`` setup, then restored in ``finally``.

        Args:
            checkpoint_path: Local ``ImageReward.pt`` file.
            med_config_path: Local ImageReward ``med_config.json`` file.
            bert_tokenizer_path: Local staged BERT tokenizer directory.
            device: PyTorch inference device.

        Returns:
            None.

        Raises:
            ValueError: If a required local asset is absent.
            RuntimeError: If the installed ImageReward package lacks its model
                class or checkpoint loading fails.
        """
        import importlib

        import torch
        import ImageReward as image_reward_package
        from transformers import BertTokenizer

        checkpoint = _require_local_path(
            checkpoint_path, "ImageReward checkpoint", directory=False
        )
        med_config = _require_local_path(
            med_config_path, "ImageReward med_config", directory=False
        )
        bert_dir = _require_local_path(
            bert_tokenizer_path, "ImageReward BERT tokenizer", directory=True
        )
        model_class = getattr(image_reward_package, "ImageReward", None)
        if model_class is None:
            raise RuntimeError("ImageReward package does not expose ImageReward")

        blip_pretrain_module = importlib.import_module(
            "ImageReward.models.BLIP.blip_pretrain"
        )
        original_init_tokenizer = blip_pretrain_module.init_tokenizer

        def local_init_tokenizer() -> Any:
            """Build ImageReward's BLIP tokenizer from the staged BERT asset.

            Returns:
                Local-only ``BertTokenizer`` with BLIP's ``[DEC]`` BOS token,
                ``[ENC]`` additional special token, and ``enc_token_id``.
            """
            tokenizer = BertTokenizer.from_pretrained(
                str(bert_dir), local_files_only=True
            )
            tokenizer.add_special_tokens({"bos_token": "[DEC]"})
            tokenizer.add_special_tokens(
                {"additional_special_tokens": ["[ENC]"]}
            )
            tokenizer.enc_token_id = tokenizer.additional_special_tokens_ids[0]
            return tokenizer

        blip_pretrain_module.init_tokenizer = local_init_tokenizer
        try:
            self.model = model_class(
                device=str(device), med_config=str(med_config)
            ).to(device)
        finally:
            blip_pretrain_module.init_tokenizer = original_init_tokenizer

        state = torch.load(str(checkpoint), map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        if not isinstance(state, dict):
            raise RuntimeError("ImageReward checkpoint is not a state dictionary")
        self.model.load_state_dict(state, strict=False)
        self.device = device
        self.model.eval().requires_grad_(False)

    def score_batch(
        self,
        prompts: Sequence[str],
        images: Sequence[Any],
    ) -> list[float]:
        """Score a paired batch through ImageReward's BLIP reward head.

        Args:
            prompts: Text prompts with batch shape ``[B]``.
            images: PIL images with batch shape ``[B]``.

        Returns:
            ``B`` finite standardized ImageReward values.
        """
        import torch

        prompt_list, image_list = _validate_batch(prompts, images)
        image_tensor = torch.stack(
            [self.model.preprocess(image.convert("RGB")) for image in image_list]
        ).to(self.device)
        text_input = self.model.blip.tokenizer(
            prompt_list,
            padding="max_length",
            truncation=True,
            max_length=35,
            return_tensors="pt",
        ).to(self.device)
        with torch.inference_mode():
            image_embeds = self.model.blip.visual_encoder(image_tensor)
            image_attention = torch.ones(
                image_embeds.size()[:-1],
                dtype=torch.long,
                device=self.device,
            )
            text_output = self.model.blip.text_encoder(
                text_input.input_ids,
                attention_mask=text_input.attention_mask,
                encoder_hidden_states=image_embeds,
                encoder_attention_mask=image_attention,
                return_dict=True,
            )
            text_features = text_output.last_hidden_state[:, 0, :].float()
            rewards = self.model.mlp(text_features).reshape(-1)
            rewards = (rewards - self.model.mean) / self.model.std
        return _finite_scores(rewards, len(prompt_list), "ImageReward")


class HPSv21:
    """Offline HPS v2.1 scorer using hpsv2's bundled OpenCLIP code."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        device: Any,
        precision: str = "fp32",
    ) -> None:
        """Construct ViT-H/14 without pretrained network initialization.

        Args:
            checkpoint_path: Local ``HPS_v2.1_compressed.pt`` file.
            device: PyTorch inference device.
            precision: OpenCLIP precision mode, normally ``"fp32"`` or
                ``"amp"``.

        Returns:
            None.

        Raises:
            ValueError: If the checkpoint is absent.
            RuntimeError: If the checkpoint is malformed or does not strictly
                match the official bundled HPS v2.1 architecture.
        """
        import torch
        from hpsv2.src.open_clip import (
            create_model_and_transforms,
            get_tokenizer,
        )

        checkpoint = _require_local_path(
            checkpoint_path, "HPS v2.1 checkpoint", directory=False
        )
        self.device = device
        self.model, _, self.preprocess = create_model_and_transforms(
            "ViT-H-14",
            pretrained=None,
            precision=precision,
            device=device,
            jit=False,
            force_quick_gelu=False,
            force_custom_text=False,
            force_patch_dropout=False,
            force_image_size=None,
            pretrained_image=False,
            image_mean=None,
            image_std=None,
            light_augmentation=True,
            aug_cfg={},
            output_dict=True,
            with_score_predictor=False,
            with_region_predictor=False,
        )
        state = torch.load(str(checkpoint), map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        if not isinstance(state, dict):
            raise RuntimeError("HPS v2.1 checkpoint is not a state dictionary")
        self.model.load_state_dict(state, strict=True)
        self.model.to(device).eval().requires_grad_(False)
        self.tokenizer = get_tokenizer("ViT-H-14")

    def score_batch(
        self,
        prompts: Sequence[str],
        images: Sequence[Any],
    ) -> list[float]:
        """Score paired prompts and images with official HPS cosine similarity.

        Args:
            prompts: Text prompts with batch shape ``[B]``.
            images: PIL images with batch shape ``[B]``.

        Returns:
            ``B`` finite diagonal HPS v2.1 similarities.
        """
        import torch

        prompt_list, image_list = _validate_batch(prompts, images)
        image_tensor = torch.stack(
            [self.preprocess(image.convert("RGB")) for image in image_list]
        ).to(self.device)
        text_tensor = self.tokenizer(prompt_list).to(self.device)
        with torch.inference_mode():
            outputs = self.model(image_tensor, text_tensor)
            image_features = outputs["image_features"]
            text_features = outputs["text_features"]
            scores = (image_features @ text_features.T).diag()
        return _finite_scores(scores, len(prompt_list), "HPS v2.1")


PickScoreScorer = PickScore
ImageRewardScorer = ImageReward
HPSv2Scorer = HPSv21
HPSv21Scorer = HPSv21

__all__ = [
    "HPSv2Scorer",
    "HPSv21",
    "HPSv21Scorer",
    "ImageReward",
    "ImageRewardScorer",
    "PickScore",
    "PickScoreScorer",
]
