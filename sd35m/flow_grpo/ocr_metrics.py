"""Pure text metrics shared by OCR training and evaluation."""

from __future__ import annotations

from typing import Any

from Levenshtein import distance


def normalize_ocr_text(text: str) -> str:
    """Normalize OCR text for case- and whitespace-insensitive comparison.

    Args:
        text: Raw target or recognized text.

    Returns:
        Lowercase text with every Unicode whitespace character removed.
    """
    return "".join(str(text).split()).lower()


def ocr_text_metrics(target: str, recognized_text: str) -> dict[str, Any]:
    """Compute training-compatible and diagnostic OCR metrics.

    Args:
        target: Expected text, either raw or already extracted from a prompt.
        recognized_text: Raw concatenated PaddleOCR transcription.

    Returns:
        Raw and normalized text, Levenshtein distance, the historical
        FlowGRPO reward, clipped target-normalized character accuracy,
        max-length-normalized edit similarity, and exact normalized match.
        The historical reward preserves its substring shortcut; diagnostic
        metrics do not.

    Raises:
        ValueError: If the normalized target is empty.
    """
    normalized_target = normalize_ocr_text(target)
    normalized_recognized = normalize_ocr_text(recognized_text)
    if not normalized_target:
        raise ValueError("OCR target must be non-empty after normalization")
    edit_distance = distance(normalized_recognized, normalized_target)
    clipped_distance = min(edit_distance, len(normalized_target))
    training_distance = (
        0
        if normalized_target in normalized_recognized
        else clipped_distance
    )
    maximum_length = max(
        len(normalized_target),
        len(normalized_recognized),
        1,
    )
    return {
        "ocr_text": recognized_text,
        "normalized_ocr_text": normalized_recognized,
        "normalized_target": normalized_target,
        "edit_distance": int(edit_distance),
        "ocr_reward": 1.0 - training_distance / len(normalized_target),
        "char_accuracy": 1.0 - clipped_distance / len(normalized_target),
        "normalized_edit_similarity": 1.0 - edit_distance / maximum_length,
        "exact_match": float(normalized_recognized == normalized_target),
    }


__all__ = ["normalize_ocr_text", "ocr_text_metrics"]
