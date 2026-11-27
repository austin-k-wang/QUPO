"""Checkpoint staging and publication helpers for non-POSIX destinations."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shutil
import uuid


def resolve_resume_checkpoint(
    checkpoint_dir: str | os.PathLike[str],
) -> tuple[int, Path]:
    """Validate a published LoRA checkpoint and return its resume information.

    Args:
        checkpoint_dir: Persistent ``checkpoint-N`` directory containing
            ``COMPLETE``, ``SHA256SUMS``, and a PEFT adapter under ``lora/``.

    Returns:
        A tuple containing optimizer-step number ``N`` and the validated
        ``lora/`` directory path.

    Raises:
        ValueError: If the directory name, completion marker, checksum manifest,
            adapter files, or file checksums are invalid.
    """
    checkpoint = Path(checkpoint_dir)
    try:
        step = int(checkpoint.name.removeprefix("checkpoint-"))
    except ValueError as error:
        raise ValueError(
            f"Resume path must end in checkpoint-N: {checkpoint}"
        ) from error
    if checkpoint.name != f"checkpoint-{step}" or step < 0:
        raise ValueError(f"Resume path must end in checkpoint-N: {checkpoint}")

    complete = checkpoint / "COMPLETE"
    checksums = checkpoint / "SHA256SUMS"
    lora = checkpoint / "lora"
    required = [
        complete,
        checksums,
        lora / "adapter_config.json",
        lora / "adapter_model.safetensors",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise ValueError(
            "Resume checkpoint is incomplete; missing: " + ", ".join(missing)
        )

    expected_manifest: dict[str, str] = {}
    for line in checksums.read_text(encoding="utf-8").splitlines():
        digest, separator, relative_path = line.partition("  ")
        if not separator or not relative_path:
            raise ValueError(f"Malformed checkpoint checksum line: {line!r}")
        expected_manifest[relative_path] = digest

    actual_manifest = {
        relative_path: compute_file_sha256(checkpoint / relative_path)
        for relative_path in expected_manifest
    }
    if actual_manifest != expected_manifest:
        raise ValueError(f"Resume checkpoint checksum verification failed: {checkpoint}")
    return step, lora


def compute_file_sha256(path: str | os.PathLike[str]) -> str:
    """Compute the SHA-256 digest of one checkpoint file.

    Args:
        path: Path to a regular file. Checkpoint tensors may be arbitrarily
            large; contents are read in one-MiB chunks.

    Returns:
        Lowercase hexadecimal SHA-256 digest for the complete file.
    """
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def build_checkpoint_manifest(
    checkpoint_dir: str | os.PathLike[str],
) -> dict[str, str]:
    """Build a deterministic checksum manifest for a checkpoint directory.

    Args:
        checkpoint_dir: Root directory containing checkpoint files. Nested
            directories are supported; symbolic links are resolved by normal
            file reads.

    Returns:
        Mapping from POSIX-style relative file path to SHA-256 digest, sorted
        lexicographically by relative path.

    Raises:
        ValueError: If the directory does not exist or contains no files.
    """
    root = Path(checkpoint_dir)
    if not root.is_dir():
        raise ValueError(f"Checkpoint directory does not exist: {root}")

    files = sorted(path for path in root.rglob("*") if path.is_file())
    if not files:
        raise ValueError(f"Checkpoint directory contains no files: {root}")
    return {
        path.relative_to(root).as_posix(): compute_file_sha256(path)
        for path in files
    }


def publish_checkpoint_directory(
    source_dir: str | os.PathLike[str],
    destination_dir: str | os.PathLike[str],
) -> dict[str, str]:
    """Copy a locally serialized checkpoint to a persistent destination.

    Serialization must finish on a local POSIX filesystem before this function
    is called. Files are copied to a sibling upload directory using ordinary
    buffered I/O, checksummed against the local source, marked complete, and
    renamed into place. This avoids unsupported memory-mapping operations in
    ``safetensors`` when the final destination is a network filesystem.

    Args:
        source_dir: Complete node-local checkpoint directory.
        destination_dir: Final persistent checkpoint directory. Its parent may
            reside on a shared filesystem. An existing destination is replaced
            only after the staged upload has passed checksum verification.

    Returns:
        Mapping of relative checkpoint file paths to verified SHA-256 digests.

    Raises:
        IOError: If any uploaded file differs from its local source.
        ValueError: If ``source_dir`` is missing or empty.
    """
    source = Path(source_dir)
    destination = Path(destination_dir)
    source_manifest = build_checkpoint_manifest(source)

    destination.parent.mkdir(parents=True, exist_ok=True)
    upload = destination.parent / (
        f".{destination.name}.uploading-{uuid.uuid4().hex}"
    )

    try:
        shutil.copytree(source, upload, copy_function=shutil.copyfile)
        upload_manifest = build_checkpoint_manifest(upload)
        if upload_manifest != source_manifest:
            raise IOError(
                f"Checkpoint checksum verification failed for upload: {upload}"
            )

        manifest_text = "".join(
            f"{digest}  {relative_path}\n"
            for relative_path, digest in source_manifest.items()
        )
        (upload / "SHA256SUMS").write_text(manifest_text, encoding="utf-8")
        (upload / "COMPLETE").write_text("CHECKPOINT_SAVE_OK\n", encoding="utf-8")

        if destination.exists():
            shutil.rmtree(destination)
        os.rename(upload, destination)
    except BaseException:
        if upload.exists():
            shutil.rmtree(upload, ignore_errors=True)
        raise

    return source_manifest
