"""Checkpoint discovery and Hugging Face / ModelScope download helper for TrackWAM-v1."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

DEFAULT_HF_REPO = "zgong313/TrackWAM-v1-baseline"
DEFAULT_MS_REPO = "a597836509/TrackWAM-v1-baseline"
DEFAULT_FILENAME = "trackwam_v1_baseline.pt"


def resolve_checkpoint(
    checkpoint: str | Path | None = None,
    *,
    source: Literal["hf", "modelscope"] = "hf",
    repo_id: str | None = None,
    filename: str = DEFAULT_FILENAME,
) -> Path:
    """Return a local checkpoint path, downloading from Hugging Face or ModelScope if omitted."""
    if checkpoint is not None:
        path = Path(checkpoint).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint file not found: {path}")
        return path

    if source == "modelscope":
        target_repo = repo_id or DEFAULT_MS_REPO
        try:
            from modelscope.hub.file_download import model_file_download
        except ImportError as exc:
            raise ImportError(
                "modelscope is required for `--source modelscope`. "
                "Install it with `pip install modelscope` or use `--source hf`."
            ) from exc
        return Path(model_file_download(model_id=target_repo, file_path=filename))

    target_repo = repo_id or DEFAULT_HF_REPO
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise ImportError(
            "huggingface_hub is required for automatic checkpoint download. "
            "Install it with `pip install huggingface_hub` or pass `--checkpoint /path/to/trackwam_v1_baseline.pt`."
        ) from exc

    downloaded = hf_hub_download(repo_id=target_repo, filename=filename, repo_type="model")
    return Path(downloaded)
