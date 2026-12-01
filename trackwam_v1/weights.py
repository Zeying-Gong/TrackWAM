"""Checkpoint discovery and Hugging Face Hub download helper for TrackWAM-v1."""

from __future__ import annotations

from pathlib import Path

DEFAULT_HF_REPO = "zgong313/TrackWAM-v1-baseline"
DEFAULT_HF_FILENAME = "trackwam_v1_baseline.pt"


def resolve_checkpoint(
    checkpoint: str | Path | None = None,
    *,
    repo_id: str = DEFAULT_HF_REPO,
    filename: str = DEFAULT_HF_FILENAME,
) -> Path:
    """Return a local checkpoint path, downloading from Hugging Face Hub if omitted."""
    if checkpoint is not None:
        path = Path(checkpoint).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint file not found: {path}")
        return path

    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise ImportError(
            "huggingface_hub is required for automatic checkpoint download. "
            "Install it with `pip install huggingface_hub` or pass `--checkpoint /path/to/trackwam_v1_baseline.pt`."
        ) from exc

    downloaded = hf_hub_download(repo_id=repo_id, filename=filename, repo_type="model")
    return Path(downloaded)
