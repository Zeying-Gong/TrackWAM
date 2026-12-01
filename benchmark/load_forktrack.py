"""Lightweight loader and inspector for the ForkTrack-Bench evaluation dataset.

Dataset hub: https://huggingface.co/datasets/zgong313/ForkTrack-Bench
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable


DEFAULT_BENCHMARK_REPO = "zgong313/ForkTrack-Bench"
SUITES = ("stt", "dt", "bft")


def download_forktrack_bench(
    local_dir: str | Path | None = None,
    *,
    repo_id: str = DEFAULT_BENCHMARK_REPO,
    suites: Iterable[str] = SUITES,
) -> Path:
    """Download ForkTrack-Bench manifests, scene splits, and episode configs from Hugging Face."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise ImportError(
            "huggingface_hub is required to download ForkTrack-Bench. "
            "Install it with `pip install huggingface_hub`."
        ) from exc

    patterns = ["README.md", "splits/*"]
    for suite in suites:
        if suite not in SUITES:
            raise ValueError(f"Unknown suite {suite!r}; expected one of {SUITES}")
        patterns.append(f"benchmark/{suite}/**")

    path = snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=str(local_dir) if local_dir is not None else None,
        allow_patterns=patterns,
    )
    return Path(path)


def summarize_benchmark(root: str | Path) -> dict[str, object]:
    """Read splits and per-suite episode counts from a local ForkTrack-Bench directory."""
    root_path = Path(root)
    summary: dict[str, object] = {"root": str(root_path), "suites": {}, "splits": {}}

    splits_dir = root_path / "splits"
    if splits_dir.is_dir():
        for txt in sorted(splits_dir.glob("*.txt")):
            lines = [ln.strip() for ln in txt.read_text().splitlines() if ln.strip()]
            summary["splits"][txt.name] = len(lines)

    bench_dir = root_path / "benchmark"
    for suite in SUITES:
        suite_dir = bench_dir / suite
        if not suite_dir.is_dir():
            continue
        json_files = sorted(suite_dir.rglob("*.json"))
        gz_files = sorted(suite_dir.rglob("*.json.gz"))
        summary["suites"][suite] = {
            "json_files": len(json_files),
            "json_gz_files": len(gz_files),
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and inspect ForkTrack-Bench from Hugging Face.")
    parser.add_argument(
        "--local-dir",
        type=Path,
        default=None,
        help="Optional destination directory (defaults to Hugging Face cache).",
    )
    parser.add_argument(
        "--suites",
        nargs="+",
        choices=SUITES,
        default=list(SUITES),
        help="Evaluation suites to fetch (default: stt dt bft).",
    )
    args = parser.parse_args()
    root = download_forktrack_bench(local_dir=args.local_dir, suites=args.suites)
    print(json.dumps(summarize_benchmark(root), indent=2))


if __name__ == "__main__":
    main()
