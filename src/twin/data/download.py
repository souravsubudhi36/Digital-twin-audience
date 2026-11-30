"""Download the Twin-2K-500 dataset from Hugging Face into data/raw/.

`full_persona/` is skipped on purpose: it mixes in wave-4 answers and must not be
used to build evaluation features (see HYBRID_TWIN_PLAN.md §2.2).
"""
from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

REPO_ID = "LLM-Digital-Twin/Twin-2K-500"
DEFAULT_DIR = Path("data/raw/Twin-2K-500")


def download(local_dir: Path = DEFAULT_DIR, revision: str | None = None) -> Path:
    local_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        local_dir=str(local_dir),
        revision=revision,
        ignore_patterns=["full_persona/*", "*.DS_Store"],
    )
    return local_dir


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_DIR)
    ap.add_argument("--revision", default=None)
    a = ap.parse_args()
    print(download(a.out, a.revision))
