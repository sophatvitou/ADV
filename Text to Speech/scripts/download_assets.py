"""Download the base Spark-TTS-0.5B weights from Hugging Face if missing."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import settings

REQUIRED_FILES = [
    "config.yaml",
    "BiCodec/model.safetensors",
    "LLM/config.json",
    "LLM/model.safetensors",
    "wav2vec2-large-xlsr-53/pytorch_model.bin",
]


def is_model_complete(model_dir: Path) -> bool:
    return all((model_dir / rel).is_file() for rel in REQUIRED_FILES)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Spark-TTS-0.5B base model assets.")
    parser.add_argument(
        "--repo-id",
        default=settings.base_hf_repo,
        help="Hugging Face repository ID (default: unsloth/Spark-TTS-0.5B).",
    )
    parser.add_argument(
        "--local-dir",
        type=Path,
        default=settings.base_model_dir,
        help="Target directory for base model files.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-verify / re-download even if required files already exist.",
    )
    args = parser.parse_args()

    args.local_dir.mkdir(parents=True, exist_ok=True)
    if not args.force and is_model_complete(args.local_dir):
        print(f"[download_assets] Base model already present at {args.local_dir}; skipping.")
        return

    print(f"[download_assets] Downloading {args.repo_id} -> {args.local_dir} ...")
    snapshot_download(
        repo_id=args.repo_id,
        local_dir=str(args.local_dir),
    )

    if not is_model_complete(args.local_dir):
        missing = [rel for rel in REQUIRED_FILES if not (args.local_dir / rel).is_file()]
        raise RuntimeError(f"Download finished but required files are missing: {missing}")

    print(f"[download_assets] Base model ready at {args.local_dir}")


if __name__ == "__main__":
    main()
