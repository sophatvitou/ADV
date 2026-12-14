"""Centralized configuration for Khmer Spark-TTS training and serving."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    base_model_dir: Path = Path(os.getenv("BASE_MODEL_DIR", "/app/models/Spark-TTS-0.5B"))
    finetuned_model_dir: Path = Path(
        os.getenv("FINETUNED_MODEL_DIR", "/app/models/khmer_sparktts/final")
    )
    checkpoints_dir: Path = Path(
        os.getenv("CHECKPOINTS_DIR", "/app/models/khmer_sparktts/checkpoints")
    )
    data_dir: Path = Path(os.getenv("DATA_DIR", "/app/data"))
    dataset_name: str = os.getenv("DATASET_NAME", "djsamseng/openslr-khmer-tts-asr")
    base_hf_repo: str = os.getenv("BASE_HF_REPO", "unsloth/Spark-TTS-0.5B")
    device: str = os.getenv("DEVICE", "auto")
    max_seq_length: int = int(os.getenv("MAX_SEQ_LENGTH", "2048"))
    load_wav2vec_on_serve: bool = (
        os.getenv("LOAD_WAV2VEC_ON_SERVE", "false").strip().lower() == "true"
    )

    @property
    def tokenized_jsonl_path(self) -> Path:
        return self.data_dir / "khmer_sparktts_tokenized.jsonl"

    @property
    def dataset_stats_path(self) -> Path:
        return self.data_dir / "dataset_stats.json"

    @property
    def training_summary_path(self) -> Path:
        return self.finetuned_model_dir / "training_summary.json"


settings = Settings()
