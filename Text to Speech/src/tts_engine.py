"""Inference engine for fine-tuned Khmer Spark-TTS-0.5B."""

from __future__ import annotations

import gc
import io
import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.config import settings

for candidate in ("/opt/Spark-TTS", str(Path(__file__).resolve().parents[1] / "Spark-TTS")):
    if Path(candidate).is_dir() and candidate not in sys.path:
        sys.path.append(candidate)

from sparktts.models.bicodec import BiCodec  # noqa: E402
from sparktts.utils.file import load_config  # noqa: E402

EXPECTED_GLOBAL_TOKENS = 32
GLOBAL_TOKEN_RE = re.compile(r"<\|bicodec_global_(\d+)\|>")
SEMANTIC_TOKEN_RE = re.compile(r"<\|bicodec_semantic_(\d+)\|>")


@dataclass
class TTSResult:
    wav_bytes: bytes
    sample_rate: int
    duration_sec: float
    generation_time_sec: float
    num_semantic_tokens: int
    num_global_tokens: int
    attempts: int
    text: str


class SparkTTSEngine:
    """Thread-safe (when guarded externally) Spark-TTS-0.5B Khmer speech generator."""

    def __init__(
        self,
        base_model_dir: Path | None = None,
        finetuned_model_dir: Path | None = None,
        device: str | None = None,
    ) -> None:
        self.base_model_dir = base_model_dir or settings.base_model_dir
        self.finetuned_model_dir = finetuned_model_dir or settings.finetuned_model_dir
        self.requested_device = device or settings.device

        self.device: torch.device = self._resolve_device(self.requested_device)
        self.dtype: torch.dtype = (
            torch.bfloat16
            if self.device.type == "cuda" and torch.cuda.is_bf16_supported()
            else torch.float32
        )

        self.model: AutoModelForCausalLM | None = None
        self.tokenizer: AutoTokenizer | None = None
        self.bicodec: BiCodec | None = None
        self.sample_rate: int = 16000
        self.model_source: str = "unloaded"
        self.active_llm_dir: Path | None = None
        self.active_bicodec_dir: Path | None = None
        self.training_summary: dict[str, Any] | None = None
        self.missing_requirements: list[str] = []
        self.last_error: str | None = None

    @staticmethod
    def _resolve_device(requested: str) -> torch.device:
        req = requested.strip().lower()
        if req == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if req.startswith("cuda") and not torch.cuda.is_available():
            return torch.device("cpu")
        return torch.device(req)

    @staticmethod
    def _has_llm_weights(directory: Path) -> bool:
        if not (directory / "config.json").is_file():
            return False
        if any(directory.glob("*.safetensors")) or any(directory.glob("pytorch_model*.bin")):
            return True
        return False

    @staticmethod
    def _has_tokenizer_files(directory: Path) -> bool:
        return (directory / "tokenizer.json").is_file() or (
            directory / "tokenizer_config.json"
        ).is_file()

    def _find_bicodec(self) -> tuple[Path | None, Path | None]:
        """Locate BiCodec weights and config.yaml in base_model_dir or finetuned_model_dir."""
        for root in (self.base_model_dir, self.finetuned_model_dir):
            bicodec_dir = root / "BiCodec"
            if (bicodec_dir / "model.safetensors").is_file() and (
                bicodec_dir / "config.yaml"
            ).is_file():
                cfg = root / "config.yaml"
                return bicodec_dir, cfg if cfg.is_file() else None
        return None, None

    def unload(self) -> None:
        self.model = None
        self.tokenizer = None
        self.bicodec = None
        self.active_llm_dir = None
        self.active_bicodec_dir = None
        self.training_summary = None
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def load(self, raise_on_missing: bool = False) -> bool:
        """Load the fine-tuned LLM (or base fallback) and BiCodec vocoder."""
        self.unload()
        self.missing_requirements = []
        self.last_error = None

        llm_dir: Path | None = None
        model_source = "missing"
        if self._has_llm_weights(self.finetuned_model_dir):
            llm_dir = self.finetuned_model_dir
            model_source = "finetuned"
        elif self._has_llm_weights(self.base_model_dir / "LLM"):
            llm_dir = self.base_model_dir / "LLM"
            model_source = "base"
        else:
            if (self.finetuned_model_dir / "adapter_config.json").is_file():
                self.missing_requirements.append(
                    f"Found LoRA adapter_config.json in {self.finetuned_model_dir}, "
                    "but full/merged weights (model.safetensors or pytorch_model*.bin + config.json) are required."
                )
            else:
                self.missing_requirements.append(
                    f"Fine-tuned LLM weights missing in {self.finetuned_model_dir} "
                    "(expected config.json + model.safetensors or pytorch_model*.bin + tokenizer files)."
                )

        bicodec_dir, root_cfg_path = self._find_bicodec()
        if bicodec_dir is None:
            self.missing_requirements.append(
                f"BiCodec vocoder missing in {self.base_model_dir / 'BiCodec'} "
                "(expected BiCodec/model.safetensors + BiCodec/config.yaml; run "
                "`docker compose exec api python scripts/download_bicodec.py` to fetch only the 626 MB BiCodec)."
            )

        if self.missing_requirements or llm_dir is None or bicodec_dir is None:
            self.model_source = "missing"
            msg = " | ".join(self.missing_requirements)
            self.last_error = msg
            print(f"[tts_engine] Waiting for model assets: {msg}", flush=True)
            if raise_on_missing:
                raise FileNotFoundError(msg)
            return False

        tokenizer_dir = (
            llm_dir
            if self._has_tokenizer_files(llm_dir)
            else (self.base_model_dir / "LLM")
        )
        if not self._has_tokenizer_files(tokenizer_dir):
            self.model_source = "missing"
            msg = (
                f"Tokenizer files missing in both {llm_dir} and {self.base_model_dir / 'LLM'}. "
                "Copy tokenizer.json / tokenizer_config.json / vocab.json / merges.txt alongside the model."
            )
            self.missing_requirements.append(msg)
            self.last_error = msg
            print(f"[tts_engine] Waiting for tokenizer assets: {msg}", flush=True)
            if raise_on_missing:
                raise FileNotFoundError(msg)
            return False

        self.model_source = model_source
        self.active_llm_dir = llm_dir
        self.active_bicodec_dir = bicodec_dir

        summary_path = self.finetuned_model_dir / "training_summary.json"
        if self.model_source == "finetuned" and summary_path.is_file():
            with summary_path.open("r", encoding="utf-8") as f:
                self.training_summary = json.load(f)

        print(
            f"[tts_engine] Loading {self.model_source} LLM from {llm_dir} "
            f"on {self.device} ({self.dtype})...",
            flush=True,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir))
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        load_kwargs: dict[str, Any] = {
            "torch_dtype": self.dtype,
            "low_cpu_mem_usage": True,
        }
        if self.device.type == "cuda":
            load_kwargs["attn_implementation"] = "sdpa"

        self.model = AutoModelForCausalLM.from_pretrained(str(llm_dir), **load_kwargs)
        self.model.to(self.device)
        self.model.eval()

        if root_cfg_path is not None:
            codec_cfg = load_config(str(root_cfg_path))
            self.sample_rate = int(codec_cfg.get("sample_rate", 16000))
        else:
            self.sample_rate = 16000

        print(f"[tts_engine] Loading BiCodec detokenizer from {bicodec_dir}...", flush=True)
        self.bicodec = BiCodec.load_from_checkpoint(str(bicodec_dir)).to(self.device)
        self.bicodec.eval()
        print(
            f"[tts_engine] Ready! source={self.model_source}, sample_rate={self.sample_rate}Hz, "
            f"device={self.device}",
            flush=True,
        )
        return True

    def reload(self) -> dict[str, Any]:
        self.load(raise_on_missing=False)
        return self.info()

    @property
    def is_loaded(self) -> bool:
        return self.model is not None and self.tokenizer is not None and self.bicodec is not None

    def info(self) -> dict[str, Any]:
        gpu_name = torch.cuda.get_device_name(0) if self.device.type == "cuda" else None
        vram_allocated_gb = (
            round(torch.cuda.memory_allocated(self.device) / (1024**3), 3)
            if self.device.type == "cuda"
            else 0.0
        )
        return {
            "loaded": self.is_loaded,
            "status": "ok" if self.is_loaded else "waiting_for_model",
            "model_source": self.model_source,
            "active_llm_dir": str(self.active_llm_dir) if self.active_llm_dir else None,
            "active_bicodec_dir": str(self.active_bicodec_dir) if self.active_bicodec_dir else None,
            "expected_finetuned_dir": str(self.finetuned_model_dir),
            "expected_bicodec_dir": str(self.base_model_dir / "BiCodec"),
            "missing_requirements": self.missing_requirements,
            "device": str(self.device),
            "dtype": str(self.dtype),
            "gpu_name": gpu_name,
            "vram_allocated_gb": vram_allocated_gb,
            "sample_rate": self.sample_rate,
            "training_summary": self.training_summary,
        }

    @torch.inference_mode()
    def synthesize(
        self,
        text: str,
        temperature: float = 0.8,
        top_k: int = 50,
        top_p: float = 0.95,
        max_new_audio_tokens: int = 1536,
        seed: int | None = None,
        max_attempts: int = 5,
    ) -> TTSResult:
        if not self.is_loaded:
            details = "; ".join(self.missing_requirements) if self.missing_requirements else "Model not loaded."
            raise RuntimeError(f"SparkTTSEngine is not ready: {details}")

        clean_text = text.strip()
        if not clean_text:
            raise ValueError("Input text must not be empty.")

        t0 = time.perf_counter()

        prompt = (
            "<|task_tts|>"
            "<|start_content|>"
            f"{clean_text}"
            "<|end_content|>"
            "<|start_global_token|>"
        )
        assert self.tokenizer is not None and self.model is not None and self.bicodec is not None

        model_inputs = self.tokenizer([prompt], return_tensors="pt").to(self.device)
        prompt_len = model_inputs.input_ids.shape[1]

        last_global_count: int | None = None
        last_semantic_count: int | None = None

        for attempt in range(1, max_attempts + 1):
            if seed is not None:
                attempt_seed = int(seed) + (attempt - 1)
                torch.manual_seed(attempt_seed)
                if self.device.type == "cuda":
                    torch.cuda.manual_seed_all(attempt_seed)

            generated_ids = self.model.generate(
                **model_inputs,
                max_new_tokens=max_new_audio_tokens,
                do_sample=True,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                eos_token_id=self.tokenizer.eos_token_id,
                pad_token_id=self.tokenizer.pad_token_id,
            )

            trimmed = generated_ids[:, prompt_len:]
            decoded = self.tokenizer.batch_decode(trimmed, skip_special_tokens=False)[0]

            global_matches = GLOBAL_TOKEN_RE.findall(decoded)
            semantic_matches = SEMANTIC_TOKEN_RE.findall(decoded)
            last_global_count = len(global_matches)
            last_semantic_count = len(semantic_matches)

            if last_semantic_count == 0 or last_global_count != EXPECTED_GLOBAL_TOKENS:
                continue

            pred_global_ids = (
                torch.tensor([int(tok) for tok in global_matches], dtype=torch.long, device=self.device)
                .unsqueeze(0)
                .unsqueeze(0)
            )  # (1, 1, 32)
            pred_semantic_ids = torch.tensor(
                [int(tok) for tok in semantic_matches], dtype=torch.long, device=self.device
            ).unsqueeze(0)  # (1, N_semantic)

            # BiCodec.detokenize(semantic_tokens, global_tokens) -> (1, 1, T)
            wav_tensor = self.bicodec.detokenize(pred_semantic_ids, pred_global_ids)
            wav_np = wav_tensor.detach().squeeze().float().cpu().numpy()
            wav_np = np.clip(wav_np, -1.0, 1.0)

            buf = io.BytesIO()
            sf.write(buf, wav_np, self.sample_rate, format="WAV", subtype="PCM_16")
            wav_bytes = buf.getvalue()

            gen_time = time.perf_counter() - t0
            duration_sec = float(wav_np.shape[-1]) / float(self.sample_rate)

            return TTSResult(
                wav_bytes=wav_bytes,
                sample_rate=self.sample_rate,
                duration_sec=round(duration_sec, 3),
                generation_time_sec=round(gen_time, 3),
                num_semantic_tokens=last_semantic_count,
                num_global_tokens=last_global_count,
                attempts=attempt,
                text=clean_text,
            )

        raise RuntimeError(
            f"Failed to generate valid audio tokens after {max_attempts} attempts "
            f"(last global={last_global_count}/{EXPECTED_GLOBAL_TOKENS}, "
            f"semantic={last_semantic_count}). Try adjusting temperature/top_p or training longer."
        )
