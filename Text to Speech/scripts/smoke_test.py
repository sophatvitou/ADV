"""Standalone CLI smoke test for Khmer Spark-TTS inference."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.tts_engine import SparkTTSEngine


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a Khmer speech WAV sample.")
    parser.add_argument(
        "--text",
        default="ស្ពាន កំពង់ ចម្លង អ្នកលឿង នៅ ព្រៃវែង",
        help="Khmer text to synthesize.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/app/data/smoke_test_khmer.wav"),
        help="Output WAV path.",
    )
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-tokens", type=int, default=1536)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    engine = SparkTTSEngine()
    engine.load()
    print("[smoke_test] Model info:", engine.info())

    result = engine.synthesize(
        text=args.text,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        max_new_audio_tokens=args.max_tokens,
        seed=args.seed,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(result.wav_bytes)
    print(
        f"[smoke_test] Saved {args.output} ({len(result.wav_bytes):,} bytes) | "
        f"duration={result.duration_sec:.2f}s | gen_time={result.generation_time_sec:.2f}s | "
        f"semantic={result.num_semantic_tokens} | global={result.num_global_tokens} | "
        f"attempts={result.attempts}"
    )


if __name__ == "__main__":
    main()
