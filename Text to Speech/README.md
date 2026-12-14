# Khmer Spark-TTS-0.5B (Fine-Tuning & Docker Deployment)

Production-ready Dockerized **FastAPI REST API + Web UI** (plus an optional local GPU training pipeline) for **Spark-TTS-0.5B** (`Qwen2-0.5B` + `BiCodec`) fine-tuned on Khmer (`djsamseng/openslr-khmer-tts-asr`).

## Project Layout

```text
.
├── Dockerfile                   # CUDA 12.4 PyTorch runtime + Spark-TTS + FastAPI
├── docker-compose.yml           # GPU-enabled `api` service + optional `trainer` profile
├── requirements.txt             # Pinned Python dependencies
├── scripts/
│   ├── download_bicodec.py      # Downloads ONLY BiCodec + config.yaml (~626 MB) for serving
│   ├── download_assets.py       # Downloads full unsloth/Spark-TTS-0.5B for local training
│   ├── prepare_data.py          # BiCodec + Wav2Vec2 tokenization -> ./data/khmer_sparktts_tokenized.jsonl
│   ├── train.py                 # Full bf16 fine-tuning (paged_adamw_8bit + gradient checkpointing)
│   └── smoke_test.py            # CLI inference test saving a sample WAV
├── src/
│   ├── config.py                # Environment-driven configuration
│   ├── tts_engine.py            # Reusable Khmer Spark-TTS inference engine
│   └── api/
│       ├── main.py              # FastAPI endpoints (/health, /api/info, /api/reload, /api/tts)
│       └── static/index.html    # Khmer TTS Web Playground UI
├── models/
│   ├── khmer_sparktts/final/    # Copy your Colab fine-tuned LLM weights + tokenizer here
│   └── Spark-TTS-0.5B/          # Place BiCodec/ + config.yaml here (or run download_bicodec.py)
└── data/                        # Mounted volume for optional tokenized data / WAV tests
```

## Deploying Your Colab Fine-Tuned Model

### 1. Copy Your Fine-Tuned LLM from Colab
From your Colab run (`outputs/khmer_sparktts/final` or `spark_tts_finetune_16bit`), copy the exported model files into:

```text
models/khmer_sparktts/final/
├── config.json
├── model.safetensors          (or sharded *.safetensors / pytorch_model*.bin)
├── tokenizer.json
├── tokenizer_config.json
├── vocab.json
├── merges.txt
└── special_tokens_map.json
```

### 2. Ensure BiCodec Audio Vocoder Is Present (~626 MB)
Spark-TTS requires the `BiCodec` detokenizer (`models/Spark-TTS-0.5B/BiCodec/model.safetensors`, `BiCodec/config.yaml`, and `config.yaml`) to convert LLM audio tokens into WAV speech. Either copy `Spark-TTS-0.5B/BiCodec` + `config.yaml` from Colab, **or** fetch only BiCodec inside the running container:

```bash
docker compose exec api python scripts/download_bicodec.py
```

### 3. Start (or Hot-Reload) the Docker Service

```bash
docker compose up -d api
```

If the container was already started before you copied the weights, hot-reload without rebuilding:

```bash
curl -X POST http://localhost:8000/api/reload
```
(Or click **Reload Model** directly in the Web UI at `http://localhost:8000`.)

### 4. Endpoints & Usage

- **Web Playground UI**: `http://localhost:8000`
- **Swagger / OpenAPI Docs**: `http://localhost:8000/docs`
- **Health Check**: `http://localhost:8000/health`
- **Runtime Info**: `http://localhost:8000/api/info`
- **Hot Reload Model**: `POST http://localhost:8000/api/reload`

Example `curl` synthesis call:

```bash
curl -X POST http://localhost:8000/api/tts \
  -H "Content-Type: application/json" \
  -d '{"text": "ស្ពាន កំពង់ ចម្លង អ្នកលឿង នៅ ព្រៃវែង", "temperature": 0.8}' \
  --output khmer_output.wav
```

## Optional: Local GPU Fine-Tuning in Docker

```bash
docker compose --profile train run --rm trainer
# Or customize steps:
docker compose --profile train run --rm -e MAX_STEPS=600 -e EVAL_STEPS=100 trainer
```
