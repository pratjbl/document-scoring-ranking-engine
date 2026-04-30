# Project A — Automated Document Scoring & Ranking Engine

Programmatically rank a batch of text documents against a single reference
benchmark using semantic embeddings plus an optional Llama-3-8B
justification pass.

## Layout

```
Document Scoring & Ranking Engine/
├── main.py              # CLI entrypoint
├── scoring_engine.py    # Batch pipeline + LoRA-aware justifier
├── requirements.txt
└── mock_data/
    ├── benchmark.txt
    └── documents/       # Sample target documents
```

## Quick start

```bash
cd "Document Scoring & Ranking Engine"
pip install -r requirements.txt          # optional; mock backend works without
python main.py \
    --benchmark mock_data/benchmark.txt \
    --documents mock_data/documents \
    --output reports/manifest.json \
    --workers 8 \
    --mock                               # remove to use Llama-3 + sentence-transformers
```

The output is a sorted JSON manifest:

```json
{
  "generated_at": "...",
  "model": "meta-llama/Meta-Llama-3-8B-Instruct",
  "results": [
    {"rank": 1, "id": "doc_03", "score": 0.812, "justification": "..."},
    {"rank": 2, "id": "doc_01", "score": 0.744, "justification": "..."}
  ]
}
```

## Core logic

| Stage | Component |
|-------|-----------|
| Embedding | `sentence-transformers` (default `all-MiniLM-L6-v2`); falls back to a deterministic hash embedder if HF is unavailable. |
| Ranking | Cosine similarity between benchmark and each document. |
| Justification | Llama-3-8B via `transformers.pipeline`. Optional LoRA adapter is merged with `peft.PeftModel.from_pretrained`. |
| Throughput | `ThreadPoolExecutor` over justification calls; embeddings are batched in a single `encode` call. Tuned for 500+ docs. |

## LoRA integration

Pass `--lora <hf_repo_or_local_path>` (or set `LORA_ADAPTER`) to load a
specialized scoring adapter on top of the base Llama-3 model.

## Environment variables

| Var | Purpose |
|-----|---------|
| `LLM_MODEL` | Override base causal LM (default Llama-3-8B-Instruct). |
| `LORA_ADAPTER` | Optional LoRA adapter id/path. |
