"""Scoring engine for Project A.

Implements a parallelized batch pipeline that scores documents against a
benchmark using:

  1. A semantic embedding similarity score (primary signal).
  2. An optional LLM-generated justification produced by a Llama-3-8B model
     loaded via Hugging Face Transformers, with optional LoRA adapter merging
     through PEFT.

The engine is designed to degrade gracefully: if `transformers` /
`sentence_transformers` are not available (or `--mock` is passed), it falls
back to a deterministic hash-based embedding so the prototype runs anywhere.
This keeps the pipeline workable while preserving the production code path.

Throughput is achieved via a thread pool over per-document inference. For
500+ docs with the mock backend the engine scores in seconds; with a real
GPU-backed model, batching and num_workers should be tuned for hardware.
"""
from __future__ import annotations

import concurrent.futures as cf
import dataclasses
import datetime as dt
import hashlib
import logging
import math
import re
import threading
from typing import Any, Iterable

log = logging.getLogger("project_a.engine")


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclasses.dataclass
class ScoringEngineConfig:
    model_name: str = "meta-llama/Meta-Llama-3-8B-Instruct"
    embed_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    lora_adapter: str | None = None
    max_workers: int = 4
    max_justification_tokens: int = 96
    force_mock: bool = False


# --------------------------------------------------------------------------- #
# Embedding backends
# --------------------------------------------------------------------------- #
class _MockEmbedder:
    """Deterministic bag-of-words embedding. Good enough for ranking demos."""

    _DIM = 256
    _TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_+\-./]{1,}")

    def encode(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self._DIM
            tokens = [t.lower() for t in self._TOKEN_RE.findall(text)]
            for tok in tokens:
                h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
                vec[h % self._DIM] += 1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            out.append([v / norm for v in vec])
        return out


class _HFEmbedder:
    """Wraps sentence-transformers if available."""

    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer  # type: ignore

        self._model = SentenceTransformer(model_name)

    def encode(self, texts: list[str]) -> list[list[float]]:
        emb = self._model.encode(texts, normalize_embeddings=True)
        return [list(map(float, row)) for row in emb]


def _build_embedder(cfg: ScoringEngineConfig):
    if cfg.force_mock:
        log.info("Using mock embedder (forced).")
        return _MockEmbedder()
    try:
        embedder = _HFEmbedder(cfg.embed_model_name)
        log.info("Loaded sentence-transformers embedder: %s", cfg.embed_model_name)
        return embedder
    except Exception as exc:  # pragma: no cover - depends on environment
        log.warning("Falling back to mock embedder (%s)", exc)
        return _MockEmbedder()


# --------------------------------------------------------------------------- #
# Justification LLM (Llama-3 + optional LoRA)
# --------------------------------------------------------------------------- #
class _JustifierBackend:
    """Loads Llama-3-8B + optional LoRA adapter, or falls back to templated text."""

    _PROMPT = (
        "You are an evaluator. Given a BENCHMARK and a DOCUMENT, produce a "
        "single concise sentence (max 40 words) explaining how well the "
        "document aligns with the benchmark. Be specific about overlapping "
        "concepts.\n\nBENCHMARK:\n{benchmark}\n\nDOCUMENT:\n{document}\n\n"
        "Justification:"
    )

    def __init__(self, cfg: ScoringEngineConfig) -> None:
        self._cfg = cfg
        self._lock = threading.Lock()
        self._pipe = None
        if cfg.force_mock:
            return
        try:
            from transformers import (  # type: ignore
                AutoModelForCausalLM,
                AutoTokenizer,
                pipeline,
            )

            tok = AutoTokenizer.from_pretrained(cfg.model_name)
            model = AutoModelForCausalLM.from_pretrained(
                cfg.model_name, device_map="auto"
            )
            if cfg.lora_adapter:
                from peft import PeftModel  # type: ignore

                model = PeftModel.from_pretrained(model, cfg.lora_adapter)
                log.info("LoRA adapter merged: %s", cfg.lora_adapter)
            self._pipe = pipeline(
                "text-generation",
                model=model,
                tokenizer=tok,
                max_new_tokens=cfg.max_justification_tokens,
            )
            log.info("Loaded Llama-3 justifier: %s", cfg.model_name)
        except Exception as exc:  # pragma: no cover
            log.warning("Justifier falling back to templated text (%s)", exc)
            self._pipe = None

    def justify(self, benchmark: str, document: str, score: float) -> str:
        if self._pipe is None:
            return self._templated(benchmark, document, score)
        prompt = self._PROMPT.format(benchmark=benchmark[:1500], document=document[:1500])
        with self._lock:  # HF pipelines are not thread-safe
            out = self._pipe(prompt, do_sample=False)
        text = out[0]["generated_text"][len(prompt):].strip()
        return text.split("\n")[0][:400]

    @staticmethod
    def _templated(benchmark: str, document: str, score: float) -> str:
        b_terms = _top_terms(benchmark, k=8)
        d_terms = _top_terms(document, k=20)
        overlap = [t for t in b_terms if t in d_terms]
        if overlap:
            return (
                f"Alignment score {score:.3f}. Overlapping concepts: "
                + ", ".join(overlap[:6])
                + "."
            )
        return f"Alignment score {score:.3f}. No strong shared keywords with benchmark."


_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9+\-]{2,}")


def _top_terms(text: str, k: int = 10) -> list[str]:
    counts: dict[str, int] = {}
    for tok in _WORD_RE.findall(text.lower()):
        counts[tok] = counts.get(tok, 0) + 1
    return [w for w, _ in sorted(counts.items(), key=lambda kv: -kv[1])[:k]]


# --------------------------------------------------------------------------- #
# Engine
# --------------------------------------------------------------------------- #
def _cosine(a: Iterable[float], b: Iterable[float]) -> float:
    a = list(a)
    b = list(b)
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


class ScoringEngine:
    def __init__(self, cfg: ScoringEngineConfig | None = None) -> None:
        self.cfg = cfg or ScoringEngineConfig()
        self._embedder = _build_embedder(self.cfg)
        self._justifier = _JustifierBackend(self.cfg)

    def score_batch(
        self, benchmark: str, documents: list[dict[str, Any]]
    ) -> dict[str, Any]:
        if not documents:
            return {"benchmark_chars": len(benchmark), "results": []}

        # Embed benchmark + all docs in one batched call when possible.
        texts = [benchmark] + [d["text"] for d in documents]
        log.info("Embedding %d texts...", len(texts))
        vectors = self._embedder.encode(texts)
        b_vec, d_vecs = vectors[0], vectors[1:]

        scores = [_cosine(b_vec, v) for v in d_vecs]

        # Generate justifications in parallel.
        results: list[dict[str, Any]] = [None] * len(documents)  # type: ignore
        with cf.ThreadPoolExecutor(max_workers=self.cfg.max_workers) as pool:
            futures = {
                pool.submit(
                    self._justifier.justify, benchmark, documents[i]["text"], scores[i]
                ): i
                for i in range(len(documents))
            }
            for fut in cf.as_completed(futures):
                i = futures[fut]
                try:
                    just = fut.result()
                except Exception as exc:  # pragma: no cover
                    just = f"(justification failed: {exc})"
                results[i] = {
                    "id": documents[i].get("id", str(i)),
                    "path": documents[i].get("path"),
                    "score": round(float(scores[i]), 6),
                    "justification": just,
                }

        results.sort(key=lambda r: r["score"], reverse=True)
        for rank, r in enumerate(results, 1):
            r["rank"] = rank

        return {
            "generated_at": dt.datetime.utcnow().isoformat() + "Z",
            "model": self.cfg.model_name,
            "lora_adapter": self.cfg.lora_adapter,
            "embed_model": self.cfg.embed_model_name,
            "benchmark_chars": len(benchmark),
            "document_count": len(documents),
            "results": results,
        }
