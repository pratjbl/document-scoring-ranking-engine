"""Project A — Automated Document Scoring & Ranking Engine.

CLI entrypoint. Loads a benchmark (reference) document and a batch of target
documents from a directory, runs the scoring engine, and writes a sorted JSON
manifest to disk.

Usage:
    python main.py \
        --benchmark mock_data/benchmark.txt \
        --documents mock_data/documents \
        --output reports/manifest.json \
        --workers 4
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from scoring_engine import ScoringEngine, ScoringEngineConfig

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
log = logging.getLogger("project_a.main")


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def _load_documents(folder: Path) -> list[dict]:
    docs: list[dict] = []
    for p in sorted(folder.iterdir()):
        if p.is_file() and p.suffix.lower() in {".txt", ".md"}:
            docs.append({"id": p.stem, "path": str(p), "text": _read_text(p)})
    return docs


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Document Scoring & Ranking Engine")
    ap.add_argument("--benchmark", required=True, type=Path)
    ap.add_argument("--documents", required=True, type=Path)
    ap.add_argument("--output", default=Path("reports/manifest.json"), type=Path)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--model", default=os.getenv("LLM_MODEL", "meta-llama/Meta-Llama-3-8B-Instruct"))
    ap.add_argument("--lora", default=os.getenv("LORA_ADAPTER"), help="Optional LoRA adapter path/id")
    ap.add_argument("--mock", action="store_true", help="Force mock embedding backend (no GPU/HF)")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.benchmark.exists():
        log.error("Benchmark file not found: %s", args.benchmark)
        return 2
    if not args.documents.exists() or not args.documents.is_dir():
        log.error("Documents directory not found: %s", args.documents)
        return 2

    benchmark = _read_text(args.benchmark)
    docs = _load_documents(args.documents)
    log.info("Loaded benchmark (%d chars) and %d documents", len(benchmark), len(docs))

    cfg = ScoringEngineConfig(
        model_name=args.model,
        lora_adapter=args.lora,
        max_workers=args.workers,
        force_mock=args.mock,
    )
    engine = ScoringEngine(cfg)
    manifest = engine.score_batch(benchmark=benchmark, documents=docs)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log.info("Wrote manifest to %s (%d entries)", args.output, len(manifest["results"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
