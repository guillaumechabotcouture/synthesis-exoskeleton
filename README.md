# Synthesis Exoskeleton

A minimal, domain-agnostic Python toolkit for **living scientific evidence synthesis and multi-LLM adversarial review** — built to pair cleanly above [`modeling-agentic`](https://github.com/guillaumechabotcouture/modeling-agentic) or any multi-study computational/empirical workflow.

> **No-data repository:** This repository contains **code, docs, and synthetic tests only**. Project data, ledgers, papers, RAG indices, and generated reports live strictly outside this repo (and are blocked by `.gitignore`).

## Design Philosophy: Simplest Is Best

Frontier LLMs are improving rapidly; heavy scaffolding built to patch older-model bugs ages poorly. This repo keeps **only the 4 timeless invariants** that remain valuable no matter how capable models get:

1. **Simple Versioned State (`ledger/`):** Lightweight YAML files (`facts.yaml`, `studies.yaml`, `claims.yaml`, `critiques.yaml`, `notes.yaml`) with minimal required fields and optional metadata.
2. **Deterministic Ground-Truth & Audit (`audit.py`):** Programmatically extracts metrics, CSV/CrI integrity checks, holdout seal status, and open specialist findings directly from raw study output folders — so models reason from real numbers, not memory.
3. **Free-Form Synthesis + Fresh-Context Multi-Model Critique:** Let frontier models think and reframe freely across the whole portfolio, then hand the draft + raw artifacts to **1–2 distinct frontier models in a clean, independent context** to hunt logical gaps, omissions, and external counter-evidence.
4. **Simple Exit Check + Release Diff (`diff.py`):** Verify referential integrity, ensure unresolved critiques aren't silently dropped, and emit a crisp Markdown diff vs. the previous snapshot so a human can inspect every change in minutes.

## Quickstart

```bash
pip install -e ".[dev]"
pytest

# Audit a local studies.yaml registry (lives outside this repo)
exoskeleton audit /path/to/project/studies.yaml -o /path/to/derived/studies_audit.json

# Validate a local ledger directory
exoskeleton validate /path/to/project/ledger

# Generate a readable diff between two release snapshots
exoskeleton diff /path/to/snapshots/prev.json /path/to/snapshots/curr.json
```

## Layout

```text
synthesis-exoskeleton/
├── docs/
│   ├── PLAN.md                 # Architecture & Bitter-Lesson design principles
│   └── LIT_REVIEW_2025_2026.md # 2025-2026 literature notes
├── src/exoskeleton/
│   ├── ledger.py               # Minimal YAML ledger loader, validator & snapshot export
│   ├── audit.py                # Deterministic study-output & CSV integrity auditor
│   ├── diff.py                 # Human-readable diff between release snapshots
│   └── cli.py                  # CLI entrypoint (`exoskeleton`)
└── tests/
    └── test_exoskeleton.py     # Purely synthetic unit tests (zero real data)
```
