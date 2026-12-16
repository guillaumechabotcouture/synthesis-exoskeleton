# Synthesis Exoskeleton

A minimal, domain-agnostic Python toolkit for **living scientific evidence synthesis and fresh-context multi-LLM review** — built to pair cleanly above [`modeling-agentic`](https://github.com/guillaumechabotcouture/modeling-agentic) or any multi-study computational/empirical workflow.

> **No-data repository:** This repository contains **code, docs, and synthetic tests only**. Project data, ledgers, papers, RAG indices, and generated reports live strictly outside this repo (and are blocked by `.gitignore`).

## Design Philosophy: Simplest Is Best

Frontier LLMs are improving rapidly; heavy scaffolding built to patch older-model bugs ages poorly. This repo keeps **only the 4 timeless invariants** that remain valuable no matter how capable models get:

1. **Simple Versioned State (`ledger.py`):** Lightweight YAML files (`facts.yaml`, `studies.yaml`, `claims.yaml`, `critiques.yaml`, `notes.yaml`) with minimal required fields and optional metadata.
2. **Deterministic Audit & Incremental RAG (`audit.py`, `rag.py`):** Programmatically extracts metrics, CSV/CrI checks, holdout seal status, and open specialist findings directly from raw study folders, alongside a ligature-normalized, SHA-256 incremental SQLite FTS5 + optional dense RRF RAG index over local full-text corpora.
3. **Free-Form Synthesis + Investigative Multi-Model Loop (`review.py`, `iterate.py`):** Let frontier models synthesize freely, run **Hybrid C+D iterative verification** (Cross-Provider Triage → Parallel Read-Only Micro-Investigators + Wild-Card Code Hunter → Structured Claim-Level YAML Patching with Receipt Accounting → Fresh Read-Only Anti-Failure-Funnel Gatekeeper), and pair with opt-in web literature scouts (`review.py`).
4. **Simple Exit Check + Release Diff (`diff.py`):** Verify referential integrity, ensure unresolved pivotal critiques aren't silently hidden under `high_confidence`, and emit a concise Markdown diff vs. the previous snapshot.

## Quickstart

```bash
pip install -e ".[dev]"
pytest

# 1. Audit local studies registry (outside this repo)
exoskeleton audit /path/to/project/studies.yaml -o /path/to/derived/studies_audit.json

# 2. Incrementally index & query a local full-text corpus (BM25 works offline; add --openai-embed for dense RRF)
exoskeleton rag-index /path/to/rag_index /path/to/local_papers
exoskeleton rag-query /path/to/rag_index "intervention cost effectiveness" -k 5

# 3a. Run Hybrid C+D iterative investigative loop (dry-run by default; add --apply to commit validated patches)
exoskeleton iterate /path/to/ledger /path/to/studies_root /path/to/derived/iter_v2 \
  --studies-audit /path/to/derived/studies_audit.json \
  --prior-baseline /path/to/releases/v1/WORKING_GROUP_BRIEF_v1_READER.md \
  --draft /path/to/draft.md

# 3b. Run independent fresh-context multi-LLM critics (closed-context logic/math + opt-in web literature scout)
exoskeleton review /path/to/draft.md \
  --context /path/to/derived/studies_audit.json /path/to/ledger/claims.yaml /path/to/ledger/facts.yaml \
  --critics codex:logic_auditor claude:quantitative_auditor:sonnet \
  --web-critics codex:literature_scout \
  --critiques-yaml /path/to/ledger/critiques.yaml \
  --notes-yaml /path/to/ledger/notes.yaml \
  --digest-out /path/to/derived/REVIEW_DIGEST.md

# 4. Generate 300-DPI standard + bespoke LLM-authored figures
exoskeleton charts /path/to/derived/figures \
  --studies-audit /path/to/derived/studies_audit.json \
  --ledger /path/to/ledger \
  --chart-specs /path/to/ledger/chart_specs.yaml

# 5. Publish a FREE-FORM LLM-authored Markdown brief (--brief-md recommended; omit for YAML auto-draft)
#    plus uniform 4-Axis Evidence Packets, styled Word DOCX, and manifest-verified ZIP
exoskeleton publish /path/to/ledger /path/to/releases/v2 \
  --brief-md /path/to/freeform_synthesis_brief.md \
  --studies-audit /path/to/derived/studies_audit.json \
  --figures-dir /path/to/derived/figures \
  --brief-stem WORKING_GROUP_BRIEF_v2_READER \
  --docx \
  --zip-out /path/to/releases/WorkingGroup_Packet_v2.zip

# Or compile any standalone Markdown brief (+ figures) directly to a styled Word .docx
exoskeleton docx /path/to/freeform_synthesis_brief.md -o /path/to/brief.docx

exoskeleton validate /path/to/ledger --studies-audit /path/to/derived/studies_audit.json --snapshot-out /path/to/snapshots/v2.json
exoskeleton diff /path/to/snapshots/v1.json /path/to/snapshots/v2.json
```

## Layout

```text
synthesis-exoskeleton/
├── docs/
│   ├── PLAN.md                 # Minimal Bitter-Lesson architecture plan
│   └── LIT_REVIEW_2025_2026.md # 2025-2026 literature notes (with vintage-LLM caveat)
├── src/exoskeleton/
│   ├── ledger.py               # Minimal YAML ledger loader, validator & snapshot export
│   ├── audit.py                # Deterministic study-output & CSV integrity auditor
│   ├── rag.py                  # Incremental ligature-normalized SQLite FTS5 + dense RRF RAG
│   ├── review.py               # Fresh-context multi-LLM critic panel + ratchet merge
│   ├── iterate.py              # Hybrid C+D investigative loop (triage -> read-only investigators -> patch -> gatekeeper)
│   ├── charts.py               # Reusable 300-DPI data-driven synthesis charts
│   ├── publish.py              # Master Reader Brief, 4-Axis Evidence Packets, DOCX & ZIP
│   ├── diff.py                 # Human-readable diff between release snapshots
│   └── cli.py                  # CLI entrypoint (`exoskeleton`)
└── tests/
    └── test_exoskeleton.py     # Purely synthetic unit tests (zero real data)
```
