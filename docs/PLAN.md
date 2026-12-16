# Synthesis Exoskeleton — Minimal Architecture Plan

> **Status (`v1.0.0`):** All four milestones below — plus the empirically validated **Hybrid C+D** investigative loop (`exoskeleton iterate`), 300-DPI bespoke figure orchestration (`charts.py`), and styled DOCX/Evidence-Packet publishing (`publish.py`) — have now shipped. For current operational documentation, see [ARCHITECTURE.md](ARCHITECTURE.md), [ITERATIVE_LOOP.md](ITERATIVE_LOOP.md), [SCHEMAS.md](SCHEMAS.md), and [CLI_AND_WORKFLOWS.md](CLI_AND_WORKFLOWS.md).

**Core Principle (Simplest Is Best / Bitter Lesson):**  
Frontier LLMs improve rapidly. Heavy scaffolding engineered to patch older-generation LLM failure modes adds friction, cramps newer models, and ages poorly. Keep the deterministic layer **tiny, timeless, and domain-agnostic** — and keep all project data strictly outside this code repository.

---

## 1. The Four Timeless Pieces

1. **Simple Versioned Ledger (lives in project workspace, outside this repo)**
   - Minimal YAML files: `facts.yaml`, `studies.yaml`, `claims.yaml`, `critiques.yaml`, `notes.yaml`.
   - Few required fields (`id`, `statement`/`claim`), flexible optional metadata so human experts and frontier models can iterate without schema bureaucracy.
2. **Deterministic Grounding & Audit (`exoskeleton/audit.py` + local RAG)**
   - Reads raw computational study artifacts (`v3_run_meta.json`, `scenarios.csv`, `holdout_seal_audit.json`, `governance_appendix.md`) directly into JSON summaries.
   - Verifies CSV numeric sanity (zero NaNs/Infs, valid credible-interval ordering) and pairs with a project-local hybrid RAG index over full-text literature (including paywalled papers the team already holds locally).
3. **Free-Form Synthesis + Fresh-Context Multi-Model Critique**
   - Let a frontier model synthesize freely across the whole portfolio (reframing related claims when warranted, proposing new hypotheses or follow-up experiments).
   - Hand the draft + grounded JSON summaries to **1–2 distinct frontier model families in fresh, independent contexts** to hunt logical errors, omitted caveats, and external counter-evidence.
   - Persist verified catches and unresolved dissents into `facts.yaml` / `critiques.yaml` so future runs ratchet forward without regressing.
4. **Lightweight Exit Check + Release Diff (`exoskeleton/ledger.py`, `exoskeleton/diff.py`)**
   - Verify referential integrity, ensure resolved critiques record *what* resolved them, and block marking a claim `high_confidence` while a `pivotal` critique remains open.
   - Emit a concise Markdown release diff (`exoskeleton diff prev.json curr.json`) so human reviewers can inspect every single change in minutes.

---

## 2. Clear Boundary: Recompute vs. Re-Simulate

- **Recomputes immediately (seconds):** ledger validation, deterministic study auditing, accounting/price threshold arithmetic, RAG literature refresh, fresh-context multi-model critique, and release diffing.
- **Flags for targeted rerun:** nonlinear dynamical / mechanistic simulations when a newly added fact invalidates a core model baseline or structural assumption.

---

## 3. Repository Hygiene (No-Data Policy)

- This repository stores **reusable code, generic documentation, and synthetic unit tests only**.
- `.gitignore` blocks datasets (`*.csv`, `*.xlsx`, `*.parquet`, `*.sqlite*`, `*.npy`), documents (`*.pdf`, `*.docx`, `*.zip`), secrets (`.env*`), and project directories (`data/`, `ledger/`, `projects/`, `derived/`, `releases/`).

---

## 4. Roadmap

1. **Core CLI (`v0.1` — done):** `ledger.py`, `audit.py`, `diff.py`, `cli.py`, synthetic pytest suite.
2. **Incremental RAG Adapter (`v0.2`):** Clean generic wrapper for ligature-normalized SQLite FTS5 + SHA-256 incremental dense embeddings over any local PDF/markdown corpus.
3. **Fresh-Context Multi-LLM Critic Runner (`v0.3`):** Minimal provider-agnostic runner invoking 2–3 distinct frontier model families in isolated contexts against a draft + audit bundle and appending findings to `critiques.yaml`.
4. **Release Packager (`v0.4`):** Generic Markdown-to-DOCX/bundle helper + numeric traceability check against `studies_audit.json`.
