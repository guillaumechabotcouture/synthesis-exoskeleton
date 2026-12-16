# Architecture & Epistemic Design

`synthesis-exoskeleton` is a minimal, domain-agnostic Python toolkit built to sit above multi-study computational modeling pipelines (such as [`modeling-agentic`](https://github.com/guillaumechabotcouture/modeling-agentic)) or empirical research programs. Its goal is **living scientific synthesis**: letting frontier LLMs reason, synthesize, and propose figures freely while enforcing a small set of deterministic invariants that prevent multi-step AI drift.

---

## 1. Core Philosophy: Simplest Is Best

Frontier models improve rapidly. Heavy scaffolding engineered around yesterday's model quirks creates friction and becomes obsolete. `synthesis-exoskeleton` keeps **only four timeless deterministic layers** and leaves high-level scientific judgment to frontier LLMs and human domain experts:

| Layer | Module(s) | Deterministic Invariant |
|---|---|---|
| **1. Versioned State** | `ledger.py` | Minimal YAML ledger (`facts`, `studies`, `claims`, `critiques`, `notes`) with referential integrity, numeric interval checks, and hard blocking of `high_confidence` claims sitting over unresolved `pivotal` critiques. |
| **2. Grounding & Audit** | `audit.py`, `rag.py` | Extracts study metadata, CSV numeric/CrI health, holdout seal status, and open findings directly from raw study folders (`None` = unknown, never coerced to `0`), paired with an incremental, ligature-normalized SQLite FTS5 + optional dense RRF RAG index over local full-text corpora. |
| **3. Multi-Model Verification** | `iterate.py`, `review.py` | Runs cross-provider verification in isolated contexts: **Hybrid C+D** read-only forensic investigation + claim-level YAML patching (`iterate.py`), plus closed-context logical-link auditing and opt-in web literature scouts (`review.py`). |
| **4. Publishing & Delta Tracking** | `charts.py`, `publish.py`, `diff.py` | Renders 300-DPI standard and bespoke LLM-authored figures, packages free-form Markdown briefs (`--brief-md`) + 4-Axis Evidence Packets + styled Word `.docx` + verified `.zip`, and computes deterministic snapshot diffs (`diff.py`). |

---

## 2. End-to-End Dataflow

All project data, ledgers, raw study folders, RAG indices, and generated releases live **strictly outside** this code repository.

```mermaid
flowchart LR
    Raw["Raw Study Folders\n(code, CSVs, reports)"] --> Audit["exoskeleton audit\n(studies_audit.json)"]
    Lit["Local Full-Text Papers\n(.pdf, .md, .txt)"] --> RAG["exoskeleton rag-index\n(SQLite FTS5 + RRF)"]
    Ledger["Project-Local YAML Ledger\n(facts, studies, claims,\ncritiques, notes)"] --> Iterate["exoskeleton iterate\n(Hybrid C+D Read-Only Loop)"]
    Audit --> Iterate
    Raw -. "read-only sandbox" .-> Iterate
    Iterate -->|"gatekept YAML patches\n(--apply)"| Ledger
    Ledger --> Review["exoskeleton review\n(web scout & logic critics)"]
    RAG --> Brief["Free-Form LLM Brief\n(--brief-md) + Bespoke Charts"]
    Ledger --> Brief
    Audit --> Brief
    Review -->|"ratchet critiques & notes"| Ledger
    Brief --> Publish["exoskeleton publish\n(DOCX + 4-Axis Packets + ZIP)"]
    Ledger --> Validate["exoskeleton validate\n(snapshot JSON)"]
    Validate --> Diff["exoskeleton diff\n(prev.json -> curr.json)"]
```

---

## 3. Preventing Multi-AI Drift: Three Failure Modes & Their Guardrails

When multiple AI calls summarize, combine, and rewrite scientific findings sequentially, three predictable failure modes emerge. `synthesis-exoskeleton` counters each structurally:

### A. The Failure Funnel (Compounding Misinterpretation)
- **Failure mode:** Each summarization hop subtly shifts a denominator, drops a qualifier, swaps units, or mistakes an exploratory model output for a primary observation.
- **Guardrails:**
  - `ledger.py` separates primary empirical anchors (`facts.yaml`) from synthesized conclusions (`claims.yaml`) and tracks explicit `supported_by_facts` / `supported_by_studies` / `contradicted_by_*` edges.
  - `review.py`'s `logic_auditor` audits claim `derivation_chain` steps directly against primary `facts.yaml` and `studies_audit.json` (`link_ref`).
  - `iterate.py` sends read-only investigators straight back to raw source files (`model/*.py`, `output/*.csv`, `output/report.md`) and requires verbatim `file:line` receipts.

### B. Confidence Laundering
- **Failure mode:** High certainty on an observed baseline datum silently propagates onto an untested causal mechanism, or onto a model-only projection whose underlying study has an open pivotal bug.
- **Guardrails:**
  - `validate_ledger()` **hard-fails** if any `high_confidence` claim is targeted by an unresolved (`open`, `dissent`, or `evidence_limited`) `pivotal` critique.
  - `validate_ledger()` **hard-fails** if any **model-only** `high_confidence` claim (one without independent `supported_by_facts`) depends on a study that has an active `pivotal` critique.
  - `critiques.yaml` is ratchet-merged (`_atomic_ratchet_merge`): resolved and retracted items remain in the ledger permanently so future revisions cannot silently regress.

### C. Compression Drop (Lost Receipts During Prose Rewrites)
- **Failure mode:** A Round-1 critic or code investigator catches a crucial bug or exact denominator, yet a Round-2 author quietly drops that detail while condensing prose into a concise brief.
- **Guardrails:**
  - `exoskeleton iterate` **never loops by rewriting full executive prose**. Stage 1c emits structured claim-level JSON/YAML patches citing deterministic `receipt_id`s (`R-D1`, `R-T1-1`, `R-W1-1`).
  - `find_dropped_receipts()` deterministically compares all Stage-1 verified receipts against Stage-1c patches and explicit rejections, handing any omitted receipt straight to the Stage-2 read-only Gatekeeper for restoration.
  - Executive prose (`--brief-md`) is authored **once**, *after* the ledger passes Gatekeeper verification and `validate_ledger()`.

---

## 4. Recompute vs. Re-Simulate Boundary

Living synthesis stays fast by separating what recomputes in seconds from what genuinely demands new dynamical simulations:

- **Recomputes immediately (seconds to minutes):**
  - Ledger validation (`validate`), deterministic study audits (`audit`), snapshot diffs (`diff`)
  - Incremental RAG re-indexing and RRF querying (`rag-index`, `rag-query`)
  - Unit/price/specificity threshold arithmetic, Hybrid C+D forensic auditing (`iterate`), and web literature checks (`review`)
  - Regenerating standard/custom charts (`charts`) and republishing briefs/DOCX/ZIP (`publish`)
- **Flags for targeted re-simulation (hours):**
  - Nonlinear dynamical or mechanistic models whose underlying calibration baseline, structural transition, or intervention contract is invalidated by a newly ingested primary fact or code-level defect. Those triggers are recorded explicitly in `notes.yaml` (`kind: gap | untested_mechanism | data_need`) and `critiques.yaml`.

---

## 5. Pairing with Upstream Modeling Pipelines

`synthesis-exoskeleton` expects no vendor lock-in. Any study directory containing a standard subset of artifacts works out of the box with `exoskeleton audit`:

- `v3_run_meta.json` (run metadata, verification flags, runtime, holdout counts)
- `output/scenarios.csv` (numeric sanity: NaN/Inf/malformed detection + credible-interval ordering `ci_low <= point <= ci_high`)
- `output/holdout_seal_audit.json` (holdout sealing and look counts)
- `output/governance_appendix.md` (formal claim-tier counts, admission gate, open pivotal findings)
- Raw model source (`model/*.py`) and narrative reports (`output/report.md`) for read-only forensic inspection by `exoskeleton iterate`

Studies missing optional files are never coerced to "clean" or `0`; missing fields remain explicitly `null` (`None`) so downstream reviewers see exactly what was and was not verified.

---

## 6. No-Data Repository Hygiene

This repository stores **code, generic documentation, and purely synthetic tests only**:

- `.gitignore` excludes datasets (`*.csv`, `*.xlsx`, `*.parquet`, `*.sqlite*`, `*.npy`), generated artifacts (`*.pdf`, `*.docx`, `*.zip`, `*.png`), secrets (`.env*`), and common project folders (`data/`, `ledger/`, `projects/`, `derived/`, `releases/`).
- Every test in `tests/` constructs ephemeral synthetic fixtures under `pytest`'s `tmp_path` with zero real-world project data.
