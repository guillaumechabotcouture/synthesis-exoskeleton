# CLI Reference, Workflows & Troubleshooting

Complete command reference, end-to-end living-synthesis playbook, Python API quick reference, and operational best practices for `synthesis-exoskeleton v1.4.0`.

---

## 1. Installation & Optional Extras

Requires Python `>=3.11`. Core installation depends only on `pyyaml`.

```bash
# Core (ledger, audit, diff, iterate, review via CLI providers, BM25 RAG)
pip install -e .

# Recommended full local workstation install
pip install -e ".[docx,charts,rag,dev]"

# Optional direct SDK API providers (if not using CLI tools)
pip install -e ".[api]"
```

| Extra | Packages | Unlocks |
|---|---|---|
| *(core)* | `pyyaml` | `validate`, `audit`, `diff`, `iterate`, `review`, `plan`, `rag-index`/`rag-query` (BM25), Markdown `publish` |
| `[docx]` | `python-docx` | Publication-grade styled Word `.docx` export (`publish --docx`, `docx`) |
| `[charts]` | `matplotlib` | 300-DPI standard figures (`charts`) |
| `[rag]` | `openai`, `pypdf` | PDF text extraction + dense OpenAI embedding RRF fusion (`--openai-embed`) |
| `[api]` | `openai`, `anthropic` | Direct `openai_api` and `anthropic_api` critic/iterate providers |
| `[dev]` | `pytest` | Full offline synthetic test suite (`pytest -v`) |

> **CLI Providers:** `codex`, `claude`, and `gemini` are invoked via subprocess with clean isolated environments (`CLAUDECODE` stripped and `~/.local/bin:/opt/homebrew/bin:/usr/local/bin` prepended to `PATH`). Ensure whichever CLI provider(s) you select are authenticated on your machine.

---

## 2. Complete CLI Reference (`exoskeleton`)

### `exoskeleton audit`
Deterministically inspects every study directory registered in `studies.yaml` (run metadata, `scenarios.csv` NaN/Inf/CrI integrity, holdout seals, governance appendix counts).

```bash
exoskeleton audit <studies_yaml> [-o <studies_audit.json>]
```

### `exoskeleton validate`
Runs all epistemic and referential integrity checks on a local YAML ledger. Exits `0` on `PASS` and `1` on `FAIL` (never writes `--snapshot-out` on failure).

```bash
exoskeleton validate <ledger_dir> \
  [--studies-audit <studies_audit.json>] \
  [--snapshot-out <snapshots/vN.json>]
```

### `exoskeleton diff`
Compares two exported JSON snapshots across `facts`, `studies`, `claims`, `critiques`, `notes`, and `studies_audit`.

```bash
exoskeleton diff <prev_snapshot.json> <curr_snapshot.json> [--json]
```

### `exoskeleton rag-index` & `exoskeleton rag-query`
Incrementally indexes local `.pdf`, `.md`, `.txt`, and `.rst` corpora into a single ligature-normalized SQLite FTS5 database, with optional SHA-256 cached dense OpenAI embeddings fused via Reciprocal Rank Fusion (RRF).

```bash
# Offline BM25 index (fast, zero API calls)
exoskeleton rag-index <index_dir> <file_or_dir> [<file_or_dir> ...]

# Hybrid BM25 + dense embeddings (incremental: only hashes new/changed chunks)
exoskeleton rag-index <index_dir> <file_or_dir> --openai-embed [--embed-model text-embedding-3-large]

# Read-only multi-query RRF retrieval (fails loudly on missing index)
exoskeleton rag-query <index_dir> "<query 1>" ["<query 2>" ...] [-k 8] [--openai-embed]
```

### `exoskeleton iterate`
Runs the 4-stage **Hybrid C+D** investigative synthesis loop (see [ITERATIVE_LOOP.md](ITERATIVE_LOOP.md)). Non-destructive dry-run by default; validates via `validate_ledger()` before atomic commit when `--apply` is supplied.

```bash
exoskeleton iterate <ledger_dir> <studies_root> <out_dir> \
  [--draft <draft.md>] \
  [--prior-baseline <prev_brief.md>] \
  [--studies-audit <studies_audit.json>] \
  [--triage-provider codex] \
  [--investigator-provider codex] \
  [--patcher-provider claude] \
  [--gatekeeper-provider codex] \
  [--max-tickets 4] \
  [--no-wildcard] \
  [--max-rounds 1] \
  [--no-resume] \
  [--apply]
```

### `exoskeleton review` (`exo review`)
Runs independent fresh-context multi-LLM critics in parallel isolated temporary directories, separating concrete defect critiques (`critiques.yaml`) from open questions/blind spots (`notes.yaml`), or emits a non-caging primed review prompt via `--lens`.

```bash
exoskeleton review [<draft.md>] \
  [--context <file1> <file2> ...] \
  [--lens physics_say_do|cross_study_logic|executive_quarantine|claim_skeptic|editorial_polish|all] \
  [--orthogonal-suite <provider[:model]>] [--offline] \
  [--bundle <inspectable_bundle_dir>] \
  [--print-prompt] [--prompt-out <prompt.md>] \
  [--critics <provider:role[:model]> ...] \
  [--web-critics <provider:role[:model]> ...] \
  [--allow-web] \
  [--critiques-yaml <ledger/critiques.yaml>] \
  [--notes-yaml <ledger/notes.yaml>] \
  [--digest-out <REVIEW_DIGEST.md>]
```

Built-in critic roles (`ROLE_PROMPTS` in `review.py`):
- `logic_auditor` — formal `derivation_chain` and `fact/study -> claim` anti-failure-funnel & confidence-laundering auditor (`link_ref`).
- `quantitative_auditor` — unit, denominator, interval, arithmetic, and `>3×` cross-study divergence auditor.
- `evidence_skeptic` — empirical skeptic checking over-extrapolations and omitted caveats.
- `contrarian` — structural/mechanistic contrarian testing transportability and internal contradictions.
- `literature_scout` — pair with `--web-critics` to cross-check recent trials/surveillance with live web search (`--tools=WebSearch,WebFetch` on Claude, `--search` on Codex) and verbatim URLs/DOIs/PMIDs.

Non-caging orthogonal primed review lenses (`PRIMED_REVIEW_LENSES` / `ORTHOGONAL_REVIEW_LENSES` in `review.py`, covering 4 orthogonal truth surfaces via `--lens <name|all>` or `--orthogonal-suite <provider[:model]>`):
- `physics_say_do` *(code & physics)* — execution-capable physics, numerics & say–do auditor (burn-in/`dt` stationarity, prior–posterior shifts & fixed constants, design-memo vs. engine-code conformance, attribution vs. observation-layer misses, plus open-ended red-flag hunting).
- `cross_study_logic` *(cross-study coherence)* — cross-study synthesis, physics-comparison & gap critic (sibling-study anomalies/contradictions, separating *in-silico modelable* next experiments from *empirical field-data gaps*, and missed high-value insights/figures).
- `executive_quarantine` *(clarity & quarantine)* — skeptical executive reader & quarantine auditor (plain-language clarity, honest `human` vs. `ai_agent` labels, clickable provenance, zero leakage of withheld/blocked ICERs into policy headlines).
- `claim_skeptic` *(external facts & headline claims; web-enabled by default in `--orthogonal-suite`)* — adversarial base-rate & external fact-checker targeting page-1 / carried-forward preamble claims, universal negatives (`0 of N`, `first`, `never`) verified programmatically rather than via top-`k` RAG, live external prior-art/DOI/surveillance checks, and headline-to-receipt arithmetic/unit verification.

Recommended 2-phase quality-convergence loop:
1. **Phase 1 — Truth & Quarantine Convergence:** Run all 4 orthogonal lenses in parallel (`--orthogonal-suite <provider>` or `--lens all`), patch every verified pivotal defect, and re-verify modified + page-1 claims until a pass finds `0` new pivotal errors.
2. **Phase 2 — Post-Freeze Editorial & Visual-Layout Polish (`--lens editorial_polish`):** After factual patches freeze, run one dedicated fresh-context copy-editor pass to untangle patch-bloated sentences and narrow table cells, remove unexplained jargon, preserve strict numeric & quarantine invariance, and visually inspect rendered `.docx`/PDF pages before final release.

### `exoskeleton bundle` (`exo bundle`)
Packages a self-contained, runnable, fail-closed hygiene-audited evidence bundle (`MANIFEST.json`, `AI_README.md` with honest human vs. AI provenance counts, `REPRODUCE.md`, `synthesis/`, and `studies/<study_id>/` including pure model code, outputs, audit JSONs, and safe non-sealed training data from `data_collected/` or `data/`). Strictly excludes secrets, sealed holdouts/redacted paths (`holdouts.csv`, `*rct_holdout*`, `raw_archives`, `local_redacted`, `withhold*`), caches (`__pycache__`, `.git`, `.pyc`, `.npz`, `.pkl`), oversized files (`> --max-data-file-mb`, default 15 MB), and sanitizes absolute local home paths.

```bash
exo bundle <ledger_dir> <out_dir> \
  [--packet-dir <published_release_dir>] \
  [--studies-audit <studies_audit.json>] \
  [--extra-audit <digest.md> ...] \
  [--brief-stem READOUT_BRIEF] \
  [--title "Scientific Synthesis & Runnable Study Archive"] \
  [--version-label v1] \
  [--pending <study_id> ...] \
  [--max-data-file-mb 15.0] \
  [--study-docx] \
  [--no-zip | --zip-out <bundle.zip>]
```

### `exoskeleton plan`
Runs the 3-stage **Epistemic Planner → Live Public-Data Resolver → Cross-Family Skeptic** loop over the audited ledger and modeling diagnostics. Separates every unresolved uncertainty into three mutually exclusive buckets — **Existing Public-Data Lookups** (resolved live before proposing new work), **Modelable *In Silico* Experiments** (requiring `why_modelable`, `<=3-4` levers, real status-quo comparator, and `decision_flipped`), and **Non-Modelable Real-World Measurements** (requiring `why_non_modelable` identifiability receipts and numeric `decision_gate`) — writing `next_steps.yaml`, `RESEARCH_ROADMAP.md`, and `plan_trace.json`.

```bash
exoskeleton plan <ledger_dir> <out_dir> \
  [--studies-audit <studies_audit.json>] \
  [--review-digest <REVIEW_DIGEST.md>] \
  [--iteration-report <ITERATION_REPORT.md>] \
  [--draft <READOUT_BRIEF.md>] \
  [--planner-provider claude] \
  [--resolver-provider codex] \
  [--skeptic-provider codex] \
  [--max-lookups 6] \
  [--no-resolve-lookups] \
  [--no-resume]
```

### `exoskeleton charts`
Renders 300-DPI standard figures (scorecard, interval comparisons, observed-vs-predicted reality checks) plus bespoke LLM-authored Python chart scripts, writing `figures_manifest.json`.

```bash
exoskeleton charts <out_dir> \
  [--studies-audit <studies_audit.json>] \
  [--chart-specs <chart_specs.yaml>] \
  [--ledger <ledger_dir>]
```

### `exoskeleton publish` & `exoskeleton docx`
Validates the ledger, generates standalone per-claim 4-Axis Evidence Packets (`evidence_packets/<claim_id>.md` + index), compiles any optional IR appendix blocks (`<!-- EXO:BEGIN studies_table -->`, `<!-- EXO:BEGIN claims_table -->`, `<!-- EXO:BEGIN critiques_summary -->`) inside free-form Markdown briefs (`--brief-md`, recommended) or renders the YAML fallback draft, compiles a styled Word `.docx`, and optionally creates a manifest-verified `.zip` bundle.

```bash
exoskeleton publish <ledger_dir> <out_dir> \
  [--brief-md <freeform_brief.md>] \
  [--studies-audit <studies_audit.json>] \
  [--narrative <narrative.yaml>] \
  [--rag-hits <rag_hits_by_claim.json>] \
  [--figures-dir <figures_dir>] \
  [--next-steps <next_steps.yaml>] \
  [--brief-stem READOUT_BRIEF] \
  [--docx] \
  [--zip-out <release_bundle.zip>] \
  [--strict-quarantine]

# Standalone Markdown (+ embedded PNGs) -> styled Word .docx
exoskeleton docx <brief.md> [-o <brief.docx>]
```

### `exoskeleton verify-refs` (`exo verify-refs`)
Deterministically lints numbered references under `References`/`Sources`/`Bibliography` headings: checks duplicate or gapped indices, heading count-range mismatches (e.g. `([1]–[38])`), dangling inline `[N]` body citations, unused references (warnings), explicit `skipped_checks` reporting (so offline or rate-limited skips never silently pass), and — when online — verifies DOIs against Crossref (with `doi.org` CSL-JSON fallback), PMIDs against NCBI PubMed E-utilities, and optionally retractions/expressions-of-concern via CrossRef's Retraction Watch CSV (`--check-retractions`, respecting chronologically later reinstatements). Exits `0` on `PASS` and `1` on `FAIL`.

```bash
exo verify-refs <brief.md> [--offline] [--cache <refs_cache.json>] [--check-retractions] [--rw-cache <retraction_watch.csv>] [--json]
```

### `exoskeleton outline` (`exo outline`)
Audits a Question Hierarchy (`questions.yaml`) against the verified YAML ledger — checking topological `depends_on` presentation order (no forward-reference cycles), blocking quarantined/retracted evidence from `evidence_strong`, flagging orphaned active claims or primary facts — and compiles a pre-audited `ARGUMENT_OUTLINE.md` writer blueprint separating Main Paper anchors from Technical Supplement items.

```bash
exo outline <ledger_dir> <questions.yaml> [--studies-audit <studies_audit.json>] [-o ARGUMENT_OUTLINE.md] [--strict-orphans] [--json]
```

### `exoskeleton verify-bundle` (`exo verify-bundle`)
Verifies that every file on disk inside a built inspectable bundle matches the frozen SHA-256 digests recorded in `MANIFEST.json` (`integrity.files` and `integrity.bundle_sha256`), failing loudly on any 1-byte modification, missing file, or unexpected untracked extra file.

```bash
exo verify-bundle <bundle_dir> [--json]
```

---

## 3. End-to-End Living-Synthesis Playbook

Recommended layout in your **project workspace** (kept strictly outside `synthesis-exoskeleton`):

```text
my_project/
├── raw_studies/         # Raw simulation / analytical study directories (read-only input)
├── papers/              # Local PDF/Markdown literature corpus
├── ledger/              # Versioned YAML truth: facts, studies, claims, critiques, notes, chart_specs
├── rag_index/           # Local SQLite HybridRAG database
├── derived/             # studies_audit.json, iter_vN/, figures/, REVIEW_DIGEST.md
├── snapshots/           # v1.json, v2.json, ...
└── releases/            # v1/, v2/ (READOUT_BRIEF.docx, evidence_packets/, .zip)
```

### Step-by-Step Release Cycle (Wave N → Wave N+1)

1. **Audit raw studies deterministically:**
   ```bash
   exoskeleton audit ledger/studies.yaml -o derived/studies_audit_v2.json
   ```
2. **Refresh local full-text RAG index (incremental):**
   ```bash
   exoskeleton rag-index rag_index papers/ --openai-embed
   exoskeleton rag-query rag_index "core policy question" -k 8 --openai-embed
   ```
3. **Run Hybrid C+D investigative verification (dry-run → inspect → zero-cost apply):**
   ```bash
   exoskeleton iterate ledger/ raw_studies/ derived/iter_v2 \
     --studies-audit derived/studies_audit_v2.json \
     --prior-baseline releases/v1/READOUT_BRIEF_v1.md
   # Inspect derived/iter_v2/ITERATION_REPORT.md, then commit from checkpoints:
   exoskeleton iterate ledger/ raw_studies/ derived/iter_v2 \
     --studies-audit derived/studies_audit_v2.json \
     --prior-baseline releases/v1/READOUT_BRIEF_v1.md \
     --apply
   ```
4. **Run targeted web literature scout (pass a compact claims extract, not a 40 KB brief):**
   ```bash
   exoskeleton review ledger/claims.yaml \
     --context ledger/facts.yaml derived/studies_audit_v2.json \
     --web-critics claude:literature_scout:sonnet \
     --critiques-yaml ledger/critiques.yaml \
     --notes-yaml ledger/notes.yaml \
     --digest-out derived/WEB_SCOUT_DIGEST_v2.md
   ```
5. **Render 300-DPI standard + bespoke LLM-authored charts:**
   ```bash
   exoskeleton charts derived/figures_v2 \
     --studies-audit derived/studies_audit_v2.json \
     --ledger ledger/ \
     --chart-specs ledger/chart_specs.yaml
   ```
6. **Author free-form executive brief (`derived/READOUT_BRIEF_v2.md`), publish & diff:**
   ```bash
   exoskeleton validate ledger/ --studies-audit derived/studies_audit_v2.json --snapshot-out snapshots/v2.json
   exoskeleton diff snapshots/v1.json snapshots/v2.json > derived/DIFF_v1_to_v2.md
   exoskeleton publish ledger/ releases/v2 \
     --brief-md derived/READOUT_BRIEF_v2.md \
     --studies-audit derived/studies_audit_v2.json \
     --figures-dir derived/figures_v2 \
     --brief-stem READOUT_BRIEF_v2 \
     --docx \
     --zip-out releases/Release_Packet_v2.zip
   ```
7. **Visual QA Gate (before sharing):**
   - Inspect every PNG in `derived/figures_v2/` for clipped labels, overlapping legends, or truncated titles.
   - Export `READOUT_BRIEF_v2.docx` to PDF and visually inspect every rendered page for clean table column widths, no orphan headings, and legible figure sizing.

---

## 4. Python API Quick Reference

All major entrypoints are re-exported directly from `exoskeleton`:

```python
from exoskeleton import (
    PRIMED_REVIEW_LENSES,
    CriticSpec,
    HybridRAG,
    IterateConfig,
    audit_studies_registry,
    build_inspectable_bundle,
    build_primed_review_prompt,
    check_numeric_invariance,
    compile_docx,
    compile_ir_blocks,
    diff_snapshots,
    export_snapshot,
    format_diff_markdown,
    generate_standard_charts,
    load_ledger,
    publish_release,
    run_blind_review_panel,
    run_hybrid_iteration,
    validate_ledger,
    verify_markdown_references,
)
```

---

## 5. Troubleshooting & Best Practices

- **Web-enabled critic times out on large drafts:** Pass a compact `claims.yaml` extract (instead of a 40 KB full narrative brief) to `exoskeleton review --web-critics ...` so the model spends its budget searching literature rather than re-reading prose.
- **`validate_ledger()` fails with `marked 'high_confidence' while pivotal critique ... is 'open'`:** This is the anti-confidence-laundering guard working as designed. Either downgrade the claim's `tier` (e.g., to `directional_conditional` or `evidence_limited`) OR fix the underlying issue and mark the critique `status: resolved` with a non-empty `resolution`.
- **`exoskeleton iterate --apply` refuses to commit:** Inspect `validation_errors` in `final_patch_plan.json` or Section 5 of `ITERATION_REPORT.md`. Fix the offending patch or ledger entry and re-run — checkpoints ensure already-verified stages do not need to re-run.
- **Re-running `iterate` from scratch after major code/ledger changes:** Pass `--no-resume` or target a fresh `<out_dir>` so stale checkpoints are not reused.
- **Keeping dense RAG private:** `HybridRAG.index_paths()` only embeds chunks belonging to files explicitly passed in that call, leaving offline-only documents strictly on BM25 without ever sending them to an external embedding API.
