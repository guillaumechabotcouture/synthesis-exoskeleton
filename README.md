# Synthesis Exoskeleton

A minimal, domain-agnostic Python toolkit (`v1.5.0`) for **living scientific evidence synthesis, read-only multi-LLM forensic verification, question-anchored argument outlining, epistemic triage of *in silico* vs. real-world experiments, and executive readout publishing** — built to pair cleanly above [`modeling-agentic`](https://github.com/guillaumechabotcouture/modeling-agentic) or any multi-study computational/empirical workflow.

> **No-data repository:** This repository stores **reusable code, generic documentation, and purely synthetic tests only**. Project data, ledgers, raw studies, papers, RAG indices, and generated reports live strictly outside this repo (and are blocked by `.gitignore`).

---

## Why Synthesis Exoskeleton?

Frontier LLMs are strong scientific reasoners, yet chaining AI summaries across a multi-study portfolio routinely triggers three failure modes: **failure funnels** (numbers/denominators drifting across hops), **confidence laundering** (uncertain model extrapolations inheriting primary-data certainty), and **compression drops** (prose rewriters silently dropping verified code-level catches).

`synthesis-exoskeleton` applies a **"Simplest Is Best"** design: let frontier models reason, investigate, chart, and write freely while enforcing **four timeless deterministic invariants**:

1. **Versioned YAML Ledger (`ledger.py`):** Minimal required fields (`facts.yaml`, `studies.yaml`, `claims.yaml`, `critiques.yaml`, `notes.yaml`) with referential integrity, finite CI ordering, optional study-level `readmission` schema validation, and a hard block preventing `high_confidence` claims from resting on unresolved `pivotal` critiques — including active pivotal study critiques on `supported_by_studies` (attaching `supported_by_facts` alone never silently waives study critiques; an explicit non-empty `independent_of_study_critiques` rationale backed by non-model primary facts and carrying no magnitudes from that study is required).
2. **Deterministic Audit, Quarantine Governance, Reference & Retraction Linter, Frozen Manifests & Incremental RAG (`audit.py`, `refs.py`, `bundle.py`, `rag.py`):** Programmatically audits raw study outputs (`scenarios.csv` NaN/Inf/CrI checks, holdout seals, governance metrics, per-run `output/claim_review.json` admission/tiers/open-objection counts, per-study `holdout_baseline_benchmarks` from `v3_verify_report.json`, `parameter_health`, `check_numeric_invariance`, explicit `skipped_checks` reporting so missing files or offline checks never silently pass), enforces full study-alias quarantine scanning (`[S#]`, `cite_key`, `short_id`, `display_id`, and brief-parsed Study Registry tables) with strict `quarantine_separated` + `quarantine_separation_note` verification and auditable study-level `readmission` (`directional_only` | `admitted`), verifies Quarantine/Excluded Studies appendix coverage (`verify_brief_claim_labels`), deterministically verifies numbered Markdown references/DOIs/PMIDs and optional Retraction Watch notices (`exo verify-refs --check-retractions`), freezes SHA-256 digests in snapshots and `MANIFEST.json` (`exo verify-bundle`), and maintains a ligature-normalized SQLite FTS5 + optional SHA-256 cached dense RRF RAG index over local full-text corpora.
3. **Empirically Validated Multi-LLM Verification, Eval Harness & Epistemic Planning (`iterate.py`, `review.py`, `evals.py`, `plan.py`):**
   - **`exoskeleton iterate` (Hybrid C+D):** Cross-provider closed-context Triage → Parallel Read-Only Micro-Investigators + Wild-Card Code Bug Hunter → Structured Claim-Level YAML Patching with deterministic receipt-drop checks → Fresh Read-Only Anti-Failure-Funnel Gatekeeper (**fail-closed**: missing or invalid gatekeeper verdicts are automatically rejected and counted in `missing_verdict_rejected`).
   - **`exoskeleton review` (`exo review`):** Independent fresh-context critics (`logic_auditor`, `quantitative_auditor`, `evidence_skeptic`, `contrarian`, live-web `literature_scout`), NATO-blinded meta-review prompts + deterministic `Cross-Reviewer Concerns Matrix`, plus a **2-phase primed review workflow** — 4 orthogonal truth-surface lenses (`physics_say_do`, `cross_study_logic`, `executive_quarantine`, and live-web `claim_skeptic`, runnable together via `--orthogonal-suite`) followed by a post-freeze **`editorial_polish`** copy-edit & rendered-page pass — ratcheting findings into `critiques.yaml` and open questions into `notes.yaml`.
   - **External Adversarial Literature & Precedent Recall Gate (`lit_audit.py`, `exo lit-audit`):** Internal code, ledger, and local-RAG auditors verify consistency only against what is already in the workspace; they systematically miss 5 external failure classes — **`precedent_novelty`** (`"first"`, `"zero"`, `"no published"`, `"none"`, `"untested"`), **`recent_readout_staleness`** (older benchmarks or pending readouts superseded in the latest 2 years), **`empirical_inversion`** (real-world field/cohort data flipping modeled thresholds or policy directives), **`primary_source_fidelity`** (denominator, baseline-vs.-acquired, incremental-vs.-absolute, or comparator drift), and **`field_agenda_obsolescence`** (recommended follow-up pilots already answered externally). `exo lit-audit plan` deterministically compiles `lit_audit_plan.json`, `lit_audit_prompts.md`, and an editable `lit_audit_log.yaml`; `exo lit-audit run --backend edison` optionally runs queries with per-query disk caching via a lazy `edison_client` import; and `exo lit-audit check` (plus optional `exo publish --lit-audit-log ... --strict-lit-audit`) enforces resolution, rationale, freshness, optional `evidence_quote`, and ledger propagation (`ledger_targets` verified against the loaded ledger or explicit `prose_only: true`) before release freeze.
   - **Injected-Bug + Clean-Control Eval Harness (`evals.py`):** 10 purely synthetic, domain-agnostic mini-bundles (7 defect cases + 2 embedded unscripted defects + 3 clean controls) with a **negation-aware scorer** (rejecting non-defect severities and sentence-level defect denials/exonerations) for A/B testing prompt/lens changes on Recall, Clean-Control FPR, and Unscripted Catch Rate.
   - **`exoskeleton plan`:** 3-stage **Epistemic Planner → Live Public-Data Resolver → Cross-Family Skeptic** that converts modeling diagnostics (holdout failures, `parameter_health` anomalies, human critiques, structural sign-flips, EVPI, code bugs) into a triaged Research Action Roadmap separating **Existing Public-Data Lookups** (resolved live), **Modelable *In Silico* Experiments**, and **Non-Modelable Real-World Measurements** (`next_steps.yaml` + `RESEARCH_ROADMAP.md`).
4. **Publishing, Per-Study Scorecard Charts, IR-Compiled Appendices, Byte-Exact Runnable Bundles & Snapshot Diffs (`charts.py`, `publish.py`, `bundle.py`, `diff.py`):** Renders 300-DPI standard + bespoke LLM-authored figures (with per-study host baseline grading in `plot_study_scorecard`), expands optional IR comment blocks (`<!-- EXO:BEGIN studies_table|claims_table|critiques_summary -->`) inside free-form Markdown briefs (`--brief-md`), surfaces per-run `claim_review.json` objection counts and scorecard disagreement warnings, packages standalone 4-Axis Evidence Packets + styled Word `.docx` + verified `.zip` bundles, builds hygiene-audited runnable AI-inspectable archives (`exo bundle` preserving byte-exact SHA-256 checksums on unmodified text files, copying the complete ledger + `custom_charts/`, and supporting repeatable `--include-path` and `--exclude-glob`), and emits concise snapshot diffs.

```mermaid
flowchart LR
    Raw["Raw Studies"] --> Audit["audit"]
    Lit["Local Papers"] --> RAG["rag-index / query"]
    Ledger["Local YAML Ledger"] --> Iterate["iterate (Hybrid C+D)"]
    Audit --> Iterate
    Raw -. "read-only" .-> Iterate
    Iterate -->|"validated --apply"| Ledger
    Ledger --> Review["review (logic & web)"]
    Review -->|"ratchet merge"| Ledger
    Ledger --> Plan["plan (in silico vs. empirical)"]
    Audit --> Plan
    Plan -->|"next_steps.yaml"| Publish["charts + publish (DOCX / ZIP)"]
    Ledger --> Publish
    RAG --> Publish
    Ledger --> Diff["validate + diff"]
```

---

## Documentation

| Guide | What You'll Find |
|---|---|
| **[Architecture & Epistemic Design](docs/ARCHITECTURE.md)** | Core design philosophy, dataflow, anti-failure-funnel guardrails, and recompute vs. re-simulate boundaries. |
| **[Iterative Loop (`Hybrid C+D`)](docs/ITERATIVE_LOOP.md)** | Deep dive on `exoskeleton iterate`, anonymized empirical benchmark rationale, checkpointing, and Gatekeeper verification. |
| **[Ledger, Audit & Chart Schemas](docs/SCHEMAS.md)** | Copy-pasteable YAML/JSON schemas for all 5 ledger files, `chart_specs.yaml`, `studies_audit.json`, and all validation rules. |
| **[CLI Reference & Workflows](docs/CLI_AND_WORKFLOWS.md)** | Flag-by-flag reference for all 15 CLI commands, end-to-end living-synthesis playbook, Python API, and troubleshooting. |
| **[Literature Notes (2025–2026)](docs/LIT_REVIEW_2025_2026.md)** | Synthesis of 2025–2026 agentic evidence-synthesis literature (with vintage-LLM caveats). |
| **[Original Architecture Plan](docs/PLAN.md)** | Historical design plan tracing `v0.1` through `v1.0.0`. |

---

## Quickstart

```bash
# Install with Word DOCX, 300-DPI charts, PDF/dense RAG, and pytest
pip install -e ".[docx,charts,rag,dev]"
pytest -v

# 1. Deterministically audit raw studies (all project files live outside this repo)
exoskeleton audit /path/to/ledger/studies.yaml -o /path/to/derived/studies_audit.json

# 2. Incrementally index & query local papers (BM25 works offline; add --openai-embed for dense RRF)
exoskeleton rag-index /path/to/rag_index /path/to/local_papers
exoskeleton rag-query /path/to/rag_index "intervention cost effectiveness" -k 5

# 3. Run Hybrid C+D investigative loop (dry-run by default; inspect report, then add --apply to commit)
exoskeleton iterate /path/to/ledger /path/to/studies_root /path/to/derived/iter_v2 \
  --studies-audit /path/to/derived/studies_audit.json \
  --prior-baseline /path/to/releases/v1/READOUT_BRIEF_v1.md

# 4. Run optional fresh-context multi-LLM critics (closed-context logic + opt-in web literature scout)
exoskeleton review /path/to/ledger/claims.yaml \
  --context /path/to/derived/studies_audit.json /path/to/ledger/facts.yaml \
  --critics codex:logic_auditor \
  --web-critics claude:literature_scout:sonnet \
  --critiques-yaml /path/to/ledger/critiques.yaml \
  --notes-yaml /path/to/ledger/notes.yaml \
  --digest-out /path/to/derived/REVIEW_DIGEST.md

# 5. Triage next-wave in silico experiments vs. non-modelable real measurements (resolving public-data lookups live)
exoskeleton plan /path/to/ledger /path/to/derived/plan_v2 \
  --studies-audit /path/to/derived/studies_audit.json \
  --review-digest /path/to/derived/REVIEW_DIGEST.md

# 6. Render 300-DPI standard + bespoke figures and publish brief + 4-Axis Packets + Roadmap + DOCX + ZIP
exoskeleton charts /path/to/derived/figures \
  --studies-audit /path/to/derived/studies_audit.json \
  --ledger /path/to/ledger \
  --chart-specs /path/to/ledger/chart_specs.yaml

exoskeleton publish /path/to/ledger /path/to/releases/v2 \
  --brief-md /path/to/freeform_brief.md \
  --studies-audit /path/to/derived/studies_audit.json \
  --figures-dir /path/to/derived/figures \
  --next-steps /path/to/derived/plan_v2/next_steps.yaml \
  --brief-stem READOUT_BRIEF_v2 \
  --docx \
  --zip-out /path/to/releases/Release_Packet_v2.zip

# 7. Package a runnable, hygiene-audited AI/colleague-inspectable bundle (+ optional ZIP, extra provenance & glob excludes)
exo bundle /path/to/ledger /path/to/releases/Inspectable_Bundle_v2 \
  --packet-dir /path/to/releases/v2 \
  --studies-audit /path/to/derived/studies_audit.json \
  --include-path provenance/commissions=/path/to/commissions \
  --include-path provenance/lit_audit=/path/to/derived/lit_audit \
  --exclude-glob "*unsealed*" \
  --version-label v2

# Emit all 4 Phase-1 orthogonal review lens prompts (and Phase-2 editorial_polish)
exo review --lens all --bundle /path/to/releases/Inspectable_Bundle_v2 --prompt-out /path/to/prompts
exo review --lens editorial_polish --bundle /path/to/releases/Inspectable_Bundle_v2 --prompt-out /path/to/prompts/editorial_polish.md

# Or copy examples/Makefile into your workspace for one-command from-scratch rebuilds:
#   make release         # audit -> validate -> charts -> publish (--strict-quarantine --docx) -> bundle (.zip)
#   make review-prompts  # all 4 Phase-1 orthogonal lenses + Phase-2 editorial_polish

# 8. External adversarial literature & precedent recall gate (plan -> optional live run -> pre-freeze check)
exo lit-audit plan /path/to/ledger --brief-md /path/to/freeform_brief.md \
  -o /path/to/derived/lit_audit --init-log /path/to/ledger/lit_audit_log.yaml
# Optional live execution (requires `pip install edison-client` and EDISON_PLATFORM_API_KEY):
# exo lit-audit run /path/to/derived/lit_audit/lit_audit_plan.json -o /path/to/derived/lit_audit/results --backend edison
exo lit-audit check /path/to/ledger/lit_audit_log.yaml --max-age-days 90 --strict
# Optionally gate `exo publish` on the audited log (records `lit_audit` in `publish_manifest.json`):
# exo publish /path/to/ledger /path/to/releases/v2 --lit-audit-log /path/to/ledger/lit_audit_log.yaml --strict-lit-audit

# 9. Verify numbered references/DOIs/PMIDs and snapshot & diff releases deterministically
exo verify-refs /path/to/freeform_brief.md --cache /path/to/derived/refs_cache.json
exoskeleton validate /path/to/ledger --studies-audit /path/to/derived/studies_audit.json --snapshot-out /path/to/snapshots/v2.json
exoskeleton diff /path/to/snapshots/v1.json /path/to/snapshots/v2.json
```

---

## Quarantine Separation & Study-Level Readmission Governance

`audit_quarantine_compliance()` enforces fail-closed policy quarantine across both the YAML ledger and compiled Markdown briefs (resolving full study aliases including `cite_key`, `short_id`, `display_id`, `[S#]`/`S#` positional tokens, and brief-parsed Study Registry tables):

- **`quarantine_separated: true` (on `claims.yaml`):** Never acts as a silent skip. It is honored **only** when:
  1. The claim has at least one non-quarantined supporting study (`high_confidence` and `directional_conditional` claims backed solely by quarantined studies cannot be exempted without study readmission);
  2. Every policy/ICER magnitude in `headline`, `claim`, `range_summary`, and `evidence_table` either carries an explicit quarantine/exploratory disclaimer **or** the claim records a non-empty `quarantine_separation_note` documenting which numbers come from admitted vs. quarantined studies; and
  3. No quarantined study's magnitudes appear unmarked in `headline` or `evidence_table`.
- **`readmission` (on `studies.yaml`):** Explicit, auditable mechanism to readmit a quarantined study:
  ```yaml
  readmission:
    status: directional_only   # or "admitted"
    approved_by: "Lead Reviewer"
    rationale: "Re-audited physics and verified ordering holds; absolute magnitudes remain provisional."
    audit_script: "audits/verify_study_01.py"  # optional
  ```
  `admitted` clears study quarantine; `directional_only` caps claims below `high_confidence` and continues to require explicit exploratory/directional caveats on any quoted policy magnitudes.

---

## Repository Layout

```text
synthesis-exoskeleton/
├── LICENSE
├── README.md
├── pyproject.toml
├── examples/
│   └── Makefile                # Domain-agnostic from-scratch rebuild DAG (`make release`, `make review-prompts`)
├── docs/
│   ├── ARCHITECTURE.md         # Core design, dataflow & anti-failure-funnel guardrails
│   ├── ITERATIVE_LOOP.md       # Hybrid C+D investigative loop & benchmark rationale
│   ├── SCHEMAS.md              # YAML ledger, chart_specs & studies_audit schemas
│   ├── CLI_AND_WORKFLOWS.md    # Complete CLI reference, end-to-end playbook & troubleshooting
│   ├── LIT_REVIEW_2025_2026.md # 2025-2026 literature notes
│   └── PLAN.md                 # Original minimal architecture plan
├── src/exoskeleton/
│   ├── ledger.py               # Minimal YAML ledger loader, validator & snapshot export
│   ├── lit_audit.py            # External adversarial literature & precedent recall planner, log gate & optional Edison runner
│   ├── audit.py                # Deterministic study-output, CSV integrity, parameter health, skipped-checks & numeric-invariance auditor
│   ├── refs.py                 # Stdlib Markdown bibliography, Crossref DOI, PubMed PMID & Retraction Watch verifier
│   ├── evals.py                # Synthetic injected-bug + clean-control eval harness for review lenses
│   ├── rag.py                  # Incremental ligature-normalized SQLite FTS5 + dense RRF RAG
│   ├── iterate.py              # Hybrid C+D investigative loop (triage -> investigators -> patch -> gatekeeper)
│   ├── review.py               # Fresh-context multi-LLM critic panel, NATO blinding, concerns matrix & ratchet merge
│   ├── plan.py                 # 3-stage epistemic triage: public-data lookups vs. in silico vs. real measurements
│   ├── charts.py               # Reusable 300-DPI standard + custom figure runner
│   ├── publish.py              # Master Brief, 4-Axis Evidence Packets, styled DOCX & ZIP
│   ├── questions.py            # Question-hierarchy DAG validator, orphan detector & ARGUMENT_OUTLINE.md compiler
│   ├── bundle.py               # Runnable, hygiene-audited AI- & colleague-inspectable bundle packager
│   ├── diff.py                 # Human-readable diff between release snapshots
│   └── cli.py                  # CLI entrypoint (`exoskeleton` / `exo`)
└── tests/
    ├── test_exoskeleton.py     # Purely synthetic core unit & regression tests
    ├── test_iterate.py         # Purely synthetic Hybrid C+D loop & gatekeeper tests
    └── test_plan.py            # Purely synthetic epistemic planner & roadmap tests
```

---

## License

MIT License — see [LICENSE](LICENSE).
