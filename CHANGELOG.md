# Changelog

All notable changes to `synthesis-exoskeleton` are documented here.

## [1.5.1] - 2026-12-18

### Fixed
- **Fail-closed `study_admission` precedence (`audit.py`):** Pre-recheck `claim_review.json` `study_admission="admit_scoped"` no longer overrides `verify_ok=False` or `recheck_verdict="SKIPPED"` when `governance_appendix.md` is absent; such runs remain `exploratory_withheld` (`quarantined=True`).
- **Accurate `open_pivotal_count` & scorecard comparison (`audit.py`, `bundle.py`):** Prefer `claim_review.json` `open_pivotal_fixable` ahead of partial `cross_model_critique.json` counts, include `open_pivotal_fixable` in `audit_scorecard_claim_review_consistency()` targets, and mark skipped-recheck counts with `*` in `AI_README.md`.
- **Accurate `REPRODUCE.md` holdout wording (`bundle.py`):** Explicitly distinguishes strictly excluded sealed holdout files from unlocked post-evaluation public surveillance tables in completed runs.

## [1.5.0] - 2026-12-18

### Fixed & Hardened
- **Short citation-token & alias quarantine scanning (`audit.py`, `publish.py`):**
  - `check_markdown_quarantine_leaks()` (aliased as `audit_brief_quarantine_compliance()`) and `audit_quarantine_compliance()` now resolve full study alias maps (`build_study_alias_map()`), covering canonical `study_id`, `cite_key`, `short_id`, `display_id`, `[S#]`/`S#` tokens (including compound/range citations like `[S14, S17]` and `[S15–S18]`), deterministic `studies.yaml` ordering, and `[S#] -> study_id` mappings parsed directly from the brief's Study Registry tables. Warnings report both matched aliases and canonical IDs.
  - Closed the silent `quarantine_separated: true` bypass: separation is now honored only when non-quarantined supporting studies exist, a non-empty `quarantine_separation_note` (or explicit disclaimers on every magnitude-bearing field) is present, and no quarantined study's magnitudes appear unmarked in `headline` or `evidence_table`. Claims backed solely by quarantined studies cannot exempt `high_confidence` or `directional_conditional` tiers via `quarantine_separated: true`.
  - Added auditable study-level `readmission` schema (`{status: "directional_only" | "admitted", approved_by, rationale, audit_script?}`) validated in `validate_ledger()` and enforced in `audit.py` and `publish.py` (`directional_only` caps claims below `high_confidence` and still requires caveats on quoted magnitudes).
- **Closed `supported_by_facts` critique-waiver loophole & ingested per-run `claim_review.json` (`ledger.py`, `audit.py`, `publish.py`):**
  - `validate_ledger()` no longer allows attaching `supported_by_facts` alone to waive active pivotal critiques on `supported_by_studies` for `high_confidence` claims. Claims must either omit critiqued studies from `supported_by_studies` or record an explicit non-empty `independent_of_study_critiques` rationale backed by non-model primary facts (`source_type` not starting with `model`), with no direct pivotal critique on the claim and no policy magnitudes quoted from that study.
  - `audit_study_dir()` now ingests per-run `output/claim_review.json` (`run_study_admission`, `run_claim_tiers`, `run_tier_counts`, `run_open_findings_count`, `run_open_high_findings_count`, `run_open_pivotal_fixable`, `run_recheck_verdict`, `run_all_policy_claims_withheld`) and per-study `holdout_baseline_benchmarks` from `v3_verify_report.json` (`host_baseline_wape`, `host_linear_wape`, `beats_flat_last_train`, `beats_linear_trend`).
  - `audit_quarantine_compliance()` flags non-withheld synthesis claims citing studies whose `claim_review.json` marks the run blocked or all policy claims withheld (never permitting `high_confidence`; requiring explicit readmission or `run_review_override` rationale for `directional_conditional`).
  - Added `verify_brief_claim_labels()` to ensure quarantined/withheld studies appear in a Quarantine/Excluded Studies appendix and are not labeled high-confidence in prose, plus `audit_scorecard_claim_review_consistency()` in `publish.py` to surface per-run objection counts and flag scorecard disagreements against `claim_review.json`.
- **Fail-closed gatekeeper & negation-aware eval scorer (`iterate.py`, `evals.py`):**
  - `resolve_final_patch_plan()` now fails closed: missing or invalid gatekeeper verdicts are rejected rather than defaulted to `"approve"`, recording `missing_verdict_rejected` and `missing_verdict_patch_ids` in the plan, `IterateResult`, CLI output, and `ITERATION_REPORT.md`.
  - Hardened `_finding_matches_bug()` in `evals.py` to reject explicit non-defect severities and sentence/clause-level defect denials or exonerations while preserving genuine bug reports containing legitimate domain negations and decimal literals.
- **External literature-audit ledger propagation (`lit_audit.py`, `publish.py`, `cli.py`):**
  - `check_lit_audit_log()` (aliased as `audit_lit_audit_compliance()`) checks that `status == "patched"` entries record non-empty `ledger_targets` (validated against the loaded ledger/questions when supplied via `ledger`, `ledger_dir`, or CLI `--ledger`) or explicitly set `prose_only: true` with rationale, emitting a warning otherwise; also cleanly supports optional `evidence_quote`.
- **Byte-exact bundling, complete ledger copy, extra provenance includes & per-study chart baselines (`bundle.py`, `charts.py`, `cli.py`):**
  - `_copy_if_safe()` now preserves unmodified text files byte-for-byte via `shutil.copy2()` (keeping CRLF `\r\n`, BOM, and exact SHA-256 checksums) and preserves line endings via `newline=""` when local paths are scrubbed.
  - `build_inspectable_bundle()` (aliased as `build_bundle()`, with `verify_bundle()` alias) now copies all `.yaml`/`.yml` files (plus `lit_audit_log.json` and `custom_charts/`) from `ledger_dir` into `synthesis/ledger/`, and adds repeatable `--include-path` / `extra_includes` and `--exclude-glob` / `exclude_patterns`, all hashed in `MANIFEST.json` and verified by `verify_bundle_manifest()`.
  - `plot_study_scorecard()` in `charts.py` grades each study bar against its own per-study `host_baseline_wape` / `beats_flat_last_train` (with a per-bar baseline marker and neutral grey for studies without a host baseline), falling back cleanly to `naive_benchmark_wape` when per-study host baselines are absent.

## [1.4.0] - 2026-12-16
- Added Question-Hierarchy DAG & orphan auditor (`exo outline`), per-question RAG precedent retrieval (`--rag-db`), external adversarial literature recall gate (`exo lit-audit`), `posterior_diagnostics.json` staleness checks, and blind `cold_reader` / `writing_teacher` review lenses.

## [1.3.0] - 2026-12-16
- Added Retraction Watch integration, explicit `skipped_checks`, frozen SHA-256 manifests (`exo verify-bundle`), synthetic 10-case eval harness, NATO reviewer blinding, and cross-reviewer concerns matrix.

## [1.2.0] - 2026-12-16
- Added MIT license, runnable inspectable bundles (`exo bundle`), parameter/physics health auditing, quarantine compliance enforcement, and primed orthogonal review lenses.
