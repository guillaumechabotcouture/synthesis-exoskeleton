# Ledger, Audit & Chart Schemas

All project data lives **outside** the `synthesis-exoskeleton` repository in a project-local directory (for example, `my_project/ledger/`). Every YAML file enforces **minimal required fields** and preserves any extra custom metadata untouched.

Each ledger file accepts either a top-level mapping keyed by its section name (recommended) or a top-level YAML list.

---

## 1. `facts.yaml` — Primary Empirical Anchors

Primary data, survey values, trial outcomes, and accounting baselines that exist independently of computational models.

- **Required:** `id` (unique string), `statement` (non-empty string)
- **Validated if present:** `ci_low`, `ci_high` (must be finite numbers with `ci_low <= ci_high`)
- **Common optional fields:** `value`, `unit`, `citation`, `year`, `recorded_on`, `source_type`

```yaml
facts:
  - id: F01
    statement: "Baseline national survey reports 10.0% prevalence (95% CI 8.0–12.0%)."
    value: 10.0
    ci_low: 8.0
    ci_high: 12.0
    unit: percent
    citation: "National Survey Consortium 2024 (DOI: 10.1000/example)"
    recorded_on: 2025-01-15
```

---

## 2. `studies.yaml` — Computational or Empirical Study Registry

Maps each `study_id` to its raw output directory on disk (relative paths resolve against `studies.yaml.parent`).

- **Required:** `study_id` (unique string)
- **Used by `exoskeleton audit`:** `path` (relative or absolute path to study directory)
- **Common optional fields:** `wave`, `title`, `archetype`, `status`, `cite_key`, `short_id`, `display_id`, `index`, `readmission`, `notes`
- **Auditable study-level `readmission` (validated if present):**
  - `status` ∈ `{directional_only, admitted}`
  - `approved_by` (non-empty string)
  - `rationale` (non-empty string)
  - `audit_script` (optional path/command string)

```yaml
studies:
  - study_id: sim-01-baseline
    wave: w1
    path: ../raw_studies/sim-01-baseline
    cite_key: "[S1]"
    title: "Setting A baseline portfolio model"
    status: active
```

---

## 3. `claims.yaml` — Synthesized Claims & Retraction Guards

Synthesized conclusions backed by facts and/or studies. Retracted or superseded claims stay in `claims.yaml` permanently as regression guards (`Do-Not-Regress`).

- **Required:** `claim_id` (unique string), `claim` (non-empty full claim text)
- **Validated if present:**
  - `tier` ∈ `{high_confidence, directional_conditional, evidence_limited, exploratory_withheld, retracted}`
  - `supported_by_facts`, `contradicted_by_facts` → must exist in `facts.yaml`
  - `supported_by_studies`, `contradicted_by_studies` → must exist in `studies.yaml`
  - `superseded_by` → must exist in `claims.yaml` and cannot equal `claim_id`
- **Rich optional fields rendered by `exoskeleton publish` (4-Axis Evidence Packets & Master Brief):**
  - `title`, `headline`, `theme`
  - `origin_tag` ∈ `{new_primary_data, accounting_reconciliation, new_model_inference, extends_prior_art, confirmed_prior_art, retracted}`
  - `credence_band` (e.g., `"High (0.80–0.95)"`, `"Moderate (0.50–0.75)"`)
  - `range_summary`, `key_caveat`, `how_achieved`, `pre_registered_expectation`, `why_it_matters`
  - `reopen_or_flip_trigger` (or `what_would_flip_it`), `retraction_or_supersession_reason`
  - `derivation_chain` (ordered list of logical steps audited by `logic_auditor`)
  - `update_log` (pseudo-Bayesian belief log: `[{wave, prior, evidence, posterior}]`)
  - `evidence_table` (either list of row dicts or `{headers: [...], rows: [[...]]}`)
  - `quarantine_separated` (boolean) + `quarantine_separation_note` (non-empty string explaining which magnitudes come from admitted vs. quarantined studies; honored only when at least one non-quarantined supporting study is present and no quarantined study magnitudes appear unmarked in `headline` or `evidence_table`)
  - `independent_of_study_critiques` (non-empty string rationale required for a `high_confidence` claim to cite a study with an active pivotal critique alongside non-model primary facts, provided no policy magnitudes are quoted from that study)
  - `run_review_override` (non-empty string rationale or `{approved_by, rationale}` allowing a `directional_conditional` claim to cite a study whose per-run `claim_review.json` marked the run blocked or all policy claims withheld)
  - `iteration_receipts` (automatically appended by `exoskeleton iterate --apply`)

```yaml
claims:
  - claim_id: C01
    title: "Option X requires $125M/yr net budget"
    headline: "Option X requires $125M/yr net new annual cash ($133M minus $8M baseline offset)."
    theme: "Fiscal & Allocation"
    origin_tag: accounting_reconciliation
    tier: high_confidence
    credence_band: "High (0.85–0.95)"
    claim: "Replacing legacy pathway A with option X requires $125M/yr net new annual funding."
    supported_by_facts: [F01]
    supported_by_studies: [sim-01-baseline]
    contradicted_by_facts: []
    contradicted_by_studies: []
    range_summary: "$120M–$132M/yr across sensitivity bounds"
    how_achieved: "Cross-study reconciliation of gross vs. net supply offsets in model code."
    why_it_matters: "Prevents double-counting baseline supply savings during budget sizing."
    key_caveat: "Assumes unit reagent pricing holds at scale."
    reopen_or_flip_trigger: "Unit cartridge pricing falls below $4/test at national volumes."
    derivation_chain:
      - "Step 1: Anchor annual test volume to national registry (F01)."
      - "Step 2: Subtract existing legacy reagent spend from gross Option X procurement."
    update_log:
      - wave: "Wave 1"
        prior: "0.70"
        evidence: "Initial gross-only budget estimate ($133M/yr)."
        posterior: "0.75"
      - wave: "Wave 2"
        prior: "0.75"
        evidence: "Code-level net reconciliation deducting $8M legacy reagent spend."
        posterior: "0.90"
```

---

## 4. `critiques.yaml` — Persistent Defect & Dissent Ratchet

Records human, deterministic, and multi-LLM critiques (`review.py` and `iterate.py` ratchet-append here atomically without deleting prior entries).

- **Required:** `critique_id` (unique string)
- **Validated fields:**
  - `severity` ∈ `{pivotal, non_pivotal}` (defaults to `non_pivotal` if omitted)
  - `status` ∈ `{open, resolved, evidence_limited, dissent}` (defaults to `open` if omitted)
  - `author_type` (optional) ∈ `{human, ai_agent}` — when omitted, `classify_author_type()` safely defaults to `ai_agent` unless unmistakably marked human, so AI critiques are never mislabeled under human-review headings
  - `targets`: list of IDs in `claims`, `studies`, `facts`, or `"general"` (**at least one target is required when `severity == "pivotal"`**)
  - `resolution`: **required non-empty string** whenever `status == "resolved"`
- **Common optional fields:** `author`, `author_type`, `provider`, `model`, `role`, `link_ref`, `summary`, `evidence_basis`, `suggested_fix`, `iteration_receipts`

```yaml
critiques:
  - critique_id: CR01
    author: codex-logic_auditor-1
    author_type: ai_agent
    severity: pivotal
    status: resolved
    targets: [C01, sim-01-baseline]
    link_ref: "C01:step-2"
    summary: "Gross procurement cost was added to net offset without deducting baseline reagents."
    evidence_basis: "sim-01-baseline/model/reproduce.py:L142-L150"
    resolution: "Reconciled net annual cash to $125M/yr and verified against baseline table."
```

---

## 5. `notes.yaml` — Open Questions, Blind Spots & Reviewer Annotations

Separate channel from `critiques.yaml` so exploratory questions and future data needs never falsely trigger defect gates.

- **Required:** `note_id` (unique string)
- **Validated:**
  - every entry in `targets` must exist in `claims`, `studies`, `facts`, or equal `"general"`
  - `author_type` (optional) ∈ `{human, ai_agent}` (defaults safely to `ai_agent` when omitted unless unmistakably marked human)
- **Common optional fields:** `author`, `author_type`, `date`, `kind` ∈ `{gap, question, untested_mechanism, data_need}`, `text`, `why_it_matters`, `suggested_action`

```yaml
notes:
  - note_id: Q01
    author: Dr. A. Expert
    author_type: human
    date: 2025-03-01
    kind: data_need
    targets: [C01]
    text: "Does private-sector delivery cost scale linearly past 50% coverage?"
    why_it_matters: "Could shift optimal allocation between public and private channels."
    suggested_action: "Collect unit-cost audit from phased pilot districts."
```

---

## 6. Hard Epistemic Guardrails Enforced by `validate_ledger()`

`exoskeleton validate` (and `exoskeleton iterate --apply` and `exoskeleton publish`) **fails loudly** on any of the following violations:

1. Duplicate IDs or missing required `id` / `statement` / `claim`.
2. Non-finite or inverted confidence intervals in `facts.yaml` (`ci_low > ci_high`).
3. Unknown reference IDs across `supported_by_*`, `contradicted_by_*`, `superseded_by`, or `targets`.
4. Self-superseding claim (`superseded_by == claim_id`).
5. Invalid `tier`, `status`, or `severity` enum values.
6. `severity: pivotal` critique with empty `targets`.
7. `status: resolved` critique missing a non-empty `resolution`.
8. **Direct confidence-laundering block:** a `high_confidence` claim targeted by an unresolved (`open`, `dissent`, or `evidence_limited`) `pivotal` critique.
9. **Transitive study-critique block:** any `high_confidence` claim citing a study in `supported_by_studies` that has an active `pivotal` critique. Attaching `supported_by_facts` alone does **not** bypass this rule — exemption requires removing the critiqued study from `supported_by_studies` OR setting an explicit non-empty `independent_of_study_critiques` rationale backed by non-model primary facts (`source_type` not starting with `model`), with no direct pivotal critique on the claim and no policy magnitudes quoted from that study.
10. **Study readmission schema validation:** any `readmission` block on `studies.yaml` must specify `status` ∈ `{directional_only, admitted}` plus non-empty strings `approved_by` and `rationale`.

---

## 7. `chart_specs.yaml` — Standard & Bespoke Figures

Used by `exoskeleton charts <out_dir> --chart-specs chart_specs.yaml --studies-audit ... --ledger ...` to render 300-DPI PNGs and `figures_manifest.json`.

```yaml
scorecard:
  filename: fig1_study_scorecard.png
  title: "Study Epistemic Scorecard & Validation Error"
  naive_benchmark_wape: 0.15
  caption: "Formal claim-tier breakdown and holdout WAPE across registered studies."
  anchor: "Portfolio Overview"

interval_charts:
  - filename: fig2_cost_per_unit.png
    title: "Cost per Unit Averted Across Options"
    xlabel: "USD per Outcome Averted"
    log_scale: true
    thresholds:
      - value: 500
        label: "Threshold A ($500)"
    items:
      - label: "Option X"
        point: 125
        low: 100
        high: 160
        tier: high_confidence
      - label: "Option Y"
        point: 950
        low: 700
        high: 1300
        tier: directional_conditional

reality_checks:
  - filename: fig3_reality_checks.png
    title: "Observed Trial Benchmarks vs. Frozen Models"
    xlabel: "Incidence Rate Ratio"
    null_line: 1.0
    checks:
      - label: "External Trial A"
        observed: 0.61
        obs_low: 0.43
        obs_high: 0.85
        predictions:
          - model: "Model 1"
            point: 0.64
            low: 0.55
            high: 0.74

custom_figures:
  - filename: fig4_custom_matrix.png
    script: custom_charts/plot_matrix.py   # Invoked with --out, --ledger, --audit
    caption: "Bespoke cross-archetype decision matrix."
    anchor: "Decision Matrix"
```

---

## 8. `studies_audit.json` — Deterministic Output Structure

Generated by `exoskeleton audit studies.yaml -o studies_audit.json`. Keyed by `study_id`; missing artifacts remain `null` (never coerced to `0` or `clean: true`):

```json
{
  "sim-01-baseline": {
    "study_id": "sim-01-baseline",
    "path": "/abs/path/to/sim-01-baseline",
    "exists": true,
    "verify_ok": true,
    "study_admission": "admit",
    "quarantined": false,
    "holdout_looks": 1,
    "holdout_wape": 0.084,
    "open_pivotal_count": 0,
    "tier_counts": {
      "high_confidence": 3,
      "directional_conditional": 2,
      "evidence_limited": 1,
      "exploratory_withheld": 0,
      "retracted": 0
    },
    "scenarios": {
      "exists": true,
      "clean": true,
      "rows": 42,
      "nan_count": 0,
      "inf_count": 0,
      "malformed_count": 0,
      "bad_cri_order": 0,
      "point_outside_cri": 0
    },
    "parameter_health": {
      "calibration_exists": true,
      "engine_exists": true,
      "has_burnin_check": true,
      "engine_has_burnin_or_equilibrium": true,
      "prior_posterior_tension_flags": [],
      "fixed_params_declared": 4,
      "stage1_micro_declared": true,
      "rhat_max": 1.004,
      "ess_min": 1240.0
    }
  }
}
```
