"""Epistemic triage and next-experiment planner (`exoskeleton plan`).

Turns an audited synthesis ledger + study diagnostics (holdout failures,
structural sign-flips, EVPI/EVSI, open critiques, code-audit receipts) into an
actionable, skeptic-verified Research Action Roadmap split into three strictly
separated epistemic buckets:

  1. Existing-Data Lookups (`existing_data_lookups`):
     Questions whose primary empirical answer likely already exists in public
     datasets, surveillance tables, published surveys, or trial registries.
     Resolved LIVE inside Stage 2 (`--resolve-lookups`) before anyone funds a
     new simulation or field study.

  2. Modelable In Silico Experiments (`in_silico_experiments`):
     Questions where existing primary data already bound the inputs and the
     remaining gap is dynamics, cross-lever budget coupling, assumption
     decomposition, observation-process modeling, or fixable code/sampler bugs.
     Requires explicit `why_modelable`, `design_spec` (<=3-4 levers, real
     status-quo comparator, no strawmen), and `decision_flipped`.

  3. Non-Modelable Real-World Measurements (`empirical_measurements`):
     Questions where the modeling diagnostics themselves (identifiability walls,
     data-equivalent structural sign-flips, unmodeled shocks, zero local
     measurements, or unproven clinical efficacy) prove that further simulation
     cannot produce the answer without new primary empirical data. Requires
     explicit `why_non_modelable`, `study_design`, and numeric `decision_gate`.

Pipeline:
  Stage 1 (Epistemic Planner) ->
  Stage 2 (Parallel Live Web Resolver for Bucket 1, optional) ->
  Stage 3 (Cross-Family Fresh-Context Skeptic auditing false modelability,
           unnecessary fieldwork, scope overload, and strawmen) ->
  Deterministic validation + `next_steps.yaml` + `RESEARCH_ROADMAP.md`.
"""

from __future__ import annotations

import datetime as _dt
import json
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import yaml

from exoskeleton.audit import is_study_quarantined
from exoskeleton.iterate import extract_json_object
from exoskeleton.ledger import classify_author_type, load_ledger, validate_ledger
from exoskeleton.review import _build_clean_env, parse_codex_jsonl

VALID_PRIORITIES = {"P0", "P1", "P2"}
VALID_LOOKUP_STATUSES = {"resolved", "partial", "confirmed_absent", "offline_unverified", "pending"}
VALID_SKEPTIC_VERDICTS = {
    "approve",
    "revise",
    "split",
    "demote_to_empirical",
    "demote_to_lookup",
    "drop",
}


@dataclass(frozen=True)
class PlanConfig:
    """Configuration for the 3-stage epistemic triage & next-experiment planner."""

    planner_provider: str = "claude"
    planner_model: str | None = "claude-sonnet-4-6"
    resolver_provider: str = "codex"
    resolver_model: str | None = None
    skeptic_provider: str = "codex"
    skeptic_model: str | None = None

    resolve_lookups: bool = True
    max_lookups: int = 6
    max_lookup_workers: int = 4

    planner_timeout_s: int = 420
    resolver_timeout_s: int = 240
    skeptic_timeout_s: int = 540

    codex_reasoning_effort: str = "medium"
    claude_effort: str = "medium"
    resume: bool = True


@dataclass(frozen=True)
class PlanStageCall:
    """Metadata passed to provider runners / test mocks."""

    stage: str  # planner | lookup_resolver | skeptic
    step_id: str
    provider: str
    model: str | None
    allow_web: bool
    timeout_s: int
    reasoning_effort: str | None = None


@dataclass
class PlanResult:
    """Structured summary of a completed `exoskeleton plan` run."""

    ok: bool
    out_dir: Path
    next_steps_path: Path
    roadmap_md_path: Path
    trace_path: Path
    n_lookups: int = 0
    n_lookups_resolved: int = 0
    n_in_silico: int = 0
    n_empirical: int = 0
    n_do_not_model: int = 0
    skeptic_verdict_counts: dict[str, int] = field(default_factory=dict)
    validation_errors: list[str] = field(default_factory=list)
    timings_s: dict[str, float] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Provider command builder & runner (closed-context vs. enforced live web)
# ---------------------------------------------------------------------------


def build_plan_cli_command(call: PlanStageCall) -> list[str]:
    """Construct exact CLI argv for codex, claude, or gemini respecting `allow_web`."""
    provider = call.provider.lower()

    if provider == "codex":
        cmd = ["codex"]
        if call.allow_web:
            cmd.append("--search")
        cmd += ["exec"]
        if call.reasoning_effort:
            cmd += ["-c", f"model_reasoning_effort={call.reasoning_effort}"]
        cmd += [
            "--sandbox",
            "read-only",
            "--ephemeral",
            "--skip-git-repo-check",
            "--json",
        ]
        if call.model:
            cmd += ["--model", call.model]
        cmd.append("-")
        return cmd

    if provider == "claude":
        if call.allow_web:
            cmd = [
                "claude",
                "--print",
                "--permission-mode=bypassPermissions",
                "--tools=WebSearch,WebFetch",
                "--allowedTools=WebSearch,WebFetch",
                "--disallowedTools=Write,Edit,Bash,Read,Glob,Grep",
            ]
        else:
            cmd = [
                "claude",
                "--print",
                "--permission-mode=bypassPermissions",
                "--disallowedTools=Write,Edit,Bash,WebFetch,WebSearch,Read,Glob,Grep",
            ]
        if call.model:
            cmd += ["--model", call.model]
        if call.reasoning_effort:
            cmd += ["--effort", call.reasoning_effort]
        return cmd

    if provider == "gemini":
        cmd = [
            "gemini",
            "--approval-mode",
            "plan",
            "--skip-trust",
            "-o",
            "text",
        ]
        if call.model:
            cmd += ["-m", call.model]
        cmd += ["-p", "Follow the structured epistemic planning instructions provided via stdin."]
        return cmd

    raise ValueError(f"Unsupported plan provider: '{call.provider}'")


def _invoke_plan_provider(prompt: str, call: PlanStageCall) -> str:
    provider = call.provider.lower()
    if provider in ("codex", "claude", "gemini"):
        cmd = build_plan_cli_command(call)
        env = _build_clean_env()
        with tempfile.TemporaryDirectory(prefix=f"exoskeleton_plan_{call.stage}_") as tmp_cwd:
            proc = subprocess.run(
                cmd,
                input=prompt,
                text=True,
                capture_output=True,
                cwd=tmp_cwd,
                env=env,
                timeout=call.timeout_s,
                check=False,
            )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()[-500:]
            raise RuntimeError(f"Command {cmd[0]} failed in {call.step_id} (rc={proc.returncode}): {err}")
        if provider == "codex":
            text, err = parse_codex_jsonl(proc.stdout)
            if err:
                raise RuntimeError(f"{call.step_id}: {err}")
            return text
        return proc.stdout

    raise ValueError(f"Unsupported plan provider: '{call.provider}'")


# ---------------------------------------------------------------------------
# Context assembly & prompts
# ---------------------------------------------------------------------------


def _compact_studies_audit(studies_audit: dict[str, Any]) -> str:
    """Summarize per-study diagnostics (holdouts, convergence, tiers, open pivotal counts, parameter health)."""
    if not studies_audit:
        return "(no studies_audit.json supplied)"
    rows: list[dict[str, Any]] = []
    for sid in sorted(studies_audit):
        a = studies_audit[sid]
        row: dict[str, Any] = {
            "study_id": sid,
            "wave": a.get("wave"),
            "admission": a.get("study_admission"),
            "quarantined": is_study_quarantined(a),
            "verify_ok": a.get("verify_ok"),
            "ess": a.get("posterior_ess"),
            "rhat": a.get("posterior_rhat"),
            "holdout_wape": a.get("holdout_wape"),
            "holdout_looks": a.get("holdout_looks"),
            "open_pivotal": a.get("open_pivotal_count"),
            "tier_counts": a.get("tier_counts"),
        }
        if isinstance(a.get("parameter_health"), dict):
            row["parameter_health"] = a["parameter_health"]
        rows.append(row)
    return json.dumps(rows, indent=2)


def _summarize_physics_and_human_signals(
    ledger: dict[str, dict[str, dict[str, Any]]],
    studies_audit: dict[str, Any] | None,
) -> str:
    """Extract cross-study `parameter_health` anomalies and explicit human critiques/notes."""
    lines: list[str] = []
    if studies_audit:
        anomalies: list[str] = []
        for sid in sorted(studies_audit):
            aud = studies_audit[sid]
            ph = aud.get("parameter_health") if isinstance(aud.get("parameter_health"), dict) else {}
            bits: list[str] = []
            if is_study_quarantined(aud):
                bits.append(f"admission={aud.get('study_admission')} (quarantined)")
            t_flags = ph.get("prior_posterior_tension_flags") or []
            if t_flags:
                bits.append(f"prior_posterior_tension={t_flags}")
            if ph.get("calibration_exists") and not ph.get("has_burnin_check"):
                bits.append("no_burnin_check_in_calibration_json")
            rhat = ph.get("rhat_max")
            if rhat is not None and float(rhat) > 1.05:
                bits.append(f"rhat_max={float(rhat):.3f}")
            ess = ph.get("ess_min")
            if ess is not None and float(ess) < 400:
                bits.append(f"ess_min={float(ess):.0f}")
            if bits:
                anomalies.append(f"- `{sid}`: " + "; ".join(bits))
        if anomalies:
            lines += ["Cross-Study Parameter & Physics Anomalies:"] + anomalies

    human_items: list[str] = []
    for crid, cr in sorted((ledger.get("critiques") or {}).items()):
        if classify_author_type(cr) == "human":
            tgs = ", ".join(cr.get("targets") or ["general"])
            human_items.append(
                f"- [Human Critique `{crid}` · {cr.get('severity', 'non_pivotal')}/{cr.get('status', 'open')} · {tgs}]: "
                f"{cr.get('summary', '')}"
            )
    for nid, n in sorted((ledger.get("notes") or {}).items()):
        if classify_author_type(n) == "human":
            tgs = ", ".join(n.get("targets") or ["general"])
            human_items.append(
                f"- [Human Note `{nid}` · {n.get('kind', 'note')} · {tgs}]: "
                f"{n.get('text') or n.get('note') or ''}"
            )
    if human_items:
        lines += ["Priority Human Domain-Expert Critiques & Notes:"] + human_items

    return "\n".join(lines)


def _assemble_planning_context(
    ledger_dir: Path,
    *,
    studies_audit: dict[str, Any] | None = None,
    review_digest_text: str = "",
    iteration_report_text: str = "",
    draft_text: str = "",
) -> str:
    parts: list[str] = []
    for fname in ("facts.yaml", "studies.yaml", "claims.yaml", "critiques.yaml", "notes.yaml"):
        fp = ledger_dir / fname
        if fp.is_file():
            parts.append(f"=== {fname} ===\n{fp.read_text(encoding='utf-8').strip()}")
    if studies_audit:
        parts.append(f"=== studies_audit (compact) ===\n{_compact_studies_audit(studies_audit)}")
    try:
        loaded_ledger = load_ledger(ledger_dir)
    except Exception:
        loaded_ledger = {}
    signals = _summarize_physics_and_human_signals(loaded_ledger, studies_audit)
    if signals:
        parts.append(f"=== parameter_health_anomalies_and_human_signals ===\n{signals}")
    if review_digest_text.strip():
        parts.append(f"=== external_review_digest ===\n{review_digest_text.strip()[:16000]}")
    if iteration_report_text.strip():
        parts.append(f"=== code_forensics_report ===\n{iteration_report_text.strip()[:12000]}")
    if draft_text.strip():
        parts.append(f"=== current_brief_excerpt ===\n{draft_text.strip()[:10000]}")
    return "\n\n".join(parts)


def build_planner_prompt(context_text: str, *, max_lookups: int = 6) -> str:
    """Build Stage 1 Epistemic Triage & Next-Experiment Planner prompt."""
    return (
        "You are a principal scientific investigator and computational modeling methodologist.\n"
        "Your job is to evaluate the audited evidence ledger, modeling diagnostics (holdout misses, "
        "convergence, withheld tiers, structural sign-flips, EVPI/EVSI, code bugs), open critiques, "
        "and research questions below — and design a razor-sharp, decision-oriented Research Action Roadmap.\n\n"
        "CRITICAL EPISTEMIC DISCIPLINE — TRIAGE EVERY ACTIONABLE UNCERTAINTY INTO EXACTLY ONE OF THREE BUCKETS:\n"
        "1. `existing_data_lookups` (up to "
        f"{max_lookups} highest-leverage items): Questions where the empirical answer likely ALREADY EXISTS "
        "in public surveillance databases, official reports, published papers/sub-studies, clinical trial "
        "registries, or procurement catalogs. NEVER recommend a new simulation or a new field survey for "
        "something that can be looked up directly from existing primary public records.\n"
        "2. `in_silico_experiments`: Questions that ARE genuinely MODELABLE RIGHT NOW using existing primary data "
        "plus a clean computational study. Something is modelable ONLY when existing primary data bound the core "
        "inputs AND the unresolved uncertainty comes from dynamics, cross-lever interactions under shared resource "
        "caps, assumption decomposition against published benchmarks, explicit observation-process modeling, or "
        "fixing verified code/sampler bugs. Enforce strict scope discipline: <=3-4 structurally distinct levers "
        "per coupled engine, never fuse unrelated disease/intervention engines into one mega-run, always use real "
        "status-quo baselines (ZERO strawman comparators), and require an explicit observation-process layer if "
        "historical surveillance experienced reporting/catch-up shocks.\n"
        "3. `empirical_measurements`: Questions that are NON-MODELABLE — where the modeling results themselves "
        "(failed holdouts on unmodeled processes, data-equivalent structural sign-flips, missing local parameters, "
        "or unproven clinical efficacy) prove that NO computational simulation can produce the answer without new "
        "real-world data collection (field pilots, surveys, specimen audits, or clinical trials).\n\n"
        "Also include a concise `do_not_model` list naming tempting simulation ideas (strawmen, unidentifiable "
        "debates, or already-settled questions) that should explicitly NOT be run.\n\n"
        "Return ONLY a JSON object inside a ```json fenced block matching this exact schema:\n"
        "{\n"
        '  "epistemic_diagnosis": "<2-3 paragraph synthesis of where current models hit identifiability walls vs. where clean in silico work still adds high decision value>",\n'
        '  "existing_data_lookups": [\n'
        "    {\n"
        '      "id": "L01",\n'
        '      "title": "<short imperative lookup title>",\n'
        '      "targets": ["<claim_id_or_critique_id_or_note_id>"],\n'
        '      "exact_question": "<exact quantitative or factual question to answer from public primary records>",\n'
        '      "where_to_look": "<specific databases, registries, survey tables, or literature to search>",\n'
        '      "decision_impact": "<how the answer narrows a model prior, settles a caveat, or avoids unnecessary fieldwork>"\n'
        "    }\n"
        "  ],\n"
        '  "in_silico_experiments": [\n'
        "    {\n"
        '      "id": "E01",\n'
        '      "priority": "P0" | "P1" | "P2",\n'
        '      "title": "<concise experiment title>",\n'
        '      "targets": ["<claim_id_or_critique_id_or_note_id>"],\n'
        '      "why_modelable": "<explicit identifiability justification: what primary data anchor it and why simulation CAN settle this>",\n'
        '      "contradiction_or_gap_resolved": "<exact cross-study contradiction, budget question, or bug fixed>",\n'
        '      "design_spec": {\n'
        '        "max_levers": 3,\n'
        '        "levers": ["<lever 1>", "<lever 2>"],\n'
        '        "status_quo_comparator": "<real current policy/program baseline, no strawmen>",\n'
        '        "observation_process_layer": "<how reporting/surveillance shocks or holdouts are handled>",\n'
        '        "engineering_guardrails": ["<e.g., treated_flow == billed_flow, shared intervention contract>"]\n'
        "      },\n"
        '      "decision_flipped": "<concrete investment/policy decision and numeric flip threshold>"\n'
        "    }\n"
        "  ],\n"
        '  "empirical_measurements": [\n'
        "    {\n"
        '      "id": "M01",\n'
        '      "priority": "P0" | "P1" | "P2",\n'
        '      "title": "<concise field/clinical measurement title>",\n'
        '      "targets": ["<claim_id_or_critique_id_or_note_id>"],\n'
        '      "why_non_modelable": "<explicit identifiability-wall receipt citing holdouts, sign-flips, EVPI, or missing primary inputs>",\n'
        '      "study_design": "<target population/setting, primary empirical endpoint, practical design>",\n'
        '      "decision_gate": "<exact numeric go/no-go threshold that triggers policy action>",\n'
        '      "policy_lever_unlocked": "<what budget/program decision changes once measured>"\n'
        "    }\n"
        "  ],\n"
        '  "do_not_model": [\n'
        "    {\n"
        '      "idea": "<tempting simulation or strawman to reject>",\n'
        '      "why_rejected": "<exact reason: already settled, strawman comparator, or unidentifiable>"\n'
        "    }\n"
        "  ]\n"
        "}\n\n"
        "=== AUDITED LEDGER & MODELING DIAGNOSTICS ===\n"
        f"{context_text}\n"
    )


def build_lookup_resolver_prompt(lookup_item: dict[str, Any], facts_excerpt: str) -> str:
    """Build Stage 2 live web lookup prompt for a single Bucket-1 item."""
    return (
        "You are a primary-source empirical verification researcher with LIVE WEB SEARCH ENABLED.\n"
        "Your mission is to answer ONE specific public-data lookup question using live web search "
        "(`web_search` / `WebSearch` / `WebFetch`) so the research team knows whether this fact is "
        "ALREADY available in published literature, surveillance databases, official reports, or trial "
        "registries — OR confirmed absent (and therefore requires new fieldwork).\n\n"
        "STRICT VERIFICATION RULES:\n"
        "- You MUST execute live web searches right now. NEVER guess numbers or citations from memory.\n"
        "- Every number, denominator, year, and citation you report MUST come from a primary source you "
        "actually retrieved in this session, with verbatim URL, DOI, or PMID.\n"
        "- If you searched thoroughly across primary sources and confirmed no public dataset/survey answers "
        "the question, set `status` to `confirmed_absent` and `escalate_to` to `empirical_measurement`.\n"
        "- If live web search is unreachable or fails technically, set `status` to `offline_unverified`.\n\n"
        "=== LOOKUP ITEM ===\n"
        f"{json.dumps(lookup_item, indent=2)}\n\n"
        "=== RELEVANT LEDGER FACTS (CONTEXT) ===\n"
        f"{facts_excerpt[:6000]}\n\n"
        "Return ONLY a JSON object inside a ```json fenced block:\n"
        "{\n"
        f'  "id": "{lookup_item.get("id", "L01")}",\n'
        '  "status": "resolved" | "partial" | "confirmed_absent" | "offline_unverified",\n'
        '  "finding": "<concise primary-data answer with exact numbers, years, denominators, and caveats>",\n'
        '  "sources": ["<verbatim URL, DOI, PMID, or official table citation>"],\n'
        '  "escalate_to": "none" | "empirical_measurement" | "in_silico_experiment",\n'
        '  "impact_on_plan": "<how this verified finding updates priors, narrows an in silico spec, or avoids/confirms fieldwork>"\n'
        "}\n"
    )


def _compact_skeptic_context(
    ledger: dict[str, dict[str, dict[str, Any]]],
    studies_audit: dict[str, Any] | None = None,
) -> str:
    """Compact ledger digest for Stage 3 Skeptic (avoids duplicating full 60KB YAML)."""
    parts: list[str] = []
    facts_brief = [
        {"id": fid, "statement": str(f.get("statement", ""))[:260]}
        for fid, f in sorted((ledger.get("facts") or {}).items())
    ]
    claims_brief = [
        {
            "claim_id": cid,
            "tier": c.get("tier"),
            "credence_band": c.get("credence_band"),
            "headline": c.get("headline") or str(c.get("claim", ""))[:220],
            "key_caveat": c.get("key_caveat"),
        }
        for cid, c in sorted((ledger.get("claims") or {}).items())
    ]
    open_crits = [
        {
            "critique_id": crid,
            "targets": cr.get("targets"),
            "severity": cr.get("severity"),
            "status": cr.get("status"),
            "summary": cr.get("summary"),
        }
        for crid, cr in sorted((ledger.get("critiques") or {}).items())
        if str(cr.get("status", "open")).lower() != "resolved"
    ]
    parts.append("=== FACTS (COMPACT) ===\n" + json.dumps(facts_brief, indent=2))
    parts.append("=== CLAIMS (COMPACT) ===\n" + json.dumps(claims_brief, indent=2))
    parts.append("=== OPEN CRITIQUES ===\n" + json.dumps(open_crits, indent=2))
    if studies_audit:
        parts.append("=== STUDIES AUDIT ===\n" + _compact_studies_audit(studies_audit))
    return "\n\n".join(parts)


def build_skeptic_prompt(
    context_text: str,
    planner_plan: dict[str, Any],
    lookup_resolutions: list[dict[str, Any]],
) -> str:
    """Build Stage 3 Fresh-Context Cross-Family Epistemic Skeptic prompt (compact delta format)."""
    return (
        "You are an independent, fresh-context epistemic skeptic auditing a proposed Research Action Roadmap.\n"
        "Do NOT rubber-stamp the Planner. Pressure-test EVERY item (`L*`, `E*`, `M*`) against the audited "
        "modeling limits, primary facts, and Stage 2 live public-data lookup results, hunting specifically for "
        "SIX planning failures:\n"
        "1. FALSE MODELABILITY: Any `in_silico_experiment` whose outcome actually hinges on an unidentifiable "
        "or unmeasured real-world parameter -> verdict `demote_to_empirical` (provide replacement empirical item).\n"
        "2. UNNECESSARY FIELDWORK: Any `empirical_measurement` already answered (or narrowed to a 1-day data "
        "extract) by Stage 2 live lookups -> verdict `demote_to_lookup`, `revise`, or `drop`.\n"
        "3. SCOPE OVERLOAD / FUSED ENGINES: Any `in_silico_experiment` packing >4 levers, fusing unrelated "
        "sub-models, or overloading one run -> verdict `split` (provide `split_items` array).\n"
        "4. STRAWMAN / MISSING OBSERVATION-PROCESS LAYER / OUTDATED PRIOR: Any `in_silico_experiment` missing "
        "real current programs, Stage-2 updated numbers, or reporting/surveillance shocks -> verdict `revise`.\n"
        "5. DIRECTION/INTERPRETATION ERRORS IN STAGE 1 OR STAGE 2: Check carefully whether Planner or Lookup "
        "resolutions swapped any model predictions (e.g., which structure predicts high vs low prevalence/positivity) "
        "or misapplied a verified number -> verdict `revise` with exact corrected text.\n"
        "6. OMISSIONS OR ESCALATIONS: Any pivotal unresolved critique, EVPI gate, or `confirmed_absent` lookup "
        "missing from the plan -> add cleanly under `additions`.\n\n"
        "IMPORTANT — COMPACT DELTA OUTPUT (DO NOT RE-EMIT UNCHANGED ITEMS):\n"
        "Every Planner item ID (`L*`, `E*`, `M*`) MUST appear in `item_verdicts`. For `approve`, supply ONLY "
        "`item_id`, `verdict`, and `rationale`. Supply `revised_item` or `split_items` ONLY when modifying, "
        "splitting, or demoting an item — deterministic code merges your deltas cleanly with Stage 1 + Stage 2.\n\n"
        "Return ONLY a JSON object inside a ```json fenced block:\n"
        "{\n"
        '  "skeptic_reflection": "<1-2 concise paragraphs: biggest remaining risks caught and what your audit fixed>",\n'
        '  "epistemic_diagnosis_update": "<optional updated 1-2 paragraph epistemic_diagnosis incorporating Stage-2 discoveries, or empty string to keep Stage 1>",\n'
        '  "item_verdicts": [\n'
        "    {\n"
        '      "item_id": "<L01|E01|M01>",\n'
        '      "verdict": "approve" | "revise" | "split" | "demote_to_empirical" | "demote_to_lookup" | "drop",\n'
        '      "rationale": "<concise evidence-backed reason citing facts/critiques/lookups>",\n'
        '      "revised_item": { "<optional full or partial updated object for revise / demote_*>" },\n'
        '      "split_items": [ { "<optional list of split sub-items when verdict == split>" } ]\n'
        "    }\n"
        "  ],\n"
        '  "additions": {\n'
        '    "in_silico_experiments": [],\n'
        '    "empirical_measurements": [],\n'
        '    "existing_data_lookups": [],\n'
        '    "do_not_model": []\n'
        "  }\n"
        "}\n\n"
        "=== STAGE 1 PLANNER PROPOSAL ===\n"
        f"{json.dumps(planner_plan, indent=2)}\n\n"
        "=== STAGE 2 LIVE PUBLIC-DATA LOOKUP RESOLUTIONS ===\n"
        f"{json.dumps(lookup_resolutions, indent=2)}\n\n"
        "=== AUDITED LEDGER & MODELING DIAGNOSTICS (COMPACT) ===\n"
        f"{context_text}\n"
    )


# ---------------------------------------------------------------------------
# Deterministic validation & Markdown roadmap renderer
# ---------------------------------------------------------------------------


def validate_next_steps(plan_doc: dict[str, Any]) -> list[str]:
    """Deterministically validate a triaged `next_steps` structure."""
    errors: list[str] = []
    if not isinstance(plan_doc, dict):
        return ["next_steps document must be a mapping"]

    for bucket in ("existing_data_lookups", "in_silico_experiments", "empirical_measurements", "do_not_model"):
        val = plan_doc.get(bucket)
        if val is not None and not isinstance(val, list):
            errors.append(f"{bucket}: expected list, got {type(val).__name__}")

    seen_ids: set[str] = set()
    for idx, item in enumerate(plan_doc.get("existing_data_lookups") or []):
        if not isinstance(item, dict):
            errors.append(f"existing_data_lookups[{idx}]: expected object")
            continue
        iid = str(item.get("id", "")).strip()
        if not iid:
            errors.append(f"existing_data_lookups[{idx}]: missing id")
        elif iid in seen_ids:
            errors.append(f"duplicate id across plan buckets: {iid}")
        seen_ids.add(iid)
        st = str(item.get("status", "pending")).strip().lower()
        if st not in VALID_LOOKUP_STATUSES:
            errors.append(f"{iid}: invalid lookup status {st!r}")
        if not str(item.get("exact_question", "")).strip():
            errors.append(f"{iid}: missing exact_question")

    for idx, item in enumerate(plan_doc.get("in_silico_experiments") or []):
        if not isinstance(item, dict):
            errors.append(f"in_silico_experiments[{idx}]: expected object")
            continue
        iid = str(item.get("id", "")).strip()
        if not iid:
            errors.append(f"in_silico_experiments[{idx}]: missing id")
        elif iid in seen_ids:
            errors.append(f"duplicate id across plan buckets: {iid}")
        seen_ids.add(iid)
        prio = str(item.get("priority", "P1")).strip().upper()
        if prio not in VALID_PRIORITIES:
            errors.append(f"{iid}: invalid priority {prio!r}")
        if not str(item.get("why_modelable", "")).strip():
            errors.append(f"{iid}: in_silico_experiment MUST state `why_modelable`")
        if not str(item.get("decision_flipped", "")).strip():
            errors.append(f"{iid}: in_silico_experiment MUST state `decision_flipped`")

    for idx, item in enumerate(plan_doc.get("empirical_measurements") or []):
        if not isinstance(item, dict):
            errors.append(f"empirical_measurements[{idx}]: expected object")
            continue
        iid = str(item.get("id", "")).strip()
        if not iid:
            errors.append(f"empirical_measurements[{idx}]: missing id")
        elif iid in seen_ids:
            errors.append(f"duplicate id across plan buckets: {iid}")
        seen_ids.add(iid)
        prio = str(item.get("priority", "P1")).strip().upper()
        if prio not in VALID_PRIORITIES:
            errors.append(f"{iid}: invalid priority {prio!r}")
        if not str(item.get("why_non_modelable", "")).strip():
            errors.append(f"{iid}: empirical_measurement MUST state `why_non_modelable`")
        if not str(item.get("decision_gate", "")).strip():
            errors.append(f"{iid}: empirical_measurement MUST state `decision_gate`")

    return errors


def _md_esc(text: Any) -> str:
    return str(text or "").replace("|", r"\|").replace("\n", " ").strip()


def format_roadmap_markdown(
    plan_doc: dict[str, Any],
    *,
    skeptic_reflection: str = "",
    skeptic_verdicts: list[dict[str, Any]] | None = None,
    title: str = "Epistemic Research Action Roadmap (Modelable vs. Non-Modelable Triage)",
) -> str:
    """Render a validated triaged `next_steps` plan into crisp executive Markdown."""
    lines: list[str] = [f"# {title}", ""]
    if plan_doc.get("generated_at"):
        lines.append(f"*Generated: {plan_doc['generated_at']}*")
        lines.append("")

    diag = str(plan_doc.get("epistemic_diagnosis", "")).strip()
    if diag:
        lines += ["## Epistemic Diagnosis (Where Modeling Works vs. Where It Hits Identifiability Walls)", "", diag, ""]

    # Bucket 1: Existing Public Data Lookups
    lookups = plan_doc.get("existing_data_lookups") or []
    lines += [
        "## 1. Existing Public-Data Lookups (Resolve Before New Modeling or Fieldwork)",
        "",
    ]
    if lookups:
        lines += [
            "| ID | Status | Question & Verified Finding | Sources & Plan Impact |",
            "| --- | --- | --- | --- |",
        ]
        for lk in lookups:
            iid = _md_esc(lk.get("id", ""))
            st = _md_esc(lk.get("status", "pending"))
            q = _md_esc(lk.get("exact_question", lk.get("title", "")))
            finding = _md_esc(lk.get("finding", ""))
            qf = f"**{q}**" + (f" — {finding}" if finding else "")
            srcs = lk.get("sources") or []
            src_s = "; ".join(_md_esc(s) for s in srcs[:4])
            imp = _md_esc(lk.get("impact_on_plan", lk.get("decision_impact", "")))
            si = (f"{src_s} · " if src_s else "") + imp
            lines.append(f"| `{iid}` | `{st}` | {qf} | {si} |")
        lines.append("")
    else:
        lines += ["*(No open existing-data lookups.)*", ""]

    # Bucket 2: Modelable In Silico Experiments
    in_silico = plan_doc.get("in_silico_experiments") or []
    lines += [
        "## 2. Modelable *In Silico* Experiments (Next Modeling Wave)",
        "",
        "*Strict scope discipline: existing primary data bound the inputs, `<=3-4` levers per coupled engine, real status-quo comparators, explicit observation-process handling.*",
        "",
    ]
    if in_silico:
        for exp in in_silico:
            iid = exp.get("id", "")
            prio = exp.get("priority", "P1")
            etitle = exp.get("title", "")
            tgs = ", ".join(str(t) for t in (exp.get("targets") or []))
            lines.append(f"### {iid} [{prio}] — {etitle}" + (f" ({tgs})" if tgs else ""))
            lines.append("")
            lines.append(f"- **Why It IS Modelable:** {exp.get('why_modelable', '')}")
            if exp.get("contradiction_or_gap_resolved"):
                lines.append(f"- **Contradiction / Gap Resolved:** {exp['contradiction_or_gap_resolved']}")
            spec = exp.get("design_spec") or {}
            if isinstance(spec, dict) and spec:
                levers = spec.get("levers") or []
                if levers:
                    lines.append(f"- **Levers (`max={spec.get('max_levers', len(levers))}`):** " + "; ".join(str(x) for x in levers))
                if spec.get("status_quo_comparator"):
                    lines.append(f"- **Real Status-Quo Comparator:** {spec['status_quo_comparator']}")
                if spec.get("observation_process_layer"):
                    lines.append(f"- **Observation-Process / Holdout Layer:** {spec['observation_process_layer']}")
                guards = spec.get("engineering_guardrails") or []
                if guards:
                    lines.append("- **Engineering Guardrails:** " + "; ".join(str(g) for g in guards))
            lines.append(f"- **Decision Flipped:** {exp.get('decision_flipped', '')}")
            lines.append("")
    else:
        lines += ["*(No in silico experiments recommended.)*", ""]

    # Bucket 3: Non-Modelable Real-World Measurements
    empirical = plan_doc.get("empirical_measurements") or []
    lines += [
        "## 3. Non-Modelable Real-World Measurements (Do NOT Simulate — Measure Directly)",
        "",
        "*Modeling diagnostics prove further simulation cannot identify these parameters without new primary data.*",
        "",
    ]
    if empirical:
        lines += [
            "| ID & Priority | Measurement & Study Design | Why Modeling Cannot Resolve It | Decision Gate & Policy Lever |",
            "| --- | --- | --- | --- |",
        ]
        for m in empirical:
            idp = f"**{_md_esc(m.get('id', ''))}** ({_md_esc(m.get('priority', 'P1'))})"
            ms = f"**{_md_esc(m.get('title', ''))}:** {_md_esc(m.get('study_design', ''))}"
            wnm = _md_esc(m.get("why_non_modelable", ""))
            gate = f"**Gate:** {_md_esc(m.get('decision_gate', ''))} · **Unlocks:** {_md_esc(m.get('policy_lever_unlocked', ''))}"
            lines.append(f"| {idp} | {ms} | {wnm} | {gate} |")
        lines.append("")
    else:
        lines += ["*(No non-modelable empirical measurements listed.)*", ""]

    # Explicitly Rejected / Do-Not-Model
    dnm = plan_doc.get("do_not_model") or []
    if dnm:
        lines += ["## 4. Explicitly Rejected / Do-Not-Model Ideas", ""]
        for item in dnm:
            if isinstance(item, dict):
                lines.append(f"- **{item.get('idea', '')}:** {item.get('why_rejected', '')}")
            else:
                lines.append(f"- {item}")
        lines.append("")

    # Skeptic Audit Trail
    if skeptic_reflection or skeptic_verdicts:
        lines += ["## 5. Fresh-Context Skeptic Audit Log", ""]
        if skeptic_reflection:
            lines += [skeptic_reflection.strip(), ""]
        if skeptic_verdicts:
            lines += [
                "| Item ID | Skeptic Verdict | Rationale |",
                "| --- | --- | --- |",
            ]
            for v in skeptic_verdicts:
                lines.append(
                    f"| `{_md_esc(v.get('item_id', ''))}` | `{_md_esc(v.get('verdict', ''))}` | "
                    f"{_md_esc(v.get('rationale', ''))} |"
                )
            lines.append("")

    return "\n".join(lines).strip() + "\n"


# ---------------------------------------------------------------------------
# Checkpoint helpers & orchestrator
# ---------------------------------------------------------------------------


def _load_checkpoint(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except ValueError:
        return None


def _save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _default_reasoning_effort(provider: str, cfg: PlanConfig) -> str | None:
    p = provider.lower()
    if p == "codex":
        return cfg.codex_reasoning_effort
    if p == "claude":
        return cfg.claude_effort
    return None


def _apply_skeptic_deltas(
    base_plan: dict[str, Any],
    skeptic_out: dict[str, Any],
) -> dict[str, Any]:
    """Deterministically apply Stage 3 Skeptic verdicts & additions (or use explicit `final_plan`)."""
    if isinstance(skeptic_out.get("final_plan"), dict):
        return json.loads(json.dumps(skeptic_out["final_plan"]))

    merged = json.loads(json.dumps(base_plan))
    if isinstance(skeptic_out.get("epistemic_diagnosis_update"), str) and skeptic_out["epistemic_diagnosis_update"].strip():
        merged["epistemic_diagnosis"] = skeptic_out["epistemic_diagnosis_update"].strip()

    verdicts_by_id: dict[str, dict[str, Any]] = {}
    for v in skeptic_out.get("item_verdicts") or []:
        if isinstance(v, dict) and v.get("item_id"):
            verdicts_by_id[str(v["item_id"]).strip()] = v

    buckets = ("existing_data_lookups", "in_silico_experiments", "empirical_measurements")
    new_buckets: dict[str, list[dict[str, Any]]] = {b: [] for b in buckets}

    for b in buckets:
        for item in merged.get(b) or []:
            if not isinstance(item, dict):
                continue
            iid = str(item.get("id", "")).strip()
            v = verdicts_by_id.get(iid)
            if not v:
                new_buckets[b].append(item)
                continue
            vd = str(v.get("verdict", "approve")).strip().lower()
            if vd == "approve":
                new_buckets[b].append(item)
            elif vd == "drop":
                continue
            elif vd == "revise":
                rev = v.get("revised_item")
                if isinstance(rev, dict) and rev:
                    updated = dict(item)
                    updated.update(rev)
                    updated.setdefault("id", iid)
                    new_buckets[b].append(updated)
                else:
                    new_buckets[b].append(item)
            elif vd == "split":
                splits = [s for s in (v.get("split_items") or []) if isinstance(s, dict)]
                if splits:
                    new_buckets[b].extend(splits)
                else:
                    new_buckets[b].append(item)
            elif vd == "demote_to_empirical":
                rev = v.get("revised_item")
                if isinstance(rev, dict) and rev:
                    cand = dict(rev)
                    cand.setdefault("id", iid.replace("E", "M", 1) if iid.startswith("E") else f"M_{iid}")
                    cand.setdefault("priority", item.get("priority", "P1"))
                    cand.setdefault("title", item.get("title", ""))
                    cand.setdefault("targets", item.get("targets", []))
                    cand.setdefault("why_non_modelable", v.get("rationale", ""))
                    cand.setdefault("decision_gate", item.get("decision_flipped", ""))
                    new_buckets["empirical_measurements"].append(cand)
                else:
                    new_buckets["empirical_measurements"].append(
                        {
                            "id": iid.replace("E", "M", 1) if iid.startswith("E") else f"M_{iid}",
                            "priority": item.get("priority", "P1"),
                            "title": item.get("title", ""),
                            "targets": item.get("targets", []),
                            "why_non_modelable": v.get("rationale", "Demoted by Skeptic as non-modelable."),
                            "study_design": "Requires empirical field design.",
                            "decision_gate": item.get("decision_flipped", "Define numeric gate."),
                            "policy_lever_unlocked": item.get("contradiction_or_gap_resolved", ""),
                        }
                    )
            elif vd == "demote_to_lookup":
                rev = v.get("revised_item")
                if isinstance(rev, dict) and rev:
                    cand = dict(rev)
                    cand.setdefault("id", iid.replace("M", "L", 1) if iid.startswith("M") else f"L_{iid}")
                    cand.setdefault("status", "pending")
                    cand.setdefault("exact_question", item.get("title", ""))
                    new_buckets["existing_data_lookups"].append(cand)
                else:
                    new_buckets["existing_data_lookups"].append(
                        {
                            "id": iid.replace("M", "L", 1) if iid.startswith("M") else f"L_{iid}",
                            "title": item.get("title", ""),
                            "targets": item.get("targets", []),
                            "exact_question": item.get("title", ""),
                            "status": "pending",
                            "finding": v.get("rationale", ""),
                            "sources": [],
                            "impact_on_plan": item.get("policy_lever_unlocked", ""),
                        }
                    )
            else:
                new_buckets[b].append(item)

    additions = skeptic_out.get("additions") or {}
    if isinstance(additions, dict):
        for b in buckets:
            for extra in additions.get(b) or []:
                if isinstance(extra, dict):
                    new_buckets[b].append(extra)
        if isinstance(additions.get("do_not_model"), list):
            merged.setdefault("do_not_model", [])
            merged["do_not_model"].extend(additions["do_not_model"])

    for b in buckets:
        merged[b] = new_buckets[b]
    return merged


def _merge_resolutions_into_plan(
    planner_plan: dict[str, Any],
    lookup_resolutions: list[dict[str, Any]],
) -> dict[str, Any]:
    """Attach Stage 2 lookup resolutions to Stage 1 lookups as fallback if Skeptic omits fields."""
    by_id = {str(r.get("id", "")).strip(): r for r in lookup_resolutions if isinstance(r, dict)}
    merged = json.loads(json.dumps(planner_plan))
    for lk in merged.get("existing_data_lookups") or []:
        iid = str(lk.get("id", "")).strip()
        if iid in by_id:
            res = by_id[iid]
            lk["status"] = res.get("status", "pending")
            lk["finding"] = res.get("finding", "")
            lk["sources"] = res.get("sources") or []
            lk["impact_on_plan"] = res.get("impact_on_plan", lk.get("decision_impact", ""))
        else:
            lk.setdefault("status", "pending")
    return merged


def run_epistemic_plan(
    ledger_dir: Path | str,
    out_dir: Path | str,
    *,
    config: PlanConfig | None = None,
    studies_audit_path: Path | str | None = None,
    review_digest_path: Path | str | None = None,
    iteration_report_path: Path | str | None = None,
    draft_path: Path | str | None = None,
    provider_fn: Callable[[str, PlanStageCall], str] | None = None,
) -> PlanResult:
    """Run the 3-stage Epistemic Planner -> Live Lookup Resolver -> Cross-Family Skeptic loop."""
    cfg = config or PlanConfig()
    invoke = provider_fn or _invoke_plan_provider

    ldir = Path(ledger_dir)
    ledger = load_ledger(ldir)
    ledger_errs = validate_ledger(ledger)
    if ledger_errs:
        raise ValueError("Cannot plan next experiments — ledger validation failed:\n- " + "\n- ".join(ledger_errs))

    studies_audit: dict[str, Any] = {}
    if studies_audit_path is not None:
        ap = Path(studies_audit_path)
        if not ap.is_file():
            raise FileNotFoundError(f"studies_audit_path does not exist: {ap}")
        studies_audit = json.loads(ap.read_text(encoding="utf-8"))

    review_digest_text = (
        Path(review_digest_path).read_text(encoding="utf-8")
        if review_digest_path and Path(review_digest_path).is_file()
        else ""
    )
    iteration_report_text = (
        Path(iteration_report_path).read_text(encoding="utf-8")
        if iteration_report_path and Path(iteration_report_path).is_file()
        else ""
    )
    draft_text = (
        Path(draft_path).read_text(encoding="utf-8")
        if draft_path and Path(draft_path).is_file()
        else ""
    )
    facts_excerpt = (
        (ldir / "facts.yaml").read_text(encoding="utf-8")
        if (ldir / "facts.yaml").is_file()
        else ""
    )

    odir = Path(out_dir)
    ckpt_dir = odir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    next_steps_path = odir / "next_steps.yaml"
    roadmap_md_path = odir / "RESEARCH_ROADMAP.md"
    trace_path = odir / "plan_trace.json"

    context_text = _assemble_planning_context(
        ldir,
        studies_audit=studies_audit,
        review_digest_text=review_digest_text,
        iteration_report_text=iteration_report_text,
        draft_text=draft_text,
    )

    timings: dict[str, float] = {}
    errors: list[str] = []

    # ---- Stage 1: Epistemic Planner ----
    s1_ckpt = ckpt_dir / "stage1_planner.json"
    planner_plan = _load_checkpoint(s1_ckpt) if cfg.resume else None
    if planner_plan is None:
        t0 = time.monotonic()
        call1 = PlanStageCall(
            stage="planner",
            step_id="stage1_planner",
            provider=cfg.planner_provider,
            model=cfg.planner_model,
            allow_web=False,
            timeout_s=cfg.planner_timeout_s,
            reasoning_effort=_default_reasoning_effort(cfg.planner_provider, cfg),
        )
        raw1 = invoke(build_planner_prompt(context_text, max_lookups=cfg.max_lookups), call1)
        parsed1, err1 = extract_json_object(raw1)
        timings["stage1_planner"] = round(time.monotonic() - t0, 2)
        if err1 or parsed1 is None:
            errors.append(f"stage1_planner parse failed: {err1}")
            return PlanResult(
                ok=False,
                out_dir=odir,
                next_steps_path=next_steps_path,
                roadmap_md_path=roadmap_md_path,
                trace_path=trace_path,
                timings_s=timings,
                errors=errors,
            )
        planner_plan = parsed1
        _save_checkpoint(s1_ckpt, planner_plan)

    # ---- Stage 2: Parallel Live Bucket-1 Public-Data Resolver ----
    lookups_raw = list((planner_plan.get("existing_data_lookups") or [])[: cfg.max_lookups])
    lookup_resolutions: list[dict[str, Any]] = []

    if cfg.resolve_lookups and lookups_raw:
        t0 = time.monotonic()

        def _resolve_one(idx: int, item: dict[str, Any]) -> dict[str, Any]:
            lid = str(item.get("id") or f"L{idx:02d}").strip()
            ckpt = ckpt_dir / f"stage2_lookup_{lid}.json"
            cached = _load_checkpoint(ckpt) if cfg.resume else None
            if cached is not None:
                return cached
            call2 = PlanStageCall(
                stage="lookup_resolver",
                step_id=f"stage2_lookup_{lid}",
                provider=cfg.resolver_provider,
                model=cfg.resolver_model,
                allow_web=True,
                timeout_s=cfg.resolver_timeout_s,
                reasoning_effort=_default_reasoning_effort(cfg.resolver_provider, cfg),
            )
            try:
                raw2 = invoke(build_lookup_resolver_prompt(item, facts_excerpt), call2)
                parsed2, err2 = extract_json_object(raw2)
                if err2 or parsed2 is None:
                    res = {
                        "id": lid,
                        "status": "offline_unverified",
                        "finding": f"Lookup parser error: {err2}",
                        "sources": [],
                        "escalate_to": "none",
                        "impact_on_plan": "Re-run lookup before deciding.",
                    }
                else:
                    parsed2.setdefault("id", lid)
                    st = str(parsed2.get("status", "partial")).strip().lower()
                    parsed2["status"] = st if st in VALID_LOOKUP_STATUSES else "partial"
                    res = parsed2
            except Exception as exc:  # noqa: BLE001
                res = {
                    "id": lid,
                    "status": "offline_unverified",
                    "finding": f"Lookup execution error: {exc}",
                    "sources": [],
                    "escalate_to": "none",
                    "impact_on_plan": "Live web lookup failed; retry with network access.",
                }
            _save_checkpoint(ckpt, res)
            return res

        workers = max(1, min(cfg.max_lookup_workers, len(lookups_raw)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_resolve_one, i + 1, item) for i, item in enumerate(lookups_raw)]
            for fut in as_completed(futs):
                lookup_resolutions.append(fut.result())
        lookup_resolutions.sort(key=lambda x: str(x.get("id", "")))
        timings["stage2_lookups"] = round(time.monotonic() - t0, 2)

    # ---- Stage 3: Cross-Family Fresh-Context Epistemic Skeptic ----
    s3_ckpt = ckpt_dir / "stage3_skeptic.json"
    skeptic_out = _load_checkpoint(s3_ckpt) if cfg.resume else None
    if skeptic_out is None:
        t0 = time.monotonic()
        call3 = PlanStageCall(
            stage="skeptic",
            step_id="stage3_skeptic",
            provider=cfg.skeptic_provider,
            model=cfg.skeptic_model,
            allow_web=False,
            timeout_s=cfg.skeptic_timeout_s,
            reasoning_effort=_default_reasoning_effort(cfg.skeptic_provider, cfg),
        )
        skeptic_ctx = _compact_skeptic_context(ledger, studies_audit=studies_audit)
        raw3 = invoke(build_skeptic_prompt(skeptic_ctx, planner_plan, lookup_resolutions), call3)
        parsed3, err3 = extract_json_object(raw3)
        timings["stage3_skeptic"] = round(time.monotonic() - t0, 2)
        if err3 or parsed3 is None:
            errors.append(f"stage3_skeptic parse failed: {err3}")
            skeptic_out = {
                "skeptic_reflection": f"(Skeptic stage failed to parse: {err3})",
                "item_verdicts": [],
                "final_plan": _merge_resolutions_into_plan(planner_plan, lookup_resolutions),
            }
        else:
            skeptic_out = parsed3
            _save_checkpoint(s3_ckpt, skeptic_out)

    # ---- Reconcile, deterministically check verdicts, validate, and write ----
    base_merged = _merge_resolutions_into_plan(planner_plan, lookup_resolutions)
    final_plan = _apply_skeptic_deltas(base_merged, skeptic_out)

    final_plan = dict(final_plan)
    final_plan["generated_at"] = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    final_plan["providers"] = {
        "planner": cfg.planner_provider,
        "resolver": cfg.resolver_provider if cfg.resolve_lookups else None,
        "skeptic": cfg.skeptic_provider,
    }

    skeptic_verdicts = [
        v for v in (skeptic_out.get("item_verdicts") or []) if isinstance(v, dict)
    ]
    verdict_counts: dict[str, int] = {}
    verdict_ids: set[str] = set()
    for v in skeptic_verdicts:
        vd = str(v.get("verdict", "approve")).strip().lower()
        verdict_counts[vd] = verdict_counts.get(vd, 0) + 1
        verdict_ids.add(str(v.get("item_id", "")).strip())

    # Flag any Planner item silently ignored by the Skeptic
    planner_ids: list[str] = []
    for bucket in ("existing_data_lookups", "in_silico_experiments", "empirical_measurements"):
        for item in planner_plan.get(bucket) or []:
            if isinstance(item, dict) and item.get("id"):
                planner_ids.append(str(item["id"]).strip())
    unreviewed = [pid for pid in planner_ids if pid not in verdict_ids]
    if unreviewed and skeptic_verdicts:
        errors.append(f"skeptic omitted explicit verdicts for Planner items: {', '.join(unreviewed)}")

    val_errors = validate_next_steps(final_plan)
    skeptic_reflection = str(skeptic_out.get("skeptic_reflection", "")).strip()

    next_steps_path.write_text(
        yaml.safe_dump(final_plan, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    roadmap_md = format_roadmap_markdown(
        final_plan,
        skeptic_reflection=skeptic_reflection,
        skeptic_verdicts=skeptic_verdicts,
    )
    roadmap_md_path.write_text(roadmap_md, encoding="utf-8")
    trace_path.write_text(
        json.dumps(
            {
                "config": {
                    "planner_provider": cfg.planner_provider,
                    "planner_model": cfg.planner_model,
                    "resolver_provider": cfg.resolver_provider,
                    "resolver_model": cfg.resolver_model,
                    "skeptic_provider": cfg.skeptic_provider,
                    "skeptic_model": cfg.skeptic_model,
                    "resolve_lookups": cfg.resolve_lookups,
                },
                "timings_s": timings,
                "stage1_planner": planner_plan,
                "stage2_lookup_resolutions": lookup_resolutions,
                "stage3_skeptic": skeptic_out,
                "validation_errors": val_errors,
                "errors": errors,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    final_lookups = final_plan.get("existing_data_lookups") or []
    n_resolved = sum(
        1 for x in final_lookups if isinstance(x, dict) and str(x.get("status", "")).lower() == "resolved"
    )

    return PlanResult(
        ok=(len(errors) == 0 and len(val_errors) == 0),
        out_dir=odir,
        next_steps_path=next_steps_path,
        roadmap_md_path=roadmap_md_path,
        trace_path=trace_path,
        n_lookups=len(final_lookups),
        n_lookups_resolved=n_resolved,
        n_in_silico=len(final_plan.get("in_silico_experiments") or []),
        n_empirical=len(final_plan.get("empirical_measurements") or []),
        n_do_not_model=len(final_plan.get("do_not_model") or []),
        skeptic_verdict_counts=verdict_counts,
        validation_errors=val_errors,
        timings_s=timings,
        errors=errors,
    )
