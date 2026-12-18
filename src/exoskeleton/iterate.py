"""Hybrid C+D iterative investigative synthesis loop (`exoskeleton iterate`).

Empirically validated 4-stage architecture that avoids prose-only self-refinement
failure funnels and compression-drop drift:

  Stage 1a (Triage):
    Cross-provider closed-context critic audits the current ledger/draft against
    optional prior baseline + deterministic studies_audit.json, emitting both
    direct fixes (transcription, arithmetic, scale, quarantine) and targeted
    investigation tickets.

  Stage 1b (Parallel Read-Only Investigation):
    Runs targeted micro-investigators (one per ticket) PLUS an optional
    unconstrained wild-card code/data bug hunter in parallel inside read-only
    sandboxes over `studies_root`. Every finding must carry a verifiable
    `file:line` or exact table receipt.

  Stage 1c (Structured Claim-Level Patch Proposal):
    Cross-provider patcher proposes claim-level YAML field updates, critique
    additions/updates, and open-question notes referencing deterministic
    `receipt_id`s (never rewriting full executive prose inside the loop). A
    deterministic Python check flags any verified receipt silently dropped.

  Stage 2 (Fresh Read-Only Anti-Failure-Funnel Gatekeeper):
    Fresh read-only verifier checks every proposed patch against raw files,
    retracts specialist false positives, restores dropped verified receipts,
    and checks epistemic guardrails before optional atomic ledger application.
"""

from __future__ import annotations

import copy
import datetime as _dt
import hashlib
import json
import os
import re
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import yaml

from exoskeleton.ledger import VALID_CRITIQUE_STATUSES, VALID_TIERS, load_ledger, validate_ledger
from exoskeleton.review import (
    _VALID_QUESTION_KINDS,
    _atomic_ratchet_merge,
    _build_clean_env,
    _normalize_severity,
    _normalize_targets,
    parse_codex_jsonl,
)

# ---------------------------------------------------------------------------
# Configuration & result containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IterateConfig:
    """Configuration for a Hybrid C+D investigative synthesis loop."""

    triage_provider: str = "codex"
    triage_model: str | None = None
    investigator_provider: str = "codex"
    investigator_model: str | None = None
    wildcard_provider: str = "codex"
    wildcard_model: str | None = None
    patcher_provider: str = "claude"
    patcher_model: str | None = "claude-sonnet-4-6"
    gatekeeper_provider: str = "codex"
    gatekeeper_model: str | None = None

    max_tickets: int = 4
    include_wildcard: bool = True
    max_workers: int = 5
    max_rounds: int = 1
    investigator_cmd_budget: int = 12
    gatekeeper_cmd_budget: int = 16

    triage_timeout_s: int = 300
    investigator_timeout_s: int = 360
    patcher_timeout_s: int = 360
    gatekeeper_timeout_s: int = 300

    codex_reasoning_effort: str = "medium"
    claude_effort: str = "medium"
    resume: bool = True
    apply: bool = False


@dataclass(frozen=True)
class StageCall:
    """Metadata passed to provider runners / test overrides."""

    stage: str
    step_id: str
    provider: str
    model: str | None
    read_only_root: Path | None
    timeout_s: int
    reasoning_effort: str | None = None


@dataclass
class IterateResult:
    """Structured summary of a completed Hybrid C+D iteration run."""

    ok: bool
    rounds_completed: int
    out_dir: Path
    report_path: Path
    plan_path: Path
    overall_verdict: str
    receipt_count: int
    dropped_receipt_ids: list[str] = field(default_factory=list)
    approved_patches: int = 0
    revised_patches: int = 0
    rejected_patches: int = 0
    missing_verdict_rejected: int = 0
    restored_patches: int = 0
    applied: bool = False
    validation_errors: list[str] = field(default_factory=list)
    timings_s: dict[str, float] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Strict JSON extraction & provider execution
# ---------------------------------------------------------------------------


def extract_json_object(raw_text: str) -> tuple[dict[str, Any] | None, str | None]:
    """Extract the last valid JSON object from fenced code blocks or raw stdout."""
    candidates: list[str] = []
    fenced = list(re.finditer(r"```(?:json)?\s*\n(.*?)```", raw_text, re.DOTALL | re.IGNORECASE))
    for match in reversed(fenced):
        candidates.append(match.group(1).strip())
    stripped = raw_text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        candidates.append(stripped)
    else:
        first_brace = stripped.find("{")
        last_brace = stripped.rfind("}")
        if first_brace != -1 and last_brace > first_brace:
            candidates.append(stripped[first_brace : last_brace + 1])

    for cand in candidates:
        if not cand:
            continue
        try:
            parsed = json.loads(cand)
        except ValueError:
            continue
        if isinstance(parsed, dict):
            return parsed, None
    return None, "no valid JSON object found in model output (truncated or non-JSON)"


def build_iterate_cli_command(call: StageCall) -> list[str]:
    """Build exact CLI command for codex, claude, or gemini respecting sandbox mode."""
    provider = call.provider.lower()
    is_read_only = call.read_only_root is not None

    if provider == "codex":
        cmd = ["codex", "exec"]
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
        disallowed = (
            "Write,Edit,Bash,WebFetch,WebSearch"
            if is_read_only
            else "Write,Edit,Bash,WebFetch,WebSearch,Read,Glob,Grep"
        )
        cmd = [
            "claude",
            "--print",
            "--permission-mode=bypassPermissions",
            f"--disallowedTools={disallowed}",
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
        cmd += ["-p", "Follow the structured review instructions provided via stdin."]
        return cmd

    raise ValueError(f"Unsupported iterate provider: '{call.provider}'")


def _invoke_stage_provider(prompt: str, call: StageCall) -> str:
    provider = call.provider.lower()
    if provider in ("codex", "claude", "gemini"):
        cmd = build_iterate_cli_command(call)
        env = _build_clean_env()
        if call.read_only_root is not None:
            cwd_path = Path(call.read_only_root).resolve()
            if not cwd_path.is_dir():
                raise FileNotFoundError(f"Read-only investigation root does not exist: {cwd_path}")
            proc = subprocess.run(
                cmd,
                input=prompt,
                text=True,
                capture_output=True,
                cwd=str(cwd_path),
                env=env,
                timeout=call.timeout_s,
                check=False,
            )
        else:
            with tempfile.TemporaryDirectory(prefix=f"exoskeleton_iter_{call.stage}_") as tmp_cwd:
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

    if provider == "openai_api":
        from openai import OpenAI  # type: ignore

        key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not key:
            raise RuntimeError("OPENAI_API_KEY not set")
        client = OpenAI(api_key=key, timeout=float(call.timeout_s))
        resp = client.chat.completions.create(
            model=call.model or "gpt-4.1",
            messages=[{"role": "user", "content": prompt}],
        )
        choice = resp.choices[0]
        if getattr(choice, "finish_reason", None) == "length":
            raise RuntimeError(f"{call.step_id}: openai_api response truncated")
        return choice.message.content or ""

    if provider == "anthropic_api":
        from anthropic import Anthropic  # type: ignore

        key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
        if not key:
            raise RuntimeError("ANTHROPIC_API_KEY not set")
        client = Anthropic(api_key=key, timeout=float(call.timeout_s))
        resp = client.messages.create(
            model=call.model or "claude-sonnet-4-6",
            max_tokens=8192,
            messages=[{"role": "user", "content": prompt}],
        )
        if getattr(resp, "stop_reason", None) == "max_tokens":
            raise RuntimeError(f"{call.step_id}: anthropic_api response truncated")
        return "\n".join(b.text for b in resp.content if getattr(b, "type", "") == "text")

    raise ValueError(f"Unsupported iterate provider: '{call.provider}'")


# ---------------------------------------------------------------------------
# Prompt builders (domain-agnostic, receipt-enforced)
# ---------------------------------------------------------------------------


def _serialize_ledger_compact(ledger: dict[str, dict[str, dict[str, Any]]]) -> str:
    """Serialize ledger sections compactly for LLM context without raw log bloat."""
    payload = {
        "facts": list(ledger.get("facts", {}).values()),
        "studies": list(ledger.get("studies", {}).values()),
        "claims": list(ledger.get("claims", {}).values()),
        "critiques": list(ledger.get("critiques", {}).values()),
        "notes": list(ledger.get("notes", {}).values()),
    }
    return yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)


def build_triage_prompt(
    ledger: dict[str, dict[str, dict[str, Any]]],
    *,
    draft_text: str = "",
    prior_baseline_text: str = "",
    studies_audit_text: str = "",
    max_tickets: int = 4,
    round_idx: int = 1,
    prior_round_risks: Sequence[str] = (),
) -> str:
    """Stage 1a: Closed-context cross-provider triage + targeted ticket emitter."""
    extra_sections: list[str] = []
    if prior_round_risks:
        extra_sections.append(
            "=== RESIDUAL RISKS FROM PREVIOUS ROUND ===\n"
            + "\n".join(f"- {r}" for r in prior_round_risks)
        )
    if studies_audit_text:
        extra_sections.append(f"=== DETERMINISTIC STUDIES AUDIT ===\n{studies_audit_text}")
    if prior_baseline_text:
        extra_sections.append(f"=== PRIOR BASELINE (REGRESSION GUARD) ===\n{prior_baseline_text}")
    if draft_text:
        extra_sections.append(f"=== CURRENT DRAFT ===\n{draft_text}")

    extras = "\n\n".join(extra_sections)
    return (
        f"You are Stage 1a (Cross-Provider Triage Auditor, Round {round_idx}) in a scientific "
        "synthesis verification pipeline. CLOSED-CONTEXT MODE: inspect ONLY the provided ledger, "
        "audit metadata, baseline, and draft. Do not invent external numbers or assume files you "
        "cannot see.\n\n"
        "Your two tasks:\n"
        "1. `direct_fixes`: Flag every concrete error verifiable directly from the supplied "
        "materials — transcription drift vs. primary facts/baseline, double-counting or arithmetic "
        "errors, scale/estimand confusion (e.g., ratio vs. excess-over-null), specificity/base-rate "
        "math errors, confidence laundering, or quarantined/withheld estimates cited as usable "
        "comparative evidence.\n"
        f"2. `tickets` (at most {max_tickets}): Emit focused forensic investigation tickets for "
        "issues that REQUIRE inspecting raw study code, tables, or reports on disk — especially:\n"
        "   - Any cross-study >3x divergence on cost-effectiveness, cost, or impact (check "
        "treated-pool vs. billed-flow mismatch, post-freeze bolted-on approximations, or "
        "incompatible eligibility/costing denominators).\n"
        "   - Any suspicious magnitude, missing uncertainty interval, sign ambiguity, or "
        "unreconciled discrepancy against raw study outputs.\n"
        "   - Any quarantined/withheld/unconverged study figure leaking into headline claims.\n\n"
        "Return ONLY a JSON object inside a ```json fenced block matching this schema:\n"
        "{\n"
        '  "direct_fixes": [\n'
        "    {\n"
        '      "severity": "pivotal" | "non_pivotal",\n'
        '      "targets": ["<claim_id_or_study_id_or_fact_id>"],\n'
        '      "summary": "<one-sentence concrete defect>",\n'
        '      "evidence_basis": "<exact anchor from facts/baseline/audit/draft>",\n'
        '      "suggested_fix": "<exact corrected number, wording, or tier change>"\n'
        "    }\n"
        "  ],\n"
        '  "tickets": [\n'
        "    {\n"
        '      "id": "T1",\n'
        '      "targets": ["<claim_id_or_study_id>"],\n'
        '      "study_dirs": ["<study_id_hint>"],\n'
        '      "question": "<single focused forensic question answerable from raw code/tables/reports>",\n'
        '      "files_to_inspect": ["<relative filename hints, e.g. output/report.md, model/reproduce.py>"],\n'
        '      "why_pivotal": "<why resolving this could change a conclusion or tier>"\n'
        "    }\n"
        "  ]\n"
        "}\n\n"
        "=== CURRENT LEDGER (YAML) ===\n"
        f"{_serialize_ledger_compact(ledger)}\n\n"
        f"{extras}\n"
    )


def build_micro_investigator_prompt(
    ticket: dict[str, Any],
    ledger: dict[str, dict[str, dict[str, Any]]],
    *,
    cmd_budget: int = 12,
) -> str:
    """Stage 1b (Targeted): Read-only micro-investigator prompt for a single ticket."""
    target_ids = set(_normalize_targets(ticket.get("targets")))
    rel_claims = [
        c for cid, c in ledger.get("claims", {}).items() if cid in target_ids
    ]
    rel_studies = [
        s for sid, s in ledger.get("studies", {}).items()
        if sid in target_ids or sid in set(_normalize_targets(ticket.get("study_dirs")))
    ]
    context_snip = yaml.safe_dump(
        {"relevant_claims": rel_claims, "relevant_studies": rel_studies},
        sort_keys=False,
        allow_unicode=True,
    )
    return (
        f"You are a focused READ-ONLY forensic micro-investigator assigned ticket `{ticket['id']}`.\n"
        "Your working directory is the root containing raw study directories (code, tables, reports).\n"
        f"EFFICIENCY GUARDRAIL: Stay laser-focused on this ticket. Use at most ~{cmd_budget} "
        "targeted file reads/grep commands; inspect exact code lines (`model/*.py`), CSV rows "
        "(`output/*.csv`), and report sections (`output/report.md`) directly.\n"
        "EVIDENCE DISCIPLINE: Every finding MUST include a verbatim `receipt` citing the exact "
        "`relative/path:Lstart-Lend` (or CSV filename + column/row values) and exact quoted values. "
        "Never guess or extrapolate what a file says without reading it.\n\n"
        "=== ASSIGNED TICKET ===\n"
        f"{json.dumps(ticket, indent=2)}\n\n"
        "=== RELEVANT LEDGER ENTRIES ===\n"
        f"{context_snip}\n\n"
        "Return ONLY a JSON object inside a ```json fenced block:\n"
        "{\n"
        f'  "ticket_id": "{ticket["id"]}",\n'
        '  "status": "verified" | "refuted" | "inconclusive",\n'
        '  "findings": [\n'
        "    {\n"
        '      "severity": "pivotal" | "non_pivotal",\n'
        '      "targets": ["<claim_id_or_study_id>"],\n'
        '      "summary": "<precise finding directly verified in primary files>",\n'
        '      "receipt": "<exact relative/path:Lstart-Lend + verbatim values or code expression>",\n'
        '      "suggested_patch": "<concrete claim/tier/number/caveat update>"\n'
        "    }\n"
        "  ]\n"
        "}\n"
    )


def build_wildcard_hunter_prompt(
    ledger: dict[str, dict[str, dict[str, Any]]],
    tickets: Sequence[dict[str, Any]],
    *,
    cmd_budget: int = 14,
) -> str:
    """Stage 1b (Wild-Card): Unconstrained read-only code & data bug hunter (Arm D strength)."""
    covered = [
        {"id": t.get("id"), "targets": t.get("targets"), "question": t.get("question")}
        for t in tickets
    ]
    study_ids = sorted(ledger.get("studies", {}).keys())
    claim_headlines = [
        {
            "claim_id": cid,
            "tier": c.get("tier"),
            "headline": c.get("headline") or str(c.get("claim", ""))[:180],
        }
        for cid, c in sorted(ledger.get("claims", {}).items())
    ]
    return (
        "You are an unconstrained READ-ONLY Wild-Card Code & Data Forensic Hunter (`W1`).\n"
        "Targeted investigators are already handling the tickets listed below. YOUR job is to hunt "
        "for high-impact bugs, silent accounting/implementation defects, or unreported edge cases "
        "that triage DID NOT know to look for!\n\n"
        "High-yield targets to inspect directly in raw study files:\n"
        "- Silent double-counting or double-discounting in costing/effect loops (`model/*.py`)\n"
        "- Post-freeze operator splits or unbilled population flows (`treated != billed`)\n"
        "- Sign inversions, unit mismatches, or stacked-CSV vs. report table discrepancies\n"
        "- Withheld / conditional / boundary sensitivity results (e.g., EVSI/EVPI regime flips) "
        "omitted from headline claims\n"
        "- Estimand mismatches between modeled metrics and cited external trial endpoints\n\n"
        f"EFFICIENCY GUARDRAIL: Budget ~{cmd_budget} targeted grep/read commands across the raw "
        "study directories. Report ONLY rock-solid findings backed by exact `relative/path:Lstart-Lend` "
        "or CSV-row receipts. If you find nothing genuinely new beyond the tickets, return `[]`.\n\n"
        f"=== REGISTERED STUDIES ({len(study_ids)}) ===\n{json.dumps(study_ids)}\n\n"
        "=== TICKETS ALREADY ASSIGNED TO OTHER INVESTIGATORS ===\n"
        f"{json.dumps(covered, indent=2)}\n\n"
        "=== CURRENT CLAIM HEADLINES ===\n"
        f"{json.dumps(claim_headlines, indent=2)}\n\n"
        "Return ONLY a JSON object inside a ```json fenced block:\n"
        "{\n"
        '  "ticket_id": "W1",\n'
        '  "status": "verified" | "inconclusive",\n'
        '  "findings": [\n'
        "    {\n"
        '      "severity": "pivotal" | "non_pivotal",\n'
        '      "targets": ["<claim_id_or_study_id>"],\n'
        '      "summary": "<concrete previously unnoticed defect or edge case>",\n'
        '      "receipt": "<exact relative/path:Lstart-Lend + verbatim values or code expression>",\n'
        '      "suggested_patch": "<concrete claim/critique/caveat update>"\n'
        "    }\n"
        "  ]\n"
        "}\n"
    )


def build_patch_proposal_prompt(
    ledger: dict[str, dict[str, dict[str, Any]]],
    evidence_bundle: Sequence[dict[str, Any]],
) -> str:
    """Stage 1c: Structured claim-level patch proposer with mandatory receipt accounting."""
    return (
        "You are Stage 1c (Structured Ledger Patch Proposer). Your job is to translate verified "
        "Stage 1a triage fixes and Stage 1b forensic receipts into clean, minimal, claim-level "
        "YAML patches — WITHOUT rewriting prose narratives or silently dropping verified findings.\n\n"
        "STRICT RULES:\n"
        "1. EVERY item in `VERIFIED EVIDENCE RECEIPTS` below has a unique `receipt_id` (e.g., "
        "`R-D1`, `R-T1-1`, `R-W1-1`). You MUST account for EVERY SINGLE `receipt_id` either by:\n"
        "   - citing it in `receipt_ids` on one or more `claim_patches`, `new_critiques`, "
        "`critique_updates`, or `new_notes`, OR\n"
        "   - listing it in `explicitly_rejected` with a concrete justification.\n"
        "   Silent omission is treated as a compression-drop failure.\n"
        "2. Preserve all exact numbers, units, denominators, file:line receipts, and valid primary "
        "anchors. Never swap units (e.g., course price vs. device price) or alter untouched facts.\n"
        "3. Respect ledger validation invariants:\n"
        f"   - Valid claim tiers: {sorted(VALID_TIERS)}\n"
        f"   - Valid critique statuses: {sorted(VALID_CRITIQUE_STATUSES)}\n"
        "   - Do NOT leave a claim at `high_confidence` if an open/dissent/evidence_limited "
        "`pivotal` critique targets that claim (or its sole supporting study when no primary facts "
        "back it). Either downgrade `tier` or resolve the critique with a concrete `resolution`.\n"
        "   - Every `targets` entry must be an existing claim_id, study_id, fact_id, or `general`.\n"
        "4. Only include fields you intend to update inside `claim_patches[i].fields` — untouched "
        "keys on existing claims are automatically preserved.\n\n"
        "Return ONLY a JSON object inside a ```json fenced block:\n"
        "{\n"
        '  "claim_patches": [\n'
        "    {\n"
        '      "patch_id": "P1",\n'
        '      "claim_id": "<existing_claim_id>",\n'
        '      "fields": {"headline": "...", "claim": "...", "tier": "...", "caveats": "..."},\n'
        '      "receipt_ids": ["R-T1-1"],\n'
        '      "rationale": "<one-sentence summary of why this patch is needed>"\n'
        "    }\n"
        "  ],\n"
        '  "new_critiques": [\n'
        "    {\n"
        '      "patch_id": "NC1",\n'
        '      "targets": ["<claim_id_or_study_id>"],\n'
        '      "severity": "pivotal" | "non_pivotal",\n'
        '      "status": "open" | "resolved" | "evidence_limited" | "dissent",\n'
        '      "summary": "<concrete defect summary>",\n'
        '      "evidence_basis": "<verbatim file:line or data receipt>",\n'
        '      "resolution": "<required if status == resolved, else omit>",\n'
        '      "receipt_ids": ["R-W1-1"]\n'
        "    }\n"
        "  ],\n"
        '  "critique_updates": [\n'
        "    {\n"
        '      "patch_id": "CU1",\n'
        '      "critique_id": "<existing_critique_id>",\n'
        '      "fields": {"status": "resolved", "resolution": "...", "evidence_basis": "..."},\n'
        '      "receipt_ids": ["R-T1-1"]\n'
        "    }\n"
        "  ],\n"
        '  "new_notes": [\n'
        "    {\n"
        '      "patch_id": "NN1",\n'
        '      "targets": ["<claim_id_or_general>"],\n'
        '      "kind": "gap" | "question" | "untested_mechanism" | "data_need",\n'
        '      "text": "<concise open question or caveat>",\n'
        '      "receipt_ids": ["R-D2"]\n'
        "    }\n"
        "  ],\n"
        '  "explicitly_rejected": [\n'
        "    {\n"
        '      "receipt_id": "<receipt_id>",\n'
        '      "reason": "<why this finding is duplicate, already fixed, or unsupported>"\n'
        "    }\n"
        "  ]\n"
        "}\n\n"
        "=== VERIFIED EVIDENCE RECEIPTS ===\n"
        f"{json.dumps(list(evidence_bundle), indent=2)}\n\n"
        "=== CURRENT LEDGER (YAML) ===\n"
        f"{_serialize_ledger_compact(ledger)}\n"
    )


def build_gatekeeper_prompt(
    ledger: dict[str, dict[str, dict[str, Any]]],
    proposal: dict[str, Any],
    evidence_bundle: Sequence[dict[str, Any]],
    dropped_receipt_ids: Sequence[str],
    *,
    cmd_budget: int = 16,
) -> str:
    """Stage 2: Fresh read-only anti-failure-funnel Gatekeeper prompt."""
    touched_claims: dict[str, Any] = {}
    for p in proposal.get("claim_patches") or []:
        cid = str(p.get("claim_id") or "")
        if cid in ledger.get("claims", {}):
            touched_claims[cid] = ledger["claims"][cid]

    receipt_index = {r["receipt_id"]: r for r in evidence_bundle}
    dropped_details = [receipt_index[rid] for rid in dropped_receipt_ids if rid in receipt_index]

    return (
        "You are Stage 2 (Fresh Read-Only Anti-Failure-Funnel Gatekeeper).\n"
        "Your working directory is the root containing raw study directories (code, CSVs, reports).\n"
        f"Budget at most ~{cmd_budget} targeted file reads/greps to independently verify EVERY "
        "proposed patch before it can touch the authoritative ledger.\n\n"
        "Your 4 mandatory checks:\n"
        "1. FALSE-POSITIVE RETRACTION: Verify proposed numbers, code-line claims, gross-vs-net "
        "accounting, and units directly against raw study files. If a Stage 1 investigator misread "
        "a file or swapped a unit (e.g., course price vs. device price), set `verdict: \"reject\"` "
        "or `verdict: \"revise\"` with exact corrected fields and `file:line` receipt.\n"
        "2. COMPRESSION-DROP RECOVERY: Inspect `SILENTLY DROPPED RECEIPTS` below (if non-empty). "
        "If any dropped receipt is real and consequential, emit a `restored_patches` entry so it "
        "is NOT lost.\n"
        "3. ANTI-REGRESSION GUARD: Ensure no patch overwrites a valid primary anchor, promotes a "
        "quarantined/withheld figure into usable comparative evidence, or leaves a `high_confidence` "
        "claim over an unresolved pivotal critique.\n"
        "4. RESIDUAL RISKS: List any unresolved critical uncertainty that would warrant another round.\n\n"
        "Return ONLY a JSON object inside a ```json fenced block:\n"
        "{\n"
        '  "overall_verdict": "pass" | "pass_with_revisions" | "needs_attention",\n'
        '  "patch_verdicts": [\n'
        "    {\n"
        '      "patch_id": "<P1 | NC1 | CU1 | NN1>",\n'
        '      "verdict": "approve" | "revise" | "reject",\n'
        '      "verification_receipt": "<exact file:line or ledger anchor checked>",\n'
        '      "reason": "<concise verification note>",\n'
        '      "revised_fields": {"<optional corrected fields dict when verdict == revise>": "..."}\n'
        "    }\n"
        "  ],\n"
        '  "restored_patches": [\n'
        "    {\n"
        '      "patch_type": "claim_patch" | "new_critique" | "critique_update" | "new_note",\n'
        '      "payload": {"<same schema as proposal entry>": "..."},\n'
        '      "receipt_ids": ["<dropped_receipt_id>"],\n'
        '      "reason": "<why this dropped receipt must be restored>"\n'
        "    }\n"
        "  ],\n"
        '  "retracted_findings": [\n'
        "    {\n"
        '      "patch_id": "<rejected_patch_id>",\n'
        '      "receipt_id": "<optional_source_receipt_id>",\n'
        '      "refutation_receipt": "<exact file:line disproving the specialist claim>",\n'
        '      "summary": "<what the specialist misread>"\n'
        "    }\n"
        "  ],\n"
        '  "residual_risks": ["<optional remaining unresolved pivotal issue>"]\n'
        "}\n\n"
        "=== PROPOSED PATCH REGISTER (STAGE 1c) ===\n"
        f"{json.dumps(proposal, indent=2)}\n\n"
        "=== SILENTLY DROPPED RECEIPTS DETECTED DETERMINISTICALLY ===\n"
        f"{json.dumps(dropped_details, indent=2)}\n\n"
        "=== ORIGINAL LEDGER ENTRIES FOR TOUCHED CLAIMS ===\n"
        f"{yaml.safe_dump(touched_claims, sort_keys=False, allow_unicode=True)}\n\n"
        "=== FULL VERIFIED EVIDENCE RECEIPTS ===\n"
        f"{json.dumps(list(evidence_bundle), indent=2)}\n"
    )


# ---------------------------------------------------------------------------
# Deterministic receipt tracking & safe atomic ledger patching
# ---------------------------------------------------------------------------


def collect_evidence_receipts(
    triage_data: dict[str, Any],
    investigator_outputs: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Assign deterministic `receipt_id`s to every Stage 1a fix and Stage 1b verified finding."""
    receipts: list[dict[str, Any]] = []

    for idx, fix in enumerate(triage_data.get("direct_fixes") or [], start=1):
        if not isinstance(fix, dict):
            continue
        summary = str(fix.get("summary") or "").strip()
        if not summary:
            continue
        receipts.append(
            {
                "receipt_id": f"R-D{idx}",
                "source": "stage1a_triage",
                "severity": _safe_severity(fix.get("severity")),
                "targets": _normalize_targets(fix.get("targets")),
                "summary": summary,
                "receipt": str(fix.get("evidence_basis") or "").strip(),
                "suggested_patch": str(fix.get("suggested_fix") or "").strip(),
            }
        )

    for inv in investigator_outputs:
        if not isinstance(inv, dict):
            continue
        tid = str(inv.get("ticket_id") or "INV").strip()
        if str(inv.get("status") or "").strip().lower() == "refuted":
            continue
        for idx, f in enumerate(inv.get("findings") or [], start=1):
            if not isinstance(f, dict):
                continue
            summary = str(f.get("summary") or "").strip()
            receipt = str(f.get("receipt") or "").strip()
            if not summary:
                continue
            receipts.append(
                {
                    "receipt_id": f"R-{tid}-{idx}",
                    "source": f"stage1b_{tid}",
                    "severity": _safe_severity(f.get("severity")),
                    "targets": _normalize_targets(f.get("targets")),
                    "summary": summary,
                    "receipt": receipt,
                    "has_file_receipt": bool(receipt),
                    "suggested_patch": str(f.get("suggested_patch") or "").strip(),
                }
            )

    return receipts


def find_dropped_receipts(
    evidence_bundle: Sequence[dict[str, Any]],
    proposal: dict[str, Any],
) -> list[str]:
    """Deterministically detect any Stage 1 receipt omitted from Stage 1c patches & rejections."""
    accounted: set[str] = set()
    for section in ("claim_patches", "new_critiques", "critique_updates", "new_notes"):
        for item in proposal.get(section) or []:
            if not isinstance(item, dict):
                continue
            for rid in item.get("receipt_ids") or []:
                if rid:
                    accounted.add(str(rid).strip())
    for rej in proposal.get("explicitly_rejected") or []:
        if isinstance(rej, dict) and rej.get("receipt_id"):
            accounted.add(str(rej["receipt_id"]).strip())

    dropped: list[str] = []
    for rec in evidence_bundle:
        rid = str(rec["receipt_id"])
        # Require accounting for all triage direct fixes and all findings with concrete receipts
        if rec.get("source") == "stage1a_triage" or rec.get("has_file_receipt", True):
            if rid not in accounted:
                dropped.append(rid)
    return dropped


def _safe_severity(raw: Any) -> str:
    try:
        return _normalize_severity(raw)
    except ValueError:
        return "non_pivotal"


def resolve_final_patch_plan(
    proposal: dict[str, Any],
    gatekeeper: dict[str, Any],
) -> dict[str, Any]:
    """Filter Stage 1c patches through Stage 2 Gatekeeper verdicts + restored patches."""
    verdict_by_id: dict[str, dict[str, Any]] = {}
    for v in gatekeeper.get("patch_verdicts") or []:
        if isinstance(v, dict) and v.get("patch_id"):
            verdict_by_id[str(v["patch_id"]).strip()] = v

    approved = revised = rejected = missing_verdict_rejected = 0
    missing_verdict_patch_ids: list[str] = []
    final_claim_patches: list[dict[str, Any]] = []
    final_new_critiques: list[dict[str, Any]] = []
    final_critique_updates: list[dict[str, Any]] = []
    final_new_notes: list[dict[str, Any]] = []

    def _process(items: Sequence[dict[str, Any]], kind: str) -> list[dict[str, Any]]:
        nonlocal approved, revised, rejected, missing_verdict_rejected
        kept: list[dict[str, Any]] = []
        for idx, item in enumerate(items, start=1):
            if not isinstance(item, dict):
                continue
            pid = str(item.get("patch_id") or f"{kind}-{idx}").strip()
            v = verdict_by_id.get(pid)
            # Fail-closed: missing or invalid gatekeeper verdicts are ALWAYS rejected
            raw_verdict = v.get("verdict") if isinstance(v, dict) else None
            decision = (
                str(raw_verdict).strip().lower()
                if (raw_verdict is not None and not isinstance(raw_verdict, bool))
                else ""
            )
            if decision not in ("approve", "revise", "reject"):
                rejected += 1
                missing_verdict_rejected += 1
                missing_verdict_patch_ids.append(pid)
                continue
            if decision == "reject":
                rejected += 1
                continue
            merged = copy.deepcopy(item)
            if decision == "revise" and isinstance(v, dict):
                revised += 1
                rev_fields = v.get("revised_fields")
                if isinstance(rev_fields, dict) and rev_fields:
                    if kind in ("claim_patches", "critique_updates"):
                        base_fields = dict(merged.get("fields") or {})
                        base_fields.update(rev_fields)
                        merged["fields"] = base_fields
                    else:
                        merged.update(rev_fields)
                merged["_gatekeeper_verdict"] = "revise"
                merged["_gatekeeper_receipt"] = str(v.get("verification_receipt") or "").strip()
            else:
                approved += 1
                merged["_gatekeeper_verdict"] = "approve"
                if isinstance(v, dict):
                    merged["_gatekeeper_receipt"] = str(v.get("verification_receipt") or "").strip()
            kept.append(merged)
        return kept

    final_claim_patches = _process(proposal.get("claim_patches") or [], "claim_patches")
    final_new_critiques = _process(proposal.get("new_critiques") or [], "new_critiques")
    final_critique_updates = _process(proposal.get("critique_updates") or [], "critique_updates")
    final_new_notes = _process(proposal.get("new_notes") or [], "new_notes")

    restored_count = 0
    for rest in gatekeeper.get("restored_patches") or []:
        if not isinstance(rest, dict):
            continue
        ptype = str(rest.get("patch_type") or "").strip().lower()
        payload = rest.get("payload")
        if not isinstance(payload, dict):
            continue
        entry = copy.deepcopy(payload)
        entry["_restored_by_gatekeeper"] = True
        if rest.get("receipt_ids") and not entry.get("receipt_ids"):
            entry["receipt_ids"] = list(rest["receipt_ids"])
        if ptype == "claim_patch":
            final_claim_patches.append(entry)
            restored_count += 1
        elif ptype == "new_critique":
            final_new_critiques.append(entry)
            restored_count += 1
        elif ptype == "critique_update":
            final_critique_updates.append(entry)
            restored_count += 1
        elif ptype == "new_note":
            final_new_notes.append(entry)
            restored_count += 1

    return {
        "counts": {
            "approved": approved,
            "revised": revised,
            "rejected": rejected,
            "missing_verdict_rejected": missing_verdict_rejected,
            "restored": restored_count,
        },
        "missing_verdict_rejected": missing_verdict_rejected,
        "missing_verdict_patch_ids": missing_verdict_patch_ids,
        "claim_patches": final_claim_patches,
        "new_critiques": final_new_critiques,
        "critique_updates": final_critique_updates,
        "new_notes": final_new_notes,
        "retracted_findings": list(gatekeeper.get("retracted_findings") or []),
        "residual_risks": [str(r) for r in (gatekeeper.get("residual_risks") or []) if str(r).strip()],
    }


def _stable_id(prefix: str, payload: str) -> str:
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:8]
    return f"{prefix}-{digest}"


def _build_patched_ledger_in_memory(
    ledger: dict[str, dict[str, dict[str, Any]]],
    plan: dict[str, Any],
    *,
    author_tag: str = "exoskeleton-iterate",
) -> tuple[dict[str, dict[str, dict[str, Any]]], list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """Apply a gatekept patch plan to an in-memory copy of `ledger` for pre-commit validation."""
    patched = copy.deepcopy(ledger)
    claims = patched.setdefault("claims", {})
    critiques = patched.setdefault("critiques", {})
    notes = patched.setdefault("notes", {})
    patch_errors: list[str] = []

    for cp in plan.get("claim_patches") or []:
        cid = str(cp.get("claim_id") or "").strip()
        fields = cp.get("fields")
        if not cid or cid not in claims:
            patch_errors.append(f"Claim patch targets unknown claim_id '{cid}'")
            continue
        if not isinstance(fields, dict):
            patch_errors.append(f"Claim patch for '{cid}' missing 'fields' mapping")
            continue
        target_claim = claims[cid]
        for k, v in fields.items():
            if k == "claim_id" or str(k).startswith("_"):
                continue
            target_claim[k] = v
        rids = [str(r).strip() for r in (cp.get("receipt_ids") or []) if str(r).strip()]
        if rids:
            existing_rids = list(target_claim.get("iteration_receipts") or [])
            for r in rids:
                if r not in existing_rids:
                    existing_rids.append(r)
            target_claim["iteration_receipts"] = existing_rids

    for cu in plan.get("critique_updates") or []:
        crid = str(cu.get("critique_id") or "").strip()
        fields = cu.get("fields")
        if not crid or crid not in critiques:
            patch_errors.append(f"Critique update targets unknown critique_id '{crid}'")
            continue
        if not isinstance(fields, dict):
            patch_errors.append(f"Critique update for '{crid}' missing 'fields' mapping")
            continue
        for k, v in fields.items():
            if k == "critique_id" or str(k).startswith("_"):
                continue
            critiques[crid][k] = v

    new_critique_records: list[dict[str, Any]] = []
    for nc in plan.get("new_critiques") or []:
        summary = str(nc.get("summary") or "").strip()
        if not summary:
            continue
        targets = _normalize_targets(nc.get("targets"))
        sev = _safe_severity(nc.get("severity"))
        raw_status = str(nc.get("status") or "open").strip().lower()
        status = raw_status if raw_status in VALID_CRITIQUE_STATUSES else "open"
        crid = str(nc.get("critique_id") or "").strip() or _stable_id(
            "CR-iter", f"{','.join(sorted(targets))}|{sev}|{summary}"
        )
        rec: dict[str, Any] = {
            "critique_id": crid,
            "author": author_tag,
            "author_type": "ai_agent",
            "severity": sev,
            "status": status,
            "targets": targets,
            "summary": summary,
            "evidence_basis": str(nc.get("evidence_basis") or "").strip(),
        }
        res_txt = str(nc.get("resolution") or "").strip()
        if res_txt:
            rec["resolution"] = res_txt
        elif status == "resolved":
            rec["resolution"] = str(nc.get("evidence_basis") or "Resolved via gatekept patch.").strip()
        if nc.get("receipt_ids"):
            rec["iteration_receipts"] = list(nc["receipt_ids"])
        if crid not in critiques:
            critiques[crid] = rec
            new_critique_records.append(rec)

    new_note_records: list[dict[str, Any]] = []
    for nn in plan.get("new_notes") or []:
        text = str(nn.get("text") or "").strip()
        if not text:
            continue
        targets = _normalize_targets(nn.get("targets"))
        raw_kind = str(nn.get("kind") or "question").strip().lower().replace("-", "_").replace(" ", "_")
        kind = raw_kind if raw_kind in _VALID_QUESTION_KINDS else "question"
        nid = str(nn.get("note_id") or "").strip() or _stable_id(
            "Q-iter", f"{','.join(sorted(targets))}|{kind}|{text}"
        )
        rec = {
            "note_id": nid,
            "author": author_tag,
            "author_type": "ai_agent",
            "date": _dt.date.today().isoformat(),
            "kind": kind,
            "targets": targets,
            "text": text,
        }
        if nn.get("receipt_ids"):
            rec["iteration_receipts"] = list(nn["receipt_ids"])
        if nid not in notes:
            notes[nid] = rec
            new_note_records.append(rec)

    return patched, new_critique_records, new_note_records, patch_errors


def _atomic_update_yaml_section(
    path: Path,
    section: str,
    id_field: str,
    updated_map: dict[str, dict[str, Any]],
) -> None:
    """Atomically write updated records back to a YAML ledger file preserving ordering & extra keys."""
    doc: dict[str, Any] = {}
    existing: list[dict[str, Any]] = []
    if path.exists():
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            doc = dict(raw)
            existing = list(raw.get(section) or [])
        elif isinstance(raw, list):
            existing = list(raw)

    new_list: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in existing:
        iid = str(item.get(id_field) or "").strip()
        if iid in updated_map:
            new_list.append(updated_map[iid])
            seen.add(iid)
        else:
            new_list.append(item)
            if iid:
                seen.add(iid)
    for iid, item in updated_map.items():
        if iid not in seen:
            new_list.append(item)

    doc[section] = new_list
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(
        yaml.safe_dump(doc, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    os.replace(tmp_path, path)


def apply_patch_plan_to_ledger(
    ledger_dir: Path | str,
    plan: dict[str, Any],
    *,
    dry_run: bool = False,
    base_ledger: dict[str, dict[str, dict[str, Any]]] | None = None,
) -> tuple[bool, list[str], dict[str, dict[str, dict[str, Any]]]]:
    """Validate a gatekept patch plan against `ledger_dir` and optionally commit atomically."""
    root = Path(ledger_dir)
    ledger = copy.deepcopy(base_ledger) if base_ledger is not None else load_ledger(root)
    patched, new_critiques, new_notes, patch_errors = _build_patched_ledger_in_memory(ledger, plan)
    errors = patch_errors + validate_ledger(patched)
    if errors:
        return False, errors, ledger
    if dry_run:
        return True, [], patched

    if plan.get("claim_patches"):
        _atomic_update_yaml_section(root / "claims.yaml", "claims", "claim_id", patched["claims"])
    if plan.get("critique_updates"):
        _atomic_update_yaml_section(
            root / "critiques.yaml", "critiques", "critique_id", patched["critiques"]
        )
    elif new_critiques:
        _atomic_ratchet_merge(root / "critiques.yaml", "critiques", "critique_id", new_critiques)
    if new_notes:
        _atomic_ratchet_merge(root / "notes.yaml", "notes", "note_id", new_notes)

    return True, [], patched


# ---------------------------------------------------------------------------
# Checkpoint helper & Markdown report renderer
# ---------------------------------------------------------------------------


def _run_or_load_json_step(
    ckpt_path: Path,
    prompt: str,
    call: StageCall,
    *,
    resume: bool,
    runner: Callable[[str, StageCall], str],
) -> tuple[dict[str, Any] | None, float, str | None]:
    if resume and ckpt_path.exists():
        try:
            cached = json.loads(ckpt_path.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and isinstance(cached.get("parsed"), dict):
                return cached["parsed"], 0.0, None
        except ValueError:
            pass

    t0 = time.monotonic()
    raw = ""
    try:
        raw = runner(prompt, call)
        parsed, parse_err = extract_json_object(raw)
        elapsed = round(time.monotonic() - t0, 2)
        if parse_err or parsed is None:
            return None, elapsed, f"{call.step_id}: {parse_err}"
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        ckpt_path.write_text(
            json.dumps(
                {
                    "step_id": call.step_id,
                    "stage": call.stage,
                    "provider": call.provider,
                    "model": call.model,
                    "elapsed_s": elapsed,
                    "parsed": parsed,
                    "raw_text": raw,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return parsed, elapsed, None
    except Exception as exc:
        return None, round(time.monotonic() - t0, 2), f"{call.step_id}: {exc}"


def format_iteration_report(
    *,
    result: IterateResult,
    triage_data: dict[str, Any],
    evidence_bundle: Sequence[dict[str, Any]],
    final_plan: dict[str, Any],
    gatekeeper_data: dict[str, Any],
) -> str:
    """Render a human-readable Markdown summary of the Hybrid C+D iteration run."""
    counts = final_plan.get("counts") or {}
    lines = [
        "# Hybrid C+D Iterative Synthesis Report",
        "",
        f"- **Status:** `{'PASS' if result.ok else 'ATTENTION'}` · **Gatekeeper Verdict:** `{result.overall_verdict}`",
        f"- **Rounds completed:** {result.rounds_completed} · **Ledger applied:** `{result.applied}`",
        f"- **Verified Stage-1 receipts:** {result.receipt_count} · **Silently dropped detected:** {len(result.dropped_receipt_ids)}",
        (
            f"- **Gatekeeper patch outcomes:** "
            f"{counts.get('approved', 0)} approved · "
            f"{counts.get('revised', 0)} revised · "
            f"{counts.get('rejected', 0)} rejected"
            + (
                f" ({counts.get('missing_verdict_rejected', 0)} fail-closed missing/invalid verdict)"
                if counts.get("missing_verdict_rejected", 0)
                else " (false positives retracted)"
            )
            + f" · {counts.get('restored', 0)} restored"
        ),
        "",
        "## 1. Stage 1a Triage Tickets Issued",
    ]
    tickets = triage_data.get("tickets") or []
    if not tickets:
        lines.append("- No raw-file investigation tickets required.")
    else:
        for t in tickets:
            lines.append(
                f"- **`{t.get('id')}`** ({', '.join(_normalize_targets(t.get('targets')))}): {t.get('question')}"
            )

    lines += ["", "## 2. Verified Evidence Receipts (Stage 1a + 1b)"]
    if not evidence_bundle:
        lines.append("- No defects or forensic findings raised.")
    else:
        for rec in evidence_bundle:
            tag = "DROPPED→FLAGGED" if rec["receipt_id"] in result.dropped_receipt_ids else "ACCOUNTED"
            lines.append(
                f"- **`{rec['receipt_id']}`** [`{rec['source']}` · {rec['severity'].upper()} · {tag}] "
                f"({', '.join(rec['targets'])}): {rec['summary']}"
            )
            if rec.get("receipt"):
                lines.append(f"  - *Receipt:* `{rec['receipt']}`")

    lines += ["", "## 3. Gatekeeper Retractions (False Positives Caught)"]
    retractions = final_plan.get("retracted_findings") or []
    if not retractions:
        lines.append("- None.")
    else:
        for r in retractions:
            lines.append(
                f"- **`{r.get('patch_id', 'unknown')}`**: {r.get('summary', '')} "
                f"*(Refutation: `{r.get('refutation_receipt', '')}`)*"
            )

    lines += ["", "## 4. Approved / Revised / Restored Ledger Patches"]
    for cp in final_plan.get("claim_patches") or []:
        cid = cp.get("claim_id", "?")
        fields = ", ".join(sorted((cp.get("fields") or {}).keys()))
        rids = ", ".join(cp.get("receipt_ids") or [])
        lines.append(f"- **Claim `{cid}`** (`{fields}`) ← receipts `{rids}`: {cp.get('rationale', '')}")
    for nc in final_plan.get("new_critiques") or []:
        lines.append(
            f"- **New Critique** [{str(nc.get('severity', 'non_pivotal')).upper()}] "
            f"({', '.join(_normalize_targets(nc.get('targets')))}): {nc.get('summary', '')}"
        )
    for cu in final_plan.get("critique_updates") or []:
        lines.append(
            f"- **Update Critique `{cu.get('critique_id', '?')}`**: "
            f"{json.dumps(cu.get('fields') or {})}"
        )
    for nn in final_plan.get("new_notes") or []:
        lines.append(
            f"- **New Note** [{str(nn.get('kind', 'question')).upper()}]: {nn.get('text', '')}"
        )

    if result.validation_errors:
        lines += ["", "## 5. Ledger Validation Blockers (Not Applied)"]
        for err in result.validation_errors:
            lines.append(f"- **ERROR:** {err}")

    residual = final_plan.get("residual_risks") or []
    if residual:
        lines += ["", "## 6. Residual Risks"]
        for rr in residual:
            lines.append(f"- {rr}")

    if result.timings_s:
        lines += ["", "## 7. Stage Timings (seconds)"]
        for step, sec in result.timings_s.items():
            lines.append(f"- `{step}`: {sec:.2f}s")

    return "\n".join(lines).strip() + "\n"


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------


def run_hybrid_iteration(
    ledger_dir: Path | str,
    studies_root: Path | str,
    out_dir: Path | str,
    *,
    config: IterateConfig | None = None,
    draft_path: Path | str | None = None,
    prior_baseline_path: Path | str | None = None,
    studies_audit_path: Path | str | None = None,
    runner_override: Callable[[str, StageCall], str] | None = None,
) -> IterateResult:
    """Execute the Hybrid C+D investigative loop with checkpointing and Gatekeeper verification."""
    cfg = config or IterateConfig()
    ledger_path = Path(ledger_dir)
    studies_path = Path(studies_root).resolve()
    output_root = Path(out_dir)
    ckpt_root = output_root / "checkpoints"
    ckpt_root.mkdir(parents=True, exist_ok=True)

    if not studies_path.is_dir():
        raise FileNotFoundError(f"Studies root directory does not exist: {studies_path}")

    draft_text = Path(draft_path).read_text(encoding="utf-8") if draft_path else ""
    prior_text = Path(prior_baseline_path).read_text(encoding="utf-8") if prior_baseline_path else ""
    audit_text = Path(studies_audit_path).read_text(encoding="utf-8") if studies_audit_path else ""

    runner = runner_override or _invoke_stage_provider
    timings_s: dict[str, float] = {}
    errors: list[str] = []

    current_ledger = load_ledger(ledger_path)
    prior_round_risks: list[str] = []

    last_triage: dict[str, Any] = {}
    last_evidence: list[dict[str, Any]] = []
    last_plan: dict[str, Any] = {}
    last_gatekeeper: dict[str, Any] = {}
    last_dropped: list[str] = []
    rounds_completed = 0
    applied_any = False
    validation_errors: list[str] = []

    for round_idx in range(1, max(1, cfg.max_rounds) + 1):
        r_prefix = f"r{round_idx}"

        # --- Stage 1a: Cross-Provider Closed-Context Triage ---
        triage_call = StageCall(
            stage="triage",
            step_id=f"{r_prefix}_stage1a_triage",
            provider=cfg.triage_provider,
            model=cfg.triage_model,
            read_only_root=None,
            timeout_s=cfg.triage_timeout_s,
            reasoning_effort=cfg.codex_reasoning_effort if cfg.triage_provider == "codex" else cfg.claude_effort,
        )
        triage_prompt = build_triage_prompt(
            current_ledger,
            draft_text=draft_text,
            prior_baseline_text=prior_text,
            studies_audit_text=audit_text,
            max_tickets=cfg.max_tickets,
            round_idx=round_idx,
            prior_round_risks=prior_round_risks,
        )
        triage_data, triage_sec, err = _run_or_load_json_step(
            ckpt_root / f"{triage_call.step_id}.json",
            triage_prompt,
            triage_call,
            resume=cfg.resume,
            runner=runner,
        )
        timings_s[triage_call.step_id] = triage_sec
        if err or triage_data is None:
            errors.append(err or f"{triage_call.step_id}: empty triage output")
            break
        last_triage = triage_data

        raw_tickets = [
            t for t in (triage_data.get("tickets") or []) if isinstance(t, dict) and t.get("question")
        ][: max(0, cfg.max_tickets)]
        for idx, t in enumerate(raw_tickets, start=1):
            t.setdefault("id", f"T{idx}")

        # --- Stage 1b: Parallel Read-Only Micro-Investigators + Optional Wild-Card Hunter ---
        inv_tasks: list[tuple[StageCall, str, Path]] = []
        for t in raw_tickets:
            tid = str(t["id"]).strip()
            call = StageCall(
                stage="investigator",
                step_id=f"{r_prefix}_stage1b_{tid}",
                provider=cfg.investigator_provider,
                model=cfg.investigator_model,
                read_only_root=studies_path,
                timeout_s=cfg.investigator_timeout_s,
                reasoning_effort=(
                    cfg.codex_reasoning_effort
                    if cfg.investigator_provider == "codex"
                    else cfg.claude_effort
                ),
            )
            prompt = build_micro_investigator_prompt(
                t, current_ledger, cmd_budget=cfg.investigator_cmd_budget
            )
            inv_tasks.append((call, prompt, ckpt_root / f"{call.step_id}.json"))

        if cfg.include_wildcard:
            wc_call = StageCall(
                stage="wildcard",
                step_id=f"{r_prefix}_stage1b_W1_wildcard",
                provider=cfg.wildcard_provider,
                model=cfg.wildcard_model,
                read_only_root=studies_path,
                timeout_s=cfg.investigator_timeout_s,
                reasoning_effort=(
                    cfg.codex_reasoning_effort
                    if cfg.wildcard_provider == "codex"
                    else cfg.claude_effort
                ),
            )
            wc_prompt = build_wildcard_hunter_prompt(
                current_ledger, raw_tickets, cmd_budget=cfg.investigator_cmd_budget + 2
            )
            inv_tasks.append((wc_call, wc_prompt, ckpt_root / f"{wc_call.step_id}.json"))

        inv_outputs: list[dict[str, Any]] = []
        if inv_tasks:
            workers = max(1, min(cfg.max_workers, len(inv_tasks)))
            ordered_inv: list[tuple[int, str, dict[str, Any] | None, float, str | None]] = []
            with ThreadPoolExecutor(max_workers=workers) as pool:
                fut_map = {
                    pool.submit(
                        _run_or_load_json_step,
                        ckpt,
                        prompt,
                        call,
                        resume=cfg.resume,
                        runner=runner,
                    ): (idx, call.step_id)
                    for idx, (call, prompt, ckpt) in enumerate(inv_tasks)
                }
                for fut in as_completed(fut_map):
                    idx, step_id = fut_map[fut]
                    parsed, isec, ierr = fut.result()
                    ordered_inv.append((idx, step_id, parsed, isec, ierr))
            for _, step_id, parsed, isec, ierr in sorted(ordered_inv, key=lambda x: x[0]):
                timings_s[step_id] = isec
                if ierr:
                    errors.append(ierr)
                elif parsed is not None:
                    inv_outputs.append(parsed)

        evidence_bundle = collect_evidence_receipts(triage_data, inv_outputs)
        last_evidence = evidence_bundle

        # Short-circuit cleanly if nothing needs patching
        if not evidence_bundle:
            last_gatekeeper = {"overall_verdict": "pass", "patch_verdicts": [], "residual_risks": []}
            last_plan = resolve_final_patch_plan({}, last_gatekeeper)
            last_dropped = []
            rounds_completed = round_idx
            break

        # --- Stage 1c: Structured Claim-Level Patch Proposal ---
        patch_call = StageCall(
            stage="patcher",
            step_id=f"{r_prefix}_stage1c_patch_proposal",
            provider=cfg.patcher_provider,
            model=cfg.patcher_model,
            read_only_root=None,
            timeout_s=cfg.patcher_timeout_s,
            reasoning_effort=cfg.claude_effort if cfg.patcher_provider == "claude" else cfg.codex_reasoning_effort,
        )
        patch_prompt = build_patch_proposal_prompt(current_ledger, evidence_bundle)
        proposal, psec, perr = _run_or_load_json_step(
            ckpt_root / f"{patch_call.step_id}.json",
            patch_prompt,
            patch_call,
            resume=cfg.resume,
            runner=runner,
        )
        timings_s[patch_call.step_id] = psec
        if perr or proposal is None:
            errors.append(perr or f"{patch_call.step_id}: empty patch proposal")
            break

        # Deterministic compression-drop check BEFORE Gatekeeper runs
        dropped_ids = find_dropped_receipts(evidence_bundle, proposal)
        last_dropped = dropped_ids

        # --- Stage 2: Fresh Read-Only Anti-Failure-Funnel Gatekeeper ---
        gate_call = StageCall(
            stage="gatekeeper",
            step_id=f"{r_prefix}_stage2_gatekeeper",
            provider=cfg.gatekeeper_provider,
            model=cfg.gatekeeper_model,
            read_only_root=studies_path,
            timeout_s=cfg.gatekeeper_timeout_s,
            reasoning_effort=(
                cfg.codex_reasoning_effort
                if cfg.gatekeeper_provider == "codex"
                else cfg.claude_effort
            ),
        )
        gate_prompt = build_gatekeeper_prompt(
            current_ledger,
            proposal,
            evidence_bundle,
            dropped_ids,
            cmd_budget=cfg.gatekeeper_cmd_budget,
        )
        gatekeeper_data, gsec, gerr = _run_or_load_json_step(
            ckpt_root / f"{gate_call.step_id}.json",
            gate_prompt,
            gate_call,
            resume=cfg.resume,
            runner=runner,
        )
        timings_s[gate_call.step_id] = gsec
        if gerr or gatekeeper_data is None:
            errors.append(gerr or f"{gate_call.step_id}: empty gatekeeper response")
            break
        last_gatekeeper = gatekeeper_data

        final_plan = resolve_final_patch_plan(proposal, gatekeeper_data)
        last_plan = final_plan
        rounds_completed = round_idx

        # Always validate against current ledger; commit atomically only when cfg.apply=True
        valid_ok, val_errs, next_ledger = apply_patch_plan_to_ledger(
            ledger_path,
            final_plan,
            dry_run=not cfg.apply,
            base_ledger=current_ledger,
        )
        validation_errors = val_errs
        if not valid_ok:
            errors.append(f"Round {round_idx} patched ledger failed validation ({len(val_errs)} error(s))")
            break
        if cfg.apply:
            applied_any = True
            current_ledger = load_ledger(ledger_path)
        else:
            current_ledger = next_ledger

        verdict = str(gatekeeper_data.get("overall_verdict") or "pass").strip().lower()
        prior_round_risks = list(final_plan.get("residual_risks") or [])
        if verdict != "needs_attention" or not prior_round_risks:
            break

    counts = last_plan.get("counts") or {}
    overall_verdict = str(last_gatekeeper.get("overall_verdict") or ("error" if errors else "pass"))
    plan_path = output_root / "final_patch_plan.json"
    report_path = output_root / "ITERATION_REPORT.md"

    result = IterateResult(
        ok=(not errors and not validation_errors),
        rounds_completed=rounds_completed,
        out_dir=output_root,
        report_path=report_path,
        plan_path=plan_path,
        overall_verdict=overall_verdict,
        receipt_count=len(last_evidence),
        dropped_receipt_ids=last_dropped,
        approved_patches=int(counts.get("approved", 0)),
        revised_patches=int(counts.get("revised", 0)),
        rejected_patches=int(counts.get("rejected", 0)),
        missing_verdict_rejected=int(counts.get("missing_verdict_rejected", 0)),
        restored_patches=int(counts.get("restored", 0)),
        applied=applied_any,
        validation_errors=validation_errors,
        timings_s=timings_s,
        errors=errors,
    )

    plan_path.write_text(
        json.dumps(
            {
                "ok": result.ok,
                "overall_verdict": result.overall_verdict,
                "rounds_completed": result.rounds_completed,
                "applied": result.applied,
                "dropped_receipt_ids": result.dropped_receipt_ids,
                "validation_errors": result.validation_errors,
                "errors": result.errors,
                "evidence_receipts": last_evidence,
                "final_plan": last_plan,
                "timings_s": timings_s,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    report_path.write_text(
        format_iteration_report(
            result=result,
            triage_data=last_triage,
            evidence_bundle=last_evidence,
            final_plan=last_plan,
            gatekeeper_data=last_gatekeeper,
        ),
        encoding="utf-8",
    )
    return result
