"""Human-reader synthesis publisher, 4-Axis Evidence Packets, styled DOCX & ZIP packager.

Renders:
  1. Standalone per-claim Evidence Packets (`evidence_packets/<claim_id>.md`) with a
     standardized Page-1 4-Axis Evaluation Scorecard (Evidence Support, Contradictions,
     Novelty, Decision Usefulness), optional pseudo-Bayesian credence/update log,
     structured evidence tables, step-by-step derivation chains, linked notes, and
     `EVIDENCE_PACKETS_INDEX.md`.
  2. Concise, scannable Master Reader Brief (`READOUT_BRIEF.md`) structured with:
     - Executive Bottom Line + optional "What Changed Since Previous Version — And Why"
     - Optional Decision Action Playbook & Confidence/Credence Guide
     - Compact 4-column "What Knowledge Is New vs. Pre-Existing" table + Confirmed Baseline
     - Inline-anchored 300-DPI synthesis figures (via `figures_manifest.json`)
     - Clean 4-bullet Claim Evaluation Cards (grouped by theme, linking to full Evidence Packets)
     - Compact Do-Not-Regress Log (with explicit reopen triggers) & Open Critiques
     - Optional Roadmap/Questions + compact Glossary + 6-column Appendix A Scorecard
  3. Publication-grade `.docx` via `python-docx` (proportional column widths, navy `#16325C`
     repeating headers, `#F3F6FA` zebra stripes, `cantSplit` rows, `keep_with_next` headings
     & figures, shaded callouts, `Page X of Y` footer; graceful `pandoc` fallback).
"""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

import yaml

from exoskeleton.audit import (
    audit_document_structure,
    audit_quarantine_compliance,
    audit_scorecard_claim_review_consistency,
    get_study_readmission,
    is_claim_quarantined,
    is_study_quarantined,
    parse_single_markdown_image,
)
from exoskeleton.ledger import (
    classify_author_type,
    load_ledger,
    summarize_review_provenance,
    validate_ledger,
)

AUTHOR_TYPE_BADGES = {
    "human": "[Human]",
    "ai_agent": "[AI Agent]",
}

QUARANTINE_SECTION_TITLE = "Quarantined Diagnostics — Do Not Cite for Policy"

ORIGIN_BADGES = {
    "new_primary_data": "[New Primary Data]",
    "accounting_reconciliation": "[New Accounting]",
    "price_accounting": "[New Accounting]",  # backwards-compatible alias
    "new_model_inference": "[New Model Inference]",
    "extends_prior_art": "[Extends Prior Art]",
    "confirmed_prior_art": "[Confirmed]",
    "retracted": "[Retracted]",
}

TIER_LABELS = {
    "high_confidence": "High Confidence",
    "directional_conditional": "Directional / Conditional",
    "evidence_limited": "Evidence-Limited",
    "exploratory_withheld": "Exploratory / Withheld",
    "retracted": "Retracted",
}

_UNRESOLVED_CRITIQUE_STATUSES = ("open", "dissent", "evidence_limited")
_ACRONYM_RE = re.compile(r"\b([A-Z][A-Z0-9]{2,5})\b")
_IGNORE_ACRONYMS = {
    "USD",
    "CSV",
    "JSON",
    "YAML",
    "DOCX",
    "ZIP",
    "PDF",
    "PNG",
    "DPI",
    "URL",
    "CLI",
    "API",
    "SHA",
    "FIG",
    "REF",
    "NOTE",
    "PASS",
    "FAIL",
    "TRUE",
    "FALSE",
    "HIGH",
    "LOW",
    "NEW",
    "OPEN",
    "RESOLVED",
    "BLOCKED",
    "AND",
    "BUT",
    "NOT",
    "ONLY",
    "II",
    "III",
    "IV",
    "VI",
    "VII",
    "VIII",
}


def _safe_filename_stem(name: str, label: str = "filename") -> str:
    s = str(name).strip()
    if "\x00" in s:
        raise ValueError(f"Unsafe {label}: {name!r}")
    p = Path(s)
    if (
        not s
        or p.is_absolute()
        or p.name != s
        or ".." in p.parts
        or "/" in s
        or "\\" in s
    ):
        raise ValueError(f"Unsafe {label}: {name!r}")
    return s


def _safe_finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _md_cell(val: Any) -> str:
    """Escape a value safely for a GitHub-Flavored Markdown table cell."""
    s = " ".join(str(val if val is not None else "").splitlines()).strip()
    return s.replace("|", r"\|")


def _brief_sentence(text: Any, max_chars: int = 165) -> str:
    """Return a concise single-sentence summary suitable for scannable table cells."""
    s = " ".join(str(text or "").splitlines()).strip()
    if len(s) <= max_chars:
        return s
    cut = s[: max_chars - 1]
    if " " in cut:
        cut = cut.rsplit(" ", 1)[0]
    return cut.rstrip(" ,;:-") + "..."


def _plural(count: int, singular: str, plural: str | None = None) -> str:
    word = singular if count == 1 else (plural or f"{singular}s")
    return f"{count} {word}"


def _critiques_for_target(
    ledger: dict[str, dict[str, dict[str, Any]]],
    target_id: str,
) -> list[dict[str, Any]]:
    out = []
    for cr in ledger.get("critiques", {}).values():
        if target_id in (cr.get("targets") or []):
            out.append(cr)
    return sorted(out, key=lambda x: str(x.get("critique_id", "")))


def _notes_for_target(
    ledger: dict[str, dict[str, dict[str, Any]]],
    target_id: str,
) -> list[dict[str, Any]]:
    out = []
    for note in ledger.get("notes", {}).values():
        if target_id in (note.get("targets") or []):
            out.append(note)
    return sorted(out, key=lambda x: str(x.get("note_id", "")))


def _author_badge(entry: dict[str, Any]) -> str:
    return AUTHOR_TYPE_BADGES.get(classify_author_type(entry), "[AI Agent]")


def _has_parameter_health(aud: dict[str, Any] | None) -> bool:
    if not isinstance(aud, dict):
        return False
    ph = aud.get("parameter_health")
    if not isinstance(ph, dict):
        return False
    return bool(
        ph.get("calibration_exists")
        or ph.get("engine_exists")
        or ph.get("has_burnin_check")
        or ph.get("burnin_check_status") is not None
        or ph.get("prior_posterior_tension_flags")
        or ph.get("fixed_params_declared")
        or ph.get("stage1_micro_declared")
        or ph.get("rhat_max") is not None
        or ph.get("ess_min") is not None
    )


def _format_parameter_health(
    aud: dict[str, Any] | None,
    *,
    include_convergence: bool = True,
) -> str:
    if not _has_parameter_health(aud):
        return "n/a"
    ph = (aud or {}).get("parameter_health") or {}
    parts: list[str] = []
    burnin_status = ph.get("burnin_check_status")
    if burnin_status == "failed":
        parts.append("Burn-in: FAIL")
    elif burnin_status == "passed":
        parts.append("Burn-in: ok")
    elif burnin_status == "logged":
        parts.append("Burn-in: logged")
    elif ph.get("has_burnin_check"):
        parts.append("Burn-in: ok")
    elif ph.get("engine_has_burnin_or_equilibrium"):
        parts.append("Burn-in: code-only")
    elif ph.get("calibration_exists"):
        parts.append("Burn-in check: unlogged")

    flags = ph.get("prior_posterior_tension_flags") or []
    if flags:
        shown = ", ".join(str(x) for x in flags[:3])
        extra = f" +{len(flags) - 3}" if len(flags) > 3 else ""
        parts.append(f"Tension: {len(flags)} ({shown}{extra})")
    elif ph.get("calibration_exists"):
        parts.append("Tension: 0")

    fp = ph.get("fixed_params_declared")
    if isinstance(fp, bool):
        if fp:
            parts.append("Fixed: yes")
    elif isinstance(fp, int) and fp > 0:
        parts.append(f"Fixed: {fp}")
    elif ph.get("stage1_micro_declared"):
        parts.append("Stage1: yes")

    if include_convergence:
        rhat = _safe_finite_float((aud or {}).get("posterior_rhat"))
        if rhat is None:
            rhat = _safe_finite_float(ph.get("rhat_max"))
        ess = _safe_finite_float((aud or {}).get("posterior_ess"))
        if ess is None:
            ess = _safe_finite_float(ph.get("ess_min"))
        conv_bits = []
        if rhat is not None:
            conv_bits.append(f"R-hat {rhat:.3f}")
        if ess is not None:
            conv_bits.append(f"ESS {ess:.0f}")
        if conv_bits:
            parts.append(" / ".join(conv_bits))

    return " · ".join(parts) if parts else "n/a"


def _normalize_evidence_table(table: Any) -> tuple[list[str], list[list[Any]]]:
    if not table:
        return [], []
    if isinstance(table, dict) and "headers" in table and "rows" in table:
        return [str(h) for h in table["headers"]], [list(r) for r in table["rows"]]
    if isinstance(table, list) and table and isinstance(table[0], dict):
        seen: list[str] = []
        for row in table:
            for k in row.keys():
                ks = str(k)
                if ks not in seen:
                    seen.append(ks)
        return seen, [[row.get(h, "") for h in seen] for row in table]
    return [], []


def _split_evidence_table_by_quarantine(
    table: Any,
    quarantined_study_ids: set[str],
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    headers, rows = _normalize_evidence_table(table)
    if not headers or not rows:
        return None, None
    if not quarantined_study_ids:
        return {"headers": headers, "rows": rows}, None
    pats = [
        re.compile(rf"(?<![A-Za-z0-9_-]){re.escape(sid)}(?![A-Za-z0-9_-])")
        for sid in sorted(quarantined_study_ids)
    ]
    settled: list[list[Any]] = []
    quarantined: list[list[Any]] = []
    for r in rows:
        joined = " ".join(str(c) for c in r)
        if any(p.search(joined) for p in pats):
            quarantined.append(r)
        else:
            settled.append(r)
    return (
        {"headers": headers, "rows": settled} if settled else None,
        {"headers": headers, "rows": quarantined} if quarantined else None,
    )


def _format_open_pivotal_cell(aud: dict[str, Any]) -> str:
    """Format the Open Pivotal / Run Objections cell, surfacing claim_review.json counts when present."""
    piv = aud.get("open_pivotal_count")
    piv_s = "n/a" if piv is None else str(piv)
    run_open = aud.get("run_open_findings_count")
    run_high = aud.get("run_open_high_findings_count")
    if run_open is None and run_high is None:
        return piv_s
    bits: list[str] = []
    if run_open is not None:
        bits.append(f"{run_open} open")
    if run_high is not None:
        bits.append(f"{run_high} high")
    return f"{piv_s} (run: {', '.join(bits)})"


def _format_admission_cell(
    aud: dict[str, Any],
    study_entry: dict[str, Any] | None = None,
) -> str:
    raw_adm = aud.get("study_admission")
    adm = "n/a" if raw_adm is None or not str(raw_adm).strip() else str(raw_adm)
    readm = get_study_readmission(aud, study_entry)
    if readm is not None:
        if readm["status"] == "admitted":
            adm = f"{adm} [READMITTED]"
        elif readm["status"] == "directional_only":
            adm = f"{adm} [DIRECTIONAL_ONLY]"
    elif is_study_quarantined(aud, study_entry):
        adm = f"{adm} [QUARANTINED]"
    elif aud.get("run_all_policy_claims_withheld") is True:
        adm = f"{adm} [run: all withheld]"
    return adm


def _render_study_telemetry_table(
    study_rows: list[tuple[str, str]],
    studies_audit: dict[str, dict[str, Any]],
    *,
    show_param_health: bool,
    ledger_studies: dict[str, dict[str, Any]] | None = None,
) -> list[str]:
    st_map = ledger_studies or {}
    if show_param_health:
        lines = [
            "| Study | Relation | Admission | Holdout WAPE (Looks) | Open Pivotal | CSV Clean | Parameter & Physics Health |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
    else:
        lines = [
            "| Study | Relation | Admission | Holdout WAPE (Looks) | Open Pivotal | CSV Clean |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    for sid, rel in study_rows:
        aud = studies_audit.get(sid, {})
        wape_f = _safe_finite_float(aud.get("holdout_wape"))
        wape = f"{wape_f * 100:.1f}%" if wape_f is not None else "n/a"
        looks = "n/a" if aud.get("holdout_looks") is None else aud["holdout_looks"]
        scen_clean = (aud.get("scenarios") or {}).get("clean")
        scen_ok = "n/a" if scen_clean is None else scen_clean
        piv_s = _format_open_pivotal_cell(aud)
        adm = _format_admission_cell(aud, st_map.get(sid))
        if show_param_health:
            ph_cell = _md_cell(_format_parameter_health(aud, include_convergence=True))
            lines.append(
                f"| `{_md_cell(sid)}` | {rel} | {_md_cell(adm)} | "
                f"{wape} ({looks}) | {_md_cell(piv_s)} | {_md_cell(scen_ok)} | {ph_cell} |"
            )
        else:
            lines.append(
                f"| `{_md_cell(sid)}` | {rel} | {_md_cell(adm)} | "
                f"{wape} ({looks}) | {_md_cell(piv_s)} | {_md_cell(scen_ok)} |"
            )
    return lines


def _render_critique_bullets(
    critiques: list[dict[str, Any]],
    *,
    badge: str,
    empty_message: str,
    open_heading: str = "### Open / Dissenting / Evidence-Limited Critiques",
    resolved_heading: str = "### Resolved Critiques",
) -> list[str]:
    open_crits = [
        c for c in critiques if str(c.get("status", "open")).lower() in _UNRESOLVED_CRITIQUE_STATUSES
    ]
    resolved_crits = [c for c in critiques if str(c.get("status", "")).lower() == "resolved"]
    lines: list[str] = []
    if open_crits:
        lines.append(open_heading)
        for cr in open_crits:
            link_tag = f" · `{cr['link_ref']}`" if cr.get("link_ref") else ""
            lines.append(
                f"- **{badge} [{str(cr.get('severity', '')).upper()} · {cr.get('status')}{link_tag}] `{cr['critique_id']}`** "
                f"(*{cr.get('author', 'critic')}*): {cr.get('summary', '')}"
            )
            if cr.get("evidence_basis"):
                lines.append(f"  - *Basis:* {cr['evidence_basis']}")
        lines.append("")
    if resolved_crits:
        lines.append(resolved_heading)
        for cr in resolved_crits:
            lines.append(
                f"- **{badge} [RESOLVED] `{cr['critique_id']}`** (*{cr.get('author', 'critic')}*): "
                f"{cr.get('summary', '')} → *Resolution:* {cr.get('resolution', '')}"
            )
        lines.append("")
    if not open_crits and not resolved_crits:
        lines += [f"- {empty_message}", ""]
    return lines


def _render_note_bullets(notes_list: list[dict[str, Any]]) -> list[str]:
    lines: list[str] = []
    for note in notes_list:
        badge = _author_badge(note)
        author = note.get("author") or "unspecified"
        when = f", {note['date']}" if note.get("date") else ""
        kind_tag = f"[{str(note['kind']).upper()}] " if note.get("kind") else ""
        text = note.get("text") or note.get("note") or note.get("summary") or ""
        lines.append(f"- **{badge} {kind_tag}`{note['note_id']}`** (*{author}{when}*): {text}")
        if note.get("why_it_matters"):
            lines.append(f"  - *Why it matters:* {note['why_it_matters']}")
        if note.get("suggested_action"):
            lines.append(f"  - *Suggested action:* {note['suggested_action']}")
    return lines


def _render_evidence_table(table: Any) -> list[str]:
    """Render an optional quantitative/summary table (list of row dicts or headers+rows)."""
    headers, rows = _normalize_evidence_table(table)
    if not headers or not rows:
        return []
    lines = [
        "| " + " | ".join(_md_cell(h) for h in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for r in rows:
        padded = list(r) + [""] * max(0, len(headers) - len(r))
        lines.append("| " + " | ".join(_md_cell(v) for v in padded[: len(headers)]) + " |")
    return lines


def _render_update_log(update_log: Any) -> list[str]:
    if not update_log:
        return []
    lines = ["## Pseudo-Bayesian Belief & Update Log", ""]
    if isinstance(update_log, list):
        for entry in update_log:
            if isinstance(entry, dict):
                when = entry.get("wave") or entry.get("date") or entry.get("stage") or "Update"
                prior = entry.get("prior")
                ev = entry.get("evidence") or entry.get("summary") or ""
                post = entry.get("posterior") or entry.get("credence") or ""
                bits = [f"**{when}:**"]
                if prior:
                    bits.append(f"Prior {prior}")
                if ev:
                    bits.append(f"Evidence: {ev}")
                if post:
                    bits.append(f"→ Updated credence: **{post}**")
                lines.append("- " + " · ".join(bits))
            else:
                lines.append(f"- {entry}")
    else:
        lines.append(f"- {update_log}")
    lines.append("")
    return lines


def _render_evidence_packet(
    claim_id: str,
    claim: dict[str, Any],
    ledger: dict[str, dict[str, dict[str, Any]]],
    studies_audit: dict[str, dict[str, Any]],
    rag_hits: list[dict[str, Any]] | None = None,
) -> str:
    facts = ledger.get("facts", {})
    studies = ledger.get("studies", {})
    critiques = _critiques_for_target(ledger, claim_id)
    open_crits = [
        c for c in critiques if str(c.get("status", "open")).lower() in _UNRESOLVED_CRITIQUE_STATUSES
    ]
    linked_notes = _notes_for_target(ledger, claim_id)

    sup_facts = [facts[f] for f in claim.get("supported_by_facts", []) if f in facts]
    con_facts = [facts[f] for f in claim.get("contradicted_by_facts", []) if f in facts]
    sup_studies = [s for s in claim.get("supported_by_studies", []) if s in studies]
    con_studies = [s for s in claim.get("contradicted_by_studies", []) if s in studies]
    quarantined_sup = [s for s in sup_studies if is_study_quarantined(studies_audit.get(s), studies.get(s))]
    quarantined_con = [s for s in con_studies if is_study_quarantined(studies_audit.get(s), studies.get(s))]
    all_quarantined_studies = sorted(set(quarantined_sup + quarantined_con))
    claim_quarantined = is_claim_quarantined(claim, studies_audit, studies)

    origin = ORIGIN_BADGES.get(str(claim.get("origin_tag", "")), f"[{claim.get('origin_tag', 'Model')}]")
    tier_lbl = TIER_LABELS.get(str(claim.get("tier", "")), str(claim.get("tier", "Unspecified")))
    credence = claim.get("credence_band")

    ev_support = (
        f"{_plural(len(sup_facts), 'primary/external fact')}, "
        f"{_plural(len(sup_studies), 'study', 'studies')}; tier = **{tier_lbl}**."
    )
    if credence:
        ev_support += f" Credence band: **{credence}**."
    if claim.get("range_summary"):
        ev_support += f" Key range: {claim['range_summary']}."

    contradictions_summary = (
        f"{_plural(len(con_facts), 'contradicting fact')}, "
        f"{_plural(len(con_studies), 'contradicting study', 'contradicting studies')}, "
        f"{_plural(len(open_crits), 'unresolved critique')}."
    )
    if claim.get("key_caveat"):
        contradictions_summary += f" Caveat: {claim['key_caveat']}"

    novelty_summary = f"{origin} {claim.get('how_achieved', '').strip()}".strip()
    if claim.get("pre_registered_expectation"):
        novelty_summary += f" Prior expectation: {claim['pre_registered_expectation']}."

    usefulness_summary = str(
        claim.get("why_it_matters")
        or claim.get("decision_usefulness")
        or "See synthesis brief for decision conditions."
    )

    meta_line = f"**Theme:** {claim.get('theme', 'General')} · **Origin:** {origin} · **Confidence Tier:** **{tier_lbl}**"
    if credence:
        meta_line += f" · **Credence Band:** **{credence}**"

    lines = [
        f"# Evidence Packet `{claim_id}` — {claim.get('title') or claim.get('theme', 'Claim')}",
        "",
        f"> **Full Claim:** {claim['claim']}",
        "",
        meta_line,
        "",
        "## Page-1 Evaluation Scorecard (4 Axes)",
        "",
        "| Axis | Assessment |",
        "| --- | --- |",
        f"| **1. Evidence Support** | {_md_cell(ev_support)} |",
        f"| **2. Contradictions & Caveats** | {_md_cell(contradictions_summary)} |",
        f"| **3. Novelty & How Achieved** | {_md_cell(novelty_summary)} |",
        f"| **4. Decision Usefulness** | {_md_cell(usefulness_summary)} |",
        "",
    ]

    flip_trigger = claim.get("reopen_or_flip_trigger") or claim.get("what_would_flip_it")
    if flip_trigger:
        lbl = (
            "What Evidence Would Reopen This Claim"
            if (claim.get("tier") == "retracted" or claim.get("superseded_by"))
            else "What Would Flip This Conclusion"
        )
        lines += [f"**{lbl}:** {flip_trigger}", ""]

    if claim.get("superseded_by") or claim.get("tier") == "retracted":
        reason = claim.get("retraction_or_supersession_reason") or claim.get("key_caveat") or "See critiques below."
        sup_by = f" (superseded by `{claim['superseded_by']}`)" if claim.get("superseded_by") else ""
        lines += [
            f"> **[REGRESSION GUARD — RETAINED FOR AUDIT]{sup_by}:** {reason}",
            "",
        ]
    elif claim_quarantined:
        q_list = ", ".join(f"`{s}`" for s in all_quarantined_studies)
        q_suffix = f" ({q_list})" if q_list else ""
        lines += [
            f"> **[{QUARANTINE_SECTION_TITLE}]:** This claim is held at `exploratory_withheld` "
            f"or rests solely on withheld/blocked modeling studies{q_suffix}. All numeric diagnostics "
            f"below are retained strictly for methodological diagnosis and must NOT be cited as settled policy estimates.",
            "",
        ]
    elif quarantined_sup:
        q_list = ", ".join(f"`{s}`" for s in quarantined_sup)
        lines += [
            f"> **[{QUARANTINE_SECTION_TITLE}]:** Linked modeling study(ies) {q_list} have "
            f"withheld/blocked admission status. Their modeled numeric diagnostics are quarantined "
            f"separately below and must NOT be mixed into settled policy estimates.",
            "",
        ]

    if claim.get("update_log"):
        lines += _render_update_log(claim["update_log"])

    deriv = claim.get("derivation_chain") or []
    if deriv:
        lines += ["## Logical Derivation Chain", ""]
        for i, step in enumerate(deriv, start=1):
            lines.append(f"{i}. {step}")
        lines.append("")

    if claim_quarantined:
        ev_tbl_lines = _render_evidence_table(claim.get("evidence_table"))
        if ev_tbl_lines:
            lines += [
                f"## {QUARANTINE_SECTION_TITLE} (Quantitative Table)",
                "",
                "*Diagnostic numbers below come from withheld/blocked validation and must NOT be cited for policy.*",
                "",
            ] + ev_tbl_lines + [""]
    else:
        settled_tbl, q_tbl = _split_evidence_table_by_quarantine(
            claim.get("evidence_table"),
            set(all_quarantined_studies),
        )
        ev_tbl_lines = _render_evidence_table(settled_tbl)
        if ev_tbl_lines:
            lines += ["## Key Quantitative Evidence Table", ""] + ev_tbl_lines + [""]
        q_tbl_lines = _render_evidence_table(q_tbl)
        explicit_q_tbl_lines = _render_evidence_table(claim.get("quarantined_evidence_table"))
        if q_tbl_lines or explicit_q_tbl_lines:
            lines += [
                f"### {QUARANTINE_SECTION_TITLE}",
                "",
                "*Modeled diagnostics from withheld/blocked studies are separated here and must NOT be cited for policy.*",
                "",
            ]
            if q_tbl_lines:
                lines += q_tbl_lines + [""]
            if explicit_q_tbl_lines:
                lines += explicit_q_tbl_lines + [""]

    lines += ["## Supporting Facts & Primary Anchors", ""]
    if sup_facts:
        for f in sup_facts:
            cite = f" *({f['citation']})*" if f.get("citation") else ""
            lines.append(f"- **`{f['id']}`:** {f['statement']}{cite}")
    else:
        lines.append("- *None directly linked; rests on modeling studies below.*")
    lines.append("")

    if con_facts:
        lines += ["## Contradicting Empirical Facts", ""]
        for f in con_facts:
            cite = f" *({f['citation']})*" if f.get("citation") else ""
            lines.append(f"- **`{f['id']}`:** {f['statement']}{cite}")
        lines.append("")

    if sup_studies or con_studies:
        all_study_rows = [(s, "Supports") for s in sup_studies] + [(s, "Contradicts") for s in con_studies]
        admitted_rows = [(s, rel) for s, rel in all_study_rows if not is_study_quarantined(studies_audit.get(s), studies.get(s))]
        quarantined_rows = [(s, rel) for s, rel in all_study_rows if is_study_quarantined(studies_audit.get(s), studies.get(s))]
        show_ph = any(_has_parameter_health(studies_audit.get(s)) for s, _ in all_study_rows)

        if admitted_rows:
            lines += ["## Linked Modeling Studies (Deterministic Audit Telemetry)", ""]
            lines += _render_study_telemetry_table(
                admitted_rows, studies_audit, show_param_health=show_ph, ledger_studies=studies
            )
            lines.append("")

        if quarantined_rows:
            q_hdr = (
                f"### {QUARANTINE_SECTION_TITLE} (Withheld / Blocked Studies)"
                if admitted_rows
                else f"## {QUARANTINE_SECTION_TITLE} (Withheld / Blocked Studies)"
            )
            lines += [
                q_hdr,
                "",
                "*Studies below have `exploratory_withheld` / `pivotal_blocked` admission status; their numeric outputs are quarantined for diagnostics only.*",
                "",
            ]
            lines += _render_study_telemetry_table(
                quarantined_rows, studies_audit, show_param_health=show_ph, ledger_studies=studies
            )
            lines.append("")

    human_crits = [c for c in critiques if classify_author_type(c) == "human"]
    ai_crits = [c for c in critiques if classify_author_type(c) != "human"]
    human_review_notes = [
        n
        for n in linked_notes
        if classify_author_type(n) == "human"
        and str(n.get("kind") or "").strip().lower() not in ("question", "follow_up", "followup", "data_need")
    ]
    human_review_note_ids = {id(n) for n in human_review_notes}

    if human_crits or human_review_notes:
        lines += ["## Human Expert Review", ""]
        if human_crits:
            lines += _render_critique_bullets(
                human_crits,
                badge=AUTHOR_TYPE_BADGES["human"],
                empty_message="No human critiques logged for this claim.",
                open_heading="### Open / Dissenting / Evidence-Limited Human Critiques",
                resolved_heading="### Resolved Human Critiques",
            )
        if human_review_notes:
            if human_crits:
                lines += ["### Human Review Notes", ""]
            lines += _render_note_bullets(human_review_notes)
            lines.append("")

    lines += ["## Automated & Multi-Model Critique Trail", ""]
    lines += _render_critique_bullets(
        ai_crits,
        badge=AUTHOR_TYPE_BADGES["ai_agent"],
        empty_message="No automated critiques logged yet for this claim.",
    )

    if rag_hits:
        lines += ["## Local Corpus Literature Hits (Hybrid RAG)", ""]
        for hit in rag_hits[:6]:
            snippet = " ".join(str(hit.get("text", "")).splitlines()).strip()[:280]
            score_bits = []
            if hit.get("rrf_score") is not None:
                score_bits.append(f"RRF={hit['rrf_score']}")
            if hit.get("dense_sim") is not None:
                score_bits.append(f"sim={hit['dense_sim']}")
            score_txt = f" ({', '.join(score_bits)})" if score_bits else ""
            lines.append(f'- **`{hit.get("doc_id")}`**{score_txt}: "{snippet}..."')
        lines.append("")

    remaining_notes = [n for n in linked_notes if id(n) not in human_review_note_ids]
    lines += ["## Open Questions & Follow-Up Notes", ""]
    if remaining_notes:
        lines += _render_note_bullets(remaining_notes)
    elif human_review_notes:
        lines.append("- *(Human review notes for this claim are shown under `Human Expert Review` above.)*")
    else:
        lines.append("- *(Add working-group questions, new field data, or rerun requests in `notes.yaml`.)*")
    lines.append("")
    return "\n".join(lines)


def _render_figure_block(fig_num: int, fig: dict[str, str]) -> list[str]:
    """Emit a single Markdown image paragraph so Word renders one crisp figure + caption."""
    caption = str(fig.get("caption") or fig["filename"]).strip()
    return [f"![Figure {fig_num}. {caption}](figures/{fig['filename']})", ""]


def _detect_undefined_acronyms(text: str, glossary: dict[str, Any], claim_ids: set[str]) -> list[str]:
    """Return all-caps 3–6 character acronyms used >=2 times that are absent from glossary."""
    defined = set()
    for k in glossary:
        for tok in _ACRONYM_RE.findall(str(k)):
            defined.add(tok)
        defined.add(str(k).strip().upper())
    counts = Counter(_ACRONYM_RE.findall(text))
    missing = []
    for acr, cnt in sorted(counts.items()):
        if cnt < 2:
            continue
        if acr in defined or acr in _IGNORE_ACRONYMS or acr in claim_ids:
            continue
        if acr.isdigit() or re.fullmatch(r"C\d+|F\d+|R\d+|CR\d+|H\d+", acr):
            continue
        missing.append(acr)
    return missing


def _render_master_brief(
    ledger: dict[str, dict[str, dict[str, Any]]],
    studies_audit: dict[str, dict[str, Any]],
    narrative: dict[str, Any],
    figures: list[dict[str, str]],
) -> str:
    """Render an executive-first Master Brief ordered by importance, with technical details in Appendices."""
    claims = ledger.get("claims", {})
    critiques = ledger.get("critiques", {})
    notes = ledger.get("notes", {})
    title = narrative.get("title", "Working Group Synthesis Readout")
    subtitle = narrative.get(
        "subtitle",
        "Synthesis Readout — Generated Reproducibly via Synthesis Exoskeleton",
    )

    lines = [f"# {title}", "", f"*{subtitle}*", ""]

    anchored_figs: dict[str, list[tuple[int, dict[str, str]]]] = defaultdict(list)
    unanchored_figs: list[tuple[int, dict[str, str]]] = []
    for idx, fig in enumerate(figures):
        anc = str(fig.get("anchor") or "").strip()
        if anc:
            anchored_figs[anc].append((idx, fig))
        else:
            unanchored_figs.append((idx, fig))
    emitted_fig_idxs: set[int] = set()
    fig_counter = 0

    def _emit_fig(idx: int, fig: dict[str, str]) -> None:
        nonlocal fig_counter
        fig_counter += 1
        lines.extend(_render_figure_block(fig_counter, fig))
        emitted_fig_idxs.add(idx)

    def _emit_anchor(key: str) -> None:
        for idx, fig in anchored_figs.get(key, []):
            _emit_fig(idx, fig)

    # 1. Executive Summary (Page 1 pyramid — clear prose first)
    if narrative.get("executive_summary"):
        lines += ["## Executive Summary", "", str(narrative["executive_summary"]).strip(), ""]
        _emit_anchor("after_executive_summary")

    # 1b. Optional Research Context & Core Questions That Prompted This Work
    if narrative.get("context_and_questions"):
        ctx_title = narrative.get(
            "context_and_questions_title",
            "Why We Did This Work: Literature Impasse & Core Questions",
        )
        lines += [f"## {ctx_title}", "", str(narrative["context_and_questions"]).strip(), ""]
        _emit_anchor("after_context_and_questions")

    # 2. Decision Action Playbook (Immediate "what to do" right up front)
    playbook = narrative.get("decision_playbook")
    if playbook:
        lines += ["## Decision Action Playbook", ""]
        if isinstance(playbook, str):
            lines += [playbook.strip(), ""]
        else:
            pb_tbl = _render_evidence_table(playbook)
            if pb_tbl:
                lines += pb_tbl + [""]
        _emit_anchor("after_playbook")

    # 2b. Optional Upfront "What Is Genuinely New From Our Work (Not Known Before)"
    new_disc = narrative.get("new_discoveries_created")
    if new_disc:
        nd_title = narrative.get(
            "new_discoveries_title",
            "What Is Genuinely New From Our Work (Not Known Before)",
        )
        lines += [f"## {nd_title}", ""]
        if isinstance(new_disc, str):
            lines += [new_disc.strip(), ""]
        else:
            nd_tbl = _render_evidence_table(new_disc)
            if nd_tbl:
                lines += nd_tbl + [""]
        pre_existing = narrative.get("pre_existing_confirmed")
        if pre_existing:
            lines += ["### Pre-Existing Knowledge Confirmed (Not Claimed as New)", ""]
            if isinstance(pre_existing, str):
                lines += [pre_existing.strip(), ""]
            elif isinstance(pre_existing, list):
                for item in pre_existing:
                    lines.append(f"- {item}")
                lines.append("")
        _emit_anchor("after_new_discoveries")

    # 2c. Optional Upfront "What Emerged Only by Looking Across Studies"
    cross_syn = narrative.get("cross_study_synthesis")
    if cross_syn:
        cs_title = narrative.get(
            "cross_study_synthesis_title",
            "What We Found Only by Looking Across Studies",
        )
        lines += [f"## {cs_title}", ""]
        if isinstance(cross_syn, str):
            lines += [cross_syn.strip(), ""]
        elif isinstance(cross_syn, list) and cross_syn and isinstance(cross_syn[0], dict):
            cs_tbl = _render_evidence_table(cross_syn)
            if cs_tbl:
                lines += cs_tbl + [""]
        elif isinstance(cross_syn, list):
            for item in cross_syn:
                lines.append(f"- {item}")
            lines.append("")
        _emit_anchor("after_cross_study_synthesis")

    # 3. What Changed Since Previous Version — And Why (For returning readers)
    changes_prev = narrative.get("changes_since_previous")
    if changes_prev:
        chg_title = narrative.get(
            "changes_since_previous_title",
            "What Changed Since the Previous Version — And Why",
        )
        lines += [f"## {chg_title}", ""]
        if isinstance(changes_prev, str):
            lines += [changes_prev.strip(), ""]
        else:
            chg_tbl = _render_evidence_table(changes_prev)
            if chg_tbl:
                lines += chg_tbl + [""]
        if narrative.get("unchanged_from_previous"):
            lines += ["### Preserved Unchanged From Previous Version", ""]
            unch = narrative["unchanged_from_previous"]
            if isinstance(unch, str):
                lines += [unch.strip(), ""]
            elif isinstance(unch, list):
                for item in unch:
                    lines.append(f"- {item}")
                lines.append("")
        _emit_anchor("after_changes_since_previous")

    # Optional brief reading guide (Epistemic layers & anti-failure-funnel separation)
    if narrative.get("confidence_guide"):
        lines += ["## How to Read Certainty (Separating Observed Facts from Model Inferences)", "", str(narrative["confidence_guide"]).strip(), ""]

    active_ids = sorted(
        cid
        for cid, c in claims.items()
        if c.get("tier") != "retracted" and not c.get("superseded_by")
    )
    studies_map_hdr = ledger.get("studies", {})
    settled_ids = [cid for cid in active_ids if not is_claim_quarantined(claims[cid], studies_audit, studies_map_hdr)]
    quarantined_ids = [cid for cid in active_ids if is_claim_quarantined(claims[cid], studies_audit, studies_map_hdr)]
    retired_ids = sorted(
        cid
        for cid, c in claims.items()
        if c.get("tier") == "retracted" or c.get("superseded_by")
    )

    if unanchored_figs:
        lines += ["## Key Synthesis Figures", ""]
        for idx, fig in unanchored_figs:
            _emit_fig(idx, fig)

    # 4. Main Findings Ordered by Decision Theme (Clear prose cards with Fact vs Inference separation)
    lines += [
        "## Key Findings by Decision Theme",
        "",
        "*Ordered by decision importance. Each finding explicitly separates directly verified facts or accounting from conditional model/policy inferences to prevent confidence from leaking across reasoning steps. Full derivations, quantitative tables, update logs, and literature hits live in each claim's standalone Evidence Packet (`evidence_packets/<ID>.md`).*",
        "",
    ]
    by_theme: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
    for cid in settled_ids:
        by_theme[str(claims[cid].get("theme", "General"))].append((cid, claims[cid]))

    for theme, group in by_theme.items():
        lines += [f"### {theme}", ""]
        _emit_anchor(f"theme:{theme}")
        for cid, c in group:
            badge = ORIGIN_BADGES.get(str(c.get("origin_tag", "")), "")
            tier = TIER_LABELS.get(str(c.get("tier", "")), str(c.get("tier", "")))
            cred_suffix = f" · Credence: {c['credence_band']}" if c.get("credence_band") else ""
            open_cr = [
                cr
                for cr in _critiques_for_target(ledger, cid)
                if str(cr.get("status", "open")).lower() in _UNRESOLVED_CRITIQUE_STATUSES
            ]
            q_linked = [
                s
                for s in (c.get("supported_by_studies") or [])
                if is_study_quarantined(studies_audit.get(s))
            ]
            lines.append(f"#### {cid} {badge} — {tier}{cred_suffix}")
            lines.append("")
            lines.append(f"{c['claim']}")
            lines.append("")
            if c.get("verified_observation") or c.get("conditional_inference"):
                if c.get("verified_observation"):
                    lines.append(f"- **Primary Data / Verified Anchor:** {c['verified_observation']}")
                if c.get("conditional_inference"):
                    lines.append(f"- **Model / Policy Inference & Limits:** {c['conditional_inference']}")
            else:
                basis_parts = []
                if c.get("range_summary"):
                    basis_parts.append(str(c["range_summary"]))
                if c.get("how_achieved"):
                    basis_parts.append(f"*(How achieved: {c['how_achieved']})*")
                if basis_parts:
                    lines.append(f"- **Key Numbers & Basis:** {' '.join(basis_parts)}")

            limit_parts = []
            if c.get("key_caveat") and not c.get("conditional_inference"):
                limit_parts.append(str(c["key_caveat"]))
            flip = c.get("reopen_or_flip_trigger") or c.get("what_would_flip_it")
            if flip:
                limit_parts.append(f"**What would flip this:** {flip}")
            if open_cr:
                cr_ids = ", ".join(f"{cr['critique_id']} ({cr.get('status')})" for cr in open_cr)
                limit_parts.append(f"**Open audits:** {cr_ids} (Appendix B).")
            if limit_parts:
                lines.append(f"- **Caveats & Flip Trigger:** {' '.join(limit_parts)}")

            if q_linked:
                q_sids = ", ".join(f"`{s}`" for s in q_linked)
                lines.append(
                    f"- **{QUARANTINE_SECTION_TITLE}:** Linked withheld/blocked study(ies) {q_sids} "
                    f"are excluded from headline policy magnitudes (see Evidence Packet)."
                )

            impact_txt = str(c.get("why_it_matters") or "See Evidence Packet.")
            lines.append(
                f"- **Why It Matters:** {impact_txt} "
                f"([Evidence Packet {cid}](evidence_packets/{cid}.md))"
            )
            lines.append("")
            _emit_anchor(f"claim:{cid}")
        _emit_anchor(f"after_theme:{theme}")

    _emit_anchor("after_claims")

    # 4b. Quarantined Diagnostics — Strictly separated from settled headline policy findings
    studies_map_ref = ledger.get("studies", {})
    listed_q_studies: set[str] = set()
    for cid in quarantined_ids:
        for s in claims[cid].get("supported_by_studies") or []:
            if is_study_quarantined(studies_audit.get(s), studies_map_ref.get(s)):
                listed_q_studies.add(str(s))
    unlisted_q_studies = sorted(
        sid
        for sid, aud in studies_audit.items()
        if (
            (is_study_quarantined(aud, studies_map_ref.get(sid)) and get_study_readmission(aud, studies_map_ref.get(sid)) is None)
            or (aud.get("run_all_policy_claims_withheld") is True and get_study_readmission(aud, studies_map_ref.get(sid)) is None)
        )
        and sid not in listed_q_studies
    )

    if quarantined_ids or unlisted_q_studies:
        lines += [
            f"## {QUARANTINE_SECTION_TITLE}",
            "",
            "> **Policy Quarantine Notice:** The claims and modeled diagnostics below are held at "
            "`exploratory_withheld` or rely solely on studies with withheld/blocked admission "
            "(`exploratory_withheld` / `pivotal_blocked`). They are retained strictly for technical "
            "diagnosis and must NOT be cited as settled policy estimates.",
            "",
        ]
        if quarantined_ids:
            lines += [
                "| ID | Tier | Linked Withheld / Blocked Studies | Quarantined Diagnostic Summary |",
                "| --- | --- | --- | --- |",
            ]
            for cid in quarantined_ids:
                c = claims[cid]
                tier = TIER_LABELS.get(str(c.get("tier", "")), str(c.get("tier", "")))
                q_sids = [
                    f"`{s}` ({studies_audit[s].get('study_admission', 'withheld')})"
                    for s in (c.get("supported_by_studies") or [])
                    if is_study_quarantined(studies_audit.get(s), studies_map_ref.get(s))
                ]
                q_str = ", ".join(q_sids) if q_sids else "Tier withheld"
                summary_txt = _md_cell(c.get("headline") or _brief_sentence(c["claim"], 150))
                lines.append(
                    f"| [{cid}](evidence_packets/{cid}.md) | **{tier}** | {_md_cell(q_str)} | {summary_txt} |"
                )
            lines.append("")
        if unlisted_q_studies:
            lines += [
                "### Quarantined / Excluded Studies (Not Backed by Settled Claims)",
                "",
                "| Study ID | Admission | Run Claim-Review Status |",
                "| --- | --- | --- |",
            ]
            for sid in unlisted_q_studies:
                aud = studies_audit.get(sid) or {}
                adm = _format_admission_cell(aud, studies_map_ref.get(sid))
                run_adm = aud.get("run_study_admission") or "n/a"
                run_open = aud.get("run_open_findings_count")
                run_note = f"{run_adm}" + (f" ({run_open} open)" if run_open is not None else "")
                lines.append(f"| `{_md_cell(sid)}` | {_md_cell(adm)} | {_md_cell(run_note)} |")
            lines.append("")

    # 5. Do-Not-Regress Log (Important negative guardrails stay in main body!)
    if retired_ids:
        lines += [
            "## Overturned & Retracted Claims (Do-Not-Regress Log)",
            "",
            "*Retained permanently so future waves never re-introduce overturned conclusions — while documenting explicit reopen triggers if new primary data changes our credence.*",
            "",
            "| ID | Prior Claim | Why Overturned | What Would Reopen It |",
            "| --- | --- | --- | --- |",
        ]
        for cid in retired_ids:
            c = claims[cid]
            st = f"Superseded by {c['superseded_by']}" if c.get("superseded_by") else "Retracted"
            cred = f" ({c['credence_band']})" if c.get("credence_band") else ""
            why_bad = _md_cell(
                f"**{st}{cred}:** "
                + str(c.get("retraction_or_supersession_reason") or c.get("key_caveat") or "See packet")
            )
            reopen = _md_cell(
                c.get("reopen_or_flip_trigger")
                or c.get("what_would_flip_it")
                or "New primary empirical data refuting the overturn basis."
            )
            lines.append(
                f"| [{cid}](evidence_packets/{cid}.md) | {_md_cell(c['claim'])} | {why_bad} | {reopen} |"
            )
        lines.append("")

    # 6. Pending Waves & Top Working-Group Decisions
    if narrative.get("roadmap_and_questions"):
        lines += [
            "## What Happens Next: Pending Studies & Key Decisions",
            "",
            str(narrative["roadmap_and_questions"]).strip(),
            "",
        ]

    # === TECHNICAL APPENDICES (Cleanly separated for deep verification) ===

    # Appendix A: Complete Claim-by-Claim Matrix (What Is New vs. Pre-Existing)
    lines += [
        "## Appendix A. Complete Claim Index — What Is New vs. Pre-Existing",
        "",
        "| ID | Origin & Confidence | Headline Finding | Why It Matters |",
        "| --- | --- | --- | --- |",
    ]
    for cid in settled_ids:
        c = claims[cid]
        badge = ORIGIN_BADGES.get(str(c.get("origin_tag", "")), str(c.get("origin_tag", "")))
        tier = TIER_LABELS.get(str(c.get("tier", "")), str(c.get("tier", "")))
        origin_tier = f"{_md_cell(badge)} **{tier}**"
        headline = _md_cell(c.get("headline") or _brief_sentence(c["claim"], 150))
        why = _md_cell(c.get("why_short") or _brief_sentence(c.get("why_it_matters", "See Evidence Packet"), 145))
        lines.append(
            f"| [{cid}](evidence_packets/{cid}.md) | {origin_tier} | {headline} | {why} |"
        )
    lines.append("")

    if quarantined_ids:
        lines += [
            f"### {QUARANTINE_SECTION_TITLE} (Withheld Claims)",
            "",
            "| ID | Origin & Status | Diagnostic Summary (Do Not Cite for Policy) | Why Quarantined |",
            "| --- | --- | --- | --- |",
        ]
        for cid in quarantined_ids:
            c = claims[cid]
            badge = ORIGIN_BADGES.get(str(c.get("origin_tag", "")), str(c.get("origin_tag", "")))
            tier = TIER_LABELS.get(str(c.get("tier", "")), str(c.get("tier", "")))
            origin_tier = f"{_md_cell(badge)} **{tier}** [QUARANTINED]"
            headline = _md_cell(c.get("headline") or _brief_sentence(c["claim"], 150))
            why = _md_cell(c.get("key_caveat") or "Withheld / blocked validation — diagnostic only.")
            lines.append(
                f"| [{cid}](evidence_packets/{cid}.md) | {origin_tier} | {headline} | {why} |"
            )
        lines.append("")

    pre_existing = narrative.get("pre_existing_confirmed")
    if pre_existing and not narrative.get("new_discoveries_created"):
        lines += ["### Pre-Existing Knowledge Confirmed (Not Claimed as New)", ""]
        if isinstance(pre_existing, str):
            lines += [pre_existing.strip(), ""]
        elif isinstance(pre_existing, list):
            for item in pre_existing:
                lines.append(f"- {item}")
            lines.append("")
    _emit_anchor("appendix_a")

    # Appendix B: Open Critiques, Logical-Link Findings & Priority Research Gaps
    open_all = [
        cr
        for cr in critiques.values()
        if str(cr.get("status", "open")).lower() in _UNRESOLVED_CRITIQUE_STATUSES
    ]
    gap_notes = [
        n
        for n in notes.values()
        if str(n.get("kind", "")).lower() in ("gap", "question", "untested_mechanism", "data_need")
    ]
    if open_all or gap_notes:
        prov = summarize_review_provenance(ledger)
        lines += [
            "## Appendix B. Open Critiques, Logical-Link Audits & Research Gaps",
            "",
            f"*Review provenance: {_plural(prov['human_critiques'], 'human critique')}, "
            f"{_plural(prov['ai_critiques'], 'AI-agent critique')}; "
            f"{_plural(prov['human_notes'], 'human note')}, {_plural(prov['ai_notes'], 'AI-agent note')}.*",
            "",
        ]
        if open_all:
            lines += [
                "### Open Critiques & Unresolved Dissents",
                "",
                "| ID, Source & Status | Targets | Severity | Finding |",
                "| --- | --- | --- | --- |",
            ]
            for cr in sorted(open_all, key=lambda x: str(x.get("critique_id", ""))):
                tgs = ", ".join(cr.get("targets", [])) or "general"
                if cr.get("link_ref"):
                    tgs += f" ({cr['link_ref']})"
                id_st = f"{_author_badge(cr)} {cr['critique_id']} ({cr.get('status', 'open')})"
                lines.append(
                    f"| {_md_cell(id_st)} | {_md_cell(tgs)} | "
                    f"{_md_cell(cr.get('severity', ''))} | {_md_cell(cr.get('summary', ''))} |"
                )
            lines.append("")
        if gap_notes:
            lines += [
                "### Priority Gaps & Open Questions",
                "",
                "| Source, Type & Targets | Question / Blind Spot | Suggested Action |",
                "| --- | --- | --- |",
            ]
            for g in sorted(gap_notes, key=lambda x: str(x.get("note_id", ""))):
                kind = str(g.get("kind", "question")).replace("_", " ").title()
                tgs = ", ".join(g.get("targets", [])) or "general"
                qtxt = g.get("text") or g.get("question") or ""
                act = g.get("suggested_action") or g.get("why_it_matters") or ""
                lines.append(
                    f"| **{_author_badge(g)} {_md_cell(kind)}** ({_md_cell(tgs)}) | {_md_cell(qtxt)} | {_md_cell(act)} |"
                )
            lines.append("")

    # Appendix C: Deterministic Study Validation Scorecard (+ scorecard figure if anchored here)
    if studies_audit:
        show_ph_app = any(_has_parameter_health(studies_audit[sid]) for sid in studies_audit)
        lines += [
            "## Appendix C. Technical Study Validation & Reproducibility Scorecard",
            "",
        ]
        _emit_anchor("appendix_scorecard")
        if show_ph_app:
            lines += [
                "| Study (Wave) | Admission | Verify / CSV | ESS / R-hat | Holdout WAPE (Looks) | Open Pivotal | Parameter & Physics Health |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
        else:
            lines += [
                "| Study (Wave) | Admission | Verify / CSV | ESS / R-hat | Holdout WAPE (Looks) | Open Pivotal |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
        for sid in sorted(studies_audit):
            a = studies_audit[sid]
            ph = a.get("parameter_health") if isinstance(a.get("parameter_health"), dict) else {}
            wave = f" ({a['wave']})" if a.get("wave") else ""
            ess_val = _safe_finite_float(a.get("posterior_ess"))
            if ess_val is None:
                ess_val = _safe_finite_float(ph.get("ess_min"))
            rhat_val = _safe_finite_float(a.get("posterior_rhat"))
            if rhat_val is None:
                rhat_val = _safe_finite_float(ph.get("rhat_max"))
            ess = f"{ess_val:.0f}" if ess_val is not None else "n/a"
            rhat = f"{rhat_val:.3f}" if rhat_val is not None else "n/a"
            wape_f = _safe_finite_float(a.get("holdout_wape"))
            wape = f"{wape_f * 100:.1f}%" if wape_f is not None else "n/a"
            looks = "n/a" if a.get("holdout_looks") is None else a["holdout_looks"]
            v_raw = a.get("verify_ok")
            v_ok = "Pass" if v_raw is True else ("n/a" if v_raw is None else str(v_raw))
            c_ok = "Clean" if (a.get("scenarios") or {}).get("clean") else "Check"
            piv_s = _format_open_pivotal_cell(a)
            adm = _format_admission_cell(a, studies_map_ref.get(sid))
            if show_ph_app:
                ph_cell = _md_cell(_format_parameter_health(a, include_convergence=False))
                lines.append(
                    f"| `{_md_cell(sid)}`{wave} | {_md_cell(adm)} | "
                    f"{v_ok} / {c_ok} | {ess} / {rhat} | {wape} ({looks}) | {_md_cell(piv_s)} | {ph_cell} |"
                )
            else:
                lines.append(
                    f"| `{_md_cell(sid)}`{wave} | {_md_cell(adm)} | "
                    f"{v_ok} / {c_ok} | {ess} / {rhat} | {wape} ({looks}) | {_md_cell(piv_s)} |"
                )
        lines.append("")

    # Emit any remaining unplaced figures cleanly before Glossary
    leftover_figs = [(idx, fig) for idx, fig in enumerate(figures) if idx not in emitted_fig_idxs]
    if leftover_figs:
        lines += ["## Additional Synthesis Figures", ""]
        for idx, fig in leftover_figs:
            _emit_fig(idx, fig)

    # Appendix D: Glossary & Acronym Key
    glossary = narrative.get("glossary") or {}
    if glossary:
        lines += [
            "## Appendix D. Glossary & Acronym Key",
            "",
            "| Term | Plain-English Meaning |",
            "| --- | --- |",
        ]
        for term, meaning in glossary.items():
            lines.append(f"| **{_md_cell(term)}** | {_md_cell(meaning)} |")
        lines.append("")

    # Appendix E: References & Auditable Sources (studies + primary fact citations)
    studies_map = ledger.get("studies", {})
    facts_map = ledger.get("facts", {})
    if studies_map or facts_map:
        lines += ["## Appendix E. References & Auditable Sources", ""]
        if studies_map:
            lines += [
                "### Computational & Analytical Studies Cited",
                "",
                "| Ref | Study ID | Wave / Engine | Setting | Status |",
                "| --- | --- | --- | --- | --- |",
            ]
            for s_idx, sid in enumerate(sorted(studies_map), start=1):
                st = studies_map[sid]
                wave_eng = str(st.get("wave", ""))
                if st.get("engine_version"):
                    wave_eng = f"{wave_eng} ({st['engine_version']})".strip()
                lines.append(
                    f"| **[S{s_idx}]** | `{_md_cell(sid)}` | {_md_cell(wave_eng or 'n/a')} | "
                    f"{_md_cell(st.get('setting', 'n/a'))} | {_md_cell(st.get('status', 'active'))} |"
                )
            lines.append("")
        fact_refs: list[tuple[str, str]] = []
        for fid in sorted(facts_map):
            fobj = facts_map[fid]
            cit = str(fobj.get("citation") or "").strip()
            url = str(fobj.get("url") or fobj.get("doi") or "").strip()
            if cit or url:
                entry = cit
                if url and url not in cit:
                    link = f"https://doi.org/{url}" if (not url.startswith("http") and url.startswith("10.")) else url
                    entry = f"{cit} ([Source]({link}))" if cit else f"[Source]({link})"
                fact_refs.append((fid, entry))
        if fact_refs:
            lines += [
                "### Primary Data, Trials & Literature Citations (from `facts.yaml`)",
                "",
                "| Fact ID | Primary Source & Identifier |",
                "| --- | --- |",
            ]
            for fid, entry in fact_refs:
                lines.append(f"| `{_md_cell(fid)}` | {_md_cell(entry)} |")
            lines.append("")

    return "\n".join(lines).strip() + "\n"


_IR_BLOCK_RE = re.compile(
    r"(<!--\s*EXO:BEGIN\s+([a-zA-Z0-9_]+)\s*-->)(.*?)(<!--\s*EXO:END\s+\2\s*-->)",
    re.DOTALL,
)


def _render_ir_studies_table(
    ledger: dict[str, Any],
    studies_audit: dict[str, dict[str, Any]],
) -> str:
    ledger_studies = ledger.get("studies") or {}
    all_sids = sorted(set(studies_audit.keys()) | set(ledger_studies.keys()))
    if not all_sids:
        return "*(No studies registered.)*"
    lines = [
        "| Study (Wave) | Admission | Verify / CSV | ESS / R-hat | Holdout WAPE (Looks) | Open Pivotal | Parameter & Physics Health |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for sid in all_sids:
        a = studies_audit.get(sid) or {}
        st = ledger_studies.get(sid) or {}
        ph = a.get("parameter_health") if isinstance(a.get("parameter_health"), dict) else {}
        wave_val = a.get("wave") or st.get("wave")
        wave = f" ({wave_val})" if wave_val else ""
        ess_val = _safe_finite_float(a.get("posterior_ess"))
        if ess_val is None:
            ess_val = _safe_finite_float(ph.get("ess_min"))
        rhat_val = _safe_finite_float(a.get("posterior_rhat"))
        if rhat_val is None:
            rhat_val = _safe_finite_float(ph.get("rhat_max"))
        ess = f"{ess_val:.0f}" if ess_val is not None else "n/a"
        rhat = f"{rhat_val:.3f}" if rhat_val is not None else "n/a"
        wape_f = _safe_finite_float(a.get("holdout_wape"))
        wape = f"{wape_f * 100:.1f}%" if wape_f is not None else "n/a"
        looks = "n/a" if a.get("holdout_looks") is None else a["holdout_looks"]
        v_raw = a.get("verify_ok")
        v_ok = "Pass" if v_raw is True else ("n/a" if v_raw is None else str(v_raw))
        scen_clean = (a.get("scenarios") or {}).get("clean")
        c_ok = "Clean" if scen_clean is True else ("n/a" if scen_clean is None else "Check")
        piv_s = _format_open_pivotal_cell(a)
        adm = _format_admission_cell(a, st)
        ph_cell = _md_cell(_format_parameter_health(a, include_convergence=False))
        lines.append(
            f"| `{_md_cell(sid)}`{wave} | {_md_cell(adm)} | {v_ok} / {c_ok} | "
            f"{ess} / {rhat} | {wape} ({looks}) | {_md_cell(piv_s)} | {ph_cell} |"
        )
    return "\n".join(lines)


def _render_ir_claims_table(
    ledger: dict[str, Any],
    studies_audit: dict[str, dict[str, Any]],
) -> str:
    claims = ledger.get("claims") or {}
    active_ids = sorted(
        cid
        for cid, c in claims.items()
        if c.get("tier") != "retracted" and not c.get("superseded_by")
    )
    if not active_ids:
        return "*(No active claims in ledger.)*"

    ir_studies_map = ledger.get("studies") or {}
    settled_ids = [cid for cid in active_ids if not is_claim_quarantined(claims[cid], studies_audit, ir_studies_map)]
    quarantined_ids = [cid for cid in active_ids if is_claim_quarantined(claims[cid], studies_audit, ir_studies_map)]

    def _row(cid: str) -> str:
        c = claims[cid]
        theme = _md_cell(c.get("theme") or "General")
        badge = _md_cell(ORIGIN_BADGES.get(str(c.get("origin_tag", "")), str(c.get("origin_tag") or "")))
        tier = TIER_LABELS.get(str(c.get("tier", "")), str(c.get("tier") or ""))
        headline = _md_cell(c.get("headline") or _brief_sentence(c.get("claim", ""), 150))
        pkt = f"[{cid}.md](evidence_packets/{cid}.md)"
        return f"| `{_md_cell(cid)}` | {theme} | {badge} | **{tier}** | {headline} | {pkt} |"

    lines: list[str] = []
    if settled_ids:
        lines += [
            "| ID | Theme | Origin | Tier | Headline | Packet |",
            "| --- | --- | --- | --- | --- | --- |",
        ] + [_row(cid) for cid in settled_ids]

    if quarantined_ids:
        if lines:
            lines.append("")
        lines += [
            f"### {QUARANTINE_SECTION_TITLE}",
            "",
            "| ID | Theme | Origin | Tier | Headline | Packet |",
            "| --- | --- | --- | --- | --- | --- |",
        ] + [_row(cid) for cid in quarantined_ids]

    return "\n".join(lines)


def _render_ir_critiques_summary(ledger: dict[str, Any]) -> str:
    critiques = ledger.get("critiques") or {}
    prov = summarize_review_provenance(ledger)
    lines = [
        f"*Review provenance: {_plural(prov['human_critiques'], 'human critique')}, "
        f"{_plural(prov['ai_critiques'], 'AI-agent critique')}; "
        f"{_plural(prov['human_notes'], 'human note')}, {_plural(prov['ai_notes'], 'AI-agent note')}.*",
        "",
    ]
    open_all = [
        cr
        for cr in critiques.values()
        if str(cr.get("status", "open")).lower() in _UNRESOLVED_CRITIQUE_STATUSES
    ]
    if open_all:
        lines += [
            "| ID, Source & Status | Targets | Severity | Finding |",
            "| --- | --- | --- | --- |",
        ]
        for cr in sorted(open_all, key=lambda x: str(x.get("critique_id", ""))):
            tgs = ", ".join(cr.get("targets") or []) or "general"
            if cr.get("link_ref"):
                tgs += f" ({cr['link_ref']})"
            id_st = f"{_author_badge(cr)} {cr['critique_id']} ({cr.get('status', 'open')})"
            lines.append(
                f"| {_md_cell(id_st)} | {_md_cell(tgs)} | "
                f"{_md_cell(cr.get('severity', ''))} | {_md_cell(cr.get('summary', ''))} |"
            )
    else:
        lines.append("- *No unresolved critiques logged.*")
    return "\n".join(lines)


def compile_ir_blocks(
    md_text: str,
    ledger: dict[str, Any],
    studies_audit: dict[str, dict[str, Any]] | None = None,
) -> str:
    """Compile optional `<!-- EXO:BEGIN <block> --> ... <!-- EXO:END <block> -->` IR blocks.

    Supports `studies_table`, `claims_table`, and `critiques_summary`. Leaves all prose outside
    known markers untouched, and returns `md_text` byte-identical when no markers are present.
    """
    if not md_text or "EXO:BEGIN" not in md_text:
        return md_text
    aud = studies_audit or {}

    def _replace(match: re.Match[str]) -> str:
        open_tag, block_name, _inner, close_tag = match.groups()
        if block_name == "studies_table":
            body = _render_ir_studies_table(ledger, aud)
        elif block_name == "claims_table":
            body = _render_ir_claims_table(ledger, aud)
        elif block_name == "critiques_summary":
            body = _render_ir_critiques_summary(ledger)
        else:
            return match.group(0)
        return f"{open_tag}\n{body}\n{close_tag}"

    return _IR_BLOCK_RE.sub(_replace, md_text)


def _split_md_table_row(line: str) -> list[str]:
    """Split a GFM pipe table row while respecting escaped `\\|` inside cells."""
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|") and not s.endswith(r"\|"):
        s = s[:-1]
    cells: list[str] = []
    buf: list[str] = []
    i = 0
    while i < len(s):
        if s[i] == "\\" and i + 1 < len(s) and s[i + 1] == "|":
            buf.append("|")
            i += 2
        elif s[i] == "|":
            cells.append("".join(buf).strip())
            buf = []
            i += 1
        else:
            buf.append(s[i])
            i += 1
    cells.append("".join(buf).strip())
    return cells


def _strip_md_links_and_markup(text: str) -> str:
    """Convert `[label](href)` to `label` and strip basic markup for length estimation."""
    no_br = re.sub(r"<br\s*/?>", " ", text, flags=re.IGNORECASE)
    no_links = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", no_br)
    return re.sub(r"[`*]", "", no_links)


def _compute_proportional_col_widths(rows: list[list[str]], total_inches: float = 7.1) -> list[float]:
    """Weight table column widths by 85th-percentile visible text length so narrow IDs don't steal space."""
    ncols = max(len(r) for r in rows)
    weights: list[float] = []
    for c in range(ncols):
        lens = sorted(len(_strip_md_links_and_markup(r[c])) if c < len(r) else 0 for r in rows)
        p85 = lens[min(len(lens) - 1, int(0.85 * len(lens)))]
        # Gentle sublinear scaling prevents tiny columns from collapsing and huge ones from starving peers
        w = max(6.0, float(p85) ** 0.72)
        weights.append(w)

    min_w = min(0.55, total_inches / max(1, ncols) * 0.6)
    raw = [total_inches * (w / sum(weights)) for w in weights]
    clamped = [max(min_w, x) for x in raw]
    scale = total_inches / sum(clamped)
    return [x * scale for x in clamped]


def _compile_docx_styled_python_docx(md_path: Path, docx_path: Path) -> Path:
    """Render Markdown + embedded PNGs into a publication-grade styled Word `.docx`."""
    from docx import Document
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement, parse_xml
    from docx.oxml.ns import nsdecls, qn
    from docx.shared import Inches, Pt, RGBColor

    navy = RGBColor(0x16, 0x32, 0x5C)
    slate = RGBColor(0x2F, 0x45, 0x63)
    muted = RGBColor(0x55, 0x62, 0x70)
    dark = RGBColor(0x1F, 0x29, 0x33)
    link_blue = RGBColor(0x1A, 0x56, 0x99)

    def _shade_cell(cell, fill_hex: str) -> None:
        cell._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>'))

    def _set_cell_margins(cell, top: int = 38, bottom: int = 38, left: int = 75, right: int = 75) -> None:
        tc_mar = OxmlElement("w:tcMar")
        for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
            node = OxmlElement(f"w:{side}")
            node.set(qn("w:w"), str(val))
            node.set(qn("w:type"), "dxa")
            tc_mar.append(node)
        cell._tc.get_or_add_tcPr().append(tc_mar)

    def _set_table_borders(tbl) -> None:
        tblPr = tbl._tbl.tblPr
        borders = parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            '  <w:top w:val="single" w:sz="6" w:space="0" w:color="16325C"/>'
            '  <w:bottom w:val="single" w:sz="6" w:space="0" w:color="16325C"/>'
            '  <w:insideH w:val="single" w:sz="4" w:space="0" w:color="D0D7DE"/>'
            '  <w:insideV w:val="single" w:sz="4" w:space="0" w:color="E5E9F0"/>'
            '  <w:left w:val="none"/><w:right w:val="none"/>'
            "</w:tblBorders>"
        )
        tblPr.append(borders)

    def _add_page_number_footer(sec) -> None:
        footer = sec.footer
        p = footer.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        for text, fld in (("Page ", None), (None, "PAGE"), (" of ", None), (None, "NUMPAGES")):
            r = p.add_run(text or "")
            r.font.name, r.font.size, r.font.color.rgb = "Calibri", Pt(8.5), muted
            if fld:
                fld_begin = OxmlElement("w:fldChar")
                fld_begin.set(qn("w:fldCharType"), "begin")
                instr = OxmlElement("w:instrText")
                instr.set(qn("xml:space"), "preserve")
                instr.text = f" {fld} "
                fld_end = OxmlElement("w:fldChar")
                fld_end.set(qn("w:fldCharType"), "end")
                r._r.append(fld_begin)
                r._r.append(instr)
                r._r.append(fld_end)

    def _add_hyperlink(p, label: str, url: str, base_pt: float) -> None:
        r_id = p.part.relate_to(
            url,
            "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink",
            is_external=True,
        )
        hl = OxmlElement("w:hyperlink")
        hl.set(qn("r:id"), r_id)
        run_el = OxmlElement("w:r")
        rPr = OxmlElement("w:rPr")
        rFonts = OxmlElement("w:rFonts")
        rFonts.set(qn("w:ascii"), "Calibri")
        rFonts.set(qn("w:hAnsi"), "Calibri")
        rPr.append(rFonts)
        sz = OxmlElement("w:sz")
        sz.set(qn("w:val"), str(int(round(base_pt * 2))))
        rPr.append(sz)
        col = OxmlElement("w:color")
        col.set(qn("w:val"), "1A5699")
        rPr.append(col)
        u = OxmlElement("w:u")
        u.set(qn("w:val"), "single")
        rPr.append(u)
        run_el.append(rPr)
        t = OxmlElement("w:t")
        t.set(qn("xml:space"), "preserve")
        t.text = label
        run_el.append(t)
        hl.append(run_el)
        p._p.append(hl)

    _MD_LINK_RE = re.compile(r"\[([^\]\n]{1,300})\]\(([^)\s]+)\)")
    _BR_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)

    def _split_br_outside_code(text: str) -> list[str]:
        """Split on `<br>` / `<br/>` tags ONLY outside backtick inline code spans."""
        parts: list[str] = []
        buf: list[str] = []
        pos = 0
        n = len(text)
        while pos < n:
            if text[pos] == "`":
                end_code = text.find("`", pos + 1)
                if end_code != -1:
                    buf.append(text[pos : end_code + 1])
                    pos = end_code + 1
                    continue
            if text[pos] == "<":
                m_br = _BR_RE.match(text, pos)
                if m_br:
                    parts.append("".join(buf))
                    buf.clear()
                    pos = m_br.end()
                    continue
            buf.append(text[pos])
            pos += 1
        parts.append("".join(buf))
        return parts

    # Tokenize inline code (`...`) FIRST so `*` inside `2*` or `model/*.py` never breaks italics.
    def _find_closing_marker(s: str, start: int, marker: str) -> int:
        """Find closing `marker` (`**` or `*`) outside backtick code spans, handling nested `***`."""
        pos = start
        n = len(s)
        while pos < n:
            if s[pos] == "`":
                end_code = s.find("`", pos + 1)
                if end_code == -1:
                    return -1
                pos = end_code + 1
                continue
            if s[pos] == "*":
                run_end = pos
                while run_end < n and s[run_end] == "*":
                    run_end += 1
                run_len = run_end - pos
                if marker == "**":
                    if run_len == 2:
                        return pos
                    if run_len >= 3:
                        # Leave leading `*` inside so `**bold *ital***` closes inner `*` first!
                        return run_end - 2
                else:
                    if run_len == 1 and pos > start and not s[pos - 1].isspace():
                        return pos
                    if run_len >= 3 and pos > start and not s[pos - 1].isspace():
                        # Leave leading `**` inside so `*ital **bold***` closes inner `**` first!
                        return run_end - 1
                pos = run_end
                continue
            pos += 1
        return -1

    def _emit_text_run(
        p,
        txt: str,
        base_pt: float,
        color,
        *,
        bold: bool,
        italic: bool,
        is_code: bool = False,
    ) -> None:
        if not txt:
            return
        r = p.add_run(txt)
        r.bold = bold
        r.italic = italic
        if is_code:
            r.font.name = "Menlo"
            r.font.size = Pt(max(7.8, base_pt - 0.9))
            r.font.color.rgb = slate if color == dark else color
        else:
            r.font.name = "Calibri"
            r.font.size = Pt(base_pt)
            r.font.color.rgb = color

    def _add_inline_segment(
        p,
        seg: str,
        base_pt: float,
        color,
        *,
        bold: bool,
        italic: bool,
    ) -> None:
        pos = 0
        n = len(seg)
        buf: list[str] = []

        def _flush() -> None:
            if buf:
                _emit_text_run(p, "".join(buf), base_pt, color, bold=bold, italic=italic)
                buf.clear()

        while pos < n:
            ch = seg[pos]
            # 1. Inline code (`...`) takes highest precedence
            if ch == "`":
                end_code = seg.find("`", pos + 1)
                if end_code != -1:
                    _flush()
                    _emit_text_run(
                        p,
                        seg[pos + 1 : end_code],
                        base_pt,
                        color,
                        bold=bold,
                        italic=italic,
                        is_code=True,
                    )
                    pos = end_code + 1
                    continue
            # 2. Markdown link [label](url) (bounded, zero-slice match)
            if ch == "[":
                m_lnk = _MD_LINK_RE.match(seg, pos)
                if m_lnk:
                    _flush()
                    lbl, href = m_lnk.group(1), m_lnk.group(2).strip()
                    if href.startswith(("http://", "https://")):
                        _add_hyperlink(p, lbl, href, base_pt)
                    else:
                        _emit_text_run(p, lbl, base_pt, link_blue, bold=True, italic=italic)
                    pos = m_lnk.end()
                    continue
            # 3. Bold (**...**) — supports nested *italic* and `code` inside
            if seg[pos : pos + 2] == "**":
                end_b = _find_closing_marker(seg, pos + 2, "**")
                if end_b != -1 and end_b > pos + 2:
                    _flush()
                    _add_inline_segment(
                        p, seg[pos + 2 : end_b], base_pt, color, bold=True, italic=italic
                    )
                    pos = end_b + 2
                    continue
            # 4. Italic (*...*) — skips `*` inside `code` spans and supports nested **bold**
            if ch == "*" and seg[pos : pos + 2] != "**":
                # Avoid treating arithmetic like "2* " or " * " as italic opener when preceded by alnum
                prev_alnum = pos > 0 and seg[pos - 1].isalnum()
                next_space = pos + 1 >= n or seg[pos + 1].isspace()
                if not prev_alnum and not next_space:
                    end_i = _find_closing_marker(seg, pos + 1, "*")
                    if end_i != -1 and end_i > pos + 1 and not seg[end_i - 1].isspace():
                        _flush()
                        _add_inline_segment(
                            p, seg[pos + 1 : end_i], base_pt, color, bold=bold, italic=True
                        )
                        pos = end_i + 1
                        continue
            buf.append(ch)
            pos += 1
        _flush()

    def _add_runs(
        p,
        text: str,
        base_pt: float = 9.8,
        color=dark,
        bold_default: bool = False,
        italic_default: bool = False,
    ) -> None:
        segments = _split_br_outside_code(text)
        for seg_idx, seg in enumerate(segments):
            if seg_idx > 0:
                p.add_run().add_break()
            _add_inline_segment(p, seg, base_pt, color, bold=bold_default, italic=italic_default)

    def _para(doc, sb: float, sa: float, *, style: str | None = None, align=None, line_sp: float = 1.12):
        p = doc.add_paragraph(style=style) if style else doc.add_paragraph()
        p.paragraph_format.space_before = Pt(sb)
        p.paragraph_format.space_after = Pt(sa)
        p.paragraph_format.line_spacing = line_sp
        if align is not None:
            p.alignment = align
        return p

    def _add_table(doc, t_lines: list[str], usable_w: float = 7.1) -> None:
        rows: list[list[str]] = []
        for ln in t_lines:
            if ln.strip().startswith("|"):
                cells = _split_md_table_row(ln)
                if not all(re.fullmatch(r":?-+:?", c.replace(" ", "")) for c in cells if c):
                    rows.append(cells)
        if not rows:
            return
        ncols = max(len(r) for r in rows)
        col_widths = _compute_proportional_col_widths(rows, total_inches=usable_w)
        font_pt = 8.2 if ncols >= 4 else 8.6

        tbl = doc.add_table(rows=len(rows), cols=ncols)
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        tbl.autofit = False
        _set_table_borders(tbl)

        # Explicitly pin table width + fixed layout + tblGrid so Word honors our proportional widths
        tblPr = tbl._tbl.tblPr
        tblW = OxmlElement("w:tblW")
        tblW.set(qn("w:w"), str(int(round(usable_w * 1440))))
        tblW.set(qn("w:type"), "dxa")
        tblPr.append(tblW)
        tblLayout = OxmlElement("w:tblLayout")
        tblLayout.set(qn("w:type"), "fixed")
        tblPr.append(tblLayout)

        tblGrid = tbl._tbl.tblGrid
        if tblGrid is not None:
            for old in list(tblGrid):
                tblGrid.remove(old)
            for w_in in col_widths:
                gc = OxmlElement("w:gridCol")
                gc.set(qn("w:w"), str(int(round(w_in * 1440))))
                tblGrid.append(gc)

        for r_idx, r_data in enumerate(rows):
            row = tbl.rows[r_idx]
            trPr = row._tr.get_or_add_trPr()
            trPr.append(OxmlElement("w:cantSplit"))
            if r_idx == 0:
                trPr.append(OxmlElement("w:tblHeader"))
            for c_idx in range(ncols):
                val = r_data[c_idx] if c_idx < len(r_data) else ""
                cell = row.cells[c_idx]
                w_dxa = int(round(col_widths[c_idx] * 1440))
                tcW = OxmlElement("w:tcW")
                tcW.set(qn("w:w"), str(w_dxa))
                tcW.set(qn("w:type"), "dxa")
                tcPr = cell._tc.get_or_add_tcPr()
                for existing_w in tcPr.findall(qn("w:tcW")):
                    tcPr.remove(existing_w)
                tcPr.append(tcW)

                cell.text = ""
                p = cell.paragraphs[0]
                p.paragraph_format.space_before = Pt(1.5)
                p.paragraph_format.space_after = Pt(1.5)
                p.paragraph_format.line_spacing = 1.08
                if r_idx == 0:
                    p.paragraph_format.keep_with_next = True
                    _shade_cell(cell, "16325C")
                    _add_runs(p, val, base_pt=font_pt, color=RGBColor(0xFF, 0xFF, 0xFF), bold_default=True)
                else:
                    if r_idx % 2 == 0:
                        _shade_cell(cell, "F3F6FA")
                    _add_runs(p, val, base_pt=font_pt, color=dark)
                _set_cell_margins(cell)
        _para(doc, 0, 4)

    base_dir = md_path.parent.resolve()
    lines = md_path.read_text(encoding="utf-8").splitlines()

    doc = Document()
    usable_w = 7.1
    for sec in doc.sections:
        sec.page_width = Inches(8.5)
        sec.page_height = Inches(11.0)
        sec.top_margin = sec.bottom_margin = Inches(0.65)
        sec.left_margin = sec.right_margin = Inches(0.70)
        _add_page_number_footer(sec)

    normal = doc.styles["Normal"]
    normal.font.name, normal.font.size, normal.font.color.rgb = "Calibri", Pt(9.8), dark

    heading_specs = {
        1: (15.5, 4, 4, navy),
        2: (12.5, 10, 3, navy),
        3: (10.8, 7, 2, slate),
        4: (10.0, 6, 1.5, navy),
    }

    i = 0
    while i < len(lines):
        raw_ln = lines[i]
        s = raw_ln.strip()
        if not s or s == "---" or (s.startswith("<!--") and s.endswith("-->")):
            i += 1
            continue

        if s.startswith(("```", "~~~")):
            fence_char = s[0]
            code_lines: list[str] = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith(fence_char * 3):
                code_lines.append(lines[i])
                i += 1
            if i < len(lines):
                i += 1  # consume closing fence
            if code_lines:
                p_code = _para(doc, 3, 5, line_sp=1.05)
                p_code.paragraph_format.left_indent = Inches(0.18)
                pPr = p_code._p.get_or_add_pPr()
                pPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="F3F6FA"/>'))
                _emit_text_run(
                    p_code,
                    "\n".join(code_lines),
                    base_pt=8.4,
                    color=slate,
                    bold=False,
                    italic=False,
                    is_code=True,
                )
            continue

        parsed_img = parse_single_markdown_image(s) if s.startswith("![") else None
        if parsed_img is not None:
            cap, rel = parsed_img
            if "\x00" not in rel and not Path(rel).is_absolute():
                try:
                    img_p = (base_dir / rel).resolve()
                except (OSError, ValueError):
                    img_p = None
                if img_p is not None and img_p.is_file() and (base_dir in img_p.parents or img_p == base_dir):
                    p_img = _para(doc, 5, 2, align=WD_ALIGN_PARAGRAPH.CENTER, line_sp=1.0)
                    if cap:
                        p_img.paragraph_format.keep_with_next = True
                    p_img.add_run().add_picture(str(img_p), width=Inches(6.75))
                    if cap:
                        p_cap = _para(doc, 0, 7, align=WD_ALIGN_PARAGRAPH.CENTER, line_sp=1.08)
                        _add_runs(p_cap, cap, base_pt=8.5, color=muted, italic_default=True)
            i += 1
            continue

        if s.startswith("|") and i + 1 < len(lines) and lines[i + 1].strip().startswith("|"):
            t_lines: list[str] = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                t_lines.append(lines[i])
                i += 1
            _add_table(doc, t_lines, usable_w=usable_w)
            continue

        m_h = re.match(r"^(#{1,4})\s+(.*)$", s)
        if m_h:
            lvl = len(m_h.group(1))
            sz, sb, sa, col = heading_specs[lvl]
            p = _para(doc, sb, sa, line_sp=1.08)
            p.paragraph_format.keep_with_next = True
            _add_runs(p, m_h.group(2).strip(), base_pt=sz, color=col, bold_default=True)
            if lvl == 2:
                # Subtle navy underline accent beneath H2 section headers
                pPr = p._p.get_or_add_pPr()
                pPr.append(
                    parse_xml(
                        f'<w:pBdr {nsdecls("w")}>'
                        '  <w:bottom w:val="single" w:sz="6" w:space="2" w:color="D0D7DE"/>'
                        "</w:pBdr>"
                    )
                )
            i += 1
            continue

        if s.startswith(">"):
            q_lines: list[str] = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                q_lines.append(lines[i].strip().lstrip(">").strip())
                i += 1
            p = _para(doc, 3, 5, line_sp=1.12)
            p.paragraph_format.left_indent = Inches(0.22)
            p.paragraph_format.right_indent = Inches(0.15)
            pPr = p._p.get_or_add_pPr()
            pPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="F3F6FA"/>'))
            pPr.append(
                parse_xml(
                    f'<w:pBdr {nsdecls("w")}>'
                    '  <w:left w:val="single" w:sz="18" w:space="8" w:color="16325C"/>'
                    "</w:pBdr>"
                )
            )
            _add_runs(p, " ".join(q_lines), base_pt=9.3, color=slate)
            continue

        m_b = re.match(r"^(\s*)[-*]\s+(.*)$", raw_ln)
        if m_b:
            indent_spaces = len(m_b.group(1))
            p = _para(doc, 1, 2, style="List Bullet", line_sp=1.10)
            if indent_spaces >= 2:
                p.paragraph_format.left_indent = Inches(0.45)
            _add_runs(p, m_b.group(2).strip(), base_pt=9.4, color=dark)
            i += 1
            continue

        m_n = re.match(r"^(\s*)(\d+)\.\s+(.*)$", raw_ln)
        if m_n:
            p = _para(doc, 1.5, 2.5, line_sp=1.10)
            p.paragraph_format.left_indent = Inches(0.28)
            p.paragraph_format.first_line_indent = Inches(-0.22)
            p.paragraph_format.tab_stops.add_tab_stop(Inches(0.28))
            r_num = p.add_run(f"{m_n.group(2)}.\t")
            r_num.bold, r_num.font.name, r_num.font.size, r_num.font.color.rgb = (
                True,
                "Calibri",
                Pt(9.6),
                navy,
            )
            _add_runs(p, m_n.group(3).strip(), base_pt=9.6, color=dark)
            i += 1
            continue

        para_lines = [s]
        i += 1
        while i < len(lines):
            nxt_raw = lines[i]
            nxt = nxt_raw.strip()
            if (
                not nxt
                or nxt == "---"
                or (nxt.startswith("<!--") and nxt.endswith("-->"))
                or nxt.startswith(("#", "|", ">", "!["))
                or re.match(r"^\s*[-*]\s+", nxt_raw)
                or re.match(r"^\s*\d+\.\s+", nxt_raw)
            ):
                break
            para_lines.append(nxt)
            i += 1
        p_body = _para(doc, 2, 4, line_sp=1.12)
        # Keep short table-title/lead-in paragraphs attached only to genuine Markdown tables below them
        j = i
        while j < len(lines) and not lines[j].strip():
            j += 1
        joined_para = " ".join(para_lines)
        if (
            j + 1 < len(lines)
            and lines[j].strip().startswith("|")
            and lines[j + 1].strip().startswith("|")
            and len(para_lines) <= 2
            and len(joined_para) <= 240
        ):
            sep_cells = _split_md_table_row(lines[j + 1])
            if sep_cells and all(re.fullmatch(r":?-+:?", c.replace(" ", "")) for c in sep_cells if c):
                p_body.paragraph_format.keep_with_next = True
        _add_runs(p_body, joined_para, base_pt=9.8, color=dark)

    docx_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(docx_path))
    return docx_path


def compile_docx(md_path: Path | str, docx_path: Path | str) -> Path:
    """Compile a Markdown brief with embedded figures into a publication-grade `.docx`.

    Prefers the built-in styled `python-docx` renderer (proportional column widths, navy
    repeating headers, zebra striping, compact typography, page numbers); falls back cleanly
    to `pandoc` (`-tex_math_dollars`) if `python-docx` is not installed.
    """
    src = Path(md_path)
    dst = Path(docx_path)
    try:
        import docx as _docx  # noqa: F401

        return _compile_docx_styled_python_docx(src, dst)
    except ImportError:
        pass

    if shutil.which("pandoc") is None:
        raise RuntimeError(
            "Neither python-docx nor pandoc is available; install `python-docx` or `pandoc`."
        )
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "pandoc",
        str(src),
        "-o",
        str(dst),
        "--from=markdown+pipe_tables+strikeout+task_lists-tex_math_dollars",
        "--standalone",
        f"--resource-path={src.parent}",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"pandoc failed (rc={proc.returncode}): {proc.stderr.strip()}")
    return dst


def build_release_zip(
    release_dir: Path | str,
    zip_path: Path | str,
    *,
    include_files: Sequence[Path | str] | None = None,
) -> Path:
    """Package a release directory (or explicit manifest files) into a verified `.zip`."""
    src_dir = Path(release_dir).resolve()
    out_zip = Path(zip_path).resolve()
    out_zip.parent.mkdir(parents=True, exist_ok=True)

    if include_files is not None:
        targets = sorted({Path(p).resolve() for p in include_files})
    else:
        targets = sorted(
            p.resolve()
            for p in src_dir.rglob("*")
            if p.is_file() and not p.name.startswith("~$") and p.resolve() != out_zip
        )

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in targets:
            if not p.is_file() or p == out_zip or p.name.startswith("~$"):
                continue
            arcname = str(p.relative_to(src_dir))
            zf.write(p, arcname=arcname)

    with zipfile.ZipFile(out_zip, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"Corrupt zip entry detected: {bad}")
    return out_zip


def _load_figures_manifest(
    figures_dir: Path,
    narrative: dict[str, Any],
) -> list[dict[str, str]]:
    """Load figure order/captions/anchors from `figures_manifest.json` or sorted PNGs."""
    captions = narrative.get("figure_captions") or {}
    anchors = narrative.get("figure_anchors") or {}
    manifest_file = figures_dir / "figures_manifest.json"
    entries: list[dict[str, str]] = []
    seen: set[str] = set()

    fdir_resolved = figures_dir.resolve()

    def _is_contained_file(p: Path) -> bool:
        try:
            rp = p.resolve()
        except (OSError, ValueError):
            return False
        return rp.is_file() and (fdir_resolved in rp.parents or rp == fdir_resolved)

    if manifest_file.is_file():
        raw = json.loads(manifest_file.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            for item in raw:
                if not isinstance(item, dict) or not item.get("filename"):
                    continue
                fname = _safe_filename_stem(str(item["filename"]), "figure filename")
                if not _is_contained_file(figures_dir / fname):
                    continue
                seen.add(fname)
                ent: dict[str, str] = {
                    "filename": fname,
                    "caption": str(
                        captions.get(fname)
                        or item.get("caption")
                        or Path(fname).stem.replace("_", " ").title()
                    ),
                }
                anc = anchors.get(fname) or item.get("anchor")
                if anc:
                    ent["anchor"] = str(anc)
                entries.append(ent)

    for img in sorted(figures_dir.glob("*.png")):
        if img.name in seen or not _is_contained_file(img):
            continue
        ent = {
            "filename": img.name,
            "caption": str(captions.get(img.name, img.stem.replace("_", " ").title())),
        }
        if anchors.get(img.name):
            ent["anchor"] = str(anchors[img.name])
        entries.append(ent)

    return entries


def publish_release(
    ledger_dir: Path | str,
    out_dir: Path | str,
    *,
    brief_md_path: Path | str | None = None,
    studies_audit_path: Path | str | None = None,
    narrative_path: Path | str | None = None,
    rag_hits_path: Path | str | None = None,
    figures_dir: Path | str | None = None,
    next_steps_path: Path | str | None = None,
    brief_stem: str = "READOUT_BRIEF",
    build_docx: bool = False,
    zip_out: Path | str | None = None,
    strict_quarantine: bool = False,
    lit_audit_log_path: Path | str | None = None,
    strict_lit_audit: bool = False,
    lit_audit_max_age_days: int = 90,
) -> dict[str, Any]:
    """Validate ledger, render Evidence Packets + Master Brief (free-form or YAML) + styled DOCX/ZIP."""
    safe_stem = _safe_filename_stem(brief_stem, "brief_stem")
    ledger = load_ledger(ledger_dir)
    errors = validate_ledger(ledger)
    if errors:
        raise ValueError("Cannot publish release — ledger validation failed:\n- " + "\n- ".join(errors))

    lit_audit_status: dict[str, Any] | None = None
    if lit_audit_log_path is not None:
        from exoskeleton.lit_audit import check_lit_audit_log

        q_path_cand = Path(ledger_dir) / "questions.yaml"
        lit_audit_status = check_lit_audit_log(
            lit_audit_log_path,
            max_age_days=lit_audit_max_age_days,
            require_all_resolved=True,
            ledger=ledger,
            questions_yaml=q_path_cand if q_path_cand.is_file() else None,
        )
        if strict_lit_audit and not lit_audit_status["ok"]:
            raise ValueError(
                "Cannot publish release — external literature audit gate failed:\n- "
                + "\n- ".join(lit_audit_status["errors"])
            )
    elif strict_lit_audit:
        raise ValueError(
            "Cannot publish release with strict_lit_audit=True — no lit_audit_log_path was provided."
        )

    custom_brief_text: str | None = None
    if brief_md_path is not None:
        bp = Path(brief_md_path)
        if not bp.is_file():
            raise FileNotFoundError(f"brief_md_path does not exist: {bp}")
        custom_brief_text = bp.read_text(encoding="utf-8")

    studies_audit: dict[str, dict[str, Any]] = {}
    if studies_audit_path is not None:
        ap = Path(studies_audit_path)
        if not ap.is_file():
            raise FileNotFoundError(f"studies_audit_path does not exist: {ap}")
        loaded = json.loads(ap.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError(f"{ap}: expected JSON object mapping study_id -> audit dict")
        studies_audit = loaded

    narrative: dict[str, Any] = {}
    if narrative_path is not None:
        np_path = Path(narrative_path)
        if not np_path.is_file():
            raise FileNotFoundError(f"narrative_path does not exist: {np_path}")
        loaded_n = yaml.safe_load(np_path.read_text(encoding="utf-8")) or {}
        if not isinstance(loaded_n, dict):
            raise ValueError(f"{np_path}: expected YAML mapping")
        narrative = loaded_n

    rag_by_claim: dict[str, list[dict[str, Any]]] = {}
    if rag_hits_path is not None:
        rp = Path(rag_hits_path)
        if not rp.is_file():
            raise FileNotFoundError(f"rag_hits_path does not exist: {rp}")
        loaded_r = json.loads(rp.read_text(encoding="utf-8"))
        if not isinstance(loaded_r, dict):
            raise ValueError(f"{rp}: expected JSON object mapping claim_id -> hits list")
        rag_by_claim = loaded_r

    figures_manifest: list[dict[str, str]] = []
    fdir: Path | None = None
    if figures_dir is not None:
        fdir = Path(figures_dir)
        if not fdir.is_dir():
            raise FileNotFoundError(f"figures_dir does not exist: {fdir}")
        figures_manifest = _load_figures_manifest(fdir, narrative)

    brief_md = (
        compile_ir_blocks(custom_brief_text, ledger, studies_audit)
        if custom_brief_text is not None
        else _render_master_brief(ledger, studies_audit, narrative, figures_manifest)
    )
    quarantine_warnings = audit_quarantine_compliance(ledger, studies_audit, brief_md=brief_md)
    claim_review_warnings = audit_scorecard_claim_review_consistency(
        ledger, studies_audit, brief_md=brief_md
    )
    if strict_quarantine and quarantine_warnings:
        raise ValueError(
            "Cannot publish release — quarantined policy magnitude leaks detected:\n- "
            + "\n- ".join(w["message"] for w in quarantine_warnings)
        )

    dest = Path(out_dir)
    packets_dir = dest / "evidence_packets"
    packets_dir.mkdir(parents=True, exist_ok=True)
    release_files: list[Path] = []

    if fdir is not None:
        dst_figs = dest / "figures"
        dst_figs.mkdir(parents=True, exist_ok=True)
        active_fig_names = {f["filename"] for f in figures_manifest}
        if fdir.resolve() != dst_figs.resolve():
            for old_png in dst_figs.glob("*.png"):
                if old_png.name not in active_fig_names:
                    old_png.unlink()
        for fig in figures_manifest:
            src_img = fdir / fig["filename"]
            dst_img = dst_figs / fig["filename"]
            if src_img.resolve() != dst_img.resolve():
                shutil.copy2(src_img, dst_img)
            release_files.append(dst_img)

    claims = ledger.get("claims", {})
    expected_packet_names: set[str] = set()
    index_lines = [
        "# Evidence Packets Index",
        "",
        "| Claim ID | Theme | Origin | Confidence Tier | Headline / Claim | Packet |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    quarantined_index_rows: list[str] = []
    for cid in sorted(claims):
        safe_cid = _safe_filename_stem(cid, "claim_id")
        c = claims[cid]
        packet_md = _render_evidence_packet(
            cid, c, ledger, studies_audit, rag_hits=rag_by_claim.get(cid)
        )
        pkt_name = f"{safe_cid}.md"
        expected_packet_names.add(pkt_name)
        pkt_path = packets_dir / pkt_name
        pkt_path.write_text(packet_md, encoding="utf-8")
        release_files.append(pkt_path)
        badge = ORIGIN_BADGES.get(str(c.get("origin_tag", "")), "")
        tier = TIER_LABELS.get(str(c.get("tier", "")), str(c.get("tier", "")))
        row_line = (
            f"| `{_md_cell(cid)}` | {_md_cell(c.get('theme', ''))} | {_md_cell(badge)} | "
            f"**{tier}** | {_md_cell(c.get('headline') or c['claim'])} | [{pkt_name}](evidence_packets/{pkt_name}) |"
        )
        if (
            c.get("tier") != "retracted"
            and not c.get("superseded_by")
            and is_claim_quarantined(c, studies_audit, ledger.get("studies"))
        ):
            quarantined_index_rows.append(row_line)
        else:
            index_lines.append(row_line)
    if quarantined_index_rows:
        index_lines += [
            "",
            f"## {QUARANTINE_SECTION_TITLE}",
            "",
            "*Packets below rest on withheld/blocked studies or `exploratory_withheld` claims — retained for methodological diagnostics only.*",
            "",
            "| Claim ID | Theme | Origin | Status | Diagnostic Summary | Packet |",
            "| --- | --- | --- | --- | --- | --- |",
        ] + quarantined_index_rows
    for stale_md in packets_dir.glob("*.md"):
        if stale_md.name not in expected_packet_names:
            stale_md.unlink()

    index_path = dest / "EVIDENCE_PACKETS_INDEX.md"
    index_path.write_text("\n".join(index_lines) + "\n", encoding="utf-8")
    release_files.append(index_path)

    brief_path = dest / f"{safe_stem}.md"
    brief_path.write_text(brief_md, encoding="utf-8")
    release_files.append(brief_path)

    undefined_acronyms = _detect_undefined_acronyms(
        brief_md, narrative.get("glossary") or {}, set(claims.keys())
    )

    docx_path: Path | None = None
    if build_docx:
        docx_path = compile_docx(brief_path, dest / f"{safe_stem}.docx")
        release_files.append(docx_path)

    roadmap_path: Path | None = None
    if next_steps_path is not None:
        from exoskeleton.plan import format_roadmap_markdown, validate_next_steps

        nsp = Path(next_steps_path)
        if not nsp.is_file():
            raise FileNotFoundError(f"next_steps_path does not exist: {nsp}")
        ns_doc = yaml.safe_load(nsp.read_text(encoding="utf-8"))
        ns_errs = validate_next_steps(ns_doc)
        if ns_errs:
            raise ValueError("Invalid next_steps YAML:\n- " + "\n- ".join(ns_errs))
        roadmap_path = dest / "RESEARCH_ROADMAP.md"
        roadmap_path.write_text(format_roadmap_markdown(ns_doc), encoding="utf-8")
        release_files.append(roadmap_path)

    structure_warnings = audit_document_structure(
        brief_md,
        base_dir=dest,
        allowed_files=set(release_files),
    )

    has_references_section = bool(
        re.search(r"^#{1,3}\s+.*\b(References|Sources|Bibliography)\b", brief_md, re.MULTILINE | re.IGNORECASE)
    )

    review_provenance = summarize_review_provenance(ledger)

    publish_manifest_path = dest / "publish_manifest.json"
    summary: dict[str, Any] = {
        "ok": True,
        "brief_mode": "freeform_md" if custom_brief_text is not None else "yaml_template",
        "out_dir": str(dest),
        "brief_md": str(brief_path),
        "index_md": str(index_path),
        "roadmap_md": str(roadmap_path) if roadmap_path else None,
        "publish_manifest": str(publish_manifest_path),
        "has_references_section": has_references_section,
        "n_packets": len(claims),
        "n_figures": len(figures_manifest),
        "docx": str(docx_path) if docx_path else None,
        "zip": str(Path(zip_out).resolve()) if zip_out is not None else None,
        "undefined_acronyms": undefined_acronyms,
        "quarantine_warnings": quarantine_warnings,
        "claim_review_warnings": claim_review_warnings,
        "structure_warnings": structure_warnings,
        "review_provenance": review_provenance,
        "lit_audit": lit_audit_status,
    }
    publish_manifest_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    release_files.append(publish_manifest_path)

    zip_path: Path | None = None
    if zip_out is not None:
        zip_path = build_release_zip(dest, zip_out, include_files=release_files)
        summary["zip"] = str(zip_path)

    return summary
