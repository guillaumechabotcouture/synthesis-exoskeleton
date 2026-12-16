"""Human-reader synthesis publisher, 4-Axis Evidence Packets, DOCX & ZIP packager.

Renders:
  1. Standalone per-claim Evidence Packets (`evidence_packets/<claim_id>.md`) with a
     standardized Page-1 4-Axis Evaluation Scorecard (Evidence Support, Contradictions,
     Novelty, Decision Usefulness), optional pseudo-Bayesian credence/update log,
     structured evidence tables, linked notes, and `EVIDENCE_PACKETS_INDEX.md`.
  2. Master Reader Brief (`READOUT_BRIEF.md`) structured with:
     - Executive Bottom Line + optional Action Playbook & Confidence Guide
     - Upfront "What Knowledge Is New vs. Pre-Existing — How Achieved & Why It Matters"
     - Optional Pre-Existing Confirmed Baseline section
     - Embedded 300-DPI synthesis figures (inline-anchored via `figures_manifest.json` or grouped)
     - Themed, written-out plain-English Claim Evaluation Cards with inline provenance badges
     - Refuted, Retracted & Superseded Claims (Do-Not-Regress Log, with reopen triggers)
     - Open Critiques, Contradictions & Unresolved Dissents (including `evidence_limited`)
     - Optional Roadmap & Working-Group Questions + Glossary & Acronym Key
     - Appendix A: Deterministic Study Validation Scorecard
  3. Optional `.docx` compilation via `pandoc` (`-tex_math_dollars`) and manifest-verified `.zip`.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

import yaml

from exoskeleton.ledger import load_ledger, validate_ledger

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
    "II",
    "III",
    "IV",
    "VI",
    "VII",
    "VIII",
}


def _safe_filename_stem(name: str, label: str = "filename") -> str:
    s = str(name).strip()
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


def _md_cell(val: Any) -> str:
    """Escape a value safely for a GitHub-Flavored Markdown table cell."""
    s = " ".join(str(val if val is not None else "").splitlines()).strip()
    return s.replace("|", r"\|")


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


def _render_evidence_table(table: Any) -> list[str]:
    """Render an optional per-claim quantitative evidence table (list of row dicts or headers+rows)."""
    if not table:
        return []
    headers: list[str] = []
    rows: list[list[Any]] = []
    if isinstance(table, dict) and "headers" in table and "rows" in table:
        headers = [str(h) for h in table["headers"]]
        rows = [list(r) for r in table["rows"]]
    elif isinstance(table, list) and table and isinstance(table[0], dict):
        seen: list[str] = []
        for row in table:
            for k in row.keys():
                ks = str(k)
                if ks not in seen:
                    seen.append(ks)
        headers = seen
        rows = [[row.get(h, "") for h in headers] for row in table]
    else:
        return []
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
    resolved_crits = [c for c in critiques if str(c.get("status", "")).lower() == "resolved"]
    linked_notes = _notes_for_target(ledger, claim_id)

    sup_facts = [facts[f] for f in claim.get("supported_by_facts", []) if f in facts]
    con_facts = [facts[f] for f in claim.get("contradicted_by_facts", []) if f in facts]
    sup_studies = [s for s in claim.get("supported_by_studies", []) if s in studies]
    con_studies = [s for s in claim.get("contradicted_by_studies", []) if s in studies]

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

    if claim.get("update_log"):
        lines += _render_update_log(claim["update_log"])

    deriv = claim.get("derivation_chain") or []
    if deriv:
        lines += ["## Logical Derivation Chain", ""]
        for i, step in enumerate(deriv, start=1):
            lines.append(f"{i}. {step}")
        lines.append("")

    ev_tbl_lines = _render_evidence_table(claim.get("evidence_table"))
    if ev_tbl_lines:
        lines += ["## Key Quantitative Evidence Table", ""] + ev_tbl_lines + [""]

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
        lines += [
            "## Linked Modeling Studies (Deterministic Audit Telemetry)",
            "",
            "| Study | Relation | Admission | Holdout Looks | Holdout WAPE | Open Pivotal Critics | CSV Clean |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
        for sid, rel in [(s, "Supports") for s in sup_studies] + [(s, "Contradicts") for s in con_studies]:
            aud = studies_audit.get(sid, {})
            wape = f"{aud['holdout_wape'] * 100:.1f}%" if aud.get("holdout_wape") is not None else "n/a"
            scen_ok = (aud.get("scenarios") or {}).get("clean", "n/a")
            piv = aud.get("open_pivotal_count")
            piv_s = "n/a" if piv is None else str(piv)
            lines.append(
                f"| `{_md_cell(sid)}` | {rel} | {_md_cell(aud.get('study_admission', 'n/a'))} | "
                f"{_md_cell(aud.get('holdout_looks', 'n/a'))} | {wape} | "
                f"{piv_s} | {_md_cell(scen_ok)} |"
            )
        lines.append("")

    lines += ["## Multi-Model & Human Critique Trail", ""]
    if open_crits:
        lines.append("### Open / Dissenting / Evidence-Limited Critiques")
        for cr in open_crits:
            link_tag = f" · `{cr['link_ref']}`" if cr.get("link_ref") else ""
            lines.append(
                f"- **[{str(cr.get('severity', '')).upper()} · {cr.get('status')}{link_tag}] `{cr['critique_id']}`** "
                f"(*{cr.get('author', 'critic')}*): {cr.get('summary', '')}"
            )
            if cr.get("evidence_basis"):
                lines.append(f"  - *Basis:* {cr['evidence_basis']}")
        lines.append("")
    if resolved_crits:
        lines.append("### Resolved Critiques")
        for cr in resolved_crits:
            lines.append(
                f"- **[RESOLVED] `{cr['critique_id']}`** (*{cr.get('author', 'critic')}*): "
                f"{cr.get('summary', '')} → *Resolution:* {cr.get('resolution', '')}"
            )
        lines.append("")
    if not open_crits and not resolved_crits:
        lines += ["- No critiques logged yet for this claim.", ""]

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

    lines += ["## Human Reviewer Notes & Follow-Up Questions", ""]
    if linked_notes:
        for note in linked_notes:
            author = note.get("author") or "reviewer"
            when = f", {note['date']}" if note.get("date") else ""
            kind_tag = f"[{str(note['kind']).upper()}] " if note.get("kind") else ""
            text = note.get("text") or note.get("note") or note.get("summary") or ""
            lines.append(f"- **{kind_tag}`{note['note_id']}`** (*{author}{when}*): {text}")
            if note.get("why_it_matters"):
                lines.append(f"  - *Why it matters:* {note['why_it_matters']}")
            if note.get("suggested_action"):
                lines.append(f"  - *Suggested action:* {note['suggested_action']}")
    else:
        lines.append("- *(Add working-group questions, new field data, or rerun requests in `notes.yaml`.)*")
    lines.append("")
    return "\n".join(lines)


def _render_figure_block(fig_num: int, fig: dict[str, str]) -> list[str]:
    """Emit a single Markdown image paragraph so Pandoc creates one clean caption (no duplicates)."""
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
    claims = ledger.get("claims", {})
    critiques = ledger.get("critiques", {})
    title = narrative.get("title", "Working Group Synthesis Readout")
    subtitle = narrative.get(
        "subtitle",
        "Human-Reader Edition — Generated Reproducibly via Synthesis Exoskeleton",
    )

    lines = [f"# {title}", "", f"*{subtitle}*", ""]

    # Assign figure numbers deterministically in manifest order
    numbered_figs = [(i, fig) for i, fig in enumerate(figures, start=1)]
    anchored_figs: dict[str, list[tuple[int, dict[str, str]]]] = defaultdict(list)
    unanchored_figs: list[tuple[int, dict[str, str]]] = []
    for num, fig in numbered_figs:
        anc = str(fig.get("anchor") or "").strip()
        if anc:
            anchored_figs[anc].append((num, fig))
        else:
            unanchored_figs.append((num, fig))
    emitted_fig_nums: set[int] = set()

    def _emit_anchor(key: str) -> None:
        for num, fig in anchored_figs.get(key, []):
            lines.extend(_render_figure_block(num, fig))
            emitted_fig_nums.add(num)

    if narrative.get("executive_summary"):
        lines += ["## Executive Bottom Line", "", str(narrative["executive_summary"]).strip(), ""]
        _emit_anchor("after_executive_summary")

    # Optional "What Changed Since Previous Version — And Why" callout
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
            lines += ["### Preserved Unchanged From Previous Version (Verified Guardrails & Context)", ""]
            unch = narrative["unchanged_from_previous"]
            if isinstance(unch, str):
                lines += [unch.strip(), ""]
            elif isinstance(unch, list):
                for item in unch:
                    lines.append(f"- {item}")
                lines.append("")
        _emit_anchor("after_changes_since_previous")

    # Optional Action Playbook (e.g. Fund Now / Stage / Do Not Act / Measure Next)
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

    # Optional Confidence & Credence Guide
    if narrative.get("confidence_guide"):
        lines += ["## How to Read Confidence Tiers & Credence Bands", "", str(narrative["confidence_guide"]).strip(), ""]

    active_ids = sorted(
        cid
        for cid, c in claims.items()
        if c.get("tier") != "retracted" and not c.get("superseded_by")
    )
    retired_ids = sorted(
        cid
        for cid, c in claims.items()
        if c.get("tier") == "retracted" or c.get("superseded_by")
    )

    sec_num = 1
    lines += [
        f"## {sec_num}. What Knowledge Is New vs. Pre-Existing (How Achieved & Why It Matters)",
        "",
        "| Claim ID | Origin | Headline Finding | How Achieved | Why It Matters | Confidence |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for cid in active_ids:
        c = claims[cid]
        badge = ORIGIN_BADGES.get(str(c.get("origin_tag", "")), str(c.get("origin_tag", "")))
        tier = TIER_LABELS.get(str(c.get("tier", "")), str(c.get("tier", "")))
        if c.get("credence_band"):
            tier_cell = f"**{tier}** ({_md_cell(c['credence_band'])})"
        else:
            tier_cell = f"**{tier}**"
        headline = _md_cell(c.get("headline") or c["claim"])
        how = _md_cell(c.get("how_achieved", "See Evidence Packet"))
        why = _md_cell(c.get("why_it_matters", "See Evidence Packet"))
        lines.append(
            f"| [{cid}](evidence_packets/{cid}.md) | {_md_cell(badge)} | {headline} | {how} | {why} | {tier_cell} |"
        )
    lines.append("")

    # Optional Pre-Existing Confirmed Knowledge block
    pre_existing = narrative.get("pre_existing_confirmed")
    if pre_existing:
        lines += ["### Pre-Existing Knowledge Confirmed (Not Claimed as New)", ""]
        if isinstance(pre_existing, str):
            lines += [pre_existing.strip(), ""]
        elif isinstance(pre_existing, list):
            for item in pre_existing:
                lines.append(f"- {item}")
            lines.append("")

    _emit_anchor("after_new_vs_preexisting")

    # Dedicated Synthesis Figures section for unanchored figures
    if unanchored_figs:
        sec_num += 1
        lines += [f"## {sec_num}. Synthesis Figures", ""]
        for num, fig in unanchored_figs:
            lines.extend(_render_figure_block(num, fig))
            emitted_fig_nums.add(num)

    # Claim Evaluation Cards (Grouped by Theme)
    sec_num += 1
    lines += [f"## {sec_num}. Claim Evaluation Cards (Grouped by Decision Theme)", ""]
    by_theme: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
    for cid in active_ids:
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
            lines.append(f"#### {cid} {badge} — **{tier}**{cred_suffix}")
            lines.append("")
            lines.append(f"**Claim:** {c['claim']}")
            lines.append("")
            if c.get("range_summary"):
                lines.append(f"- **Quantitative Range:** {c['range_summary']}")
            if c.get("how_achieved"):
                lines.append(f"- **How Achieved:** {c['how_achieved']}")
            if c.get("why_it_matters"):
                lines.append(f"- **Decision Impact:** {c['why_it_matters']}")
            if c.get("derivation_chain"):
                chain_txt = " -> ".join(str(s) for s in c["derivation_chain"])
                lines.append(f"- **Logical Derivation:** {chain_txt}")
            if c.get("key_caveat"):
                lines.append(f"- **Key Caveat / Limit:** {c['key_caveat']}")
            flip = c.get("reopen_or_flip_trigger") or c.get("what_would_flip_it")
            if flip:
                lines.append(f"- **What Would Flip This:** {flip}")
            if open_cr:
                cr_txt = "; ".join(f"`{cr['critique_id']}` ({cr.get('status')}): {cr['summary']}" for cr in open_cr)
                lines.append(f"- **Open Critique / Dissent:** {cr_txt}")
            lines.append(
                f"- **Verify & Dig Deeper:** [Open Evidence Packet {cid}](evidence_packets/{cid}.md)"
            )
            lines.append("")
            _emit_anchor(f"claim:{cid}")
        _emit_anchor(f"after_theme:{theme}")

    _emit_anchor("after_claims")

    # Any anchored figures whose anchor did not match a section still get emitted cleanly
    leftover_figs = [(num, fig) for num, fig in numbered_figs if num not in emitted_fig_nums]
    if leftover_figs:
        sec_num += 1
        lines += [f"## {sec_num}. Additional Synthesis Figures", ""]
        for num, fig in leftover_figs:
            lines.extend(_render_figure_block(num, fig))
            emitted_fig_nums.add(num)

    # Retracted / Superseded Do-Not-Regress Log
    if retired_ids:
        sec_num += 1
        lines += [
            f"## {sec_num}. Refuted, Retracted & Superseded Claims (Do-Not-Regress Log)",
            "",
            "*Retained permanently in the ledger so future modeling waves and AI reviews never re-introduce overturned conclusions — while documenting explicit reopen triggers if new primary data overturns our current low credence.*",
            "",
            "| ID | Prior Claim | Status / Superseded By | Why Overturned | What Would Reopen It |",
            "| --- | --- | --- | --- | --- |",
        ]
        for cid in retired_ids:
            c = claims[cid]
            st = f"Superseded by `{c['superseded_by']}`" if c.get("superseded_by") else "**Retracted**"
            if c.get("credence_band"):
                st += f" ({_md_cell(c['credence_band'])})"
            why_bad = _md_cell(
                c.get("retraction_or_supersession_reason") or c.get("key_caveat") or "See packet"
            )
            reopen = _md_cell(
                c.get("reopen_or_flip_trigger")
                or c.get("what_would_flip_it")
                or "New primary empirical data refuting the overturn basis."
            )
            lines.append(
                f"| [{cid}](evidence_packets/{cid}.md) | {_md_cell(c['claim'])} | {st} | {why_bad} | {reopen} |"
            )
        lines.append("")

    # Open / Dissent / Evidence-Limited Critiques
    open_all = [
        cr
        for cr in critiques.values()
        if str(cr.get("status", "open")).lower() in _UNRESOLVED_CRITIQUE_STATUSES
    ]
    if open_all:
        sec_num += 1
        lines += [
            f"## {sec_num}. Open Critiques, Contradictions & Unresolved Dissents",
            "",
            "| Critique ID | Status | Author | Severity | Targets | Finding |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for cr in sorted(open_all, key=lambda x: str(x.get("critique_id", ""))):
            tgs = ", ".join(cr.get("targets", [])) or "general"
            if cr.get("link_ref"):
                tgs += f" ({cr['link_ref']})"
            lines.append(
                f"| `{_md_cell(cr['critique_id'])}` | {_md_cell(cr.get('status', 'open'))} | "
                f"{_md_cell(cr.get('author', ''))} | {_md_cell(cr.get('severity', ''))} | "
                f"{_md_cell(tgs)} | {_md_cell(cr.get('summary', ''))} |"
            )
        lines.append("")

    # Optional Roadmap & Working-Group Questions
    if narrative.get("roadmap_and_questions"):
        sec_num += 1
        lines += [
            f"## {sec_num}. Pending Waves, Roadmap & Working-Group Questions",
            "",
            str(narrative["roadmap_and_questions"]).strip(),
            "",
        ]

    # Optional Glossary
    glossary = narrative.get("glossary") or {}
    if glossary:
        sec_num += 1
        lines += [
            f"## {sec_num}. Glossary & Acronym Key",
            "",
            "| Term | Plain-English Meaning |",
            "| --- | --- |",
        ]
        for term, meaning in glossary.items():
            lines.append(f"| **{_md_cell(term)}** | {_md_cell(meaning)} |")
        lines.append("")

    # Appendix A: Deterministic Study Scorecard
    if studies_audit:
        lines += [
            "## Appendix A. Technical Validation & Reproducibility Scorecard",
            "",
            "| Study | Wave | Verify OK | Admission | ESS / R-hat | Holdout Looks | Holdout WAPE | Open Pivotal Critics | Scenarios Clean |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for sid in sorted(studies_audit):
            a = studies_audit[sid]
            ess = f"{a['posterior_ess']:.0f}" if a.get("posterior_ess") is not None else "n/a"
            rhat = f"{a['posterior_rhat']:.3f}" if a.get("posterior_rhat") is not None else "n/a"
            wape = f"{a['holdout_wape'] * 100:.1f}%" if a.get("holdout_wape") is not None else "n/a"
            clean = (a.get("scenarios") or {}).get("clean", "n/a")
            piv = a.get("open_pivotal_count")
            piv_s = "n/a" if piv is None else str(piv)
            lines.append(
                f"| `{_md_cell(sid)}` | {_md_cell(a.get('wave', ''))} | {_md_cell(a.get('verify_ok'))} | "
                f"{_md_cell(a.get('study_admission', 'n/a'))} | {ess} / {rhat} | "
                f"{_md_cell(a.get('holdout_looks', 'n/a'))} | {wape} | "
                f"{piv_s} | {_md_cell(clean)} |"
            )
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def compile_docx(md_path: Path | str, docx_path: Path | str) -> Path:
    """Compile a Markdown brief with embedded figures to Word `.docx` using pandoc."""
    src = Path(md_path)
    dst = Path(docx_path)
    if shutil.which("pandoc") is None:
        raise RuntimeError("pandoc not found on PATH; cannot compile .docx")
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

    if manifest_file.is_file():
        raw = json.loads(manifest_file.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            for item in raw:
                if not isinstance(item, dict) or not item.get("filename"):
                    continue
                fname = _safe_filename_stem(str(item["filename"]), "figure filename")
                if not (figures_dir / fname).is_file():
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
        if img.name in seen:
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
    studies_audit_path: Path | str | None = None,
    narrative_path: Path | str | None = None,
    rag_hits_path: Path | str | None = None,
    figures_dir: Path | str | None = None,
    brief_stem: str = "READOUT_BRIEF",
    build_docx: bool = False,
    zip_out: Path | str | None = None,
) -> dict[str, Any]:
    """Validate ledger, render Evidence Packets + Master Brief + optional DOCX/ZIP."""
    safe_stem = _safe_filename_stem(brief_stem, "brief_stem")
    ledger = load_ledger(ledger_dir)
    errors = validate_ledger(ledger)
    if errors:
        raise ValueError("Cannot publish release — ledger validation failed:\n- " + "\n- ".join(errors))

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

    dest = Path(out_dir)
    packets_dir = dest / "evidence_packets"
    packets_dir.mkdir(parents=True, exist_ok=True)
    release_files: list[Path] = []

    # Copy figures strictly from figures_dir (failing loudly if explicit path is missing)
    figures_manifest: list[dict[str, str]] = []
    if figures_dir is not None:
        fdir = Path(figures_dir)
        if not fdir.is_dir():
            raise FileNotFoundError(f"figures_dir does not exist: {fdir}")
        figures_manifest = _load_figures_manifest(fdir, narrative)
        dst_figs = dest / "figures"
        dst_figs.mkdir(parents=True, exist_ok=True)
        active_fig_names = {f["filename"] for f in figures_manifest}
        # Clean stale PNGs in destination if distinct from source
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

    # 1. Render per-claim Evidence Packets + Index (and clean stale packet files)
    claims = ledger.get("claims", {})
    expected_packet_names: set[str] = set()
    index_lines = [
        "# Evidence Packets Index",
        "",
        "| Claim ID | Theme | Origin | Confidence Tier | Full Claim | Packet |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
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
        index_lines.append(
            f"| `{_md_cell(cid)}` | {_md_cell(c.get('theme', ''))} | {_md_cell(badge)} | "
            f"**{tier}** | {_md_cell(c['claim'])} | [{pkt_name}](evidence_packets/{pkt_name}) |"
        )
    for stale_md in packets_dir.glob("*.md"):
        if stale_md.name not in expected_packet_names:
            stale_md.unlink()

    index_path = dest / "EVIDENCE_PACKETS_INDEX.md"
    index_path.write_text("\n".join(index_lines) + "\n", encoding="utf-8")
    release_files.append(index_path)

    # 2. Render Master Brief
    brief_md = _render_master_brief(ledger, studies_audit, narrative, figures_manifest)
    brief_path = dest / f"{safe_stem}.md"
    brief_path.write_text(brief_md, encoding="utf-8")
    release_files.append(brief_path)

    undefined_acronyms = _detect_undefined_acronyms(
        brief_md, narrative.get("glossary") or {}, set(claims.keys())
    )

    # 3. Optional DOCX + manifest-only verified ZIP
    docx_path: Path | None = None
    if build_docx:
        docx_path = compile_docx(brief_path, dest / f"{safe_stem}.docx")
        release_files.append(docx_path)

    zip_path: Path | None = None
    if zip_out is not None:
        zip_path = build_release_zip(dest, zip_out, include_files=release_files)

    return {
        "ok": True,
        "out_dir": str(dest),
        "brief_md": str(brief_path),
        "index_md": str(index_path),
        "n_packets": len(claims),
        "n_figures": len(figures_manifest),
        "docx": str(docx_path) if docx_path else None,
        "zip": str(zip_path) if zip_path else None,
        "undefined_acronyms": undefined_acronyms,
    }
