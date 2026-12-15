"""Human-reader synthesis publisher (v5-style structure), Evidence Packets, DOCX & ZIP packager.

Renders:
  1. Standalone per-claim Evidence Packets (`evidence_packets/<claim_id>.md`) with a
     standardized Page-1 4-Axis Evaluation Scorecard (Evidence Support, Contradictions,
     Novelty, Decision Usefulness) + `EVIDENCE_PACKETS_INDEX.md`.
  2. Master Reader Brief (`READOUT_BRIEF.md`) structured with:
     - Upfront "What Knowledge Is New vs. Pre-Existing — How Achieved & Why It Matters"
     - Embedded synthesis figures (when present in `figures/`)
     - Themed, written-out plain-English Claim Evaluation Cards with inline provenance badges
     - External Reality Checks & Open Multi-Model Critiques / Dissents
     - Glossary & Acronym Key
     - Appendix A: Deterministic Study Validation Scorecard
  3. Optional `.docx` compilation via `pandoc` and verified `.zip` bundle.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

from exoskeleton.ledger import load_ledger, validate_ledger

ORIGIN_BADGES = {
    "new_primary_data": "[New Primary Data]",
    "price_accounting": "[New Accounting]",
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


def _critiques_for_target(
    ledger: dict[str, dict[str, dict[str, Any]]],
    target_id: str,
) -> list[dict[str, Any]]:
    out = []
    for cr in ledger.get("critiques", {}).values():
        if target_id in (cr.get("targets") or []):
            out.append(cr)
    return sorted(out, key=lambda x: str(x.get("critique_id", "")))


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
    open_crits = [c for c in critiques if c.get("status") in ("open", "dissent")]
    resolved_crits = [c for c in critiques if c.get("status") == "resolved"]

    sup_facts = [facts[f] for f in claim.get("supported_by_facts", []) if f in facts]
    con_facts = [facts[f] for f in claim.get("contradicted_by_facts", []) if f in facts]
    sup_studies = [s for s in claim.get("supported_by_studies", []) if s in studies]
    con_studies = [s for s in claim.get("contradicted_by_studies", []) if s in studies]

    origin = ORIGIN_BADGES.get(str(claim.get("origin_tag", "")), f"[{claim.get('origin_tag', 'Model')}]")
    tier_lbl = TIER_LABELS.get(str(claim.get("tier", "")), str(claim.get("tier", "Unspecified")))

    # Page-1 4-Axis Scorecard values
    ev_support = (
        f"{len(sup_facts)} primary/external fact(s), {len(sup_studies)} study/studies; "
        f"tier = **{tier_lbl}**."
    )
    if claim.get("range_summary"):
        ev_support += f" Key range: {claim['range_summary']}."

    contradictions_summary = (
        f"{len(con_facts)} contradicting fact(s), {len(con_studies)} contradicting study/studies, "
        f"{len(open_crits)} open/dissenting critique(s)."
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

    lines = [
        f"# Evidence Packet `{claim_id}` — {claim.get('title') or claim.get('theme', 'Claim')}",
        "",
        f"> **Full Claim:** {claim['claim']}",
        "",
        f"**Theme:** {claim.get('theme', 'General')} · **Origin:** {origin} · **Confidence Tier:** **{tier_lbl}**",
        "",
        "## Page-1 Evaluation Scorecard (4 Axes)",
        "",
        "| Axis | Assessment |",
        "| --- | --- |",
        f"| **1. Evidence Support** | {ev_support} |",
        f"| **2. Contradictions & Caveats** | {contradictions_summary} |",
        f"| **3. Novelty & How Achieved** | {novelty_summary} |",
        f"| **4. Decision Usefulness** | {usefulness_summary} |",
        "",
    ]

    if claim.get("what_would_flip_it"):
        lines += [f"**What Would Flip This Conclusion:** {claim['what_would_flip_it']}", ""]

    if claim.get("superseded_by") or claim.get("tier") == "retracted":
        reason = claim.get("retraction_or_supersession_reason") or claim.get("key_caveat") or "See critiques below."
        sup_by = f" (superseded by `{claim['superseded_by']}`)" if claim.get("superseded_by") else ""
        lines += [
            f"> **[REGRESSION GUARD — RETAINED FOR AUDIT]{sup_by}:** {reason}",
            "",
        ]

    deriv = claim.get("derivation_chain") or []
    if deriv:
        lines += ["## Logical Derivation Chain", ""]
        for i, step in enumerate(deriv, start=1):
            lines.append(f"{i}. {step}")
        lines.append("")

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
            lines.append(
                f"| `{sid}` | {rel} | {aud.get('study_admission', 'n/a')} | "
                f"{aud.get('holdout_looks', 'n/a')} | {wape} | "
                f"{aud.get('open_pivotal_count', 'n/a')} | {scen_ok} |"
            )
        lines.append("")

    lines += ["## Multi-Model & Human Critique Trail", ""]
    if open_crits:
        lines.append("### Open / Dissenting Critiques")
        for cr in open_crits:
            lines.append(
                f"- **[{str(cr.get('severity', '')).upper()} · {cr.get('status')}] `{cr['critique_id']}`** "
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
            snippet = str(hit.get("text", "")).replace("\n", " ").strip()[:280]
            lines.append(
                f"- **`{hit.get('doc_id')}`** (RRF={hit.get('rrf_score')}): \"{snippet}...\""
            )
        lines.append("")

    lines += [
        "## Human Reviewer Notes & Follow-Up Questions",
        "",
        "- *(Add working-group questions, new field data, or rerun requests in `notes.yaml`.)*",
        "",
    ]
    return "\n".join(lines)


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

    if narrative.get("executive_summary"):
        lines += ["## Executive Bottom Line", "", str(narrative["executive_summary"]).strip(), ""]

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

    # Section 1: What Knowledge Is New vs. Pre-Existing
    lines += [
        "## 1. What Knowledge Is New vs. Pre-Existing (How Achieved & Why It Matters)",
        "",
        "| Claim ID | Origin | What Was Found (Plain English) | How Achieved | Why It Matters | Confidence |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for cid in active_ids:
        c = claims[cid]
        badge = ORIGIN_BADGES.get(str(c.get("origin_tag", "")), str(c.get("origin_tag", "")))
        tier = TIER_LABELS.get(str(c.get("tier", "")), str(c.get("tier", "")))
        how = str(c.get("how_achieved", "See Evidence Packet")).replace("|", "/")
        why = str(c.get("why_it_matters", "See Evidence Packet")).replace("|", "/")
        short_claim = str(c["claim"]).replace("|", "/")
        lines.append(
            f"| [{cid}](evidence_packets/{cid}.md) | {badge} | {short_claim} | {how} | {why} | **{tier}** |"
        )
    lines.append("")

    # Embedded Synthesis Figures
    if figures:
        lines += ["## 2. Synthesis Figures", ""]
        for i, fig in enumerate(figures, start=1):
            lines.append(f"![Figure {i}. {fig['caption']}](figures/{fig['filename']})")
            lines.append("")
            lines.append(f"*Figure {i}. {fig['caption']}*")
            lines.append("")

    # Section 3: Themed Plain-English Claim Evaluation Cards
    sec_num = 3 if figures else 2
    lines += [f"## {sec_num}. Claim Evaluation Cards (Grouped by Decision Theme)", ""]
    by_theme: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
    for cid in active_ids:
        by_theme[str(claims[cid].get("theme", "General"))].append((cid, claims[cid]))

    for theme, group in by_theme.items():
        lines += [f"### {theme}", ""]
        for cid, c in group:
            badge = ORIGIN_BADGES.get(str(c.get("origin_tag", "")), "")
            tier = TIER_LABELS.get(str(c.get("tier", "")), str(c.get("tier", "")))
            open_cr = [
                cr
                for cr in _critiques_for_target(ledger, cid)
                if cr.get("status") in ("open", "dissent")
            ]
            lines.append(f"#### {cid} {badge} — **{tier}**")
            lines.append("")
            lines.append(f"**Claim:** {c['claim']}")
            lines.append("")
            if c.get("range_summary"):
                lines.append(f"- **Quantitative Range:** {c['range_summary']}")
            if c.get("how_achieved"):
                lines.append(f"- **How Achieved:** {c['how_achieved']}")
            if c.get("derivation_chain"):
                chain_txt = " -> ".join(str(s) for s in c["derivation_chain"])
                lines.append(f"- **Logical Derivation:** {chain_txt}")
            if c.get("key_caveat"):
                lines.append(f"- **Key Caveat / Limit:** {c['key_caveat']}")
            if open_cr:
                cr_txt = "; ".join(f"`{cr['critique_id']}`: {cr['summary']}" for cr in open_cr)
                lines.append(f"- **Open Critique / Dissent:** {cr_txt}")
            lines.append(
                f"- **Verify & Dig Deeper:** [Open Evidence Packet {cid}](evidence_packets/{cid}.md)"
            )
            lines.append("")

    # Retracted / Superseded Regression Guard Section
    if retired_ids:
        sec_num += 1
        lines += [
            f"## {sec_num}. Refuted, Retracted & Superseded Claims (Do-Not-Regress Log)",
            "",
            "*Retained permanently in the ledger so future modeling waves and AI reviews never re-introduce overturned conclusions.*",
            "",
            "| ID | Prior Claim | Status / Superseded By | Why Overturned |",
            "| --- | --- | --- | --- |",
        ]
        for cid in retired_ids:
            c = claims[cid]
            st = f"Superseded by `{c['superseded_by']}`" if c.get("superseded_by") else "**Retracted**"
            why_bad = str(
                c.get("retraction_or_supersession_reason") or c.get("key_caveat") or "See packet"
            ).replace("|", "/")
            lines.append(
                f"| [{cid}](evidence_packets/{cid}.md) | {str(c['claim']).replace('|', '/')} | {st} | {why_bad} |"
            )
        lines.append("")

    # Section 4: Open Multi-Model Critiques & Reality Checks
    open_all = [cr for cr in critiques.values() if cr.get("status") in ("open", "dissent")]
    if open_all:
        sec_num += 1
        lines += [
            f"## {sec_num}. Open Critiques, Contradictions & Unresolved Dissents",
            "",
            "| Critique ID | Author | Severity | Targets | Finding |",
            "| --- | --- | --- | --- | --- |",
        ]
        for cr in sorted(open_all, key=lambda x: str(x.get("critique_id", ""))):
            tgs = ", ".join(cr.get("targets", [])) or "general"
            lines.append(
                f"| `{cr['critique_id']}` | {cr.get('author', '')} | "
                f"{cr.get('severity', '')} | {tgs} | {str(cr.get('summary', '')).replace('|', '/')} |"
            )
        lines.append("")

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
            lines.append(f"| **{term}** | {meaning} |")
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
            lines.append(
                f"| `{sid}` | {a.get('wave', '')} | {a.get('verify_ok')} | "
                f"{a.get('study_admission', 'n/a')} | {ess} / {rhat} | "
                f"{a.get('holdout_looks', 'n/a')} | {wape} | "
                f"{a.get('open_pivotal_count', 'n/a')} | {clean} |"
            )
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def compile_docx(md_path: Path | str, docx_path: Path | str) -> Path:
    """Compile a Markdown brief with embedded figures to Word `.docx` using pandoc."""
    src = Path(md_path)
    dst = Path(docx_path)
    if shutil.which("pandoc") is None:
        raise RuntimeError("pandoc not found on PATH; cannot compile .docx")
    cmd = [
        "pandoc",
        str(src),
        "-o",
        str(dst),
        "--from=markdown+pipe_tables+strikeout+task_lists",
        "--standalone",
        f"--resource-path={src.parent}",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"pandoc failed (rc={proc.returncode}): {proc.stderr.strip()}")
    return dst


def build_release_zip(release_dir: Path | str, zip_path: Path | str) -> Path:
    """Package a release directory into a verified `.zip` archive."""
    src_dir = Path(release_dir)
    out_zip = Path(zip_path)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(src_dir.rglob("*")):
            if p.is_file() and not p.name.startswith("~$") and p.resolve() != out_zip.resolve():
                zf.write(p, arcname=str(p.relative_to(src_dir)))
    with zipfile.ZipFile(out_zip, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"Corrupt zip entry detected: {bad}")
    return out_zip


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
    """Validate ledger, render Evidence Packets + v5-style Master Brief + optional DOCX/ZIP."""
    ledger = load_ledger(ledger_dir)
    errors = validate_ledger(ledger)
    if errors:
        raise ValueError("Cannot publish release — ledger validation failed:\n- " + "\n- ".join(errors))

    studies_audit: dict[str, dict[str, Any]] = {}
    if studies_audit_path and Path(studies_audit_path).exists():
        studies_audit = json.loads(Path(studies_audit_path).read_text(encoding="utf-8"))

    narrative: dict[str, Any] = {}
    if narrative_path and Path(narrative_path).exists():
        narrative = yaml.safe_load(Path(narrative_path).read_text(encoding="utf-8")) or {}

    rag_by_claim: dict[str, list[dict[str, Any]]] = {}
    if rag_hits_path and Path(rag_hits_path).exists():
        rag_by_claim = json.loads(Path(rag_hits_path).read_text(encoding="utf-8"))

    dest = Path(out_dir)
    packets_dir = dest / "evidence_packets"
    packets_dir.mkdir(parents=True, exist_ok=True)

    # Copy any pre-generated figures into release `figures/`
    figures_manifest: list[dict[str, str]] = []
    if figures_dir and Path(figures_dir).exists():
        dst_figs = dest / "figures"
        dst_figs.mkdir(parents=True, exist_ok=True)
        captions = narrative.get("figure_captions") or {}
        for img in sorted(Path(figures_dir).glob("*.png")):
            if img.resolve() != (dst_figs / img.name).resolve():
                shutil.copy2(img, dst_figs / img.name)
            figures_manifest.append(
                {
                    "filename": img.name,
                    "caption": captions.get(img.name, img.stem.replace("_", " ").title()),
                }
            )

    # 1. Render per-claim Evidence Packets + Index
    index_lines = [
        "# Evidence Packets Index",
        "",
        "| Claim ID | Theme | Origin | Confidence Tier | Full Claim | Packet |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    claims = ledger.get("claims", {})
    for cid in sorted(claims):
        c = claims[cid]
        packet_md = _render_evidence_packet(
            cid, c, ledger, studies_audit, rag_hits=rag_by_claim.get(cid)
        )
        (packets_dir / f"{cid}.md").write_text(packet_md, encoding="utf-8")
        badge = ORIGIN_BADGES.get(str(c.get("origin_tag", "")), "")
        tier = TIER_LABELS.get(str(c.get("tier", "")), str(c.get("tier", "")))
        index_lines.append(
            f"| `{cid}` | {c.get('theme', '')} | {badge} | **{tier}** | "
            f"{str(c['claim']).replace('|', '/')} | [{cid}.md](evidence_packets/{cid}.md) |"
        )
    index_path = dest / "EVIDENCE_PACKETS_INDEX.md"
    index_path.write_text("\n".join(index_lines) + "\n", encoding="utf-8")

    # 2. Render Master Brief
    brief_md = _render_master_brief(ledger, studies_audit, narrative, figures_manifest)
    brief_path = dest / f"{brief_stem}.md"
    brief_path.write_text(brief_md, encoding="utf-8")

    # 3. Optional DOCX + ZIP
    docx_path: Path | None = None
    if build_docx:
        docx_path = compile_docx(brief_path, dest / f"{brief_stem}.docx")

    zip_path: Path | None = None
    if zip_out:
        zip_path = build_release_zip(dest, zip_out)

    return {
        "ok": True,
        "out_dir": str(dest),
        "brief_md": str(brief_path),
        "index_md": str(index_path),
        "n_packets": len(claims),
        "n_figures": len(figures_manifest),
        "docx": str(docx_path) if docx_path else None,
        "zip": str(zip_path) if zip_path else None,
    }
