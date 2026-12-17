"""Question-anchored argument hierarchy, orphan audit, and writer blueprint compiler.

Sits cleanly between a flat verified YAML ledger (`facts`, `studies`, `claims`, `critiques`)
and manuscript drafting. Treats the **Question** — not a loose claim or study ID — as the
fundamental unit of scientific work:

  1. Organizes questions into a dependency hierarchy (`depends_on` / `parent_id`), yielding
     a deterministic topological presentation order (no forward-reference surprises).
  2. Audits every question's argument strength (`settled` questions cannot lean on quarantined
     studies, retracted/withheld claims, or claims with unresolved pivotal critiques).
  3. Exposes **orphaned** active claims and facts not anchored to any question or explicit
     supplement inventory, preventing context-free data dumps in main prose.
  4. Compiles a structured `ARGUMENT_OUTLINE.md` blueprint (Context -> Approach -> Strong
     Results -> Weak/Limits -> Still Unknown & Significance) to anchor fresh narrative writing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from exoskeleton.audit import is_claim_quarantined, is_study_quarantined

VALID_ANSWER_STATUSES = {
    "settled",
    "directional",
    "contested_in_silico",
    "empirical_gap",
}


def _as_str_list(val: Any) -> list[str]:
    if val is None:
        return []
    if isinstance(val, str):
        s = val.strip()
        return [s] if s else []
    if isinstance(val, list):
        return [str(x).strip() for x in val if str(x).strip()]
    return [str(val).strip()]


def load_questions(questions_yaml: Path | str) -> dict[str, Any]:
    """Load `questions.yaml` into `{"questions": {qid: dict}, "supplement_ids": list[str], "meta": dict}`."""
    path = Path(questions_yaml)
    if not path.is_file():
        raise FileNotFoundError(f"Questions file does not exist: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if isinstance(raw, list):
        items = raw
        supplement_ids: list[str] = []
        meta: dict[str, Any] = {}
    elif isinstance(raw, dict):
        items = raw.get("questions") or []
        supplement_ids = _as_str_list(raw.get("supplement_ids"))
        meta = {k: v for k, v in raw.items() if k not in ("questions", "supplement_ids")}
    else:
        raise ValueError(f"{path}: expected mapping or list of questions")

    if not isinstance(items, list):
        raise ValueError(f"{path}: 'questions' must be a list")

    questions: dict[str, dict[str, Any]] = {}
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError(f"{path}: question #{idx + 1} must be a mapping")
        qid = str(item.get("question_id") or "").strip()
        qtext = str(item.get("question") or "").strip()
        if not qid:
            raise ValueError(f"{path}: question #{idx + 1} missing 'question_id'")
        if not qtext:
            raise ValueError(f"{path}: question '{qid}' missing non-empty 'question'")
        if qid in questions:
            raise ValueError(f"{path}: duplicate question_id '{qid}'")
        questions[qid] = dict(item)

    return {
        "questions": questions,
        "supplement_ids": supplement_ids,
        "meta": meta,
    }


def _topological_order(questions: dict[str, dict[str, Any]]) -> tuple[list[str], list[str]]:
    """Return `(ordered_qids, cycle_qids)` using Kahn's algorithm preserving declared YAML order on ties."""
    declared = list(questions.keys())
    pos = {qid: i for i, qid in enumerate(declared)}
    indeg: dict[str, int] = {qid: 0 for qid in declared}
    adj: dict[str, list[str]] = {qid: [] for qid in declared}

    for qid, q in questions.items():
        prereqs: list[str] = []
        parent = str(q.get("parent_id") or "").strip()
        if parent and parent in questions and parent != qid:
            prereqs.append(parent)
        for dep in _as_str_list(q.get("depends_on")):
            if dep in questions and dep != qid and dep not in prereqs:
                prereqs.append(dep)
        for p in prereqs:
            adj[p].append(qid)
            indeg[qid] += 1

    ready = sorted([qid for qid, d in indeg.items() if d == 0], key=lambda x: pos[x])
    order: list[str] = []
    while ready:
        cur = ready.pop(0)
        order.append(cur)
        for nxt in adj[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                ready.append(nxt)
                ready.sort(key=lambda x: pos[x])

    cycle_qids = [qid for qid in declared if qid not in order]
    return order, cycle_qids


def validate_questions(
    questions_doc: dict[str, Any],
    ledger: dict[str, dict[str, dict[str, Any]]],
    studies_audit: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Audit question hierarchy for referential integrity, DAG order, strength inflation, and orphaned ledger items."""
    questions: dict[str, dict[str, Any]] = questions_doc.get("questions") or {}
    supplement_ids = set(_as_str_list(questions_doc.get("supplement_ids")))
    audit_by_id = studies_audit or {}

    facts = ledger.get("facts") or {}
    studies = ledger.get("studies") or {}
    claims = ledger.get("claims") or {}
    critiques = ledger.get("critiques") or {}
    all_known_ids = set(facts) | set(studies) | set(claims) | set(critiques)

    # Identify claims/studies with open pivotal critiques
    open_piv_claim_ids: set[str] = set()
    open_piv_study_ids: set[str] = set()
    for cr in critiques.values():
        if str(cr.get("severity") or "").strip().lower() == "pivotal" and str(cr.get("status") or "").strip().lower() == "open":
            for t in _as_str_list(cr.get("targets")):
                if t in claims:
                    open_piv_claim_ids.add(t)
                if t in studies:
                    open_piv_study_ids.add(t)

    errors: list[str] = []
    warnings: list[str] = []
    anchored_ids: set[str] = set(supplement_ids)

    for sid in sorted(supplement_ids):
        if sid not in all_known_ids:
            errors.append(f"supplement_ids: unknown ledger ID '{sid}'")

    for qid, q in questions.items():
        parent = str(q.get("parent_id") or "").strip()
        if parent:
            if parent == qid:
                errors.append(f"Question {qid}: parent_id cannot reference itself")
            elif parent not in questions:
                errors.append(f"Question {qid}: unknown parent_id '{parent}'")

        for dep in _as_str_list(q.get("depends_on")):
            if dep == qid:
                errors.append(f"Question {qid}: depends_on cannot reference itself")
            elif dep not in questions:
                errors.append(f"Question {qid}: unknown depends_on '{dep}'")

        status = str(q.get("answer_status") or "").strip().lower()
        if status and status not in VALID_ANSWER_STATUSES:
            errors.append(
                f"Question {qid}: invalid answer_status '{status}' "
                f"(valid: {sorted(VALID_ANSWER_STATUSES)})"
            )

        strong = _as_str_list(q.get("evidence_strong"))
        weak = _as_str_list(q.get("evidence_weak_or_quarantined"))
        anchored_ids.update(strong)
        anchored_ids.update(weak)

        for eid in strong:
            if eid not in all_known_ids:
                errors.append(f"Question {qid}: unknown evidence_strong ID '{eid}'")
                continue
            if eid in studies:
                if is_study_quarantined(audit_by_id.get(eid, {})) or eid in open_piv_study_ids:
                    errors.append(
                        f"Question {qid}: quarantined/blocked study '{eid}' placed in evidence_strong "
                        f"(move to evidence_weak_or_quarantined)"
                    )
            if eid in claims:
                cl = claims[eid]
                tier = str(cl.get("tier") or "").strip().lower()
                if tier in ("retracted", "exploratory_withheld") or is_claim_quarantined(cl, audit_by_id):
                    errors.append(
                        f"Question {qid}: quarantined/retracted claim '{eid}' (tier={tier}) placed in evidence_strong"
                    )
                elif eid in open_piv_claim_ids and status == "settled":
                    errors.append(
                        f"Question {qid}: settled question relies on claim '{eid}' with open pivotal critique"
                    )

        for eid in weak:
            if eid not in all_known_ids:
                errors.append(f"Question {qid}: unknown evidence_weak_or_quarantined ID '{eid}'")

        if status == "settled" and not strong:
            errors.append(
                f"Question {qid}: marked 'settled' but has no evidence_strong anchors"
            )

        # Soft scaffolding completeness warnings (non-caging)
        if not str(q.get("known_before") or "").strip():
            warnings.append(f"Question {qid}: missing 'known_before' (what was already established vs. unknown)")
        if not str(q.get("approach") or "").strip():
            warnings.append(f"Question {qid}: missing 'approach' (conceptual method / competing hypotheses)")
        if not str(q.get("still_unknown") or "").strip():
            warnings.append(f"Question {qid}: missing 'still_unknown' (explicit remaining uncertainty or 'None')")

    presentation_order, cycle_qids = _topological_order(questions)
    if cycle_qids:
        errors.append(f"Question dependency cycle detected involving: {', '.join(cycle_qids)}")

    # Orphan detection: active non-quarantined claims & all primary facts should be anchored or placed in supplement_ids
    orphan_claims = sorted(
        cid
        for cid, cl in claims.items()
        if cid not in anchored_ids
        and str(cl.get("tier") or "").strip().lower() not in ("retracted", "exploratory_withheld")
    )
    orphan_facts = sorted(fid for fid in facts if fid not in anchored_ids)

    return {
        "ok": len(errors) == 0,
        "question_count": len(questions),
        "presentation_order": presentation_order,
        "cycle_qids": cycle_qids,
        "orphan_claims": orphan_claims,
        "orphan_facts": orphan_facts,
        "errors": errors,
        "warnings": warnings,
    }


def _describe_anchor(eid: str, ledger: dict[str, dict[str, dict[str, Any]]], audit_by_id: dict[str, dict[str, Any]]) -> str:
    facts = ledger.get("facts") or {}
    claims = ledger.get("claims") or {}
    studies = ledger.get("studies") or {}
    critiques = ledger.get("critiques") or {}

    if eid in claims:
        cl = claims[eid]
        tier = cl.get("tier", "unspecified")
        headline = str(cl.get("headline") or cl.get("claim") or "").strip()
        return f"**`{eid}`** *(claim · `{tier}`)*: {headline}"
    if eid in facts:
        fa = facts[eid]
        val = fa.get("value")
        unit = fa.get("unit") or ""
        desc = str(fa.get("statement") or fa.get("description") or fa.get("metric") or fa.get("label") or "").strip()
        val_str = f"{val} {unit}".strip() if val is not None else ""
        return f"**`{eid}`** *(primary fact)*: {desc}" + (f" (`{val_str}`)" if val_str else "")
    if eid in studies:
        st = studies[eid]
        aud = audit_by_id.get(eid, {})
        adm = aud.get("study_admission") or st.get("status") or "registered"
        qtag = " · QUARANTINED" if is_study_quarantined(aud) else ""
        title = str(st.get("title") or st.get("description") or st.get("focus") or "").strip()
        return f"**`{eid}`** *(study · `{adm}`{qtag})*" + (f": {title}" if title else "")
    if eid in critiques:
        cr = critiques[eid]
        sev = cr.get("severity", "")
        st = cr.get("status", "")
        summ = str(cr.get("summary") or "").strip()
        return f"**`{eid}`** *(critique · `{sev}`/`{st}`)*: {summ}"
    return f"**`{eid}`**"


def compile_argument_outline(
    questions_doc: dict[str, Any],
    ledger: dict[str, dict[str, dict[str, Any]]],
    studies_audit: dict[str, dict[str, Any]] | None = None,
    validation: dict[str, Any] | None = None,
) -> str:
    """Compile an ordered, pre-audited writer blueprint (`ARGUMENT_OUTLINE.md`) from `questions.yaml` + ledger."""
    val = validation if validation is not None else validate_questions(questions_doc, ledger, studies_audit)
    questions: dict[str, dict[str, Any]] = questions_doc.get("questions") or {}
    supplement_ids = _as_str_list(questions_doc.get("supplement_ids"))
    audit_by_id = studies_audit or {}
    meta = questions_doc.get("meta") or {}

    title = str(meta.get("title") or "Question-Anchored Scientific Argument Blueprint").strip()
    lines: list[str] = [
        f"# {title}",
        "",
        "*(Auto-compiled pre-write blueprint from `questions.yaml` + verified ledger. Recommended "
        "monograph layout: **Part I: Executive Summary, Dependency Map & Decision Playbook** -> "
        "**Part II: One Self-Contained Chapter per Top-Level Question** in the topological order "
        "below, followed by optional **Cross-Study Meta-Analysis / Evidence Timeline** and "
        "**Research Roadmap** chapters -> **Part III: Technical Supplement & Forensic Appendices**. "
        "Use purposeful inline comparison tables and figures to anchor each chapter's argument, "
        "keep `Strong Evidence Anchors` in the Main Paper, and route `Weak / Quarantined Evidence` "
        "and forensic micro-receipts to Limits & Technical Supplement.)*",
        "",
        "## Pre-Write Audit Summary",
        f"- **Questions in dependency order ({val['question_count']}):** `{' -> '.join(val['presentation_order'])}`",
        f"- **Validation status:** `{'PASS' if val['ok'] else 'FAIL'}` (errors={len(val['errors'])}, warnings={len(val['warnings'])})",
        f"- **Orphaned active claims:** {len(val['orphan_claims'])}" + (f" (`{', '.join(val['orphan_claims'])}`)" if val["orphan_claims"] else " *(none)*"),
        f"- **Orphaned primary facts:** {len(val['orphan_facts'])}" + (f" (`{', '.join(val['orphan_facts'])}`)" if val["orphan_facts"] else " *(none)*"),
        "",
    ]

    if val["errors"]:
        lines.append("### Blocking Validation Errors")
        for err in val["errors"]:
            lines.append(f"- **ERROR:** {err}")
        lines.append("")

    order = val["presentation_order"] + [q for q in questions if q not in val["presentation_order"]]
    for idx, qid in enumerate(order, start=1):
        q = questions[qid]
        parent = str(q.get("parent_id") or "").strip()
        deps = _as_str_list(q.get("depends_on"))
        status = str(q.get("answer_status") or "unspecified").strip()
        heading_lvl = "###" if parent else "##"

        lines.append(f"{heading_lvl} {idx}. {qid}: {q['question']}")
        meta_bits = [f"**Epistemic Status:** `{status}`"]
        if parent:
            meta_bits.append(f"**Parent:** `{parent}`")
        if deps:
            meta_bits.append(f"**Builds On:** `{', '.join(deps)}`")
        lines.append(" · ".join(meta_bits))
        lines.append("")

        if str(q.get("why_it_matters") or "").strip():
            lines.append(f"- **Why It Matters (Decision Stakes):** {str(q['why_it_matters']).strip()}")
        if str(q.get("known_before") or "").strip():
            lines.append(f"- **1. Context & Known Frontier (Before Our Work):** {str(q['known_before']).strip()}")
        if str(q.get("approach") or "").strip():
            lines.append(f"- **2. Approach & Competing Hypotheses (Plain English):** {str(q['approach']).strip()}")

        strong = _as_str_list(q.get("evidence_strong"))
        lines.append("- **3. Strong Evidence Anchors (Main Paper Results):**")
        if strong:
            for eid in strong:
                lines.append(f"  - {_describe_anchor(eid, ledger, audit_by_id)}")
        else:
            lines.append("  - *(None — frame strictly as an open empirical/modeling question, never a settled result.)*")

        weak = _as_str_list(q.get("evidence_weak_or_quarantined"))
        if weak:
            lines.append("- **4. Weak / Quarantined Evidence (Limits & Technical Supplement Only — Do Not Promote):**")
            for eid in weak:
                lines.append(f"  - {_describe_anchor(eid, ledger, audit_by_id)}")

        if str(q.get("answer_summary") or "").strip():
            lines.append(f"- **5. Core Answer & Interpretation:** {str(q['answer_summary']).strip()}")
        if str(q.get("still_unknown") or "").strip():
            lines.append(f"- **Still Unknown / Flip Triggers:** {str(q['still_unknown']).strip()}")
        visuals = _as_str_list(q.get("visual_elements"))
        if visuals:
            lines.append(f"- **Planned Visual Elements (Figures & Tables):** {'; '.join(visuals)}")
        unlocks = _as_str_list(q.get("unlocks"))
        if unlocks:
            lines.append(f"- **Unlocks Next:** {', '.join(unlocks)}")
        lines.append("")

    if supplement_ids or val["orphan_claims"] or val["orphan_facts"]:
        lines.append("## Technical Supplement & Unanchored Inventory")
        if supplement_ids:
            lines.append("- **Explicitly Routed to Technical Supplement:**")
            for eid in supplement_ids:
                lines.append(f"  - {_describe_anchor(eid, ledger, audit_by_id)}")
        if val["orphan_claims"]:
            lines.append("- **Unanchored Active Claims (Attach to a Question, Route to Supplement, or Drop):**")
            for cid in val["orphan_claims"]:
                lines.append(f"  - {_describe_anchor(cid, ledger, audit_by_id)}")
        if val["orphan_facts"]:
            lines.append("- **Unanchored Primary Facts (Attach to a Question, Route to Supplement, or Drop):**")
            for fid in val["orphan_facts"]:
                lines.append(f"  - {_describe_anchor(fid, ledger, audit_by_id)}")
        lines.append("")

    return "\n".join(lines).strip() + "\n"
