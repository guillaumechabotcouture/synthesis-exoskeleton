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

import heapq
import re
import sqlite3
from collections import defaultdict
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
_ACTIVE_PIVOTAL_STATUSES = {"open", "dissent", "evidence_limited"}
_PRECEDENT_STOPWORDS = frozenset(
    {
        "about", "across", "after", "against", "alongside", "already", "also", "among",
        "before", "between", "build", "builds", "cannot", "clear", "compare", "compared",
        "could", "current", "data", "decision", "decisions", "does", "each", "evidence",
        "first", "from", "have", "into", "known", "large", "main", "make", "matter",
        "model", "models", "more", "most", "must", "need", "only", "other", "over",
        "policy", "question", "real", "remaining", "results", "should", "still", "study",
        "studies", "than", "that", "their", "them", "then", "these", "this", "those",
        "under", "unknown", "using", "versus", "what", "when", "where", "which", "while",
        "with", "without", "would", "year", "years",
    }
)


def _as_text(val: Any) -> str:
    """Safely convert YAML scalar to collapsed single-line text without losing YAML 1.1 `Yes`/`No` booleans."""
    if val is None:
        return ""
    if isinstance(val, bool):
        return "Yes" if val else "No"
    return " ".join(str(val).split())


def _as_str_list(val: Any) -> list[str]:
    if val is None:
        return []
    if isinstance(val, str):
        s = val.strip()
        return [s] if s else []
    if isinstance(val, list):
        return [str(x).strip() for x in val if x is not None and str(x).strip()]
    return [str(val).strip()]


def load_questions(questions_yaml: Path | str) -> dict[str, Any]:
    """Load `questions.yaml` into `{"questions": {qid: dict}, "supplement_ids": list[str], "meta": dict}`."""
    path = Path(questions_yaml)
    if not path.is_file():
        raise FileNotFoundError(f"Questions file does not exist: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if raw is None:
        raise ValueError(f"{path}: empty YAML file (expected mapping with 'questions' or non-empty list)")
    if isinstance(raw, list):
        items = raw
        supplement_ids: list[str] = []
        meta: dict[str, Any] = {}
    elif isinstance(raw, dict):
        if "questions" not in raw:
            raise ValueError(f"{path}: mapping must contain a 'questions' key")
        items = raw["questions"]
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
        raw_qid = item.get("question_id")
        raw_qtext = item.get("question")
        if raw_qid is None or isinstance(raw_qid, bool):
            raise ValueError(f"{path}: question #{idx + 1} missing valid 'question_id'")
        if raw_qtext is None or isinstance(raw_qtext, bool):
            raise ValueError(f"{path}: question '{raw_qid}' missing valid 'question'")
        qid = str(raw_qid).strip()
        qtext = str(raw_qtext).strip()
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
    """Return `(ordered_qids, cycle_qids)` using a declaration-ordered min-heap.

    Only true cycle members (not downstream blocked descendants) are returned in `cycle_qids`.
    """
    declared = list(questions.keys())
    pos = {qid: i for i, qid in enumerate(declared)}
    indeg: dict[str, int] = {qid: 0 for qid in declared}
    adj: dict[str, list[str]] = {qid: [] for qid in declared}
    preds: dict[str, set[str]] = {qid: set() for qid in declared}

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
            preds[qid].add(p)
            indeg[qid] += 1

    # Group sub-questions contiguously beneath their root parent whenever dependencies permit
    def _root_ancestor(qid: str) -> str:
        seen: set[str] = {qid}
        cur = qid
        while True:
            parent = str(questions[cur].get("parent_id") or "").strip()
            if not parent or parent not in questions or parent in seen:
                return cur
            seen.add(parent)
            cur = parent

    def _sort_key(qid: str) -> tuple[int, int]:
        return (pos[_root_ancestor(qid)], pos[qid])

    heap: list[tuple[tuple[int, int], str]] = [(_sort_key(qid), qid) for qid, d in indeg.items() if d == 0]
    heapq.heapify(heap)
    order: list[str] = []
    ordered_set: set[str] = set()
    while heap:
        _, cur = heapq.heappop(heap)
        order.append(cur)
        ordered_set.add(cur)
        for nxt in adj[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                heapq.heappush(heap, (_sort_key(nxt), nxt))

    # Peel out-degree-0 blocked descendants from the remaining subgraph so only real cycle nodes remain
    rem = {qid for qid in declared if qid not in ordered_set}
    if rem:
        outdeg = {u: sum(1 for v in adj[u] if v in rem) for u in rem}
        peel = [u for u, d in outdeg.items() if d == 0]
        while peel:
            u = peel.pop()
            if u not in rem:
                continue
            rem.remove(u)
            for p in preds[u]:
                if p in rem:
                    outdeg[p] -= 1
                    if outdeg[p] == 0:
                        peel.append(p)
    cycle_qids = [qid for qid in declared if qid in rem]
    return order, cycle_qids


def _is_claim_inactive(cl: dict[str, Any]) -> bool:
    tier = str(cl.get("tier") or "").strip().lower()
    return tier in ("retracted", "exploratory_withheld") or bool(str(cl.get("superseded_by") or "").strip())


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

    # Match ledger.py: active pivotal critiques span open / dissent / evidence_limited
    open_piv_claim_ids: set[str] = set()
    open_piv_study_ids: set[str] = set()
    for cr in critiques.values():
        sev = str(cr.get("severity") or "").strip().lower()
        st = str(cr.get("status") or "open").strip().lower()
        if sev == "pivotal" and st in _ACTIVE_PIVOTAL_STATUSES:
            for t in _as_str_list(cr.get("targets")):
                if t in claims:
                    open_piv_claim_ids.add(t)
                if t in studies:
                    open_piv_study_ids.add(t)

    # Propagate active pivotal study critiques to model-only claims (mirroring ledger.py:305-316)
    indirect_piv_claim_ids: set[str] = set()
    for cid, cl in claims.items():
        if _as_str_list(cl.get("supported_by_facts")):
            continue
        sup_studies = _as_str_list(cl.get("supported_by_studies"))
        if sup_studies and any(sid in open_piv_study_ids for sid in sup_studies):
            indirect_piv_claim_ids.add(cid)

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

        raw_status = q.get("answer_status")
        if raw_status is None:
            status = ""
        elif not isinstance(raw_status, str):
            errors.append(
                f"Question {qid}: invalid non-string answer_status {raw_status!r} "
                f"(valid: {sorted(VALID_ANSWER_STATUSES)})"
            )
            status = ""
        else:
            status = raw_status.strip().lower()
            if status and status not in VALID_ANSWER_STATUSES:
                errors.append(
                    f"Question {qid}: invalid answer_status '{status}' "
                    f"(valid: {sorted(VALID_ANSWER_STATUSES)})"
                )

        strong = _as_str_list(q.get("evidence_strong"))
        weak = _as_str_list(q.get("evidence_weak_or_quarantined"))
        anchored_ids.update(strong)
        anchored_ids.update(weak)

        valid_settled_anchors = 0
        for eid in strong:
            if eid not in all_known_ids:
                errors.append(f"Question {qid}: unknown evidence_strong ID '{eid}'")
                continue
            if eid in facts:
                valid_settled_anchors += 1
            elif eid in studies:
                if eid not in audit_by_id:
                    warnings.append(
                        f"Question {qid}: study '{eid}' in evidence_strong has no entry in studies_audit "
                        f"(quarantine status unverified)"
                    )
                if is_study_quarantined(audit_by_id.get(eid, {})) or eid in open_piv_study_ids:
                    errors.append(
                        f"Question {qid}: quarantined/blocked study '{eid}' placed in evidence_strong "
                        f"(move to evidence_weak_or_quarantined)"
                    )
                else:
                    valid_settled_anchors += 1
            elif eid in claims:
                cl = claims[eid]
                tier = str(cl.get("tier") or "").strip().lower()
                if _is_claim_inactive(cl) or is_claim_quarantined(cl, audit_by_id):
                    errors.append(
                        f"Question {qid}: inactive/quarantined/superseded claim '{eid}' "
                        f"(tier={tier}) placed in evidence_strong"
                    )
                elif status == "settled" and (eid in open_piv_claim_ids or eid in indirect_piv_claim_ids):
                    errors.append(
                        f"Question {qid}: settled question relies on claim '{eid}' "
                        f"blocked by an active pivotal critique"
                    )
                else:
                    valid_settled_anchors += 1
            elif eid in critiques and status == "settled":
                errors.append(
                    f"Question {qid}: critique ID '{eid}' cannot serve as evidence_strong for a settled question"
                )

        for eid in weak:
            if eid not in all_known_ids:
                errors.append(f"Question {qid}: unknown evidence_weak_or_quarantined ID '{eid}'")

        if status == "settled":
            if not strong:
                errors.append(
                    f"Question {qid}: marked 'settled' but has no evidence_strong anchors"
                )
            elif valid_settled_anchors == 0:
                errors.append(
                    f"Question {qid}: marked 'settled' but has no eligible evidence_strong anchors"
                )

        # Soft scaffolding completeness warnings (non-caging; preserves YAML 1.1 `No` via _as_text)
        if not _as_text(q.get("known_before")):
            warnings.append(f"Question {qid}: missing 'known_before' (what was already established vs. unknown)")
        if not _as_text(q.get("approach")):
            warnings.append(f"Question {qid}: missing 'approach' (conceptual method / competing hypotheses)")
        if not _as_text(q.get("still_unknown")):
            warnings.append(f"Question {qid}: missing 'still_unknown' (explicit remaining uncertainty or 'None')")

    presentation_order, cycle_qids = _topological_order(questions)
    if cycle_qids:
        errors.append(f"Question dependency cycle detected involving: {', '.join(cycle_qids)}")

    # Orphan detection: active non-quarantined, non-superseded claims & all primary facts
    orphan_claims = sorted(
        cid
        for cid, cl in claims.items()
        if cid not in anchored_ids
        and not _is_claim_inactive(cl)
        and not is_claim_quarantined(cl, audit_by_id)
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


def retrieve_question_precedents(
    questions_doc: dict[str, Any],
    rag_db_path: Path | str,
    *,
    top_k: int = 5,
) -> dict[str, list[dict[str, Any]]]:
    """Query a local SQLite FTS5 literature corpus (`papers` or `docs` + `chunks`/`chunks_fts`) per question.

    Surfaces top matching prior papers for each question so writers reconcile new findings
    against existing modeling/literature precedents rather than overlooking corpus prior art.
    """
    db_p = Path(rag_db_path)
    if not db_p.is_file():
        raise FileNotFoundError(f"RAG corpus SQLite database does not exist: {db_p}")

    questions: dict[str, dict[str, Any]] = questions_doc.get("questions") or {}
    con = sqlite3.connect(str(db_p))
    try:
        cur = con.cursor()
        tables = {r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        if "chunks_fts" not in tables or "chunks" not in tables:
            return {qid: [] for qid in questions}

        meta_tbl = "papers" if "papers" in tables else ("docs" if "docs" in tables else None)
        chunk_cols = {r[1] for r in cur.execute("PRAGMA table_info(chunks)").fetchall()}
        id_col = "chunk_id" if "chunk_id" in chunk_cols else "rowid"
        doc_fk = "doc_id" if "doc_id" in chunk_cols else ("paper_id" if "paper_id" in chunk_cols else None)
        has_is_ref = "is_references" in chunk_cols
        if not doc_fk:
            return {qid: [] for qid in questions}

        chunk_meta: dict[int, tuple[Any, bool]] = {}
        ref_sel = "is_references" if has_is_ref else "0"
        for cid, did, is_ref in cur.execute(f"SELECT {id_col}, {doc_fk}, {ref_sel} FROM chunks").fetchall():
            chunk_meta[int(cid)] = (did, bool(is_ref))

        docs_by_id: dict[Any, dict[str, Any]] = {}
        if meta_tbl:
            mcols = {r[1] for r in cur.execute(f"PRAGMA table_info({meta_tbl})").fetchall()}
            pk = "doc_id" if "doc_id" in mcols else ("paper_id" if "paper_id" in mcols else "id")
            want = [c for c in (pk, "year", "first_author", "journal", "title", "doi", "pmid", "source") if c in mcols]
            for row in cur.execute(f"SELECT {', '.join(want)} FROM {meta_tbl}").fetchall():
                rec = dict(zip(want, row))
                docs_by_id[rec[pk]] = rec

        out: dict[str, list[dict[str, Any]]] = {}
        for qid, q in questions.items():
            raw_text = " ".join(
                _as_text(q.get(k)) for k in ("question", "known_before", "approach")
            )
            toks: list[str] = []
            seen_tok: set[str] = set()
            for w in re.findall(r"[A-Za-z][A-Za-z0-9_-]{3,}", raw_text.lower()):
                clean_w = w.strip("_-")
                if len(clean_w) >= 4 and clean_w not in _PRECEDENT_STOPWORDS and clean_w not in seen_tok:
                    seen_tok.add(clean_w)
                    toks.append(clean_w)
            if not toks:
                out[qid] = []
                continue
            fts_q = " OR ".join(f'"{t}"' for t in toks[:14])
            try:
                hits = cur.execute(
                    "SELECT rowid, bm25(chunks_fts) FROM chunks_fts WHERE chunks_fts MATCH ? LIMIT 400",
                    (fts_q,),
                ).fetchall()
            except sqlite3.OperationalError:
                out[qid] = []
                continue

            by_doc: dict[Any, list[float]] = defaultdict(list)
            for rowid, sc in hits:
                cm = chunk_meta.get(int(rowid))
                if cm is None:
                    continue
                did, is_ref = cm
                if is_ref:
                    continue
                by_doc[did].append(float(sc))

            ranked = sorted(by_doc.items(), key=lambda kv: (min(kv[1]), -len(kv[1])))[: max(1, int(top_k))]
            items: list[dict[str, Any]] = []
            for did, scores in ranked:
                meta = docs_by_id.get(did, {"doc_id": did})
                items.append(
                    {
                        "doc_id": did,
                        "year": meta.get("year"),
                        "first_author": meta.get("first_author") or "",
                        "journal": meta.get("journal") or "",
                        "title": meta.get("title") or str(meta.get("source") or did),
                        "doi": meta.get("doi") or "",
                        "pmid": meta.get("pmid") or "",
                        "matched_chunks": len(scores),
                    }
                )
            out[qid] = items
        return out
    finally:
        con.close()


def compile_argument_outline(
    questions_doc: dict[str, Any],
    ledger: dict[str, dict[str, dict[str, Any]]],
    studies_audit: dict[str, dict[str, Any]] | None = None,
    validation: dict[str, Any] | None = None,
    precedents_by_qid: dict[str, list[dict[str, Any]]] | None = None,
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
        "Five reusable scientific-writing principles: (1) design the reader's sequence of "
        "understanding — introduce jargon/conventions at the moment of need rather than upfront dumps; "
        "(2) give each sentence one principal intellectual task (given context first, new insight at "
        "the end); (3) give every quantitative result one primary home — tables answer 'how much', "
        "while prose explains 'why it matters' and 'what could change the answer' instead of reading "
        "tables aloud; (4) match rhetorical verbs to evidential strength ('measured' vs. 'projected' vs. "
        "'compatible with'); and (5) translate internal pipeline machinery into reader-facing "
        "explanations while routing `Weak / Quarantined Evidence` and forensic micro-receipts to "
        "Limits & Technical Supplement.)*",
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
    last_top_qid: str | None = None
    for idx, qid in enumerate(order, start=1):
        q = questions[qid]
        parent = str(q.get("parent_id") or "").strip()
        deps = _as_str_list(q.get("depends_on"))
        status = str(q.get("answer_status") or "unspecified").strip()
        if parent and parent == last_top_qid:
            heading_lvl = "###"
            title_suffix = ""
        elif parent:
            heading_lvl = "##"
            title_suffix = f" *(sub-question of `{parent}`)*"
            last_top_qid = qid
        else:
            heading_lvl = "##"
            title_suffix = ""
            last_top_qid = qid

        lines.append(f"{heading_lvl} {idx}. {qid}: {_as_text(q['question'])}{title_suffix}")
        meta_bits = [f"**Epistemic Status:** `{status}`"]
        if parent:
            meta_bits.append(f"**Parent:** `{parent}`")
        if deps:
            meta_bits.append(f"**Builds On:** `{', '.join(deps)}`")
        lines.append(" · ".join(meta_bits))
        lines.append("")

        if _as_text(q.get("why_it_matters")):
            lines.append(f"- **Why It Matters (Decision Stakes):** {_as_text(q.get('why_it_matters'))}")
        if _as_text(q.get("known_before")):
            lines.append(f"- **1. Context & Known Frontier (Before Our Work):** {_as_text(q.get('known_before'))}")
        if _as_text(q.get("approach")):
            lines.append(f"- **2. Approach & Competing Hypotheses (Plain English):** {_as_text(q.get('approach'))}")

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

        if _as_text(q.get("answer_summary")):
            lines.append(f"- **5. Core Answer & Interpretation:** {_as_text(q.get('answer_summary'))}")
        if _as_text(q.get("still_unknown")):
            lines.append(f"- **Still Unknown / Flip Triggers:** {_as_text(q.get('still_unknown'))}")
        declared_precs = _as_str_list(q.get("prior_precedents"))
        if declared_precs:
            lines.append(f"- **Declared Prior Precedents to Reconcile:** {'; '.join(declared_precs)}")
        if precedents_by_qid and precedents_by_qid.get(qid):
            lines.append("- **Auto-Retrieved Corpus Precedents (Check Agreement / Disagreement Before Drafting):**")
            for pr in precedents_by_qid[qid]:
                yr = f" ({pr['year']})" if pr.get("year") else ""
                auth = pr.get("first_author") or "Unknown"
                jour = f" *{pr['journal']}*" if pr.get("journal") else ""
                doi_s = f" · DOI `{pr['doi']}`" if pr.get("doi") else ""
                lines.append(f"  - **{auth}{yr}**{jour}: {pr['title']}{doi_s}")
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
