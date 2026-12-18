"""External Adversarial Literature & Precedent Recall Gate.

Internal synthesis auditors (ledger validators, code/physics reviewers, closed-context
critics, and local-corpus RAG) verify internal consistency against what is already in the
workspace. They systematically miss five external failure classes:

  1. ``precedent_novelty`` — universal-negative or priority claims ("first", "zero",
     "no published", "none", "untested") whose counterexamples live outside the local corpus.
  2. ``recent_readout_staleness`` — empirical anchors citing older trials, surveillance
     benchmarks, or pending/ongoing clinical or field readouts superseded in the last 2 years.
  3. ``empirical_inversion`` — modeled decision thresholds, break-even gates, and policy
     directives that real-world cohort or field evidence may attenuate or invert.
  4. ``primary_source_fidelity`` — high-leverage quantitative external citations prone to
     denominator/metric drift across synthesis hops (baseline vs. acquired, incremental vs.
     absolute, comparator scope).
  5. ``field_agenda_obsolescence`` — recommended follow-up empirical studies, pilots, or
     "still unknown" gaps that recent external publications have already answered.

This module provides:
  - ``plan_lit_audit(...)``: deterministic, offline planner generating
    ``lit_audit_plan.json`` + human-readable ``lit_audit_prompts.md``.
  - ``init_lit_audit_log(...)``: scaffolds an editable ``lit_audit_log.yaml`` from a plan.
  - ``run_lit_audit_edison(...)``: optional live runner (lazily imports ``edison_client``
    only when invoked) with per-query disk caching (``<id>.json`` + ``<id>.md``).
  - ``check_lit_audit_log(...)``: deterministic pre-freeze gate validating that external
    recall queries were executed, remain fresh within ``max_age_days``, and have explicit
    resolution notes or deferral rationales.
"""

from __future__ import annotations

import concurrent.futures
import datetime as _dt
import hashlib
import inspect
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

import yaml

from exoskeleton.ledger import load_ledger
from exoskeleton.questions import load_questions

LIT_AUDIT_FAILURE_CLASSES: tuple[str, ...] = (
    "precedent_novelty",
    "recent_readout_staleness",
    "empirical_inversion",
    "primary_source_fidelity",
    "field_agenda_obsolescence",
)

VALID_LIT_AUDIT_STATUSES: frozenset[str] = frozenset(
    {"validated", "patched", "deferred_with_rationale", "open"}
)

RESOLVED_LIT_AUDIT_STATUSES: frozenset[str] = frozenset(
    {"validated", "patched", "deferred_with_rationale"}
)

FAILURE_CLASS_METADATA: dict[str, dict[str, Any]] = {
    "precedent_novelty": {
        "title": "Precedent & Novelty Claims",
        "job_type": "precedent",
        "recommended_edison_job": "PRECEDENT",
        "why_internal_auditors_miss": (
            "Internal auditors check consistency against the local ledger and local corpus, so "
            "universal-negative or priority claims ('first', 'zero', 'no published', 'none', "
            "'untested') survive whenever counterexamples sit outside the local corpus."
        ),
        "checklist": [
            "Search for any prior empirical, modeling, preprint, or registry precedent predating the claim.",
            "Record exact citations (authors, year, venue, DOI/PMID/URL) for any counterexample.",
            "Classify whether the novelty/absence claim holds, requires scoping, or must be retracted.",
        ],
    },
    "recent_readout_staleness": {
        "title": "Recent Readout & Benchmark Staleness",
        "job_type": "literature_high",
        "recommended_edison_job": "LITERATURE_HIGH",
        "why_internal_auditors_miss": (
            "Local ledgers freeze empirical anchors and 'pending' trials at ingestion time; "
            "without sweeping the latest 2-year literature, newer readouts, revised surveillance "
            "benchmarks, or updated guidelines go undetected."
        ),
        "checklist": [
            "Check peer-reviewed publications, preprints, and official benchmarks from the last 2 years.",
            "Verify whether any pending/interim trial or field readout has published final results.",
            "Compare updated point estimates and uncertainty intervals against the cited anchor.",
        ],
    },
    "empirical_inversion": {
        "title": "Empirical Inversion of Modeled Thresholds & Directives",
        "job_type": "literature_high",
        "recommended_edison_job": "LITERATURE_HIGH",
        "why_internal_auditors_miss": (
            "Internal code and logic auditors verify that model equations match reported outputs, "
            "but cannot detect when real-world cohort, field, or implementation data attenuate "
            "or invert the modeled break-even gate or policy sign."
        ),
        "checklist": [
            "Search for real-world field, cohort, or programmatic evaluations testing the same mechanism.",
            "Test for adherence decay, delivery bottlenecks, heterogeneity, or confounding that flip the gate.",
            "State whether empirical evidence supports, narrows, or inverts the modeled directive.",
        ],
    },
    "primary_source_fidelity": {
        "title": "Primary-Source Quantitative & Denominator Fidelity",
        "job_type": "literature_high",
        "recommended_edison_job": "LITERATURE_HIGH",
        "why_internal_auditors_miss": (
            "Multi-hop summarization often drifts subtle denominator or metric scopes (baseline vs. "
            "acquired, incremental vs. absolute, subgroup vs. full cohort, comparator definition) "
            "while remaining internally consistent across local YAML and prose."
        ),
        "checklist": [
            "Verify the exact point estimate and confidence/uncertainty interval in the primary publication.",
            "Audit denominator scope (full population vs. subgroup; baseline vs. acquired; prevalent vs. incident).",
            "Confirm incremental vs. absolute framing and exact comparator/control arm definition.",
        ],
    },
    "field_agenda_obsolescence": {
        "title": "Field-Agenda & Follow-Up Study Obsolescence",
        "job_type": "literature_high",
        "recommended_edison_job": "LITERATURE_HIGH",
        "why_internal_auditors_miss": (
            "Recommended follow-up empirical studies, pilots, and 'still unknown' gaps reflect "
            "gaps inside the local portfolio rather than whether an external group has already "
            "published or registered the decisive measurement."
        ),
        "checklist": [
            "Search recent publications, systematic reviews, and trial/study registries for the proposed measurement.",
            "Extract study design, sample size, primary finding, and DOI/PMID/registry ID if found.",
            "Classify the agenda item as already_answered, partially_addressed, actively_underway, or genuinely_open.",
        ],
    },
}

_EDISON_JOB_MAP: dict[str, str] = {
    "precedent": "PRECEDENT",
    "literature_high": "LITERATURE_HIGH",
    "literature": "LITERATURE",
}

_LEDGER_FILENAMES = ("facts.yaml", "studies.yaml", "claims.yaml", "critiques.yaml", "notes.yaml")

# --- Deterministic domain-agnostic signal patterns ---

_PRECEDENT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "first",
        re.compile(
            r"\b(?:for\s+the\s+first\s+time|first-ever|"
            r"first(?!\s+(?:step|stage|wave|round|pass|draft|chapter|section|table|figure|"
            r"column|row|item|bullet|paragraph|quarter|half|month|year|week|day|order|author|line)\b))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "zero",
        re.compile(
            r"\b(?:zero|0\s+of\s+\d+|"
            r"0\s+(?:published|prior|existing|empirical|randomized|head-to-head|studies|trials|papers|reports))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "no published",
        re.compile(
            r"\bno\s+(?:published|prior|existing|peer-reviewed|empirical|head-to-head|"
            r"randomized|direct|systematic|prospective)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "none",
        re.compile(
            r"\b(?:none\s+(?:exist|exists|published|reported|found|identified|available|"
            r"tested|known|have\s+been|to\s+date)|"
            r"none\s+of\s+(?:the\s+)?(?:published|prior|existing|available|current|empirical|randomized|reviewed)|"
            r"(?:published|prior|empirical|direct|existing)\s+"
            r"(?:studies|trials|evidence|data|evaluations|precedents?)\s*[:\-–—]?\s*none\b|"
            r"there\s+(?:is|are)\s+none\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "untested",
        re.compile(
            r"\b(?:untested|never\s+(?:been\s+)?(?:tested|evaluated|measured|studied|"
            r"published|demonstrated|examined)|unprecedented|no\s+evidence\s+exists|"
            r"absence\s+of\s+(?:any\s+)?(?:published|prior|empirical))\b",
            re.IGNORECASE,
        ),
    ),
)

_YEAR_RE = re.compile(r"\b((?:19|20)\d{2})\b")

_EMPIRICAL_ANCHOR_CUES_RE = re.compile(
    r"\b(?:trial|trials|cohort|survey|surveillance|report|benchmark|registry|census|"
    r"guideline|guidelines|meta-analysis|systematic\s+review|dataset|baseline|estimate|"
    r"estimates|efficacy|effectiveness|prevalence|incidence|rate|rates|phase\s*(?:i|ii|iii|iv|1|2|3|4)|"
    r"rct|et\s+al\.?|published|readout|audit|follow-up|longitudinal|observational)\b",
    re.IGNORECASE,
)

_PENDING_READOUT_RE = re.compile(
    r"\b(?:pending|awaiting|ongoing|in\s+progress|underway|expected\s+readout|"
    r"interim\s+(?:results?|analysis|readout)|preliminary\s+(?:results?|readout)|"
    r"preprint|unpublished|not\s+yet\s+(?:published|reported|completed|released)|"
    r"results?\s+expected|readout\s+expected|scheduled\s+to\s+read\s+out|"
    r"phase\s*(?:ii|iii|2|3)\s+(?:trial|study|readout))\b",
    re.IGNORECASE,
)

_THRESHOLD_GATE_RE = re.compile(
    r"\b(?:threshold|break[\s-]?even|cut[\s-]?off|decision\s+gate|gate|trigger|"
    r"ceiling|floor|cap|tipping\s+point|crossover|parity|dominates?|dominated|"
    r"cost[\s-]?effective(?:ness)?|icer|roi|net\s+savings?|payback)\b",
    re.IGNORECASE,
)

_DIRECTIVE_RE = re.compile(
    r"\b(?:recommend(?:ed|s|ation)?|prioritiz(?:e|ed|es|ing)|deprioritiz(?:e|ed|es|ing)|"
    r"do\s+not\s+(?:fund|adopt|deploy|scale|use|recommend|invest)|fund\s+now|"
    r"allocate|reallocate|switch\s+to|replace|phase\s+out|mandatory|directive|"
    r"policy\s+(?:action|choice|directive|option)|outperform(?:s|ed)?|"
    r"superior\s+to|inferior\s+to)\b",
    re.IGNORECASE,
)

_CONDITIONAL_INVERSION_RE = re.compile(
    r"\b(?:unless|only\s+if|if\s+and\s+only\s+if|flips?\s+(?:the\s+)?(?:sign|conclusion|"
    r"ranking|decision)|revers(?:e|es|al)|provided\s+that|under\s+cap|exceeds?|falls?\s+below)\b",
    re.IGNORECASE,
)

_QUANT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("percentage", re.compile(r"\b\d+(?:\.\d+)?%")),
    (
        "currency",
        re.compile(r"\$\s?\d[\d,]*(?:\.\d+)?(?:\s*(?:k|m|b|thousand|million|billion))?", re.IGNORECASE),
    ),
    ("multiplier", re.compile(r"\b\d+(?:\.\d+)?\s*(?:x|×|-fold|fold)\b", re.IGNORECASE)),
    ("rate", re.compile(r"\bper\s+\d[\d,]*(?:\s+[a-z]+)?\b", re.IGNORECASE)),
    ("interval", re.compile(r"\b(?:95|90|50)%\s*(?:ci|cri|ui|pi|iqr)\b", re.IGNORECASE)),
)

_CITATION_CUE_RE = re.compile(
    r"(?:\[\d+(?:\s*(?:,|–|—|-)\s*\d+)*\]|\bet\s+al\.?\b|\bdoi\s*:|\bpmid\s*:|"
    r"10\.\d{4,9}/|\([A-Z][A-Za-z-]+(?:\s+et\s+al\.?)?,?\s*(?:19|20)\d{2}[a-z]?\))",
    re.IGNORECASE,
)

_FIDELITY_RISK_TERMS_RE = re.compile(
    r"\b(?:baseline|acquired|prevalent|incident|incremental|absolute|relative|"
    r"denominator|comparator|control\s+arm|standard\s+of\s+care|per[\s-]protocol|"
    r"intention[\s-]to[\s-]treat|subgroup|stratified|adjusted|unadjusted|attributable|"
    r"net|gross|specificity|sensitivity|efficacy|effectiveness|icer|savings|cost|"
    r"reduction|hazard\s+ratio|odds\s+ratio|risk\s+ratio)\b",
    re.IGNORECASE,
)

_AGENDA_CUES_RE = re.compile(
    r"\b(?:pilot|field\s+(?:study|trial|measurement|data|validation|evaluation)|"
    r"prospective\s+(?:study|cohort|trial|measurement)|"
    r"follow[\s-]?up\s+(?:study|data|trial|survey|measurement)|"
    r"empirical\s+(?:study|measurement|validation|gap|data\s+needed|test)|"
    r"data\s+collection|future\s+(?:work|study|studies|research)|research\s+agenda|"
    r"next\s+(?:wave|step|study|experiment)|should\s+(?:measure|test|collect|evaluate|run)|"
    r"needs?\s+(?:to\s+be\s+measured|empirical|field|prospective)|"
    r"remains?\s+(?:unknown|unmeasured|untested|unresolved)|"
    r"warrants?\s+(?:a\s+)?(?:trial|pilot|study|survey))\b",
    re.IGNORECASE,
)

_DECISION_HEADING_RE = re.compile(
    r"\b(?:decision|playbook|policy|recommend|action|allocation|threshold|executive|bottom\s+line)\b",
    re.IGNORECASE,
)

_AGENDA_HEADING_RE = re.compile(
    r"\b(?:roadmap|next\s+step|research\s+agenda|open\s+question|empirical\s+gap|"
    r"future\s+work|follow[\s-]?up|data\s+need|still\s+unknown|priorit)\b",
    re.IGNORECASE,
)

_REF_HEADING_RE = re.compile(
    r"^#{1,4}\s+.*\b(?:References|Sources|Bibliography)\b",
    re.IGNORECASE,
)

_TRIVIAL_EMPTY_VALUES = frozenset({"", "none", "no", "n/a", "na", "null", "resolved", "nil"})


def _collapse(text: Any, max_chars: int = 320) -> str:
    if text is None or isinstance(text, bool):
        return ""
    s = " ".join(str(text).split()).strip()
    if len(s) <= max_chars:
        return s
    cut = s[: max_chars - 1]
    if " " in cut:
        cut = cut.rsplit(" ", 1)[0]
    return cut.rstrip(" ,;:-") + "..."


def _as_str_list(val: Any) -> list[str]:
    if val is None or isinstance(val, bool):
        return []
    if isinstance(val, (list, tuple)):
        return [str(x).strip() for x in val if x is not None and not isinstance(x, bool) and str(x).strip()]
    s = str(val).strip()
    return [s] if s else []


def _safe_query_id(raw_id: str) -> str:
    s = str(raw_id or "").strip()
    if "\x00" in s:
        raise ValueError(f"Unsafe query id: {raw_id!r}")
    p = Path(s)
    if not s or p.is_absolute() or p.name != s or ".." in p.parts or "/" in s or "\\" in s:
        raise ValueError(f"Unsafe query id: {raw_id!r}")
    if not re.fullmatch(r"[A-Za-z0-9._-]+", s):
        raise ValueError(f"Unsafe query id (allowed [A-Za-z0-9._-]): {raw_id!r}")
    return s


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _is_claim_inactive(claim: dict[str, Any]) -> bool:
    tier = str(claim.get("tier") or "").strip().lower()
    return tier == "retracted" or bool(str(claim.get("superseded_by") or "").strip())


def _norm_dedupe_key(text: str) -> str:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    return " ".join(toks[:24])


def _extract_valid_years(text: str, *, reference_year: int) -> list[int]:
    years: list[int] = []
    for m in _YEAR_RE.finditer(text):
        yr = int(m.group(1))
        if 1950 <= yr <= reference_year and yr not in years:
            years.append(yr)
    return sorted(years)


def _extract_brief_segments(md_text: str) -> list[dict[str, str]]:
    """Split a Markdown brief into clean non-code, non-reference paragraph/bullet segments."""
    segments: list[dict[str, str]] = []
    heading = "Document"
    in_code_fence = False
    in_refs = False
    ref_level = 0
    buf: list[str] = []

    def _flush() -> None:
        nonlocal buf
        if buf:
            joined = " ".join(x.strip() for x in buf if x.strip()).strip()
            if len(joined) >= 24:
                segments.append({"heading": heading, "text": joined})
            buf = []

    for raw_ln in md_text.splitlines():
        s = raw_ln.strip()
        if s.startswith("```"):
            _flush()
            in_code_fence = not in_code_fence
            continue
        if in_code_fence:
            continue
        m_h = re.match(r"^(#{1,4})\s+(.*)$", s)
        if m_h:
            _flush()
            lvl = len(m_h.group(1))
            if _REF_HEADING_RE.match(s):
                in_refs = True
                ref_level = lvl
                continue
            if in_refs and lvl <= ref_level:
                in_refs = False
                ref_level = 0
            if not in_refs:
                heading = m_h.group(2).strip()
            continue
        if in_refs:
            continue
        if not s or s == "---" or s.startswith("<!--") or s.startswith("!["):
            _flush()
            continue
        if s.startswith("|") and re.fullmatch(r"[\|\s:\-]+", s):
            continue
        if re.match(r"^[-*]\s+", s) or re.match(r"^\d+\.\s+", s):
            _flush()
            item_txt = re.sub(r"^(?:[-*]|\d+\.)\s+", "", s).strip()
            if len(item_txt) >= 24:
                segments.append({"heading": heading, "text": item_txt})
            continue
        if s.startswith(">"):
            buf.append(s.lstrip(">").strip())
            continue
        buf.append(s)

    _flush()
    return segments


def _build_query_prompt(
    failure_class: str,
    excerpt: str,
    *,
    reference_year: int,
    citation: str = "",
    extra_context: str = "",
) -> str:
    cite_clause = f" (cited source: {citation})" if citation else ""
    ctx_clause = f" Additional context: {extra_context}" if extra_context else ""
    recent_lo = reference_year - 2
    agenda_lo = reference_year - 3

    if failure_class == "precedent_novelty":
        return (
            "Has anyone previously published empirical, modeling, preprint, or registry evidence "
            "testing or demonstrating the following novelty or universal-negative claim? Search "
            "adversarially for counterexamples, prior publications, preprints, or gray-literature "
            f"reports that predate or contradict it: \"{excerpt}\"{cite_clause}.{ctx_clause} "
            "Return exact citations (authors, year, venue, DOI/PMID/URL) and conclude whether the "
            "claim holds, requires narrower scoping, or is refuted."
        )
    if failure_class == "recent_readout_staleness":
        return (
            f"Search peer-reviewed literature, study registries, preprints, and authoritative "
            f"surveillance or benchmark reports from {recent_lo}–{reference_year} for any newer "
            "readouts, completed trials, updated estimates, or revised guidelines that supersede "
            f"or materially shift this anchor: \"{excerpt}\"{cite_clause}.{ctx_clause} "
            "Report exact updated figures, uncertainty intervals, publication dates, and citations "
            "(DOI/PMID/URL), and state whether the existing anchor remains current or is stale."
        )
    if failure_class == "empirical_inversion":
        return (
            "Adversarially test whether real-world empirical evidence (field trials, observational "
            "cohorts, programmatic/implementation evaluations, natural experiments, or meta-analyses) "
            "attenuates, contradicts, or inverts the modeled threshold, gate, or directive below: "
            f"\"{excerpt}\"{cite_clause}.{ctx_clause} Focus on real-world bottlenecks, adherence or "
            "uptake decay, heterogeneity, confounding, or countervailing mechanisms that could flip "
            "the sign or break-even point. Return exact empirical effect sizes, settings, and "
            "citations (DOI/PMID/URL)."
        )
    if failure_class == "primary_source_fidelity":
        return (
            "Verify the exact primary-source quantitative fidelity of the cited estimate/claim "
            f"below against the original publication(s): \"{excerpt}\"{cite_clause}.{ctx_clause} "
            "Audit: (1) exact point estimate and uncertainty interval, (2) denominator and "
            "population/subgroup scope, (3) baseline vs. acquired or prevalent vs. incident "
            "definition, (4) incremental vs. absolute framing, and (5) exact comparator/control "
            "arm. Quote exact primary-source figures with citations (DOI/PMID/URL) and flag any drift."
        )
    if failure_class == "field_agenda_obsolescence":
        return (
            "Check whether the proposed follow-up empirical study, pilot, or 'still unknown' "
            "measurement below has ALREADY been answered or registered in external research "
            f"({agenda_lo}–{reference_year}): \"{excerpt}\"{cite_clause}.{ctx_clause} "
            "Return exact studies or registries (authors, year, design, sample size, main finding, "
            "DOI/PMID/registry ID/URL) and classify the item as: already_answered, "
            "partially_addressed, actively_underway, or genuinely_open."
        )
    raise ValueError(f"Unknown failure_class: {failure_class!r}")


def _load_optional_next_steps(root: Path) -> list[dict[str, Any]]:
    """Optionally inspect next_steps.yaml in ledger_dir for empirical-agenda entries."""
    ns_path = root / "next_steps.yaml"
    if not ns_path.is_file():
        return []
    try:
        raw = yaml.safe_load(ns_path.read_text(encoding="utf-8"))
    except Exception:
        return []
    if not isinstance(raw, dict):
        return []
    out: list[dict[str, Any]] = []
    for bucket in (
        "empirical_measurements",
        "non_modelable_empirical",
        "real_world_measurements",
        "existing_data_lookups",
    ):
        items = raw.get(bucket)
        if isinstance(items, list):
            for idx, item in enumerate(items, start=1):
                if isinstance(item, dict):
                    out.append({"bucket": bucket, "idx": idx, "item": item})
    return out


def format_lit_audit_prompts_markdown(plan: dict[str, Any]) -> str:
    """Render a deterministic human- and agent-readable Markdown prompt pack from a plan dict."""
    queries = plan.get("queries") or []
    counts = plan.get("counts_by_class") or {}
    ref_year = plan.get("reference_year", _dt.date.today().year)
    gen_on = plan.get("generated_on", _dt.date.today().isoformat())

    lines = [
        "# External Adversarial Literature & Precedent Recall Plan",
        "",
        f"- **Generated On:** `{gen_on}` (reference year: `{ref_year}`)",
        f"- **Ledger Directory:** `{plan.get('ledger_dir', '')}`",
    ]
    if plan.get("brief_md"):
        lines.append(f"- **Brief Markdown:** `{plan['brief_md']}`")
    lines += [
        f"- **Planned Queries:** `{len(queries)}` (budget cap: `{plan.get('max_queries', len(queries))}`)",
        "",
        "## Coverage by Systematic Failure Class",
        "",
        "| Failure Class | Recommended Job | Queries | Why Internal Auditors Miss It |",
        "| --- | --- | ---: | --- |",
    ]
    for cls in LIT_AUDIT_FAILURE_CLASSES:
        meta = FAILURE_CLASS_METADATA[cls]
        n = int(counts.get(cls, 0))
        lines.append(
            f"| `{cls}` | `{meta['recommended_edison_job']}` | {n} | {meta['why_internal_auditors_miss']} |"
        )
    lines.append("")

    if not queries:
        lines += [
            "> No external recall triggers were detected in the supplied ledger/brief.",
            "",
        ]
        return "\n".join(lines)

    by_class: dict[str, list[dict[str, Any]]] = {cls: [] for cls in LIT_AUDIT_FAILURE_CLASSES}
    for q in queries:
        cls = str(q.get("failure_class") or "")
        by_class.setdefault(cls, []).append(q)

    for cls in LIT_AUDIT_FAILURE_CLASSES:
        cls_queries = by_class.get(cls) or []
        if not cls_queries:
            continue
        meta = FAILURE_CLASS_METADATA[cls]
        lines += [
            f"## {meta['title']} (`{cls}`)",
            "",
            f"*{meta['why_internal_auditors_miss']}*",
            "",
        ]
        for q in cls_queries:
            src_ids = ", ".join(f"`{s}`" for s in (q.get("source_ids") or [])) or "`general`"
            signals = ", ".join(f"`{s}`" for s in (q.get("trigger_signals") or []))
            lines += [
                f"### {q['id']} — `{q['recommended_edison_job']}` (priority: `{q['priority']}`)",
                "",
                f"- **Source ({q.get('source_kind', 'ledger')}):** {src_ids}",
            ]
            if signals:
                lines.append(f"- **Trigger Signals:** {signals}")
            lines += [
                f"- **Target Excerpt:** {q.get('target_excerpt', '')}",
                "",
                "**Adversarial External Query:**",
                "",
                f"> {q['query']}",
                "",
            ]
            checklist = q.get("verification_checklist") or []
            if checklist:
                lines.append("**Verification Checklist:**")
                for item in checklist:
                    lines.append(f"- [ ] {item}")
                lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def plan_lit_audit(
    ledger_dir: Path | str,
    brief_md: Path | str | None = None,
    max_queries: int = 12,
    *,
    out_dir: Path | str | None = None,
    questions_yaml: Path | str | None = None,
    reference_year: int | None = None,
) -> dict[str, Any]:
    """Deterministically generate an adversarial external literature-recall plan.

    Inspects ``claims.yaml``, ``facts.yaml``, ``studies.yaml``, ``notes.yaml`` (when
    present), optional ``questions.yaml`` (auto-loaded from ``ledger_dir/questions.yaml``
    if present or passed via ``questions_yaml``), and optional ``brief_md``. Organizes
    queries across the 5 systematic failure classes that internal auditors miss.

    When ``out_dir`` is provided, writes ``lit_audit_plan.json`` and
    ``lit_audit_prompts.md`` into ``out_dir``.
    """
    if isinstance(max_queries, bool) or not isinstance(max_queries, int) or max_queries < 1:
        raise ValueError(f"max_queries must be an integer >= 1 (got {max_queries!r})")

    root = Path(ledger_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Ledger directory does not exist: {root}")

    has_standard_ledger = any((root / fn).is_file() for fn in _LEDGER_FILENAMES)
    q_path = Path(questions_yaml) if questions_yaml is not None else (root / "questions.yaml")
    has_questions = q_path.is_file()
    if questions_yaml is not None and not has_questions:
        raise FileNotFoundError(f"questions_yaml does not exist: {q_path}")
    if not has_standard_ledger and not has_questions:
        raise ValueError(
            f"Directory '{root}' contains neither standard ledger YAML files nor questions.yaml."
        )

    ledger: dict[str, dict[str, dict[str, Any]]] = (
        load_ledger(root)
        if has_standard_ledger
        else {"facts": {}, "studies": {}, "claims": {}, "critiques": {}, "notes": {}}
    )
    questions_doc: dict[str, Any] = load_questions(q_path) if has_questions else {"questions": {}}

    brief_path: Path | None = None
    brief_text = ""
    if brief_md is not None:
        brief_path = Path(brief_md)
        if not brief_path.is_file():
            raise FileNotFoundError(f"brief_md does not exist: {brief_path}")
        brief_text = brief_path.read_text(encoding="utf-8")

    ref_year = int(reference_year) if reference_year is not None else _dt.date.today().year
    facts = ledger.get("facts", {})
    studies = ledger.get("studies", {})
    claims = ledger.get("claims", {})
    notes = ledger.get("notes", {})
    questions = questions_doc.get("questions", {})
    next_steps_items = _load_optional_next_steps(root)

    # Candidate pool grouped by failure class
    candidates: dict[str, list[dict[str, Any]]] = {cls: [] for cls in LIT_AUDIT_FAILURE_CLASSES}
    seen_per_class: dict[str, set[tuple[str, str]]] = {cls: set() for cls in LIT_AUDIT_FAILURE_CLASSES}

    def _add_candidate(
        failure_class: str,
        *,
        score: float,
        source_kind: str,
        source_ids: list[str],
        excerpt: str,
        trigger_signals: list[str],
        citation: str = "",
        extra_context: str = "",
    ) -> None:
        clean_excerpt = _collapse(excerpt, max_chars=300)
        if not clean_excerpt:
            return
        dedupe_source = source_ids[0] if source_ids else _norm_dedupe_key(clean_excerpt)
        dedupe_text = _norm_dedupe_key(clean_excerpt)
        # Prevent duplicate queries for the same source item or identical excerpt within one class
        key_src = ("src", dedupe_source)
        key_txt = ("txt", dedupe_text)
        if key_src in seen_per_class[failure_class] or key_txt in seen_per_class[failure_class]:
            return
        seen_per_class[failure_class].add(key_src)
        seen_per_class[failure_class].add(key_txt)

        meta = FAILURE_CLASS_METADATA[failure_class]
        uniq_signals: list[str] = []
        for sig in trigger_signals:
            if sig and sig not in uniq_signals:
                uniq_signals.append(sig)
        prompt = _build_query_prompt(
            failure_class,
            clean_excerpt,
            reference_year=ref_year,
            citation=_collapse(citation, max_chars=140),
            extra_context=_collapse(extra_context, max_chars=180),
        )
        candidates[failure_class].append(
            {
                "failure_class": failure_class,
                "job_type": meta["job_type"],
                "recommended_edison_job": meta["recommended_edison_job"],
                "score": round(float(score), 4),
                "priority": "high" if score >= 5.0 else "medium",
                "source_kind": source_kind,
                "source_ids": list(source_ids),
                "trigger_signals": uniq_signals,
                "target_excerpt": clean_excerpt,
                "query": prompt,
                "why_internal_auditors_miss": meta["why_internal_auditors_miss"],
                "verification_checklist": list(meta["checklist"]),
                "_tie_hash": hashlib.sha256(
                    f"{failure_class}|{','.join(source_ids)}|{clean_excerpt}".encode("utf-8")
                ).hexdigest()[:12],
            }
        )

    # --- 1. Inspect active claims ---
    for cid in sorted(claims):
        c = claims[cid]
        if _is_claim_inactive(c):
            continue
        tier = str(c.get("tier") or "").strip().lower()
        tier_boost = 2.0 if tier == "high_confidence" else (1.2 if tier == "directional_conditional" else 0.6)
        claim_text = _collapse(c.get("claim") or c.get("headline") or "", max_chars=320)
        combined_text = " ".join(
            _collapse(c.get(k), max_chars=260)
            for k in (
                "claim",
                "headline",
                "how_achieved",
                "pre_registered_expectation",
                "why_it_matters",
                "decision_usefulness",
                "what_would_flip_it",
                "reopen_or_flip_trigger",
                "range_summary",
                "key_caveat",
            )
            if c.get(k)
        )
        sup_facts = [fid for fid in _as_str_list(c.get("supported_by_facts")) if fid in facts]
        con_facts = [fid for fid in _as_str_list(c.get("contradicted_by_facts")) if fid in facts]
        sup_studies = _as_str_list(c.get("supported_by_studies"))
        linked_citations = [
            str(facts[fid].get("citation") or facts[fid].get("source") or "").strip()
            for fid in (sup_facts + con_facts)
            if str(facts[fid].get("citation") or facts[fid].get("source") or "").strip()
        ]
        citation_summary = "; ".join(linked_citations[:2])

        # Class 1: precedent_novelty
        prec_hits = [label for label, pat in _PRECEDENT_PATTERNS if pat.search(combined_text)]
        origin_tag = str(c.get("origin_tag") or "").strip().lower()
        if prec_hits:
            score = 4.0 + tier_boost + 0.8 * len(prec_hits)
            if origin_tag in ("new_primary_data", "new_model_inference"):
                score += 0.6
                prec_hits.append(f"origin:{origin_tag}")
            _add_candidate(
                "precedent_novelty",
                score=score,
                source_kind="claim",
                source_ids=[cid],
                excerpt=claim_text,
                trigger_signals=prec_hits,
                citation=citation_summary,
            )

        # Class 2: recent_readout_staleness
        pending_m = _PENDING_READOUT_RE.findall(combined_text)
        years = _extract_valid_years(combined_text, reference_year=ref_year)
        stale_years = [y for y in years if y <= ref_year - 2]
        stale_sigs: list[str] = []
        if pending_m:
            stale_sigs.append(f"pending_readout:{pending_m[0].lower()}")
        if stale_years and (_EMPIRICAL_ANCHOR_CUES_RE.search(combined_text) or linked_citations):
            stale_sigs.append(f"anchor_year:{stale_years[0]}")
        if stale_sigs:
            age_bonus = min(2.0, 0.25 * (ref_year - stale_years[0])) if stale_years else 0.0
            pending_bonus = 1.6 if pending_m else 0.0
            _add_candidate(
                "recent_readout_staleness",
                score=3.4 + tier_boost + age_bonus + pending_bonus,
                source_kind="claim",
                source_ids=[cid] + sup_facts[:2],
                excerpt=claim_text,
                trigger_signals=stale_sigs,
                citation=citation_summary,
            )

        # Class 3: empirical_inversion
        inv_sigs: list[str] = []
        if _THRESHOLD_GATE_RE.search(combined_text):
            inv_sigs.append("threshold_or_gate")
        if _DIRECTIVE_RE.search(combined_text):
            inv_sigs.append("policy_directive")
        if _CONDITIONAL_INVERSION_RE.search(combined_text):
            inv_sigs.append("conditional_inversion")
        flip_txt = _collapse(c.get("what_would_flip_it") or c.get("reopen_or_flip_trigger"), max_chars=180)
        if flip_txt:
            inv_sigs.append("flip_trigger")
        if inv_sigs and (sup_studies or tier in ("high_confidence", "directional_conditional")):
            score = 3.2 + tier_boost + 0.7 * len(inv_sigs) + (0.9 if sup_studies else 0.0)
            _add_candidate(
                "empirical_inversion",
                score=score,
                source_kind="claim",
                source_ids=[cid] + sup_studies[:2],
                excerpt=claim_text,
                trigger_signals=inv_sigs,
                citation=citation_summary,
                extra_context=f"Stated flip condition: {flip_txt}" if flip_txt else "",
            )

        # Class 4: primary_source_fidelity
        quant_hits = [label for label, pat in _QUANT_PATTERNS if pat.search(combined_text)]
        has_ext_cite = bool(sup_facts or con_facts or _CITATION_CUE_RE.search(combined_text))
        if quant_hits and has_ext_cite:
            risk_hits = _FIDELITY_RISK_TERMS_RE.findall(combined_text)
            sigs = [f"quant:{q}" for q in quant_hits[:3]]
            if risk_hits:
                sigs.append(f"scope_term:{risk_hits[0].lower()}")
            if sup_facts:
                sigs.append(f"fact_links:{len(sup_facts)}")
            score = 3.5 + tier_boost + 0.5 * len(quant_hits) + min(1.5, 0.4 * len(risk_hits))
            if c.get("range_summary"):
                score += 0.6
            _add_candidate(
                "primary_source_fidelity",
                score=score,
                source_kind="claim",
                source_ids=[cid] + sup_facts[:2],
                excerpt=claim_text,
                trigger_signals=sigs,
                citation=citation_summary,
                extra_context=f"Range summary: {c['range_summary']}" if c.get("range_summary") else "",
            )

        # Class 5: field_agenda_obsolescence
        agenda_hits = _AGENDA_CUES_RE.findall(combined_text)
        if agenda_hits or tier == "evidence_limited":
            if agenda_hits or flip_txt:
                sigs = [f"agenda:{agenda_hits[0].lower()}"] if agenda_hits else []
                if tier == "evidence_limited":
                    sigs.append("tier:evidence_limited")
                if flip_txt:
                    sigs.append("flip_measurement")
                target_ex = flip_txt if (flip_txt and _AGENDA_CUES_RE.search(flip_txt)) else claim_text
                score = 3.2 + (1.2 if tier == "evidence_limited" else 0.5) + min(1.5, 0.6 * len(agenda_hits))
                _add_candidate(
                    "field_agenda_obsolescence",
                    score=score,
                    source_kind="claim",
                    source_ids=[cid],
                    excerpt=target_ex,
                    trigger_signals=sigs,
                    extra_context=f"Linked claim: {claim_text}" if target_ex != claim_text else "",
                )

    # --- 2. Inspect facts.yaml ---
    for fid in sorted(facts):
        f = facts[fid]
        stmt = _collapse(f.get("statement") or "", max_chars=300)
        if not stmt:
            continue
        citation = _collapse(f.get("citation") or f.get("source") or "", max_chars=160)
        full_fact = f"{stmt} {citation}".strip()

        # Class 1: universal negative in fact statement
        prec_hits = [label for label, pat in _PRECEDENT_PATTERNS if pat.search(stmt)]
        if prec_hits:
            _add_candidate(
                "precedent_novelty",
                score=4.2 + 0.7 * len(prec_hits),
                source_kind="fact",
                source_ids=[fid],
                excerpt=stmt,
                trigger_signals=prec_hits,
                citation=citation,
            )

        # Class 2: staleness via year in statement/citation/year/recorded_on or pending cue
        years = _extract_valid_years(full_fact, reference_year=ref_year)
        for yr_key in ("year", "publication_year"):
            raw_yr = f.get(yr_key)
            if isinstance(raw_yr, int) and not isinstance(raw_yr, bool) and 1950 <= raw_yr <= ref_year:
                if raw_yr not in years:
                    years.append(raw_yr)
        years.sort()
        stale_years = [y for y in years if y <= ref_year - 2]
        pending_m = _PENDING_READOUT_RE.findall(full_fact)
        if pending_m or stale_years:
            sigs = []
            if pending_m:
                sigs.append(f"pending_readout:{pending_m[0].lower()}")
            if stale_years:
                sigs.append(f"anchor_year:{stale_years[0]}")
            age_bonus = min(2.2, 0.3 * (ref_year - stale_years[0])) if stale_years else 0.0
            pending_bonus = 1.8 if pending_m else 0.0
            cite_bonus = 0.7 if citation else 0.0
            _add_candidate(
                "recent_readout_staleness",
                score=3.8 + age_bonus + pending_bonus + cite_bonus,
                source_kind="fact",
                source_ids=[fid],
                excerpt=stmt,
                trigger_signals=sigs,
                citation=citation,
            )

        # Class 4: quantitative external fact fidelity
        quant_hits = [label for label, pat in _QUANT_PATTERNS if pat.search(stmt)]
        has_numeric_val = f.get("value") is not None and not isinstance(f.get("value"), bool)
        has_ci = f.get("ci_low") is not None or f.get("ci_high") is not None
        if (quant_hits or has_numeric_val) and (citation or _CITATION_CUE_RE.search(full_fact) or has_ci):
            risk_hits = _FIDELITY_RISK_TERMS_RE.findall(stmt)
            sigs = [f"quant:{q}" for q in quant_hits[:2]]
            if has_numeric_val:
                sigs.append("fact_value")
            if has_ci:
                sigs.append("confidence_interval")
            if risk_hits:
                sigs.append(f"scope_term:{risk_hits[0].lower()}")
            ci_ctx = (
                f"Logged value={f.get('value')} [{f.get('ci_low')}, {f.get('ci_high')}]"
                if (has_numeric_val or has_ci)
                else ""
            )
            score = 4.0 + (0.8 if citation else 0.2) + (0.7 if has_ci else 0.0) + min(1.2, 0.4 * len(risk_hits))
            _add_candidate(
                "primary_source_fidelity",
                score=score,
                source_kind="fact",
                source_ids=[fid],
                excerpt=stmt,
                trigger_signals=sigs,
                citation=citation,
                extra_context=ci_ctx,
            )

    # --- 3. Inspect studies.yaml ---
    for sid in sorted(studies):
        st = studies[sid]
        st_text = " ".join(
            _collapse(st.get(k), max_chars=220)
            for k in ("title", "description", "summary", "question", "status", "notes")
            if st.get(k)
        )
        if not st_text:
            continue
        status_low = str(st.get("status") or "").strip().lower()
        if _PENDING_READOUT_RE.search(st_text):
            _add_candidate(
                "recent_readout_staleness",
                score=3.8,
                source_kind="study",
                source_ids=[sid],
                excerpt=st_text,
                trigger_signals=["study_pending_readout"],
            )
        if status_low in ("planned", "proposed", "pending_field", "empirical_gap") or _AGENDA_CUES_RE.search(st_text):
            _add_candidate(
                "field_agenda_obsolescence",
                score=3.9 if status_low in ("planned", "proposed") else 3.3,
                source_kind="study",
                source_ids=[sid],
                excerpt=st_text,
                trigger_signals=[f"study_status:{status_low}" if status_low else "study_agenda"],
            )

    # --- 4. Inspect questions.yaml (if present) ---
    for qid in sorted(questions):
        q = questions[qid]
        q_text = _collapse(q.get("question") or "", max_chars=260)
        known_before = _collapse(q.get("known_before") or "", max_chars=240)
        still_unknown = _collapse(q.get("still_unknown") or "", max_chars=240)
        ans_status = str(q.get("answer_status") or "").strip().lower()
        q_combo = " ".join(x for x in (q_text, known_before) if x)

        prec_hits = [label for label, pat in _PRECEDENT_PATTERNS if pat.search(q_combo)]
        if prec_hits:
            _add_candidate(
                "precedent_novelty",
                score=4.5 + 0.6 * len(prec_hits),
                source_kind="question",
                source_ids=[qid],
                excerpt=known_before or q_text,
                trigger_signals=prec_hits,
                extra_context=f"Question: {q_text}" if known_before else "",
            )

        if ans_status == "empirical_gap" or still_unknown.lower() not in _TRIVIAL_EMPTY_VALUES:
            agenda_excerpt = still_unknown if still_unknown.lower() not in _TRIVIAL_EMPTY_VALUES else q_text
            sigs = []
            if ans_status == "empirical_gap":
                sigs.append("answer_status:empirical_gap")
            if still_unknown.lower() not in _TRIVIAL_EMPTY_VALUES:
                sigs.append("question:still_unknown")
            _add_candidate(
                "field_agenda_obsolescence",
                score=5.2 if ans_status == "empirical_gap" else 4.3,
                source_kind="question",
                source_ids=[qid],
                excerpt=agenda_excerpt,
                trigger_signals=sigs,
                extra_context=f"Anchor question: {q_text}" if agenda_excerpt != q_text else "",
            )

    # --- 5. Inspect notes.yaml & optional next_steps.yaml ---
    for nid in sorted(notes):
        n = notes[nid]
        ntxt = _collapse(n.get("text") or n.get("note") or n.get("summary") or "", max_chars=260)
        action = _collapse(n.get("suggested_action") or "", max_chars=200)
        kind = str(n.get("kind") or "").strip().lower()
        combo = f"{ntxt} {action}".strip()
        if not combo:
            continue
        if kind in ("data_need", "empirical_gap", "follow_up", "followup", "untested_mechanism") or _AGENDA_CUES_RE.search(combo):
            sigs = [f"note_kind:{kind}"] if kind else ["note_agenda"]
            if action:
                sigs.append("suggested_action")
            _add_candidate(
                "field_agenda_obsolescence",
                score=4.4 if kind in ("data_need", "empirical_gap") else 3.7,
                source_kind="note",
                source_ids=[nid] + _as_str_list(n.get("targets"))[:1],
                excerpt=action or ntxt,
                trigger_signals=sigs,
                extra_context=ntxt if (action and action != ntxt) else "",
            )

    for ns in next_steps_items:
        item = ns["item"]
        ns_id = str(item.get("id") or item.get("step_id") or f"{ns['bucket']}-{ns['idx']}").strip()
        ns_txt = _collapse(
            item.get("question") or item.get("title") or item.get("measurement") or item.get("description") or "",
            max_chars=260,
        )
        gate = _collapse(item.get("decision_gate") or "", max_chars=160)
        if ns_txt:
            _add_candidate(
                "field_agenda_obsolescence",
                score=5.0,
                source_kind="next_steps",
                source_ids=[ns_id],
                excerpt=ns_txt,
                trigger_signals=[f"next_steps:{ns['bucket']}"],
                extra_context=f"Decision gate: {gate}" if gate else "",
            )

    # --- 6. Inspect optional brief_md ---
    if brief_text:
        for idx, seg in enumerate(_extract_brief_segments(brief_text), start=1):
            heading = seg["heading"]
            txt = seg["text"]
            seg_id = f"brief:S{idx}"

            prec_hits = [label for label, pat in _PRECEDENT_PATTERNS if pat.search(txt)]
            if prec_hits:
                _add_candidate(
                    "precedent_novelty",
                    score=3.9 + 0.6 * len(prec_hits),
                    source_kind="brief",
                    source_ids=[seg_id],
                    excerpt=txt,
                    trigger_signals=prec_hits + [f"section:{_collapse(heading, 40)}"],
                )

            pending_m = _PENDING_READOUT_RE.findall(txt)
            years = _extract_valid_years(txt, reference_year=ref_year)
            stale_years = [y for y in years if y <= ref_year - 2]
            if pending_m or (stale_years and _EMPIRICAL_ANCHOR_CUES_RE.search(txt)):
                sigs = []
                if pending_m:
                    sigs.append(f"pending_readout:{pending_m[0].lower()}")
                if stale_years:
                    sigs.append(f"anchor_year:{stale_years[0]}")
                _add_candidate(
                    "recent_readout_staleness",
                    score=3.5 + (1.2 if pending_m else 0.0) + (min(1.5, 0.25 * (ref_year - stale_years[0])) if stale_years else 0.0),
                    source_kind="brief",
                    source_ids=[seg_id],
                    excerpt=txt,
                    trigger_signals=sigs,
                )

            if _DECISION_HEADING_RE.search(heading) and (_THRESHOLD_GATE_RE.search(txt) or _DIRECTIVE_RE.search(txt)):
                _add_candidate(
                    "empirical_inversion",
                    score=4.2,
                    source_kind="brief",
                    source_ids=[seg_id],
                    excerpt=txt,
                    trigger_signals=["brief_decision_section"],
                )

            quant_hits = [label for label, pat in _QUANT_PATTERNS if pat.search(txt)]
            if quant_hits and _CITATION_CUE_RE.search(txt):
                _add_candidate(
                    "primary_source_fidelity",
                    score=3.6 + 0.4 * len(quant_hits),
                    source_kind="brief",
                    source_ids=[seg_id],
                    excerpt=txt,
                    trigger_signals=[f"quant:{q}" for q in quant_hits[:2]] + ["brief_citation"],
                )

            if _AGENDA_HEADING_RE.search(heading) or _AGENDA_CUES_RE.search(txt):
                if _AGENDA_CUES_RE.search(txt):
                    _add_candidate(
                        "field_agenda_obsolescence",
                        score=4.1 if _AGENDA_HEADING_RE.search(heading) else 3.2,
                        source_kind="brief",
                        source_ids=[seg_id],
                        excerpt=txt,
                        trigger_signals=["brief_agenda"],
                    )

    # --- Deterministic per-class ranking & balanced round-robin allocation ---
    for cls in LIT_AUDIT_FAILURE_CLASSES:
        candidates[cls].sort(
            key=lambda item: (
                -item["score"],
                ",".join(item["source_ids"]),
                item["_tie_hash"],
            )
        )

    selected: list[dict[str, Any]] = []
    cursors = {cls: 0 for cls in LIT_AUDIT_FAILURE_CLASSES}
    while len(selected) < max_queries:
        progressed = False
        for cls in LIT_AUDIT_FAILURE_CLASSES:
            if len(selected) >= max_queries:
                break
            idx = cursors[cls]
            if idx < len(candidates[cls]):
                selected.append(candidates[cls][idx])
                cursors[cls] = idx + 1
                progressed = True
        if not progressed:
            break

    # Group final selected queries cleanly by failure class order, then descending score
    class_rank = {cls: i for i, cls in enumerate(LIT_AUDIT_FAILURE_CLASSES)}
    selected.sort(
        key=lambda item: (
            class_rank[item["failure_class"]],
            -item["score"],
            ",".join(item["source_ids"]),
            item["_tie_hash"],
        )
    )

    final_queries: list[dict[str, Any]] = []
    counts_by_class = {cls: 0 for cls in LIT_AUDIT_FAILURE_CLASSES}
    for num, item in enumerate(selected, start=1):
        cls = item["failure_class"]
        counts_by_class[cls] += 1
        clean_item = {k: v for k, v in item.items() if not k.startswith("_")}
        final_queries.append({"id": f"LA-{num:02d}", **clean_item})

    plan: dict[str, Any] = {
        "schema_version": 1,
        "generated_on": _dt.date.today().isoformat(),
        "reference_year": ref_year,
        "ledger_dir": str(root),
        "brief_md": str(brief_path) if brief_path is not None else None,
        "max_queries": max_queries,
        "failure_classes": list(LIT_AUDIT_FAILURE_CLASSES),
        "counts_by_class": counts_by_class,
        "untriggered_classes": [cls for cls in LIT_AUDIT_FAILURE_CLASSES if counts_by_class[cls] == 0],
        "n_queries": len(final_queries),
        "queries": final_queries,
    }

    if out_dir is not None:
        out_root = Path(out_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        plan_json_path = out_root / "lit_audit_plan.json"
        prompts_md_path = out_root / "lit_audit_prompts.md"
        _atomic_write_text(plan_json_path, json.dumps(plan, indent=2) + "\n")
        _atomic_write_text(prompts_md_path, format_lit_audit_prompts_markdown(plan))
        plan["plan_path"] = str(plan_json_path)
        plan["prompts_path"] = str(prompts_md_path)

    return plan


def _load_structured_file(path: Path) -> Any:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        return json.loads(text)
    return yaml.safe_load(text)


def _build_log_payload_from_plan(plan: dict[str, Any], *, plan_source: str) -> dict[str, Any]:
    raw_queries = plan.get("queries")
    if not isinstance(raw_queries, list):
        raise ValueError("Plan payload must contain a 'queries' list.")
    entries: list[dict[str, Any]] = []
    for idx, q in enumerate(raw_queries, start=1):
        if not isinstance(q, dict):
            raise ValueError(f"Plan query #{idx} must be a mapping.")
        qid = _safe_query_id(str(q.get("id") or f"LA-{idx:02d}"))
        qtext = str(q.get("query") or "").strip()
        if not qtext:
            raise ValueError(f"Plan query '{qid}' missing non-empty 'query'.")
        entries.append(
            {
                "id": qid,
                "failure_class": str(q.get("failure_class") or ""),
                "job_type": str(q.get("job_type") or "literature_high"),
                "source_ids": _as_str_list(q.get("source_ids")),
                "query": qtext,
                "date": None,
                "backend": None,
                "status": "open",
                "resolution_note": "",
                "ledger_targets": [],
                "prose_only": False,
                "evidence_quote": "",
                "citations": [],
            }
        )
    return {
        "schema_version": 1,
        "plan_source": plan_source,
        "generated_on": _dt.date.today().isoformat(),
        "entries": entries,
    }


def _write_lit_audit_log_payload(
    plan: dict[str, Any],
    log_path: Path | str,
    *,
    plan_source: str,
    overwrite: bool = False,
) -> dict[str, Any]:
    dst = Path(log_path)
    if dst.exists() and not overwrite:
        raise FileExistsError(
            f"Audit log already exists at {dst}; pass overwrite=True to replace it."
        )
    payload = _build_log_payload_from_plan(plan, plan_source=plan_source)
    if dst.suffix.lower() == ".json":
        _atomic_write_text(dst, json.dumps(payload, indent=2) + "\n")
    else:
        header = (
            "# External Adversarial Literature & Precedent Recall Audit Log\n"
            "# Update each entry after running the external recall query:\n"
            "#   status: validated | patched | deferred_with_rationale | open\n"
            "#   date: YYYY-MM-DD  |  backend: edison | pubmed | semantic_scholar | manual_web\n"
            "#   resolution_note: concise finding, patch summary, or deferral rationale\n"
            "#   ledger_targets: [C01, F01, Q01]  # required on 'patched' unless prose_only: true\n"
            "#   prose_only: false                # set true (+ rationale) if patch changed prose only\n"
            "#   evidence_quote: optional verbatim primary-source quote supporting the resolution\n"
        )
        body = yaml.safe_dump(payload, sort_keys=False, allow_unicode=True, width=100)
        _atomic_write_text(dst, header + body)

    return {
        "log_path": str(dst),
        "n_entries": len(payload["entries"]),
    }


def init_lit_audit_log(
    plan_path: Path | str,
    log_path: Path | str,
    *,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Scaffold a clean, editable ``lit_audit_log.yaml`` (or ``.json``) from a generated plan."""
    src = Path(plan_path)
    if not src.is_file():
        raise FileNotFoundError(f"Plan file does not exist: {src}")
    plan = _load_structured_file(src)
    if not isinstance(plan, dict):
        raise ValueError(f"{src}: expected a mapping containing 'queries'.")
    return _write_lit_audit_log_payload(plan, log_path, plan_source=src.name, overwrite=overwrite)


def _parse_iso_date(raw: Any) -> _dt.date | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, _dt.datetime):
        return raw.date()
    if isinstance(raw, _dt.date):
        return raw
    if not isinstance(raw, str):
        return None
    s = raw.strip()
    if not s:
        return None
    m = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})(?:[T ].*)?", s)
    if not m:
        return None
    try:
        return _dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    except ValueError:
        return None


def check_lit_audit_log(
    log_path: Path | str,
    *,
    max_age_days: int = 90,
    require_all_resolved: bool = True,
    today: _dt.date | None = None,
    ledger: dict[str, dict[str, dict[str, Any]]] | None = None,
    ledger_dir: Path | str | None = None,
    questions_yaml: Path | str | None = None,
) -> dict[str, Any]:
    """Validate a structured ``lit_audit_log.yaml`` (or ``.json``) before freeze/publish.

    Each entry records ``id``, ``query``, ``date``, ``backend``, ``status``
    (``validated`` | ``patched`` | ``deferred_with_rationale`` | ``open``), and
    ``resolution_note``, plus optional ``ledger_targets``, ``prose_only`` /
    ``prose_only_rationale``, and ``evidence_quote``.

    For ``status == "patched"`` entries, checks that either non-empty ``ledger_targets``
    (updated claim/fact/question IDs) are recorded or ``prose_only: true`` is explicitly set
    with a rationale (emitting a warning otherwise). When ``ledger``, ``ledger_dir``, or
    ``questions_yaml`` is supplied, validates that every ID in ``ledger_targets`` exists in
    the loaded ledger/questions registry.

    Returns ``{ok, log_path, max_age_days, require_all_resolved, errors, warnings, counts}``.
    """
    if isinstance(max_age_days, bool) or not isinstance(max_age_days, int) or max_age_days < 0:
        raise ValueError(f"max_age_days must be an integer >= 0 (got {max_age_days!r})")

    path = Path(log_path)
    if not path.is_file():
        raise FileNotFoundError(f"Literature audit log does not exist: {path}")

    resolved_ledger = ledger
    resolved_q_path: Path | None = Path(questions_yaml) if questions_yaml is not None else None
    if resolved_ledger is None and ledger_dir is not None:
        ldir = Path(ledger_dir)
        if not ldir.is_dir():
            raise FileNotFoundError(f"Ledger directory does not exist: {ldir}")
        if any((ldir / fn).is_file() for fn in _LEDGER_FILENAMES):
            resolved_ledger = load_ledger(ldir)
        if resolved_q_path is None and (ldir / "questions.yaml").is_file():
            resolved_q_path = ldir / "questions.yaml"

    known_ledger_ids: set[str] | None = None
    if resolved_ledger is not None or resolved_q_path is not None:
        known_ledger_ids = set()
        if isinstance(resolved_ledger, dict):
            for section in ("facts", "studies", "claims", "critiques", "notes"):
                sec_map = resolved_ledger.get(section)
                if isinstance(sec_map, dict):
                    known_ledger_ids.update(str(k).strip() for k in sec_map if str(k).strip())
        if resolved_q_path is not None:
            if not resolved_q_path.is_file():
                raise FileNotFoundError(f"questions_yaml does not exist: {resolved_q_path}")
            q_doc = load_questions(resolved_q_path)
            q_map = q_doc.get("questions") if isinstance(q_doc, dict) else {}
            if isinstance(q_map, dict):
                known_ledger_ids.update(str(k).strip() for k in q_map if str(k).strip())

    raw = _load_structured_file(path)
    errors: list[str] = []
    warnings: list[str] = []

    if raw is None:
        entries: list[Any] = []
    elif isinstance(raw, list):
        entries = raw
    elif isinstance(raw, dict):
        if "entries" in raw:
            entries = raw["entries"] if raw["entries"] is not None else []
        elif "queries" in raw:
            entries = raw["queries"] if raw["queries"] is not None else []
        else:
            raise ValueError(f"{path}: expected YAML/JSON list or mapping with key 'entries'")
    else:
        raise ValueError(f"{path}: expected YAML/JSON list or mapping with key 'entries'")

    if not isinstance(entries, list):
        raise ValueError(f"{path}: 'entries' must be a list")

    ref_today = today if today is not None else _dt.date.today()
    counts: dict[str, int] = {
        "total": len(entries),
        "validated": 0,
        "patched": 0,
        "deferred_with_rationale": 0,
        "open": 0,
        "invalid_status": 0,
        "stale": 0,
        "resolved": 0,
        "patched_with_ledger_targets": 0,
        "patched_prose_only": 0,
        "patched_missing_ledger_targets": 0,
        "with_evidence_quote": 0,
    }

    if not entries:
        errors.append("Audit log contains 0 entries; run `exo lit-audit plan` and record external checks.")

    seen_ids: set[str] = set()
    for idx, entry in enumerate(entries, start=1):
        if not isinstance(entry, dict):
            errors.append(f"Entry #{idx}: must be a mapping.")
            counts["invalid_status"] += 1
            continue

        raw_id = entry.get("id")
        if raw_id is None or isinstance(raw_id, bool) or not str(raw_id).strip():
            eid = f"#{idx}"
            errors.append(f"Entry #{idx}: missing non-empty 'id'.")
        else:
            eid = str(raw_id).strip()
            if eid in seen_ids:
                errors.append(f"Entry {eid}: duplicate audit entry id.")
            seen_ids.add(eid)

        raw_query = entry.get("query")
        if raw_query is None or isinstance(raw_query, bool) or not str(raw_query).strip():
            errors.append(f"Entry {eid}: missing non-empty 'query'.")

        # Optional evidence_quote field (string or list of strings)
        raw_quote = entry.get("evidence_quote")
        if raw_quote is not None:
            if isinstance(raw_quote, str):
                if raw_quote.strip():
                    counts["with_evidence_quote"] += 1
            elif isinstance(raw_quote, list) and all(isinstance(q, str) for q in raw_quote):
                if any(q.strip() for q in raw_quote):
                    counts["with_evidence_quote"] += 1
            else:
                errors.append(f"Entry {eid}: 'evidence_quote' must be a string or list of strings.")

        # Optional ledger_targets field + validation against loaded ledger
        raw_targets = entry.get("ledger_targets")
        ledger_targets: list[str] = []
        if raw_targets is not None:
            if isinstance(raw_targets, bool) or not isinstance(raw_targets, (list, tuple, str)):
                errors.append(f"Entry {eid}: 'ledger_targets' must be a list of ledger IDs.")
            else:
                ledger_targets = _as_str_list(raw_targets)
                if known_ledger_ids is not None and ledger_targets:
                    unknown_targets = [t for t in ledger_targets if t not in known_ledger_ids]
                    if unknown_targets:
                        errors.append(
                            f"Entry {eid}: 'ledger_targets' references unknown ledger ID(s): {unknown_targets}."
                        )

        raw_prose_only = entry.get("prose_only")
        if raw_prose_only is not None and not isinstance(raw_prose_only, bool):
            errors.append(f"Entry {eid}: 'prose_only' must be a boolean (true/false).")
            prose_only = False
        else:
            prose_only = bool(raw_prose_only)

        raw_status = entry.get("status")
        if raw_status is None or isinstance(raw_status, bool) or not str(raw_status).strip():
            errors.append(
                f"Entry {eid}: missing 'status' (expected one of {sorted(VALID_LIT_AUDIT_STATUSES)})."
            )
            counts["invalid_status"] += 1
            continue
        status = str(raw_status).strip().lower()
        if status not in VALID_LIT_AUDIT_STATUSES:
            errors.append(
                f"Entry {eid}: invalid status {raw_status!r} "
                f"(expected one of {sorted(VALID_LIT_AUDIT_STATUSES)})."
            )
            counts["invalid_status"] += 1
            continue

        counts[status] += 1
        if status in RESOLVED_LIT_AUDIT_STATUSES:
            counts["resolved"] += 1

        raw_note = entry.get("resolution_note")
        note_str = "" if (raw_note is None or isinstance(raw_note, bool)) else str(raw_note).strip()
        raw_backend = entry.get("backend")
        backend_str = (
            "" if (raw_backend is None or isinstance(raw_backend, bool)) else str(raw_backend).strip()
        )
        raw_date = entry.get("date")
        has_date_value = raw_date is not None and not (isinstance(raw_date, str) and not raw_date.strip())
        parsed_date = _parse_iso_date(raw_date) if has_date_value else None

        if status == "open":
            msg = f"Entry {eid}: status is 'open' (unresolved external recall query)."
            if require_all_resolved:
                errors.append(msg)
            else:
                warnings.append(msg)
            if has_date_value and parsed_date is None:
                errors.append(f"Entry {eid}: invalid ISO date {raw_date!r} (expected YYYY-MM-DD).")
            continue

        # Resolved statuses: validated | patched | deferred_with_rationale
        if not note_str:
            if status == "deferred_with_rationale":
                errors.append(
                    f"Entry {eid}: status='deferred_with_rationale' requires a non-empty 'resolution_note' rationale."
                )
            else:
                errors.append(
                    f"Entry {eid}: status={status!r} requires a non-empty 'resolution_note'."
                )

        if status == "patched":
            if ledger_targets:
                counts["patched_with_ledger_targets"] += 1
            elif prose_only:
                counts["patched_prose_only"] += 1
                if "prose_only_rationale" in entry:
                    raw_pr = entry.get("prose_only_rationale")
                    if not isinstance(raw_pr, str) or not raw_pr.strip():
                        errors.append(
                            f"Entry {eid}: 'prose_only: true' with 'prose_only_rationale' requires a non-empty rationale string."
                        )
            else:
                counts["patched_missing_ledger_targets"] += 1
                warnings.append(
                    f"Entry {eid}: status='patched' has no 'ledger_targets' (claims/facts/questions IDs "
                    f"updated) and is not marked 'prose_only: true' with rationale; verify literature "
                    f"findings were propagated into the YAML ledger rather than prose only."
                )

        if status in ("validated", "patched"):
            if not backend_str:
                errors.append(
                    f"Entry {eid}: status={status!r} requires a non-empty 'backend' (e.g. edison, pubmed, manual_web)."
                )
            if not has_date_value:
                errors.append(
                    f"Entry {eid}: status={status!r} requires an execution 'date' (YYYY-MM-DD)."
                )
            elif parsed_date is None:
                errors.append(f"Entry {eid}: invalid ISO date {raw_date!r} (expected YYYY-MM-DD).")
        else:
            # deferred_with_rationale
            if has_date_value and parsed_date is None:
                errors.append(f"Entry {eid}: invalid ISO date {raw_date!r} (expected YYYY-MM-DD).")
            elif not has_date_value:
                warnings.append(
                    f"Entry {eid}: status='deferred_with_rationale' has no 'date' recorded."
                )

        if parsed_date is not None:
            age_days = (ref_today - parsed_date).days
            if age_days > max_age_days:
                counts["stale"] += 1
                errors.append(
                    f"Entry {eid}: audit date {parsed_date.isoformat()} is {age_days} days old "
                    f"(exceeds max_age_days={max_age_days})."
                )
            elif age_days < -1:
                warnings.append(
                    f"Entry {eid}: audit date {parsed_date.isoformat()} is in the future relative to {ref_today.isoformat()}."
                )

    return {
        "ok": len(errors) == 0,
        "log_path": str(path),
        "max_age_days": max_age_days,
        "require_all_resolved": require_all_resolved,
        "errors": errors,
        "warnings": warnings,
        "counts": counts,
    }


audit_lit_audit_compliance = check_lit_audit_log


def _resolve_edison_job_name(job_type: str, job_names_cls: Any) -> tuple[str, Any]:
    key = str(job_type or "literature_high").strip().lower()
    attr = _EDISON_JOB_MAP.get(key)
    if attr is None:
        raise ValueError(
            f"Unsupported job_type {job_type!r} for Edison backend "
            f"(expected one of {sorted(_EDISON_JOB_MAP)})."
        )
    if not hasattr(job_names_cls, attr):
        raise RuntimeError(f"edison_client.JobNames does not expose '{attr}'.")
    return attr, getattr(job_names_cls, attr)


def _extract_response_field(resp: Any, name: str, default: Any = None) -> Any:
    if isinstance(resp, dict):
        return resp.get(name, default)
    return getattr(resp, name, default)


def _format_single_result_md(rec: dict[str, Any]) -> str:
    src_ids = ", ".join(f"`{s}`" for s in (rec.get("source_ids") or [])) or "`general`"
    body = rec.get("formatted_answer") or rec.get("answer") or ""
    lines = [
        f"# External Recall Result `{rec['id']}`",
        "",
        f"- **Failure Class:** `{rec.get('failure_class') or 'unspecified'}`",
        f"- **Backend / Job:** `{rec.get('backend', 'edison')}` (`{rec.get('edison_job') or rec.get('job_type')}`)",
        f"- **Date:** `{rec.get('date', '')}`",
        f"- **Status:** `{'ok' if rec.get('ok') else 'failed'}`"
        + (f" (task_id: `{rec['task_id']}`)" if rec.get("task_id") else ""),
        f"- **Sources:** {src_ids}",
        "",
        "## Query",
        "",
        f"> {rec.get('query', '')}",
        "",
        "## External Response",
        "",
    ]
    if body:
        lines.append(str(body).strip())
    elif rec.get("error"):
        lines.append(f"**ERROR:** {rec['error']}")
    else:
        lines.append("*(empty response)*")
    lines.append("")
    return "\n".join(lines)


def _supports_timeout_kwarg(fn: Any) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD or param.name == "timeout":
            return True
    return False


def run_lit_audit_edison(
    plan_path: Path | str,
    out_dir: Path | str,
    *,
    max_concurrent: int = 4,
    timeout: int = 2400,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Execute a planned external literature audit via ``edison_client`` with per-query caching.

    Lazily imports ``edison_client`` (``EdisonClient``, ``JobNames``) only when called.
    Caches each query as ``<out_dir>/<id>.json`` and ``<out_dir>/<id>.md``, maps
    ``job_type`` (``precedent`` -> ``PRECEDENT``, ``literature_high`` -> ``LITERATURE_HIGH``),
    and writes aggregated ``<out_dir>/lit_audit_results.json``.
    """
    if isinstance(max_concurrent, bool) or not isinstance(max_concurrent, int) or max_concurrent < 1:
        raise ValueError(f"max_concurrent must be an integer >= 1 (got {max_concurrent!r})")
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
        raise ValueError(f"timeout must be > 0 (got {timeout!r})")

    plan_p = Path(plan_path)
    if not plan_p.is_file():
        raise FileNotFoundError(f"Plan file does not exist: {plan_p}")
    plan = _load_structured_file(plan_p)
    if not isinstance(plan, dict) or not isinstance(plan.get("queries"), list):
        raise ValueError(f"{plan_p}: expected a mapping with a 'queries' list.")

    queries: list[dict[str, Any]] = []
    seen_qids: set[str] = set()
    for idx, q in enumerate(plan["queries"], start=1):
        if not isinstance(q, dict):
            raise ValueError(f"{plan_p}: query #{idx} must be a mapping.")
        qid = _safe_query_id(str(q.get("id") or f"LA-{idx:02d}"))
        if qid in seen_qids:
            raise ValueError(f"{plan_p}: duplicate query id '{qid}'.")
        seen_qids.add(qid)
        qtext = str(q.get("query") or "").strip()
        if not qtext:
            raise ValueError(f"{plan_p}: query '{qid}' missing non-empty 'query'.")
        queries.append(
            {
                "id": qid,
                "failure_class": str(q.get("failure_class") or ""),
                "job_type": str(q.get("job_type") or "literature_high").strip().lower(),
                "source_ids": _as_str_list(q.get("source_ids")),
                "query": qtext,
            }
        )

    try:
        from edison_client import EdisonClient, JobNames
    except ImportError as exc:
        raise RuntimeError(
            "Optional dependency 'edison-client' is not installed. "
            "Install it with `pip install edison-client` and set "
            "EDISON_PLATFORM_API_KEY (or EDISON_API_KEY) before running `--backend edison`."
        ) from exc

    resolved_key = (
        (api_key or "").strip()
        or os.environ.get("EDISON_PLATFORM_API_KEY", "").strip()
        or os.environ.get("EDISON_API_KEY", "").strip()
    )
    if not resolved_key:
        raise RuntimeError(
            "Missing Edison API key. Set EDISON_PLATFORM_API_KEY (or EDISON_API_KEY) "
            "in your environment or pass `api_key=...` to run `--backend edison`."
        )

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    # Check per-query cache first
    results_by_id: dict[str, dict[str, Any]] = {}
    pending: list[dict[str, Any]] = []
    for q in queries:
        qid = q["id"]
        q_json = out_root / f"{qid}.json"
        q_md = out_root / f"{qid}.md"
        if q_json.is_file():
            try:
                cached = json.loads(q_json.read_text(encoding="utf-8"))
            except Exception:
                cached = None
            if (
                isinstance(cached, dict)
                and cached.get("ok") is True
                and cached.get("query") == q["query"]
                and str(cached.get("job_type") or "").lower() == q["job_type"]
            ):
                rec = dict(cached)
                rec["from_cache"] = True
                rec["json_path"] = str(q_json)
                rec["md_path"] = str(q_md)
                if not q_md.is_file():
                    _atomic_write_text(q_md, _format_single_result_md(rec))
                results_by_id[qid] = rec
                continue
        pending.append(q)

    if pending:
        client = EdisonClient(api_key=resolved_key)
        pass_timeout = _supports_timeout_kwarg(client.run_tasks_until_done)

        def _exec_one(q: dict[str, Any]) -> dict[str, Any]:
            qid = q["id"]
            q_json = out_root / f"{qid}.json"
            q_md = out_root / f"{qid}.md"
            t0 = time.monotonic()
            edison_job_label = ""
            try:
                edison_job_label, job_enum = _resolve_edison_job_name(q["job_type"], JobNames)
                task_data = {"name": job_enum, "query": q["query"]}
                if pass_timeout:
                    raw_resp = client.run_tasks_until_done(task_data, timeout=timeout)
                else:
                    raw_resp = client.run_tasks_until_done(task_data)

                if isinstance(raw_resp, (list, tuple)):
                    resp = raw_resp[0] if raw_resp else None
                else:
                    resp = raw_resp

                if resp is None:
                    raise RuntimeError("Edison returned an empty response list.")

                answer_val = _extract_response_field(resp, "answer", "")
                formatted_val = _extract_response_field(resp, "formatted_answer", "")
                status_val = _extract_response_field(resp, "status", None)
                success_val = _extract_response_field(resp, "success", None)
                task_id_val = _extract_response_field(resp, "task_id", None) or _extract_response_field(
                    resp, "id", None
                )

                answer_str = "" if answer_val is None else str(answer_val)
                formatted_str = "" if formatted_val is None else str(formatted_val)
                status_str = "" if status_val is None else str(status_val)
                failed_status = status_str.lower() in ("failed", "error", "timeout", "cancelled")
                ok = (success_val is not False) and (not failed_status) and bool(formatted_str.strip() or answer_str.strip())
                err_msg = None if ok else (
                    f"Edison task did not succeed (status={status_str or 'unknown'}, success={success_val!r})."
                )

                rec: dict[str, Any] = {
                    "id": qid,
                    "failure_class": q["failure_class"],
                    "job_type": q["job_type"],
                    "edison_job": edison_job_label,
                    "source_ids": q["source_ids"],
                    "query": q["query"],
                    "backend": "edison",
                    "date": _dt.date.today().isoformat(),
                    "ok": ok,
                    "from_cache": False,
                    "task_id": str(task_id_val) if task_id_val is not None else None,
                    "status": status_str or ("completed" if ok else "failed"),
                    "answer": answer_str,
                    "formatted_answer": formatted_str or answer_str,
                    "error": err_msg,
                    "elapsed_seconds": round(time.monotonic() - t0, 3),
                    "json_path": str(q_json),
                    "md_path": str(q_md),
                }
            except Exception as exc:
                rec = {
                    "id": qid,
                    "failure_class": q["failure_class"],
                    "job_type": q["job_type"],
                    "edison_job": edison_job_label or _EDISON_JOB_MAP.get(q["job_type"], ""),
                    "source_ids": q["source_ids"],
                    "query": q["query"],
                    "backend": "edison",
                    "date": _dt.date.today().isoformat(),
                    "ok": False,
                    "from_cache": False,
                    "task_id": None,
                    "status": "error",
                    "answer": "",
                    "formatted_answer": "",
                    "error": str(exc),
                    "elapsed_seconds": round(time.monotonic() - t0, 3),
                    "json_path": str(q_json),
                    "md_path": str(q_md),
                }

            _atomic_write_text(q_json, json.dumps(rec, indent=2) + "\n")
            _atomic_write_text(q_md, _format_single_result_md(rec))
            return rec

        workers = min(max_concurrent, len(pending))
        if workers == 1:
            for q in pending:
                r = _exec_one(q)
                results_by_id[r["id"]] = r
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [pool.submit(_exec_one, q) for q in pending]
                for fut in concurrent.futures.as_completed(futs):
                    r = fut.result()
                    results_by_id[r["id"]] = r

    ordered_results = [results_by_id[q["id"]] for q in queries]
    results_json_path = out_root / "lit_audit_results.json"
    summary: dict[str, Any] = {
        "schema_version": 1,
        "backend": "edison",
        "plan_path": str(plan_p),
        "out_dir": str(out_root),
        "executed_on": _dt.date.today().isoformat(),
        "n_queries": len(ordered_results),
        "n_ok": sum(1 for r in ordered_results if r["ok"]),
        "n_failed": sum(1 for r in ordered_results if not r["ok"]),
        "n_cached": sum(1 for r in ordered_results if r.get("from_cache")),
        "ok": all(r["ok"] for r in ordered_results),
        "results_path": str(results_json_path),
        "results": ordered_results,
    }
    _atomic_write_text(results_json_path, json.dumps(summary, indent=2) + "\n")
    return summary
