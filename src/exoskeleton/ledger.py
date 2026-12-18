"""Lightweight YAML ledger loader, validator, and snapshot serializer.

Design philosophy: minimal required fields, flexible extra keys preserved as-is,
while failing loudly on missing paths, malformed intervals, null bypasses, or
unresolved pivotal critiques sitting beneath high_confidence claims.
"""

from __future__ import annotations

import copy
import datetime as _dt
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

import yaml

VALID_TIERS = {
    "high_confidence",
    "directional_conditional",
    "evidence_limited",
    "exploratory_withheld",
    "retracted",
}

VALID_CRITIQUE_STATUSES = {"open", "resolved", "evidence_limited", "dissent"}
VALID_SEVERITIES = {"pivotal", "non_pivotal"}
VALID_AUTHOR_TYPES = {"human", "ai_agent"}
VALID_READMISSION_STATUSES = {"directional_only", "admitted"}

_LEDGER_MAGNITUDE_RE = re.compile(
    r"(?:"
    r"\$\s*[0-9][0-9,]*(?:\.[0-9]+)?(?:\s*[kKmMbB])?(?:/[A-Za-z][A-Za-z0-9_-]*)?"
    r"|\b(?:USD|EUR)\s*[0-9][0-9,]*(?:\.[0-9]+)?(?:\s*[kKmMbB])?(?:/[A-Za-z][A-Za-z0-9_-]*)?"
    r"|\b(?:ICER|NMB|ROI|BCR)\b[^\n|.;]{0,30}[0-9]"
    r"|\b[0-9][0-9,]*(?:\.[0-9]+)?\s*(?:per\s+(?:DALY|QALY|YLL|LYG|case|death|life|unit|person|averted)|/\s*(?:DALY|QALY|YLL|LYG|case|death|unit))\b"
    r"|\b[0-9]+(?:\.[0-9]+)?%\s*(?:reduction|decrease|increase|averted|lower|higher|fewer|more|drop|gain|incidence|mortality)\b"
    r")",
    re.IGNORECASE,
)

_AI_AUTHOR_TOKENS = (
    "claude",
    "codex",
    "gpt",
    "gemini",
    "openai",
    "anthropic",
    "deepseek",
    "llama",
    "sonnet",
    "opus",
    "haiku",
    "audit",
    "specialist",
    "critic",
    "hybrid",
    "exoskeleton",
    "agent",
    "llm",
    "bot",
    "model",
    "pipeline",
    "scout",
    "skeptic",
    "contrarian",
    "investigator",
    "gatekeeper",
    "triage",
    "patcher",
    "planner",
    "automated",
)
_SHORT_AI_TOKEN_RE = re.compile(r"(?<![a-z0-9])(?:o1|o3|o4)(?![a-z0-9])")
_HUMAN_MARKER_RE = re.compile(r"(?<!non[-_ ])(?<![a-z0-9])human(?![a-z0-9])")

_FILES = {
    "facts": ("facts.yaml", "id"),
    "studies": ("studies.yaml", "study_id"),
    "claims": ("claims.yaml", "claim_id"),
    "critiques": ("critiques.yaml", "critique_id"),
    "notes": ("notes.yaml", "note_id"),
}


def _as_str_list(val: Any) -> list[str]:
    if val is None:
        return []
    if isinstance(val, (list, tuple)):
        return [str(x).strip() for x in val if x is not None and str(x).strip()]
    s = str(val).strip()
    return [s] if s else []


def _normalize_severity(raw: Any) -> str | None:
    if raw is None:
        return None
    s = str(raw).strip().lower().replace("-", "_").replace(" ", "_")
    if s in VALID_SEVERITIES:
        return s
    return None


def _normalize_author_type(raw: Any) -> str | None:
    if raw is None:
        return None
    s = str(raw).strip().lower().replace("-", "_").replace(" ", "_")
    if not s:
        return None
    if s in VALID_AUTHOR_TYPES:
        return s
    return None


def classify_author_type(entry: dict[str, Any] | None) -> str:
    """Classify a critique or note entry as `'human'` or `'ai_agent'`.

    Explicit `author_type` wins when valid. When omitted, defaults conservatively to
    `'ai_agent'` unless unmistakably marked human, so AI-generated reviews are never
    mislabeled as human expert sign-off.
    """
    if not isinstance(entry, dict):
        return "ai_agent"

    explicit = _normalize_author_type(entry.get("author_type"))
    if explicit is not None:
        return explicit

    if entry.get("provider") or entry.get("model"):
        return "ai_agent"

    author = str(entry.get("author") or "").strip().lower()
    if not author:
        return "ai_agent"

    if any(tok in author for tok in _AI_AUTHOR_TOKENS) or _SHORT_AI_TOKEN_RE.search(author):
        return "ai_agent"

    if _HUMAN_MARKER_RE.search(author):
        return "human"

    return "ai_agent"


def summarize_review_provenance(
    ledger: dict[str, dict[str, dict[str, Any]]],
) -> dict[str, int]:
    """Count human vs. AI-agent critiques and notes across a loaded ledger."""
    critiques_vals = list((ledger.get("critiques") or {}).values())
    notes_vals = list((ledger.get("notes") or {}).values())
    return {
        "human_critiques": sum(1 for c in critiques_vals if classify_author_type(c) == "human"),
        "ai_critiques": sum(1 for c in critiques_vals if classify_author_type(c) != "human"),
        "human_notes": sum(1 for n in notes_vals if classify_author_type(n) == "human"),
        "ai_notes": sum(1 for n in notes_vals if classify_author_type(n) != "human"),
    }


def _normalize_json_scalars(obj: Any) -> Any:
    """Recursively convert YAML date/datetime scalars to ISO strings for JSON export."""
    if isinstance(obj, (_dt.date, _dt.datetime)):
        return obj.isoformat()
    if isinstance(obj, dict):
        return {str(k): _normalize_json_scalars(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_normalize_json_scalars(v) for v in obj]
    return obj


def _read_yaml_items(path: Path, section: str) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if raw is None:
        return []
    if isinstance(raw, list):
        items = raw
    elif isinstance(raw, dict) and section in raw:
        items = raw[section] or []
    else:
        raise ValueError(f"{path}: expected a YAML list or mapping with key '{section}'")
    if not isinstance(items, list):
        raise ValueError(f"{path}: section '{section}' must be a list")
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError(f"{path}: entry #{idx + 1} must be a mapping")
    return items


def load_ledger(ledger_dir: Path | str) -> dict[str, dict[str, dict[str, Any]]]:
    """Load all available YAML files from an existing project-local ledger directory."""
    root = Path(ledger_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Ledger directory does not exist: {root}")

    ledger: dict[str, dict[str, dict[str, Any]]] = {k: {} for k in _FILES}
    any_file = False

    for section, (filename, id_field) in _FILES.items():
        fpath = root / filename
        if fpath.exists():
            any_file = True
        for item in _read_yaml_items(fpath, section):
            raw_id = item.get(id_field)
            if raw_id is None or not str(raw_id).strip():
                raise ValueError(f"{filename}: entry missing non-empty '{id_field}'")
            key = str(raw_id).strip()
            if key in ledger[section]:
                raise ValueError(f"{filename}: duplicate {id_field} '{key}'")
            ledger[section][key] = dict(item)

    if not any_file:
        raise ValueError(f"Ledger directory '{root}' contains no recognized YAML ledger files.")

    return ledger


def _is_model_derived_fact(fact: dict[str, Any] | None) -> bool:
    """Return True if a fact's `source_type` indicates a model-derived output (e.g., `model_output`)."""
    if not isinstance(fact, dict):
        return False
    st = str(fact.get("source_type") or "").strip().lower()
    return st.startswith("model")


def _claim_quotes_study_magnitudes(claim: dict[str, Any], study_id: str) -> bool:
    """Return True if a claim's headline, claim text, or evidence_table pairs `study_id` with policy magnitudes."""
    pat = re.compile(rf"(?<![A-Za-z0-9_-]){re.escape(study_id)}(?![A-Za-z0-9_-])")
    for key in ("headline", "claim", "range_summary"):
        txt = str(claim.get(key) or "")
        if txt and pat.search(txt) and _LEDGER_MAGNITUDE_RE.search(txt):
            return True
    tbl = claim.get("evidence_table")
    if isinstance(tbl, dict):
        for row in tbl.get("rows") or []:
            row_txt = " ".join(str(cell) for cell in row) if isinstance(row, (list, tuple)) else str(row)
            if pat.search(row_txt) and _LEDGER_MAGNITUDE_RE.search(row_txt):
                return True
    elif isinstance(tbl, list):
        for row in tbl:
            row_txt = (
                " ".join(f"{k}: {v}" for k, v in row.items())
                if isinstance(row, dict)
                else str(row)
            )
            if pat.search(row_txt) and _LEDGER_MAGNITUDE_RE.search(row_txt):
                return True
    return False


def validate_ledger(ledger: dict[str, dict[str, dict[str, Any]]]) -> list[str]:
    """Run authoritative integrity and epistemic-guardrail checks across the ledger."""
    errors: list[str] = []
    facts = ledger.get("facts", {})
    studies = ledger.get("studies", {})
    claims = ledger.get("claims", {})
    critiques = ledger.get("critiques", {})
    notes = ledger.get("notes", {})

    # 1. Fact numeric interval sanity (finite floats, ci_low <= ci_high)
    for fid, f in sorted(facts.items()):
        if not str(f.get("statement") or "").strip():
            errors.append(f"Fact {fid}: missing 'statement'")
        lo, hi = f.get("ci_low"), f.get("ci_high")
        lo_f = hi_f = None
        if lo is not None:
            try:
                lo_f = float(lo)
                if not math.isfinite(lo_f):
                    errors.append(f"Fact {fid}: non-finite ci_low ({lo})")
            except (TypeError, ValueError):
                errors.append(f"Fact {fid}: non-numeric ci_low ({lo!r})")
        if hi is not None:
            try:
                hi_f = float(hi)
                if not math.isfinite(hi_f):
                    errors.append(f"Fact {fid}: non-finite ci_high ({hi})")
            except (TypeError, ValueError):
                errors.append(f"Fact {fid}: non-numeric ci_high ({hi!r})")
        if lo_f is not None and hi_f is not None and math.isfinite(lo_f) and math.isfinite(hi_f):
            if lo_f > hi_f:
                errors.append(f"Fact {fid}: ci_low ({lo_f}) > ci_high ({hi_f})")

    # 1b. Study optional readmission schema validation
    for sid, st in sorted(studies.items()):
        raw_readm = st.get("readmission")
        if raw_readm is not None:
            if not isinstance(raw_readm, dict):
                errors.append(f"Study {sid}: 'readmission' must be a mapping")
            else:
                r_status = str(raw_readm.get("status") or "").strip().lower().replace("-", "_").replace(" ", "_")
                if r_status not in VALID_READMISSION_STATUSES:
                    errors.append(
                        f"Study {sid}: invalid readmission.status {raw_readm.get('status')!r} "
                        f"(use 'directional_only' or 'admitted')"
                    )
                approved_by = raw_readm.get("approved_by")
                if not isinstance(approved_by, str) or not approved_by.strip():
                    errors.append(f"Study {sid}: readmission requires a non-empty string 'approved_by'")
                rationale = raw_readm.get("rationale")
                if not isinstance(rationale, str) or not rationale.strip():
                    errors.append(f"Study {sid}: readmission requires a non-empty string 'rationale'")

    # 2. Claim references, tier validity, and superseded_by cycle checks
    for cid, c in sorted(claims.items()):
        if not str(c.get("claim") or "").strip():
            errors.append(f"Claim {cid}: missing 'claim' text")
        tier = c.get("tier")
        if tier is not None and tier not in VALID_TIERS:
            errors.append(f"Claim {cid}: invalid tier '{tier}'")
        raw_indep = c.get("independent_of_study_critiques")
        if raw_indep is not None and (not isinstance(raw_indep, str) or not raw_indep.strip()):
            errors.append(
                f"Claim {cid}: 'independent_of_study_critiques' must be a non-empty string rationale"
            )
        for fid in _as_str_list(c.get("supported_by_facts")) + _as_str_list(c.get("contradicted_by_facts")):
            if fid not in facts:
                errors.append(f"Claim {cid}: unknown fact reference '{fid}'")
        for sid in _as_str_list(c.get("supported_by_studies")) + _as_str_list(c.get("contradicted_by_studies")):
            if sid not in studies:
                errors.append(f"Claim {cid}: unknown study reference '{sid}'")
        sup = c.get("superseded_by")
        if sup is not None:
            sup_s = str(sup).strip()
            if sup_s == cid:
                errors.append(f"Claim {cid}: cannot supersede itself")
            elif sup_s not in claims:
                errors.append(f"Claim {cid}: unknown superseded_by target '{sup_s}'")

    # 3. Critique integrity & high_confidence blocking
    active_pivotal_study_critiques: dict[str, list[str]] = {}
    active_pivotal_claim_critiques: set[str] = set()
    for crid, cr in sorted(critiques.items()):
        raw_status = cr.get("status")
        status = "open" if raw_status is None else str(raw_status).strip().lower()
        if status not in VALID_CRITIQUE_STATUSES:
            errors.append(f"Critique {crid}: invalid status '{raw_status}'")

        raw_sev = cr.get("severity")
        sev = _normalize_severity(raw_sev) if raw_sev is not None else "non_pivotal"
        if sev is None:
            errors.append(f"Critique {crid}: invalid severity '{raw_sev}' (use 'pivotal' or 'non_pivotal')")

        raw_at = cr.get("author_type")
        if raw_at is not None and str(raw_at).strip() != "":
            if _normalize_author_type(raw_at) is None:
                errors.append(
                    f"Critique {crid}: invalid author_type '{raw_at}' (use 'human' or 'ai_agent')"
                )

        targets = _as_str_list(cr.get("targets"))
        if sev == "pivotal" and not targets:
            errors.append(f"Critique {crid}: pivotal critique must specify at least one target")

        for tid in targets:
            if tid != "general" and tid not in claims and tid not in studies and tid not in facts:
                errors.append(f"Critique {crid}: unknown target '{tid}'")

        raw_res = cr.get("resolution")
        if status == "resolved" and (raw_res is None or not str(raw_res).strip()):
            errors.append(f"Critique {crid}: status='resolved' requires a non-empty 'resolution'")

        if status in ("open", "dissent", "evidence_limited") and sev == "pivotal":
            for tid in targets:
                if tid in claims:
                    active_pivotal_claim_critiques.add(tid)
                    if claims[tid].get("tier") == "high_confidence":
                        errors.append(
                            f"Claim {tid}: marked 'high_confidence' while pivotal critique {crid} is '{status}'"
                        )
                if tid in studies:
                    active_pivotal_study_critiques.setdefault(tid, []).append(crid)

    # High-confidence claims citing studies with active pivotal critiques MUST fail unless
    # supported_by_studies is empty OR an explicit non-empty 'independent_of_study_critiques'
    # rationale is set alongside primary facts (with no direct pivotal critique on the claim
    # and no policy magnitudes quoted from that study).
    for cid, c in sorted(claims.items()):
        if c.get("tier") != "high_confidence":
            continue
        sup_studies = _as_str_list(c.get("supported_by_studies"))
        if not sup_studies:
            continue
        sup_facts = _as_str_list(c.get("supported_by_facts"))
        non_model_facts = [fid for fid in sup_facts if not _is_model_derived_fact(facts.get(fid))]
        raw_indep = c.get("independent_of_study_critiques")
        indep_rationale = raw_indep.strip() if isinstance(raw_indep, str) else ""
        for sid in sup_studies:
            if sid not in active_pivotal_study_critiques:
                continue
            cr_list = ", ".join(active_pivotal_study_critiques[sid])
            if indep_rationale and non_model_facts and cid not in active_pivotal_claim_critiques:
                if _claim_quotes_study_magnitudes(c, sid):
                    errors.append(
                        f"Claim {cid}: 'high_confidence' claim sets 'independent_of_study_critiques' "
                        f"but still quotes policy magnitudes from study '{sid}' which has active "
                        f"pivotal critique(s): {cr_list}"
                    )
                continue
            if indep_rationale and sup_facts and not non_model_facts:
                errors.append(
                    f"Claim {cid}: 'high_confidence' claim cannot waive active pivotal critique(s) "
                    f"({cr_list}) on study '{sid}' using model-derived facts only ({sup_facts}); "
                    f"non-model primary facts are required"
                )
            elif sup_facts:
                errors.append(
                    f"Claim {cid}: 'high_confidence' claim cites study '{sid}' with active pivotal "
                    f"critique(s) ({cr_list}); attaching 'supported_by_facts' alone does not bypass "
                    f"study critiques without an explicit 'independent_of_study_critiques' rationale "
                    f"backed by non-model primary facts (or removing '{sid}' from supported_by_studies)"
                )
            else:
                errors.append(
                    f"Claim {cid}: 'high_confidence' claim depends on study '{sid}' "
                    f"with active pivotal critique(s): {cr_list}"
                )

    # 4. Notes reference & author_type checks
    for nid, n in sorted(notes.items()):
        raw_at = n.get("author_type")
        if raw_at is not None and str(raw_at).strip() != "":
            if _normalize_author_type(raw_at) is None:
                errors.append(
                    f"Note {nid}: invalid author_type '{raw_at}' (use 'human' or 'ai_agent')"
                )
        for tid in _as_str_list(n.get("targets")):
            if tid != "general" and tid not in claims and tid not in studies and tid not in facts:
                errors.append(f"Note {nid}: unknown target '{tid}'")

    return errors


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def compute_ledger_hashes(ledger_dir: Path | str) -> dict[str, Any]:
    """Compute per-file and aggregate SHA-256 digests over all YAML files in `ledger_dir`."""
    root = Path(ledger_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Ledger directory does not exist: {root}")
    files: dict[str, str] = {}
    for p in sorted(root.iterdir()):
        if p.is_file() and p.suffix.lower() in (".yaml", ".yml"):
            files[p.name] = _sha256_bytes(p.read_bytes())
    agg_payload = "\n".join(f"{name}:{digest}" for name, digest in sorted(files.items())).encode("utf-8")
    return {
        "algorithm": "sha256",
        "files": files,
        "ledger_sha256": _sha256_bytes(agg_payload),
    }


def export_snapshot(
    ledger: dict[str, dict[str, dict[str, Any]]],
    studies_audit: dict[str, Any] | None = None,
    *,
    ledger_dir: Path | str | None = None,
    studies_audit_path: Path | str | None = None,
) -> dict[str, Any]:
    """Produce a normalized, deep-copied, JSON-serializable snapshot with SHA-256 integrity hashes."""
    core = _normalize_json_scalars(
        {
            "counts": {k: len(v) for k, v in ledger.items()},
            "facts": copy.deepcopy(ledger.get("facts", {})),
            "studies": copy.deepcopy(ledger.get("studies", {})),
            "claims": copy.deepcopy(ledger.get("claims", {})),
            "critiques": copy.deepcopy(ledger.get("critiques", {})),
            "notes": copy.deepcopy(ledger.get("notes", {})),
            "studies_audit": copy.deepcopy(studies_audit or {}),
        }
    )
    canonical_bytes = json.dumps(core, sort_keys=True, separators=(",", ":")).encode("utf-8")
    integrity: dict[str, Any] = {
        "algorithm": "sha256",
        "snapshot_sha256": _sha256_bytes(canonical_bytes),
    }
    if ledger_dir is not None:
        lh = compute_ledger_hashes(ledger_dir)
        integrity["ledger_sha256"] = lh["ledger_sha256"]
        integrity["ledger_files_sha256"] = lh["files"]
    if studies_audit_path is not None:
        sap = Path(studies_audit_path)
        if not sap.is_file():
            raise FileNotFoundError(f"studies_audit_path does not exist: {sap}")
        integrity["studies_audit_sha256"] = _sha256_bytes(sap.read_bytes())
    core["integrity"] = integrity
    return core
