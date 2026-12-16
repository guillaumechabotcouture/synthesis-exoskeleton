"""Deterministic forensic auditor for computational/modeling study outputs.

Invariants enforced:
  - Missing evidence stays `None` (unknown), never silently coerced to `0` or `clean=True`.
  - Full floating-point and scientific-notation parsing (`8e-2` -> `0.08`, never `8.0`).
  - Relative paths in `studies.yaml` resolve against `studies.yaml.parent`.
"""

from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path
from typing import Any

import yaml

_FLOAT_RE = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"


def _parse_float(val: Any) -> tuple[float | None, bool]:
    """Return `(value, is_malformed)`. Empty strings return `(None, False)`."""
    if val is None:
        return None, False
    s = str(val).strip()
    if s == "":
        return None, False
    try:
        return float(s), False
    except (TypeError, ValueError):
        return None, True


def _load_json(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    if not path.exists():
        return None, None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return None, f"{path.name}: expected JSON object"
        return data, None
    except Exception as exc:
        return None, f"{path.name}: {exc}"


def audit_scenarios_csv(csv_path: Path) -> dict[str, Any]:
    """Check numeric integrity of a scenarios.csv file (empty, malformed, NaN, Inf, CrI order)."""
    if not csv_path.exists():
        return {"exists": False, "clean": False, "reason": "missing_file"}

    n_rows = 0
    n_nan = 0
    n_inf = 0
    n_malformed = 0
    n_bad_cri = 0
    n_point_outside_cri = 0
    n_numeric_checked = 0
    metrics: set[str] = set()

    with csv_path.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        cols = reader.fieldnames or []
        pt_col = next((c for c in ("point", "median", "p50", "mean", "value", "estimate") if c in cols), None)
        lo_col = next((c for c in ("ci_low", "p025", "lo", "low", "q025", "lower_95") if c in cols), None)
        hi_col = next((c for c in ("ci_high", "p975", "hi", "high", "q975", "upper_95") if c in cols), None)
        checked_cols = [c for c in (pt_col, lo_col, hi_col) if c is not None]

        for row in reader:
            n_rows += 1
            if "metric" in row and row["metric"]:
                metrics.add(row["metric"])
            vals: dict[str, float | None] = {}
            for col in checked_cols:
                v, malformed = _parse_float(row.get(col))
                if malformed:
                    n_malformed += 1
                    vals[col] = None
                    continue
                if v is not None:
                    n_numeric_checked += 1
                    if math.isnan(v):
                        n_nan += 1
                    elif math.isinf(v):
                        n_inf += 1
                vals[col] = v

            if lo_col and hi_col:
                lo = vals.get(lo_col)
                hi = vals.get(hi_col)
                pt = vals.get(pt_col) if pt_col else None
                if lo is not None and hi is not None and math.isfinite(lo) and math.isfinite(hi):
                    tol = max(1e-12, 1e-9 * max(abs(lo), abs(hi)))
                    if lo > hi + tol:
                        n_bad_cri += 1
                    if pt is not None and math.isfinite(pt):
                        pt_tol = max(1e-12, 1e-6 * max(abs(lo), abs(hi), abs(pt)))
                        if pt < lo - pt_tol or pt > hi + pt_tol:
                            n_point_outside_cri += 1

    has_schema = len(checked_cols) > 0
    clean = (
        has_schema
        and n_rows > 0
        and n_numeric_checked > 0
        and n_nan == 0
        and n_inf == 0
        and n_malformed == 0
        and n_bad_cri == 0
    )
    return {
        "exists": True,
        "rows": n_rows,
        "matched_columns": {"point": pt_col, "ci_low": lo_col, "ci_high": hi_col},
        "numeric_checked": n_numeric_checked,
        "n_metrics": len(metrics),
        "nan_count": n_nan,
        "inf_count": n_inf,
        "malformed_count": n_malformed,
        "bad_cri_order": n_bad_cri,
        "point_outside_cri": n_point_outside_cri,
        "clean": clean,
    }


def _parse_open_pivotal_cell(raw_val: str) -> list[str] | None:
    s = raw_val.strip()
    if not s or s.lower() in ("none", "[]", "n/a", "-"):
        return []
    if s.startswith("["):
        try:
            parsed = json.loads(s)
            if isinstance(parsed, list):
                return [str(x) for x in parsed]
        except Exception:
            pass
    # Handle Wave-1 comma-separated IDs (e.g. "math:1, signoff:2")
    parts = [p.strip().strip("'\"") for p in s.split(",") if p.strip()]
    return parts if parts else None


def _parse_governance_appendix(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"exists": False}
    text = path.read_text(encoding="utf-8")
    out: dict[str, Any] = {"exists": True, "open_pivotal_count": None}

    m_adm = re.search(r"`study_admission`\s*\|\s*([a-zA-Z0-9_\-]+)", text)
    if m_adm:
        out["study_admission"] = m_adm.group(1)

    m_tiers = re.search(r"`tier_counts`\s*\|\s*(\{[^|\n]+\})", text)
    if m_tiers:
        try:
            out["tier_counts"] = json.loads(m_tiers.group(1).strip())
        except Exception:
            out["tier_counts_parse_error"] = m_tiers.group(1).strip()

    m_open = re.search(r"`open_pivotal_fixable`\s*\|\s*([^|\n]+)", text)
    if m_open:
        parsed_open = _parse_open_pivotal_cell(m_open.group(1))
        if parsed_open is not None:
            out["open_pivotal_fixable"] = parsed_open
            out["open_pivotal_count"] = len(parsed_open)

    for key in ("posterior_ess", "posterior_rhat", "holdout_wape"):
        m = re.search(rf'"{key}":\s*({_FLOAT_RE})', text)
        if m:
            try:
                out[key] = float(m.group(1))
            except ValueError:
                pass
    return out


def audit_study_dir(study_dir: Path | str, study_id: str | None = None) -> dict[str, Any]:
    """Audit a single study directory (accepts job root or output/ dir)."""
    root = Path(study_dir)
    if (root / "scenarios.csv").exists() or (root / "answer.json").exists():
        out_dir = root
        app_dir = root.parent
    elif (root / "out" / "app" / "output").exists():
        out_dir = root / "out" / "app" / "output"
        app_dir = root / "out" / "app"
    elif (root / "output").exists():
        out_dir = root / "output"
        app_dir = root
    else:
        return {"study_id": study_id or root.name, "exists": False, "path": str(root)}

    errors: list[str] = []
    meta, e1 = _load_json(app_dir / "v3_run_meta.json")
    if meta is None and e1 is None:
        meta, e1 = _load_json(out_dir / "v3_run_meta.json")
    if e1:
        errors.append(e1)
    meta = meta or {}

    seal, e2 = _load_json(out_dir / "holdout_seal_audit.json")
    if e2:
        errors.append(e2)
    seal = seal or {}

    gov = _parse_governance_appendix(out_dir / "governance_appendix.md")
    scen = audit_scenarios_csv(out_dir / "scenarios.csv")

    cost = meta.get("total_cost_usd")
    if cost is None:
        cost = meta.get("cost_usd")

    return {
        "study_id": study_id or root.name,
        "exists": True,
        "output_dir": str(out_dir),
        "verify_ok": meta.get("verify_ok"),
        "cost_usd": cost,
        "study_admission": gov.get("study_admission"),
        "tier_counts": gov.get("tier_counts"),
        "open_pivotal_count": gov.get("open_pivotal_count"),
        "posterior_ess": gov.get("posterior_ess"),
        "posterior_rhat": gov.get("posterior_rhat"),
        "holdout_wape": gov.get("holdout_wape"),
        "holdout_looks": seal.get("holdout_looks"),
        "seal_status": seal.get("seal_status"),
        "scenarios": scen,
        "errors": errors,
    }


def audit_studies_registry(studies_yaml: Path | str) -> dict[str, dict[str, Any]]:
    """Audit every study listed in a project-local studies.yaml file."""
    path = Path(studies_yaml)
    if not path.is_file():
        raise FileNotFoundError(f"Studies registry does not exist: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    items = raw if isinstance(raw, list) else raw.get("studies", [])
    if not isinstance(items, list):
        raise ValueError(f"{path}: expected list of studies")

    results: dict[str, dict[str, Any]] = {}
    for item in items:
        if not isinstance(item, dict) or not item.get("study_id") or not item.get("path"):
            raise ValueError(f"{path}: each study entry requires 'study_id' and 'path'")
        sid = str(item["study_id"]).strip()
        if sid in results:
            raise ValueError(f"{path}: duplicate study_id '{sid}'")
        study_path = Path(str(item["path"]))
        if not study_path.is_absolute():
            study_path = (path.parent / study_path).resolve()
        results[sid] = audit_study_dir(study_path, study_id=sid)
        results[sid]["wave"] = item.get("wave")
        results[sid]["status"] = item.get("status", "active")
    return results
