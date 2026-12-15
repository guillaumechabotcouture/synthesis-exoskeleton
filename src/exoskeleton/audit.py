"""Deterministic forensic auditor for modeling-agentic / computational study outputs."""

from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path
from typing import Any

import yaml


def _safe_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # pragma: no cover - corrupt JSON fallback
        return {"_parse_error": str(exc)}


def audit_scenarios_csv(csv_path: Path) -> dict[str, Any]:
    """Check numeric integrity of a scenarios.csv file (NaN, Inf, CrI ordering)."""
    if not csv_path.exists():
        return {"exists": False}

    n_rows = 0
    n_nan = 0
    n_inf = 0
    n_bad_cri = 0
    n_point_outside_cri = 0
    metrics: set[str] = set()

    with csv_path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        cols = reader.fieldnames or []
        pt_col = next((c for c in ("point", "median", "p50", "mean", "value") if c in cols), None)
        lo_col = next((c for c in ("ci_low", "p025", "lo", "low", "q025") if c in cols), None)
        hi_col = next((c for c in ("ci_high", "p975", "hi", "high", "q975") if c in cols), None)

        for row in reader:
            n_rows += 1
            if "metric" in row and row["metric"]:
                metrics.add(row["metric"])
            for col in (pt_col, lo_col, hi_col):
                if col and row.get(col) not in (None, ""):
                    v = _safe_float(row[col])
                    if v is None:
                        continue
                    if math.isnan(v):
                        n_nan += 1
                    elif math.isinf(v):
                        n_inf += 1

            if lo_col and hi_col:
                lo = _safe_float(row.get(lo_col))
                hi = _safe_float(row.get(hi_col))
                pt = _safe_float(row.get(pt_col)) if pt_col else None
                if lo is not None and hi is not None and not (math.isnan(lo) or math.isnan(hi)):
                    tol = 1e-6 * max(1.0, abs(lo), abs(hi))
                    if lo > hi + tol:
                        n_bad_cri += 1
                    if pt is not None and not math.isnan(pt):
                        pt_tol = 1e-5 * max(1.0, abs(lo), abs(hi), abs(pt))
                        if pt < lo - pt_tol or pt > hi + pt_tol:
                            n_point_outside_cri += 1

    return {
        "exists": True,
        "rows": n_rows,
        "n_metrics": len(metrics),
        "nan_count": n_nan,
        "inf_count": n_inf,
        "bad_cri_order": n_bad_cri,
        "point_outside_cri": n_point_outside_cri,
        "clean": (n_nan == 0 and n_inf == 0 and n_bad_cri == 0 and n_point_outside_cri == 0),
    }


def _parse_governance_appendix(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"exists": False}
    text = path.read_text(encoding="utf-8")
    out: dict[str, Any] = {"exists": True}

    m_adm = re.search(r"`study_admission`\s*\|\s*([a-zA-Z0-9_\-]+)", text)
    if m_adm:
        out["study_admission"] = m_adm.group(1)

    m_tiers = re.search(r"`tier_counts`\s*\|\s*(\{[^\n]+\})", text)
    if m_tiers:
        try:
            out["tier_counts"] = json.loads(m_tiers.group(1))
        except Exception:
            out["tier_counts_raw"] = m_tiers.group(1)

    m_open = re.search(r"`open_pivotal_fixable`\s*\|\s*(\[[^\n]+\])", text)
    if m_open:
        try:
            out["open_pivotal_fixable"] = json.loads(m_open.group(1))
        except Exception:
            out["open_pivotal_fixable_raw"] = m_open.group(1)

    m_ess = re.search(r'"posterior_ess":\s*([0-9.]+)', text)
    if m_ess:
        out["posterior_ess"] = float(m_ess.group(1))
    m_rhat = re.search(r'"posterior_rhat":\s*([0-9.]+)', text)
    if m_rhat:
        out["posterior_rhat"] = float(m_rhat.group(1))
    m_wape = re.search(r'"holdout_wape":\s*([0-9.]+)', text)
    if m_wape:
        out["holdout_wape"] = float(m_wape.group(1))
    return out


def audit_study_dir(study_dir: Path | str, study_id: str | None = None) -> dict[str, Any]:
    """Audit a single study directory (accepts either job root or output/ dir)."""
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

    meta = _load_json(app_dir / "v3_run_meta.json") or _load_json(out_dir / "v3_run_meta.json") or {}
    seal = _load_json(out_dir / "holdout_seal_audit.json") or {}
    gov = _parse_governance_appendix(out_dir / "governance_appendix.md")
    scen = audit_scenarios_csv(out_dir / "scenarios.csv")

    return {
        "study_id": study_id or root.name,
        "exists": True,
        "output_dir": str(out_dir),
        "verify_ok": meta.get("verify_ok"),
        "cost_usd": meta.get("total_cost_usd") or meta.get("cost_usd"),
        "study_admission": gov.get("study_admission"),
        "tier_counts": gov.get("tier_counts"),
        "open_pivotal_count": len(gov.get("open_pivotal_fixable", [])),
        "posterior_ess": gov.get("posterior_ess"),
        "posterior_rhat": gov.get("posterior_rhat"),
        "holdout_wape": gov.get("holdout_wape"),
        "holdout_looks": seal.get("holdout_looks"),
        "seal_status": seal.get("seal_status"),
        "scenarios": scen,
    }


def audit_studies_registry(studies_yaml: Path | str) -> dict[str, dict[str, Any]]:
    """Audit every study listed in a project-local studies.yaml file."""
    path = Path(studies_yaml)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    items = raw if isinstance(raw, list) else raw.get("studies", [])
    results: dict[str, dict[str, Any]] = {}
    for item in items:
        sid = str(item["study_id"])
        results[sid] = audit_study_dir(item["path"], study_id=sid)
        results[sid]["wave"] = item.get("wave")
        results[sid]["status"] = item.get("status", "active")
    return results
