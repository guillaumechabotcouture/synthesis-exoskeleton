"""Lightweight YAML ledger loader, validator, and snapshot serializer.

Design philosophy: minimal required fields, flexible extra keys preserved as-is,
so human reviewers and frontier LLMs can evolve schemas without bureaucracy.
"""

from __future__ import annotations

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

_FILES = {
    "facts": ("facts.yaml", "id"),
    "studies": ("studies.yaml", "study_id"),
    "claims": ("claims.yaml", "claim_id"),
    "critiques": ("critiques.yaml", "critique_id"),
    "notes": ("notes.yaml", "note_id"),
}


def _read_yaml_items(path: Path, section: str) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if raw is None:
        return []
    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict) and section in raw:
        return raw[section] or []
    raise ValueError(f"{path}: expected a YAML list or mapping with key '{section}'")


def load_ledger(ledger_dir: Path | str) -> dict[str, dict[str, dict[str, Any]]]:
    """Load all available YAML files from a project-local ledger directory."""
    root = Path(ledger_dir)
    ledger: dict[str, dict[str, dict[str, Any]]] = {k: {} for k in _FILES}

    for section, (filename, id_field) in _FILES.items():
        for item in _read_yaml_items(root / filename, section):
            if id_field not in item or not str(item[id_field]).strip():
                raise ValueError(f"{filename}: entry missing required '{id_field}'")
            key = str(item[id_field])
            if key in ledger[section]:
                raise ValueError(f"{filename}: duplicate {id_field} '{key}'")
            ledger[section][key] = dict(item)

    return ledger


def validate_ledger(ledger: dict[str, dict[str, dict[str, Any]]]) -> list[str]:
    """Run minimal, high-signal integrity checks (no heavy bureaucracy)."""
    errors: list[str] = []
    facts = ledger.get("facts", {})
    studies = ledger.get("studies", {})
    claims = ledger.get("claims", {})
    critiques = ledger.get("critiques", {})

    # 1. Fact numeric interval sanity
    for fid, f in sorted(facts.items()):
        if not f.get("statement"):
            errors.append(f"Fact {fid}: missing 'statement'")
        lo, hi = f.get("ci_low"), f.get("ci_high")
        if lo is not None and hi is not None and float(lo) > float(hi):
            errors.append(f"Fact {fid}: ci_low ({lo}) > ci_high ({hi})")

    # 2. Claim references, tier validity, and open-critique visibility
    for cid, c in sorted(claims.items()):
        if not c.get("claim"):
            errors.append(f"Claim {cid}: missing 'claim' text")
        tier = c.get("tier")
        if tier and tier not in VALID_TIERS:
            errors.append(f"Claim {cid}: invalid tier '{tier}'")
        for fid in c.get("supported_by_facts", []) + c.get("contradicted_by_facts", []):
            if fid not in facts:
                errors.append(f"Claim {cid}: unknown fact reference '{fid}'")
        for sid in c.get("supported_by_studies", []) + c.get("contradicted_by_studies", []):
            if sid not in studies:
                errors.append(f"Claim {cid}: unknown study reference '{sid}'")

    # 3. Critique integrity: resolved critiques must record *why/what artifact* resolved them
    for crid, cr in sorted(critiques.items()):
        status = cr.get("status", "open")
        if status not in VALID_CRITIQUE_STATUSES:
            errors.append(f"Critique {crid}: invalid status '{status}'")
        for cid in cr.get("targets", []):
            if cid not in claims and cid not in studies:
                errors.append(f"Critique {crid}: unknown target '{cid}'")
        if status == "resolved" and not str(cr.get("resolution", "")).strip():
            errors.append(f"Critique {crid}: status='resolved' requires a non-empty 'resolution'")

        # Simple, timeless epistemic guard: an open pivotal critique cannot sit silently
        # underneath a 'high_confidence' claim without being resolved or downgraded.
        if status in ("open", "dissent") and cr.get("severity") == "pivotal":
            for cid in cr.get("targets", []):
                if cid in claims and claims[cid].get("tier") == "high_confidence":
                    errors.append(
                        f"Claim {cid}: marked 'high_confidence' while pivotal critique {crid} is '{status}'"
                    )

    return errors


def export_snapshot(
    ledger: dict[str, dict[str, dict[str, Any]]],
    studies_audit: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Produce a normalized, JSON-serializable snapshot for deterministic diffing."""
    return {
        "counts": {k: len(v) for k, v in ledger.items()},
        "facts": ledger.get("facts", {}),
        "studies": ledger.get("studies", {}),
        "claims": ledger.get("claims", {}),
        "critiques": ledger.get("critiques", {}),
        "notes": ledger.get("notes", {}),
        "studies_audit": studies_audit or {},
    }
