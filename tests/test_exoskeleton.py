"""Purely synthetic unit tests for Synthesis Exoskeleton (zero real data)."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from exoskeleton.audit import audit_studies_registry, audit_study_dir
from exoskeleton.cli import main as cli_main
from exoskeleton.diff import diff_snapshots, format_diff_markdown
from exoskeleton.ledger import export_snapshot, load_ledger, validate_ledger


def _write_synthetic_ledger(root: Path) -> None:
    (root / "facts.yaml").write_text(
        yaml.safe_dump(
            {
                "facts": [
                    {
                        "id": "F1",
                        "statement": "Synthetic survey anchor A = 10.0.",
                        "value": 10.0,
                        "ci_low": 8.0,
                        "ci_high": 12.0,
                    },
                    {
                        "id": "F2",
                        "statement": "Synthetic trial result B shows null effect.",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    (root / "studies.yaml").write_text(
        yaml.safe_dump(
            {
                "studies": [
                    {
                        "study_id": "sim-01",
                        "wave": "w1",
                        "path": str(root / "sim-01"),
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (root / "claims.yaml").write_text(
        yaml.safe_dump(
            {
                "claims": [
                    {
                        "claim_id": "C1",
                        "claim": "Intervention X reduces outcome Y in Region A.",
                        "tier": "high_confidence",
                        "supported_by_facts": ["F1"],
                        "supported_by_studies": ["sim-01"],
                    },
                    {
                        "claim_id": "C2",
                        "claim": "Intervention Z outperforms X under cap K.",
                        "tier": "directional_conditional",
                        "contradicted_by_facts": ["F2"],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    (root / "critiques.yaml").write_text(
        yaml.safe_dump(
            {
                "critiques": [
                    {
                        "critique_id": "CR1",
                        "author": "critic-model-b",
                        "severity": "pivotal",
                        "status": "resolved",
                        "targets": ["C1"],
                        "summary": "Check interval bounds.",
                        "resolution": "Verified against F1 raw table.",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )


def test_ledger_load_and_validate_clean(tmp_path: Path) -> None:
    _write_synthetic_ledger(tmp_path)
    ledger = load_ledger(tmp_path)
    assert validate_ledger(ledger) == []


def test_validate_catches_open_pivotal_critique_on_high_confidence(tmp_path: Path) -> None:
    _write_synthetic_ledger(tmp_path)
    ledger = load_ledger(tmp_path)
    ledger["critiques"]["CR2"] = {
        "critique_id": "CR2",
        "author": "critic-model-c",
        "severity": "pivotal",
        "status": "open",
        "targets": ["C1"],
        "summary": "Unresolved denominator discrepancy.",
    }
    errors = validate_ledger(ledger)
    assert any("C1" in e and "high_confidence" in e for e in errors)


def test_validate_requires_resolution_note_when_resolved(tmp_path: Path) -> None:
    _write_synthetic_ledger(tmp_path)
    ledger = load_ledger(tmp_path)
    ledger["critiques"]["CR1"]["resolution"] = ""
    errors = validate_ledger(ledger)
    assert any("CR1" in e and "resolution" in e for e in errors)


def test_audit_study_dir_and_registry(tmp_path: Path) -> None:
    job = tmp_path / "sim-01"
    out = job / "out" / "app" / "output"
    out.mkdir(parents=True)
    (job / "out" / "app" / "v3_run_meta.json").write_text(
        json.dumps({"verify_ok": True, "total_cost_usd": 12.34}), encoding="utf-8"
    )
    (out / "holdout_seal_audit.json").write_text(
        json.dumps({"holdout_looks": 1, "seal_status": "unlocked"}), encoding="utf-8"
    )
    (out / "scenarios.csv").write_text(
        "scenario,metric,point,ci_low,ci_high\n"
        "arm_a,cost_usd,100.0,80.0,120.0\n"
        "arm_b,cost_usd,200.0,250.0,180.0\n",  # deliberate bad CrI
        encoding="utf-8",
    )
    (out / "governance_appendix.md").write_text(
        "| `study_admission` | admit_scoped |\n"
        '| `tier_counts` | {"high_confidence": 1, "exploratory_withheld": 2} |\n'
        '| `open_pivotal_fixable` | ["math:1"] |\n'
        '{"posterior_ess": 950.5, "posterior_rhat": 1.01, "holdout_wape": 0.08}\n',
        encoding="utf-8",
    )

    res = audit_study_dir(job, study_id="sim-01")
    assert res["verify_ok"] is True
    assert res["holdout_looks"] == 1
    assert res["study_admission"] == "admit_scoped"
    assert res["open_pivotal_count"] == 1
    assert res["posterior_ess"] == 950.5
    assert res["scenarios"]["rows"] == 2
    assert res["scenarios"]["bad_cri_order"] == 1
    assert res["scenarios"]["clean"] is False

    reg = tmp_path / "studies.yaml"
    reg.write_text(
        yaml.safe_dump({"studies": [{"study_id": "sim-01", "wave": "w1", "path": str(job)}]}),
        encoding="utf-8",
    )
    reg_res = audit_studies_registry(reg)
    assert "sim-01" in reg_res
    assert reg_res["sim-01"]["wave"] == "w1"


def test_snapshot_diff_and_cli(tmp_path: Path) -> None:
    _write_synthetic_ledger(tmp_path)
    l1 = load_ledger(tmp_path)
    snap1 = export_snapshot(l1)

    l2 = load_ledger(tmp_path)
    l2["claims"]["C2"]["tier"] = "exploratory_withheld"
    l2["facts"]["F3"] = {"id": "F3", "statement": "New synthetic observation."}
    snap2 = export_snapshot(l2)

    d = diff_snapshots(snap1, snap2)
    assert d["facts"]["added"] == ["F3"]
    assert d["claims"]["changed"][0]["id"] == "C2"
    md = format_diff_markdown(d)
    assert "Changed `C2`" in md
    assert "F3" in md

    s1_path = tmp_path / "s1.json"
    s2_path = tmp_path / "s2.json"
    s1_path.write_text(json.dumps(snap1), encoding="utf-8")
    s2_path.write_text(json.dumps(snap2), encoding="utf-8")

    assert cli_main(["validate", str(tmp_path)]) == 0
    assert cli_main(["diff", str(s1_path), str(s2_path)]) == 0
