"""Purely synthetic unit tests for Synthesis Exoskeleton (zero real data)."""

from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path

import pytest
import yaml

from exoskeleton.audit import audit_studies_registry, audit_study_dir
from exoskeleton.cli import main as cli_main
from exoskeleton.diff import diff_snapshots, format_diff_markdown
from exoskeleton.ledger import export_snapshot, load_ledger, validate_ledger
from exoskeleton.publish import publish_release
from exoskeleton.rag import HybridRAG, normalize_ligatures
from exoskeleton.review import (
    CriticSpec,
    extract_findings,
    format_review_digest,
    merge_critiques_yaml,
    parse_codex_jsonl,
    run_blind_review_panel,
)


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
        "arm_b,cost_usd,200.0,250.0,180.0\n",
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


def test_incremental_hybrid_rag_ligatures_and_cache(tmp_path: Path) -> None:
    assert normalize_ligatures("e\ufb03ciency and \ufb02ow \ufb01lter") == "efficiency and flow filter"

    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "paper_alpha.md").write_text(
        "Solar microgrids improve reliability and e\ufb03ciency in remote grids.", encoding="utf-8"
    )
    (docs / "paper_beta.md").write_text(
        "Battery storage lowers peak congestion costs in urban feeders.", encoding="utf-8"
    )

    embed_calls: list[int] = []

    def fake_embed(texts: list[str]) -> list[list[float]]:
        embed_calls.append(len(texts))
        vecs = []
        for t in texts:
            tl = t.lower()
            vecs.append(
                [
                    1.0 if ("solar" in tl or "efficiency" in tl) else 0.1,
                    1.0 if ("battery" in tl or "congestion" in tl) else 0.1,
                ]
            )
        return vecs

    idx_dir = tmp_path / "rag_idx"
    rag = HybridRAG(idx_dir)
    try:
        s1 = rag.index_paths([docs], embed_fn=fake_embed)
        assert s1["docs_indexed"] == 2
        assert s1["chunks_embedded"] == 2
        assert s1["chunks_reused"] == 0

        # Re-indexing unchanged files should reuse 100% of cached embeddings ($0 recompute)
        s2 = rag.index_paths([docs], embed_fn=fake_embed)
        assert s2["docs_indexed"] == 0
        assert s2["docs_skipped"] == 2
        assert s2["chunks_embedded"] == 0
        assert s2["chunks_reused"] == 2

        hits = rag.query(["solar efficiency"], top_k=2, embed_fn=fake_embed)
        assert hits[0]["doc_id"] == "paper_alpha"
        assert hits[0]["dense_sim"] is not None
        assert "efficiency" in hits[0]["text"]
    finally:
        rag.close()

    # CLI BM25-only round-trip works completely offline without API keys
    assert cli_main(["rag-index", str(tmp_path / "cli_idx"), str(docs)]) == 0
    assert cli_main(["rag-query", str(tmp_path / "cli_idx"), "battery congestion"]) == 0


def test_blind_multi_llm_review_and_ratchet_merge(tmp_path: Path) -> None:
    codex_stdout = "\n".join(
        [
            json.dumps({"type": "thread.started"}),
            json.dumps(
                {
                    "type": "item.completed",
                    "item": {
                        "type": "agent_message",
                        "text": '```json\n{"findings": [{"severity": "pivotal", "targets": ["C1"], '
                        '"summary": "Missing sensitivity check on parameter P.", '
                        '"evidence_basis": "Table 2", "suggested_fix": "Downgrade tier."}]}\n```',
                    },
                }
            ),
        ]
    )
    extracted = extract_findings(parse_codex_jsonl(codex_stdout))
    assert len(extracted) == 1
    assert extracted[0]["severity"] == "pivotal"

    seen_prompts: dict[str, str] = {}

    def mock_a(prompt: str, spec: CriticSpec) -> str:
        seen_prompts[spec.name] = prompt
        return '```json\n{"findings": [{"severity": "pivotal", "targets": ["C1"], "summary": "Denominator mismatch in Table 1.", "evidence_basis": "Audit JSON", "suggested_fix": "Re-align denominator."}]}\n```'

    def mock_b(prompt: str, spec: CriticSpec) -> str:
        seen_prompts[spec.name] = prompt
        return '{"findings": [{"severity": "non_pivotal", "targets": ["C2"], "summary": "Clarify horizon label.", "evidence_basis": "Section 2", "suggested_fix": "Add year range."}]}'

    critics = [
        CriticSpec(name="critic-a", provider="claude", role="evidence_skeptic"),
        CriticSpec(name="critic-b", provider="codex", role="quantitative_auditor"),
    ]
    results = run_blind_review_panel(
        draft_text="Synthetic draft claiming C1 and C2.",
        context_text="Synthetic grounded audit table.",
        critics=critics,
        runner_overrides={"critic-a": mock_a, "critic-b": mock_b},
    )
    assert all(r.ok for r in results)
    # Blind isolation: critic-b's prompt never sees critic-a's output
    assert "Denominator mismatch" not in seen_prompts["critic-b"]

    crit_yaml = tmp_path / "critiques.yaml"
    crit_yaml.write_text(
        yaml.safe_dump(
            {
                "critiques": [
                    {
                        "critique_id": "CR-EXISTING",
                        "author": "human",
                        "severity": "pivotal",
                        "status": "resolved",
                        "targets": ["C1"],
                        "summary": "Prior resolved check.",
                        "resolution": "Fixed in v1.",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    m1 = merge_critiques_yaml(crit_yaml, results)
    assert m1 == {"added": 2, "total": 3}
    # Re-merging identical panel is idempotent (no duplicates, preserves prior critiques)
    m2 = merge_critiques_yaml(crit_yaml, results)
    assert m2 == {"added": 0, "total": 3}

    digest = format_review_digest(results)
    assert "Denominator mismatch" in digest
    assert "Clarify horizon label" in digest


def test_publish_v5_reader_packets_docx_and_zip(tmp_path: Path) -> None:
    ledger_dir = tmp_path / "ledger"
    ledger_dir.mkdir()
    _write_synthetic_ledger(ledger_dir)

    # Enrich claims with v5-style human-reader metadata
    claims = yaml.safe_load((ledger_dir / "claims.yaml").read_text(encoding="utf-8"))
    claims["claims"][0].update(
        {
            "theme": "Core Portfolio",
            "origin_tag": "new_primary_data",
            "how_achieved": "Direct cross-tabulation of Survey A.",
            "why_it_matters": "Prioritizes allocation in Region A.",
            "range_summary": "10.0 (95% CI 8.0-12.0)",
            "derivation_chain": [
                "Survey A reports anchor = 10.0 [8.0-12.0].",
                "Comparing against baseline implies 2x gap.",
            ],
        }
    )
    claims["claims"].append(
        {
            "claim_id": "R1",
            "claim": "Early hypothesis that anchor A was below 2.0.",
            "tier": "retracted",
            "superseded_by": "C1",
            "retraction_or_supersession_reason": "Refuted by Survey A direct measurement.",
        }
    )
    claims["claims"][1].update(
        {
            "theme": "Candidate Technologies",
            "origin_tag": "new_model_inference",
            "how_achieved": "Paired simulation across rival models.",
            "why_it_matters": "Sets unit-price ceiling.",
            "key_caveat": "Contradicted by null trial B.",
        }
    )
    (ledger_dir / "claims.yaml").write_text(yaml.safe_dump(claims), encoding="utf-8")

    audit_path = tmp_path / "studies_audit.json"
    audit_path.write_text(
        json.dumps(
            {
                "sim-01": {
                    "wave": "w1",
                    "verify_ok": True,
                    "study_admission": "admit_scoped",
                    "posterior_ess": 1100.0,
                    "posterior_rhat": 1.005,
                    "holdout_looks": 1,
                    "holdout_wape": 0.09,
                    "open_pivotal_count": 0,
                    "tier_counts": {"high_confidence": 1, "directional_conditional": 1},
                    "scenarios": {"clean": True},
                }
            }
        ),
        encoding="utf-8",
    )

    narrative_path = tmp_path / "narrative.yaml"
    narrative_path.write_text(
        yaml.safe_dump(
            {
                "title": "Synthetic Portfolio Working Group Brief",
                "subtitle": "Illustrated Reader Edition",
                "executive_summary": "Focus initial funding on Intervention X while testing Z.",
                "glossary": {"WAPE": "Weighted Absolute Percentage Error"},
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "release_v1"
    zip_out = tmp_path / "Synthetic_Packet.zip"
    has_pandoc = shutil.which("pandoc") is not None

    summary = publish_release(
        ledger_dir,
        out_dir,
        studies_audit_path=audit_path,
        narrative_path=narrative_path,
        brief_stem="SYNTHETIC_BRIEF_v1_READER",
        build_docx=has_pandoc,
        zip_out=zip_out,
    )
    assert summary["ok"] is True
    assert summary["n_packets"] == 3

    brief_text = Path(summary["brief_md"]).read_text(encoding="utf-8")
    assert "What Knowledge Is New vs. Pre-Existing" in brief_text
    assert "[New Primary Data]" in brief_text
    assert "Logical Derivation:" in brief_text
    assert "Refuted, Retracted & Superseded Claims (Do-Not-Regress Log)" in brief_text
    assert "Claim Evaluation Cards" in brief_text
    assert "Glossary & Acronym Key" in brief_text
    assert "Appendix A. Technical Validation & Reproducibility Scorecard" in brief_text

    packet_c1 = (out_dir / "evidence_packets" / "C1.md").read_text(encoding="utf-8")
    assert "Page-1 Evaluation Scorecard (4 Axes)" in packet_c1
    assert "1. Evidence Support" in packet_c1
    assert "4. Decision Usefulness" in packet_c1

    assert zip_out.exists()
    with zipfile.ZipFile(zip_out) as zf:
        names = set(zf.namelist())
        assert "SYNTHETIC_BRIEF_v1_READER.md" in names
        assert "EVIDENCE_PACKETS_INDEX.md" in names
        assert "evidence_packets/C1.md" in names
        if has_pandoc:
            assert "SYNTHETIC_BRIEF_v1_READER.docx" in names

    # Refuses to publish when an open pivotal critique contradicts a high_confidence claim
    crits = yaml.safe_load((ledger_dir / "critiques.yaml").read_text(encoding="utf-8"))
    crits["critiques"].append(
        {
            "critique_id": "CR-BLOCK",
            "author": "critic-b",
            "severity": "pivotal",
            "status": "open",
            "targets": ["C1"],
            "summary": "Blocking flaw.",
        }
    )
    (ledger_dir / "critiques.yaml").write_text(yaml.safe_dump(crits), encoding="utf-8")
    with pytest.raises(ValueError, match="ledger validation failed"):
        publish_release(ledger_dir, tmp_path / "release_blocked")
