"""Purely synthetic unit and regression tests for Synthesis Exoskeleton (zero real data)."""

from __future__ import annotations

import datetime as dt
import json
import shutil
import zipfile
from pathlib import Path

import pytest
import yaml

from exoskeleton.audit import audit_scenarios_csv, audit_studies_registry, audit_study_dir
from exoskeleton.cli import _parse_critic_specs, main as cli_main
from exoskeleton.diff import diff_snapshots, format_diff_markdown
from exoskeleton.ledger import export_snapshot, load_ledger, validate_ledger
from exoskeleton.publish import publish_release
from exoskeleton.rag import HybridRAG, normalize_ligatures
from exoskeleton.review import (
    CriticSpec,
    _build_cli_command,
    extract_findings,
    format_review_digest,
    merge_critiques_yaml,
    merge_notes_yaml,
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
                        "recorded_on": dt.date(2025, 1, 15),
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
                        "path": "sim-01",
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
                        "claim": "Intervention X reduces outcome Y in Region A, with P(Y|X) = 0.25 and cost $133M/yr vs $68.1M savings.",
                        "headline": "Intervention X reduces Y in Region A ($133M/yr).",
                        "tier": "high_confidence",
                        "credence_band": "High (0.80-0.95)",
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
    (root / "notes.yaml").write_text(
        yaml.safe_dump(
            {
                "notes": [
                    {
                        "note_id": "N1",
                        "author": "reviewer-a",
                        "date": dt.date(2025, 2, 1),
                        "targets": ["C1"],
                        "text": "Confirm regional rollout schedule in Wave 2.",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )


def test_ledger_load_validate_and_guardrails(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_ledger(tmp_path / "does_not_exist")

    _write_synthetic_ledger(tmp_path)
    ledger = load_ledger(tmp_path)
    assert validate_ledger(ledger) == []

    # YAML date scalars serialize cleanly to JSON in export_snapshot
    snap = export_snapshot(ledger, studies_audit={"sim-01": {"holdout_wape": 0.08}})
    json.dumps(snap)
    assert snap["facts"]["F1"]["recorded_on"] == "2025-01-15"

    # resolution: None must NOT pass validation
    ledger["critiques"]["CR1"]["resolution"] = None
    assert any("CR1" in e and "resolution" in e for e in validate_ledger(ledger))
    ledger["critiques"]["CR1"]["resolution"] = "Verified."

    # evidence_limited pivotal critique blocks high_confidence
    ledger["critiques"]["CR2"] = {
        "critique_id": "CR2",
        "author": "critic-model-c",
        "severity": "pivotal",
        "status": "evidence_limited",
        "targets": ["C1"],
        "summary": "Unresolved denominator discrepancy.",
    }
    assert any("C1" in e and "high_confidence" in e for e in validate_ledger(ledger))
    del ledger["critiques"]["CR2"]

    # Model-only high_confidence claim cannot rest on a study with an open pivotal critique
    ledger["claims"]["C3"] = {
        "claim_id": "C3",
        "claim": "Model-only claim resting solely on sim-01.",
        "tier": "high_confidence",
        "supported_by_studies": ["sim-01"],
    }
    ledger["critiques"]["CR-STUDY"] = {
        "critique_id": "CR-STUDY",
        "author": "auditor",
        "severity": "pivotal",
        "status": "open",
        "targets": ["sim-01"],
        "summary": "Sampler non-convergence in sim-01.",
    }
    errs = validate_ledger(ledger)
    assert any("C3" in e and "sim-01" in e for e in errs)
    # Fact-backed C1 is NOT falsely blocked by sim-01's model critique
    assert not any("Claim C1:" in e for e in errs)

    # Self-supersession and invalid intervals are rejected
    ledger["claims"]["C2"]["superseded_by"] = "C2"
    ledger["facts"]["F1"]["ci_low"] = 20.0
    errs2 = validate_ledger(ledger)
    assert any("cannot supersede itself" in e for e in errs2)
    assert any("ci_low" in e and "ci_high" in e for e in errs2)


def test_audit_edge_cases_sci_notation_and_relative_paths(tmp_path: Path) -> None:
    # Empty CSV and unknown schema must NOT report clean=True
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("scenario,metric,point,ci_low,ci_high\n", encoding="utf-8")
    assert audit_scenarios_csv(empty_csv)["clean"] is False

    bad_schema_csv = tmp_path / "bad_schema.csv"
    bad_schema_csv.write_text("foo,bar\n1,2\n", encoding="utf-8")
    assert audit_scenarios_csv(bad_schema_csv)["clean"] is False

    # Small sub-1.0 inverted CrI (0.12 > 0.10) and malformed cell must be caught
    small_csv = tmp_path / "small.csv"
    small_csv.write_text(
        "\ufeffscenario,metric,point,ci_low,ci_high\n"
        "arm_a,rate,0.11,0.12,0.10\n"
        "arm_b,rate,bad_num,0.01,0.05\n",
        encoding="utf-8",
    )
    sc = audit_scenarios_csv(small_csv)
    assert sc["bad_cri_order"] == 1
    assert sc["malformed_count"] == 1
    assert sc["clean"] is False

    # Scientific notation + Wave-1 comma-separated open_pivotal_fixable + 0.0 cost + relative path
    job = tmp_path / "sim-01"
    out = job / "out" / "app" / "output"
    out.mkdir(parents=True)
    (job / "out" / "app" / "v3_run_meta.json").write_text(
        json.dumps({"verify_ok": True, "total_cost_usd": 0.0}), encoding="utf-8"
    )
    (out / "holdout_seal_audit.json").write_text(
        json.dumps({"holdout_looks": 1, "seal_status": "unlocked"}), encoding="utf-8"
    )
    (out / "scenarios.csv").write_text(
        "scenario,metric,point,ci_low,ci_high\narm_a,cost_usd,100.0,80.0,120.0\n",
        encoding="utf-8",
    )
    (out / "governance_appendix.md").write_text(
        "| `study_admission` | admit_scoped |\n"
        '| `tier_counts` | {"high_confidence": 1, "exploratory_withheld": 2} |\n'
        "| `open_pivotal_fixable` | math:1, signoff:2 |\n"
        '{"posterior_ess": 1.2e3, "posterior_rhat": 1.01, "holdout_wape": 8e-2}\n',
        encoding="utf-8",
    )

    res = audit_study_dir(job, study_id="sim-01")
    assert res["cost_usd"] == 0.0
    assert res["open_pivotal_count"] == 2
    assert res["posterior_ess"] == pytest.approx(1200.0)
    assert res["holdout_wape"] == pytest.approx(0.08)
    assert res["scenarios"]["clean"] is True

    # Missing open_pivotal_fixable stays None (unknown), never fake 0
    (out / "governance_appendix.md").write_text("| `study_admission` | admit_scoped |\n", encoding="utf-8")
    assert audit_study_dir(job, study_id="sim-01")["open_pivotal_count"] is None

    reg = tmp_path / "studies.yaml"
    reg.write_text(
        yaml.safe_dump({"studies": [{"study_id": "sim-01", "wave": "w1", "path": "sim-01"}]}),
        encoding="utf-8",
    )
    reg_res = audit_studies_registry(reg)
    assert reg_res["sim-01"]["exists"] is True


def test_snapshot_diff_includes_studies_audit_and_cli_no_write_on_fail(tmp_path: Path) -> None:
    _write_synthetic_ledger(tmp_path)
    l1 = load_ledger(tmp_path)
    snap1 = export_snapshot(l1, studies_audit={"sim-01": {"holdout_wape": 0.12}})

    l2 = load_ledger(tmp_path)
    l2["claims"]["C2"]["tier"] = "exploratory_withheld"
    l2["claims"]["C2"]["extra_none"] = None  # None vs absent should NOT trigger phantom diff
    snap2 = export_snapshot(l2, studies_audit={"sim-01": {"holdout_wape": 0.07}})

    d = diff_snapshots(snap1, snap2)
    assert d["claims"]["changed"][0]["changed_fields"] == ["tier"]
    assert d["studies_audit"]["changed"][0]["id"] == "sim-01"
    md = format_diff_markdown(d)
    assert "Studies Audit" in md
    assert "0.12" in md and "0.07" in md

    # validate --snapshot-out must NOT write snapshot if validation fails
    bad_dir = tmp_path / "bad_ledger"
    bad_dir.mkdir()
    _write_synthetic_ledger(bad_dir)
    crits = yaml.safe_load((bad_dir / "critiques.yaml").read_text(encoding="utf-8"))
    crits["critiques"][0]["resolution"] = None
    (bad_dir / "critiques.yaml").write_text(yaml.safe_dump(crits), encoding="utf-8")
    snap_out = tmp_path / "nested" / "blocked_snap.json"
    assert cli_main(["validate", str(bad_dir), "--snapshot-out", str(snap_out)]) == 1
    assert not snap_out.exists()


def test_rag_path_doc_id_privacy_scope_pruning_and_dim_check(tmp_path: Path) -> None:
    assert normalize_ligatures("e\ufb03ciency and \ufb02ow\u00adtest") == "efficiency and flowtest"

    # Two subdirs with identical filename stem must NOT collide
    pub_dir = tmp_path / "public_docs"
    (pub_dir / "a").mkdir(parents=True)
    (pub_dir / "b").mkdir(parents=True)
    (pub_dir / "a" / "report.md").write_text("Solar microgrids boost reliability.", encoding="utf-8")
    (pub_dir / "b" / "report.md").write_text("Battery storage reduces peak congestion.", encoding="utf-8")

    priv_dir = tmp_path / "private_docs"
    priv_dir.mkdir()
    (priv_dir / "secret.md").write_text("CONFIDENTIAL internal memo X.", encoding="utf-8")

    embedded_texts: list[str] = []

    def fake_embed(texts: list[str]) -> list[list[float]]:
        embedded_texts.extend(texts)
        return [[1.0 if "solar" in t.lower() else 0.2, 0.5] for t in texts]

    idx_dir = tmp_path / "rag_idx"
    with pytest.raises(FileNotFoundError):
        HybridRAG(idx_dir, read_only=True)

    with HybridRAG(idx_dir) as rag:
        # Step 1: Index private doc OFFLINE (embed_fn=None)
        s_priv = rag.index_paths([priv_dir], embed_fn=None)
        assert s_priv["docs_indexed"] == 1
        assert embedded_texts == []

        # Step 2: Index public docs WITH embed_fn — private doc must NEVER be sent to embed_fn!
        s_pub = rag.index_paths([pub_dir], embed_fn=fake_embed, embed_model_id="m2d")
        assert s_pub["docs_indexed"] == 2
        assert s_pub["chunks_embedded"] == 2
        assert not any("CONFIDENTIAL" in t for t in embedded_texts)

        # Both a/report.md and b/report.md coexist
        hits = rag.query(["solar"], top_k=5, embed_fn=fake_embed, embed_model_id="m2d")
        assert hits[0]["doc_id"].endswith("a/report.md")

        # Dimension mismatch raises ValueError cleanly
        with pytest.raises(ValueError, match="dim"):
            rag.query(["solar"], embed_fn=lambda ts: [[1.0, 2.0, 3.0] for _ in ts], embed_model_id="m2d")

        # Deleting b/report.md prunes it without touching private_docs
        (pub_dir / "b" / "report.md").unlink()
        s_prune = rag.index_paths([pub_dir], embed_fn=fake_embed, embed_model_id="m2d")
        assert s_prune["docs_pruned"] == 1
        assert s_prune["chunks_embedded"] == 0
        assert s_prune["chunks_reused"] == 1
        # Private doc is still searchable locally via BM25 (including single-char token X)
        priv_hits = rag.query(["CONFIDENTIAL X"], top_k=2)
        assert len(priv_hits) == 1


def test_review_strict_json_severity_normalization_and_merge(tmp_path: Path) -> None:
    # Truncated / non-JSON output must return error, NOT clean 0 findings
    findings, err = extract_findings('```json\n{"findings": [{"severity": "pivotal"')
    assert findings is None and err is not None

    # Codex turn.failed returns error
    txt, cerr = parse_codex_jsonl(json.dumps({"type": "turn.failed", "error": "quota"}))
    assert txt == "" and cerr is not None

    # "non-pivotal" with hyphen must normalize to "non_pivotal", NEVER "pivotal"
    def mock_hyphen(prompt: str, spec: CriticSpec) -> str:
        return '```json\n{"findings": [{"severity": "non-pivotal", "targets": ["C2"], "summary": "Clarify horizon.", "evidence_basis": "Sec 2", "suggested_fix": "Add dates."}]}\n```'

    def mock_truncated(prompt: str, spec: CriticSpec) -> str:
        return "Here is my prose review without valid JSON..."

    res = run_blind_review_panel(
        draft_text="Draft text.",
        context_text="Context.",
        critics=[
            CriticSpec(name="c1", provider="codex", role="quantitative_auditor"),
            CriticSpec(name="c2", provider="claude", role="evidence_skeptic"),
        ],
        runner_overrides={"c1": mock_hyphen, "c2": mock_truncated},
    )
    assert res[0].ok is True
    assert res[0].findings[0]["severity"] == "non_pivotal"
    assert res[1].ok is False

    # merge_critiques_yaml preserves unrelated top-level metadata keys
    crit_yaml = tmp_path / "critiques.yaml"
    crit_yaml.write_text(
        yaml.safe_dump({"schema_version": 2, "owner": "team-x", "critiques": []}),
        encoding="utf-8",
    )
    stats = merge_critiques_yaml(crit_yaml, res)
    assert stats == {"added": 1, "total": 1}
    merged = yaml.safe_load(crit_yaml.read_text(encoding="utf-8"))
    assert merged["schema_version"] == 2
    assert merged["owner"] == "team-x"
    assert "ERROR:" in format_review_digest(res)

    # _parse_critic_specs preserves colons inside model names
    specs = _parse_critic_specs(["codex:quantitative_auditor:provider:model-v2"])
    assert specs[0].model == "provider:model-v2"


def test_review_web_flags_logic_links_and_gaps_to_notes(tmp_path: Path) -> None:
    # Closed vs web-enabled CLI command construction
    c_closed = _build_cli_command(CriticSpec(name="c1", provider="claude", role="logic_auditor", allow_web=False))
    c_web = _build_cli_command(CriticSpec(name="c2", provider="claude", role="literature_scout", allow_web=True))
    assert any(tok.startswith("--disallowedTools=") and "WebSearch" in tok for tok in c_closed)
    assert "--tools=WebSearch,WebFetch" in c_web and "--allowedTools=WebSearch,WebFetch" in c_web
    assert all(not (tok.startswith("--disallowedTools=") and "WebSearch" in tok) for tok in c_web)

    x_closed = _build_cli_command(CriticSpec(name="x1", provider="codex", role="logic_auditor", allow_web=False))
    x_web = _build_cli_command(CriticSpec(name="x2", provider="codex", role="literature_scout", allow_web=True))
    assert "--search" not in x_closed
    assert x_web[:3] == ["codex", "--search", "exec"]

    def mock_logic(prompt: str, spec: CriticSpec) -> str:
        assert "derivation_chain" in prompt and "CLOSED-CONTEXT" in prompt
        return (
            '```json\n'
            '{"findings": [{"severity": "non_pivotal", "targets": ["C1"], "link_ref": "C1:step-2", '
            '"summary": "Step 2 extrapolates regional anchor to national scope.", '
            '"evidence_basis": "F1 scope note", "suggested_fix": "Qualify scope."}], '
            '"gaps_and_questions": [{"targets": ["C1"], "kind": "untested_mechanism", '
            '"question": "Does Intervention X hold under seasonal demand spikes?", '
            '"why_it_matters": "Could shift regional allocation.", '
            '"suggested_action": "Run seasonal sensitivity sweep."}]}\n```'
        )

    def mock_scout(prompt: str, spec: CriticSpec) -> str:
        assert "LIVE WEB / LITERATURE SEARCH IS ENABLED" in prompt
        return (
            '```json\n'
            '{"findings": [], "gaps_and_questions": [{"targets": ["general"], "kind": "data_need", '
            '"resolvability": "existing_data_lookup", '
            '"question": "Are 2025 regional audit surveys published yet?", '
            '"why_it_matters": "Updates anchor F1.", "suggested_action": "Check registry."}]}\n```'
        )

    res = run_blind_review_panel(
        draft_text="Synthetic draft.",
        context_text="Synthetic claims.yaml.",
        critics=[
            CriticSpec(name="codex-logic", provider="codex", role="logic_auditor", allow_web=False),
            CriticSpec(name="claude-scout", provider="claude", role="literature_scout", allow_web=True),
        ],
        runner_overrides={"codex-logic": mock_logic, "claude-scout": mock_scout},
    )
    assert all(r.ok for r in res)
    assert res[0].findings[0]["link_ref"] == "C1:step-2"
    assert len(res[0].gaps_and_questions) == 1
    assert len(res[1].gaps_and_questions) == 1

    notes_yaml = tmp_path / "notes.yaml"
    m1 = merge_notes_yaml(notes_yaml, res)
    assert m1 == {"added": 2, "total": 2}
    # Idempotent re-merge
    assert merge_notes_yaml(notes_yaml, res) == {"added": 0, "total": 2}

    digest = format_review_digest(res)
    assert "link `C1:step-2`" in digest
    assert "Gaps, Blind Spots & Open Questions" in digest
    assert "UNTESTED_MECHANISM" in digest


def test_publish_reader_brief_pseudo_bayesian_clean_zip_and_docx_dollars(tmp_path: Path) -> None:
    ledger_dir = tmp_path / "ledger"
    ledger_dir.mkdir()
    _write_synthetic_ledger(ledger_dir)

    # Enrich claims with headline, pseudo-Bayesian fields, evidence_table, and retracted claim
    claims = yaml.safe_load((ledger_dir / "claims.yaml").read_text(encoding="utf-8"))
    claims["claims"][0].update(
        {
            "theme": "Core Portfolio",
            "origin_tag": "accounting_reconciliation",
            "how_achieved": "Direct cross-tabulation of Survey A.",
            "why_it_matters": "Prioritizes allocation in Region A.",
            "what_would_flip_it": "If independent audit finds anchor A < 5.0.",
            "range_summary": "10.0 (95% CI 8.0-12.0)",
            "derivation_chain": ["Survey A = 10.0.", "Implies 2x gap."],
            "update_log": [
                {
                    "wave": "Wave 1 -> Wave 2",
                    "prior": "Moderate (0.40-0.60)",
                    "evidence": "Survey A direct readout",
                    "posterior": "High (0.80-0.95)",
                }
            ],
            "evidence_table": [
                {"Arm": "Baseline", "Metric": "P(Y|0)", "Value": "0.50"},
                {"Arm": "Intervention X", "Metric": "P(Y|X)", "Value": "0.25"},
            ],
        }
    )
    claims["claims"].append(
        {
            "claim_id": "R1",
            "claim": "Early hypothesis that anchor A was below 2.0.",
            "tier": "retracted",
            "credence_band": "Very Low (<0.05)",
            "superseded_by": "C1",
            "retraction_or_supersession_reason": "Refuted by Survey A.",
            "reopen_or_flip_trigger": "Replicated national survey finding anchor A < 2.0.",
        }
    )
    (ledger_dir / "claims.yaml").write_text(yaml.safe_dump(claims), encoding="utf-8")

    # Add an evidence_limited critique to verify it renders in brief & packet
    crits = yaml.safe_load((ledger_dir / "critiques.yaml").read_text(encoding="utf-8"))
    crits["critiques"].append(
        {
            "critique_id": "CR-EL",
            "author": "reviewer-b",
            "severity": "non_pivotal",
            "status": "evidence_limited",
            "targets": ["C2"],
            "summary": "Awaiting Wave-2 follow-up data.",
        }
    )
    (ledger_dir / "critiques.yaml").write_text(yaml.safe_dump(crits), encoding="utf-8")

    # Missing explicit paths must fail loudly
    with pytest.raises(FileNotFoundError):
        publish_release(ledger_dir, tmp_path / "fail_out", studies_audit_path=tmp_path / "missing.json")
    with pytest.raises(ValueError, match="Unsafe brief_stem"):
        publish_release(ledger_dir, tmp_path / "fail_out", brief_stem="../escape")

    # Seed a stale file in out_dir to ensure clean staging & manifest-only ZIP exclude it
    out_dir = tmp_path / "release_v2"
    (out_dir / "evidence_packets").mkdir(parents=True)
    stale_pkt = out_dir / "evidence_packets" / "STALE_OLD.md"
    stale_pkt.write_text("stale", encoding="utf-8")
    stale_top = out_dir / "OLD_BRIEF.docx"
    stale_top.write_text("stale docx", encoding="utf-8")

    narrative_path = tmp_path / "narrative.yaml"
    narrative_path.write_text(
        yaml.safe_dump(
            {
                "title": "Synthetic Portfolio Working Group Brief",
                "executive_summary": "Spend $133M/yr while saving $68.1M; check ZZZZ acronym detection (ZZZZ).",
                "context_and_questions": "Prior literature lacked paired multi-model tests.",
                "new_discoveries_created": [
                    {"Discovery": "Direct anchor", "How Achieved": "Survey A", "Why It Matters": "Guides budget"},
                ],
                "cross_study_synthesis": ["Across studies, cash caps bound scale-up."],
                "changes_since_previous": [
                    {"Topic": "Anchor A", "Previous": "Unmeasured", "Now": "10.0", "Why": "Survey A landed"},
                ],
                "unchanged_from_previous": ["Baseline guardrail preserved."],
                "decision_playbook": [
                    {"Action": "Fund Now", "Option": "Intervention X", "Why": "Verified in Survey A"},
                ],
                "confidence_guide": "High Confidence = verified primary anchor; Credence bands track belief.",
                "pre_existing_confirmed": ["Baseline rate confirmed from prior survey."],
                "roadmap_and_questions": "Wave 2 pending.",
                "glossary": {"WAPE": "Weighted Absolute Percentage Error"},
            }
        ),
        encoding="utf-8",
    )

    zip_out = tmp_path / "Synthetic_v2.zip"
    has_pandoc = shutil.which("pandoc") is not None
    summary = publish_release(
        ledger_dir,
        out_dir,
        narrative_path=narrative_path,
        brief_stem="SYNTHETIC_BRIEF_v2_READER",
        build_docx=has_pandoc,
        zip_out=zip_out,
    )
    assert summary["ok"] is True
    assert not stale_pkt.exists()
    assert "ZZZZ" in summary["undefined_acronyms"]

    brief = Path(summary["brief_md"]).read_text(encoding="utf-8")
    assert "Decision Action Playbook" in brief
    assert "Why We Did This Work" in brief
    assert "What Is Genuinely New From Our Work" in brief
    assert "What We Found Only by Looking Across Studies" in brief
    assert "How to Read Certainty" in brief
    assert "Pre-Existing Knowledge Confirmed" in brief
    assert "What Would Reopen It" in brief
    assert "Appendix A. Complete Claim Index" in brief
    assert "CR-EL" in brief
    assert r"P(Y\|X)" in (out_dir / "evidence_packets" / "C1.md").read_text(encoding="utf-8")
    pkt_c1 = (out_dir / "evidence_packets" / "C1.md").read_text(encoding="utf-8")
    assert "Pseudo-Bayesian Belief & Update Log" in pkt_c1
    assert "Key Quantitative Evidence Table" in pkt_c1
    assert "Confirm regional rollout schedule" in pkt_c1

    # Manifest-only ZIP excludes stale top-level files
    with zipfile.ZipFile(zip_out) as zf:
        names = set(zf.namelist())
        assert "OLD_BRIEF.docx" not in names
        assert "SYNTHETIC_BRIEF_v2_READER.md" in names
        if has_pandoc:
            assert "SYNTHETIC_BRIEF_v2_READER.docx" in names
            # Verify styled python-docx output: navy header, zebra shading, cantSplit, literal dollars, zero OMML
            with zipfile.ZipFile(out_dir / "SYNTHETIC_BRIEF_v2_READER.docx") as dz:
                doc_xml = dz.read("word/document.xml").decode("utf-8")
            assert "$133M/yr" in doc_xml
            assert "$68.1M" in doc_xml
            assert "m:oMath" not in doc_xml
            assert 'w:fill="16325C"' in doc_xml
            assert "<w:tblHeader" in doc_xml
            assert "<w:cantSplit" in doc_xml


def test_charts_manifest_and_inline_figure_anchoring(tmp_path: Path) -> None:
    matplotlib = pytest.importorskip("matplotlib")
    assert matplotlib is not None
    from exoskeleton.charts import generate_standard_charts

    specs = {
        "scorecard": {
            "filename": "fig1_scorecard.png",
            "title": "Synthetic Scorecard",
            "caption": "Synthetic study tier scorecard.",
            "naive_benchmark_wape": 0.10,
            "anchor": "after_executive_summary",
        },
        "reality_checks": [
            {
                "filename": "fig2_checks.png",
                "title": "Synthetic Reality Checks",
                "caption": "Synthetic observed vs predicted.",
                "anchor": "theme:Core Portfolio",
                "checks": [
                    {
                        "label": "Trial A",
                        "observed": 1.0,
                        "obs_low": 0.8,
                        "obs_high": 1.2,
                        "predictions": [
                            {"model": "Model M1", "point": 0.9, "low": 0.7, "high": 1.1},
                            {"model": "Model M2", "point": 1.1, "low": 0.9, "high": 1.3},
                        ],
                    },
                    {
                        "label": "Trial B",
                        "observed": 1.0,
                        "obs_low": 0.85,
                        "obs_high": 1.15,
                        "predictions": [
                            {"model": "Model M2", "point": 1.05, "low": 0.9, "high": 1.2},
                        ],
                    },
                ],
            }
        ],
    }
    specs_path = tmp_path / "specs.yaml"
    specs_path.write_text(yaml.safe_dump(specs), encoding="utf-8")
    figs_dir = tmp_path / "figs"
    gen = generate_standard_charts(
        figs_dir,
        studies_audit={
            "sim-01": {
                "study_admission": "block",
                "tier_counts": {"exploratory_withheld": 2},
                "holdout_wape": 0.14,
            }
        },
        chart_specs_path=specs_path,
    )
    assert len(gen) == 2
    assert (figs_dir / "figures_manifest.json").is_file()

    # Reject unsafe chart filenames
    bad_specs = tmp_path / "bad_specs.yaml"
    bad_specs.write_text(yaml.safe_dump({"scorecard": {"filename": "../escape.png"}}), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsafe chart filename"):
        generate_standard_charts(figs_dir, studies_audit={"sim-01": {}}, chart_specs_path=bad_specs)

    # Verify publish_release anchors figures inline without duplicate italic caption
    ledger_dir = tmp_path / "ledger"
    ledger_dir.mkdir()
    _write_synthetic_ledger(ledger_dir)
    claims = yaml.safe_load((ledger_dir / "claims.yaml").read_text(encoding="utf-8"))
    claims["claims"][0]["theme"] = "Core Portfolio"
    (ledger_dir / "claims.yaml").write_text(yaml.safe_dump(claims), encoding="utf-8")
    nar = tmp_path / "nar.yaml"
    nar.write_text(yaml.safe_dump({"executive_summary": "Summary block."}), encoding="utf-8")
    summary = publish_release(
        ledger_dir,
        tmp_path / "rel",
        narrative_path=nar,
        figures_dir=figs_dir,
    )
    brief = Path(summary["brief_md"]).read_text(encoding="utf-8")
    assert "![Figure 1. Synthetic study tier scorecard.](figures/fig1_scorecard.png)" in brief
    assert "*Figure 1." not in brief
    assert brief.index("fig1_scorecard.png") < brief.index("## Key Findings by Decision Theme")
    assert brief.index("### Core Portfolio") < brief.index("fig2_checks.png")


def test_custom_llm_authored_figure_runner_without_matplotlib(tmp_path: Path) -> None:
    from exoskeleton.charts import generate_standard_charts

    # Minimal 1x1 PNG emitted by a bespoke custom figure script (verifies runner works without template lock-in)
    script = tmp_path / "make_custom.py"
    script.write_text(
        "import argparse, base64\n"
        "from pathlib import Path\n"
        "p = argparse.ArgumentParser()\n"
        "p.add_argument('--out', required=True)\n"
        "p.add_argument('--ledger')\n"
        "p.add_argument('--audit')\n"
        "args = p.parse_args()\n"
        "png = base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=')\n"
        "Path(args.out).write_bytes(png)\n",
        encoding="utf-8",
    )
    specs_path = tmp_path / "specs.yaml"
    specs_path.write_text(
        yaml.safe_dump(
            {
                "custom_figures": [
                    {
                        "filename": "fig_custom_bespoke.png",
                        "script": "make_custom.py",
                        "caption": "Custom LLM-authored visual synthesis.",
                        "anchor": "after_executive_summary",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    figs_dir = tmp_path / "figs"
    gen = generate_standard_charts(figs_dir, chart_specs_path=specs_path)
    assert len(gen) == 1
    assert gen[0]["filename"] == "fig_custom_bespoke.png"
    assert (figs_dir / "fig_custom_bespoke.png").is_file()
    manifest = json.loads((figs_dir / "figures_manifest.json").read_text(encoding="utf-8"))
    assert manifest[0]["anchor"] == "after_executive_summary"


def test_freeform_brief_md_publish_docx_cli_and_critic_reflection(tmp_path: Path) -> None:
    # 1. Critic big-picture overall_reflection renders cleanly in digest
    def mock_big_picture(prompt: str, spec: CriticSpec) -> str:
        assert "overall_reflection" in prompt
        return (
            '```json\n'
            '{"overall_reflection": "The framing focuses too narrowly on unit costs and ignores delivery capacity.", '
            '"findings": [], "gaps_and_questions": []}\n```'
        )

    res = run_blind_review_panel(
        draft_text="Synthetic draft.",
        context_text="Synthetic context.",
        critics=[CriticSpec(name="c-big", provider="codex", role="contrarian")],
        runner_overrides={"c-big": mock_big_picture},
    )
    assert res[0].ok is True
    assert "delivery capacity" in res[0].overall_reflection
    assert "Big-Picture Reflection:" in format_review_digest(res)

    # 2. Free-form LLM-authored Markdown brief published with ledger validation + Evidence Packets + styled DOCX
    ledger_dir = tmp_path / "ledger"
    ledger_dir.mkdir()
    _write_synthetic_ledger(ledger_dir)

    freeform_md = tmp_path / "my_freeform_brief.md"
    freeform_md.write_text(
        "# Bespoke LLM-Authored Synthesis\n\n"
        "A completely free-form narrative written without rigid YAML Mad-Libs slots.\n\n"
        "| Option | Annual Cost |\n| --- | --- |\n| Plan A | $125M/yr |\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "rel_freeform"
    zip_out = tmp_path / "freeform_packet.zip"
    summary = publish_release(
        ledger_dir,
        out_dir,
        brief_md_path=freeform_md,
        brief_stem="BESPOKE_BRIEF",
        build_docx=True,
        zip_out=zip_out,
    )
    assert summary["brief_mode"] == "freeform_md"
    assert "without rigid YAML Mad-Libs slots" in Path(summary["brief_md"]).read_text(encoding="utf-8")
    assert Path(summary["docx"]).is_file()
    with zipfile.ZipFile(summary["docx"]) as dz:
        xml = dz.read("word/document.xml").decode("utf-8")
    assert "$125M/yr" in xml and 'w:fill="16325C"' in xml

    # 3. Standalone `exoskeleton docx` CLI compiles any Markdown file directly
    standalone_docx = tmp_path / "standalone.docx"
    assert cli_main(["docx", str(freeform_md), "-o", str(standalone_docx)]) == 0
    assert standalone_docx.is_file()


def test_docx_breaks_table_header_keep_and_list_restart(tmp_path: Path) -> None:
    """DOCX renderer turns `<br>` into Word line breaks, pins headers with keep_with_next, and resets ordered lists."""
    md = tmp_path / "format_check.md"
    md.write_text(
        "# Format Regression Test\n\n"
        "## First List\n\n"
        "1. First item\n"
        "2. Second item\n\n"
        "## Second List\n\n"
        "1. Restarted first item\n"
        "2. Restarted second item\n\n"
        "## Table Check\n\n"
        "| Col A | Col B |\n"
        "| --- | --- |\n"
        "| Row 1 | Line one<br>Line two<br/>Line three |\n\n"
        "See primary source [DOI 10.1000/example](https://doi.org/10.1000/example).\n",
        encoding="utf-8",
    )
    out_docx = tmp_path / "format_check.docx"
    assert cli_main(["docx", str(md), "-o", str(out_docx)]) == 0
    with zipfile.ZipFile(out_docx) as dz:
        xml = dz.read("word/document.xml").decode("utf-8")
        rels = dz.read("word/_rels/document.xml.rels").decode("utf-8")
    assert "&lt;br&gt;" not in xml and "<br>" not in xml
    assert "<w:br/>" in xml
    assert "<w:keepNext/>" in xml
    assert "<w:hyperlink" in xml and "https://doi.org/10.1000/example" in rels
    assert "ListNumber" not in xml and "Restarted first item" in xml


