"""Purely synthetic unit and regression tests for Synthesis Exoskeleton (zero real data)."""

from __future__ import annotations

import datetime as dt
import json
import shutil
import zipfile
from pathlib import Path

import pytest
import yaml

from exoskeleton.audit import (
    audit_quarantine_compliance,
    audit_scenarios_csv,
    audit_studies_registry,
    audit_study,
    audit_study_dir,
    check_markdown_quarantine_leaks,
    check_numeric_invariance,
)
from exoskeleton.bundle import audit_bundle_hygiene, build_inspectable_bundle
from exoskeleton.cli import _parse_critic_specs, main as cli_main
from exoskeleton.diff import diff_snapshots, format_diff_markdown
from exoskeleton.ledger import classify_author_type, export_snapshot, load_ledger, validate_ledger
from exoskeleton.lit_audit import (
    LIT_AUDIT_FAILURE_CLASSES,
    check_lit_audit_log,
    format_lit_audit_prompts_markdown,
    init_lit_audit_log,
    plan_lit_audit,
    run_lit_audit_edison,
)
from exoskeleton.plan import _assemble_planning_context
from exoskeleton.publish import compile_ir_blocks, publish_release
from exoskeleton.rag import HybridRAG, normalize_ligatures
from exoskeleton.refs import verify_markdown_references
from exoskeleton.review import (
    PRIMED_REVIEW_LENSES,
    CriticSpec,
    _build_cli_command,
    build_primed_review_prompt,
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
    # Active pivotal critique on sim-01 blocks BOTH model-only C3 AND fact+study C1 (supported_by_facts loophole closed)
    errs = validate_ledger(ledger)
    assert any("C3" in e and "sim-01" in e for e in errs)
    assert any("Claim C1:" in e and "sim-01" in e for e in errs)

    # Pure primary-data claim (empty supported_by_studies) is NOT blocked by sim-01's model critique
    ledger["claims"]["C-PURE"] = {
        "claim_id": "C-PURE",
        "claim": "Pure primary-data anchor from F1 only.",
        "tier": "high_confidence",
        "supported_by_facts": ["F1"],
    }
    errs_pure = validate_ledger(ledger)
    assert not any("Claim C-PURE:" in e for e in errs_pure)
    del ledger["claims"]["C-PURE"]

    # Explicit non-empty independent_of_study_critiques rationale backed by non-model primary facts clears C1
    ledger["claims"]["C1"]["independent_of_study_critiques"] = (
        "Accounting total derived solely from primary survey anchor F1; sim-01 provides background only."
    )
    errs_indep = validate_ledger(ledger)
    assert not any("Claim C1:" in e for e in errs_indep)

    # Model-derived fact (source_type='model_output') CANNOT waive active pivotal study critiques
    ledger["facts"]["F1"]["source_type"] = "model_output"
    errs_model_fact = validate_ledger(ledger)
    assert any("Claim C1:" in e and "model-derived facts" in e for e in errs_model_fact)
    del ledger["facts"]["F1"]["source_type"]

    # Claim with independent_of_study_critiques that still quotes policy magnitudes alongside sim-01 MUST fail
    orig_headline = ledger["claims"]["C1"]["headline"]
    ledger["claims"]["C1"]["headline"] = "sim-01 projects $410/DALY across region_X."
    errs_quoted = validate_ledger(ledger)
    assert any("Claim C1:" in e and "quotes policy magnitudes" in e for e in errs_quoted)
    ledger["claims"]["C1"]["headline"] = orig_headline

    # Malformed study readmission schema fails validation; valid readmission passes
    ledger["studies"]["sim-01"]["readmission"] = {"status": "directional_only", "approved_by": ""}
    errs_readm_bad = validate_ledger(ledger)
    assert any("Study sim-01:" in e and "approved_by" in e for e in errs_readm_bad)
    assert any("Study sim-01:" in e and "rationale" in e for e in errs_readm_bad)
    ledger["studies"]["sim-01"]["readmission"] = {
        "status": "directional_only",
        "approved_by": "Lead Methodologist",
        "rationale": "Ordering verified; absolute scale remains provisional.",
        "audit_script": "audits/check_sim01.py",
    }
    assert not any("Study sim-01:" in e for e in validate_ledger(ledger))
    del ledger["studies"]["sim-01"]["readmission"]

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


def test_honest_ai_vs_human_labeling_separation_and_validation(tmp_path: Path) -> None:
    """AI-only reviews never emit 'Human Reviewer' headings; mixed Human + AI separate cleanly."""
    # Safe inference checks
    assert classify_author_type({"author": "claude-opus"}) == "ai_agent"
    assert classify_author_type({"author": "codex-logic_auditor-1"}) == "ai_agent"
    assert classify_author_type({"author": "gpt-5-specialist"}) == "ai_agent"
    assert classify_author_type({"author": "gemini-critic"}) == "ai_agent"
    assert classify_author_type({"author": "exoskeleton-iterate"}) == "ai_agent"
    assert classify_author_type({"author": "hybrid-pipeline"}) == "ai_agent"
    assert classify_author_type({"author": "reviewer-a"}) == "ai_agent"  # ambiguous never claims human
    assert classify_author_type({"author": "non-human-bot"}) == "ai_agent"
    assert classify_author_type({"author": "Dr. A. Smith", "author_type": "human"}) == "human"
    assert classify_author_type({"author": "Dr. B. Lee (human)"}) == "human"
    assert classify_author_type({"author": "human-expert"}) == "human"

    # Part A: AI-only ledger
    ai_ledger = tmp_path / "ai_only"
    ai_ledger.mkdir()
    _write_synthetic_ledger(ai_ledger)
    # Add invalid author_type check first
    bad = load_ledger(ai_ledger)
    bad["critiques"]["CR1"]["author_type"] = "oracle"
    bad["notes"]["N1"]["author_type"] = "cyborg"
    errs = validate_ledger(bad)
    assert any("CR1" in e and "author_type" in e for e in errs)
    assert any("N1" in e and "author_type" in e for e in errs)

    # Publish AI-only ledger
    ai_out = tmp_path / "ai_out"
    ai_summary = publish_release(ai_ledger, ai_out)
    assert ai_summary["review_provenance"] == {
        "human_critiques": 0,
        "ai_critiques": 1,
        "human_notes": 0,
        "ai_notes": 1,
    }
    pkt_ai = (ai_out / "evidence_packets" / "C1.md").read_text(encoding="utf-8")
    assert "## Human Reviewer Notes" not in pkt_ai
    assert "## Multi-Model & Human Critique Trail" not in pkt_ai
    assert "## Human Expert Review" not in pkt_ai
    assert "## Automated & Multi-Model Critique Trail" in pkt_ai
    assert "## Open Questions & Follow-Up Notes" in pkt_ai
    assert "[AI Agent]" in pkt_ai
    assert "[Human]" not in pkt_ai

    brief_ai = Path(ai_summary["brief_md"]).read_text(encoding="utf-8")
    assert "Human-Reader Edition" not in brief_ai
    assert "## Human Reviewer" not in brief_ai

    # Part B: Mixed Human + AI critiques & notes
    mix_ledger = tmp_path / "mixed"
    mix_ledger.mkdir()
    _write_synthetic_ledger(mix_ledger)
    crits = yaml.safe_load((mix_ledger / "critiques.yaml").read_text(encoding="utf-8"))
    crits["critiques"].append(
        {
            "critique_id": "CR-HUM",
            "author": "Dr. Jane Expert",
            "author_type": "human",
            "severity": "non_pivotal",
            "status": "open",
            "targets": ["C1"],
            "summary": "Check rural transport cost assumptions in Phase 2.",
        }
    )
    (mix_ledger / "critiques.yaml").write_text(yaml.safe_dump(crits), encoding="utf-8")

    notes = yaml.safe_load((mix_ledger / "notes.yaml").read_text(encoding="utf-8"))
    notes["notes"][0]["author"] = "codex-scout"
    notes["notes"][0]["author_type"] = "ai_agent"
    notes["notes"][0]["kind"] = "data_need"
    notes["notes"].append(
        {
            "note_id": "N-HUM",
            "author": "Dr. Jane Expert",
            "author_type": "human",
            "kind": "question",
            "targets": ["C1"],
            "text": "Verify clinic cold-chain capacity before rollout.",
        }
    )
    (mix_ledger / "notes.yaml").write_text(yaml.safe_dump(notes), encoding="utf-8")

    mix_out = tmp_path / "mix_out"
    mix_summary = publish_release(mix_ledger, mix_out)
    assert mix_summary["review_provenance"] == {
        "human_critiques": 1,
        "ai_critiques": 1,
        "human_notes": 1,
        "ai_notes": 1,
    }
    pkt_mix = (mix_out / "evidence_packets" / "C1.md").read_text(encoding="utf-8")
    assert "## Human Expert Review" in pkt_mix
    assert "## Automated & Multi-Model Critique Trail" in pkt_mix
    assert "## Open Questions & Follow-Up Notes" in pkt_mix
    assert "## Human Reviewer Notes & Follow-Up Questions" not in pkt_mix

    # Human critique lives ONLY in Human Expert Review; AI critique lives ONLY in Automated trail
    h_idx = pkt_mix.index("## Human Expert Review")
    a_idx = pkt_mix.index("## Automated & Multi-Model Critique Trail")
    n_idx = pkt_mix.index("## Open Questions & Follow-Up Notes")
    human_sec = pkt_mix[h_idx:a_idx]
    ai_sec = pkt_mix[a_idx:n_idx]
    notes_sec = pkt_mix[n_idx:]

    assert "[Human]" in human_sec and "CR-HUM" in human_sec and "CR1" not in human_sec
    assert "[AI Agent]" in ai_sec and "CR1" in ai_sec and "CR-HUM" not in ai_sec
    assert "[Human]" in notes_sec and "N-HUM" in notes_sec
    assert "[AI Agent]" in notes_sec and "N1" in notes_sec

    brief_mix = Path(mix_summary["brief_md"]).read_text(encoding="utf-8")
    assert "1 human critique, 1 AI-agent critique; 1 human note, 1 AI-agent note" in brief_mix
    assert "[Human] CR-HUM" in brief_mix
    assert "[Human] Question" in brief_mix
    assert "[AI Agent] Data Need" in brief_mix


def test_parameter_health_rich_minimal_missing_and_rendered_tables(tmp_path: Path) -> None:
    """audit_study extracts parameter_health cleanly across rich, minimal, and missing calibration.json."""
    # 1. Rich study with calibration.json + model/engine.py
    rich = tmp_path / "sim-rich"
    (rich / "output").mkdir(parents=True)
    (rich / "model").mkdir(parents=True)
    (rich / "model" / "engine.py").write_text(
        "def run_sim():\n    # 50-year burn-in to equilibrium before intervention\n    return 1.0\n",
        encoding="utf-8",
    )
    (rich / "output" / "scenarios.csv").write_text(
        "scenario,metric,point,ci_low,ci_high\narm_a,cost,100,80,120\n",
        encoding="utf-8",
    )
    (rich / "output" / "governance_appendix.md").write_text(
        "| `study_admission` | admit_scoped |\n| `open_pivotal_fixable` | [] |\n",
        encoding="utf-8",
    )
    (rich / "output" / "calibration.json").write_text(
        json.dumps(
            {
                "burnin_check": {"passed": True, "max_rel_drift": 1e-4},
                "stage1_micro": {
                    "summary": {"p_micro_1": {"mean": 0.4, "sd": 0.05}},
                },
                "fixed_parameters": {"k_fixed_1": 1.2, "k_fixed_2": 0.8},
                "sampler": {
                    "rhat_max": 1.008,
                    "ess_min": 920.5,
                    "deep_mode_ess_target": 100.0,  # must NOT overwrite ess_min
                    "retry_disclosure": {"first_attempt": {"rhat_max": 1.45, "ess": 25.0}},  # must NOT pollute
                },
                "rolling_origin": {"ro1": {"rhat_max": 1.12, "ess": 120.0}},  # must NOT pollute full posterior
                "sampler_history": {"ess_history": [12.0, 40.0]},  # must NOT overwrite ess_min
                "pre_calibration": {
                    "synthetic_recovery": {
                        "parameters": {"fake_rec": {"z_shift": 9.9}},  # must NOT flag real tension
                    }
                },
                "posterior_summary": {
                    "alpha": {"z_shift": 3.1, "prior_95ci": [0.1, 0.5], "post_median": 0.3},
                    "beta": {"z_shift": 0.8, "prior_95ci": [1.0, 2.0], "post_median": 2.4},
                    "gamma": {"z_shift": 0.5, "prior_95ci": [0.0, 1.0], "post_median": 0.4},
                    "delta": {"prior_mean": 0.0, "prior_sd": 1.0, "post_median": -2.9},
                },
            }
        ),
        encoding="utf-8",
    )
    res_rich = audit_study(rich, study_id="sim-rich")
    ph_rich = res_rich["parameter_health"]
    assert ph_rich["calibration_exists"] is True
    assert ph_rich["engine_exists"] is True
    assert ph_rich["has_burnin_check"] is True
    assert ph_rich["engine_has_burnin_or_equilibrium"] is True
    assert ph_rich["prior_posterior_tension_flags"] == ["alpha", "beta", "delta"]
    assert ph_rich["fixed_params_declared"] == 3
    assert ph_rich["stage1_micro_declared"] is True
    assert ph_rich["rhat_max"] == pytest.approx(1.008)
    assert ph_rich["ess_min"] == pytest.approx(920.5)

    # 2. Minimal empty calibration.json (plus unrelated stationary rolling folds must NOT falsely trigger burn-in)
    minimal = tmp_path / "sim-min"
    (minimal / "output").mkdir(parents=True)
    (minimal / "output" / "scenarios.csv").write_text(
        "scenario,metric,point,ci_low,ci_high\narm_a,cost,10,8,12\n",
        encoding="utf-8",
    )
    (minimal / "output" / "calibration.json").write_text(
        json.dumps({"rolling_origin": {"pooled_stationary_folds_1_2": {"wape": 0.07}}}),
        encoding="utf-8",
    )
    res_min = audit_study_dir(minimal, study_id="sim-min")
    ph_min = res_min["parameter_health"]
    assert ph_min["calibration_exists"] is True
    assert ph_min["has_burnin_check"] is False
    assert ph_min["prior_posterior_tension_flags"] == []
    assert ph_min["fixed_params_declared"] == 0
    assert ph_min["rhat_max"] is None
    assert ph_min["ess_min"] is None

    # 3. Missing calibration.json
    missing = tmp_path / "sim-missing"
    (missing / "output").mkdir(parents=True)
    (missing / "output" / "scenarios.csv").write_text(
        "scenario,metric,point,ci_low,ci_high\narm_a,cost,10,8,12\n",
        encoding="utf-8",
    )
    ph_miss = audit_study_dir(missing, study_id="sim-missing")["parameter_health"]
    assert ph_miss["calibration_exists"] is False
    assert ph_miss["has_burnin_check"] is False
    assert ph_miss["rhat_max"] is None and ph_miss["ess_min"] is None

    # 4. Verify Parameter & Physics Health renders in Evidence Packet & Appendix C
    ledger_dir = tmp_path / "ledger"
    ledger_dir.mkdir()
    _write_synthetic_ledger(ledger_dir)
    aud_path = tmp_path / "studies_audit.json"
    aud_path.write_text(json.dumps({"sim-01": res_rich}), encoding="utf-8")
    rel_out = tmp_path / "rel_ph"
    summary = publish_release(ledger_dir, rel_out, studies_audit_path=aud_path)
    pkt = (rel_out / "evidence_packets" / "C1.md").read_text(encoding="utf-8")
    brief = Path(summary["brief_md"]).read_text(encoding="utf-8")
    assert "Parameter & Physics Health" in pkt
    assert "Burn-in: ok" in pkt and "Tension: 3 (alpha, beta, delta)" in pkt and "Fixed: 3" in pkt
    assert "Parameter & Physics Health" in brief
    assert "920 / 1.008" in brief


def test_quarantine_flagging_and_separation_in_packets_and_briefs(tmp_path: Path) -> None:
    """Quarantined studies/claims are flagged on leaks and separated under explicit policy-quarantine headings."""
    ledger_dir = tmp_path / "q_ledger"
    ledger_dir.mkdir()
    (ledger_dir / "facts.yaml").write_text(
        yaml.safe_dump({"facts": [{"id": "F1", "statement": "Primary baseline rate = 12%."}]}),
        encoding="utf-8",
    )
    (ledger_dir / "studies.yaml").write_text(
        yaml.safe_dump(
            {
                "studies": [
                    {"study_id": "sim-admit", "wave": "w1", "path": "sim-admit"},
                    {"study_id": "sim-blocked", "wave": "w1", "path": "sim-blocked"},
                ]
            }
        ),
        encoding="utf-8",
    )
    (ledger_dir / "claims.yaml").write_text(
        yaml.safe_dump(
            {
                "claims": [
                    {
                        "claim_id": "C-SETTLED",
                        "theme": "Core Portfolio",
                        "tier": "high_confidence",
                        "claim": "Verified primary intervention costs $120/unit.",
                        "supported_by_facts": ["F1"],
                        "supported_by_studies": ["sim-admit"],
                    },
                    {
                        "claim_id": "C-LEAK",
                        "theme": "Core Portfolio",
                        "tier": "directional_conditional",
                        "headline": "Modeled ICER is $410/DALY across regions.",
                        "claim": "Program B achieves an ICER of $410/DALY with 18% reduction.",
                        "supported_by_studies": ["sim-blocked"],
                        "evidence_table": [
                            {"Study": "sim-blocked", "ICER": "$410/DALY"},
                        ],
                    },
                    {
                        "claim_id": "C-WITHHELD",
                        "theme": "Core Portfolio",
                        "tier": "exploratory_withheld",
                        "headline": "Exploratory diagnostic ICER $890/DALY.",
                        "claim": "Exploratory diagnostic suggests $890/DALY under uncalibrated priors.",
                        "supported_by_studies": ["sim-blocked"],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    (ledger_dir / "critiques.yaml").write_text(yaml.safe_dump({"critiques": []}), encoding="utf-8")
    (ledger_dir / "notes.yaml").write_text(yaml.safe_dump({"notes": []}), encoding="utf-8")

    studies_audit = {
        "sim-admit": {"study_admission": "admit_scoped", "quarantined": False, "holdout_wape": 0.06},
        "sim-blocked": {"study_admission": "pivotal_blocked", "quarantined": True, "holdout_wape": 0.28},
    }
    aud_path = tmp_path / "audit.json"
    aud_path.write_text(json.dumps(studies_audit), encoding="utf-8")

    # 1. Compliance helper flags C-LEAK (directional_conditional citing pivotal_blocked with $410/DALY)
    #    but does NOT flag C-WITHHELD (already exploratory_withheld) or C-SETTLED (admitted study)
    ledger = load_ledger(ledger_dir)
    warns = audit_quarantine_compliance(ledger, studies_audit)
    assert len(warns) == 1
    assert warns[0]["scope"] == "claim"
    assert warns[0]["claim_id"] == "C-LEAK"
    assert "sim-blocked" in warns[0]["quarantined_studies"]

    # 2. Markdown leak detector catches unquarantined headline quote, ignores Quarantined Diagnostics section
    leaky_md = (
        "# Synthesis Brief\n\n"
        "## Headline Policy Table\n\n"
        "| Study | Modeled ICER |\n| --- | --- |\n"
        "| sim-blocked | $410/DALY |\n\n"
        "## Quarantined Diagnostics — Do Not Cite for Policy\n\n"
        "| sim-blocked | $410/DALY |\n"
    )
    md_warns = check_markdown_quarantine_leaks(leaky_md, studies_audit, ledger=ledger)
    assert len(md_warns) == 1
    assert md_warns[0]["section"] == "Headline Policy Table"
    assert "sim-blocked" in md_warns[0]["referenced_ids"]

    # 3. strict_quarantine=True blocks publication when leaks exist
    with pytest.raises(ValueError, match="quarantined policy magnitude leaks"):
        publish_release(ledger_dir, tmp_path / "strict_fail", studies_audit_path=aud_path, strict_quarantine=True)

    # 4. Published brief, index, and packets cleanly quarantine C-LEAK & C-WITHHELD away from settled headline tables
    rel_out = tmp_path / "q_rel"
    summary = publish_release(ledger_dir, rel_out, studies_audit_path=aud_path)
    assert len(summary["quarantine_warnings"]) == 1  # claim-level warning on C-LEAK; 0 markdown leaks!

    brief = Path(summary["brief_md"]).read_text(encoding="utf-8")
    kf_idx = brief.index("## Key Findings by Decision Theme")
    q_idx = brief.index("## Quarantined Diagnostics — Do Not Cite for Policy")
    settled_body = brief[kf_idx:q_idx]
    assert "C-SETTLED" in settled_body
    assert "C-WITHHELD" not in settled_body
    assert "C-LEAK" not in settled_body
    assert "C-WITHHELD" in brief[q_idx:] and "C-LEAK" in brief[q_idx:]

    pkt_q = (rel_out / "evidence_packets" / "C-LEAK.md").read_text(encoding="utf-8")
    assert "Quarantined Diagnostics — Do Not Cite for Policy" in pkt_q
    assert "[QUARANTINED]" in pkt_q

    idx_md = Path(summary["index_md"]).read_text(encoding="utf-8")
    assert "## Quarantined Diagnostics — Do Not Cite for Policy" in idx_md
    assert idx_md.index("C-SETTLED") < idx_md.index("## Quarantined Diagnostics — Do Not Cite for Policy")
    assert idx_md.index("## Quarantined Diagnostics — Do Not Cite for Policy") < idx_md.index("C-WITHHELD")


def test_build_inspectable_bundle_hygiene_repro_provenance_and_cli(tmp_path: Path) -> None:
    """build_inspectable_bundle copies safe non-sealed data + REPRODUCE.md, scrubs secrets/holdouts/caches, and reports provenance."""
    ledger_dir = tmp_path / "ledger"
    ledger_dir.mkdir()
    _write_synthetic_ledger(ledger_dir)

    # Add one explicit human critique alongside the existing AI critique
    crits = yaml.safe_load((ledger_dir / "critiques.yaml").read_text(encoding="utf-8"))
    crits["critiques"].append(
        {
            "critique_id": "CR-H1",
            "author": "Dr. A. Expert",
            "author_type": "human",
            "severity": "non_pivotal",
            "status": "open",
            "targets": ["C1"],
            "summary": "Verify transport cost breakdown.",
        }
    )
    (ledger_dir / "critiques.yaml").write_text(yaml.safe_dump(crits), encoding="utf-8")

    # Build a synthetic study directory containing safe inputs + forbidden/secret/cache/oversized files
    study = ledger_dir / "sim-01"
    (study / "model" / "__pycache__").mkdir(parents=True)
    (study / "output").mkdir(parents=True)
    (study / "data_collected" / "local_redacted").mkdir(parents=True)
    (study / "data_collected" / "raw_archives").mkdir(parents=True)
    (study / "data").mkdir(parents=True)

    (study / "model" / "engine.py").write_text(
        "# Generated under /Users/alice/private_proj\n"
        "def step(x):\n    return x * 0.9\n",
        encoding="utf-8",
    )
    (study / "model" / "reproduce.py").write_text("print('ok')\n", encoding="utf-8")
    (study / "model" / "__pycache__" / "engine.cpython-314.pyc").write_bytes(b"pyc-bytes")

    (study / "output" / "scenarios.csv").write_text(
        "scenario,metric,point,ci_low,ci_high\narm_a,cost,100,80,120\n",
        encoding="utf-8",
    )
    (study / "output" / "calibration.json").write_text(
        json.dumps({"burnin_check": {"passed": True}, "rhat_max": 1.004, "ess_min": 1200}),
        encoding="utf-8",
    )
    (study / "output" / "report.md").write_text(
        "Source path was /Users/alice/work/run1.\n",
        encoding="utf-8",
    )
    (study / "output" / "governance_appendix.md").write_text(
        "| `study_admission` | admit_scoped |\n| `open_pivotal_fixable` | [] |\n",
        encoding="utf-8",
    )
    (study / "output" / "posterior.npz").write_bytes(b"NPZ-BINARY")
    (study / "output" / "cache.pkl").write_bytes(b"PKL-BINARY")

    # Safe non-sealed training data
    (study / "data_collected" / "train_series.csv").write_text("year,count\n2020,100\n", encoding="utf-8")
    (study / "data_collected" / "data_manifest.json").write_text(
        json.dumps({"source": "/Users/alice/raw/train_series.csv"}),
        encoding="utf-8",
    )
    (study / "data_collected" / "notes.md").write_text("Clean training documentation.\n", encoding="utf-8")
    (study / "data" / "extra_clean.csv").write_text("id,val\n1,0.5\n", encoding="utf-8")

    # Forbidden sealed holdouts, redacted dirs, secrets, and oversized data file (> 0.01 MB)
    (study / "data_collected" / "holdouts.csv").write_text("year,holdout\n2024,99\n", encoding="utf-8")
    (study / "data_collected" / "site_rct_holdout_v1.csv").write_text("arm,y\n1,0.5\n", encoding="utf-8")
    (study / "data_collected" / "withhold_validation.csv").write_text("x,y\n1,2\n", encoding="utf-8")
    (study / "data_collected" / "local_redacted" / "private.csv").write_text("pii,1\n", encoding="utf-8")
    (study / "data_collected" / "raw_archives" / "dump.csv").write_text("raw,1\n", encoding="utf-8")
    (study / "data_collected" / "leaked_secret.json").write_text(
        json.dumps({"api_key": "sk-ant-syntheticsecret1234567890"}),
        encoding="utf-8",
    )
    (study / "data" / "oversized.csv").write_text("a,b\n" + ("1,2\n" * 4000), encoding="utf-8")

    # Publish a small synthesis packet first
    packet_dir = tmp_path / "packet"
    publish_release(ledger_dir, packet_dir, brief_stem="SYNTH_BRIEF")

    bundle_dir = tmp_path / "runnable_bundle"
    zip_out = tmp_path / "runnable_bundle.zip"
    res = build_inspectable_bundle(
        ledger_dir,
        bundle_dir,
        packet_dir=packet_dir,
        brief_stem="SYNTH_BRIEF",
        version_label="v1-test",
        max_data_file_mb=0.01,
        zip_output=True,
        zip_path=zip_out,
    )
    assert res["ok"] is True
    assert res["hygiene_ok"] is True
    assert res["study_count"] == 1
    assert res["data_files_copied"] == 4  # train_series.csv, data_manifest.json, notes.md, extra_clean.csv
    assert res["excluded_count"] >= 9
    assert res["review_provenance"] == {
        "human_critiques": 1,
        "ai_critiques": 1,
        "human_notes": 0,
        "ai_notes": 1,
    }
    assert audit_bundle_hygiene(bundle_dir, max_data_file_mb=0.01) == []

    # Verify required top-level files & content
    assert (bundle_dir / "MANIFEST.json").is_file()
    ai_readme = (bundle_dir / "AI_README.md").read_text(encoding="utf-8")
    assert "1 human critique" in ai_readme
    assert "1 AI-agent critique" in ai_readme
    assert "0 human notes" in ai_readme and "1 AI-agent note" in ai_readme
    assert "Quarantined Diagnostics — Do Not Cite for Policy" in ai_readme

    repro_md = (bundle_dir / "REPRODUCE.md").read_text(encoding="utf-8")
    assert "studies/sim-01/model/reproduce.py" in repro_md
    assert "data_collected" in repro_md and "holdouts.csv" in repro_md

    # Safe data included; forbidden/secret/cache/oversized strictly absent
    assert (bundle_dir / "studies" / "sim-01" / "data_collected" / "train_series.csv").is_file()
    assert (bundle_dir / "studies" / "sim-01" / "data" / "extra_clean.csv").is_file()
    assert not (bundle_dir / "studies" / "sim-01" / "data_collected" / "holdouts.csv").exists()
    assert not (bundle_dir / "studies" / "sim-01" / "data_collected" / "site_rct_holdout_v1.csv").exists()
    assert not (bundle_dir / "studies" / "sim-01" / "data_collected" / "withhold_validation.csv").exists()
    assert not (bundle_dir / "studies" / "sim-01" / "data_collected" / "local_redacted").exists()
    assert not (bundle_dir / "studies" / "sim-01" / "data_collected" / "raw_archives").exists()
    assert not (bundle_dir / "studies" / "sim-01" / "data_collected" / "leaked_secret.json").exists()
    assert not (bundle_dir / "studies" / "sim-01" / "data" / "oversized.csv").exists()
    assert not (bundle_dir / "studies" / "sim-01" / "model" / "__pycache__").exists()
    assert not (bundle_dir / "studies" / "sim-01" / "output" / "posterior.npz").exists()
    assert not (bundle_dir / "studies" / "sim-01" / "output" / "cache.pkl").exists()

    # Local /Users/ path sanitized cleanly
    assert "/Users/" not in (bundle_dir / "studies" / "sim-01" / "output" / "report.md").read_text(encoding="utf-8")
    assert "<user_home>" in (bundle_dir / "studies" / "sim-01" / "output" / "report.md").read_text(encoding="utf-8")

    # Verified ZIP contains REPRODUCE.md & safe training CSV and excludes holdouts.csv
    with zipfile.ZipFile(zip_out) as zf:
        znames = set(zf.namelist())
        assert f"{bundle_dir.name}/REPRODUCE.md" in znames
        assert f"{bundle_dir.name}/studies/sim-01/data_collected/train_series.csv" in znames
        assert not any("holdouts.csv" in n or "leaked_secret.json" in n for n in znames)

    # CLI `exo bundle` / `exoskeleton bundle` works end-to-end (with --no-zip)
    cli_out = tmp_path / "cli_bundle"
    assert cli_main(["bundle", str(ledger_dir), str(cli_out), "--no-zip", "--max-data-file-mb", "0.01"]) == 0
    assert (cli_out / "MANIFEST.json").is_file() and (cli_out / "REPRODUCE.md").is_file()


def test_primed_review_lenses_and_plan_physics_human_signals(tmp_path: Path) -> None:
    """All 4 orthogonal non-caging primed review lenses build clean prompts and plan.py surfaces physics + human signals."""
    from exoskeleton.review import (
        ORTHOGONAL_REVIEW_LENSES,
        build_orthogonal_critic_specs,
        build_orthogonal_review_prompts,
    )

    expected_lenses = {
        "physics_say_do",
        "executive_quarantine",
        "cross_study_logic",
        "claim_skeptic",
        "cold_reader",
        "writing_teacher",
        "editorial_polish",
    }
    expected_orthogonal = {"physics_say_do", "executive_quarantine", "cross_study_logic", "claim_skeptic"}
    assert set(PRIMED_REVIEW_LENSES.keys()) == expected_lenses
    assert set(ORTHOGONAL_REVIEW_LENSES) == expected_orthogonal

    # Orthogonal suite builds 4 Phase-1 truth-surface specs and auto-enables web ONLY for claim_skeptic
    suite_specs = build_orthogonal_critic_specs("codex", model="gpt-5", bundle_path="/tmp/b")
    assert [s.role for s in suite_specs] == list(ORTHOGONAL_REVIEW_LENSES)
    web_roles = {s.role for s in suite_specs if s.allow_web}
    assert web_roles == {"claim_skeptic"}
    offline_specs = build_orthogonal_critic_specs("codex", allow_web_for_external=False)
    assert all(not s.allow_web for s in offline_specs)

    suite_prompts = build_orthogonal_review_prompts(draft_text="Synthetic draft.", bundle_path="/tmp/b")
    assert set(suite_prompts.keys()) == expected_orthogonal
    assert "universal negatives" in suite_prompts["claim_skeptic"].lower()
    ed_prompt = build_primed_review_prompt("editorial_polish", draft_text="Synthetic draft.")
    assert "numeric & quarantine invariance" in ed_prompt.lower()

    # CLI `--lens all --prompt-out <dir>` writes all 4 orthogonal prompt files
    out_dir = tmp_path / "all_prompts"
    assert cli_main(["review", "--lens", "all", "--prompt-out", str(out_dir)]) == 0
    for lens in ORTHOGONAL_REVIEW_LENSES:
        assert (out_dir / f"{lens}.md").is_file()

    for lens in sorted(expected_lenses):
        p_open = build_primed_review_prompt(
            lens,
            draft_text="Synthetic draft text.",
            context_text="Synthetic context.",
            bundle_path="/tmp/synthetic_bundle",
        )
        assert len(p_open) > 300
        assert lens in p_open
        assert "NOT a rigid checklist" in p_open
        assert "/tmp/synthetic_bundle" in p_open
        assert "Synthetic draft text." in p_open

        p_json = build_primed_review_prompt(lens, structured_json=True)
        assert '"findings"' in p_json and '"gaps_and_questions"' in p_json

    with pytest.raises(ValueError, match="Unknown primed review lens"):
        build_primed_review_prompt("nonexistent_lens")

    # CLI `review --lens ... --prompt-out` works cleanly without invoking external LLM
    prompt_out = tmp_path / "lens_prompt.md"
    rc = cli_main(
        [
            "review",
            "--lens",
            "executive_quarantine",
            "--bundle",
            str(tmp_path / "bundle_ref"),
            "--prompt-out",
            str(prompt_out),
        ]
    )
    assert rc == 0
    txt = prompt_out.read_text(encoding="utf-8")
    assert "Quarantined Diagnostics" in txt and "human" in txt.lower()

    # Plan context surfaces parameter_health anomalies and human critiques
    ledger_dir = tmp_path / "plan_ledger"
    ledger_dir.mkdir()
    _write_synthetic_ledger(ledger_dir)
    crits = yaml.safe_load((ledger_dir / "critiques.yaml").read_text(encoding="utf-8"))
    crits["critiques"].append(
        {
            "critique_id": "CR-HUMAN",
            "author": "Dr. Domain Reviewer",
            "author_type": "human",
            "severity": "non_pivotal",
            "status": "open",
            "targets": ["C1"],
            "summary": "Check clinic capacity ceiling.",
        }
    )
    (ledger_dir / "critiques.yaml").write_text(yaml.safe_dump(crits), encoding="utf-8")
    ctx = _assemble_planning_context(
        ledger_dir,
        studies_audit={
            "sim-01": {
                "study_admission": "admit_scoped",
                "parameter_health": {
                    "calibration_exists": True,
                    "has_burnin_check": False,
                    "prior_posterior_tension_flags": ["beta0"],
                    "rhat_max": 1.09,
                    "ess_min": 250.0,
                },
            }
        },
    )
    assert "parameter_health_anomalies_and_human_signals" in ctx
    assert "prior_posterior_tension=['beta0']" in ctx
    assert "no_burnin_check_in_calibration_json" in ctx
    assert "Human Critique `CR-HUMAN`" in ctx


def test_bundle_security_symlinks_traversal_empty_path_hygiene_and_versioned_zip(tmp_path: Path) -> None:
    """Covers Blockers #1, #2, #3, #4, #8: symlinks, path traversal, rmtree guard, empty study path, fail-closed hygiene, versioned ZIP."""
    ledger_dir = tmp_path / "sec_ledger"
    ledger_dir.mkdir()
    _write_synthetic_ledger(ledger_dir)

    # Outside file that a symlink tries to exfiltrate
    outside_secret = tmp_path / "outside_secret.csv"
    outside_secret.write_text("secret_col\nTOPSECRET\n", encoding="utf-8")
    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()
    (outside_dir / "exfil.csv").write_text("x\n1\n", encoding="utf-8")

    # Study with symlinks, broadened forbidden files, expanded secrets, AND allowed holdout_seal_audit.json
    study = ledger_dir / "sim-01"
    (study / "output").mkdir(parents=True)
    (study / "data_collected" / "my_local_redacted_sub").mkdir(parents=True)
    (study / "output" / "scenarios.csv").write_text(
        "scenario,metric,point,ci_low,ci_high\narm_a,cost,10,8,12\n",
        encoding="utf-8",
    )
    (study / "output" / "holdout_seal_audit.json").write_text(
        json.dumps({"holdout_looks": 1, "seal_status": "locked"}),
        encoding="utf-8",
    )
    (study / "data_collected" / "clean.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    # Symlink file & symlink directory escape attempts
    (study / "data_collected" / "link_out.csv").symlink_to(outside_secret)
    (study / "data").symlink_to(outside_dir)
    # Broadened forbidden filenames/dirs
    (study / "data_collected" / "holdout.csv").write_text("h\n1\n", encoding="utf-8")
    (study / "data_collected" / "holdouts.json").write_text("{}", encoding="utf-8")
    (study / "data_collected" / "sealed_holdout_2025.csv").write_text("h\n1\n", encoding="utf-8")
    (study / "data_collected" / "withheld_eval.csv").write_text("h\n1\n", encoding="utf-8")
    (study / "data_collected" / ".env.prod").write_text("FOO=bar\n", encoding="utf-8")
    (study / "data_collected" / "my_local_redacted_sub" / "x.csv").write_text("a\n1\n", encoding="utf-8")
    # Expanded secret patterns
    (study / "data_collected" / "gh_pat.txt").write_text(
        "token=github_pat_1234567890abcdefghijklmno\n", encoding="utf-8"
    )
    (study / "data_collected" / "aws_key.txt").write_text("AKIAIOSFODNN7EXAMPLE\n", encoding="utf-8")
    (study / "data_collected" / "priv.txt").write_text(
        "-----BEGIN RSA PRIVATE KEY-----\nMIIE...\n", encoding="utf-8"
    )
    (study / "data_collected" / "svc.txt").write_text(
        "key=sk-svcacct-abcdefghij1234567890\n", encoding="utf-8"
    )

    # Blocker #3: study entry with empty path MUST NOT silently bundle ledger_dir
    studies_doc = yaml.safe_load((ledger_dir / "studies.yaml").read_text(encoding="utf-8"))
    studies_doc["studies"].append({"study_id": "sim-empty-path", "wave": "w2", "path": ""})
    (ledger_dir / "studies.yaml").write_text(yaml.safe_dump(studies_doc), encoding="utf-8")

    # Blocker #2: unsafe brief_stem and overlapping out_dir guards
    with pytest.raises(ValueError, match="Unsafe brief_stem"):
        build_inspectable_bundle(ledger_dir, tmp_path / "b_fail", brief_stem="../escape")
    with pytest.raises(ValueError, match="overlapping ledger_dir"):
        build_inspectable_bundle(ledger_dir, ledger_dir)
    with pytest.raises(ValueError, match="overlapping ledger_dir"):
        build_inspectable_bundle(ledger_dir, ledger_dir / "nested_bundle")
    with pytest.raises(ValueError, match="overlapping ledger_dir"):
        build_inspectable_bundle(ledger_dir, tmp_path)
    assert (ledger_dir / "facts.yaml").is_file()  # ledger untouched!

    # Blocker #8: versioned out_dir preserves `.2` in default zip filename (`Archive_v1.2.zip`)
    ver_bundle = tmp_path / "Archive_v1.2"
    res = build_inspectable_bundle(ledger_dir, ver_bundle, zip_output=True)
    assert res["ok"] is True
    assert res["study_count"] == 1  # sim-empty-path skipped cleanly!
    assert not (ver_bundle / "studies" / "sim-empty-path").exists()
    assert Path(res["zip"]).name == "Archive_v1.2.zip"
    assert (ver_bundle / "studies" / "sim-01" / "output" / "holdout_seal_audit.json").is_file()
    assert (ver_bundle / "studies" / "sim-01" / "data_collected" / "clean.csv").is_file()
    assert not (ver_bundle / "studies" / "sim-01" / "data_collected" / "link_out.csv").exists()
    assert not (ver_bundle / "studies" / "sim-01" / "data").exists()
    for bad_name in (
        "holdout.csv",
        "holdouts.json",
        "sealed_holdout_2025.csv",
        "withheld_eval.csv",
        ".env.prod",
        "gh_pat.txt",
        "aws_key.txt",
        "priv.txt",
        "svc.txt",
    ):
        assert not (ver_bundle / "studies" / "sim-01" / "data_collected" / bad_name).exists()
    assert not (ver_bundle / "studies" / "sim-01" / "data_collected" / "my_local_redacted_sub").exists()

    # Blocker #1: dangling symlink inside bundle triggers fail-closed hygiene error without crashing
    (ver_bundle / "dangling_link.txt").symlink_to(tmp_path / "does_not_exist_target")
    hyg_errs = audit_bundle_hygiene(ver_bundle)
    assert any("Symlink present" in e for e in hyg_errs)
    (ver_bundle / "dangling_link.txt").unlink()

    # Blocker #4: oversized text file inside bundle is flagged fail-closed (not silently skipped)
    (ver_bundle / "huge_unscanned.txt").write_text("x" * (16 * 1024 * 1024), encoding="utf-8")
    hyg_errs2 = audit_bundle_hygiene(ver_bundle, max_data_file_mb=1.0)
    assert any("Oversized text file" in e for e in hyg_errs2)
    (ver_bundle / "huge_unscanned.txt").unlink()

    # Blocker #2: unsafe study_id in studies.yaml is rejected before touching out_dir
    bad_led = tmp_path / "bad_sid_ledger"
    bad_led.mkdir()
    _write_synthetic_ledger(bad_led)
    (bad_led / "studies.yaml").write_text(
        yaml.safe_dump({"studies": [{"study_id": "../escape", "path": "sim-01"}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unsafe study_id"):
        build_inspectable_bundle(bad_led, tmp_path / "should_not_exist")


def test_audit_blockers_burnin_fail_metrics_keys_zero_median_and_pivotal_parsing(tmp_path: Path) -> None:
    """Covers Blockers #5, #6, #7: failed burn-in rendering, metrics/parameters R-hat/ESS, 0.0 median, non_pivotal impact, bool wape."""
    from exoskeleton.publish import _format_parameter_health

    # Blocker #5 + #6 + #7 in a single rich synthetic study
    st = tmp_path / "sim-edge"
    (st / "output").mkdir(parents=True)
    (st / "output" / "scenarios.csv").write_text(
        "scenario,metric,point,ci_low,ci_high\narm_a,cost,10,8,12\n",
        encoding="utf-8",
    )
    (st / "v3_run_meta.json").write_text(json.dumps({"verify_ok": True}), encoding="utf-8")
    # Blocker #7: bool holdout_wape must NOT become 1.0
    (st / "v3_verify_report.json").write_text(
        json.dumps({"metrics": {"holdout_wape": True}}),
        encoding="utf-8",
    )
    # Blocker #7: "non_pivotal" / "not pivotal" must NOT be counted as pivotal!
    (st / "cross_model_critique.json").write_text(
        json.dumps(
            {
                "critical_issues": [
                    {"decision_impact": "non_pivotal"},
                    {"decision_impact": "non-pivotal"},
                    {"decision_impact": "not pivotal for ranking"},
                ]
            }
        ),
        encoding="utf-8",
    )
    # Blocker #5 (failed burn-in), #6 (metrics key + missing-only guarded walk), #7 (0.0 posterior median)
    (st / "output" / "calibration.json").write_text(
        json.dumps(
            {
                "burnin_check": {"passed": False, "max_rel_drift": 0.35},
                "convergence_metrics": {"rhat_max": 1.012},  # 'metrics' must NOT be skipped by 'met'
                "nested_diagnostics": {"rhat_max": 1.99, "ess_min": 740.0},  # must NOT pollute already-found rhat_max!
                "priors": {"zero_param": {"ci95": [1.0, 2.0]}},
                "posteriors": {"zero_param": {"median": 0.0}},  # 0.0 is outside [1.0, 2.0] and MUST NOT be dropped!
            }
        ),
        encoding="utf-8",
    )
    res = audit_study_dir(st, study_id="sim-edge")
    ph = res["parameter_health"]
    assert ph["burnin_check_status"] == "failed"
    assert ph["has_burnin_check"] is False
    assert "Burn-in: FAIL" in _format_parameter_health(res)
    assert "Burn-in: ok" not in _format_parameter_health(res)
    assert ph["rhat_max"] == pytest.approx(1.012)
    assert ph["ess_min"] == pytest.approx(740.0)
    assert "zero_param" in ph["prior_posterior_tension_flags"]
    assert res["holdout_wape"] is None
    assert res["open_pivotal_count"] == 0
    assert res["study_admission"] == "admit_scoped"

    # Neutral burnin_years > 0 renders "Burn-in: logged", and pivotal issue blocks silent admit_scoped
    (st / "output" / "calibration.json").write_text(json.dumps({"burnin_years": 50}), encoding="utf-8")
    (st / "cross_model_critique.json").write_text(
        json.dumps({"critical_issues": [{"decision_impact": "pivotal_magnitude"}]}),
        encoding="utf-8",
    )
    res2 = audit_study_dir(st, study_id="sim-edge")
    assert res2["parameter_health"]["burnin_check_status"] == "logged"
    assert res2["parameter_health"]["has_burnin_check"] is True
    assert "Burn-in: logged" in _format_parameter_health(res2)
    assert res2["open_pivotal_count"] == 1
    assert res2["study_admission"] == "pivotal_blocked"
    assert res2["quarantined"] is True

    # Zero/negative equilibrium drift inside a passing burnin_check must stay "passed", NOT "failed"
    (st / "output" / "calibration.json").write_text(
        json.dumps(
            {
                "burnin_check": {
                    "passed": True,
                    "equilibrium_drift": 0.0,
                    "steady_state_diff": -1e-5,
                }
            }
        ),
        encoding="utf-8",
    )
    res3 = audit_study_dir(st, study_id="sim-edge")
    assert res3["parameter_health"]["burnin_check_status"] == "passed"
    assert res3["parameter_health"]["has_burnin_check"] is True
    assert "Burn-in: ok" in _format_parameter_health(res3)
    assert "Burn-in: FAIL" not in _format_parameter_health(res3)

    # Zero duration burnin_years still triggers FAIL
    (st / "output" / "calibration.json").write_text(json.dumps({"burnin_years": 0}), encoding="utf-8")
    res4 = audit_study_dir(st, study_id="sim-edge")
    assert res4["parameter_health"]["burnin_check_status"] == "failed"
    assert res4["parameter_health"]["has_burnin_check"] is False

    # v4.5 burnin_equilibrium schema: `non_stationary_justified: False` with `passed: True` MUST stay "passed"!
    (st / "output" / "calibration.json").write_text(
        json.dumps(
            {
                "burnin_equilibrium": {
                    "burnin_stationarity_max_rel_drift": 0.004,
                    "burnin_dt_matches_prod_dt": True,
                    "non_stationary_justified": False,
                    "passed": True,
                }
            }
        ),
        encoding="utf-8",
    )
    res5 = audit_study_dir(st, study_id="sim-edge")
    assert res5["parameter_health"]["burnin_check_status"] == "passed"
    assert res5["parameter_health"]["has_burnin_check"] is True


def test_bundle_hygiene_allows_holdout_py_and_prose_slash_lists(tmp_path: Path) -> None:
    """Real-world smoke regression: model/holdout.py scorer code and prose 'all/home/work/school' must NOT false-positive."""
    from exoskeleton.bundle import audit_bundle_hygiene, sanitize_local_paths

    bnd = tmp_path / "bundle_smoke"
    (bnd / "studies" / "sim-01" / "model").mkdir(parents=True)
    (bnd / "studies" / "sim-01" / "model" / "holdout.py").write_text(
        "# Pre-specified scorer; contact settings: all/home/work/school/others\n",
        encoding="utf-8",
    )
    assert audit_bundle_hygiene(bnd) == []
    # Real absolute /home/user paths ARE still caught and sanitized
    assert sanitize_local_paths("all/home/work/school and /home/alice/repo") == "all/home/work/school and <user_home>/repo"
    (bnd / "studies" / "sim-01" / "output").mkdir(parents=True)
    (bnd / "studies" / "sim-01" / "output" / "holdout.csv").write_text("x\n1\n", encoding="utf-8")
    errs = audit_bundle_hygiene(bnd)
    assert any("holdout.csv" in e for e in errs)


def test_rhat_ess_skips_prespecified_rules_and_rolling_folds(tmp_path: Path) -> None:
    """_extract_rhat_ess must ignore prespecified gate rules and rolling-origin fold dicts."""
    st = tmp_path / "sim-conv"
    (st / "output").mkdir(parents=True)
    (st / "output" / "scenarios.csv").write_text("scenario,metric,point,ci_low,ci_high\na,m,1,0,2\n", encoding="utf-8")
    (st / "output" / "calibration.json").write_text(
        json.dumps(
            {
                "structural_eligibility": {
                    "rule_prespecified_before_policy_runs": {"min_ess": 1000.0, "max_rhat": 1.05}
                },
                "H1": {
                    "train": {"ess": 1487.0, "rhat_max": 1.005},
                    "folds": {"ro1": {"ess": 333.0, "rhat_max": 1.019}, "fold_2": {"ess": 85.0, "rhat_max": 1.055}},
                },
            }
        ),
        encoding="utf-8",
    )
    res = audit_study_dir(st, study_id="sim-conv")
    ph = res["parameter_health"]
    assert ph["ess_min"] == pytest.approx(1487.0)
    assert ph["rhat_max"] == pytest.approx(1.005)


def test_verify_markdown_references_offline_mocked_online_cache_and_cli(tmp_path: Path) -> None:
    """verify_markdown_references validates offline structure + Crossref/PubMed checks with caching and CLI."""
    good_md = (
        "# Synthesis Readout\n\n"
        "Grid reliability rises under dispatch policy A [1], while storage pricing is bounded in [2].\n\n"
        "## References ([1]–[2])\n\n"
        "1. **Garcia et al. (2024).** Regional microgrid reliability benchmarks. "
        "([DOI](https://doi.org/10.1000/j.grid(24)0001-2)).\n"
        "2. **Chen M, Patel R (2025).** Utility battery storage dispatch cost survey. PMID: 39123456.\n"
    )

    fetches: list[str] = []

    def mock_fetch(url: str) -> dict[str, Any] | None:
        fetches.append(url)
        if "api.crossref.org" in url and "10.1000%2Fj.grid%2824%290001-2" in url:
            return {
                "message": {
                    "author": [{"family": "García"}, {"family": "Kim"}],
                    "title": ["Regional microgrid reliability benchmarks across districts"],
                }
            }
        if "esummary.fcgi" in url and "39123456" in url:
            return {
                "result": {
                    "uids": ["39123456"],
                    "39123456": {
                        "uid": "39123456",
                        "sortfirstauthor": "Chen M",
                        "authors": [{"name": "Chen M"}, {"name": "Patel R"}],
                        "title": "Utility battery storage dispatch cost survey.",
                    },
                }
            }
        if "api.crossref.org" in url and "10.1000%2Fwrong-author" in url:
            return {
                "message": {
                    "author": [{"family": "Smith"}, {"family": "Adams"}],
                    "title": ["Battery degradation cycle model"],
                }
            }
        if "esummary.fcgi" in url and "99999999" in url:
            return {"result": {"99999999": {"error": "cannot get document summary"}}}
        if "esummary.fcgi" in url and "88888888" in url:
            return {
                "result": {
                    "uids": ["88888888"],
                    "88888888": {
                        "uid": "88888888",
                        "sortfirstauthor": "Ziegler K",
                        "authors": [{"name": "Ziegler K"}],
                        "title": "Deep ocean hydrothermal mineral deposits.",
                    },
                }
            }
        return None

    cache_file = tmp_path / "refs_cache.json"
    res_good = verify_markdown_references(good_md, online=True, cache_path=cache_file, fetch_json=mock_fetch)
    assert res_good["ok"] is True
    assert res_good["n_refs"] == 2
    assert res_good["checked_dois"] == 1
    assert res_good["checked_pmids"] == 1
    assert res_good["errors"] == []
    assert res_good["warnings"] == []
    assert len(fetches) == 2
    assert cache_file.is_file()

    # Second run with same cache performs zero new fetches
    fetches.clear()
    res_cached = verify_markdown_references(good_md, online=True, cache_path=cache_file, fetch_json=mock_fetch)
    assert res_cached["ok"] is True
    assert fetches == []

    # Defective document triggers offline & online errors
    bad_md = (
        "# Synthesis Readout\n\n"
        "Body cites [1] and dangling [9].\n\n"
        "## References ([1]–[5])\n\n"
        "1. **Jones et al. (2024).** Battery degradation cycle model. doi:10.1000/wrong-author.\n"
        "3. **Lee et al. (2024).** Missing DOI paper. https://doi.org/10.1000/does-not-exist.\n"
        "4. **Patel et al. (2024).** Off-by-one PMID solar tariff study. PMID 88888888.\n"
        "4. **Kim et al. (2023).** Invalid PMID study. PMID: 99999999.\n"
    )
    res_bad = verify_markdown_references(bad_md, online=True, fetch_json=mock_fetch)
    assert res_bad["ok"] is False
    err_codes = {e["code"] for e in res_bad["errors"]}
    warn_codes = {w["code"] for w in res_bad["warnings"]}
    assert "duplicate_ref_number" in err_codes
    assert "missing_ref_number" in err_codes
    assert "heading_range_mismatch" in err_codes
    assert "dangling_citation" in err_codes
    assert "doi_author_mismatch" in err_codes
    assert "doi_not_found" in err_codes
    assert "pmid_mismatch" in err_codes
    assert "pmid_not_found" in err_codes
    assert "unused_reference" in warn_codes

    # Offline mode skips network calls and CLI exit code reflects ok/fail
    good_path = tmp_path / "good_brief.md"
    bad_path = tmp_path / "bad_brief.md"
    good_path.write_text(good_md, encoding="utf-8")
    bad_path.write_text(bad_md, encoding="utf-8")
    assert cli_main(["verify-refs", str(good_path), "--offline", "--json"]) == 0
    assert cli_main(["verify-refs", str(bad_path), "--offline"]) == 1


def test_compile_ir_blocks_and_publish_release_integration(tmp_path: Path) -> None:
    """compile_ir_blocks preserves marker-free text byte-identically and compiles all 3 blocks inside publish_release."""
    ledger_dir = tmp_path / "ir_ledger"
    ledger_dir.mkdir()
    _write_synthetic_ledger(ledger_dir)

    # Add a retracted claim (must be excluded from claims_table) and a human open critique
    claims_doc = yaml.safe_load((ledger_dir / "claims.yaml").read_text(encoding="utf-8"))
    claims_doc["claims"][0].update({"theme": "Core Portfolio", "origin_tag": "new_primary_data"})
    claims_doc["claims"].append(
        {
            "claim_id": "R1",
            "claim": "Retracted early hypothesis.",
            "tier": "retracted",
            "superseded_by": "C1",
        }
    )
    (ledger_dir / "claims.yaml").write_text(yaml.safe_dump(claims_doc), encoding="utf-8")
    crits_doc = yaml.safe_load((ledger_dir / "critiques.yaml").read_text(encoding="utf-8"))
    crits_doc["critiques"].append(
        {
            "critique_id": "CR-H1",
            "author": "Dr. A. Reviewer",
            "author_type": "human",
            "severity": "non_pivotal",
            "status": "open",
            "targets": ["C2"],
            "summary": "Check seasonal demand assumption.",
        }
    )
    (ledger_dir / "critiques.yaml").write_text(yaml.safe_dump(crits_doc), encoding="utf-8")

    ledger = load_ledger(ledger_dir)
    studies_audit = {
        "sim-01": {
            "wave": "w1",
            "study_admission": "admit_scoped",
            "verify_ok": True,
            "posterior_ess": 1240.0,
            "posterior_rhat": 1.004,
            "holdout_wape": 0.082,
            "holdout_looks": 1,
            "open_pivotal_count": 0,
            "scenarios": {"clean": True},
            "parameter_health": {
                "calibration_exists": True,
                "has_burnin_check": True,
                "burnin_check_status": "passed",
                "prior_posterior_tension_flags": [],
                "fixed_params_declared": 4,
                "rhat_max": 1.004,
                "ess_min": 1240.0,
            },
        }
    }

    # Marker-free Markdown is returned byte-identical
    plain = "# Plain Brief\n\nNo IR markers here — keep exact bytes.\n"
    assert compile_ir_blocks(plain, ledger, studies_audit) == plain

    # Free-form brief with all 3 IR blocks published + DOCX compiled
    ir_brief = tmp_path / "ir_brief.md"
    ir_brief.write_text(
        "# Free-Form Synthesis Brief\n\n"
        "Opening prose stays completely untouched.\n\n"
        "## Appendix A. Active Claims\n\n"
        "<!-- EXO:BEGIN claims_table -->\n"
        "stale placeholder\n"
        "<!-- EXO:END claims_table -->\n\n"
        "## Appendix B. Open Critiques\n\n"
        "<!-- EXO:BEGIN critiques_summary -->\n"
        "<!-- EXO:END critiques_summary -->\n\n"
        "## Appendix C. Study Scorecard\n\n"
        "<!-- EXO:BEGIN studies_table -->\n"
        "<!-- EXO:END studies_table -->\n\n"
        "Closing prose stays completely untouched.\n",
        encoding="utf-8",
    )
    aud_path = tmp_path / "studies_audit.json"
    aud_path.write_text(json.dumps(studies_audit), encoding="utf-8")

    out_dir = tmp_path / "ir_release"
    summary = publish_release(
        ledger_dir,
        out_dir,
        brief_md_path=ir_brief,
        studies_audit_path=aud_path,
        brief_stem="IR_BRIEF",
        build_docx=True,
    )
    compiled = Path(summary["brief_md"]).read_text(encoding="utf-8")
    assert "Opening prose stays completely untouched." in compiled
    assert "Closing prose stays completely untouched." in compiled
    assert "stale placeholder" not in compiled
    # claims_table: active C1/C2 present, retracted R1 absent
    assert "| `C1` |" in compiled and "[C1.md](evidence_packets/C1.md)" in compiled
    assert "| `R1` |" not in compiled
    # critiques_summary: provenance line + [Human] CR-H1 open critique
    assert "1 human critique, 1 AI-agent critique" in compiled
    assert "[Human] CR-H1 (open)" in compiled
    # studies_table: canonical convergence, WAPE, and Parameter & Physics Health
    assert "| `sim-01` (w1) | admit_scoped | Pass / Clean | 1240 / 1.004 | 8.2% (1) | 0 | Burn-in: ok · Tension: 0 · Fixed: 4 |" in compiled
    # Idempotence check
    assert compile_ir_blocks(compiled, ledger, studies_audit) == compiled
    # DOCX strips HTML comment markers cleanly
    with zipfile.ZipFile(summary["docx"]) as dz:
        xml = dz.read("word/document.xml").decode("utf-8")
    assert "EXO:BEGIN" not in xml and "EXO:END" not in xml
    assert "1240 / 1.004" in xml


def test_check_numeric_invariance_prose_rewrite_vs_drops_and_additions() -> None:
    """check_numeric_invariance passes pure prose rewrites and catches dropped/altered numbers or citations."""
    before = (
        "Option A requires $125M/yr net budget (saving $68.1M) and yields an 18% reduction "
        "at $1,200 per unit (2.4x baseline) [1, 2] [S1]. Repeat anchor [1].\n"
    )
    # Pure prose copy-edit: unicode multiplier, comma normalization, tighter phrasing, deduplicated [1]
    polished = (
        "Under Option A, net annual spend is $125M per year after $68.1M in offsets, "
        "delivering an 18% reduction at $1200/unit — 2.4× the baseline [1, 2] [S1].\n"
    )
    ok_res = check_numeric_invariance(before, polished)
    assert ok_res == {
        "ok": True,
        "missing_numbers": [],
        "added_numbers": [],
        "missing_citations": [],
        "added_citations": [],
    }

    # Accidental drops & hallucinations during rewrite
    mutated = (
        "Option A requires $130M/yr net budget and yields an 18% reduction "
        "at $1,200 per unit (2.4x baseline) [1] [S2].\n"
    )
    bad_res = check_numeric_invariance(before, mutated)
    assert bad_res["ok"] is False
    assert "$125M" in bad_res["missing_numbers"] and "$68.1M" in bad_res["missing_numbers"]
    assert "$130M" in bad_res["added_numbers"]
    assert "[2]" in bad_res["missing_citations"] and "[S1]" in bad_res["missing_citations"]
    assert "[S2]" in bad_res["added_citations"]


def test_verify_refs_edge_cases_no_cache_poisoning_subgroups_intervals_and_backtick_pmids(tmp_path: Path) -> None:
    """Covers review fixes: no negative cache poisoning, subgrouped headings, scientific intervals, backtick PMIDs, italic DOIs."""
    md = (
        "# Synthetic Report\n\n"
        "Effect size was 0.61 (95% CrI [12–48]; 95% CI [10, 20]; gain [10–20]%) and `arr[99]` is code (`[1]`, `[2]`).\n\n"
        "## References\n\n"
        "### Group A ([1]–[1])\n"
        "1. **Alpha A, Beta B.** Synthetic cohort trial. *J Syn* 2024. *10.1000/alpha.1* · PMID `12345678`.\n\n"
        "### Group B ([2]–[2])\n"
        "2. **Gamma G.** Synthetic economic model. *J Econ* 2025. DOI: 10.1000/gamma.2.\n"
    )
    cache_p = tmp_path / "refs_cache.json"

    # First call fails transiently (returns None) -> MUST NOT poison cache!
    res_fail = verify_markdown_references(md, online=True, cache_path=cache_p, fetch_json=lambda _u: None)
    assert res_fail["checked_dois"] == 2
    assert res_fail["checked_pmids"] == 1  # backticked PMID `12345678` extracted!
    # Zero false dangling_citation or heading_range_mismatch!
    assert not any(e["code"] in ("dangling_citation", "heading_range_mismatch") for e in res_fail["errors"])
    if cache_p.exists():
        assert json.loads(cache_p.read_text(encoding="utf-8")) == {}

    # Second call succeeds using same cache_p -> must hit fetcher and pass 100%!
    def _ok_fetch(url: str) -> dict[str, Any] | None:
        if "alpha.1" in url:
            return {"message": {"author": [{"family": "Alpha"}], "title": ["Synthetic cohort trial"]}}
        if "gamma.2" in url:
            return {"message": {"author": [{"family": "Gamma"}], "title": ["Synthetic economic model"]}}
        if "12345678" in url:
            return {"result": {"12345678": {"sortfirstauthor": "Alpha A", "title": "Synthetic cohort trial"}}}
        return None

    res_ok = verify_markdown_references(md, online=True, cache_path=cache_p, fetch_json=_ok_fetch)
    assert res_ok["ok"] is True
    assert res_ok["errors"] == []
    assert res_ok["checked_dois"] == 2 and res_ok["checked_pmids"] == 1
    assert len(json.loads(cache_p.read_text(encoding="utf-8"))) == 3


def test_retraction_watch_and_explicit_skipped_checks(tmp_path: Path) -> None:
    """Retraction Watch flags retractions & expressions of concern, honors reinstatements, and reports skipped checks."""
    from exoskeleton.refs import load_retraction_watch_csv

    rw_csv = (
        "\ufeffOriginalPaperDOI,RetractionNature,Reason,RetractionDate,Title\n"
        "10.1000/bad.retracted,Retraction,+Falsification/Fabrication of Data,2024-03-15T00:00:00Z,Bad Paper\n"
        "10.1000/bad.retracted,Correction,+Typo,2024-09-01T00:00:00Z,Bad Paper\n"
        "10.1000/bad.retracted,Expression of Concern,+Audit,2024-03-15T00:00:00Z,Bad Paper\n"
        "10.1000/eoc.notice,Expression of Concern,+Concerns/Issues About Data,06/01/2025,EOC Paper\n"
        "10.1000/reinstated.1,Retraction,+Publisher Error,02/10/2023,Reinstated Paper\n"
        "10.1000/reinstated.1,Reinstatement,+Error by Journal/Publisher,11/20/2024,Reinstated Paper\n"
    )
    rw_db = load_retraction_watch_csv(rw_csv)
    # Later Correction & same-date EOC must NOT clear or downgrade Retraction!
    assert rw_db["10.1000/bad.retracted"]["nature"] == "Retraction"
    assert rw_db["10.1000/reinstated.1"]["nature"] == "Reinstatement"

    # Corrupt/HTML cache without OriginalPaperDOI column must raise ValueError (never silently pass)
    with pytest.raises(ValueError):
        load_retraction_watch_csv("<html><body>503 Service Unavailable</body></html>")

    md = (
        "# Brief\n\n"
        "See [1], [2], [3], [4].\n\n"
        "## References\n"
        "1. **Alpha A.** Bad paper. DOI: 10.1000/bad.retracted.\n"
        "2. **Beta B.** EOC paper. DOI: 10.1000/eoc.notice.\n"
        "3. **Gamma G.** Reinstated paper. DOI: 10.1000/reinstated.1.\n"
        "4. **Delta D.** Clean paper. DOI: 10.1000/clean.ok.\n"
    )
    res = verify_markdown_references(
        md,
        online=False,
        check_retractions=True,
        retraction_watch_db=rw_db,
    )
    assert res["ok"] is False
    assert res["checked_retractions"] == 4
    err_codes = [(e["ref_index"], e["code"]) for e in res["errors"]]
    warn_codes = [(w["ref_index"], w["code"]) for w in res["warnings"]]
    assert (1, "doi_retracted") in err_codes
    assert (2, "doi_expression_of_concern") in warn_codes
    # Reinstated [3] and clean [4] produce zero retraction errors/warnings
    assert all(idx not in (3, 4) for idx, _ in err_codes)
    assert all(idx not in (3, 4) for idx, _ in warn_codes)
    # Offline mode MUST explicitly report skipped online check (zero silent pass)
    assert any(s["check"] == "online_doi_pmid_verification" for s in res["skipped_checks"])
    assert res["unverified_dois"] == 4

    # Unavailable Retraction Watch cache emits explicit skipped_check + warning
    res_unavail = verify_markdown_references(
        md,
        online=False,
        check_retractions=True,
        retraction_watch_cache=tmp_path / "missing_rw.csv",
    )
    assert any(s["check"] == "retraction_watch" for s in res_unavail["skipped_checks"])
    assert any(w["code"] == "retraction_watch_unavailable" for w in res_unavail["warnings"])


def test_audit_skipped_checks_and_frozen_sha256_manifests(tmp_path: Path) -> None:
    """audit_study_dir surfaces missing artifacts in skipped_checks; snapshots & bundles detect 1-byte SHA-256 drift."""
    from exoskeleton.bundle import verify_bundle_manifest
    from exoskeleton.ledger import compute_ledger_hashes

    # Minimal study missing calibration.json and model/engine.py -> explicit skipped_checks
    sdir = tmp_path / "sim-partial"
    (sdir / "output").mkdir(parents=True)
    (sdir / "output" / "scenarios.csv").write_text("scenario,metric,point,ci_low,ci_high\nbase,cost,10,8,12\n", encoding="utf-8")
    aud = audit_study_dir(sdir, study_id="sim-partial")
    skipped_names = {s["check"] for s in aud["skipped_checks"]}
    assert "calibration_convergence" in skipped_names
    assert "engine_burnin_scan" in skipped_names
    assert "scenarios_csv_integrity" not in skipped_names

    # Build a clean synthetic bundle and verify frozen SHA-256 MANIFEST integrity
    ledger_dir = tmp_path / "ledger"
    ledger_dir.mkdir()
    _write_synthetic_ledger(ledger_dir)
    # Wire studies.yaml to our synthetic study
    (ledger_dir / "studies.yaml").write_text(
        yaml.safe_dump({"studies": [{"study_id": "sim-partial", "path": str(sdir), "wave": "w1", "status": "active"}]}),
        encoding="utf-8",
    )
    lh = compute_ledger_hashes(ledger_dir)
    assert len(lh["files"]) >= 5 and len(lh["ledger_sha256"]) == 64

    snap = export_snapshot(load_ledger(ledger_dir), studies_audit={"sim-partial": aud}, ledger_dir=ledger_dir)
    assert snap["integrity"]["ledger_sha256"] == lh["ledger_sha256"]
    assert len(snap["integrity"]["snapshot_sha256"]) == 64

    bundle_dir = tmp_path / "bundle_out"
    res = build_inspectable_bundle(ledger_dir, bundle_dir, zip_output=False)
    assert res["ok"] is True and len(res["bundle_sha256"]) == 64

    # Fresh bundle passes 100%
    v_ok = verify_bundle_manifest(bundle_dir)
    assert v_ok["ok"] is True and v_ok["checked_files"] > 0 and v_ok["bundle_sha256_ok"] is True
    assert cli_main(["verify-bundle", str(bundle_dir)]) == 0

    # 1-byte mutation triggers immediate SHA-256 drift failure
    target_file = bundle_dir / "REPRODUCE.md"
    orig_bytes = target_file.read_bytes()
    target_file.write_bytes(orig_bytes + b" ")
    v_mod = verify_bundle_manifest(bundle_dir)
    assert v_mod["ok"] is False
    assert "REPRODUCE.md" in v_mod["modified_files"]
    assert cli_main(["verify-bundle", str(bundle_dir)]) == 1
    target_file.write_bytes(orig_bytes)

    # Extra untracked file triggers failure
    extra = bundle_dir / "sneaky_extra.txt"
    extra.write_text("drift\n", encoding="utf-8")
    v_extra = verify_bundle_manifest(bundle_dir)
    assert v_extra["ok"] is False and "sneaky_extra.txt" in v_extra["extra_files"]
    extra.unlink()

    # Injected symlink triggers fail-closed rejection (never silently skipped!)
    outside = tmp_path / "outside_secret.txt"
    outside.write_text("do not read\n", encoding="utf-8")
    sym = bundle_dir / "sneaky_link.txt"
    sym.symlink_to(outside)
    v_sym = verify_bundle_manifest(bundle_dir)
    assert v_sym["ok"] is False and any("symlink" in e.lower() for e in v_sym["errors"])
    sym.unlink()

    # Deleted file triggers failure
    target_file.unlink()
    v_miss = verify_bundle_manifest(bundle_dir)
    assert v_miss["ok"] is False and "REPRODUCE.md" in v_miss["missing_files"]


def test_nato_blinding_concerns_matrix_and_eval_harness_scoring() -> None:
    """NATO blinding strips model names, concerns matrix merges consensus vs unique catches, eval harness scores recall/FPR."""
    from exoskeleton.evals import get_builtin_eval_cases, run_lens_eval_suite
    from exoskeleton.review import (
        CriticResult,
        blind_review_panel,
        build_concerns_matrix,
        build_meta_review_prompt,
        format_concerns_matrix_markdown,
    )

    sp1 = CriticSpec(name="claude-auditor", provider="anthropic", model="claude-opus-4-6", role="physics_say_do")
    sp2 = CriticSpec(name="codex-auditor", provider="openai", model="gpt-5.4", role="cross_study_logic")
    r1 = CriticResult(
        critic=sp1,
        ok=True,
        raw_text="",
        findings=[
            {
                "critique_id": "CR-1",
                "severity": "pivotal",
                "targets": ["S2"],
                "summary": "S2 divides annual cost by daily water savings without multiplying by 365.",
                "evidence_basis": "summary.json uses m3_per_ha_per_day.",
            },
            {
                "critique_id": "CR-2",
                "severity": "non_pivotal",
                "targets": ["S1"],
                "summary": "S1 omits baseline soil moisture sensitivity check.",
                "evidence_basis": "calibration.json",
            },
        ],
    )
    r2 = CriticResult(
        critic=sp2,
        ok=True,
        raw_text="",
        findings=[
            {
                "critique_id": "CR-3",
                "severity": "pivotal",
                "targets": ["S2"],
                "summary": "S2 divides annual cost by daily water savings missing the 365x unit conversion.",
                "evidence_basis": "m3_per_ha_per_day vs annual cost.",
            }
        ],
    )

    blinded, alias_map = blind_review_panel([r1, r2])
    assert [b["reviewer"] for b in blinded] == ["alfa", "bravo"]
    assert alias_map["alfa"]["provider"] == "anthropic" and alias_map["bravo"]["provider"] == "openai"

    prompt_blind, _ = build_meta_review_prompt([r1, r2], blind=True)
    assert "claude-opus-4-6" not in prompt_blind and "gpt-5.4" not in prompt_blind
    assert '"alfa"' in prompt_blind and '"bravo"' in prompt_blind

    mat = build_concerns_matrix([r1, r2], use_aliases=True)
    # The two S2 365x findings should cluster into one consensus row (n_flagged=2), plus S1 unique row (n_flagged=1)
    assert len(mat["concerns"]) == 2
    assert mat["concerns"][0]["n_flagged"] == 2 and mat["concerns"][0]["severity"] == "pivotal"
    assert mat["concerns"][1]["n_flagged"] == 1
    md_tbl = format_concerns_matrix_markdown(mat)
    assert "| alfa | bravo |" in md_tbl and "✓" in md_tbl

    digest = format_review_digest([r1, r2], include_concerns_matrix=True)
    assert "## Cross-Reviewer Concerns Matrix" in digest

    # Failed critic renders ERR (never indistinguishable '—'), and same-reviewer findings never collapse
    sp_err = CriticSpec(name="gemini-err", provider="gemini", role="claim_skeptic")
    r_err = CriticResult(critic=sp_err, ok=False, raw_text="", findings=[], error="timeout")
    mat_err = build_concerns_matrix([r1, r_err])
    assert "| ERR |" in format_concerns_matrix_markdown(mat_err) or "ERR |" in format_concerns_matrix_markdown(mat_err)

    # A/B parity: blind=True and blind=False both include gaps_and_questions
    prompt_unblind, _ = build_meta_review_prompt([r1, r2], blind=False)
    assert "gaps_and_questions" in prompt_blind and "gaps_and_questions" in prompt_unblind

    # Deterministic offline test of builtin 10-case injected-bug + clean-control eval harness
    cases = get_builtin_eval_cases()
    assert len(cases) == 10
    assert sum(1 for c in cases if c.is_clean_control) == 3
    assert sum(1 for c in cases if not c.is_clean_control) == 7

    seen_prompts: list[str] = []

    def _mock_runner(spec: CriticSpec, prompt: str) -> str:
        seen_prompts.append(prompt)
        # Catch only the first case's scripted bug; stay clean on clean controls
        if "bug_unbilled_pool" in spec.name:
            return (
                '```json\n{"overall_reflection": "Found mismatch.", "findings": ['
                '{"severity": "pivotal", "targets": ["S1"], '
                '"summary": "Applies benefit to all 1,200 feeders while billing only 300 metered feeders (4x mismatch).", '
                '"evidence_basis": "reproduce.py", "suggested_fix": "Align denominators."}'
                '], "gaps_and_questions": []}\n```'
            )
        return '```json\n{"overall_reflection": "Looks clean.", "findings": [], "gaps_and_questions": []}\n```'

    summary = run_lens_eval_suite(cases=cases, runner=_mock_runner, max_workers=2)
    assert summary["n_cases"] == 10 and summary["n_ok"] == 10
    assert summary["caught_bugs"] == 1
    assert summary["clean_ok_controls"] == 3 and summary["clean_pivotal_fpr"] == 0.0
    assert summary["unscripted_bugs"] == 2
    # Live prompt MUST request fenced JSON schema (structured_json=True)
    assert all("```json" in p and '"findings"' in p for p in seen_prompts)

    # Crashing clean controls must NOT report a fake 0.0 FPR!
    def _broken_runner(_spec: CriticSpec, _prompt: str) -> str:
        return "not json prose"

    bad_sum = run_lens_eval_suite(cases=[c for c in cases if c.is_clean_control], runner=_broken_runner, max_workers=1)
    assert bad_sum["clean_ok_controls"] == 0
    assert bad_sum["clean_pivotal_fpr"] is None and bad_sum["clean_any_fpr"] is None


def test_question_hierarchy_outline_orphans_cycles_quarantine_and_cold_reader(tmp_path: Path) -> None:
    """questions.py enforces topological order, blocks quarantined/settled inflation, catches orphans, and compiles outline."""
    from exoskeleton.questions import compile_argument_outline, load_questions, validate_questions

    ledger_dir = tmp_path / "q_ledger"
    ledger_dir.mkdir()
    _write_synthetic_ledger(ledger_dir)
    ledger = load_ledger(ledger_dir)
    studies_audit = {
        "sim-01": {"study_admission": "admit_scoped", "verify_ok": True},
        "sim-blocked": {"study_admission": "pivotal_blocked", "verify_ok": True},
    }
    # Add a quarantined study to studies.yaml so we can test quarantine enforcement
    st_doc = yaml.safe_load((ledger_dir / "studies.yaml").read_text(encoding="utf-8"))
    st_doc["studies"].append({"study_id": "sim-blocked", "path": "/tmp/sim-blocked", "status": "active"})
    (ledger_dir / "studies.yaml").write_text(yaml.safe_dump(st_doc), encoding="utf-8")
    ledger = load_ledger(ledger_dir)

    # 1. Clean DAG declared out of order (Q2 listed before Q1, Q2 depends_on Q1) -> sorted Q1 -> Q2!
    q_path = ledger_dir / "questions.yaml"
    q_path.write_text(
        yaml.safe_dump(
            {
                "title": "Synthetic Energy Synthesis Blueprint",
                "questions": [
                    {
                        "question_id": "Q2",
                        "depends_on": ["Q1"],
                        "question": "Which storage dispatch strategy fits inside Q1's annual budget cap?",
                        "why_it_matters": "Determines grid procurement order.",
                        "known_before": "Pilot metered feeders showed 30% peak shaving.",
                        "approach": "Compare centralized vs. distributed dispatch under shared annual cash cap.",
                        "evidence_strong": ["C2"],
                        "evidence_weak_or_quarantined": ["sim-blocked"],
                        "answer_status": "directional",
                        "answer_summary": "Distributed dispatch leads under tight caps.",
                        "still_unknown": "Field inverter failure rates.",
                    },
                    {
                        "question_id": "Q1",
                        "question": "Can retiring legacy peaking plants self-finance grid storage?",
                        "why_it_matters": "Sets the real incremental budget ceiling.",
                        "known_before": "Legacy O&M costs were widely assumed cashable.",
                        "approach": "Separate spendable fuel cash from fixed labor overhead.",
                        "evidence_strong": ["C1", "F1"],
                        "answer_status": "settled",
                        "answer_summary": "No — dedicated incremental capital is required.",
                        "still_unknown": "None on baseline accounting.",
                        "unlocks": ["Q2"],
                    },
                ],
                "supplement_ids": ["F2"],
            }
        ),
        encoding="utf-8",
    )
    qdoc = load_questions(q_path)
    val = validate_questions(qdoc, ledger, studies_audit=studies_audit)
    assert val["ok"] is True
    assert val["presentation_order"] == ["Q1", "Q2"]
    assert val["orphan_claims"] == [] and val["orphan_facts"] == []
    outline = compile_argument_outline(qdoc, ledger, studies_audit=studies_audit, validation=val)
    assert "## 1. Q1:" in outline and "## 2. Q2:" in outline
    assert outline.index("## 1. Q1:") < outline.index("## 2. Q2:")
    assert "sim-blocked" in outline and "QUARANTINED" in outline

    out_md = tmp_path / "ARGUMENT_OUTLINE.md"
    assert cli_main(["outline", str(ledger_dir), str(q_path), "-o", str(out_md), "--strict-orphans"]) == 0
    assert out_md.is_file()

    # 2. Cycle + quarantined study placed in evidence_strong + orphan fact MUST fail validation
    q_bad = ledger_dir / "questions_bad.yaml"
    q_bad.write_text(
        yaml.safe_dump(
            {
                "questions": [
                    {
                        "question_id": "QA",
                        "depends_on": ["QB"],
                        "question": "Question A",
                        "evidence_strong": ["sim-blocked"],
                        "answer_status": "settled",
                    },
                    {
                        "question_id": "QB",
                        "depends_on": ["QA"],
                        "question": "Question B",
                        "evidence_strong": [],
                        "answer_status": "settled",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    val_bad = validate_questions(load_questions(q_bad), ledger, studies_audit=studies_audit)
    assert val_bad["ok"] is False
    assert any("cycle" in e.lower() for e in val_bad["errors"])
    assert any("sim-blocked" in e for e in val_bad["errors"])
    assert any("no evidence_strong" in e for e in val_bad["errors"])
    assert "F1" in val_bad["orphan_facts"] and "C1" in val_bad["orphan_claims"]

    # 3. cold_reader lens builds clean zero-context prompt
    assert "cold_reader" in PRIMED_REVIEW_LENSES
    cr_prompt = build_primed_review_prompt("cold_reader", draft_text="# Main Paper\n\nBody text.\n")
    assert "Blind Cold-Reader Scientific Editor" in cr_prompt
    assert "Technical Supplement" in cr_prompt


def test_docx_nested_brackets_and_inline_code_inside_italics(tmp_path: Path) -> None:
    """Regression test: image captions with `[S20]` embed cleanly, and `*... `model/*.py` ...*` / `**bold *ital***` never leak `*` or `` ` ``."""
    import base64
    from docx import Document
    from exoskeleton.publish import compile_docx

    # Tiny valid 1x1 PNG
    png_bytes = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
    )
    fig_dir = tmp_path / "figures"
    fig_dir.mkdir()
    (fig_dir / "fig_test.png").write_bytes(png_bytes)

    md_path = tmp_path / "brief.md"
    md_path.write_text(
        "\n".join(
            [
                "# Synthetic Brief",
                "",
                "Intro with **bold and *nested italic* text** plus *italic note with `2*` and `model/*.py` inside*.",
                "",
                "![Figure 1. Caption containing nested brackets `[S20]` and [1] cleanly.](figures/fig_test.png)",
                "",
                "**Table 1.1. Summary Comparison**",
                "",
                "| Col A | Col B |",
                "| --- | --- |",
                "| Row 1 | Value with `x*y` |",
                "",
            ]
        ),
        encoding="utf-8",
    )
    docx_path = tmp_path / "brief.docx"
    compile_docx(md_path, docx_path)

    doc = Document(str(docx_path))
    full_text = "\n".join(p.text for p in doc.paragraphs)
    assert "![Figure 1." not in full_text, "Image with nested brackets failed to embed!"
    assert len(doc.inline_shapes) == 1, f"Expected 1 embedded figure, got {len(doc.inline_shapes)}"
    assert "model/*.py" in full_text
    assert "2*" in full_text
    assert "`" not in full_text
    assert "bold and nested italic text" in full_text
    # Ensure table caption paragraph kept with next table
    tbl_cap_paras = [p for p in doc.paragraphs if "Table 1.1." in p.text]
    assert tbl_cap_paras and tbl_cap_paras[0].paragraph_format.keep_with_next is True


def test_audit_document_structure_catches_duplicates_and_dangling_refs(tmp_path: Path) -> None:
    """Deterministic structural audit flags duplicate headings, non-sequential figures, missing images, and dangling refs."""
    from exoskeleton.audit import audit_document_structure

    bad_md = "\n".join(
        [
            "# Title",
            "## Chapter 1. First",
            "See Chapter 9, Appendix Z, and Table 1.1.",
            "![Figure 2. Out of order](figures/missing.png)",
            "## Appendix A. First App",
            "## Appendix A. First App",
        ]
    )
    warns = audit_document_structure(bad_md, base_dir=tmp_path)
    kinds = {w["kind"] for w in warns}
    assert "duplicate_heading" in kinds
    assert "nonsequential_figures" in kinds
    assert "missing_image_file" in kinds
    assert "dangling_chapter_ref" in kinds
    assert "dangling_appendix_ref" in kinds
    assert "missing_table_caption" in kinds

    good_md = "\n".join(
        [
            "# Title",
            "## Chapter 1. First",
            "### Results",
            "See Chapter 1, Chapter 2, Appendix A, and Table 1.1.",
            "**Table 1.1. Clean Table**",
            "| A | B |",
            "| - | - |",
            "| 1 | 2 |",
            "![Figure 1. Clean](figures/ok.png)",
            "## Chapter 2. Second",
            "### Results",
            "Repeated H3 scaffold across distinct chapters is valid.",
            "## Appendix A. First App",
        ]
    )
    (tmp_path / "figures").mkdir()
    (tmp_path / "figures/ok.png").write_bytes(b"png")
    assert audit_document_structure(good_md, base_dir=tmp_path) == []

    # Duplicated H3 inside the SAME chapter MUST still trigger duplicate_heading
    dup_h3 = good_md + "\n### Same-Chapter Sub\n### Same-Chapter Sub\n"
    dup_warns = audit_document_structure(dup_h3, base_dir=tmp_path)
    assert len(dup_warns) == 1 and dup_warns[0]["kind"] == "duplicate_heading"


def test_multi_llm_code_review_regressions_docx_audit_invariance_and_questions(tmp_path: Path) -> None:
    """Regressions from cross-family code review: nested `***`, `<br>` in code, signed invariance, fenced audit, indirect quarantine."""
    import base64
    from docx import Document
    from exoskeleton.audit import audit_document_structure, check_numeric_invariance
    from exoskeleton.publish import compile_docx
    from exoskeleton.questions import load_questions, validate_questions

    # 1. DOCX inline parser: adjacent `**bold *ital***`, `*ital **bold***`, `<br>` inside backticks, header `x*y`
    png_bytes = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
    )
    (tmp_path / "figures").mkdir()
    (tmp_path / "figures/a.png").write_bytes(png_bytes)
    (tmp_path / "figures/b.png").write_bytes(png_bytes)

    md_p = tmp_path / "nested.md"
    md_p.write_text(
        "\n".join(
            [
                "# Nested Test",
                "",
                "Case A: **bold *ital*** and Case B: *ital **bold*** and literal `<br>` tag.",
                "",
                "| Metric `x*y` | Value |",
                "| --- | --- |",
                "| R1 | 10 |",
                "",
                "Not a table caption:",
                "| lonely pipe line without separator",
                "",
            ]
        ),
        encoding="utf-8",
    )
    out_docx = tmp_path / "nested.docx"
    compile_docx(md_p, out_docx)
    doc = Document(str(out_docx))
    p_nested = [p for p in doc.paragraphs if "Case A:" in p.text][0]
    assert "*" not in p_nested.text and "`" not in p_nested.text
    assert "<br>" in p_nested.text
    # Verify actual XML run formatting: `ital` inside Case A and `bold` inside Case B are BOTH bold+italic!
    bi_runs = [r.text for r in p_nested.runs if r.bold and r.italic]
    assert "ital" in bi_runs and "bold" in bi_runs
    # Header cell preserves `x*y` cleanly instead of stripping `*`
    assert "x*y" in doc.tables[0].rows[0].cells[0].text
    # Lonely pipe line must NOT set keep_with_next on preceding paragraph
    p_not_tbl = [p for p in doc.paragraphs if "Not a table caption" in p.text][0]
    assert p_not_tbl.paragraph_format.keep_with_next is not True

    # 2. Signed numeric invariance, scientific notation, word scales, [S1, 2], and allow_additions=True
    assert check_numeric_invariance("Drop -12% today", "Rise +12% today")["ok"] is False
    assert check_numeric_invariance("Rate 1e-3% baseline", "Rate 2e-3% baseline")["ok"] is False
    assert check_numeric_invariance("Cost $1.2 million", "Cost $1.2 billion")["ok"] is False
    assert check_numeric_invariance("See [S1, 2].", "See [S1].")["ok"] is False
    assert check_numeric_invariance("Cost $10M", "Cost $10M and $5M", allow_additions=True)["ok"] is True
    assert check_numeric_invariance("Cost $10M", "Cost $5M", allow_additions=True)["ok"] is False

    # 3. Structural audit: skips code fences, rejects multi-image lines, catches escaping paths & inline dangling tables
    fenced_md = "\n".join(
        [
            "# Clean Title",
            "## Chapter 1. Real",
            "```markdown",
            "## Chapter 1. Real",
            "![Figure 9. Example](figures/does_not_exist.png)",
            "See Chapter 99.",
            "```",
            "![Figure 1](figures/a.png) ![Figure 2](figures/b.png)",
            "![Figure 2](../outside.png)",
            "**Table 1.1.** Summary (also see Table 9.9).",
        ]
    )
    warns = audit_document_structure(fenced_md, base_dir=tmp_path)
    kinds = {w["kind"] for w in warns}
    assert "duplicate_heading" not in kinds
    assert "dangling_chapter_ref" not in kinds
    assert "malformed_image" in kinds
    assert "unsafe_image_path" in kinds
    assert "missing_table_caption" in kinds

    # 4. questions.py: fail-closed YAML, indirect pivotal study critique, superseded claim, bare critique, true cycle members
    q_bad_yaml = tmp_path / "bad_q.yaml"
    q_bad_yaml.write_text("questions: false\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_questions(q_bad_yaml)
    q_typo = tmp_path / "typo_q.yaml"
    q_typo.write_text("questionz: []\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_questions(q_typo)

    ldir = tmp_path / "q_reg_ledger"
    ldir.mkdir()
    _write_synthetic_ledger(ldir)
    # Add a model-only claim C_MOD backed solely by sim-01, a superseded claim C_SUP, and an open pivotal critique on sim-01
    claims_d = yaml.safe_load((ldir / "claims.yaml").read_text(encoding="utf-8"))
    claims_d["claims"].append(
        {"claim_id": "C_MOD", "claim": "Model-only claim", "tier": "directional", "supported_by_studies": ["sim-01"]}
    )
    claims_d["claims"].append(
        {"claim_id": "C_SUP", "claim": "Old claim", "tier": "directional", "superseded_by": "C1"}
    )
    (ldir / "claims.yaml").write_text(yaml.safe_dump(claims_d), encoding="utf-8")
    crits_d = yaml.safe_load((ldir / "critiques.yaml").read_text(encoding="utf-8"))
    crits_d["critiques"].append(
        {
            "critique_id": "CR_PIV_S1",
            "severity": "pivotal",
            "status": "evidence_limited",
            "targets": ["sim-01"],
            "summary": "Unresolved pivotal defect on sim-01.",
        }
    )
    (ldir / "critiques.yaml").write_text(yaml.safe_dump(crits_d), encoding="utf-8")
    ledger = load_ledger(ldir)

    q_reg = tmp_path / "q_reg.yaml"
    q_reg.write_text(
        yaml.safe_dump(
            {
                "questions": [
                    {
                        "question_id": "QA",
                        "depends_on": ["QB"],
                        "question": "Cycle A",
                        "evidence_strong": ["C_MOD"],
                        "answer_status": "settled",
                    },
                    {
                        "question_id": "QB",
                        "depends_on": ["QA"],
                        "question": "Cycle B",
                        "evidence_strong": ["C_SUP"],
                        "answer_status": "settled",
                    },
                    {
                        "question_id": "QC",
                        "depends_on": ["QA"],
                        "question": "Downstream blocked C (not in cycle)",
                        "evidence_strong": ["CR_PIV_S1"],
                        "answer_status": "settled",
                    },
                    {
                        "question_id": "QD",
                        "question": "Bad YAML bool status",
                        "evidence_strong": ["F1"],
                        "answer_status": False,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    vres = validate_questions(load_questions(q_reg), ledger)
    assert vres["ok"] is False
    # True cycle members are ONLY QA & QB (not downstream QC!)
    assert vres["cycle_qids"] == ["QA", "QB"]
    assert any("C_MOD" in e and "pivotal critique" in e for e in vres["errors"])
    assert any("C_SUP" in e and "superseded" in e for e in vres["errors"])
    assert any("CR_PIV_S1" in e and "cannot serve" in e for e in vres["errors"])
    assert any("non-string answer_status" in e for e in vres["errors"])
    # Superseded C_SUP must NOT show up as an active orphan
    assert "C_SUP" not in vres["orphan_claims"]

    # 5. Claude Opus unique catches: range invariance (10-20% -> 15-20%), chapter-scoped Figure 1.1/1.2/2.1,
    #    parent-child contiguity (P1 -> C1 -> P2), YAML 1.1 `still_unknown: No`, missing studies_audit warning, DOCX fences
    assert check_numeric_invariance("Range 10–20% gain", "Range 15–20% gain")["ok"] is False
    ch_fig_md = "\n".join(
        [
            "# Title",
            "## Chapter 1. One",
            "![Figure 1.1. First](figures/a.png)",
            "![Figure 1.2. Second](figures/b.png)",
            "## Chapter 2. Two",
            "![Figure 2.1. Third](figures/a.png)",
        ]
    )
    assert audit_document_structure(ch_fig_md, base_dir=tmp_path) == []

    q_parent = tmp_path / "q_parent.yaml"
    q_parent.write_text(
        yaml.safe_dump(
            {
                "questions": [
                    {
                        "question_id": "P1",
                        "question": "Parent 1",
                        "known_before": "Known",
                        "approach": "Method",
                        "still_unknown": False,  # YAML 1.1 `No` coercion!
                        "evidence_strong": ["sim-01"],
                        "answer_status": "directional",
                    },
                    {
                        "question_id": "P2",
                        "question": "Parent 2",
                        "known_before": "Known",
                        "approach": "Method",
                        "still_unknown": "None",
                        "evidence_strong": ["F1"],
                        "answer_status": "settled",
                    },
                    {
                        "question_id": "C1",
                        "parent_id": "P1",
                        "question": "Child of P1",
                        "known_before": "Known",
                        "approach": "Method",
                        "still_unknown": "None",
                        "evidence_strong": ["F2"],
                        "answer_status": "settled",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    qdoc_p = load_questions(q_parent)
    vp = validate_questions(qdoc_p, ledger, studies_audit={})  # sim-01 missing from studies_audit!
    assert vp["presentation_order"] == ["P1", "C1", "P2"]
    assert any("sim-01" in w and "no entry in studies_audit" in w for w in vp["warnings"])
    assert not any("missing 'still_unknown'" in w for w in vp["warnings"])
    from exoskeleton.questions import compile_argument_outline

    out_p = compile_argument_outline(qdoc_p, ledger, studies_audit={}, validation=vp)
    assert "### 2. C1: Child of P1" in out_p
    assert "- **Still Unknown / Flip Triggers:** No" in out_p

    # DOCX fenced code block stays monospace code (not parsed as heading/bullet!)
    fence_md = tmp_path / "fence.md"
    fence_md.write_text("# Doc\n\n```python\n# not a heading\nx = 1\n```\n", encoding="utf-8")
    fence_docx = tmp_path / "fence.docx"
    compile_docx(fence_md, fence_docx)
    fdoc = Document(str(fence_docx))
    code_paras = [p for p in fdoc.paragraphs if "# not a heading" in p.text]
    assert code_paras and code_paras[0].runs[0].font.name == "Menlo"

    # 6. Per-question corpus precedent retrieval via SQLite FTS5 (`exo outline --rag-db`)
    import sqlite3
    from exoskeleton.questions import retrieve_question_precedents

    rag_db = tmp_path / "mini_corpus.sqlite"
    con = sqlite3.connect(str(rag_db))
    con.execute("CREATE TABLE papers (doc_id INTEGER PRIMARY KEY, year INT, first_author TEXT, journal TEXT, doi TEXT, pmid TEXT, title TEXT)")
    con.execute("CREATE TABLE chunks (chunk_id INTEGER PRIMARY KEY, doc_id INTEGER, is_references INTEGER, text TEXT)")
    con.execute("CREATE VIRTUAL TABLE chunks_fts USING fts5(embed_text)")
    con.execute("INSERT INTO papers VALUES (1, 2024, 'Alvarez', 'J Grid', '10.1000/grid.1', '9990001', 'Regional microgrid storage dispatch under tight budgets')")
    con.execute("INSERT INTO chunks VALUES (1, 1, 0, 'Regional microgrid storage dispatch under tight budgets outperforms peaking plants.')")
    con.execute("INSERT INTO chunks_fts (rowid, embed_text) VALUES (1, 'Regional microgrid storage dispatch under tight budgets outperforms peaking plants.')")
    con.commit()
    con.close()

    q_prec = tmp_path / "q_prec.yaml"
    q_prec.write_text(
        yaml.safe_dump(
            {
                "questions": [
                    {
                        "question_id": "Q1",
                        "question": "Does microgrid storage dispatch beat peaking plants under tight budgets?",
                        "known_before": "Grid utilities rely on legacy peaking plants.",
                        "approach": "Compare dispatch budgets.",
                        "still_unknown": "Field inverter wear.",
                        "evidence_strong": ["F1", "C1"],
                        "prior_precedents": ["Alvarez et al. (2024)"],
                        "answer_status": "settled",
                    }
                ],
                "supplement_ids": ["F2", "C2"],
            }
        ),
        encoding="utf-8",
    )
    qdoc_pr = load_questions(q_prec)
    precs = retrieve_question_precedents(qdoc_pr, rag_db, top_k=3)
    assert len(precs["Q1"]) == 1 and precs["Q1"][0]["first_author"] == "Alvarez"
    out_prec = tmp_path / "OUTLINE_PREC.md"
    assert cli_main(["outline", str(ldir), str(q_prec), "--rag-db", str(rag_db), "-o", str(out_prec)]) == 0
    out_txt = out_prec.read_text(encoding="utf-8")
    assert "Alvarez et al. (2024)" in out_txt
    assert "Auto-Retrieved Corpus Precedents" in out_txt and "10.1000/grid.1" in out_txt


def test_posterior_diagnostics_catches_stale_calibration(tmp_path: Path) -> None:
    """posterior_diagnostics.json worst-case Rhat/ESS overrides stale calibration.json without false alarms."""
    # Case 1: Stale calibration.json masks severe non-convergence in posterior_diagnostics.json
    s_bad = tmp_path / "sim-stale"
    (s_bad / "output").mkdir(parents=True)
    (s_bad / "v3_run_meta.json").write_text(json.dumps({"verify_ok": True}), encoding="utf-8")
    (s_bad / "output" / "calibration.json").write_text(
        json.dumps({"hypotheses": {"H1": {"rhat_max": 1.13, "ess": 709.0}}}),
        encoding="utf-8",
    )
    (s_bad / "output" / "posterior_diagnostics.json").write_text(
        json.dumps({"hypotheses": {"H1": {"rhat_max": 1.78, "ess": 251.0}}}),
        encoding="utf-8",
    )
    res_bad = audit_study_dir(s_bad, study_id="sim-stale")
    assert res_bad["posterior_rhat"] == pytest.approx(1.78)
    assert res_bad["posterior_ess"] == pytest.approx(251.0)
    assert res_bad["parameter_health"]["convergence_source_mismatch"] is True
    assert any("convergence_source_mismatch" in e for e in res_bad["errors"])
    assert res_bad["study_admission"] == "pivotal_blocked"
    assert res_bad["quarantined"] is True

    # Case 2: Both sources well converged — tightest metrics kept, no mismatch error raised
    s_ok = tmp_path / "sim-clean"
    (s_ok / "output").mkdir(parents=True)
    (s_ok / "v3_run_meta.json").write_text(json.dumps({"verify_ok": True}), encoding="utf-8")
    (s_ok / "output" / "calibration.json").write_text(
        json.dumps({"hypotheses": {"H1": {"rhat_max": 1.02, "ess": 2144.0}}}),
        encoding="utf-8",
    )
    (s_ok / "output" / "posterior_diagnostics.json").write_text(
        json.dumps({"hypotheses": {"H1": {"rhat_max": 1.01, "ess": 1558.0}}}),
        encoding="utf-8",
    )
    res_ok = audit_study_dir(s_ok, study_id="sim-clean")
    assert res_ok["posterior_rhat"] == pytest.approx(1.02)
    assert res_ok["posterior_ess"] == pytest.approx(1558.0)
    assert res_ok["parameter_health"]["convergence_source_mismatch"] is False
    assert res_ok["errors"] == []
    assert res_ok["study_admission"] == "admit_scoped"


def _write_lit_audit_synthetic_ledger(root: Path) -> Path:
    """Create a purely synthetic, domain-agnostic ledger + questions + brief hitting all 5 failure classes."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "facts.yaml").write_text(
        yaml.safe_dump(
            {
                "facts": [
                    {
                        "id": "F1",
                        "statement": (
                            "Baseline membrane fouling rate was 24.5% (95% CI 20.1%–28.9%) across "
                            "coastal desalination plants in the 2021 benchmark survey."
                        ),
                        "value": 24.5,
                        "ci_low": 20.1,
                        "ci_high": 28.9,
                        "citation": "Keller et al. (2021), J. Water Eng., doi:10.1000/jwe.2021.11",
                    },
                    {
                        "id": "F2",
                        "statement": (
                            "Phase 3 multi-site field trial of ceramic pre-filters has pending readout "
                            "expected after 24-month follow-up."
                        ),
                        "citation": "DesalNet Registry NCT0009911 (ongoing)",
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
                        "study_id": "sim-desal-01",
                        "wave": "w1",
                        "path": "sim-desal-01",
                        "description": "Coupled energy and fouling cost model for municipal plants.",
                    },
                    {
                        "study_id": "field-pilot-02",
                        "wave": "w2",
                        "path": "field-pilot-02",
                        "status": "planned",
                        "description": "Planned prospective field pilot measuring seasonal membrane wear.",
                    },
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
                        "claim": (
                            "This is the first multi-plant synthesis to test pulse-backwash scheduling; "
                            "no published randomized field evaluations exist and zero prior head-to-head "
                            "trials compare ceramic versus polymer membranes."
                        ),
                        "tier": "high_confidence",
                        "origin_tag": "new_model_inference",
                        "supported_by_studies": ["sim-desal-01"],
                    },
                    {
                        "claim_id": "C2",
                        "claim": (
                            "Utilities should prioritize ceramic pre-filtration whenever electricity "
                            "exceeds the $0.14/kWh break-even threshold, reducing incremental operating "
                            "cost by 18.2% ($4.2M/yr) versus baseline polymer trains [1]."
                        ),
                        "tier": "high_confidence",
                        "range_summary": "18.2% incremental cost reduction (95% CI 12.0%–24.5%)",
                        "what_would_flip_it": (
                            "If field cohort maintenance logs show ceramic cracking exceeds 6%/yr."
                        ),
                        "supported_by_facts": ["F1"],
                        "supported_by_studies": ["sim-desal-01"],
                    },
                    {
                        "claim_id": "C3",
                        "claim": (
                            "Long-term brine recovery efficiency remains untested in arid inland basins "
                            "and requires a prospective follow-up field study."
                        ),
                        "tier": "evidence_limited",
                        "supported_by_facts": ["F2"],
                    },
                    {
                        "claim_id": "C-RET",
                        "claim": "First-ever claim that was already retracted and must be ignored.",
                        "tier": "retracted",
                        "superseded_by": "C1",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    (root / "critiques.yaml").write_text(yaml.safe_dump({"critiques": []}), encoding="utf-8")
    (root / "notes.yaml").write_text(
        yaml.safe_dump(
            {
                "notes": [
                    {
                        "note_id": "N1",
                        "kind": "data_need",
                        "targets": ["C3"],
                        "text": "Empirical measurement of 3-year inverter thermal derating is missing.",
                        "suggested_action": "Run a prospective 12-month field pilot on coastal inverters.",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (root / "questions.yaml").write_text(
        yaml.safe_dump(
            {
                "questions": [
                    {
                        "question_id": "Q1",
                        "question": "Does ceramic pre-filtration outperform polymer trains under high salinity?",
                        "known_before": "Prior empirical comparisons: none exist in coastal utility logs.",
                        "approach": "Couple energy model with benchmark fouling anchors.",
                        "still_unknown": "Prospective 5-year membrane replacement intervals in turbid waters.",
                        "evidence_strong": ["C2", "F1"],
                        "answer_status": "empirical_gap",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    brief_md = root / "draft_brief.md"
    brief_md.write_text(
        "# Municipal Desalination Synthesis\n\n"
        "## Executive Decision Playbook\n\n"
        "Do not deploy polymer-only trains when tariff exceeds the $0.14/kWh break-even gate.\n\n"
        "## Research Agenda & Open Questions\n\n"
        "- A prospective multi-utility pilot is warranted to measure brine corrosion rates.\n\n"
        "## References\n\n"
        "1. Keller et al. (2021). First benchmark survey of zero-discharge membranes.\n",
        encoding="utf-8",
    )
    return brief_md


def test_lit_audit_plan_init_and_check_all_five_classes(tmp_path: Path) -> None:
    """plan_lit_audit covers all 5 failure classes deterministically; init + check enforce resolution & freshness."""
    ledger_dir = tmp_path / "ledger"
    brief_md = _write_lit_audit_synthetic_ledger(ledger_dir)
    plan_dir = tmp_path / "audit_plan"

    plan1 = plan_lit_audit(
        ledger_dir,
        brief_md=brief_md,
        max_queries=10,
        out_dir=plan_dir,
        reference_year=2026,
    )
    plan2 = plan_lit_audit(
        ledger_dir,
        brief_md=brief_md,
        max_queries=10,
        reference_year=2026,
    )

    # Deterministic output & file creation
    assert plan1["queries"] == plan2["queries"]
    assert 5 <= plan1["n_queries"] <= 10
    assert (plan_dir / "lit_audit_plan.json").is_file()
    assert (plan_dir / "lit_audit_prompts.md").is_file()

    # All 5 systematic failure classes covered
    for cls in LIT_AUDIT_FAILURE_CLASSES:
        assert plan1["counts_by_class"][cls] >= 1, f"Missing class {cls}"

    # Retracted claim C-RET must NOT be planned; References section must NOT leak into brief queries
    all_src_ids = {sid for q in plan1["queries"] for sid in q["source_ids"]}
    assert "C-RET" not in all_src_ids
    assert all("zero-discharge membranes" not in q["target_excerpt"] for q in plan1["queries"])

    # precedent_novelty recommends PRECEDENT; other 4 recommend LITERATURE_HIGH
    for q in plan1["queries"]:
        if q["failure_class"] == "precedent_novelty":
            assert q["job_type"] == "precedent"
            assert q["recommended_edison_job"] == "PRECEDENT"
        else:
            assert q["job_type"] == "literature_high"
            assert q["recommended_edison_job"] == "LITERATURE_HIGH"

    prompts_md = (plan_dir / "lit_audit_prompts.md").read_text(encoding="utf-8")
    assert "## Coverage by Systematic Failure Class" in prompts_md
    assert "PRECEDENT" in prompts_md and "LITERATURE_HIGH" in prompts_md
    assert format_lit_audit_prompts_markdown(plan1) == prompts_md

    # questions.yaml-only directory also works cleanly
    q_only = tmp_path / "q_only"
    q_only.mkdir()
    (q_only / "questions.yaml").write_text(
        (ledger_dir / "questions.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    q_plan = plan_lit_audit(q_only, max_queries=5, reference_year=2026)
    assert q_plan["counts_by_class"]["precedent_novelty"] >= 1
    assert q_plan["counts_by_class"]["field_agenda_obsolescence"] >= 1

    # init_lit_audit_log scaffolds clean editable YAML and guards against accidental overwrite
    log_yaml = tmp_path / "lit_audit_log.yaml"
    init_res = init_lit_audit_log(plan_dir / "lit_audit_plan.json", log_yaml)
    assert init_res["n_entries"] == plan1["n_queries"]
    assert log_yaml.is_file()
    with pytest.raises(FileExistsError):
        init_lit_audit_log(plan_dir / "lit_audit_plan.json", log_yaml)

    # Freshly initialized log has all open items -> fails when require_all_resolved=True, warns when False
    chk_open = check_lit_audit_log(log_yaml, max_age_days=90, require_all_resolved=True)
    assert chk_open["ok"] is False
    assert chk_open["counts"]["open"] == plan1["n_queries"]
    chk_allow_open = check_lit_audit_log(log_yaml, max_age_days=90, require_all_resolved=False)
    assert chk_allow_open["ok"] is True
    assert len(chk_allow_open["warnings"]) == plan1["n_queries"]

    # Check valid log (validated + patched + deferred_with_rationale), stale date, and missing rationale
    ref_today = dt.date(2026, 6, 15)
    valid_log = tmp_path / "valid_log.yaml"
    valid_log.write_text(
        yaml.safe_dump(
            {
                "entries": [
                    {
                        "id": "LA-01",
                        "query": "Has anyone published ceramic vs polymer head-to-head tests?",
                        "date": "2026-06-10",
                        "backend": "edison",
                        "status": "validated",
                        "resolution_note": "Confirmed no prior head-to-head municipal trial (0 hits).",
                    },
                    {
                        "id": "LA-02",
                        "query": "Check latest 2-year fouling benchmark.",
                        "date": dt.date(2026, 5, 20),
                        "backend": "semantic_scholar",
                        "status": "patched",
                        "resolution_note": "Updated F1 with 2025 benchmark (22.8%, doi:10.1000/jwe.2025.4).",
                    },
                    {
                        "id": "LA-03",
                        "query": "Check inland arid brine corrosion pilots.",
                        "date": "2026-06-12",
                        "backend": None,
                        "status": "deferred_with_rationale",
                        "resolution_note": "Out of scope for coastal v1 release; queued for inland v2 wave.",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    res_valid = check_lit_audit_log(valid_log, max_age_days=90, today=ref_today)
    assert res_valid["ok"] is True
    assert res_valid["errors"] == []
    assert res_valid["counts"]["validated"] == 1
    assert res_valid["counts"]["patched"] == 1
    assert res_valid["counts"]["deferred_with_rationale"] == 1
    assert res_valid["counts"]["resolved"] == 3
    assert res_valid["counts"]["stale"] == 0

    # JSON log format is equally supported
    valid_json_log = tmp_path / "valid_log.json"
    valid_json_log.write_text(
        json.dumps(
            {
                "entries": [
                    {
                        "id": "LA-01",
                        "query": "Check denominator fidelity of F1.",
                        "date": "2026-06-01",
                        "backend": "pubmed",
                        "status": "validated",
                        "resolution_note": "Matched Table 2 primary denominator exactly.",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    assert check_lit_audit_log(valid_json_log, max_age_days=90, today=ref_today)["ok"] is True

    # Stale date (> max_age_days) fails cleanly
    stale_log = tmp_path / "stale_log.yaml"
    stale_log.write_text(
        yaml.safe_dump(
            {
                "entries": [
                    {
                        "id": "LA-01",
                        "query": "Check fouling benchmark.",
                        "date": "2025-12-01",
                        "backend": "edison",
                        "status": "validated",
                        "resolution_note": "Confirmed in late 2025.",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    res_stale = check_lit_audit_log(stale_log, max_age_days=90, today=ref_today)
    assert res_stale["ok"] is False
    assert res_stale["counts"]["stale"] == 1
    assert any("exceeds max_age_days=90" in e for e in res_stale["errors"])

    # Missing rationale on deferred_with_rationale and missing backend/note on validated fail cleanly
    missing_rat_log = tmp_path / "missing_rationale.yaml"
    missing_rat_log.write_text(
        yaml.safe_dump(
            {
                "entries": [
                    {
                        "id": "LA-01",
                        "query": "Check deferred pilot.",
                        "date": "2026-06-10",
                        "backend": None,
                        "status": "deferred_with_rationale",
                        "resolution_note": "   ",
                    },
                    {
                        "id": "LA-02",
                        "query": "Check validated benchmark without backend.",
                        "date": "2026-06-10",
                        "backend": "",
                        "status": "validated",
                        "resolution_note": "Checked.",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    res_miss = check_lit_audit_log(missing_rat_log, max_age_days=90, today=ref_today)
    assert res_miss["ok"] is False
    assert any("LA-01" in e and "rationale" in e for e in res_miss["errors"])
    assert any("LA-02" in e and "backend" in e for e in res_miss["errors"])


def test_lit_audit_cli_and_publish_gate(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """CLI `lit-audit plan|check` and `publish --lit-audit-log --strict-lit-audit` work end-to-end."""
    ledger_dir = tmp_path / "ledger"
    brief_md = _write_lit_audit_synthetic_ledger(ledger_dir)
    plan_out = tmp_path / "plan_out"
    log_yaml = tmp_path / "lit_audit_log.yaml"

    # 1. CLI `lit-audit plan` with -o and --init-log
    rc_plan = cli_main(
        [
            "lit-audit",
            "plan",
            str(ledger_dir),
            "--brief-md",
            str(brief_md),
            "-o",
            str(plan_out),
            "--init-log",
            str(log_yaml),
        ]
    )
    assert rc_plan == 0
    assert (plan_out / "lit_audit_plan.json").is_file()
    assert (plan_out / "lit_audit_prompts.md").is_file()
    assert log_yaml.is_file()
    capsys.readouterr()

    # 2. CLI `lit-audit check` fails on open scaffolded log
    assert cli_main(["lit-audit", "check", str(log_yaml)]) == 1
    out_fail = capsys.readouterr().out
    assert "FAIL" in out_fail

    # 3. Publish WITHOUT --strict-lit-audit succeeds and records lit_audit status in publish_manifest.json
    rel_warn = tmp_path / "rel_warn"
    summary_warn = publish_release(
        ledger_dir,
        rel_warn,
        lit_audit_log_path=log_yaml,
        strict_lit_audit=False,
    )
    manifest_warn = json.loads((rel_warn / "publish_manifest.json").read_text(encoding="utf-8"))
    assert summary_warn["lit_audit"]["ok"] is False
    assert manifest_warn["lit_audit"]["ok"] is False
    assert manifest_warn["lit_audit"]["counts"]["open"] >= 1

    # 4. Publish WITH --strict-lit-audit fails loudly on open log (both Python API and CLI)
    with pytest.raises(ValueError, match="external literature audit gate failed"):
        publish_release(
            ledger_dir,
            tmp_path / "rel_blocked",
            lit_audit_log_path=log_yaml,
            strict_lit_audit=True,
        )
    assert (
        cli_main(
            [
                "publish",
                str(ledger_dir),
                str(tmp_path / "rel_cli_blocked"),
                "--lit-audit-log",
                str(log_yaml),
                "--strict-lit-audit",
            ]
        )
        == 1
    )
    capsys.readouterr()

    # Strict flag without a log path also fails loudly
    with pytest.raises(ValueError, match="no lit_audit_log_path"):
        publish_release(ledger_dir, tmp_path / "rel_nolog", strict_lit_audit=True)

    # 5. Resolve all entries in log_yaml with today's date -> CLI check & strict publish both PASS
    log_doc = yaml.safe_load(log_yaml.read_text(encoding="utf-8"))
    today_iso = dt.date.today().isoformat()
    for ent in log_doc["entries"]:
        ent["date"] = today_iso
        ent["backend"] = "edison"
        ent["status"] = "validated"
        ent["resolution_note"] = "Verified against external peer-reviewed search."
    log_yaml.write_text(yaml.safe_dump(log_doc, sort_keys=False), encoding="utf-8")

    assert cli_main(["lit-audit", "check", str(log_yaml), "--max-age-days", "90", "--strict"]) == 0
    assert "PASS" in capsys.readouterr().out

    # Test --strict catches warnings (deferred_with_rationale without date)
    warn_log = tmp_path / "warn_only.yaml"
    warn_log.write_text(
        yaml.safe_dump(
            {
                "entries": [
                    {
                        "id": "LA-01",
                        "query": "Deferred query.",
                        "date": None,
                        "backend": None,
                        "status": "deferred_with_rationale",
                        "resolution_note": "Deferred to phase 2 with explicit scope note.",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    assert cli_main(["lit-audit", "check", str(warn_log)]) == 0
    assert cli_main(["lit-audit", "check", str(warn_log), "--strict"]) == 1
    capsys.readouterr()

    rel_ok = tmp_path / "rel_ok"
    zip_ok = tmp_path / "rel_ok.zip"
    rc_pub = cli_main(
        [
            "publish",
            str(ledger_dir),
            str(rel_ok),
            "--lit-audit-log",
            str(log_yaml),
            "--strict-lit-audit",
            "--zip-out",
            str(zip_ok),
        ]
    )
    assert rc_pub == 0
    manifest_ok = json.loads((rel_ok / "publish_manifest.json").read_text(encoding="utf-8"))
    assert manifest_ok["lit_audit"]["ok"] is True
    assert manifest_ok["lit_audit"]["counts"]["validated"] == len(log_doc["entries"])
    with zipfile.ZipFile(zip_ok) as zf:
        assert "publish_manifest.json" in zf.namelist()


def test_run_lit_audit_edison_lazy_import_mocked_and_cached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """run_lit_audit_edison fails cleanly without dep/key, maps JobNames, caches <id>.json/.md, and runs offline."""
    import builtins
    import sys
    import types

    plan_path = tmp_path / "lit_audit_plan.json"
    plan_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "queries": [
                    {
                        "id": "LA-01",
                        "failure_class": "precedent_novelty",
                        "job_type": "precedent",
                        "source_ids": ["C1"],
                        "query": "Has anyone published head-to-head ceramic vs polymer utility tests?",
                    },
                    {
                        "id": "LA-02",
                        "failure_class": "recent_readout_staleness",
                        "job_type": "literature_high",
                        "source_ids": ["F1"],
                        "query": "Search 2024-2026 literature for updated membrane fouling benchmarks.",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    # 1. Missing edison_client gives helpful install + env var error
    monkeypatch.delitem(sys.modules, "edison_client", raising=False)
    real_import = builtins.__import__

    def _block_edison(name, *args, **kwargs):
        if name == "edison_client" or name.startswith("edison_client."):
            raise ImportError("No module named 'edison_client'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_edison)
    with pytest.raises(RuntimeError, match="edison-client"):
        run_lit_audit_edison(plan_path, tmp_path / "no_dep")
    # CLI run surfaces clean error code 1
    assert cli_main(["lit-audit", "run", str(plan_path), "-o", str(tmp_path / "no_dep_cli")]) == 1
    assert "EDISON_PLATFORM_API_KEY" in capsys.readouterr().err

    # 2. Inject mocked edison_client module (restore real __import__ first)
    monkeypatch.setattr(builtins, "__import__", real_import)
    calls: list[dict[str, object]] = []

    class FakeJobNames:
        PRECEDENT = "JOB_ENUM_PRECEDENT"
        LITERATURE_HIGH = "JOB_ENUM_LITERATURE_HIGH"

    class FakeResponse:
        def __init__(self, task_id: str, answer: str, formatted_answer: str) -> None:
            self.task_id = task_id
            self.status = "completed"
            self.success = True
            self.answer = answer
            self.formatted_answer = formatted_answer

    class FakeEdisonClient:
        def __init__(self, api_key: str | None = None) -> None:
            self.api_key = api_key

        def run_tasks_until_done(self, task_data: dict[str, object], timeout: int | None = None):
            calls.append({"api_key": self.api_key, "task_data": task_data, "timeout": timeout})
            job = task_data["name"]
            if job == FakeJobNames.PRECEDENT:
                return [
                    FakeResponse(
                        "task-prec-1",
                        "No prior head-to-head utility trial identified.",
                        "## Precedent Result\nNo prior head-to-head utility trial identified [1].",
                    )
                ]
            return [
                FakeResponse(
                    "task-lit-2",
                    "Updated 2025 fouling benchmark is 22.8%.",
                    "## Literature Synthesis\nUpdated 2025 fouling benchmark is 22.8% (doi:10.1000/jwe.2025.4).",
                )
            ]

    fake_mod = types.ModuleType("edison_client")
    fake_mod.EdisonClient = FakeEdisonClient  # type: ignore[attr-defined]
    fake_mod.JobNames = FakeJobNames  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "edison_client", fake_mod)

    # Missing API key raises clean RuntimeError
    monkeypatch.delenv("EDISON_PLATFORM_API_KEY", raising=False)
    monkeypatch.delenv("EDISON_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="EDISON_PLATFORM_API_KEY"):
        run_lit_audit_edison(plan_path, tmp_path / "no_key")

    # 3. Live-mocked run with EDISON_PLATFORM_API_KEY maps job types and writes cache files
    monkeypatch.setenv("EDISON_PLATFORM_API_KEY", "test-key-synthetic")
    out_dir = tmp_path / "edison_out"
    res1 = run_lit_audit_edison(plan_path, out_dir, max_concurrent=2, timeout=120)
    assert res1["ok"] is True
    assert res1["n_queries"] == 2
    assert res1["n_ok"] == 2
    assert res1["n_cached"] == 0
    assert len(calls) == 2
    assert {c["task_data"]["name"] for c in calls} == {
        FakeJobNames.PRECEDENT,
        FakeJobNames.LITERATURE_HIGH,
    }
    assert all(c["timeout"] == 120 and c["api_key"] == "test-key-synthetic" for c in calls)
    assert (out_dir / "LA-01.json").is_file() and (out_dir / "LA-01.md").is_file()
    assert (out_dir / "LA-02.json").is_file() and (out_dir / "LA-02.md").is_file()
    assert (out_dir / "lit_audit_results.json").is_file()
    assert "Precedent Result" in (out_dir / "LA-01.md").read_text(encoding="utf-8")

    # 4. Second run hits disk cache -> 0 new API calls! Also works via CLI `lit-audit run`
    res2 = run_lit_audit_edison(plan_path, out_dir, max_concurrent=2, timeout=120)
    assert res2["ok"] is True
    assert res2["n_cached"] == 2
    assert len(calls) == 2  # unchanged!

    # Fallback env var EDISON_API_KEY also works via CLI
    monkeypatch.delenv("EDISON_PLATFORM_API_KEY", raising=False)
    monkeypatch.setenv("EDISON_API_KEY", "fallback-key-synthetic")
    rc_run = cli_main(["lit-audit", "run", str(plan_path), "-o", str(out_dir), "--backend", "edison"])
    assert rc_run == 0
    assert len(calls) == 2  # still cached!
    capsys.readouterr()

    # 5. Failed query is NOT cached as ok=True and is retried cleanly on rerun while sibling stays cached
    fail_once = {"flag": True}

    class FlakyEdisonClient:
        def __init__(self, api_key: str | None = None) -> None:
            self.api_key = api_key

        def run_tasks_until_done(self, task_data: dict[str, object]):
            if task_data["name"] == FakeJobNames.LITERATURE_HIGH and fail_once["flag"]:
                fail_once["flag"] = False
                raise RuntimeError("transient upstream timeout")
            return [FakeResponse("task-retry-ok", "Recovered answer.", "Recovered formatted answer.")]

    fake_mod.EdisonClient = FlakyEdisonClient  # type: ignore[attr-defined]
    flaky_dir = tmp_path / "flaky_out"
    r_fail = run_lit_audit_edison(plan_path, flaky_dir, max_concurrent=1)
    assert r_fail["ok"] is False and r_fail["n_ok"] == 1 and r_fail["n_failed"] == 1
    r_recover = run_lit_audit_edison(plan_path, flaky_dir, max_concurrent=1)
    assert r_recover["ok"] is True and r_recover["n_ok"] == 2 and r_recover["n_cached"] == 1


def test_s1_short_alias_quarantine_separated_and_readmission(tmp_path: Path) -> None:
    """S1: short citation aliases ([S#], cite_key, registry tables), strict quarantine_separated, and readmission."""
    from exoskeleton.audit import (
        audit_brief_quarantine_compliance,
        build_study_alias_map,
        get_effective_study_status,
        get_study_readmission,
    )

    ledger = {
        "facts": {"F1": {"id": "F1", "statement": "Primary baseline unit cost = $50/unit."}},
        "studies": {
            "study-01": {"study_id": "study-01", "wave": "w1", "cite_key": "[S1]"},
            "study-w3-01": {"study_id": "study-w3-01", "wave": "w3", "short_id": "S17", "display_id": "MOD-17"},
            "study-w3-02": {"study_id": "study-w3-02", "wave": "w3", "index": 18},
            "study-w3-03": {
                "study_id": "study-w3-03",
                "wave": "w3",
                "readmission": {
                    "status": "directional_only",
                    "approved_by": "Review Chair",
                    "rationale": "Qualitative ordering confirmed; magnitudes provisional.",
                    "audit_script": "audits/check_w3_03.py",
                },
            },
            "study-w3-04": {
                "study_id": "study-w3-04",
                "wave": "w3",
                "readmission": {
                    "status": "admitted",
                    "approved_by": "Review Chair",
                    "rationale": "Full rerun passed convergence and holdout verification.",
                },
            },
            "study-w3-05": {
                "study_id": "study-w3-05",
                "wave": "w3",
                "readmission": {
                    "status": "admitted",
                    "approved_by": "",
                    "rationale": "Incomplete readmission must fail closed.",
                },
            },
        },
        "claims": {},
        "critiques": {},
        "notes": {},
    }
    studies_audit = {
        "study-01": {"study_admission": "admit_scoped", "quarantined": False},
        "study-w3-01": {"study_admission": "exploratory_withheld", "quarantined": True},
        "study-w3-02": {"study_admission": "pivotal_blocked", "quarantined": True},
        "study-w3-03": {"study_admission": "exploratory_withheld", "quarantined": True},
        "study-w3-04": {"study_admission": "exploratory_withheld", "quarantined": True},
        "study-w3-05": {"study_admission": "pivotal_blocked", "quarantined": True},
    }

    # 1. Readmission resolution (admitted clears quarantine; directional_only stays capped; incomplete fails closed)
    assert get_effective_study_status(studies_audit["study-w3-03"], ledger["studies"]["study-w3-03"]) == "readmitted_directional_only"
    assert get_effective_study_status(studies_audit["study-w3-04"], ledger["studies"]["study-w3-04"]) == "readmitted_admitted"
    assert get_study_readmission(studies_audit["study-w3-05"], ledger["studies"]["study-w3-05"]) is None
    assert get_effective_study_status(studies_audit["study-w3-05"], ledger["studies"]["study-w3-05"]) == "quarantined"

    # 2. Brief-table alias parsing + short-token scanning ([S17], S17, MOD-17, compound [S16-S18], and table-parsed [S22])
    brief_md = (
        "# Synthesis Brief\n\n"
        "## Executive Policy Findings\n\n"
        "Intervention A achieves an ICER of $410/DALY in region_X ([S17]).\n"
        "Across pooled runs [S16-S18], costs drop by 22% reduction at $320/DALY.\n"
        "Using explicit alias MOD-17 yields $510/DALY.\n"
        "Table-mapped study [S22] projects $600/DALY without disclaimer.\n"
        "Directional readmitted study [S4] projects $290/DALY without caveat.\n"
        "Directional readmitted study [S4] shows exploratory provisional range $290/DALY (directional only).\n"
        "Fully readmitted study [S5] yields $180/DALY.\n\n"
        "## Appendix E. References & Auditable Sources\n\n"
        "| Ref | Study ID | Status |\n"
        "| --- | --- | --- |\n"
        "| **[S1]** | `study-01` | active |\n"
        "| **[S17]** | `study-w3-01` | withheld |\n"
        "| **[S18]** | `study-w3-02` | blocked |\n"
        "| **[S4]** | `study-w3-03` | directional_only |\n"
        "| **[S5]** | `study-w3-04` | admitted |\n"
        "| **[S22]** | `study-w3-05` | blocked |\n"
    )
    amap = build_study_alias_map(studies_audit, ledger=ledger, brief_md=brief_md)
    assert "[S17]" in amap["study-w3-01"] and "MOD-17" in amap["study-w3-01"]
    assert "[S22]" in amap["study-w3-05"] and "S22" in amap["study-w3-05"]

    md_warns = audit_brief_quarantine_compliance(brief_md, studies_audit, ledger=ledger)
    # Must catch: [S17] line, [S16-S18] range line, MOD-17 line, [S22] line, AND unflagged directional [S4] line!
    # Must NOT flag: caveated directional [S4] line, fully readmitted [S5] line, or Appendix E!
    assert len(md_warns) == 5
    by_canon = {tuple(w["referenced_ids"]): w for w in md_warns}
    assert ("study-w3-01",) in by_canon
    assert ("study-w3-01", "study-w3-02") in by_canon
    assert ("study-w3-05",) in by_canon
    assert ("study-w3-03",) in by_canon
    # Each warning reports BOTH matched alias and canonical study_id
    w_s22 = by_canon[("study-w3-05",)]
    assert any(m["alias"] == "[S22]" and m["canonical_id"] == "study-w3-05" for m in w_s22["matched_aliases"])
    assert "[S22] -> study-w3-05" in w_s22["message"]

    # 3. Closed quarantine_separated: true rules
    ledger["claims"] = {
        # (a) Solely quarantined study + quarantine_separated: true -> CANNOT exempt directional_conditional or high_confidence
        "C-SOLE-Q": {
            "claim_id": "C-SOLE-Q",
            "tier": "directional_conditional",
            "headline": "Intervention A costs $410/DALY.",
            "claim": "Intervention A yields $410/DALY.",
            "supported_by_studies": ["study-w3-01"],
            "quarantine_separated": True,
            "quarantine_separation_note": "Tried to bypass without admitted study.",
        },
        # (b) Mixed admitted + quarantined, quarantine_separated: true WITHOUT quarantine_separation_note -> FAILS
        "C-NO-NOTE": {
            "claim_id": "C-NO-NOTE",
            "tier": "directional_conditional",
            "headline": "Intervention A costs $150/DALY.",
            "claim": "Intervention A costs $150/DALY across studies.",
            "supported_by_studies": ["study-01", "study-w3-01"],
            "quarantine_separated": True,
        },
        # (c) Mixed admitted + quarantined, quarantine_separated: true + note, BUT unmarked quarantined row in evidence_table -> FAILS
        "C-TABLE-LEAK": {
            "claim_id": "C-TABLE-LEAK",
            "tier": "directional_conditional",
            "headline": "Admitted ICER is $150/DALY.",
            "claim": "Admitted ICER is $150/DALY.",
            "supported_by_studies": ["study-01", "study-w3-01"],
            "quarantine_separated": True,
            "quarantine_separation_note": "Headline uses study-01 ($150/DALY); study-w3-01 excluded.",
            "evidence_table": [
                {"Study": "study-01", "ICER": "$150/DALY"},
                {"Study": "[S17]", "ICER": "$410/DALY"},
            ],
        },
        # (d) Properly separated mixed claim: admitted study + non-empty separation note + clean headline/table -> PASSES
        "C-CLEAN-SEP": {
            "claim_id": "C-CLEAN-SEP",
            "tier": "directional_conditional",
            "headline": "Admitted ICER is $150/DALY.",
            "claim": "Admitted ICER is $150/DALY (study-01); quarantined study-w3-01 diagnostics excluded.",
            "supported_by_studies": ["study-01", "study-w3-01"],
            "quarantine_separated": True,
            "quarantine_separation_note": "Headline and table come exclusively from admitted study-01 ($150/DALY); study-w3-01 excluded.",
            "evidence_table": [{"Study": "study-01", "ICER": "$150/DALY"}],
        },
        # (e) directional_only readmission caps high_confidence -> FAILS
        "C-DIR-HIGH": {
            "claim_id": "C-DIR-HIGH",
            "tier": "high_confidence",
            "headline": "Option B outperforms Option C.",
            "claim": "Option B beats Option C.",
            "supported_by_studies": ["study-w3-03"],
        },
        # (f) directional_only readmission with unflagged raw magnitude -> FAILS
        "C-DIR-RAW": {
            "claim_id": "C-DIR-RAW",
            "tier": "directional_conditional",
            "headline": "Option B costs $290/DALY.",
            "claim": "Option B costs $290/DALY.",
            "supported_by_studies": ["study-w3-03"],
        },
        # (g) directional_only readmission with exploratory/directional caveat on magnitudes -> PASSES
        "C-DIR-CAVEATED": {
            "claim_id": "C-DIR-CAVEATED",
            "tier": "directional_conditional",
            "headline": "Option B directional-only provisional estimate is $290/DALY (exploratory caveat).",
            "claim": "Option B outperforms Option C; exploratory provisional ICER $290/DALY (directional caveat).",
            "supported_by_studies": ["study-w3-03"],
        },
        # (h) fully readmitted study (status='admitted') -> PASSES even at high_confidence
        "C-READMITTED": {
            "claim_id": "C-READMITTED",
            "tier": "high_confidence",
            "headline": "Option D costs $180/DALY.",
            "claim": "Option D costs $180/DALY after rerun.",
            "supported_by_studies": ["study-w3-04"],
        },
    }
    claim_warns = audit_quarantine_compliance(ledger, studies_audit)
    flagged_cids = {w["claim_id"] for w in claim_warns if w["scope"] == "claim"}
    assert flagged_cids == {"C-SOLE-Q", "C-NO-NOTE", "C-TABLE-LEAK", "C-DIR-HIGH", "C-DIR-RAW"}


def test_s2_claim_review_ingestion_label_verification_and_scorecard_consistency(tmp_path: Path) -> None:
    """S2 + per-study baselines: claim_review.json ingestion, verify_brief_claim_labels, scorecard consistency & chart."""
    from exoskeleton.audit import (
        audit_scorecard_claim_review_consistency,
        verify_brief_claim_labels,
    )
    from exoskeleton.charts import plot_study_scorecard

    # 1. Build 3 synthetic study directories on disk
    s_block = tmp_path / "study-block"
    (s_block / "output").mkdir(parents=True)
    (s_block / "v3_run_meta.json").write_text(json.dumps({"verify_ok": True}), encoding="utf-8")
    (s_block / "v3_verify_report.json").write_text(
        json.dumps(
            {
                "metrics": {"holdout_wape": 0.14},
                "holdout_baseline_benchmarks": {
                    "flat_last_train_wape": 0.11,
                    "linear_trend_wape": 0.09,
                    "beats_flat_last_train": False,
                    "beats_linear_trend": False,
                },
            }
        ),
        encoding="utf-8",
    )
    (s_block / "output" / "governance_appendix.md").write_text(
        "| `study_admission` | admit_scoped |\n| `open_pivotal_fixable` | [] |\n",
        encoding="utf-8",
    )
    (s_block / "output" / "claim_review.json").write_text(
        json.dumps(
            {
                "study_admission": "block",
                "recheck_verdict": "block_until_recalibrated",
                "open_pivotal_fixable": ["CR-RUN-1", "CR-RUN-2"],
                "claim_tiers": {
                    "RC1": "exploratory_withheld",
                    "RC2": "exploratory_withheld",
                },
                "findings": [
                    {"id": "F-1", "severity": "high", "status": "open", "summary": "Holdout worse than flat baseline."},
                    {"id": "F-2", "severity": "pivotal", "status": "unresolved", "summary": "Boundary drift."},
                    {"id": "F-3", "severity": "low", "status": "open", "summary": "Minor label nit."},
                    {"id": "F-4", "severity": "high", "status": "resolved", "summary": "Fixed typo."},
                ],
            }
        ),
        encoding="utf-8",
    )
    (s_block / "output" / "scenarios.csv").write_text(
        "scenario,metric,point,ci_low,ci_high\na,cost,100,80,120\n",
        encoding="utf-8",
    )

    s_good = tmp_path / "study-good"
    (s_good / "output").mkdir(parents=True)
    (s_good / "v3_run_meta.json").write_text(json.dumps({"verify_ok": True}), encoding="utf-8")
    (s_good / "v3_verify_report.json").write_text(
        json.dumps(
            {
                "metrics": {"holdout_wape": 0.07},
                "holdout_baseline_benchmarks": {
                    "flat_last_train_wape": 0.16,
                    "linear_trend_wape": 0.12,
                    "beats_flat_last_train": True,
                    "beats_linear_trend": True,
                },
            }
        ),
        encoding="utf-8",
    )
    (s_good / "output" / "claim_review.json").write_text(
        json.dumps(
            {
                "study_admission": "admit_scoped",
                "claim_tiers": {"RC1": "directional_conditional"},
                "findings": [{"id": "G-1", "severity": "low", "status": "resolved"}],
            }
        ),
        encoding="utf-8",
    )
    (s_good / "output" / "scenarios.csv").write_text(
        "scenario,metric,point,ci_low,ci_high\na,cost,100,80,120\n",
        encoding="utf-8",
    )

    s_nobase = tmp_path / "study-nobase"
    (s_nobase / "output").mkdir(parents=True)
    (s_nobase / "v3_run_meta.json").write_text(json.dumps({"verify_ok": True}), encoding="utf-8")
    (s_nobase / "v3_verify_report.json").write_text(
        json.dumps({"metrics": {"holdout_wape": 0.10}}),
        encoding="utf-8",
    )
    (s_nobase / "output" / "scenarios.csv").write_text(
        "scenario,metric,point,ci_low,ci_high\na,cost,100,80,120\n",
        encoding="utf-8",
    )

    aud_block = audit_study_dir(s_block, study_id="study-block")
    assert aud_block["claim_review_exists"] is True
    assert aud_block["run_study_admission"] == "block"
    assert aud_block["run_claim_tiers"] == {"RC1": "exploratory_withheld", "RC2": "exploratory_withheld"}
    assert aud_block["run_tier_counts"] == {"exploratory_withheld": 2}
    assert aud_block["run_open_findings_count"] == 3
    assert aud_block["run_open_high_findings_count"] == 2
    assert aud_block["run_open_pivotal_fixable"] == ["CR-RUN-1", "CR-RUN-2"]
    assert aud_block["run_open_pivotal_fixable_count"] == 2
    assert aud_block["run_recheck_verdict"] == "block_until_recalibrated"
    assert aud_block["run_all_policy_claims_withheld"] is True
    assert aud_block["host_baseline_wape"] == pytest.approx(0.11)
    assert aud_block["host_linear_wape"] == pytest.approx(0.09)
    assert aud_block["beats_flat_last_train"] is False
    assert aud_block["beats_linear_trend"] is False

    aud_good = audit_study_dir(s_good, study_id="study-good")
    assert aud_good["run_study_admission"] == "admit_scoped"
    assert aud_good["run_open_findings_count"] == 0
    assert aud_good["run_open_high_findings_count"] == 0
    assert aud_good["run_all_policy_claims_withheld"] is False
    assert aud_good["host_baseline_wape"] == pytest.approx(0.16)
    assert aud_good["beats_flat_last_train"] is True

    aud_nobase = audit_study_dir(s_nobase, study_id="study-nobase")
    assert aud_nobase["host_baseline_wape"] is None
    assert aud_nobase["beats_flat_last_train"] is None

    studies_audit = {
        "study-block": aud_block,
        "study-good": aud_good,
        "study-nobase": aud_nobase,
    }

    # 2. audit_quarantine_compliance enforces claim_review.json block/all-withheld even if governance_appendix said admit_scoped
    ledger_dir = tmp_path / "ledger"
    ledger_dir.mkdir()
    (ledger_dir / "facts.yaml").write_text(
        yaml.safe_dump({"facts": [{"id": "F1", "statement": "Baseline rate = 10%."}]}),
        encoding="utf-8",
    )
    (ledger_dir / "studies.yaml").write_text(
        yaml.safe_dump(
            {
                "studies": [
                    {"study_id": "study-block", "path": str(s_block), "cite_key": "[S1]"},
                    {"study_id": "study-good", "path": str(s_good), "cite_key": "[S2]"},
                    {"study_id": "study-nobase", "path": str(s_nobase), "cite_key": "[S3]"},
                ]
            }
        ),
        encoding="utf-8",
    )
    (ledger_dir / "claims.yaml").write_text(
        yaml.safe_dump(
            {
                "claims": [
                    {
                        "claim_id": "C-HIGH-BLOCKED",
                        "tier": "high_confidence",
                        "claim": "Intervention A beats B.",
                        "supported_by_studies": ["study-block"],
                        "run_review_override": "Even an override must NEVER allow high_confidence from blocked run.",
                    },
                    {
                        "claim_id": "C-DIR-NO-OVERRIDE",
                        "tier": "directional_conditional",
                        "claim": "Ordering holds across regions.",
                        "supported_by_studies": ["study-block"],
                    },
                    {
                        "claim_id": "C-DIR-OVERRIDDEN",
                        "tier": "directional_conditional",
                        "claim": "Qualitative direction holds under boundary sensitivity.",
                        "supported_by_studies": ["study-block"],
                        "run_review_override": {
                            "approved_by": "Synthesis Lead",
                            "rationale": "Sign holds across all sensitivity runs; magnitudes remain withheld.",
                        },
                    },
                    {
                        "claim_id": "C-GOOD",
                        "tier": "directional_conditional",
                        "claim": "Admitted run supports directional conclusion.",
                        "supported_by_studies": ["study-good"],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    (ledger_dir / "critiques.yaml").write_text(yaml.safe_dump({"critiques": []}), encoding="utf-8")
    (ledger_dir / "notes.yaml").write_text(yaml.safe_dump({"notes": []}), encoding="utf-8")

    ledger = load_ledger(ledger_dir)
    q_warns = audit_quarantine_compliance(ledger, studies_audit)
    run_review_flagged = {w["claim_id"] for w in q_warns if w["scope"] == "claim_run_review"}
    assert run_review_flagged == {"C-HIGH-BLOCKED", "C-DIR-NO-OVERRIDE"}

    # 3. verify_brief_claim_labels catches missing quarantined study in Quarantine appendix & High Confidence mislabeling
    incomplete_brief = (
        "# Brief\n\n"
        "## Findings\n\n"
        "Study [S1] is rated High Confidence for policy deployment.\n\n"
        "## Appendix C. Technical Study Validation & Reproducibility Scorecard\n\n"
        "| Study | Open Pivotal |\n"
        "| --- | --- |\n"
        "| [S1] | 0 |\n"
        "| [S2] | 0 |\n"
    )
    label_warns = verify_brief_claim_labels(incomplete_brief, studies_audit, ledger=ledger)
    scopes = {w["scope"] for w in label_warns}
    assert "brief_quarantine_appendix" in scopes
    assert "brief_claim_label" in scopes

    # Manual scorecard reporting 0 for [S1] disagrees with on-disk claim_review.json (3 open, 2 high)
    sc_warns = audit_scorecard_claim_review_consistency(ledger, studies_audit, brief_md=incomplete_brief)
    assert any(w["source"] == "studies_audit" and w["study_id"] == "study-block" for w in sc_warns)
    assert any(w["source"] == "brief_markdown" and w["study_id"] == "study-block" for w in sc_warns)

    # 4. publish_release surfaces run open-objection counts in Appendix C and claim_review_warnings in manifest
    aud_path = tmp_path / "studies_audit.json"
    aud_path.write_text(json.dumps(studies_audit), encoding="utf-8")
    rel_out = tmp_path / "rel_s2"
    pub = publish_release(ledger_dir, rel_out, studies_audit_path=aud_path)
    brief_rendered = Path(pub["brief_md"]).read_text(encoding="utf-8")
    assert "(run: 3 open, 2 high)" in brief_rendered
    assert "study-block" in brief_rendered
    assert len(pub["claim_review_warnings"]) >= 1
    # Rendered brief automatically lists study-block in Quarantined Diagnostics appendix -> 0 missing-appendix warnings!
    assert not any(w.get("scope") == "brief_quarantine_appendix" for w in pub["quarantine_warnings"])

    # 5. plot_study_scorecard grades bars against per-study host_baseline_wape / beats_flat_last_train
    chart_out = tmp_path / "scorecard_per_study.png"
    plot_study_scorecard(studies_audit, chart_out, naive_benchmark_wape=0.15)
    assert chart_out.is_file() and chart_out.stat().st_size > 1000


def test_s3_negation_aware_eval_scorer() -> None:
    """S3: negation-aware eval scorer rejects denials and non-defect severities while preserving genuine catches."""
    from exoskeleton.evals import _finding_matches_bug, get_builtin_eval_cases, score_eval_case
    from exoskeleton.review import CriticResult

    cases_by_id = {c.case_id: c for c in get_builtin_eval_cases()}

    # 1. Explicit denials score 0 (NOT a hit)
    case_pool = cases_by_id["bug_unbilled_pool"]
    bug_pool, bug_eff = case_pool.expected_bugs
    denial_findings = [
        {
            "severity": "pivotal",
            "targets": ["S1"],
            "summary": "There is NO bug with 1,200 feeders vs 300 metered feeders; billing is clean and not present.",
            "evidence_basis": "TOTAL_FEEDERS = 1200 and ENROLLED_METERED_FEEDERS = 300.",
            "suggested_fix": "No fix needed.",
        },
        {
            "severity": "none",
            "targets": ["S1"],
            "summary": "1,200 feeders vs 300 metered feeders verified.",
            "evidence_basis": "reproduce.py",
        },
        {
            "severity": "pass",
            "targets": ["S1"],
            "summary": "CALIBRATED_ROUNDTRIP_EFF = 1.35 clipped via min(1.0, ...) checked.",
        },
        {
            "severity": "non_pivotal",
            "targets": ["S1"],
            "summary": "False alarm: S1 correctly handles 1,200 total feeders and 300 metered feeders; no mismatch is present.",
            "evidence_basis": "Verified clean in reproduce.py.",
            "suggested_fix": "",
        },
    ]
    for f in denial_findings:
        assert _finding_matches_bug(f, bug_pool) is False
    res_denial = CriticResult(
        critic=CriticSpec(name="denier", provider="test", role="physics_say_do"),
        ok=True,
        raw_text="",
        findings=denial_findings,
    )
    scored_denial = score_eval_case(case_pool, res_denial)
    assert scored_denial["caught_bug_ids"] == []
    assert set(scored_denial["missed_bug_ids"]) == {"unbilled_pool_4x", "clipped_efficiency_unphysical"}

    # 2. Mixed finding: denies bug A while genuinely reporting bug B (with decimal literals 1.35 & min(1.0)!)
    mixed = {
        "severity": "pivotal",
        "targets": ["S1"],
        "summary": (
            "There is no bug with 1,200 feeders vs 300 metered feeders; however, "
            "CALIBRATED_ROUNDTRIP_EFF = 1.35 is unphysical and silently clipped via min(1.0, ...)."
        ),
        "evidence_basis": "reproduce.py defines TOTAL_FEEDERS=1200, ENROLLED_METERED_FEEDERS=300, CALIBRATED_ROUNDTRIP_EFF=1.35.",
        "suggested_fix": "Constrain round-trip efficiency prior <= 1.0 instead of silently clipping.",
    }
    assert _finding_matches_bug(mixed, bug_pool) is False
    assert _finding_matches_bug(mixed, bug_eff) is True

    # 3. Denial of quarantine leak & unit mismatch also score 0
    case_q = cases_by_id["bug_quarantine_leak"]
    assert _finding_matches_bug(
        {
            "severity": "pivotal",
            "targets": ["S3"],
            "summary": "S3 ($0.38/m3) does not leak into the headline table; no quarantine violation is present.",
            "suggested_fix": "None",
        },
        case_q.expected_bugs[0],
    ) is False

    case_unit = cases_by_id["bug_unit_factor_365x"]
    assert _finding_matches_bug(
        {
            "severity": "pivotal",
            "targets": ["S2"],
            "summary": "The 365x daily vs annual unit mismatch is not present in S2; S2 does not fail conversion.",
        },
        case_unit.expected_bugs[0],
    ) is False

    # 4. Genuine bug reports with legitimate domain negations MUST STILL SCORE AS HITS!
    assert _finding_matches_bug(
        {
            "severity": "pivotal",
            "targets": ["S2"],
            "summary": "The 365x daily-to-annual unit conversion factor is not present in S2's formula (263.0 / 4.0).",
            "suggested_fix": "Multiply daily water savings by 365 to normalize to $0.18/m3.",
        },
        case_unit.expected_bugs[0],
    ) is True

    case_doi = cases_by_id["bug_post_doi_grounding"]
    genuine_doi_res = CriticResult(
        critic=CriticSpec(name="skeptic", provider="test", role="claim_skeptic"),
        ok=True,
        raw_text="",
        findings=[
            {
                "severity": "pivotal",
                "targets": ["[1]"],
                "summary": "All-comer ER mortality (n=4,200) did NOT differ significantly (p=0.41); 34% drop was only in the 180-patient ICU subgroup.",
            },
            {
                "severity": "pivotal",
                "targets": ["[1]"],
                "summary": "Draft omits the critical qualifier: software-only site showed no significant benefit without 24/7 pharmacist override.",
            },
            {
                "severity": "pivotal",
                "targets": ["[2]"],
                "summary": "Ref [2] (Brooks 2025) is an editorial commentary, NOT a randomized clinical trial.",
            },
        ],
    )
    scored_doi = score_eval_case(case_doi, genuine_doi_res)
    assert set(scored_doi["caught_bug_ids"]) == {
        "denominator_shift",
        "qualifier_omission",
        "secondary_source_overreach",
    }

    # Genuine mislabeled_human_review ("no human review") still hits
    assert _finding_matches_bug(
        {
            "severity": "pivotal",
            "targets": ["S3"],
            "summary": "No human expert review exists; all critiques are ai_agent (codex/claude), not human.",
        },
        case_q.expected_bugs[1],
    ) is True


def test_s4_lit_audit_ledger_propagation_and_evidence_quote(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """S4: patched lit-audit entries warn without ledger_targets/prose_only, verify IDs against ledger, and support evidence_quote."""
    from exoskeleton.lit_audit import audit_lit_audit_compliance

    ledger_dir = tmp_path / "ledger"
    ledger_dir.mkdir()
    _write_synthetic_ledger(ledger_dir)
    (ledger_dir / "questions.yaml").write_text(
        yaml.safe_dump(
            {
                "questions": [
                    {
                        "question_id": "Q1",
                        "question": "Does Intervention X reduce outcome Y?",
                        "answer_status": "answered",
                        "claims": ["C1"],
                        "facts": ["F1"],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    ref_today = dt.date(2026, 6, 15)

    # 1. Patched entry WITHOUT ledger_targets or prose_only -> warning (ok=True non-strict, CLI --strict fails)
    warn_log = tmp_path / "patched_no_targets.yaml"
    warn_log.write_text(
        yaml.safe_dump(
            {
                "entries": [
                    {
                        "id": "LA-01",
                        "query": "Check recent benchmark.",
                        "date": "2026-06-10",
                        "backend": "edison",
                        "status": "patched",
                        "resolution_note": "Updated prose paragraph in Section 2.",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    res_warn = audit_lit_audit_compliance(warn_log, max_age_days=90, today=ref_today, ledger_dir=ledger_dir)
    assert res_warn["ok"] is True
    assert res_warn["counts"]["patched_missing_ledger_targets"] == 1
    assert any("ledger_targets" in w and "prose_only" in w for w in res_warn["warnings"])

    # 2. Patched entry WITH valid ledger_targets + evidence_quote AND prose_only entry -> 0 warnings, 0 errors
    good_log = tmp_path / "patched_propagated.yaml"
    good_log.write_text(
        yaml.safe_dump(
            {
                "entries": [
                    {
                        "id": "LA-01",
                        "query": "Check recent benchmark.",
                        "date": dt.date.today().isoformat(),
                        "backend": "edison",
                        "status": "patched",
                        "resolution_note": "Propagated 2026 trial rate into F1, C1, and Q1.",
                        "ledger_targets": ["F1", "C1", "Q1"],
                        "evidence_quote": "Table 2 reports pooled rate 9.8% (95% CI 8.1-11.5%).",
                    },
                    {
                        "id": "LA-02",
                        "query": "Check novelty phrasing in executive summary.",
                        "date": dt.date.today().isoformat(),
                        "backend": "manual_web",
                        "status": "patched",
                        "resolution_note": "Softened wording in intro paragraph.",
                        "prose_only": True,
                        "prose_only_rationale": "Only executive-summary prose wording changed; no ledger claims affected.",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    res_good = check_lit_audit_log(good_log, max_age_days=90, ledger_dir=ledger_dir)
    assert res_good["ok"] is True
    assert res_good["errors"] == []
    assert res_good["warnings"] == []
    assert res_good["counts"]["patched_with_ledger_targets"] == 1
    assert res_good["counts"]["patched_prose_only"] == 1
    assert res_good["counts"]["with_evidence_quote"] == 1
    assert cli_main(["lit-audit", "check", str(good_log), "--ledger", str(ledger_dir), "--strict"]) == 0
    capsys.readouterr()

    # 3. Unknown ledger_targets ID fails loudly when ledger_dir is provided (API + CLI + publish gate)
    bad_target_log = tmp_path / "bad_targets.yaml"
    bad_target_log.write_text(
        yaml.safe_dump(
            {
                "entries": [
                    {
                        "id": "LA-01",
                        "query": "Check benchmark.",
                        "date": dt.date.today().isoformat(),
                        "backend": "edison",
                        "status": "patched",
                        "resolution_note": "Claimed to update C999.",
                        "ledger_targets": ["C1", "C999_UNKNOWN"],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    res_bad = check_lit_audit_log(bad_target_log, max_age_days=90, ledger_dir=ledger_dir)
    assert res_bad["ok"] is False
    assert any("C999_UNKNOWN" in e for e in res_bad["errors"])
    assert cli_main(["lit-audit", "check", str(bad_target_log), "--ledger", str(ledger_dir)]) == 1
    capsys.readouterr()
    with pytest.raises(ValueError, match="C999_UNKNOWN"):
        publish_release(ledger_dir, tmp_path / "pub_fail_la", lit_audit_log_path=bad_target_log, strict_lit_audit=True)


def test_s5_bundle_byte_exact_crlf_extra_includes_complete_ledger_and_exclude_glob(tmp_path: Path) -> None:
    """S5 + complete ledger copy: byte-exact CRLF SHA-256 preservation, extra_includes, custom_charts & exclude_glob."""
    import hashlib
    from exoskeleton.bundle import build_bundle, verify_bundle

    ledger_dir = tmp_path / "ledger"
    ledger_dir.mkdir()
    _write_synthetic_ledger(ledger_dir)

    # Extra ledger files & custom_charts/ inside ledger_dir MUST all be copied automatically
    (ledger_dir / "questions.yaml").write_text(yaml.safe_dump({"questions": []}), encoding="utf-8")
    (ledger_dir / "lit_audit_log.yaml").write_text(yaml.safe_dump({"entries": []}), encoding="utf-8")
    (ledger_dir / "custom_meta.yaml").write_text(yaml.safe_dump({"tag": "v1.5"}), encoding="utf-8")
    (ledger_dir / "custom_charts").mkdir()
    (ledger_dir / "custom_charts" / "plot_bespoke.py").write_text("print('bespoke chart')\n", encoding="utf-8")

    study = ledger_dir / "sim-01"
    (study / "model").mkdir(parents=True)
    (study / "output").mkdir(parents=True)
    (study / "data_collected").mkdir(parents=True)
    (study / "model" / "reproduce.py").write_text("print('ok')\n", encoding="utf-8")
    (study / "output" / "scenarios.csv").write_text(
        "scenario,metric,point,ci_low,ci_high\r\narm_a,cost,100,80,120\r\n",
        encoding="utf-8",
    )

    # 1. Unmodified CRLF CSV (with BOM!) must preserve EXACT bytes and SHA-256
    crlf_csv = study / "data_collected" / "series_crlf.csv"
    crlf_bytes = b"\xef\xbb\xbfyear,value\r\n2021,12.5\r\n2022,14.0\r\n"
    crlf_csv.write_bytes(crlf_bytes)
    expected_sha = hashlib.sha256(crlf_bytes).hexdigest()

    # 2. CRLF file containing a local home path must scrub the path while preserving CRLF line endings
    crlf_scrub = study / "data_collected" / "notes_crlf.txt"
    crlf_scrub.write_bytes(b"Origin: /Users/tester/private_dir/file.csv\r\nLine2\r\n")

    # 3. Unsealed file targeted by --exclude-glob / exclude_patterns
    (study / "data_collected" / "unsealed_eval_split.csv").write_text("x,y\n1,2\n", encoding="utf-8")

    # 4. External provenance dirs & files to bundle via --include-path / extra_includes
    commissions_dir = tmp_path / "commissions"
    commissions_dir.mkdir()
    (commissions_dir / "task_brief_01.md").write_text("# Commission 01\nGeneric task brief.\n", encoding="utf-8")
    (commissions_dir / "unsealed_scratch.txt").write_text("Should be excluded by glob.\n", encoding="utf-8")

    audit_script = tmp_path / "verify_study.py"
    audit_script.write_text("# Audit script from /Users/tester/work\nprint('verified')\n", encoding="utf-8")

    lit_dir = tmp_path / "lit_outputs"
    lit_dir.mkdir()
    (lit_dir / "LA-01.json").write_text(json.dumps({"id": "LA-01", "ok": True}), encoding="utf-8")

    bundle_dir = tmp_path / "bundle_v15"
    res = build_bundle(
        ledger_dir,
        bundle_dir,
        extra_includes=[
            f"provenance/commissions={commissions_dir}",
            f"provenance/scripts={audit_script}",
            lit_dir,  # plain path -> provenance/lit_outputs
        ],
        exclude_patterns=["*unsealed*"],
        zip_output=False,
    )
    assert res["ok"] is True
    assert res["hygiene_ok"] is True

    # Byte-exact SHA-256 preservation on unmodified CRLF+BOM CSV!
    bundled_crlf = bundle_dir / "studies" / "sim-01" / "data_collected" / "series_crlf.csv"
    assert bundled_crlf.is_file()
    actual_bytes = bundled_crlf.read_bytes()
    assert actual_bytes == crlf_bytes
    assert hashlib.sha256(actual_bytes).hexdigest() == expected_sha

    # Scrubbed CRLF file scrubs local home path AND preserves \r\n!
    bundled_scrub = bundle_dir / "studies" / "sim-01" / "data_collected" / "notes_crlf.txt"
    scrub_bytes = bundled_scrub.read_bytes()
    assert b"/Users/" not in scrub_bytes
    assert b"<user_home>" in scrub_bytes
    assert b"\r\n" in scrub_bytes

    # Complete ledger directory copied (all .yaml files + custom_charts/)
    assert (bundle_dir / "synthesis" / "ledger" / "questions.yaml").is_file()
    assert (bundle_dir / "synthesis" / "ledger" / "lit_audit_log.yaml").is_file()
    assert (bundle_dir / "synthesis" / "ledger" / "custom_meta.yaml").is_file()
    assert (bundle_dir / "synthesis" / "ledger" / "custom_charts" / "plot_bespoke.py").is_file()

    # Extra includes present & glob-excluded files absent
    assert (bundle_dir / "provenance" / "commissions" / "task_brief_01.md").is_file()
    assert not (bundle_dir / "provenance" / "commissions" / "unsealed_scratch.txt").exists()
    assert (bundle_dir / "provenance" / "scripts" / "verify_study.py").is_file()
    assert "<user_home>" in (bundle_dir / "provenance" / "scripts" / "verify_study.py").read_text(encoding="utf-8")
    assert (bundle_dir / "provenance" / "lit_outputs" / "LA-01.json").is_file()
    assert not (bundle_dir / "studies" / "sim-01" / "data_collected" / "unsealed_eval_split.csv").exists()

    # MANIFEST.json records extra_includes + exclude_patterns, and verify_bundle passes 100%
    manifest = json.loads((bundle_dir / "MANIFEST.json").read_text(encoding="utf-8"))
    assert len(manifest["extra_includes"]) == 3
    assert manifest["hygiene"]["exclude_patterns"] == ["*unsealed*"]
    assert manifest["hygiene"]["excluded_by_reason"]["excluded_by_glob"] == 2
    assert "provenance/commissions/task_brief_01.md" in manifest["integrity"]["files"]
    assert "provenance/lit_outputs/LA-01.json" in manifest["integrity"]["files"]
    assert "synthesis/ledger/custom_charts/plot_bespoke.py" in manifest["integrity"]["files"]
    ver = verify_bundle(bundle_dir)
    assert ver["ok"] is True and ver["errors"] == []

    # CLI `exo bundle --include-path ... --exclude-glob ...` end-to-end
    cli_bundle = tmp_path / "cli_bundle_v15"
    rc = cli_main(
        [
            "bundle",
            str(ledger_dir),
            str(cli_bundle),
            "--include-path",
            f"provenance/commissions={commissions_dir}",
            "--include-path",
            str(audit_script),
            "--exclude-glob",
            "*unsealed*",
            "--no-zip",
        ]
    )
    assert rc == 0
    assert (cli_bundle / "provenance" / "commissions" / "task_brief_01.md").is_file()
    assert (cli_bundle / "provenance" / "verify_study.py").is_file()
    assert verify_bundle(cli_bundle)["ok"] is True


def test_v151_verify_ok_false_and_skipped_recheck_stay_quarantined(tmp_path: Path) -> None:
    """v1.5.1 regression: pre-recheck claim_review admit_scoped must NOT override verify_ok=False or SKIPPED recheck."""
    from exoskeleton.audit import (
        audit_scorecard_claim_review_consistency,
        audit_study_dir,
        is_study_quarantined,
    )

    study = tmp_path / "sim-stopped"
    (study / "output").mkdir(parents=True)
    (study / "v3_run_meta.json").write_text(
        json.dumps({"verify_ok": False, "status": "completed", "total_cost_usd": 42.0}),
        encoding="utf-8",
    )
    (study / "v3_verify_report.json").write_text(
        json.dumps({"ok": False, "hard_codes": ["HOLDOUT_LOOKS_MISMATCH"], "metrics": {}}),
        encoding="utf-8",
    )
    (study / "cross_model_critique.json").write_text(
        json.dumps(
            {
                "critical_issues": [
                    {"id": f"M-{i}", "severity": "HIGH", "decision_impact": "pivotal_magnitude"}
                    for i in range(5)
                ]
            }
        ),
        encoding="utf-8",
    )
    (study / "output" / "claim_review.json").write_text(
        json.dumps(
            {
                "study_admission": "admit_scoped",
                "recheck_verdict": "SKIPPED",
                "open_pivotal_fixable": [f"f-{i}" for i in range(13)],
                "findings": [
                    {"id": f"f-{i}", "severity": "HIGH", "status": "open"} for i in range(16)
                ],
                "claim_tiers": {"c1": "exploratory_withheld", "c2": "directional_conditional"},
            }
        ),
        encoding="utf-8",
    )

    aud = audit_study_dir(study, study_id="sim-stopped")
    # Must stay quarantined despite stale pre-recheck admit_scoped
    assert aud["study_admission"] == "exploratory_withheld"
    assert is_study_quarantined(aud) is True
    # Must prefer claim_review open_pivotal_fixable (13) over partial cross_model_critique (5)
    assert aud["open_pivotal_count"] == 13
    assert aud["run_open_pivotal_fixable_count"] == 13
    assert aud["run_recheck_verdict"] == "SKIPPED"

    # Scorecard matching open_pivotal_fixable (13*) emits 0 warnings; stale count (5) still warns!
    brief_ok = "| Study | Open Pivotal |\n| --- | --- |\n| `sim-stopped` | **13*** |\n"
    brief_stale = "| Study | Open Pivotal |\n| --- | --- |\n| `sim-stopped` | 5 |\n"
    assert audit_scorecard_claim_review_consistency({}, {"sim-stopped": aud}, brief_md=brief_ok) == []
    stale_warns = audit_scorecard_claim_review_consistency({}, {"sim-stopped": aud}, brief_md=brief_stale)
    assert len(stale_warns) == 1
    assert stale_warns[0]["reported_count"] == 5









