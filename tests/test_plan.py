"""Synthetic unit tests for `exoskeleton plan` and live-web CLI enforcement."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

import pytest
import yaml

from exoskeleton.cli import main as cli_main
from exoskeleton.plan import (
    PlanConfig,
    PlanStageCall,
    build_plan_cli_command,
    format_roadmap_markdown,
    run_epistemic_plan,
    validate_next_steps,
)
from exoskeleton.publish import publish_release
from exoskeleton.review import CriticSpec, _build_cli_command


def _write_synthetic_ledger(ledger_dir: Path) -> None:
    ledger_dir.mkdir(parents=True, exist_ok=True)
    (ledger_dir / "facts.yaml").write_text(
        yaml.safe_dump(
            {
                "facts": [
                    {
                        "id": "F01",
                        "statement": "Peak load variance = 2.4x across northern vs southern districts (Synthetic Grid Census 2025).",
                        "value": 2.4,
                    }
                ]
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    (ledger_dir / "studies.yaml").write_text(
        yaml.safe_dump(
            {
                "studies": [
                    {
                        "study_id": "grid-01",
                        "wave": "w1",
                        "path": "/tmp/nonexistent_synthetic_study",
                        "status": "completed",
                    }
                ]
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    (ledger_dir / "claims.yaml").write_text(
        yaml.safe_dump(
            {
                "claims": [
                    {
                        "claim_id": "C01",
                        "theme": "Storage Allocation",
                        "origin_tag": "new_model_inference",
                        "tier": "directional_conditional",
                        "claim": "Battery dispatch beats peaker turbines under shared $100M annual caps.",
                        "supported_by_facts": ["F01"],
                        "supported_by_studies": ["grid-01"],
                    }
                ]
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    (ledger_dir / "critiques.yaml").write_text(
        yaml.safe_dump(
            {
                "critiques": [
                    {
                        "critique_id": "CR01",
                        "targets": ["C01"],
                        "severity": "pivotal",
                        "status": "open",
                        "summary": "Two models diverge 8x on battery degradation cost due to uncoupled cycle accounting.",
                    }
                ]
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    (ledger_dir / "notes.yaml").write_text(
        yaml.safe_dump(
            {
                "notes": [
                    {
                        "note_id": "Q01",
                        "author": "logic_auditor",
                        "kind": "data_need",
                        "targets": ["C01"],
                        "text": "What is real transformer failure rate during summer heat waves?",
                    }
                ]
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )


def test_web_cli_flags_enforced_for_review_and_plan() -> None:
    """Web-enabled calls explicitly activate live web tools on Claude and Codex; closed calls block them."""
    claude_web = _build_cli_command(CriticSpec(name="c1", provider="claude", role="literature_scout", allow_web=True))
    assert "--tools=WebSearch,WebFetch" in claude_web
    assert "--allowedTools=WebSearch,WebFetch" in claude_web
    assert any("Write,Edit,Bash" in tok and "WebSearch" not in tok for tok in claude_web)

    claude_closed = _build_cli_command(CriticSpec(name="c2", provider="claude", role="contrarian", allow_web=False))
    assert "--tools=WebSearch,WebFetch" not in claude_closed
    assert any("WebSearch" in tok for tok in claude_closed)

    plan_codex_web = build_plan_cli_command(
        PlanStageCall(stage="lookup_resolver", step_id="L01", provider="codex", model=None, allow_web=True, timeout_s=60)
    )
    assert "--search" in plan_codex_web and "exec" in plan_codex_web

    plan_claude_web = build_plan_cli_command(
        PlanStageCall(stage="lookup_resolver", step_id="L01", provider="claude", model="claude-sonnet-4-6", allow_web=True, timeout_s=60)
    )
    assert "--tools=WebSearch,WebFetch" in plan_claude_web
    assert "--allowedTools=WebSearch,WebFetch" in plan_claude_web


def test_validate_next_steps_enforces_epistemic_justifications() -> None:
    """In silico items require why_modelable/decision_flipped; empirical items require why_non_modelable/decision_gate."""
    bad_doc = {
        "in_silico_experiments": [{"id": "E01", "priority": "P0", "title": "Bad"}],
        "empirical_measurements": [{"id": "M01", "priority": "P0", "title": "Bad"}],
    }
    errs = validate_next_steps(bad_doc)
    assert any("why_modelable" in e for e in errs)
    assert any("decision_flipped" in e for e in errs)
    assert any("why_non_modelable" in e for e in errs)
    assert any("decision_gate" in e for e in errs)


def test_run_epistemic_plan_end_to_end_with_skeptic_split_and_publish(tmp_path: Path) -> None:
    """Full 3-stage Planner -> Live Resolver -> Skeptic pipeline runs, checkpoints, validates, and integrates into publish."""
    ledger_dir = tmp_path / "ledger"
    _write_synthetic_ledger(ledger_dir)
    out_dir = tmp_path / "plan_out"

    seen_calls: list[PlanStageCall] = []

    def fake_provider(prompt: str, call: PlanStageCall) -> str:
        seen_calls.append(call)
        if call.stage == "planner":
            assert not call.allow_web
            return "```json\n" + json.dumps(
                {
                    "epistemic_diagnosis": "Grid models bound dispatch dynamics well once cycle accounting matches, but heat-wave failure rates are unidentifiable from historical averages.",
                    "existing_data_lookups": [
                        {
                            "id": "L01",
                            "title": "Check published utility tender prices for LFP batteries",
                            "targets": ["C01"],
                            "exact_question": "What is the 2025 utility-scale 4-hour LFP battery pack price ($/kWh)?",
                            "where_to_look": "Public energy agency 2025 benchmark reports",
                            "decision_impact": "Bounds capex prior before next dispatch simulation.",
                        }
                    ],
                    "in_silico_experiments": [
                        {
                            "id": "E01",
                            "priority": "P0",
                            "title": "Unified cycle-accounting battery dispatch under $100M cap",
                            "targets": ["C01", "CR01"],
                            "why_modelable": "Historical load curves and published capex bound inputs; the 8x gap is purely an internal cycle-accounting bug.",
                            "contradiction_or_gap_resolved": "Resolves CR01 8x degradation gap under one shared annual cap.",
                            "design_spec": {
                                "max_levers": 3,
                                "levers": ["4-hour LFP storage", "Demand response", "Peaker retrofit"],
                                "status_quo_comparator": "Current grid dispatch + announced 2025 tariff schedule",
                                "observation_process_layer": "Explicit weather-normalized demand shock term",
                                "engineering_guardrails": ["dispatched_mwh == billed_mwh", "shared contract"],
                            },
                            "decision_flipped": "Whether storage retains >$15M net benefit above $180/kWh installed.",
                        }
                    ],
                    "empirical_measurements": [
                        {
                            "id": "M01",
                            "priority": "P0",
                            "title": "Summer heat-wave transformer failure telemetry audit",
                            "targets": ["Q01"],
                            "why_non_modelable": "Holdouts missed extreme-heat outages because zero historical sensors measured >45C oil temperature.",
                            "study_design": "Instrument 120 feeder transformers across 2 northern districts for one summer.",
                            "decision_gate": ">=4% forced outage rate triggers mandatory thermal derating.",
                            "policy_lever_unlocked": "Feeder upgrade capital allocation.",
                        }
                    ],
                    "do_not_model": [
                        {
                            "idea": "100% immediate national peaker shutdown in Year 1",
                            "why_rejected": "Strawman comparator no grid operator proposes.",
                        }
                    ],
                }
            ) + "\n```"

        if call.stage == "lookup_resolver":
            assert call.allow_web
            return "```json\n" + json.dumps(
                {
                    "id": "L01",
                    "status": "resolved",
                    "finding": "2025 benchmark utility-scale LFP pack price averaged $115/kWh (range $95-$140/kWh).",
                    "sources": ["https://example.org/energy-benchmark-2025"],
                    "escalate_to": "none",
                    "impact_on_plan": "Anchors E01 capex prior tightly to $95-$140/kWh.",
                }
            ) + "\n```"

        if call.stage == "skeptic":
            assert not call.allow_web
            return "```json\n" + json.dumps(
                {
                    "skeptic_reflection": "Tightened E01 capex range using Stage 2 live lookup L01; M01 correctly stays non-modelable.",
                    "item_verdicts": [
                        {"item_id": "L01", "verdict": "approve", "rationale": "Resolved with primary 2025 benchmark."},
                        {"item_id": "E01", "verdict": "revise", "rationale": "Pin capex sweep to verified $95-$140/kWh."},
                        {"item_id": "M01", "verdict": "approve", "rationale": "Genuine sensor-absence identifiability wall."},
                    ],
                    "final_plan": {
                        "epistemic_diagnosis": "Dispatch dynamics are cleanly modelable once cycle accounting is unified; >45C transformer failure requires direct telemetry.",
                        "existing_data_lookups": [
                            {
                                "id": "L01",
                                "title": "Check published utility tender prices for LFP batteries",
                                "targets": ["C01"],
                                "exact_question": "What is the 2025 utility-scale 4-hour LFP battery pack price ($/kWh)?",
                                "status": "resolved",
                                "finding": "2025 benchmark averaged $115/kWh ($95-$140/kWh).",
                                "sources": ["https://example.org/energy-benchmark-2025"],
                                "impact_on_plan": "Pins E01 capex prior.",
                            }
                        ],
                        "in_silico_experiments": [
                            {
                                "id": "E01",
                                "priority": "P0",
                                "title": "Unified cycle-accounting battery dispatch under $100M cap",
                                "targets": ["C01", "CR01"],
                                "why_modelable": "Bounded by historical load + verified $95-$140/kWh LFP costs; 8x gap is internal accounting.",
                                "contradiction_or_gap_resolved": "Resolves CR01 8x degradation gap under one shared annual cap.",
                                "design_spec": {
                                    "max_levers": 3,
                                    "levers": ["4-hour LFP storage ($95-$140/kWh)", "Demand response", "Peaker retrofit"],
                                    "status_quo_comparator": "Current grid dispatch + announced 2025 tariff schedule",
                                    "observation_process_layer": "Weather-normalized demand shock term",
                                    "engineering_guardrails": ["dispatched_mwh == billed_mwh"],
                                },
                                "decision_flipped": "Storage net benefit >$15M/yr across $95-$140/kWh.",
                            }
                        ],
                        "empirical_measurements": [
                            {
                                "id": "M01",
                                "priority": "P0",
                                "title": "Summer heat-wave transformer failure telemetry audit",
                                "targets": ["Q01"],
                                "why_non_modelable": "Zero historical sensors measured >45C oil temperature.",
                                "study_design": "Instrument 120 feeder transformers across 2 districts for one summer.",
                                "decision_gate": ">=4% forced outage rate triggers mandatory thermal derating.",
                                "policy_lever_unlocked": "Feeder upgrade capital allocation.",
                            }
                        ],
                        "do_not_model": [
                            {
                                "idea": "100% immediate national peaker shutdown in Year 1",
                                "why_rejected": "Strawman comparator no grid operator proposes.",
                            }
                        ],
                    },
                }
            ) + "\n```"

        raise AssertionError(f"Unexpected stage: {call.stage}")

    res = run_epistemic_plan(
        ledger_dir,
        out_dir,
        config=PlanConfig(planner_provider="claude", resolver_provider="codex", skeptic_provider="codex"),
        provider_fn=fake_provider,
    )
    assert res.ok is True
    assert res.n_lookups == 1 and res.n_lookups_resolved == 1
    assert res.n_in_silico == 1 and res.n_empirical == 1 and res.n_do_not_model == 1
    assert res.skeptic_verdict_counts == {"approve": 2, "revise": 1}
    assert res.next_steps_path.is_file() and res.roadmap_md_path.is_file()
    md = res.roadmap_md_path.read_text(encoding="utf-8")
    assert "Modelable *In Silico* Experiments" in md
    assert "Non-Modelable Real-World Measurements" in md
    assert "Skeptic Audit Log" in md
    assert len(seen_calls) == 3

    # Resume uses checkpoints without invoking providers again
    res2 = run_epistemic_plan(
        ledger_dir,
        out_dir,
        config=PlanConfig(planner_provider="claude", resolver_provider="codex", skeptic_provider="codex", resume=True),
        provider_fn=lambda _p, _c: (_ for _ in ()).throw(AssertionError("Should resume from checkpoint")),
    )
    assert res2.ok is True

    # Publish integrates --next-steps into release directory and ZIP
    rel_dir = tmp_path / "release"
    zip_out = tmp_path / "release.zip"
    pub = publish_release(
        ledger_dir,
        rel_dir,
        next_steps_path=res.next_steps_path,
        zip_out=zip_out,
    )
    assert pub["roadmap_md"] is not None and Path(pub["roadmap_md"]).is_file()
    with zipfile.ZipFile(zip_out) as zf:
        assert "RESEARCH_ROADMAP.md" in zf.namelist()


def test_cli_plan_wires_cross_family_defaults(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """CLI `exoskeleton plan` picks cross-family skeptic default and clears claude model for non-claude providers."""
    ledger_dir = tmp_path / "ledger"
    _write_synthetic_ledger(ledger_dir)
    out_dir = tmp_path / "cli_plan_out"
    captured: dict[str, Any] = {}

    def fake_run(ldir, odir, *, config, **kwargs):
        captured["config"] = config
        ns = Path(odir) / "next_steps.yaml"
        rm = Path(odir) / "RESEARCH_ROADMAP.md"
        tr = Path(odir) / "plan_trace.json"
        from exoskeleton.plan import PlanResult

        return PlanResult(ok=True, out_dir=Path(odir), next_steps_path=ns, roadmap_md_path=rm, trace_path=tr)

    monkeypatch.setattr("exoskeleton.cli.run_epistemic_plan", fake_run)
    rc = cli_main(["plan", str(ledger_dir), str(out_dir), "--planner-provider", "codex", "--no-resolve-lookups"])
    assert rc == 0
    cfg: PlanConfig = captured["config"]
    assert cfg.planner_provider == "codex" and cfg.planner_model is None
    assert cfg.skeptic_provider == "claude" and cfg.skeptic_model == "claude-sonnet-4-6"
    assert cfg.resolve_lookups is False


def test_skeptic_compact_delta_merge_splits_and_demotes() -> None:
    """Compact Stage-3 delta output merges approve/revise/split/demote_to_empirical/additions deterministically."""
    from exoskeleton.plan import _apply_skeptic_deltas

    base = {
        "epistemic_diagnosis": "Initial diagnosis.",
        "existing_data_lookups": [{"id": "L01", "exact_question": "Q1", "status": "resolved"}],
        "in_silico_experiments": [
            {"id": "E01", "priority": "P0", "title": "Overloaded run", "why_modelable": "W", "decision_flipped": "D"},
            {"id": "E02", "priority": "P1", "title": "Actually unidentifiable", "why_modelable": "W2", "decision_flipped": "D2"},
        ],
        "empirical_measurements": [],
        "do_not_model": [],
    }
    skeptic = {
        "epistemic_diagnosis_update": "Updated diagnosis.",
        "item_verdicts": [
            {"item_id": "L01", "verdict": "approve", "rationale": "Solid."},
            {
                "item_id": "E01",
                "verdict": "split",
                "rationale": "Fused two engines.",
                "split_items": [
                    {"id": "E01a", "priority": "P0", "title": "Engine A", "why_modelable": "WA", "decision_flipped": "DA"},
                    {"id": "E01b", "priority": "P1", "title": "Engine B", "why_modelable": "WB", "decision_flipped": "DB"},
                ],
            },
            {
                "item_id": "E02",
                "verdict": "demote_to_empirical",
                "rationale": "Requires field measurement.",
                "revised_item": {
                    "id": "M01",
                    "priority": "P1",
                    "title": "Field audit",
                    "why_non_modelable": "Zero local data.",
                    "study_design": "500 participants.",
                    "decision_gate": ">=80% accuracy.",
                    "policy_lever_unlocked": "Scale-up.",
                },
            },
        ],
        "additions": {"do_not_model": [{"idea": "Strawman X", "why_rejected": "Not proposed."}]},
    }
    out = _apply_skeptic_deltas(base, skeptic)
    assert out["epistemic_diagnosis"] == "Updated diagnosis."
    assert [x["id"] for x in out["in_silico_experiments"]] == ["E01a", "E01b"]
    assert [x["id"] for x in out["empirical_measurements"]] == ["M01"]
    assert len(out["do_not_model"]) == 1
    assert validate_next_steps(out) == []

