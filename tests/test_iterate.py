"""Purely synthetic unit tests for Hybrid C+D iterative synthesis (`exoskeleton.iterate`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from exoskeleton.cli import main as cli_main
from exoskeleton.iterate import (
    IterateConfig,
    StageCall,
    apply_patch_plan_to_ledger,
    build_iterate_cli_command,
    collect_evidence_receipts,
    extract_json_object,
    find_dropped_receipts,
    resolve_final_patch_plan,
    run_hybrid_iteration,
)
from exoskeleton.ledger import load_ledger, validate_ledger


def _write_synthetic_project(root: Path) -> tuple[Path, Path]:
    ledger_dir = root / "ledger"
    studies_root = root / "studies"
    ledger_dir.mkdir(parents=True)
    (studies_root / "sim-01" / "model").mkdir(parents=True)
    (studies_root / "sim-01" / "output").mkdir(parents=True)

    (studies_root / "sim-01" / "model" / "reproduce.py").write_text(
        "cost_net = 125.0  # already subtracts baseline supplies\n"
        "double_disc = 0.8 * 0.8 * unit_cost\n",
        encoding="utf-8",
    )

    (ledger_dir / "facts.yaml").write_text(
        yaml.safe_dump(
            {
                "facts": [
                    {"id": "F1", "statement": "Synthetic primary anchor A = 10.0.", "ci_low": 8.0, "ci_high": 12.0},
                ]
            }
        ),
        encoding="utf-8",
    )
    (ledger_dir / "studies.yaml").write_text(
        yaml.safe_dump({"studies": [{"study_id": "sim-01", "wave": "w1", "path": "sim-01"}]}),
        encoding="utf-8",
    )
    (ledger_dir / "claims.yaml").write_text(
        yaml.safe_dump(
            {
                "claims": [
                    {
                        "claim_id": "C1",
                        "headline": "Synthetic intervention X costs $140/unit.",
                        "claim": "Intervention X requires $140/unit under baseline assumptions.",
                        "tier": "high_confidence",
                        "supported_by_facts": ["F1"],
                        "supported_by_studies": ["sim-01"],
                        "custom_meta": "keep_me",
                    },
                    {
                        "claim_id": "C2",
                        "headline": "Intervention Y outperforms Z.",
                        "claim": "Model-only estimate says Y beats Z at $200/unit.",
                        "tier": "directional_conditional",
                        "supported_by_studies": ["sim-01"],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    (ledger_dir / "critiques.yaml").write_text(yaml.safe_dump({"critiques": []}), encoding="utf-8")
    (ledger_dir / "notes.yaml").write_text(yaml.safe_dump({"notes": []}), encoding="utf-8")
    return ledger_dir, studies_root


def test_build_iterate_cli_command_sandbox_modes(tmp_path: Path) -> None:
    c_closed = build_iterate_cli_command(
        StageCall("triage", "r1_triage", "codex", None, None, 120, "medium")
    )
    assert "codex" in c_closed and "--sandbox" in c_closed and "read-only" in c_closed
    assert "model_reasoning_effort=medium" in c_closed

    cl_closed = build_iterate_cli_command(
        StageCall("patcher", "r1_patch", "claude", "claude-sonnet-4-6", None, 120, "low")
    )
    assert any("Read,Glob,Grep" in tok for tok in cl_closed)
    assert "--effort" in cl_closed and "low" in cl_closed

    cl_ro = build_iterate_cli_command(
        StageCall("investigator", "r1_inv", "claude", "claude-sonnet-4-6", tmp_path, 120, "medium")
    )
    disallowed_arg = next(tok for tok in cl_ro if tok.startswith("--disallowedTools="))
    assert "Write,Edit,Bash" in disallowed_arg
    assert "Read" not in disallowed_arg


def test_extract_json_object_and_receipt_drop_detection() -> None:
    parsed, err = extract_json_object('Some preamble\n```json\n{"a": 1}\n```\ntrailing')
    assert err is None and parsed == {"a": 1}

    bad, err2 = extract_json_object("plain prose without json")
    assert bad is None and err2 is not None

    receipts = collect_evidence_receipts(
        {"direct_fixes": [{"severity": "pivotal", "targets": ["C1"], "summary": "Fix A", "evidence_basis": "F1"}]},
        [
            {
                "ticket_id": "T1",
                "status": "verified",
                "findings": [
                    {
                        "severity": "pivotal",
                        "targets": ["C1"],
                        "summary": "Code bug B",
                        "receipt": "sim-01/model/reproduce.py:L1",
                    }
                ],
            },
            {
                "ticket_id": "T2",
                "status": "refuted",
                "findings": [{"severity": "pivotal", "targets": ["C2"], "summary": "Ignore refuted"}],
            },
        ],
    )
    assert [r["receipt_id"] for r in receipts] == ["R-D1", "R-T1-1"]

    dropped = find_dropped_receipts(
        receipts,
        {"claim_patches": [{"patch_id": "P1", "claim_id": "C1", "fields": {}, "receipt_ids": ["R-D1"]}]},
    )
    assert dropped == ["R-T1-1"]


def test_hybrid_loop_retraction_drop_recovery_and_checkpoint_resume(tmp_path: Path) -> None:
    ledger_dir, studies_root = _write_synthetic_project(tmp_path)
    out_dir = tmp_path / "iter_out"
    calls_seen: list[str] = []

    def mock_runner(prompt: str, call: StageCall) -> str:
        calls_seen.append(call.step_id)
        if call.stage == "triage":
            assert call.read_only_root is None
            return "```json\n" + json.dumps(
                {
                    "direct_fixes": [
                        {
                            "severity": "non_pivotal",
                            "targets": ["C1"],
                            "summary": "Headline rounds $125/unit incorrectly to $140/unit.",
                            "evidence_basis": "F1 baseline",
                            "suggested_fix": "Update C1 headline to $125/unit.",
                        }
                    ],
                    "tickets": [
                        {
                            "id": "T1",
                            "targets": ["C1", "sim-01"],
                            "study_dirs": ["sim-01"],
                            "question": "Check whether sim-01 net cost is $125 or $140.",
                            "files_to_inspect": ["sim-01/model/reproduce.py"],
                            "why_pivotal": "Changes budget requirement.",
                        }
                    ],
                }
            ) + "\n```"

        if call.stage == "investigator":
            assert call.read_only_root == studies_root.resolve()
            return "```json\n" + json.dumps(
                {
                    "ticket_id": "T1",
                    "status": "verified",
                    "findings": [
                        {
                            "severity": "non_pivotal",
                            "targets": ["C1"],
                            "summary": "Verified cost_net = 125.0 directly in reproduce.py.",
                            "receipt": "sim-01/model/reproduce.py:L1 (cost_net = 125.0)",
                            "suggested_patch": "Set C1 headline and claim to $125/unit.",
                        }
                    ],
                }
            ) + "\n```"

        if call.stage == "wildcard":
            assert call.read_only_root == studies_root.resolve()
            return "```json\n" + json.dumps(
                {
                    "ticket_id": "W1",
                    "status": "verified",
                    "findings": [
                        {
                            "severity": "non_pivotal",
                            "targets": ["C2", "sim-01"],
                            "summary": "Double-discount bug (0.8 * 0.8) in reproduce.py.",
                            "receipt": "sim-01/model/reproduce.py:L2 (double_disc = 0.8 * 0.8 * unit_cost)",
                            "suggested_patch": "Add non-pivotal critique noting cost floor.",
                        },
                        {
                            "severity": "non_pivotal",
                            "targets": ["C2"],
                            "summary": "False positive: misread unit cost as $999.",
                            "receipt": "sim-01/model/reproduce.py:L2",
                            "suggested_patch": "Overwrite C2 to $999/unit.",
                        },
                    ],
                }
            ) + "\n```"

        if call.stage == "patcher":
            # Intentionally OMIT R-W1-1 (simulate compression drop!) while proposing false-positive P2
            assert call.read_only_root is None
            return "```json\n" + json.dumps(
                {
                    "claim_patches": [
                        {
                            "patch_id": "P1",
                            "claim_id": "C1",
                            "fields": {
                                "headline": "Synthetic intervention X costs $125/unit.",
                                "claim": "Intervention X requires $125/unit (reproduce.py:L1).",
                            },
                            "receipt_ids": ["R-D1", "R-T1-1"],
                            "rationale": "Exact net cost verified in code.",
                        },
                        {
                            "patch_id": "P2",
                            "claim_id": "C2",
                            "fields": {"claim": "Erroneously overwritten to $999/unit."},
                            "receipt_ids": ["R-W1-2"],
                            "rationale": "From wildcard specialist.",
                        },
                    ],
                    "new_critiques": [],
                    "critique_updates": [],
                    "new_notes": [],
                    "explicitly_rejected": [],
                }
            ) + "\n```"

        if call.stage == "gatekeeper":
            assert call.read_only_root == studies_root.resolve()
            # Gatekeeper MUST see R-W1-1 flagged in SILENTLY DROPPED RECEIPTS!
            assert "R-W1-1" in prompt
            return "```json\n" + json.dumps(
                {
                    "overall_verdict": "pass_with_revisions",
                    "patch_verdicts": [
                        {
                            "patch_id": "P1",
                            "verdict": "approve",
                            "verification_receipt": "sim-01/model/reproduce.py:L1",
                            "reason": "Confirmed cost_net = 125.0.",
                        },
                        {
                            "patch_id": "P2",
                            "verdict": "reject",
                            "verification_receipt": "sim-01/model/reproduce.py:L2",
                            "reason": "Specialist hallucinated $999/unit; no such number in code.",
                        },
                    ],
                    "restored_patches": [
                        {
                            "patch_type": "new_critique",
                            "payload": {
                                "targets": ["C2", "sim-01"],
                                "severity": "non_pivotal",
                                "status": "open",
                                "summary": "Double-discount (0.8 * 0.8) makes modeled cost a lower bound.",
                                "evidence_basis": "sim-01/model/reproduce.py:L2",
                            },
                            "receipt_ids": ["R-W1-1"],
                            "reason": "Restoring verified code bug dropped by patcher.",
                        }
                    ],
                    "retracted_findings": [
                        {
                            "patch_id": "P2",
                            "receipt_id": "R-W1-2",
                            "refutation_receipt": "sim-01/model/reproduce.py:L2",
                            "summary": "Retracted false $999/unit claim.",
                        }
                    ],
                    "residual_risks": [],
                }
            ) + "\n```"

        raise AssertionError(f"Unexpected stage: {call}")

    # Run 1: Dry-run (default apply=False)
    res_dry = run_hybrid_iteration(
        ledger_dir,
        studies_root,
        out_dir,
        config=IterateConfig(apply=False, resume=True),
        runner_override=mock_runner,
    )
    assert res_dry.ok is True
    assert res_dry.applied is False
    assert res_dry.overall_verdict == "pass_with_revisions"
    assert res_dry.receipt_count == 4
    assert res_dry.dropped_receipt_ids == ["R-W1-1"]
    assert res_dry.approved_patches == 1
    assert res_dry.rejected_patches == 1
    assert res_dry.restored_patches == 1
    assert res_dry.report_path.exists() and res_dry.plan_path.exists()
    assert "Retracted false $999/unit claim" in res_dry.report_path.read_text(encoding="utf-8")

    # Disk ledger MUST be untouched after dry-run
    untouched = load_ledger(ledger_dir)
    assert "$140/unit" in untouched["claims"]["C1"]["headline"]
    assert len(untouched["critiques"]) == 0

    # Run 2: Resume=True, Apply=True -> ZERO model calls re-invoked, atomic commit succeeds!
    calls_seen.clear()
    res_apply = run_hybrid_iteration(
        ledger_dir,
        studies_root,
        out_dir,
        config=IterateConfig(apply=True, resume=True),
        runner_override=mock_runner,
    )
    assert calls_seen == []
    assert res_apply.ok is True and res_apply.applied is True

    updated = load_ledger(ledger_dir)
    assert validate_ledger(updated) == []
    assert "$125/unit" in updated["claims"]["C1"]["headline"]
    assert updated["claims"]["C1"]["custom_meta"] == "keep_me"  # Untouched key preserved
    assert updated["claims"]["C1"]["iteration_receipts"] == ["R-D1", "R-T1-1"]
    assert "$999" not in updated["claims"]["C2"]["claim"]  # False positive P2 was rejected!
    assert len(updated["critiques"]) == 1  # Restored R-W1-1 critique committed cleanly


def test_validation_gate_blocks_unsafe_commit(tmp_path: Path) -> None:
    ledger_dir, _ = _write_synthetic_project(tmp_path)
    # Propose an open pivotal critique targeting high_confidence claim C1 without downgrading C1
    unsafe_plan: dict[str, Any] = {
        "counts": {"approved": 1, "revised": 0, "rejected": 0, "restored": 0},
        "claim_patches": [{"claim_id": "C99_TYPO", "fields": {"headline": "bad"}}],
        "new_critiques": [
            {
                "targets": ["C1"],
                "severity": "pivotal",
                "status": "open",
                "summary": "Unresolved pivotal defect on high_confidence claim.",
                "evidence_basis": "sim-01/model/reproduce.py:L1",
            }
        ],
        "critique_updates": [],
        "new_notes": [],
    }
    ok, errs, _ = apply_patch_plan_to_ledger(ledger_dir, unsafe_plan, dry_run=False)
    assert ok is False
    assert any("C99_TYPO" in e for e in errs)
    assert any("high_confidence" in e for e in errs)

    # Disk must remain completely untouched
    after = load_ledger(ledger_dir)
    assert len(after["critiques"]) == 0


def test_multi_round_runs_second_round_only_on_needs_attention(tmp_path: Path) -> None:
    ledger_dir, studies_root = _write_synthetic_project(tmp_path)
    out_dir = tmp_path / "iter_multi"
    rounds_seen: list[str] = []

    def multi_runner(prompt: str, call: StageCall) -> str:
        rounds_seen.append(call.step_id)
        if call.step_id == "r1_stage1a_triage":
            return json.dumps(
                {
                    "direct_fixes": [
                        {
                            "severity": "non_pivotal",
                            "targets": ["C1"],
                            "summary": "Round 1 tweak.",
                            "evidence_basis": "F1",
                            "suggested_fix": "Fix C1.",
                        }
                    ],
                    "tickets": [],
                }
            )
        if call.step_id == "r1_stage1c_patch_proposal":
            return json.dumps(
                {
                    "claim_patches": [
                        {
                            "patch_id": "P1",
                            "claim_id": "C1",
                            "fields": {"headline": "Round 1 updated headline."},
                            "receipt_ids": ["R-D1"],
                            "rationale": "Round 1 fix.",
                        }
                    ],
                    "new_critiques": [],
                    "critique_updates": [],
                    "new_notes": [],
                    "explicitly_rejected": [],
                }
            )
        if call.step_id == "r1_stage2_gatekeeper":
            return json.dumps(
                {
                    "overall_verdict": "needs_attention",
                    "patch_verdicts": [{"patch_id": "P1", "verdict": "approve", "verification_receipt": "F1"}],
                    "restored_patches": [],
                    "retracted_findings": [],
                    "residual_risks": ["Check secondary sensitivity table in Round 2."],
                }
            )
        if call.step_id == "r2_stage1a_triage":
            assert "Check secondary sensitivity table in Round 2." in prompt
            return json.dumps({"direct_fixes": [], "tickets": []})
        raise AssertionError(f"Unexpected call: {call.step_id}")

    res = run_hybrid_iteration(
        ledger_dir,
        studies_root,
        out_dir,
        config=IterateConfig(include_wildcard=False, max_rounds=2, apply=False),
        runner_override=multi_runner,
    )
    assert res.ok is True
    assert res.rounds_completed == 2
    assert "r2_stage1a_triage" in rounds_seen


def test_resolve_final_patch_plan_revise_merges_fields() -> None:
    proposal = {
        "claim_patches": [
            {
                "patch_id": "P1",
                "claim_id": "C1",
                "fields": {"headline": "Wrong unit ($20 device).", "caveats": "Keep caveat."},
                "receipt_ids": ["R-T1-1"],
            }
        ]
    }
    gatekeeper = {
        "patch_verdicts": [
            {
                "patch_id": "P1",
                "verdict": "revise",
                "verification_receipt": "sim-01/output/report.md:L10",
                "revised_fields": {"headline": "Exact unit ($20 course)."},
            }
        ]
    }
    plan = resolve_final_patch_plan(proposal, gatekeeper)
    assert plan["counts"] == {
        "approved": 0,
        "revised": 1,
        "rejected": 0,
        "missing_verdict_rejected": 0,
        "restored": 0,
    }
    assert plan["missing_verdict_rejected"] == 0
    assert plan["missing_verdict_patch_ids"] == []
    fields = plan["claim_patches"][0]["fields"]
    assert fields["headline"] == "Exact unit ($20 course)."
    assert fields["caveats"] == "Keep caveat."


def test_resolve_final_patch_plan_fail_closed_on_missing_or_invalid_verdicts(tmp_path: Path) -> None:
    """Missing or invalid gatekeeper verdicts MUST fail closed (rejected), never default to approve."""
    proposal = {
        "claim_patches": [
            {"patch_id": "P-OK", "claim_id": "C1", "fields": {"headline": "Approved update."}},
            {"patch_id": "P-MISSING", "claim_id": "C1", "fields": {"headline": "Omitted by gatekeeper."}},
            {"patch_id": "P-NULL", "claim_id": "C2", "fields": {"headline": "Null verdict."}},
            {"patch_id": "P-EMPTY", "claim_id": "C2", "fields": {"headline": "Blank verdict."}},
            {"patch_id": "P-BOGUS", "claim_id": "C2", "fields": {"headline": "Unknown verdict string."}},
            {"patch_id": "P-BOOL", "claim_id": "C2", "fields": {"headline": "Boolean verdict."}},
            {"patch_id": "P-REJ", "claim_id": "C2", "fields": {"headline": "Explicitly rejected."}},
        ]
    }
    gatekeeper = {
        "patch_verdicts": [
            {"patch_id": "P-OK", "verdict": "approve", "verification_receipt": "sim-01/model/reproduce.py:L1"},
            {"patch_id": "P-NULL", "verdict": None},
            {"patch_id": "P-EMPTY", "verdict": "   "},
            {"patch_id": "P-BOGUS", "verdict": "maybe"},
            {"patch_id": "P-BOOL", "verdict": True},
            {"patch_id": "P-REJ", "verdict": "reject"},
        ]
    }
    plan = resolve_final_patch_plan(proposal, gatekeeper)
    assert plan["counts"] == {
        "approved": 1,
        "revised": 0,
        "rejected": 6,
        "missing_verdict_rejected": 5,
        "restored": 0,
    }
    assert plan["missing_verdict_rejected"] == 5
    assert plan["missing_verdict_patch_ids"] == ["P-MISSING", "P-NULL", "P-EMPTY", "P-BOGUS", "P-BOOL"]
    assert [cp["patch_id"] for cp in plan["claim_patches"]] == ["P-OK"]

    # End-to-end iteration run propagates missing_verdict_rejected into IterateResult & ITERATION_REPORT.md
    ledger_dir, studies_root = _write_synthetic_project(tmp_path)
    out_dir = tmp_path / "iter_fail_closed"

    def _omitting_gatekeeper_runner(prompt: str, call: StageCall) -> str:
        if call.stage == "triage":
            return json.dumps(
                {
                    "direct_fixes": [
                        {
                            "severity": "non_pivotal",
                            "targets": ["C1"],
                            "summary": "Check cost figure.",
                            "evidence_basis": "F1",
                            "suggested_fix": "Adjust C1.",
                        }
                    ],
                    "tickets": [],
                }
            )
        if call.stage == "patcher":
            return json.dumps(
                {
                    "claim_patches": [
                        {
                            "patch_id": "P-OMITTED",
                            "claim_id": "C1",
                            "fields": {"headline": "Unverified edit."},
                            "receipt_ids": ["R-D1"],
                            "rationale": "Test fail-closed.",
                        }
                    ],
                    "new_critiques": [],
                    "critique_updates": [],
                    "new_notes": [],
                    "explicitly_rejected": [],
                }
            )
        if call.stage == "gatekeeper":
            return json.dumps(
                {
                    "overall_verdict": "pass",
                    "patch_verdicts": [],
                    "restored_patches": [],
                    "retracted_findings": [],
                    "residual_risks": [],
                }
            )
        raise AssertionError(f"Unexpected stage: {call}")

    res = run_hybrid_iteration(
        ledger_dir,
        studies_root,
        out_dir,
        config=IterateConfig(include_wildcard=False, apply=True),
        runner_override=_omitting_gatekeeper_runner,
    )
    assert res.ok is True
    assert res.approved_patches == 0
    assert res.rejected_patches == 1
    assert res.missing_verdict_rejected == 1
    assert "fail-closed missing/invalid verdict" in res.report_path.read_text(encoding="utf-8")
    # Unverified patch MUST NOT have been applied to C1 on disk!
    assert "$140/unit" in load_ledger(ledger_dir)["claims"]["C1"]["headline"]


def test_cli_iterate_help_exits_zero() -> None:
    with pytest.raises(SystemExit) as exc:
        cli_main(["iterate", "--help"])
    assert exc.value.code == 0


def test_cli_iterate_clears_claude_patcher_model_for_non_claude_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger_dir, studies_root = _write_synthetic_project(tmp_path)
    seen_cfg: dict[str, Any] = {}

    def fake_run(ldir: Any, sroot: Any, odir: Any, *, config: IterateConfig, **kwargs: Any) -> Any:
        seen_cfg["patcher_provider"] = config.patcher_provider
        seen_cfg["patcher_model"] = config.patcher_model
        from exoskeleton.iterate import IterateResult

        return IterateResult(
            ok=True,
            rounds_completed=1,
            out_dir=Path(odir),
            report_path=Path(odir) / "ITERATION_REPORT.md",
            plan_path=Path(odir) / "final_patch_plan.json",
            overall_verdict="pass",
            receipt_count=0,
        )

    import exoskeleton.cli as cli_mod

    monkeypatch.setattr(cli_mod, "run_hybrid_iteration", fake_run)
    rc = cli_main(
        [
            "iterate",
            str(ledger_dir),
            str(studies_root),
            str(tmp_path / "out"),
            "--patcher-provider",
            "codex",
        ]
    )
    assert rc == 0
    assert seen_cfg == {"patcher_provider": "codex", "patcher_model": None}
