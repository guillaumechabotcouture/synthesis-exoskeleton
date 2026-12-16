"""Synthesis Exoskeleton — minimal, domain-agnostic core."""

from exoskeleton.audit import audit_studies_registry, audit_study_dir
from exoskeleton.charts import (
    generate_standard_charts,
    plot_interval_comparison,
    plot_observed_vs_predicted,
    plot_study_scorecard,
)
from exoskeleton.diff import diff_snapshots, format_diff_markdown
from exoskeleton.iterate import (
    IterateConfig,
    IterateResult,
    StageCall,
    apply_patch_plan_to_ledger,
    collect_evidence_receipts,
    find_dropped_receipts,
    resolve_final_patch_plan,
    run_hybrid_iteration,
)
from exoskeleton.ledger import export_snapshot, load_ledger, validate_ledger
from exoskeleton.plan import (
    PlanConfig,
    PlanResult,
    PlanStageCall,
    build_plan_cli_command,
    format_roadmap_markdown,
    run_epistemic_plan,
    validate_next_steps,
)
from exoskeleton.publish import build_release_zip, compile_docx, publish_release
from exoskeleton.rag import HybridRAG, chunk_text, make_openai_embed_fn, normalize_ligatures
from exoskeleton.review import (
    CriticResult,
    CriticSpec,
    build_critic_prompt,
    extract_findings,
    extract_overall_reflection,
    extract_review_payload,
    format_review_digest,
    merge_critiques_yaml,
    merge_notes_yaml,
    parse_codex_jsonl,
    run_blind_review_panel,
)

__all__ = [
    "CriticResult",
    "CriticSpec",
    "HybridRAG",
    "IterateConfig",
    "IterateResult",
    "PlanConfig",
    "PlanResult",
    "PlanStageCall",
    "StageCall",
    "apply_patch_plan_to_ledger",
    "audit_studies_registry",
    "audit_study_dir",
    "build_critic_prompt",
    "build_plan_cli_command",
    "build_release_zip",
    "chunk_text",
    "collect_evidence_receipts",
    "compile_docx",
    "diff_snapshots",
    "export_snapshot",
    "extract_findings",
    "extract_overall_reflection",
    "extract_review_payload",
    "find_dropped_receipts",
    "format_diff_markdown",
    "format_review_digest",
    "format_roadmap_markdown",
    "generate_standard_charts",
    "load_ledger",
    "make_openai_embed_fn",
    "merge_critiques_yaml",
    "merge_notes_yaml",
    "normalize_ligatures",
    "parse_codex_jsonl",
    "plot_interval_comparison",
    "plot_observed_vs_predicted",
    "plot_study_scorecard",
    "publish_release",
    "resolve_final_patch_plan",
    "run_blind_review_panel",
    "run_epistemic_plan",
    "run_hybrid_iteration",
    "validate_ledger",
    "validate_next_steps",
]
