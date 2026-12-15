"""Synthesis Exoskeleton — minimal, domain-agnostic core."""

from exoskeleton.audit import audit_studies_registry, audit_study_dir
from exoskeleton.diff import diff_snapshots, format_diff_markdown
from exoskeleton.ledger import export_snapshot, load_ledger, validate_ledger
from exoskeleton.rag import HybridRAG, chunk_text, make_openai_embed_fn, normalize_ligatures
from exoskeleton.review import (
    CriticResult,
    CriticSpec,
    build_critic_prompt,
    extract_findings,
    format_review_digest,
    merge_critiques_yaml,
    parse_codex_jsonl,
    run_blind_review_panel,
)

__all__ = [
    "CriticResult",
    "CriticSpec",
    "HybridRAG",
    "audit_studies_registry",
    "audit_study_dir",
    "build_critic_prompt",
    "chunk_text",
    "diff_snapshots",
    "export_snapshot",
    "extract_findings",
    "format_diff_markdown",
    "format_review_digest",
    "load_ledger",
    "make_openai_embed_fn",
    "merge_critiques_yaml",
    "normalize_ligatures",
    "parse_codex_jsonl",
    "run_blind_review_panel",
    "validate_ledger",
]
