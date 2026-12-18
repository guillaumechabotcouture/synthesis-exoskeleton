"""Command-line interface for Synthesis Exoskeleton."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from exoskeleton.audit import audit_studies_registry
from exoskeleton.bundle import build_inspectable_bundle, verify_bundle_manifest
from exoskeleton.charts import generate_standard_charts
from exoskeleton.diff import diff_snapshots, format_diff_markdown
from exoskeleton.iterate import IterateConfig, run_hybrid_iteration
from exoskeleton.ledger import export_snapshot, load_ledger, validate_ledger
from exoskeleton.lit_audit import (
    _write_lit_audit_log_payload,
    check_lit_audit_log,
    format_lit_audit_prompts_markdown,
    init_lit_audit_log,
    plan_lit_audit,
    run_lit_audit_edison,
)
from exoskeleton.plan import PlanConfig, run_epistemic_plan
from exoskeleton.publish import compile_docx, publish_release
from exoskeleton.questions import (
    compile_argument_outline,
    load_questions,
    retrieve_question_precedents,
    validate_questions,
)
from exoskeleton.rag import HybridRAG, make_openai_embed_fn
from exoskeleton.refs import verify_markdown_references
from exoskeleton.review import (
    ORTHOGONAL_REVIEW_LENSES,
    PRIMED_REVIEW_LENSES,
    CriticSpec,
    build_orthogonal_critic_specs,
    build_orthogonal_review_prompts,
    build_primed_review_prompt,
    format_review_digest,
    merge_critiques_yaml,
    merge_notes_yaml,
    run_blind_review_panel,
)


def _write_text_creating_parents(path: Path | str, content: str) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    return p


def _parse_critic_specs(
    raw_specs: list[str],
    *,
    allow_web: bool = False,
    start_idx: int = 1,
    default_role: str = "contrarian",
) -> list[CriticSpec]:
    """Parse `provider[:role[:model]]` strings (model may contain `:`)."""
    out: list[CriticSpec] = []
    for idx, token in enumerate(raw_specs, start=start_idx):
        parts = [p.strip() for p in token.split(":", 2)]
        provider = parts[0]
        if not provider:
            raise ValueError(f"Empty provider in critic spec: {token!r}")
        role = parts[1] if len(parts) >= 2 and parts[1] else default_role
        model = parts[2] if len(parts) >= 3 and parts[2] else None
        out.append(
            CriticSpec(
                name=f"{provider}-{role}-{idx}",
                provider=provider,
                role=role,
                model=model,
                allow_web=allow_web,
            )
        )
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="exoskeleton",
        description="Minimal living-synthesis validator, auditor, RAG, multi-LLM reviewer, chart builder, and publisher.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate", help="Validate a local ledger directory.")
    p_val.add_argument("ledger_dir", help="Path to local ledger directory.")
    p_val.add_argument("--studies-audit", help="Optional studies_audit.json to embed in exported snapshot.")
    p_val.add_argument("--snapshot-out", help="Optional path to write JSON snapshot (only written on PASS).")

    p_aud = sub.add_parser("audit", help="Deterministically audit studies in a local studies.yaml.")
    p_aud.add_argument("studies_yaml", help="Path to local studies.yaml file.")
    p_aud.add_argument("-o", "--output", help="Optional JSON output path.")

    p_diff = sub.add_parser("diff", help="Diff two exported JSON snapshots.")
    p_diff.add_argument("prev_snapshot", help="Previous snapshot JSON.")
    p_diff.add_argument("curr_snapshot", help="Current snapshot JSON.")
    p_diff.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON instead of Markdown.")

    p_ri = sub.add_parser("rag-index", help="Incrementally index local documents into SQLite FTS5 (+ optional embeddings).")
    p_ri.add_argument("index_dir", help="Local directory for SQLite index.")
    p_ri.add_argument("sources", nargs="+", help="Files or directories (.md, .txt, .pdf) to ingest.")
    p_ri.add_argument("--openai-embed", action="store_true", help="Also compute incremental OpenAI embeddings.")
    p_ri.add_argument("--embed-model", default="text-embedding-3-large", help="Embedding model name.")

    p_rq = sub.add_parser("rag-query", help="Query a local HybridRAG index (read-only).")
    p_rq.add_argument("index_dir", help="Local directory containing corpus.sqlite.")
    p_rq.add_argument("queries", nargs="+", help="One or more query strings (fused via RRF).")
    p_rq.add_argument("-k", "--top-k", type=int, default=8, help="Number of results to return.")
    p_rq.add_argument("--openai-embed", action="store_true", help="Fuse OpenAI dense similarity with BM25.")
    p_rq.add_argument("--embed-model", default="text-embedding-3-large", help="Embedding model name.")

    p_rev = sub.add_parser("review", help="Run independent fresh-context multi-LLM critics or emit a primed review lens prompt.")
    p_rev.add_argument("draft_path", nargs="?", help="Path to draft Markdown document to critique (optional when using --lens --print-prompt).")
    p_rev.add_argument("--context", nargs="*", default=[], help="Optional grounded context files.")
    p_rev.add_argument(
        "--lens",
        choices=[*sorted(PRIMED_REVIEW_LENSES.keys()), "all"],
        help=(
            "Optional non-caging primed review lens "
            "(physics_say_do | cross_study_logic | executive_quarantine | claim_skeptic | editorial_polish | all)."
        ),
    )
    p_rev.add_argument(
        "--orthogonal-suite",
        metavar="PROVIDER[:MODEL]",
        help=(
            "Run all 4 orthogonal truth-surface lenses in parallel via one provider "
            "(auto-enables live web search for claim_skeptic unless --offline)."
        ),
    )
    p_rev.add_argument("--offline", action="store_true", help="Disable live web search in --orthogonal-suite.")
    p_rev.add_argument("--bundle", help="Optional inspectable bundle directory path referenced by --lens.")
    p_rev.add_argument("--print-prompt", action="store_true", help="Emit the primed review prompt without invoking a model.")
    p_rev.add_argument("--prompt-out", help="Optional path to write the generated --lens prompt.")
    p_rev.add_argument("--critics", nargs="*", default=[], help="Closed-context specs as provider:role[:model].")
    p_rev.add_argument("--web-critics", nargs="*", default=[], help="Web-enabled specs as provider:role[:model].")
    p_rev.add_argument("--allow-web", action="store_true", help="Also enable web search for --critics.")
    p_rev.add_argument("--critiques-yaml", help="Optional local critiques.yaml to ratchet-append findings into.")
    p_rev.add_argument("--notes-yaml", help="Optional local notes.yaml to ratchet-append gaps & questions into.")
    p_rev.add_argument("--digest-out", help="Optional path to write Markdown review digest.")

    p_bun = sub.add_parser(
        "bundle",
        help="Package a clean, runnable, hygiene-audited AI- & colleague-inspectable evidence bundle (+ optional ZIP).",
    )
    p_bun.add_argument("ledger_dir", help="Path to local YAML ledger directory.")
    p_bun.add_argument("out_dir", help="Output bundle directory (recreated cleanly).")
    p_bun.add_argument("--packet-dir", help="Optional published release directory (brief, evidence_packets/, figures/).")
    p_bun.add_argument("--studies-audit", help="Optional studies_audit.json (computed automatically from studies.yaml if omitted).")
    p_bun.add_argument("--extra-audit", nargs="*", default=[], help="Optional extra audit Markdown/JSON files copied into synthesis/audits/.")
    p_bun.add_argument(
        "--include-path",
        action="append",
        default=[],
        help="Optional repeatable provenance file or directory to include (SRC or DEST_SUBDIR=SRC).",
    )
    p_bun.add_argument(
        "--exclude-glob",
        action="append",
        default=[],
        help="Optional repeatable glob pattern to exclude matching files from the bundle.",
    )
    p_bun.add_argument("--brief-stem", help="Optional brief filename stem inside --packet-dir (auto-detected if omitted).")
    p_bun.add_argument("--title", default="Scientific Synthesis & Runnable Study Archive", help="Bundle title.")
    p_bun.add_argument("--version-label", default="v1", help="Version label recorded in MANIFEST.json and READMEs.")
    p_bun.add_argument("--pending", nargs="*", default=[], help="Optional pending study IDs noted in MANIFEST.json.")
    p_bun.add_argument("--max-data-file-mb", type=float, default=15.0, help="Maximum individual file size in MB (default: 15.0).")
    p_bun.add_argument("--study-docx", action="store_true", help="Also compile per-study publication_brief.md into .docx.")
    p_bun.add_argument("--no-zip", action="store_true", help="Skip creating a .zip archive alongside the bundle folder.")
    p_bun.add_argument("--zip-out", help="Optional explicit .zip output path (defaults to <out_dir>.zip).")

    p_ch = sub.add_parser("charts", help="Render 300-DPI standard + bespoke LLM-authored figures.")
    p_ch.add_argument("out_dir", help="Directory where PNG figures will be written.")
    p_ch.add_argument("--studies-audit", help="Optional studies_audit.json path.")
    p_ch.add_argument("--chart-specs", help="Optional chart_specs.yaml path.")
    p_ch.add_argument("--ledger", help="Optional local ledger directory passed to custom figure scripts.")

    p_pub = sub.add_parser("publish", help="Validate ledger, generate Evidence Packets, and package Master Brief (free-form or YAML) + DOCX/ZIP.")
    p_pub.add_argument("ledger_dir", help="Path to local ledger directory.")
    p_pub.add_argument("out_dir", help="Output release directory.")
    p_pub.add_argument("--brief-md", help="Recommended: path to a free-form LLM-authored Markdown brief (skips YAML template).")
    p_pub.add_argument("--studies-audit", help="Optional studies_audit.json path.")
    p_pub.add_argument("--narrative", help="Optional narrative.yaml (fallback template or glossary for acronym checks).")
    p_pub.add_argument("--rag-hits", help="Optional per-claim RAG hits JSON.")
    p_pub.add_argument("--figures-dir", help="Optional directory containing PNG figures to embed.")
    p_pub.add_argument("--next-steps", help="Optional next_steps.yaml from `exoskeleton plan` to render & bundle as RESEARCH_ROADMAP.md.")
    p_pub.add_argument("--brief-stem", default="READOUT_BRIEF", help="Output filename stem (without extension).")
    p_pub.add_argument("--docx", action="store_true", help="Compile styled Word .docx.")
    p_pub.add_argument("--zip-out", help="Optional path to write verified .zip release bundle.")
    p_pub.add_argument(
        "--strict-quarantine",
        action="store_true",
        help="Fail loudly if headline claims or brief sections leak modeled policy magnitudes from withheld/blocked studies.",
    )
    p_pub.add_argument(
        "--lit-audit-log",
        help="Optional external literature audit log (.yaml/.json) checked and embedded in publish_manifest.json.",
    )
    p_pub.add_argument(
        "--strict-lit-audit",
        action="store_true",
        help="Fail loudly if --lit-audit-log is missing or has open, unresolved, or stale external recall queries.",
    )
    p_pub.add_argument(
        "--lit-audit-max-age-days",
        type=int,
        default=90,
        help="Max age in days for --lit-audit-log entries before flagging as stale (default: 90).",
    )

    p_doc = sub.add_parser("docx", help="Compile any free-form Markdown brief (+ figures) into a styled Word .docx.")
    p_doc.add_argument("md_path", help="Path to Markdown file.")
    p_doc.add_argument("-o", "--output", help="Output .docx path (defaults to <md_path>.docx).")

    p_vr = sub.add_parser(
        "verify-refs",
        help="Deterministically lint numbered Markdown references offline and (optionally) against Crossref, PubMed & Retraction Watch.",
    )
    p_vr.add_argument("md_path", help="Path to Markdown document containing a References/Sources/Bibliography section.")
    p_vr.add_argument("--offline", action="store_true", help="Skip live Crossref/PubMed network lookups (structural checks only).")
    p_vr.add_argument("--cache", help="Optional JSON cache path for Crossref/PubMed lookups.")
    p_vr.add_argument("--check-retractions", action="store_true", help="Also check all DOIs against CrossRef Labs Retraction Watch CSV.")
    p_vr.add_argument("--rw-cache", help="Optional local CSV cache path for Retraction Watch database.")
    p_vr.add_argument("--mailto", help="Optional contact email for CrossRef polite pool / Retraction Watch download.")
    p_vr.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output instead of text summary.")

    p_vb = sub.add_parser(
        "verify-bundle",
        help="Verify every file inside a built inspectable bundle matches its frozen SHA-256 MANIFEST.json digests.",
    )
    p_vb.add_argument("bundle_dir", help="Path to built bundle directory containing MANIFEST.json.")
    p_vb.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output instead of text summary.")

    p_out = sub.add_parser(
        "outline",
        help="Audit a Question Hierarchy (questions.yaml) for dependency order, strength inflation & orphans, and compile ARGUMENT_OUTLINE.md.",
    )
    p_out.add_argument("ledger_dir", help="Path to local YAML ledger directory.")
    p_out.add_argument("questions_yaml", help="Path to local questions.yaml file.")
    p_out.add_argument("--studies-audit", help="Optional studies_audit.json path for quarantine checks.")
    p_out.add_argument("--rag-db", help="Optional local SQLite FTS5 corpus DB to auto-surface prior modeling precedents per question.")
    p_out.add_argument("--top-k", type=int, default=4, help="Max corpus precedents retrieved per question when --rag-db is set (default: 4).")
    p_out.add_argument("-o", "--output", help="Optional Markdown path to write ARGUMENT_OUTLINE.md.")
    p_out.add_argument("--strict-orphans", action="store_true", help="Exit 1 if any active claim or primary fact is unanchored.")
    p_out.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON audit result instead of Markdown/text.")

    p_it = sub.add_parser(
        "iterate",
        help="Run the Hybrid C+D investigative loop (Triage -> Parallel Read-Only Investigators + Wild-Card -> Structured Patch -> Fresh Gatekeeper).",
    )
    p_it.add_argument("ledger_dir", help="Path to local YAML ledger directory.")
    p_it.add_argument("studies_root", help="Root directory containing raw study directories (mounted read-only to investigators).")
    p_it.add_argument("out_dir", help="Output directory for checkpoints, final_patch_plan.json, and ITERATION_REPORT.md.")
    p_it.add_argument("--draft", help="Optional current Markdown draft to triage alongside the ledger.")
    p_it.add_argument("--prior-baseline", help="Optional prior release Markdown/YAML baseline for regression guarding.")
    p_it.add_argument("--studies-audit", help="Optional studies_audit.json path.")
    p_it.add_argument("--triage-provider", default="codex", help="Provider for Stage 1a closed-context triage (default: codex).")
    p_it.add_argument("--investigator-provider", default="codex", help="Provider for Stage 1b read-only investigators (default: codex).")
    p_it.add_argument("--patcher-provider", default="claude", help="Provider for Stage 1c structured ledger patcher (default: claude).")
    p_it.add_argument("--gatekeeper-provider", default="codex", help="Provider for Stage 2 fresh read-only gatekeeper (default: codex).")
    p_it.add_argument("--max-tickets", type=int, default=4, help="Maximum parallel targeted investigation tickets (default: 4).")
    p_it.add_argument("--no-wildcard", action="store_true", help="Disable the unconstrained wild-card code/data bug hunter.")
    p_it.add_argument("--max-rounds", type=int, default=1, help="Maximum triage->investigate->patch->gatekeep rounds (default: 1).")
    p_it.add_argument("--no-resume", action="store_true", help="Ignore existing checkpoints in out_dir/checkpoints/.")
    p_it.add_argument("--apply", action="store_true", help="Atomically apply validated, gatekept patches to ledger_dir (default: dry-run).")

    p_pl = sub.add_parser(
        "plan",
        help="Epistemic triage & next-experiment planner (Existing-Data Lookups -> Modelable In Silico Experiments vs. Non-Modelable Real Measurements + Fresh-Context Skeptic).",
    )
    p_pl.add_argument("ledger_dir", help="Path to local YAML ledger directory.")
    p_pl.add_argument("out_dir", help="Output directory for next_steps.yaml, RESEARCH_ROADMAP.md, and checkpoints/.")
    p_pl.add_argument("--studies-audit", help="Optional studies_audit.json path.")
    p_pl.add_argument("--review-digest", help="Optional multi-LLM review digest Markdown path.")
    p_pl.add_argument("--iteration-report", help="Optional Hybrid C+D ITERATION_REPORT.md path.")
    p_pl.add_argument("--draft", help="Optional current executive brief Markdown path.")
    p_pl.add_argument("--planner-provider", default="claude", help="Provider for Stage 1 Epistemic Planner (default: claude).")
    p_pl.add_argument("--planner-model", help="Optional model override for Stage 1 Planner (defaults to claude-sonnet-4-6 for claude).")
    p_pl.add_argument("--resolver-provider", default="codex", help="Web-enabled provider for Stage 2 Bucket-1 lookups (default: codex).")
    p_pl.add_argument("--resolver-model", help="Optional model override for Stage 2 live lookup resolver.")
    p_pl.add_argument("--skeptic-provider", help="Cross-family provider for Stage 3 Skeptic (defaults to codex if planner=claude else claude).")
    p_pl.add_argument("--skeptic-model", help="Optional model override for Stage 3 Skeptic.")
    p_pl.add_argument("--no-resolve-lookups", action="store_true", help="Skip Stage 2 live web lookup execution (offline mode).")
    p_pl.add_argument("--max-lookups", type=int, default=6, help="Maximum Bucket-1 existing-data lookups to resolve (default: 6).")
    p_pl.add_argument("--no-resume", action="store_true", help="Ignore existing checkpoints in out_dir/checkpoints/.")

    p_la = sub.add_parser(
        "lit-audit",
        help="External adversarial literature & precedent recall gate (plan -> run -> check).",
    )
    la_sub = p_la.add_subparsers(dest="lit_audit_command", required=True)

    p_la_plan = la_sub.add_parser(
        "plan",
        help="Deterministically generate an external literature & precedent recall plan across 5 failure classes.",
    )
    p_la_plan.add_argument("ledger_dir", help="Path to local YAML ledger directory.")
    p_la_plan.add_argument("--brief-md", help="Optional draft/published brief Markdown file to scan alongside the ledger.")
    p_la_plan.add_argument("--questions", help="Optional questions.yaml path (auto-detected in ledger_dir if present).")
    p_la_plan.add_argument("--max-queries", type=int, default=12, help="Maximum planned external recall queries (default: 12).")
    p_la_plan.add_argument("-o", "--output", help="Optional output directory for lit_audit_plan.json and lit_audit_prompts.md.")
    p_la_plan.add_argument("--init-log", help="Optional path to scaffold an editable lit_audit_log.yaml from the generated plan.")
    p_la_plan.add_argument("--overwrite-log", action="store_true", help="Overwrite an existing file at --init-log.")
    p_la_plan.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")

    p_la_run = la_sub.add_parser(
        "run",
        help="Execute a generated lit_audit_plan.json against an optional live external backend (e.g. edison).",
    )
    p_la_run.add_argument("plan_path", help="Path to lit_audit_plan.json.")
    p_la_run.add_argument("-o", "--output", required=True, help="Output directory for cached <id>.json/<id>.md and lit_audit_results.json.")
    p_la_run.add_argument("--backend", choices=["edison"], default="edison", help="External search backend (default: edison).")
    p_la_run.add_argument("--max-concurrent", type=int, default=4, help="Maximum concurrent queries (default: 4).")
    p_la_run.add_argument("--timeout", type=int, default=2400, help="Per-query timeout in seconds (default: 2400).")

    p_la_chk = la_sub.add_parser(
        "check",
        help="Validate that a lit_audit_log.yaml/.json has resolved, fresh, rationale-backed external recall entries.",
    )
    p_la_chk.add_argument("log_path", help="Path to lit_audit_log.yaml or lit_audit_log.json.")
    p_la_chk.add_argument("--ledger", help="Optional ledger directory to verify 'ledger_targets' IDs against.")
    p_la_chk.add_argument("--questions", help="Optional questions.yaml path to include when verifying 'ledger_targets'.")
    p_la_chk.add_argument("--max-age-days", type=int, default=90, help="Max age in days before entries are flagged stale (default: 90).")
    p_la_chk.add_argument("--strict", action="store_true", help="Fail on warnings as well as errors.")
    p_la_chk.add_argument("--allow-open", action="store_true", help="Downgrade 'open' entries from errors to warnings.")
    p_la_chk.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")

    args = parser.parse_args(argv)

    if args.command == "validate":
        ledger = load_ledger(args.ledger_dir)
        errors = validate_ledger(ledger)
        counts = {k: len(v) for k, v in ledger.items()}
        status = "PASS" if not errors else "FAIL"
        print(f"[exoskeleton validate] {status} — {counts}")
        for err in errors:
            print(f"  ERROR: {err}")
        if errors:
            return 1
        if args.snapshot_out:
            studies_aud = None
            if args.studies_audit:
                studies_aud = json.loads(Path(args.studies_audit).read_text(encoding="utf-8"))
            _write_text_creating_parents(
                args.snapshot_out,
                json.dumps(
                    export_snapshot(
                        ledger,
                        studies_audit=studies_aud,
                        ledger_dir=args.ledger_dir,
                        studies_audit_path=args.studies_audit,
                    ),
                    indent=2,
                ),
            )
        return 0

    if args.command == "audit":
        results = audit_studies_registry(args.studies_yaml)
        payload = json.dumps(results, indent=2)
        if args.output:
            _write_text_creating_parents(args.output, payload)
            print(f"[exoskeleton audit] Wrote {len(results)} studies to {args.output}")
        else:
            print(payload)
        return 0

    if args.command == "diff":
        prev = json.loads(Path(args.prev_snapshot).read_text(encoding="utf-8"))
        curr = json.loads(Path(args.curr_snapshot).read_text(encoding="utf-8"))
        d = diff_snapshots(prev, curr)
        print(json.dumps(d, indent=2) if args.as_json else format_diff_markdown(d))
        return 0

    if args.command == "rag-index":
        embed_fn = make_openai_embed_fn(model=args.embed_model) if args.openai_embed else None
        with HybridRAG(args.index_dir) as rag:
            stats = rag.index_paths(
                args.sources,
                embed_fn=embed_fn,
                embed_model_id=args.embed_model,
            )
        print(json.dumps(stats, indent=2))
        return 0

    if args.command == "rag-query":
        embed_fn = make_openai_embed_fn(model=args.embed_model) if args.openai_embed else None
        with HybridRAG(args.index_dir, read_only=True) as rag:
            hits = rag.query(
                args.queries,
                top_k=args.top_k,
                embed_fn=embed_fn,
                embed_model_id=args.embed_model,
            )
        print(json.dumps(hits, indent=2))
        return 0

    if args.command == "review":
        draft_text = Path(args.draft_path).read_text(encoding="utf-8") if args.draft_path else ""
        ctx_parts = [
            f"--- {Path(cp).name} ---\n{Path(cp).read_text(encoding='utf-8')}" for cp in args.context
        ]
        context_text = "\n\n".join(ctx_parts) if ctx_parts else ""

        if args.print_prompt or args.prompt_out:
            if not args.lens:
                parser.error("--print-prompt / --prompt-out requires --lens")
            if args.lens == "all":
                prompts = build_orthogonal_review_prompts(
                    draft_text=draft_text,
                    context_text=context_text,
                    bundle_path=args.bundle,
                )
                combined = "\n\n---\n\n".join(prompts[k] for k in ORTHOGONAL_REVIEW_LENSES)
                if args.prompt_out:
                    out_p = Path(args.prompt_out)
                    if out_p.suffix:
                        _write_text_creating_parents(out_p, combined)
                        print(f"[exoskeleton review] Wrote 4 orthogonal lens prompts to {out_p}", file=sys.stderr)
                    else:
                        out_p.mkdir(parents=True, exist_ok=True)
                        for k in ORTHOGONAL_REVIEW_LENSES:
                            _write_text_creating_parents(out_p / f"{k}.md", prompts[k])
                        print(f"[exoskeleton review] Wrote 4 orthogonal lens prompts into {out_p}/", file=sys.stderr)
                if args.print_prompt or not args.prompt_out:
                    print(combined)
                return 0
            prompt_txt = build_primed_review_prompt(
                args.lens,
                draft_text=draft_text,
                context_text=context_text,
                bundle_path=args.bundle,
            )
            if args.prompt_out:
                _write_text_creating_parents(args.prompt_out, prompt_txt)
                print(f"[exoskeleton review] Wrote primed lens prompt ({args.lens}) to {args.prompt_out}", file=sys.stderr)
            if args.print_prompt or not args.prompt_out:
                print(prompt_txt)
            return 0

        if not args.draft_path:
            parser.error("review requires draft_path unless --lens with --print-prompt/--prompt-out is specified")
        if not args.critics and not args.web_critics and not args.orthogonal_suite:
            parser.error(
                "review requires --orthogonal-suite or at least one entry in --critics/--web-critics "
                "(or --lens --print-prompt)"
            )
        if not context_text:
            context_text = "(no extra context files supplied)"
        specs: list[CriticSpec] = []
        if args.orthogonal_suite:
            suite_parts = args.orthogonal_suite.split(":", 1)
            suite_provider = suite_parts[0].strip()
            suite_model = suite_parts[1].strip() if len(suite_parts) == 2 and suite_parts[1].strip() else None
            specs += build_orthogonal_critic_specs(
                suite_provider,
                model=suite_model,
                bundle_path=args.bundle,
                allow_web_for_external=not bool(args.offline),
                allow_web_all=bool(args.allow_web),
            )
        default_role = args.lens if (args.lens and args.lens != "all") else "contrarian"
        specs += _parse_critic_specs(
            args.critics,
            allow_web=bool(args.allow_web),
            start_idx=len(specs) + 1,
            default_role=default_role,
        )
        specs += _parse_critic_specs(
            args.web_critics,
            allow_web=True,
            start_idx=len(specs) + 1,
            default_role=default_role,
        )
        if args.lens and args.lens != "all" and args.bundle:
            lens_instr = (
                str(PRIMED_REVIEW_LENSES[args.lens]["priming_guidance"])
                + f"\nInspectable bundle path: {args.bundle}"
            )
            specs = [
                CriticSpec(
                    name=s.name,
                    provider=s.provider,
                    role=s.role,
                    model=s.model,
                    instructions=lens_instr if s.role == args.lens else s.instructions,
                    allow_web=s.allow_web,
                    timeout_s=s.timeout_s,
                )
                for s in specs
            ]
        results = run_blind_review_panel(draft_text, context_text, specs)
        digest = format_review_digest(results)
        if args.critiques_yaml:
            merge_stats = merge_critiques_yaml(args.critiques_yaml, results)
            print(f"[exoskeleton review] Merged critiques: {merge_stats}", file=sys.stderr)
        if args.notes_yaml:
            note_stats = merge_notes_yaml(args.notes_yaml, results)
            print(f"[exoskeleton review] Merged gaps/questions: {note_stats}", file=sys.stderr)
        if args.digest_out:
            _write_text_creating_parents(args.digest_out, digest)
            print(f"[exoskeleton review] Wrote digest to {args.digest_out}", file=sys.stderr)
        else:
            print(digest)
        return 0 if all(r.ok for r in results) else 1

    if args.command == "bundle":
        summary = build_inspectable_bundle(
            args.ledger_dir,
            args.out_dir,
            packet_dir=args.packet_dir,
            studies_audit_path=args.studies_audit,
            extra_audit_files=args.extra_audit,
            extra_includes=args.include_path or None,
            exclude_patterns=args.exclude_glob or None,
            brief_stem=args.brief_stem,
            bundle_title=args.title,
            version_label=args.version_label,
            pending_studies=args.pending,
            max_data_file_mb=args.max_data_file_mb,
            build_study_docx=bool(args.study_docx),
            zip_output=not bool(args.no_zip),
            zip_path=args.zip_out,
        )
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "charts":
        aud = (
            json.loads(Path(args.studies_audit).read_text(encoding="utf-8"))
            if args.studies_audit
            else None
        )
        figs = generate_standard_charts(
            args.out_dir,
            studies_audit=aud,
            chart_specs_path=args.chart_specs,
            ledger_dir=args.ledger,
            studies_audit_path=args.studies_audit,
        )
        print(json.dumps(figs, indent=2))
        return 0

    if args.command == "publish":
        try:
            summary = publish_release(
                args.ledger_dir,
                args.out_dir,
                brief_md_path=args.brief_md,
                studies_audit_path=args.studies_audit,
                narrative_path=args.narrative,
                rag_hits_path=args.rag_hits,
                figures_dir=args.figures_dir,
                next_steps_path=args.next_steps,
                brief_stem=args.brief_stem,
                build_docx=args.docx,
                zip_out=args.zip_out,
                strict_quarantine=args.strict_quarantine,
                lit_audit_log_path=args.lit_audit_log,
                strict_lit_audit=args.strict_lit_audit,
                lit_audit_max_age_days=args.lit_audit_max_age_days,
            )
        except (ValueError, FileNotFoundError) as exc:
            print(f"[exoskeleton publish] FAIL: {exc}", file=sys.stderr)
            return 1
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "docx":
        src = Path(args.md_path)
        dst = Path(args.output) if args.output else src.with_suffix(".docx")
        out_p = compile_docx(src, dst)
        print(f"[exoskeleton docx] Wrote styled Word document to {out_p}")
        return 0

    if args.command == "verify-refs":
        md_text = Path(args.md_path).read_text(encoding="utf-8")
        res = verify_markdown_references(
            md_text,
            online=not bool(args.offline),
            cache_path=args.cache,
            check_retractions=bool(args.check_retractions),
            retraction_watch_cache=args.rw_cache,
            mailto=args.mailto,
        )
        if args.as_json:
            print(json.dumps(res, indent=2))
        else:
            status = "PASS" if res["ok"] else "FAIL"
            rw_seg = f" retractions_checked={res['checked_retractions']}" if args.check_retractions else ""
            skip_seg = f" skipped={len(res['skipped_checks'])}" if res["skipped_checks"] else ""
            print(
                f"[exoskeleton verify-refs] {status} — refs={res['n_refs']} "
                f"dois={res['checked_dois']} pmids={res['checked_pmids']}{rw_seg} "
                f"errors={len(res['errors'])} warnings={len(res['warnings'])}{skip_seg}"
            )
            for err in res["errors"]:
                print(f"  ERROR [{err.get('code', 'error')}]: {err.get('message', '')}")
            for warn in res["warnings"]:
                print(f"  WARN  [{warn.get('code', 'warn')}]: {warn.get('message', '')}")
            for sk in res["skipped_checks"]:
                print(f"  SKIP  [{sk.get('check', 'check')}]: {sk.get('reason', '')}")
        return 0 if res["ok"] else 1

    if args.command == "verify-bundle":
        res = verify_bundle_manifest(args.bundle_dir)
        if args.as_json:
            print(json.dumps(res, indent=2))
        else:
            status = "PASS" if res["ok"] else "FAIL"
            print(
                f"[exoskeleton verify-bundle] {status} — checked={res['checked_files']} "
                f"modified={len(res['modified_files'])} missing={len(res['missing_files'])} "
                f"extra={len(res['extra_files'])}"
            )
            for err in res["errors"]:
                print(f"  ERROR: {err}")
        return 0 if res["ok"] else 1

    if args.command == "outline":
        ledger = load_ledger(args.ledger_dir)
        qdoc = load_questions(args.questions_yaml)
        aud = json.loads(Path(args.studies_audit).read_text(encoding="utf-8")) if args.studies_audit else None
        val = validate_questions(qdoc, ledger, studies_audit=aud)
        precs = retrieve_question_precedents(qdoc, args.rag_db, top_k=args.top_k) if args.rag_db else None
        outline_md = compile_argument_outline(
            qdoc, ledger, studies_audit=aud, validation=val, precedents_by_qid=precs
        )
        if args.output:
            _write_text_creating_parents(args.output, outline_md)
        if args.as_json:
            print(json.dumps(val, indent=2))
        else:
            status = "PASS" if val["ok"] else "FAIL"
            print(
                f"[exoskeleton outline] {status} — questions={val['question_count']} "
                f"order={' -> '.join(val['presentation_order'])} "
                f"orphan_claims={len(val['orphan_claims'])} orphan_facts={len(val['orphan_facts'])} "
                f"errors={len(val['errors'])} warnings={len(val['warnings'])}"
            )
            for err in val["errors"]:
                print(f"  ERROR: {err}")
            for warn in val["warnings"]:
                print(f"  WARN : {warn}")
            if args.output:
                print(f"  Wrote blueprint -> {args.output}")
        has_orphans = bool(val["orphan_claims"] or val["orphan_facts"])
        return 0 if (val["ok"] and not (args.strict_orphans and has_orphans)) else 1

    if args.command == "iterate":
        cfg = IterateConfig(
            triage_provider=args.triage_provider,
            investigator_provider=args.investigator_provider,
            wildcard_provider=args.investigator_provider,
            patcher_provider=args.patcher_provider,
            patcher_model="claude-sonnet-4-6" if args.patcher_provider == "claude" else None,
            gatekeeper_provider=args.gatekeeper_provider,
            max_tickets=args.max_tickets,
            include_wildcard=not args.no_wildcard,
            max_rounds=args.max_rounds,
            resume=not args.no_resume,
            apply=bool(args.apply),
        )
        res = run_hybrid_iteration(
            args.ledger_dir,
            args.studies_root,
            args.out_dir,
            config=cfg,
            draft_path=args.draft,
            prior_baseline_path=args.prior_baseline,
            studies_audit_path=args.studies_audit,
        )
        print(
            json.dumps(
                {
                    "ok": res.ok,
                    "overall_verdict": res.overall_verdict,
                    "rounds_completed": res.rounds_completed,
                    "receipt_count": res.receipt_count,
                    "dropped_receipt_ids": res.dropped_receipt_ids,
                    "approved_patches": res.approved_patches,
                    "revised_patches": res.revised_patches,
                    "rejected_patches": res.rejected_patches,
                    "missing_verdict_rejected": res.missing_verdict_rejected,
                    "restored_patches": res.restored_patches,
                    "applied": res.applied,
                    "validation_errors": res.validation_errors,
                    "errors": res.errors,
                    "report_path": str(res.report_path),
                    "plan_path": str(res.plan_path),
                },
                indent=2,
            )
        )
        return 0 if res.ok else 1

    if args.command == "plan":
        planner_prov = args.planner_provider
        skeptic_prov = args.skeptic_provider or ("codex" if planner_prov.lower() == "claude" else "claude")
        planner_model = (
            args.planner_model
            if args.planner_model is not None
            else ("claude-sonnet-4-6" if planner_prov.lower() == "claude" else None)
        )
        skeptic_model = (
            args.skeptic_model
            if args.skeptic_model is not None
            else ("claude-sonnet-4-6" if skeptic_prov.lower() == "claude" else None)
        )
        cfg = PlanConfig(
            planner_provider=planner_prov,
            planner_model=planner_model,
            resolver_provider=args.resolver_provider,
            resolver_model=args.resolver_model,
            skeptic_provider=skeptic_prov,
            skeptic_model=skeptic_model,
            resolve_lookups=not args.no_resolve_lookups,
            max_lookups=args.max_lookups,
            resume=not args.no_resume,
        )
        res = run_epistemic_plan(
            args.ledger_dir,
            args.out_dir,
            config=cfg,
            studies_audit_path=args.studies_audit,
            review_digest_path=args.review_digest,
            iteration_report_path=args.iteration_report,
            draft_path=args.draft,
        )
        print(
            json.dumps(
                {
                    "ok": res.ok,
                    "n_lookups": res.n_lookups,
                    "n_lookups_resolved": res.n_lookups_resolved,
                    "n_in_silico": res.n_in_silico,
                    "n_empirical": res.n_empirical,
                    "n_do_not_model": res.n_do_not_model,
                    "skeptic_verdict_counts": res.skeptic_verdict_counts,
                    "validation_errors": res.validation_errors,
                    "errors": res.errors,
                    "next_steps_path": str(res.next_steps_path),
                    "roadmap_md_path": str(res.roadmap_md_path),
                },
                indent=2,
            )
        )
        return 0 if res.ok else 1

    if args.command == "lit-audit":
        if args.lit_audit_command == "plan":
            plan = plan_lit_audit(
                args.ledger_dir,
                brief_md=args.brief_md,
                max_queries=args.max_queries,
                out_dir=args.output,
                questions_yaml=args.questions,
            )
            log_info: dict[str, object] | None = None
            if args.init_log:
                if args.output and plan.get("plan_path"):
                    log_info = init_lit_audit_log(
                        plan["plan_path"],
                        args.init_log,
                        overwrite=bool(args.overwrite_log),
                    )
                else:
                    log_info = _write_lit_audit_log_payload(
                        plan,
                        args.init_log,
                        plan_source="lit_audit_plan.json",
                        overwrite=bool(args.overwrite_log),
                    )
                plan["init_log"] = log_info
            if args.as_json:
                print(json.dumps(plan, indent=2))
            elif args.output:
                print(
                    f"[exoskeleton lit-audit plan] Planned {plan['n_queries']} queries "
                    f"across classes {plan['counts_by_class']}"
                )
                print(f"  plan   -> {plan['plan_path']}")
                print(f"  prompts-> {plan['prompts_path']}")
                if log_info:
                    print(f"  log    -> {log_info['log_path']} ({log_info['n_entries']} entries)")
            else:
                print(format_lit_audit_prompts_markdown(plan))
                if log_info:
                    print(
                        f"[exoskeleton lit-audit plan] Scaffolded audit log -> {log_info['log_path']}",
                        file=sys.stderr,
                    )
            return 0

        if args.lit_audit_command == "run":
            if args.backend != "edison":
                print(f"[exoskeleton lit-audit run] Unsupported backend: {args.backend}", file=sys.stderr)
                return 2
            try:
                res = run_lit_audit_edison(
                    args.plan_path,
                    args.output,
                    max_concurrent=args.max_concurrent,
                    timeout=args.timeout,
                )
            except (RuntimeError, ValueError, FileNotFoundError) as exc:
                print(f"[exoskeleton lit-audit run] ERROR: {exc}", file=sys.stderr)
                return 1
            print(json.dumps(res, indent=2))
            return 0 if res["ok"] else 1

        if args.lit_audit_command == "check":
            try:
                res = check_lit_audit_log(
                    args.log_path,
                    max_age_days=args.max_age_days,
                    require_all_resolved=not bool(args.allow_open),
                    ledger_dir=args.ledger,
                    questions_yaml=args.questions,
                )
            except (ValueError, FileNotFoundError) as exc:
                print(f"[exoskeleton lit-audit check] ERROR: {exc}", file=sys.stderr)
                return 1
            passed = bool(res["ok"]) and not (args.strict and bool(res["warnings"]))
            if args.as_json:
                out_payload = dict(res)
                out_payload["strict"] = bool(args.strict)
                out_payload["passed"] = passed
                print(json.dumps(out_payload, indent=2))
            else:
                status = "PASS" if passed else "FAIL"
                c = res["counts"]
                print(
                    f"[exoskeleton lit-audit check] {status} — total={c['total']} "
                    f"validated={c['validated']} patched={c['patched']} "
                    f"deferred={c['deferred_with_rationale']} open={c['open']} stale={c['stale']} "
                    f"errors={len(res['errors'])} warnings={len(res['warnings'])}"
                )
                for err in res["errors"]:
                    print(f"  ERROR: {err}")
                for warn in res["warnings"]:
                    print(f"  WARN : {warn}")
            return 0 if passed else 1

    return 2


if __name__ == "__main__":
    sys.exit(main())
