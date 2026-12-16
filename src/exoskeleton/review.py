"""Minimal fresh-context multi-LLM critic runner.

Invariants enforced:
  - True blind isolation: CLI critics execute inside a fresh empty temporary `cwd`
    with `CLAUDECODE` stripped and `~/.local/bin:/opt/homebrew/bin` on PATH.
  - Explicit evidence access control: closed-context by default (`allow_web=False`);
    opt-in live web search (`allow_web=True`) for literature scouts requiring verbatim
    URLs, DOIs, or PMIDs.
  - Logical-link auditing (`logic_auditor` + `link_ref`) alongside whole-draft review,
    plus a dedicated `gaps_and_questions` channel that feeds `notes.yaml` without
    falsely triggering defect gates.
  - Strict response parsing: truncated/malformed/prose-only outputs return `ok=False`.
  - Stable, target-aware IDs + atomic ratchet merge preserving existing YAML keys.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import yaml

ROLE_PROMPTS: dict[str, str] = {
    "evidence_skeptic": (
        "Act as an empirical skeptic. Hunt for unverified assertions, "
        "over-extrapolated study results, external counter-evidence, "
        "and caveats present in source summaries but omitted from the draft."
    ),
    "quantitative_auditor": (
        "Act as a quantitative & modeling auditor. Check unit and denominator "
        "consistency, intervals, horizons, arithmetic identities, and cross-study divergences. "
        "Whenever two studies modeling the same intervention diverge by >3x on ICER, cost, or "
        "health impact, explicitly check whether treated-pool vs. billed-flow mismatch, "
        "post-freeze bolted-on approximations, or incompatible eligibility/costing definitions "
        "explain the gap."
    ),
    "contrarian": (
        "Act as a structural & mechanistic contrarian. Look for omitted mechanisms, "
        "transportability failures across settings, internal contradictions between "
        "sections or studies, and claims whose confidence exceeds the evidence."
    ),
    "logic_auditor": (
        "Act as a formal logical-link and anti-failure-funnel auditor. Inspect EVERY claim's "
        "`derivation_chain` (step-1 -> step-2 -> step-3) and every `fact/study -> claim` link "
        "against the primary `facts.yaml` and `studies_audit.json` records. Specifically hunt for: "
        "(a) FAILURE-FUNNEL DRIFT where a summary or claim alters a number, denominator, year, "
        "time horizon, or qualifier from the primary fact; "
        "(b) CONFIDENCE LAUNDERING where observation-level certainty (e.g. a survey count) is "
        "silently inherited by an untested causal mechanism or policy recommendation; "
        "(c) non-sequiturs, scale mismatches (e.g. ratio vs excess-over-null), or scope jumps; "
        "(d) CROSS-STUDY DENOMINATOR / POOL MISMATCHES: whenever two studies evaluating the same "
        "intervention diverge by >3x on ICER or impact, flag whether treated-population vs. "
        "billed-cost denominators or target-eligibility rules differ; "
        "(e) cited facts/studies that do not actually back the step; and "
        "(f) downstream ripple effects if a fragile link breaks. Always populate `link_ref` "
        "(e.g., `C03:step-3` or `F18->C13`) for every finding."
    ),
    "literature_scout": (
        "Act as an independent literature & real-world evidence scout. Check the draft's "
        "claims against recent peer-reviewed trials, surveillance reports, and competing "
        "modeling papers (especially post-2023 work and counter-evidence). For every external "
        "finding, cite a verifiable URL, DOI, or PMID; never fabricate citations. Also flag "
        "important missing literature, blind spots, and high-value open research questions."
    ),
}

_VALID_QUESTION_KINDS = {"gap", "question", "untested_mechanism", "data_need"}
_VALID_RESOLVABILITY = {"existing_data_lookup", "in_silico_experiment", "empirical_measurement"}


@dataclass(frozen=True)
class CriticSpec:
    """Configuration for a single independent fresh-context critic."""

    name: str
    provider: str  # claude | codex | gemini | openai_api | anthropic_api
    role: str = "contrarian"
    model: str | None = None
    instructions: str | None = None
    allow_web: bool = False
    timeout_s: int = 360


@dataclass
class CriticResult:
    """Raw and parsed output from one independent critic run."""

    critic: CriticSpec
    ok: bool
    raw_text: str
    findings: list[dict[str, Any]] = field(default_factory=list)
    gaps_and_questions: list[dict[str, Any]] = field(default_factory=list)
    overall_reflection: str = ""
    error: str | None = None


def build_critic_prompt(
    draft_text: str,
    context_text: str,
    critic: CriticSpec,
) -> str:
    """Build an isolated, self-contained critique prompt (with optional web & link guidance)."""
    role_guidance = critic.instructions or ROLE_PROMPTS.get(
        critic.role,
        f"Act as an independent scientific reviewer focusing on: {critic.role}.",
    )
    if critic.allow_web:
        web_guidance = (
            "LIVE WEB / LITERATURE SEARCH IS ENABLED AND REQUIRED for this review. "
            "You MUST actively execute live web searches (`WebSearch`/`WebFetch` or `web_search`) "
            "to verify recent literature, trials, surveillance tables, and pricing — do NOT answer "
            "external checks purely from memory. Every external source you cite MUST include a "
            "verbatim URL, DOI, or PMID retrieved during this session in `evidence_basis`. If live "
            "search fails or is unreachable, explicitly prefix `evidence_basis` with `UNVERIFIED_OFFLINE:` "
            "so the pipeline never mistakes memory guesses for verified external lookups."
        )
    else:
        web_guidance = (
            "CLOSED-CONTEXT MODE: Audit strictly against the GROUNDED CONTEXT and DRAFT "
            "below (do not fabricate external citations)."
        )

    return (
        f"You are an independent scientific reviewer ({critic.name}, role: {critic.role}).\n"
        f"{role_guidance}\n"
        f"{web_guidance}\n\n"
        "Review the DRAFT below against the GROUNDED CONTEXT. Do not assume the draft is right. "
        "Be concise, concrete, and cite exact numbers, logical steps (`link_ref`), or IDs.\n\n"
        "Return ONLY a JSON object inside a ```json fenced block with schema:\n"
        "{\n"
        '  "overall_reflection": "<optional 1-2 paragraph big-picture critique: are we asking the right question, missing a paradigm, or overly anchored on one framing?>",\n'
        '  "findings": [\n'
        "    {\n"
        '      "severity": "pivotal" | "non_pivotal",\n'
        '      "targets": ["<claim_id_or_study_id_or_fact_id_or_general>"],\n'
        '      "link_ref": "<optional specific derivation step or edge, e.g. C03:step-3 or F18->C13>",\n'
        '      "summary": "<one-sentence concrete defect, logical leap, omission, or counter-evidence>",\n'
        '      "evidence_basis": "<exact data/table/study/URL/DOI/PMID backing this critique>",\n'
        '      "suggested_fix": "<what should change, qualify, or downgrade>"\n'
        "    }\n"
        "  ],\n"
        '  "gaps_and_questions": [\n'
        "    {\n"
        '      "targets": ["<claim_id_or_general>"],\n'
        '      "kind": "gap" | "question" | "untested_mechanism" | "data_need",\n'
        '      "resolvability": "existing_data_lookup" | "in_silico_experiment" | "empirical_measurement",\n'
        '      "question": "<high-value open question, blind spot, or missing test/data>",\n'
        '      "why_it_matters": "<how answering this could change a decision or credence>",\n'
        '      "suggested_action": "<concrete study, data lookup, or modeling check>"\n'
        "    }\n"
        "  ]\n"
        "}\n"
        'If there are no issues in a list, return an empty array `[]`.\n\n'
        "=== GROUNDED CONTEXT ===\n"
        f"{context_text}\n\n"
        "=== DRAFT TO CRITIQUE ===\n"
        f"{draft_text}\n"
    )


def parse_codex_jsonl(stdout: str) -> tuple[str, str | None]:
    """Extract final assistant text from `codex exec --json` JSONL; detect turn failures."""
    last_text = ""
    fail_err: str | None = None
    for line in stdout.splitlines():
        s = line.strip()
        if not s.startswith("{"):
            continue
        try:
            ev = json.loads(s)
        except ValueError:
            continue
        if not isinstance(ev, dict):
            continue
        if ev.get("type") in ("turn.failed", "error"):
            fail_err = json.dumps(ev)[:300]
        item = ev.get("item")
        if isinstance(item, dict) and item.get("type") == "agent_message" and item.get("text"):
            last_text = str(item["text"])
        elif isinstance(ev.get("text"), str) and ev.get("type") in ("message", "result"):
            last_text = ev["text"]
    if last_text:
        return last_text, None
    return "", fail_err or "codex JSONL contained no agent_message output"


def extract_review_payload(
    raw_text: str,
) -> tuple[list[dict[str, Any]] | None, list[dict[str, Any]], str | None]:
    """Strictly parse `{"findings": [...], "gaps_and_questions": [...]}` from critic output."""
    candidates: list[str] = []
    fenced = list(re.finditer(r"```(?:json)?\s*\n(.*?)```", raw_text, re.DOTALL | re.IGNORECASE))
    for match in reversed(fenced):
        candidates.append(match.group(1).strip())
    stripped = raw_text.strip()
    if stripped.startswith("{"):
        candidates.append(stripped)

    for cand in candidates:
        if not cand:
            continue
        try:
            parsed = json.loads(cand)
        except ValueError:
            continue
        if isinstance(parsed, dict) and isinstance(parsed.get("findings"), list):
            items = parsed["findings"]
            if not all(isinstance(x, dict) for x in items):
                return None, [], "malformed findings list (non-object element)"
            raw_gaps = parsed.get("gaps_and_questions")
            if raw_gaps is None:
                gaps: list[dict[str, Any]] = []
            elif isinstance(raw_gaps, list) and all(isinstance(x, dict) for x in raw_gaps):
                gaps = raw_gaps
            else:
                return None, [], "malformed gaps_and_questions list (expected list of objects)"
            return items, gaps, None

    return None, [], "no valid JSON `{\"findings\": [...]}` envelope found (truncated or non-JSON output)"


def extract_overall_reflection(raw_text: str) -> str:
    """Extract optional free-form `overall_reflection` essay from critic JSON output."""
    candidates: list[str] = []
    fenced = list(re.finditer(r"```(?:json)?\s*\n(.*?)```", raw_text, re.DOTALL | re.IGNORECASE))
    for match in reversed(fenced):
        candidates.append(match.group(1).strip())
    stripped = raw_text.strip()
    if stripped.startswith("{"):
        candidates.append(stripped)
    for cand in candidates:
        if not cand:
            continue
        try:
            parsed = json.loads(cand)
        except ValueError:
            continue
        if isinstance(parsed, dict) and isinstance(parsed.get("overall_reflection"), str):
            return parsed["overall_reflection"].strip()
    return ""


def extract_findings(raw_text: str) -> tuple[list[dict[str, Any]] | None, str | None]:
    """Backwards-compatible strict findings extractor."""
    findings, _, err = extract_review_payload(raw_text)
    return findings, err


def _normalize_severity(raw: Any) -> str:
    s = str(raw if raw is not None else "non_pivotal").strip().lower().replace("-", "_").replace(" ", "_")
    if s in ("non_pivotal", "not_pivotal", "minor", "low"):
        return "non_pivotal"
    if s in ("pivotal", "critical", "high", "pivotal_direction", "pivotal_magnitude"):
        return "pivotal"
    raise ValueError(f"Unrecognized critique severity: {raw!r}")


def _normalize_targets(raw_targets: Any) -> list[str]:
    if raw_targets is None:
        return ["general"]
    if isinstance(raw_targets, str):
        return [raw_targets.strip()] if raw_targets.strip() else ["general"]
    return [str(t).strip() for t in raw_targets if t is not None and str(t).strip()] or ["general"]


def _build_clean_env() -> dict[str, str]:
    env = os.environ.copy()
    env.pop("CLAUDECODE", None)
    extra_bins = [
        str(Path.home() / ".local" / "bin"),
        "/opt/homebrew/bin",
        "/usr/local/bin",
    ]
    existing = env.get("PATH", "")
    prefix = ":".join(b for b in extra_bins if b not in existing.split(":"))
    env["PATH"] = f"{prefix}:{existing}" if prefix else existing
    return env


def _build_cli_command(critic: CriticSpec) -> list[str]:
    """Construct exact CLI argv for claude, codex, or gemini respecting `allow_web`."""
    provider = critic.provider.lower()
    if provider == "claude":
        if critic.allow_web:
            cmd = [
                "claude",
                "--print",
                "--permission-mode=bypassPermissions",
                "--tools=WebSearch,WebFetch",
                "--allowedTools=WebSearch,WebFetch",
                "--disallowedTools=Write,Edit,Bash,Read,Glob,Grep",
            ]
        else:
            cmd = [
                "claude",
                "--print",
                "--permission-mode=bypassPermissions",
                "--disallowedTools=Write,Edit,Bash,WebFetch,WebSearch,Read,Glob,Grep",
            ]
        if critic.model:
            cmd += ["--model", critic.model]
        return cmd

    if provider == "codex":
        cmd = ["codex"]
        if critic.allow_web:
            cmd.append("--search")
        cmd += [
            "exec",
            "--sandbox",
            "read-only",
            "--ephemeral",
            "--skip-git-repo-check",
            "--json",
        ]
        if critic.model:
            cmd += ["--model", critic.model]
        cmd.append("-")
        return cmd

    if provider == "gemini":
        cmd = [
            "gemini",
            "--approval-mode",
            "plan",
            "--skip-trust",
            "-o",
            "text",
        ]
        if critic.model:
            cmd += ["-m", critic.model]
        cmd += ["-p", "Follow the review instructions provided via stdin."]
        return cmd

    raise ValueError(f"Unsupported CLI provider: '{critic.provider}'")


def _run_cli_subprocess(
    cmd: list[str],
    prompt: str,
    timeout_s: int,
) -> str:
    with tempfile.TemporaryDirectory(prefix="exoskeleton_critic_") as isolated_cwd:
        proc = subprocess.run(
            cmd,
            input=prompt,
            text=True,
            capture_output=True,
            cwd=isolated_cwd,
            env=_build_clean_env(),
            timeout=timeout_s,
            check=False,
        )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()[-500:]
        raise RuntimeError(f"Command {cmd[0]} failed (rc={proc.returncode}): {err}")
    return proc.stdout


def _invoke_provider(prompt: str, critic: CriticSpec) -> str:
    provider = critic.provider.lower()

    if provider in ("claude", "gemini"):
        return _run_cli_subprocess(_build_cli_command(critic), prompt, critic.timeout_s)

    if provider == "codex":
        raw = _run_cli_subprocess(_build_cli_command(critic), prompt, critic.timeout_s)
        text, err = parse_codex_jsonl(raw)
        if err:
            raise RuntimeError(err)
        return text

    if provider == "openai_api":
        from openai import OpenAI  # type: ignore

        key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not key:
            raise RuntimeError("OPENAI_API_KEY not set")
        client = OpenAI(api_key=key, timeout=float(critic.timeout_s))
        resp = client.chat.completions.create(
            model=critic.model or "gpt-4.1",
            messages=[{"role": "user", "content": prompt}],
        )
        choice = resp.choices[0]
        if getattr(choice, "finish_reason", None) == "length":
            raise RuntimeError("openai_api response truncated (finish_reason=length)")
        return choice.message.content or ""

    if provider == "anthropic_api":
        from anthropic import Anthropic  # type: ignore

        key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
        if not key:
            raise RuntimeError("ANTHROPIC_API_KEY not set")
        client = Anthropic(api_key=key, timeout=float(critic.timeout_s))
        resp = client.messages.create(
            model=critic.model or "claude-sonnet-4-6",
            max_tokens=8192,
            messages=[{"role": "user", "content": prompt}],
        )
        if getattr(resp, "stop_reason", None) == "max_tokens":
            raise RuntimeError("anthropic_api response truncated (stop_reason=max_tokens)")
        parts = [b.text for b in resp.content if getattr(b, "type", "") == "text"]
        return "\n".join(parts)

    raise ValueError(f"Unsupported critic provider: '{critic.provider}'")


def run_blind_review_panel(
    draft_text: str,
    context_text: str,
    critics: Sequence[CriticSpec],
    *,
    runner_overrides: dict[str, Callable[[str, CriticSpec], str]] | None = None,
    max_workers: int | None = None,
) -> list[CriticResult]:
    """Run independent critics in parallel isolated fresh contexts."""
    overrides = runner_overrides or {}

    def _run_one(spec: CriticSpec) -> CriticResult:
        prompt = build_critic_prompt(draft_text, context_text, spec)
        raw = ""
        try:
            fn = overrides.get(spec.name) or overrides.get(spec.provider)
            raw = fn(prompt, spec) if fn is not None else _invoke_provider(prompt, spec)
            findings, raw_gaps, parse_err = extract_review_payload(raw)
            if parse_err is not None or findings is None:
                return CriticResult(critic=spec, ok=False, raw_text=raw, findings=[], error=parse_err)

            normalized: list[dict[str, Any]] = []
            for idx, f in enumerate(findings):
                summary = str(f.get("summary") or "").strip()
                if not summary:
                    return CriticResult(
                        critic=spec,
                        ok=False,
                        raw_text=raw,
                        findings=[],
                        error=f"finding #{idx + 1} missing non-empty 'summary'",
                    )
                sev = _normalize_severity(f.get("severity"))
                targets = _normalize_targets(f.get("targets"))
                link_ref = str(f.get("link_ref") or "").strip() or None
                sig_payload = f"{spec.provider}|{spec.role}|{','.join(sorted(targets))}|{link_ref or ''}|{summary}"
                sig = hashlib.sha256(sig_payload.encode("utf-8")).hexdigest()[:8]
                item: dict[str, Any] = {
                    "critique_id": f"CR-{spec.provider}-{sig}",
                    "author": spec.name,
                    "provider": spec.provider,
                    "model": spec.model,
                    "role": spec.role,
                    "web_enabled": spec.allow_web,
                    "severity": sev,
                    "status": "open",
                    "targets": targets,
                    "summary": summary,
                    "evidence_basis": str(f.get("evidence_basis") or "").strip(),
                    "suggested_fix": str(f.get("suggested_fix") or "").strip(),
                }
                if link_ref:
                    item["link_ref"] = link_ref
                normalized.append(item)

            norm_gaps: list[dict[str, Any]] = []
            for g in raw_gaps:
                qtext = str(g.get("question") or g.get("text") or g.get("summary") or "").strip()
                if not qtext:
                    continue
                targets = _normalize_targets(g.get("targets"))
                raw_kind = str(g.get("kind") or "question").strip().lower().replace("-", "_").replace(" ", "_")
                kind = raw_kind if raw_kind in _VALID_QUESTION_KINDS else "question"
                qsig = hashlib.sha256(
                    f"{spec.provider}|{spec.role}|{','.join(sorted(targets))}|{qtext}".encode("utf-8")
                ).hexdigest()[:8]
                gap_entry: dict[str, Any] = {
                    "note_id": f"Q-{spec.provider}-{qsig}",
                    "author": spec.name,
                    "provider": spec.provider,
                    "role": spec.role,
                    "kind": kind,
                    "targets": targets,
                    "text": qtext,
                    "why_it_matters": str(g.get("why_it_matters") or "").strip(),
                    "suggested_action": str(g.get("suggested_action") or "").strip(),
                }
                raw_res = str(g.get("resolvability") or "").strip().lower().replace("-", "_").replace(" ", "_")
                if raw_res in _VALID_RESOLVABILITY:
                    gap_entry["resolvability"] = raw_res
                norm_gaps.append(gap_entry)

            return CriticResult(
                critic=spec,
                ok=True,
                raw_text=raw,
                findings=normalized,
                gaps_and_questions=norm_gaps,
                overall_reflection=extract_overall_reflection(raw),
            )
        except Exception as exc:
            return CriticResult(critic=spec, ok=False, raw_text=raw, findings=[], error=str(exc))

    results: list[CriticResult] = []
    workers = max_workers or max(1, min(len(critics), 4))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        future_map = {pool.submit(_run_one, c): i for i, c in enumerate(critics)}
        ordered: list[tuple[int, CriticResult]] = []
        for fut in as_completed(future_map):
            ordered.append((future_map[fut], fut.result()))
        for _, res in sorted(ordered, key=lambda x: x[0]):
            results.append(res)
    return results


def _atomic_ratchet_merge(
    path: Path,
    section: str,
    id_field: str,
    new_items: Sequence[dict[str, Any]],
) -> dict[str, int]:
    doc: dict[str, Any] = {}
    existing: list[dict[str, Any]] = []
    if path.exists():
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            doc = dict(raw)
            existing = list(raw.get(section) or [])
        elif isinstance(raw, list):
            existing = list(raw)
        elif raw is not None:
            raise ValueError(f"{path}: unexpected YAML structure for {section} file")

    seen_ids = {str(item.get(id_field)) for item in existing}
    added = 0
    for item in new_items:
        iid = str(item[id_field])
        if iid in seen_ids:
            continue
        existing.append(item)
        seen_ids.add(iid)
        added += 1

    doc[section] = existing
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(
        yaml.safe_dump(doc, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    os.replace(tmp_path, path)
    return {"added": added, "total": len(existing)}


def merge_critiques_yaml(
    critiques_path: Path | str,
    panel_results: Sequence[CriticResult],
) -> dict[str, int]:
    """Atomically ratchet-append newly found critiques while preserving unrelated YAML keys."""
    items = [f for res in panel_results if res.ok for f in res.findings]
    return _atomic_ratchet_merge(Path(critiques_path), "critiques", "critique_id", items)


def merge_notes_yaml(
    notes_path: Path | str,
    panel_results: Sequence[CriticResult],
) -> dict[str, int]:
    """Atomically ratchet-append surfaced gaps & open questions into `notes.yaml`."""
    items = [q for res in panel_results if res.ok for q in res.gaps_and_questions]
    return _atomic_ratchet_merge(Path(notes_path), "notes", "note_id", items)


def format_review_digest(panel_results: Sequence[CriticResult]) -> str:
    """Render a concise Markdown digest of independent multi-model critiques & open questions."""
    lines = ["# Independent Multi-Model Review Digest", ""]
    for res in panel_results:
        mode = "web-enabled" if res.critic.allow_web else "closed-context"
        header = f"## {res.critic.name} (`{res.critic.provider}` · role: `{res.critic.role}` · {mode})"
        lines.append(header)
        if not res.ok:
            lines.append(f"- **ERROR:** {res.error}")
            lines.append("")
            continue
        if res.overall_reflection:
            lines.append(f"> **Big-Picture Reflection:** {res.overall_reflection}")
            lines.append("")
        if not res.findings:
            lines.append("- No substantive defects flagged.")
        else:
            for f in res.findings:
                targets = ", ".join(f["targets"]) if f["targets"] else "general"
                link_tag = f" · link `{f['link_ref']}`" if f.get("link_ref") else ""
                lines.append(
                    f"- **[{f['severity'].upper()}] `{f['critique_id']}`** ({targets}{link_tag}): {f['summary']}"
                )
                if f.get("evidence_basis"):
                    lines.append(f"  - *Basis:* {f['evidence_basis']}")
                if f.get("suggested_fix"):
                    lines.append(f"  - *Fix:* {f['suggested_fix']}")
        if res.gaps_and_questions:
            lines.append("")
            lines.append("### Gaps, Blind Spots & Open Questions")
            for g in res.gaps_and_questions:
                targets = ", ".join(g["targets"]) if g["targets"] else "general"
                lines.append(
                    f"- **[{str(g.get('kind', 'question')).upper()}] `{g['note_id']}`** ({targets}): {g['text']}"
                )
                if g.get("why_it_matters"):
                    lines.append(f"  - *Why it matters:* {g['why_it_matters']}")
                if g.get("suggested_action"):
                    lines.append(f"  - *Suggested action:* {g['suggested_action']}")
        lines.append("")
    return "\n".join(lines).strip() + "\n"
