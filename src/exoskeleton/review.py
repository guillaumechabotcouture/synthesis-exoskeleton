"""Minimal fresh-context multi-LLM critic runner.

Invariants enforced:
  - True blind isolation: CLI critics execute inside a fresh empty temporary `cwd`
    with `CLAUDECODE` stripped and `~/.local/bin:/opt/homebrew/bin` on PATH.
  - Strict response parsing: truncated/malformed/prose-only outputs return `ok=False`
    (never masquerading as `0 findings / clean bill of health`).
  - Stable, target-aware critique IDs + atomic ratchet merge preserving existing keys.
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
        "consistency, intervals, horizons, arithmetic identities, and cross-study divergences."
    ),
    "contrarian": (
        "Act as a structural & mechanistic contrarian. Look for omitted mechanisms, "
        "transportability failures across settings, internal contradictions between "
        "sections or studies, and claims whose confidence exceeds the evidence."
    ),
}


@dataclass(frozen=True)
class CriticSpec:
    """Configuration for a single independent fresh-context critic."""

    name: str
    provider: str  # claude | codex | gemini | openai_api | anthropic_api
    role: str = "contrarian"
    model: str | None = None
    instructions: str | None = None
    timeout_s: int = 360


@dataclass
class CriticResult:
    """Raw and parsed output from one independent critic run."""

    critic: CriticSpec
    ok: bool
    raw_text: str
    findings: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None


def build_critic_prompt(
    draft_text: str,
    context_text: str,
    critic: CriticSpec,
) -> str:
    """Build an isolated, self-contained critique prompt."""
    role_guidance = critic.instructions or ROLE_PROMPTS.get(
        critic.role,
        f"Act as an independent scientific reviewer focusing on: {critic.role}.",
    )
    return (
        f"You are an independent scientific reviewer ({critic.name}, role: {critic.role}).\n"
        f"{role_guidance}\n\n"
        "Review the DRAFT below against the GROUNDED CONTEXT. Do not assume the draft is right. "
        "Be concise, concrete, and cite exact numbers or IDs where relevant.\n\n"
        "Return ONLY a JSON object inside a ```json fenced block with schema:\n"
        "{\n"
        '  "findings": [\n'
        "    {\n"
        '      "severity": "pivotal" | "non_pivotal",\n'
        '      "targets": ["<claim_id_or_study_id_or_fact_id_or_general>"],\n'
        '      "summary": "<one-sentence concrete defect, omission, or contradiction>",\n'
        '      "evidence_basis": "<exact data/table/study/citation backing this critique>",\n'
        '      "suggested_fix": "<what should change or be downgraded>"\n'
        "    }\n"
        "  ]\n"
        "}\n"
        'If there are no substantive issues, return `{"findings": []}`.\n\n'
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


def extract_findings(raw_text: str) -> tuple[list[dict[str, Any]] | None, str | None]:
    """Strictly parse `{"findings": [...]}` from fenced JSON or raw JSON.

    Returns `(findings, None)` only when a valid envelope is present; otherwise
    returns `(None, error_reason)` so truncated/garbled output NEVER looks clean.
    """
    candidates: list[str] = []
    # Prefer the LAST fenced json block (avoids earlier quoted snippets shadowing output)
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
            if all(isinstance(x, dict) for x in items):
                return items, None
            return None, "malformed findings list (non-object element)"

    return None, "no valid JSON `{\"findings\": [...]}` envelope found (truncated or non-JSON output)"


def _normalize_severity(raw: Any) -> str:
    s = str(raw if raw is not None else "non_pivotal").strip().lower().replace("-", "_").replace(" ", "_")
    if s in ("non_pivotal", "not_pivotal", "minor", "low"):
        return "non_pivotal"
    if s in ("pivotal", "critical", "high", "pivotal_direction", "pivotal_magnitude"):
        return "pivotal"
    raise ValueError(f"Unrecognized critique severity: {raw!r}")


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

    if provider == "claude":
        cmd = [
            "claude",
            "--print",
            "--permission-mode=bypassPermissions",
            "--disallowedTools=Write,Edit,Bash,WebFetch,WebSearch,Read,Glob,Grep",
        ]
        if critic.model:
            cmd += ["--model", critic.model]
        return _run_cli_subprocess(cmd, prompt, critic.timeout_s)

    if provider == "codex":
        cmd = [
            "codex",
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
        raw = _run_cli_subprocess(cmd, prompt, critic.timeout_s)
        text, err = parse_codex_jsonl(raw)
        if err:
            raise RuntimeError(err)
        return text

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
        return _run_cli_subprocess(cmd, prompt, critic.timeout_s)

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
            model=critic.model or "claude-sonnet-4-5",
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
            findings, parse_err = extract_findings(raw)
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
                raw_targets = f.get("targets")
                if raw_targets is None:
                    targets = ["general"]
                elif isinstance(raw_targets, str):
                    targets = [raw_targets.strip()] if raw_targets.strip() else ["general"]
                else:
                    targets = [str(t).strip() for t in raw_targets if t is not None and str(t).strip()] or ["general"]

                sig_payload = f"{spec.provider}|{spec.role}|{','.join(sorted(targets))}|{summary}"
                sig = hashlib.sha256(sig_payload.encode("utf-8")).hexdigest()[:8]
                normalized.append(
                    {
                        "critique_id": f"CR-{spec.provider}-{sig}",
                        "author": spec.name,
                        "provider": spec.provider,
                        "model": spec.model,
                        "role": spec.role,
                        "severity": sev,
                        "status": "open",
                        "targets": targets,
                        "summary": summary,
                        "evidence_basis": str(f.get("evidence_basis") or "").strip(),
                        "suggested_fix": str(f.get("suggested_fix") or "").strip(),
                    }
                )
            return CriticResult(critic=spec, ok=True, raw_text=raw, findings=normalized)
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


def merge_critiques_yaml(
    critiques_path: Path | str,
    panel_results: Sequence[CriticResult],
) -> dict[str, int]:
    """Atomically ratchet-append newly found critiques while preserving unrelated YAML keys."""
    path = Path(critiques_path)
    doc: dict[str, Any] = {}
    existing: list[dict[str, Any]] = []
    if path.exists():
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            doc = dict(raw)
            existing = list(raw.get("critiques") or [])
        elif isinstance(raw, list):
            existing = list(raw)
        elif raw is not None:
            raise ValueError(f"{path}: unexpected YAML structure for critiques file")

    seen_ids = {str(item.get("critique_id")) for item in existing}
    added = 0
    for res in panel_results:
        if not res.ok:
            continue
        for finding in res.findings:
            cid = str(finding["critique_id"])
            if cid in seen_ids:
                continue
            existing.append(finding)
            seen_ids.add(cid)
            added += 1

    doc["critiques"] = existing
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(
        yaml.safe_dump(doc, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    os.replace(tmp_path, path)
    return {"added": added, "total": len(existing)}


def format_review_digest(panel_results: Sequence[CriticResult]) -> str:
    """Render a concise Markdown digest of independent multi-model critiques."""
    lines = ["# Independent Multi-Model Review Digest", ""]
    for res in panel_results:
        header = f"## {res.critic.name} (`{res.critic.provider}` · role: `{res.critic.role}`)"
        lines.append(header)
        if not res.ok:
            lines.append(f"- **ERROR:** {res.error}")
            lines.append("")
            continue
        if not res.findings:
            lines.append("- No substantive issues flagged.")
            lines.append("")
            continue
        for f in res.findings:
            targets = ", ".join(f["targets"]) if f["targets"] else "general"
            lines.append(
                f"- **[{f['severity'].upper()}] `{f['critique_id']}`** ({targets}): {f['summary']}"
            )
            if f.get("evidence_basis"):
                lines.append(f"  - *Basis:* {f['evidence_basis']}")
            if f.get("suggested_fix"):
                lines.append(f"  - *Fix:* {f['suggested_fix']}")
        lines.append("")
    return "\n".join(lines).strip() + "\n"
