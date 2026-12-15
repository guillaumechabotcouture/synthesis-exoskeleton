"""Minimal fresh-context multi-LLM critic runner.

Invokes independent frontier models in clean, isolated contexts (no shared chat
history or debate bureaucracy), extracts structured findings, and appends them
non-destructively into a project-local `critiques.yaml` (ratchet memory).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import yaml

ROLE_PROMPTS: dict[str, str] = {
    "evidence_skeptic": (
        "Act as a clinical/empirical skeptic. Hunt for unverified assertions, "
        "over-extrapolated trial or survey results, external counter-evidence, "
        "and caveats present in source summaries but omitted from the draft."
    ),
    "quantitative_auditor": (
        "Act as a quantitative & health-economics auditor. Check unit/denominator "
        "consistency, cashable vs. non-cashable savings, credible intervals, "
        "budget-cap arithmetic, and cross-study divergences."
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
    provider: str  # claude | codex | gemini | openai_api | anthropic_api | custom
    role: str = "contrarian"
    model: str | None = None
    instructions: str | None = None
    timeout_s: int = 300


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
        "Return your critique as a JSON object inside a ```json fenced block with schema:\n"
        "{\n"
        '  "findings": [\n'
        "    {\n"
        '      "severity": "pivotal" | "non_pivotal",\n'
        '      "targets": ["<claim_id_or_study_id>"],\n'
        '      "summary": "<one-sentence concrete defect, omission, or contradiction>",\n'
        '      "evidence_basis": "<exact data/table/trial/citation backing this critique>",\n'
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


def parse_codex_jsonl(stdout: str) -> str:
    """Extract the final assistant text from `codex exec --json` JSONL output."""
    last_text = ""
    for line in stdout.splitlines():
        s = line.strip()
        if not s.startswith("{"):
            continue
        try:
            ev = json.loads(s)
        except ValueError:
            continue
        if isinstance(ev, dict):
            item = ev.get("item")
            if isinstance(item, dict) and item.get("type") == "agent_message" and item.get("text"):
                last_text = str(item["text"])
            elif isinstance(ev.get("text"), str) and ev.get("type") in ("message", "result"):
                last_text = ev["text"]
    return last_text or stdout


def extract_findings(raw_text: str) -> list[dict[str, Any]]:
    """Extract structured findings from a ```json / ```yaml block or raw JSON response."""
    candidates: list[str] = []
    for match in re.finditer(r"```(?:json|yaml)?\s*\n(.*?)```", raw_text, re.DOTALL | re.IGNORECASE):
        candidates.append(match.group(1).strip())
    candidates.append(raw_text.strip())

    for cand in candidates:
        if not cand:
            continue
        parsed: Any = None
        try:
            parsed = json.loads(cand)
        except ValueError:
            try:
                parsed = yaml.safe_load(cand)
            except Exception:
                continue
        if isinstance(parsed, dict) and isinstance(parsed.get("findings"), list):
            return [f for f in parsed["findings"] if isinstance(f, dict)]
        if isinstance(parsed, list) and all(isinstance(x, dict) for x in parsed):
            return parsed
    return []


def _run_cli_subprocess(
    cmd: list[str],
    prompt: str,
    cwd: Path | None,
    timeout_s: int,
) -> str:
    proc = subprocess.run(
        cmd,
        input=prompt,
        text=True,
        capture_output=True,
        cwd=str(cwd) if cwd else None,
        timeout=timeout_s,
        check=False,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()[-500:]
        raise RuntimeError(f"Command {cmd[0]} failed (rc={proc.returncode}): {err}")
    return proc.stdout


def _invoke_provider(
    prompt: str,
    critic: CriticSpec,
    cwd: Path | None = None,
) -> str:
    provider = critic.provider.lower()

    if provider == "claude":
        cmd = ["claude", "--print"]
        if critic.model:
            cmd += ["--model", critic.model]
        return _run_cli_subprocess(cmd, prompt, cwd, critic.timeout_s)

    if provider == "codex":
        # Always pass prompt via stdin (`-`) to avoid Linux MAX_ARG_STRLEN (Errno 7).
        cmd = [
            "codex",
            "exec",
            "--sandbox",
            "read-only",
            "--skip-git-repo-check",
            "--json",
        ]
        if critic.model:
            cmd += ["--model", critic.model]
        cmd.append("-")
        raw = _run_cli_subprocess(cmd, prompt, cwd, critic.timeout_s)
        return parse_codex_jsonl(raw)

    if provider == "gemini":
        cmd = ["gemini"]
        if critic.model:
            cmd += ["-m", critic.model]
        return _run_cli_subprocess(cmd, prompt, cwd, critic.timeout_s)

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
        return resp.choices[0].message.content or ""

    if provider == "anthropic_api":
        from anthropic import Anthropic  # type: ignore

        key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
        if not key:
            raise RuntimeError("ANTHROPIC_API_KEY not set")
        client = Anthropic(api_key=key, timeout=float(critic.timeout_s))
        resp = client.messages.create(
            model=critic.model or "claude-sonnet-4-5",
            max_tokens=4096,
            messages=[{"role": "user", "content": prompt}],
        )
        parts = [b.text for b in resp.content if getattr(b, "type", "") == "text"]
        return "\n".join(parts)

    raise ValueError(f"Unsupported critic provider: '{critic.provider}'")


def run_blind_review_panel(
    draft_text: str,
    context_text: str,
    critics: Sequence[CriticSpec],
    *,
    cwd: Path | None = None,
    runner_overrides: dict[str, Callable[[str, CriticSpec], str]] | None = None,
    max_workers: int | None = None,
) -> list[CriticResult]:
    """Run independent critics in parallel fresh contexts (blind to each other)."""
    overrides = runner_overrides or {}

    def _run_one(spec: CriticSpec) -> CriticResult:
        prompt = build_critic_prompt(draft_text, context_text, spec)
        try:
            fn = overrides.get(spec.name) or overrides.get(spec.provider)
            raw = fn(prompt, spec) if fn is not None else _invoke_provider(prompt, spec, cwd=cwd)
            findings = extract_findings(raw)
            normalized: list[dict[str, Any]] = []
            for f in findings:
                summary = str(f.get("summary", "")).strip()
                if not summary:
                    continue
                sig = hashlib.sha256(f"{spec.name}|{summary}".encode("utf-8")).hexdigest()[:8]
                sev = str(f.get("severity", "non_pivotal")).lower()
                if sev not in ("pivotal", "non_pivotal"):
                    sev = "pivotal" if "pivotal" in sev else "non_pivotal"
                targets = f.get("targets", [])
                if isinstance(targets, str):
                    targets = [targets]
                normalized.append(
                    {
                        "critique_id": f"CR-{spec.name}-{sig}",
                        "author": spec.name,
                        "provider": spec.provider,
                        "role": spec.role,
                        "severity": sev,
                        "status": "open",
                        "targets": [str(t) for t in (targets or [])],
                        "summary": summary,
                        "evidence_basis": str(f.get("evidence_basis", "")).strip(),
                        "suggested_fix": str(f.get("suggested_fix", "")).strip(),
                    }
                )
            return CriticResult(critic=spec, ok=True, raw_text=raw, findings=normalized)
        except Exception as exc:
            return CriticResult(critic=spec, ok=False, raw_text="", findings=[], error=str(exc))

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
    """Ratchet-append newly found critiques into `critiques.yaml` without erasing prior entries."""
    path = Path(critiques_path)
    existing: list[dict[str, Any]] = []
    if path.exists():
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            existing = list(raw.get("critiques") or [])
        elif isinstance(raw, list):
            existing = list(raw)

    seen_ids = {str(item.get("critique_id")) for item in existing}
    added = 0
    for res in panel_results:
        for finding in res.findings:
            cid = str(finding["critique_id"])
            if cid in seen_ids:
                continue
            existing.append(finding)
            seen_ids.add(cid)
            added += 1

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump({"critiques": existing}, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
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
