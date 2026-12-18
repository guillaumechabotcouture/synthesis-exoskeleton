"""Domain-general packager for runnable, AI- & colleague-inspectable evidence bundles.

Builds a clean, self-contained directory (and optional verified `.zip`) containing:
  - `MANIFEST.json` — machine-readable inventory, audit telemetry, provenance & hygiene summary
  - `AI_README.md` — honest human vs. AI provenance disclosure, quarantine rules & study index
  - `REPRODUCE.md` — per-study reproduction guide using bundled non-sealed inputs
  - `synthesis/` — brief, Evidence Packets, portable YAML ledger, and sanitized audits
  - `studies/<study_id>/` — outputs, pure model code, audit JSONs, and safe non-sealed
    training data (`data_collected/` and/or `data/`)

Fail-closed hygiene rules strictly scrub/exclude:
  - API keys / credentials (`sk-ant-`, `sk-proj-`, `ghp_`, `AIza`, `AccountKey=`, `SharedAccessSignature`)
  - Sealed holdouts & redacted folders (`holdouts.csv`, `*rct_holdout*`, `raw_archives`,
    `local_redacted`, `withhold*`)
  - Binary/cache artifacts (`__pycache__`, `.git`, `.pyc`, `.npz`, `.pkl`, etc.)
  - Oversized files (`> max_data_file_mb`, default 15 MB)
  - Local user home directory paths (`/Users/<user>`, `/home/<user>`, `C:\\Users\\<user>`)
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import re
import shutil
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Sequence

import yaml

from exoskeleton.audit import (
    audit_quarantine_compliance,
    audit_study_dir,
    is_study_quarantined,
)
from exoskeleton.ledger import load_ledger, summarize_review_provenance
from exoskeleton.publish import _format_parameter_health, _md_cell, _plural, _safe_filename_stem

ALLOWED_OUTPUT_EXTS = {".md", ".json", ".yaml", ".yml", ".csv", ".png", ".txt"}
ALLOWED_MODEL_EXTS = {".py", ".md", ".json", ".yaml", ".yml", ".txt", ".sh", ".toml"}
ALLOWED_DATA_EXTS = {".csv", ".tsv", ".json", ".yaml", ".yml", ".md", ".txt"}
TEXT_SCAN_EXTS = {".md", ".json", ".yaml", ".yml", ".py", ".txt", ".csv", ".tsv", ".sh", ".toml"}

ALLOWED_SEAL_AUDIT_FILENAMES = {"holdout_seal_audit.json"}

FORBIDDEN_FILENAMES = {
    "holdouts.csv",
    "holdout.csv",
    ".env",
    ".env.local",
    ".ds_store",
    "id_rsa",
    "id_ed25519",
}
FORBIDDEN_DIR_NAMES = {
    "__pycache__",
    "_cache",
    "staged",
    "v3_logs",
    ".git",
    ".pytest_cache",
    "raw_archives",
    "local_redacted",
    ".venv",
    "venv",
    "node_modules",
}
FORBIDDEN_EXTS = {
    ".pyc",
    ".pyo",
    ".nbc",
    ".nbi",
    ".pkl",
    ".pickle",
    ".npz",
    ".key",
    ".pem",
    ".p12",
}

SECRET_PATTERNS = [
    re.compile(r"sk-ant-[A-Za-z0-9_\-]{10,}"),
    re.compile(r"sk-proj-[A-Za-z0-9_\-]{10,}"),
    re.compile(r"sk-svcacct-[A-Za-z0-9_\-]{16,}"),
    re.compile(r"ghp_[A-Za-z0-9]{16,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"AIza[0-9A-Za-z_\-]{20,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"AccountKey=[A-Za-z0-9+/=]{16,}"),
    re.compile(r"SharedAccessSignature\s+sr="),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
]

_LOCAL_HOME_PATTERNS = [
    re.compile(r"(?<![A-Za-z0-9_.-])/Users/[^/\s\"'`<>|]+"),
    re.compile(r"(?<![A-Za-z0-9_.-])/home/[^/\s\"'`<>|]+"),
    re.compile(r"[A-Za-z]:\\Users\\[^\\\s\"'`<>|]+"),
]

_CODE_ONLY_EXTS = {".py", ".r", ".jl", ".m", ".stan", ".c", ".cpp"}

TOP_STUDY_AUDIT_FILES = [
    "decision_contract.yaml",
    "cross_model_critique.json",
    "cal_pre_policy_critique.json",
    "cross_model_signoff.json",
    "v3_verify_report.json",
    "v3_verify_cal_report.json",
    "v3_handoff.json",
    "v3_run_meta.json",
    "run_meta.json",
    "verify_report.json",
]


def _is_forbidden_dir_name(name: str) -> str | None:
    low = name.lower()
    if low in FORBIDDEN_DIR_NAMES:
        return "sealed_or_redacted" if low in ("raw_archives", "local_redacted") else "cache_or_vcs"
    if (
        low.startswith(("withhold", "withheld", "sealed_holdout"))
        or "rct_holdout" in low
        or "local_redacted" in low
        or "raw_archives" in low
    ):
        return "sealed_or_redacted"
    return None


def _forbidden_reason(p: Path, *, rel_to: Path | None = None) -> str | None:
    """Return a non-empty reason string if `p` is forbidden in shareable bundles, else None."""
    check_parts = p.relative_to(rel_to).parts if (rel_to is not None and p.is_relative_to(rel_to)) else p.parts
    for part in check_parts[:-1]:
        d_reason = _is_forbidden_dir_name(part)
        if d_reason is not None:
            return d_reason

    name_low = p.name.lower()
    if name_low in ALLOWED_SEAL_AUDIT_FILENAMES:
        return None
    if name_low in FORBIDDEN_FILENAMES or name_low.startswith(".env."):
        return "sealed_or_redacted" if name_low in ("holdouts.csv", "holdout.csv") else "forbidden_file"
    if (
        (name_low.startswith(("holdouts.", "holdout.")) and p.suffix.lower() not in _CODE_ONLY_EXTS)
        or name_low.startswith(("sealed_holdout", "withhold", "withheld"))
        or "holdouts.csv" in name_low
        or "rct_holdout" in name_low
        or "local_redacted" in name_low
        or "raw_archives" in name_low
    ):
        return "sealed_or_redacted"
    if p.suffix.lower() in FORBIDDEN_EXTS:
        return "cache_or_binary"
    return None


def _is_symlink_or_escapes_root(p: Path, bound_root: Path | None) -> bool:
    """Return True if `p` (or any parent up to `bound_root`) is a symlink or escapes `bound_root`."""
    if p.is_symlink():
        return True
    if bound_root is None:
        return False
    cur = p.parent
    resolved_bound = bound_root.resolve()
    while cur != bound_root and cur != cur.parent:
        if cur.is_symlink():
            return True
        if cur == resolved_bound:
            break
        cur = cur.parent
    try:
        resolved_p = p.resolve(strict=True)
    except OSError:
        return True
    return not resolved_p.is_relative_to(resolved_bound)


def _contains_secret(text: str) -> str | None:
    for pat in SECRET_PATTERNS:
        if pat.search(text):
            return pat.pattern
    return None


def sanitize_local_paths(text: str, *, extra_replacements: Sequence[tuple[str, str]] = ()) -> str:
    """Replace explicit workspace roots (longest first) and local user home paths with portable placeholders."""
    out = text
    for old, new in sorted(extra_replacements, key=lambda pair: len(pair[0]), reverse=True):
        if old:
            out = out.replace(old, new)
    for pat in _LOCAL_HOME_PATTERNS:
        out = pat.sub("<user_home>", out)
    return out


def _matches_exclude_patterns(
    src: Path,
    rel_to: Path | None,
    exclude_patterns: Sequence[str],
) -> bool:
    if not exclude_patterns:
        return False
    rel_posix = (
        src.relative_to(rel_to).as_posix()
        if (rel_to is not None and src.is_relative_to(rel_to))
        else src.name
    )
    rel_pure = PurePosixPath(rel_posix)
    for raw_pat in exclude_patterns:
        pat = str(raw_pat or "").strip()
        if not pat:
            continue
        if (
            fnmatch.fnmatch(src.name, pat)
            or fnmatch.fnmatch(rel_posix, pat)
            or rel_pure.match(pat)
        ):
            return True
    return False


_RESERVED_BUNDLE_ROOT_FILES = frozenset({"manifest.json", "ai_readme.md", "reproduce.md"})


def _safe_relative_bundle_dest(raw_dest: str) -> PurePosixPath:
    s = str(raw_dest or "").strip()
    if not s or "\x00" in s or "\\" in s or s.startswith("/"):
        raise ValueError(f"Unsafe bundle destination path: {raw_dest!r}")
    p = PurePosixPath(s.rstrip("/"))
    if not p.parts or any(part in ("", ".", "..") for part in p.parts):
        raise ValueError(f"Unsafe bundle destination path: {raw_dest!r}")
    if len(p.parts) == 1 and p.parts[0].lower() in _RESERVED_BUNDLE_ROOT_FILES:
        raise ValueError(f"Cannot overwrite reserved bundle file via extra_includes: {raw_dest!r}")
    return p


def _parse_extra_includes(
    extra_includes: dict[str, Path | str] | Sequence[Path | str] | None,
) -> list[tuple[str | None, Path]]:
    """Normalize programmatic or CLI `extra_includes` into `(explicit_dest_or_None, src_path)` pairs."""
    if not extra_includes:
        return []
    parsed: list[tuple[str | None, Path]] = []
    if isinstance(extra_includes, dict):
        for raw_dest, raw_src in extra_includes.items():
            dest_clean = str(raw_dest).strip()
            _safe_relative_bundle_dest(dest_clean)
            parsed.append((dest_clean, Path(raw_src)))
        return parsed

    for item in extra_includes:
        if isinstance(item, Path):
            parsed.append((None, item))
        else:
            raw_s = str(item).strip()
            if not raw_s:
                continue
            if "=" in raw_s and not Path(raw_s).exists():
                raw_dest, raw_src = raw_s.split("=", 1)
                dest_clean = raw_dest.strip()
                src_clean = raw_src.strip()
                if not dest_clean or not src_clean:
                    raise ValueError(f"Invalid include-path spec (expected SRC or DEST=SRC): {item!r}")
                _safe_relative_bundle_dest(dest_clean)
                parsed.append((dest_clean, Path(src_clean)))
            else:
                parsed.append((None, Path(raw_s)))
    return parsed


def _copy_if_safe(
    src: Path,
    dst: Path,
    *,
    rel_to: Path | None = None,
    confine_root: Path | None = None,
    allowed_exts: set[str] | None = None,
    max_bytes: int | None = None,
    sanitize_replacements: Sequence[tuple[str, str]] = (),
    excluded_counter: Counter[str] | None = None,
    exclude_patterns: Sequence[str] = (),
) -> bool:
    bound = confine_root if confine_root is not None else rel_to
    if _is_symlink_or_escapes_root(src, bound):
        if excluded_counter is not None:
            excluded_counter["symlink_or_escape"] += 1
        return False

    if not src.is_file():
        return False

    if _matches_exclude_patterns(src, rel_to, exclude_patterns):
        if excluded_counter is not None:
            excluded_counter["excluded_by_glob"] += 1
        return False

    reason = _forbidden_reason(src, rel_to=rel_to)
    if reason is not None:
        if excluded_counter is not None:
            excluded_counter[reason] += 1
        return False

    if allowed_exts is not None and src.suffix.lower() not in allowed_exts:
        if excluded_counter is not None:
            excluded_counter["disallowed_extension"] += 1
        return False

    try:
        size = src.stat().st_size
    except OSError:
        if excluded_counter is not None:
            excluded_counter["unreadable"] += 1
        return False

    if max_bytes is not None and size > max_bytes:
        if excluded_counter is not None:
            excluded_counter["oversized"] += 1
        return False

    if src.suffix.lower() in TEXT_SCAN_EXTS:
        try:
            raw_bytes = src.read_bytes()
        except OSError:
            if excluded_counter is not None:
                excluded_counter["unreadable"] += 1
            return False
        raw_text = raw_bytes.decode("utf-8", errors="ignore")
        if _contains_secret(raw_text) is not None:
            if excluded_counter is not None:
                excluded_counter["secret_detected"] += 1
            return False
        sanitized = sanitize_local_paths(raw_text, extra_replacements=sanitize_replacements)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if sanitized == raw_text:
            # Byte-exact preservation (CRLF, BOM, exact SHA-256) whenever no path needed scrubbing
            shutil.copy2(src, dst)
            return True
        # Preserve original line endings (\r\n vs \n) when local paths are scrubbed
        with dst.open("w", encoding="utf-8", newline="") as fh:
            fh.write(sanitized)
        return True

    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True


def audit_bundle_hygiene(
    bundle_dir: Path | str,
    *,
    max_data_file_mb: float = 15.0,
) -> list[str]:
    """Fail-closed hygiene scan verifying zero symlinks, secrets, forbidden paths, oversized files, or leaked local paths."""
    root = Path(bundle_dir)
    errors: list[str] = []
    max_bytes = int(max_data_file_mb * 1024 * 1024)
    text_scan_limit = max(max_bytes, 15 * 1024 * 1024)

    for p in root.rglob("*"):
        rel = p.relative_to(root)
        # Fail closed on symlinks BEFORE is_dir() / stat() so dangling symlinks never crash
        if p.is_symlink():
            errors.append(f"Symlink present in bundle: {rel}")
            continue

        if p.is_dir():
            d_reason = _is_forbidden_dir_name(p.name)
            if d_reason is not None:
                errors.append(f"Forbidden directory present ({d_reason}): {rel}")
            continue

        reason = _forbidden_reason(p, rel_to=root)
        if reason is not None:
            errors.append(f"Forbidden file present ({reason}): {rel}")
            continue

        try:
            file_size = p.stat().st_size
        except OSError as exc:
            errors.append(f"Unreadable file during hygiene scan: {rel} ({exc})")
            continue

        if len(rel.parts) >= 3 and rel.parts[0] == "studies" and rel.parts[2] in ("data_collected", "data"):
            if file_size > max_bytes:
                errors.append(f"Oversized data file (> {max_data_file_mb} MB): {rel}")

        if p.suffix.lower() in TEXT_SCAN_EXTS:
            if file_size > text_scan_limit:
                errors.append(
                    f"Oversized text file cannot be verified for secrets/paths (> {text_scan_limit} bytes): {rel}"
                )
                continue
            try:
                txt = p.read_text(encoding="utf-8", errors="ignore")
            except OSError as exc:
                errors.append(f"Unreadable text file during hygiene scan: {rel} ({exc})")
                continue
            sec = _contains_secret(txt)
            if sec is not None:
                errors.append(f"Potential secret pattern ({sec}) found in {rel}")
            for pat in _LOCAL_HOME_PATTERNS:
                if pat.search(txt):
                    errors.append(f"Leaked local home path in {rel}")
                    break

    return errors


def _detect_brief_stem(packet_dir: Path, brief_stem: str | None) -> str | None:
    if brief_stem is not None:
        return _safe_filename_stem(brief_stem, "brief_stem")
    if (packet_dir / "READOUT_BRIEF.md").is_file() and not (packet_dir / "READOUT_BRIEF.md").is_symlink():
        return "READOUT_BRIEF"
    skip = {"EVIDENCE_PACKETS_INDEX.md", "RESEARCH_ROADMAP.md"}
    cands = sorted(p for p in packet_dir.glob("*.md") if p.name not in skip and not p.is_symlink())
    return _safe_filename_stem(cands[0].stem, "brief_stem") if cands else None


def _render_reproduce_md(
    bundle_title: str,
    version_label: str,
    studies_manifest: list[dict[str, Any]],
) -> str:
    lines = [
        f"# Reproduction Guide — {bundle_title}",
        "",
        f"*Bundle Version: `{version_label}`*",
        "",
        "Each study folder under `studies/<study_id>/` bundles its pure model code (`model/`), "
        "deterministic audit outputs (`output/`), and **non-sealed training inputs** (`data_collected/` "
        "and/or `data/`, when present) so reviewers and AI auditors can inspect and re-run calculations locally.",
        "",
        "## Sealed Holdout Policy",
        "",
        "- Strictly sealed holdout files (`holdouts.csv`, `*rct_holdout*`, `withhold*`), still-sealed runs' "
        "held-out partitions, and private/redacted archives (`local_redacted/`, `raw_archives/`) are **strictly excluded** from shareable bundles.",
        "- For **completed, post-unlock studies**, public surveillance CSVs inside `data_collected/` reflect their "
        "unlocked post-evaluation state (which may include recent public reporting years scored during the run's "
        "holdout evaluation); still-sealed studies ship only their pre-unlock training data.",
        "- Local runs reproduce model physics, calibration diagnostics, and scenario tables on the bundled study inputs.",
        "",
        "## Quickstart",
        "",
        "```bash",
        "# Verify Python 3.11+ and required scientific packages (e.g., numpy, scipy, pandas, pyyaml)",
        "python3 --version",
        "",
        "# Run a study's reproduction entrypoint from its study directory",
        "cd studies/<study_id>",
        "python3 model/reproduce.py",
        "```",
        "",
        "## Per-Study Entrypoints & Bundled Data",
        "",
        "| Study ID | Entrypoint | Bundled Data Dirs | Data Files | Command |",
        "| --- | --- | --- | ---: | --- |",
    ]
    for s in studies_manifest:
        sid = s["study_id"]
        repro = s.get("reproduce_script")
        data_dirs = ", ".join(f"`{d}`" for d in (s.get("data_dirs") or [])) or "none"
        n_data = len(s.get("data_files") or [])
        cmd = f"`cd studies/{sid} && python3 model/reproduce.py`" if repro else "*(no `model/reproduce.py`)*"
        ep = f"`{repro}`" if repro else "n/a"
        lines.append(f"| `{_md_cell(sid)}` | {ep} | {data_dirs} | {n_data} | {cmd} |")
    lines.append("")
    return "\n".join(lines)


def _render_ai_readme(
    bundle_title: str,
    version_label: str,
    brief_stem: str | None,
    studies_manifest: list[dict[str, Any]],
    review_provenance: dict[str, int],
    quarantine_warnings: list[dict[str, Any]],
    pending_studies: list[str],
    *,
    data_files_copied: int,
    excluded_count: int,
    max_data_file_mb: float,
    extra_includes_manifest: list[dict[str, Any]] | None = None,
) -> str:
    n_studies = len(studies_manifest)
    h_cr = review_provenance.get("human_critiques", 0)
    ai_cr = review_provenance.get("ai_critiques", 0)
    h_n = review_provenance.get("human_notes", 0)
    ai_n = review_provenance.get("ai_notes", 0)

    prov_banner = (
        f"> **Review Provenance Disclosure:** Logged ledger reviews consist of **{_plural(h_cr, 'human critique')}**, "
        f"**{_plural(ai_cr, 'AI-agent critique')}**, **{_plural(h_n, 'human note')}**, and "
        f"**{_plural(ai_n, 'AI-agent note')}**."
    )
    if h_cr == 0 and h_n == 0:
        prov_banner += " **No human expert reviews have been logged in this ledger yet** — treat all current critique trails as automated multi-model checks until human domain review is recorded."

    quarantined_studies = [s["study_id"] for s in studies_manifest if s.get("quarantined")]
    q_lines: list[str] = []
    if quarantined_studies:
        q_lines.append(
            "- **Quarantined / Blocked Studies (Do Not Cite for Policy):** "
            + ", ".join(f"`{sid}`" for sid in quarantined_studies)
        )
    if quarantine_warnings:
        q_lines.append(
            f"- **Quarantine Compliance Warnings ({len(quarantine_warnings)}):** "
            "Review `MANIFEST.json` (`quarantine_warnings`) before citing any affected modeled magnitude."
        )
    if pending_studies:
        q_lines.append("- **Pending Studies (Not Yet Bundled):** " + ", ".join(f"`{x}`" for x in pending_studies))
    q_block = ("\n" + "\n".join(q_lines) + "\n") if q_lines else ""

    brief_row = (
        f"| `synthesis/{brief_stem}.md` (and `.docx` if built) | Synthesis readout brief | Humans & AI |\n"
        if brief_stem
        else ""
    )
    extra_inc_rows = "".join(
        f"| `{_md_cell(inc['dest'])}` | Additional bundled provenance ({inc['kind']}, {len(inc.get('files') or [])} files) | Humans & AI |\n"
        for inc in (extra_includes_manifest or [])
    )

    study_rows: list[str] = []
    for s in studies_manifest:
        sid = s["study_id"]
        wave = s.get("wave") or "n/a"
        status = s.get("status") or "active"
        adm = str(s.get("study_admission") or "n/a")
        if s.get("quarantined"):
            adm = f"{adm} [QUARANTINED]"
        looks = "n/a" if s.get("holdout_looks") is None else s["holdout_looks"]
        raw_piv = s.get("open_pivotal_count")
        recheck_v = str(s.get("run_recheck_verdict") or "").strip().upper()
        if raw_piv is None:
            piv: Any = "n/a"
        elif recheck_v == "SKIPPED":
            piv = f"{raw_piv}*"
        else:
            piv = raw_piv
        ph_txt = _format_parameter_health(s, include_convergence=True)
        n_data = len(s.get("data_files") or [])
        links = []
        if s["files"].get("publication_brief_md"):
            links.append(f"[brief]({s['files']['publication_brief_md']})")
        if s["files"].get("report_md"):
            links.append(f"[report]({s['files']['report_md']})")
        if s.get("reproduce_script"):
            links.append(f"[reproduce]({s['reproduce_script']})")
        link_cell = " · ".join(links) if links else "n/a"
        study_rows.append(
            f"| `{_md_cell(sid)}` | {_md_cell(wave)} | {_md_cell(status)} | `{_md_cell(adm)}` | "
            f"{looks} | {piv} | {_md_cell(ph_txt)} | {n_data} | {link_cell} |"
        )

    return (
        f"# {bundle_title} — AI & Colleague Inspection Guide\n\n"
        f"*Bundle Version: `{version_label}` · Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} "
        f"· Included Studies: {n_studies} · Bundled Non-Sealed Data Files: {data_files_copied} "
        f"· Scrubbed/Excluded Files: {excluded_count}*\n\n"
        f"{prov_banner}\n\n"
        "---\n\n"
        "## 1. Bundle Layout\n\n"
        "| Path | Contents | Primary Consumer |\n"
        "| --- | --- | --- |\n"
        "| `MANIFEST.json` | Machine-readable inventory, audit telemetry, provenance & quarantine checks | AI agents |\n"
        "| `REPRODUCE.md` | Instructions & commands to run per-study `model/reproduce.py` on non-sealed inputs | Humans & AI |\n"
        f"{brief_row}"
        "| `synthesis/EVIDENCE_PACKETS_INDEX.md` & `synthesis/evidence_packets/*.md` | Per-claim 4-Axis Evidence Packets with separated human vs. AI critique trails | Humans & AI |\n"
        "| `synthesis/ledger/` | Portable YAML source of truth (`facts.yaml`, `studies.yaml`, `claims.yaml`, `critiques.yaml`, `notes.yaml`) | AI agents |\n"
        "| `synthesis/audits/` | Deterministic `studies_audit.json` and supplemental review/iteration digests | Humans & AI |\n"
        f"{extra_inc_rows}"
        "| `studies/<study_id>/` | Per-study outputs, pure model source (`model/`), audit JSONs, and safe non-sealed training data (`data_collected/` / `data/`) | Humans & AI |\n\n"
        "---\n\n"
        "## 2. Epistemic Governance & Quarantine Rules\n\n"
        "1. **Respect Confidence Tiers:**\n"
        "   - **High Confidence:** Primary empirical anchors or direct accounting verified independently of failed model forecasts.\n"
        "   - **Directional / Conditional:** Ordering or mechanism holds across calibrated models with explicit caveats.\n"
        "   - **Evidence-Limited:** Material cross-study contradiction or missing clinical/empirical proof.\n"
        "   - **Exploratory / Withheld (`exploratory_withheld` / `pivotal_blocked`):** **Quarantined Diagnostics — Do Not Cite for Policy.** Never blend quarantined study magnitudes into headline policy tables.\n"
        "   - **Retracted:** Permanently retained regression guards in `synthesis/ledger/claims.yaml`.\n"
        "2. **Keep Human vs. AI Review Provenance Honest:** Never describe `[AI Agent]` automated critiques or notes as human peer review.\n"
        "3. **Trace Numbers End-to-End:** Verify headline figures from `synthesis/ledger/claims.yaml` down through `studies/<id>/output/` and `studies/<id>/model/`.\n"
        f"4. **Hygiene Enforcement:** Secrets, sealed holdouts (`holdouts.csv`, `*rct_holdout*`, `withhold*`), redacted/raw archive directories (`local_redacted`, `raw_archives`), caches (`.pyc`, `.npz`, `.pkl`, `__pycache__`, `.git`), oversized data files (> {max_data_file_mb:g} MB), and local home directory paths are strictly excluded/sanitized.\n"
        f"{q_block}\n"
        "---\n\n"
        f"## 3. Included Studies ({n_studies})\n\n"
        "| Study ID | Wave | Status | Admission | Holdout Looks | Open Pivotal | Parameter & Physics Health | Data Files | Links |\n"
        "| --- | --- | --- | --- | ---: | ---: | --- | ---: | --- |\n"
        + ("\n".join(study_rows) if study_rows else "| *(none)* | | | | | | | | |")
        + "\n"
    )


def build_inspectable_bundle(
    ledger_dir: Path | str,
    out_dir: Path | str,
    *,
    packet_dir: Path | str | None = None,
    studies_audit_path: Path | str | None = None,
    extra_audit_files: Sequence[Path | str] | None = None,
    extra_includes: dict[str, Path | str] | Sequence[Path | str] | None = None,
    exclude_patterns: Sequence[str] | None = None,
    brief_stem: str | None = None,
    bundle_title: str = "Scientific Synthesis & Runnable Study Archive",
    version_label: str = "v1",
    pending_studies: Sequence[str] | None = None,
    max_data_file_mb: float = 15.0,
    build_study_docx: bool = False,
    zip_output: bool = True,
    zip_path: Path | str | None = None,
    clean_out_dir: bool = True,
) -> dict[str, Any]:
    """Package a self-contained, runnable, hygiene-audited evidence bundle (+ optional ZIP)."""
    led_root = Path(ledger_dir).resolve()
    dst_raw = Path(out_dir)
    if dst_raw.is_symlink():
        raise ValueError(f"Refusing to write bundle through symlink out_dir: {dst_raw}")
    dst_root = dst_raw.resolve()
    pkt_root = Path(packet_dir).resolve() if packet_dir is not None else None
    pending_list = [str(x).strip() for x in (pending_studies or []) if str(x).strip()]
    norm_exclude_patterns = [str(p).strip() for p in (exclude_patterns or []) if str(p).strip()]
    parsed_includes = _parse_extra_includes(extra_includes)
    max_bytes = int(max_data_file_mb * 1024 * 1024)

    if brief_stem is not None:
        _safe_filename_stem(brief_stem, "brief_stem")

    if dst_root == dst_root.parent:
        raise ValueError(f"Refusing to use filesystem root as bundle out_dir: {dst_root}")
    protected_roots: list[tuple[str, Path | None]] = [("ledger_dir", led_root), ("packet_dir", pkt_root)]
    resolved_includes: list[tuple[str | None, Path]] = []
    for inc_dest, inc_src in parsed_includes:
        if inc_src.is_symlink():
            raise ValueError(f"Refusing to include symlink extra_includes path: {inc_src}")
        if not inc_src.exists():
            raise FileNotFoundError(f"extra_includes path does not exist: {inc_src}")
        inc_resolved = inc_src.resolve()
        if inc_resolved.is_dir():
            protected_roots.append((f"extra_includes({inc_src})", inc_resolved))
        resolved_includes.append((inc_dest, inc_resolved))

    for protected_label, protected_path in protected_roots:
        if protected_path is None:
            continue
        if (
            dst_root == protected_path
            or dst_root.is_relative_to(protected_path)
            or protected_path.is_relative_to(dst_root)
        ):
            raise ValueError(
                f"Refusing to write bundle overlapping {protected_label}: {dst_root} vs {protected_path}"
            )

    ledger = load_ledger(led_root)

    # Validate study_ids upfront before modifying out_dir
    studies_list: list[dict[str, Any]] = []
    studies_yaml_path = led_root / "studies.yaml"
    if studies_yaml_path.is_file():
        raw_st = yaml.safe_load(studies_yaml_path.read_text(encoding="utf-8")) or {}
        items = raw_st if isinstance(raw_st, list) else (raw_st.get("studies") or [])
        for x in items:
            if isinstance(x, dict) and x.get("study_id"):
                _safe_filename_stem(str(x["study_id"]).strip(), "study_id")
                studies_list.append(dict(x))

    # Load or compute studies audit
    audit_by_id: dict[str, dict[str, Any]] = {}
    if studies_audit_path is not None:
        ap = Path(studies_audit_path)
        if not ap.is_file():
            raise FileNotFoundError(f"studies_audit_path does not exist: {ap}")
        raw_aud = json.loads(ap.read_text(encoding="utf-8"))
        if isinstance(raw_aud, dict) and isinstance(raw_aud.get("studies"), list):
            for rec in raw_aud["studies"]:
                if isinstance(rec, dict) and rec.get("study_id"):
                    audit_by_id[str(rec["study_id"])] = dict(rec)
        elif isinstance(raw_aud, dict):
            for sid, rec in raw_aud.items():
                if isinstance(rec, dict):
                    audit_by_id[str(sid)] = dict(rec)
    elif studies_list:
        for reg_idx, st in enumerate(studies_list, start=1):
            sid_a = str(st["study_id"]).strip()
            raw_p_s = str(st.get("path") or "").strip()
            if not raw_p_s:
                continue
            sp = Path(raw_p_s)
            sp_cand = sp if sp.is_absolute() else (led_root / sp)
            if sp_cand.is_symlink():
                continue
            res_a = audit_study_dir(sp_cand.resolve(), study_id=sid_a)
            res_a["wave"] = st.get("wave")
            res_a["status"] = st.get("status", "active")
            res_a["registry_index"] = reg_idx
            for meta_k in ("cite_key", "short_id", "display_id", "citation_key", "ref_id", "study_code", "aliases", "index", "readmission"):
                if st.get(meta_k) is not None:
                    res_a[meta_k] = st.get(meta_k)
            res_a["quarantined"] = is_study_quarantined(res_a, st)
            audit_by_id[sid_a] = res_a

    review_provenance = summarize_review_provenance(ledger)

    if clean_out_dir and dst_root.exists():
        shutil.rmtree(dst_root)
    dst_root.mkdir(parents=True, exist_ok=True)

    excluded_by_reason: Counter[str] = Counter()
    sanitize_pairs: list[tuple[str, str]] = [(str(led_root), "synthesis/ledger")]
    if pkt_root is not None:
        sanitize_pairs.append((str(pkt_root), "synthesis"))

    # 1. Copy synthesis packet artifacts (if supplied)
    syn_dir = dst_root / "synthesis"
    syn_dir.mkdir(parents=True, exist_ok=True)
    detected_brief_stem: str | None = None
    brief_md_text: str | None = None

    if pkt_root is not None:
        if not pkt_root.is_dir():
            raise FileNotFoundError(f"packet_dir does not exist: {pkt_root}")
        detected_brief_stem = _detect_brief_stem(pkt_root, brief_stem)
        if detected_brief_stem:
            for ext in (".md", ".docx"):
                src = pkt_root / f"{detected_brief_stem}{ext}"
                if src.is_symlink() or src.is_file():
                    copied = _copy_if_safe(
                        src,
                        syn_dir / src.name,
                        rel_to=pkt_root,
                        confine_root=pkt_root,
                        sanitize_replacements=sanitize_pairs,
                        excluded_counter=excluded_by_reason,
                        exclude_patterns=norm_exclude_patterns,
                    )
                    if copied and ext == ".md":
                        brief_md_text = (syn_dir / src.name).read_text(encoding="utf-8")
        for extra_name in ("EVIDENCE_PACKETS_INDEX.md", "RESEARCH_ROADMAP.md"):
            src = pkt_root / extra_name
            if src.is_symlink() or src.is_file():
                _copy_if_safe(
                    src,
                    syn_dir / extra_name,
                    rel_to=pkt_root,
                    confine_root=pkt_root,
                    sanitize_replacements=sanitize_pairs,
                    excluded_counter=excluded_by_reason,
                    exclude_patterns=norm_exclude_patterns,
                )
        for sub in ("evidence_packets", "figures"):
            sdir = pkt_root / sub
            if sdir.is_symlink():
                excluded_by_reason["symlink_or_escape"] += 1
                continue
            if sdir.is_dir():
                for fp in sorted(sdir.iterdir()):
                    if fp.is_symlink() or fp.is_file():
                        _copy_if_safe(
                            fp,
                            syn_dir / sub / fp.name,
                            rel_to=pkt_root,
                            confine_root=pkt_root,
                            sanitize_replacements=sanitize_pairs,
                            excluded_counter=excluded_by_reason,
                            exclude_patterns=norm_exclude_patterns,
                        )

    # 2. Copy all portable ledger YAMLs (plus optional lit_audit_log.json and custom_charts/ scripts)
    led_out = syn_dir / "ledger"
    led_out.mkdir(parents=True, exist_ok=True)
    for src in sorted(led_root.iterdir()):
        if src.name == "studies.yaml":
            continue
        if src.is_symlink() or src.is_file():
            if src.suffix.lower() in (".yaml", ".yml") or src.name == "lit_audit_log.json":
                _copy_if_safe(
                    src,
                    led_out / src.name,
                    rel_to=led_root,
                    confine_root=led_root,
                    max_bytes=max_bytes,
                    sanitize_replacements=sanitize_pairs,
                    excluded_counter=excluded_by_reason,
                    exclude_patterns=norm_exclude_patterns,
                )

    custom_charts_src = led_root / "custom_charts"
    if custom_charts_src.is_symlink():
        excluded_by_reason["symlink_or_escape"] += 1
    elif custom_charts_src.is_dir():
        custom_charts_dst = led_out / "custom_charts"
        for fp in sorted(custom_charts_src.rglob("*")):
            if fp.is_symlink() or fp.is_file():
                rel_fp = fp.relative_to(custom_charts_src)
                _copy_if_safe(
                    fp,
                    custom_charts_dst / rel_fp,
                    rel_to=led_root,
                    confine_root=led_root,
                    max_bytes=max_bytes,
                    sanitize_replacements=sanitize_pairs,
                    excluded_counter=excluded_by_reason,
                    exclude_patterns=norm_exclude_patterns,
                )

    rewritten_studies = []
    for st in studies_list:
        st_copy = dict(st)
        safe_sid = _safe_filename_stem(str(st["study_id"]).strip(), "study_id")
        st_copy["path"] = f"../../studies/{safe_sid}"
        rewritten_studies.append(st_copy)
    (led_out / "studies.yaml").write_text(
        sanitize_local_paths(
            yaml.safe_dump({"studies": rewritten_studies}, sort_keys=False, allow_unicode=True),
            extra_replacements=sanitize_pairs,
        ),
        encoding="utf-8",
    )

    # 3. Copy sanitized audits
    aud_out = syn_dir / "audits"
    aud_out.mkdir(parents=True, exist_ok=True)
    sanitized_audit_map: dict[str, dict[str, Any]] = {}
    for sid, rec in sorted(audit_by_id.items()):
        rec_copy = dict(rec)
        if "path" in rec_copy:
            rec_copy["path"] = f"studies/{sid}"
        if "output_dir" in rec_copy:
            rec_copy["output_dir"] = f"studies/{sid}/output"
        sanitized_audit_map[sid] = rec_copy
    (aud_out / "studies_audit.json").write_text(
        sanitize_local_paths(json.dumps(sanitized_audit_map, indent=2), extra_replacements=sanitize_pairs),
        encoding="utf-8",
    )

    for extra_fp in extra_audit_files or []:
        ep = Path(extra_fp)
        if ep.is_symlink() or ep.is_file():
            _copy_if_safe(
                ep,
                aud_out / ep.name,
                rel_to=ep.parent,
                confine_root=ep.parent,
                sanitize_replacements=sanitize_pairs,
                excluded_counter=excluded_by_reason,
                exclude_patterns=norm_exclude_patterns,
            )

    # 4. Copy each study's outputs, model source, audit JSONs, and safe non-sealed training data
    studies_manifest: list[dict[str, Any]] = []
    total_data_files_copied = 0
    compile_docx_fn = None
    if build_study_docx:
        try:
            from exoskeleton.publish import compile_docx as _compile_docx

            compile_docx_fn = _compile_docx
        except Exception:
            compile_docx_fn = None

    for st in studies_list:
        sid = _safe_filename_stem(str(st["study_id"]).strip(), "study_id")
        raw_path_s = str(st.get("path") or "").strip()
        if not raw_path_s:
            continue
        raw_path = Path(raw_path_s)
        src_cand = raw_path if raw_path.is_absolute() else (led_root / raw_path)
        if src_cand.is_symlink():
            excluded_by_reason["symlink_or_escape"] += 1
            continue
        src_root = src_cand.resolve()
        if not src_root.is_dir():
            continue

        out_app_cand = src_root / "out" / "app"
        if out_app_cand.is_symlink() or (src_root / "out").is_symlink():
            excluded_by_reason["symlink_or_escape"] += 1
            app_dir = src_root
        elif out_app_cand.is_dir():
            app_dir = out_app_cand
        else:
            app_dir = src_root
        study_sanitize = sanitize_pairs + [(str(app_dir), f"studies/{sid}"), (str(src_root), f"studies/{sid}")]

        dst_study = dst_root / "studies" / sid
        dst_study.mkdir(parents=True, exist_ok=True)
        copied_files: dict[str, str] = {}

        # Top-level study audit / contract files
        for fname in TOP_STUDY_AUDIT_FILES:
            for base_d in (app_dir, src_root):
                cand = base_d / fname
                if cand.is_symlink() or cand.is_file():
                    if _copy_if_safe(
                        cand,
                        dst_study / fname,
                        rel_to=base_d,
                        confine_root=src_root,
                        max_bytes=max_bytes,
                        sanitize_replacements=study_sanitize,
                        excluded_counter=excluded_by_reason,
                        exclude_patterns=norm_exclude_patterns,
                    ):
                        copied_files[fname] = f"studies/{sid}/{fname}"
                    break

        # output/ directory
        out_src = app_dir / "output"
        if out_src.is_symlink():
            excluded_by_reason["symlink_or_escape"] += 1
            out_src = None  # type: ignore[assignment]
        elif not out_src.is_dir() and ((app_dir / "scenarios.csv").is_file() or (app_dir / "calibration.json").is_file()):
            out_src = app_dir
        out_dst = dst_study / "output"
        output_file_list: list[str] = []
        if out_src is not None and out_src.is_dir():
            for fp in sorted(out_src.iterdir()):
                if fp.is_symlink() or fp.is_file():
                    if _copy_if_safe(
                        fp,
                        out_dst / fp.name,
                        rel_to=out_src,
                        confine_root=src_root,
                        allowed_exts=ALLOWED_OUTPUT_EXTS,
                        max_bytes=max_bytes,
                        sanitize_replacements=study_sanitize,
                        excluded_counter=excluded_by_reason,
                        exclude_patterns=norm_exclude_patterns,
                    ):
                        output_file_list.append(fp.name)
            pb_md = out_dst / "publication_brief.md"
            if pb_md.is_file():
                copied_files["publication_brief_md"] = f"studies/{sid}/output/publication_brief.md"
                if build_study_docx and compile_docx_fn is not None:
                    try:
                        compile_docx_fn(pb_md, out_dst / "publication_brief.docx")
                        copied_files["publication_brief_docx"] = f"studies/{sid}/output/publication_brief.docx"
                    except Exception:
                        pass
            for key, fn in (
                ("report_md", "report.md"),
                ("governance_appendix_md", "governance_appendix.md"),
                ("scenarios_csv", "scenarios.csv"),
                ("calibration_json", "calibration.json"),
                ("answer_json", "answer.json"),
                ("claim_review_json", "claim_review.json"),
            ):
                if (out_dst / fn).is_file():
                    copied_files[key] = f"studies/{sid}/output/{fn}"

        # model/ directory (recursive, skipping symlinks, caches & forbidden files)
        mod_src = app_dir / "model"
        mod_dst = dst_study / "model"
        model_file_list: list[str] = []
        if mod_src.is_symlink():
            excluded_by_reason["symlink_or_escape"] += 1
        elif mod_src.is_dir():
            for fp in sorted(mod_src.rglob("*")):
                if fp.is_symlink() or fp.is_file():
                    rel_fp = fp.relative_to(mod_src)
                    if _copy_if_safe(
                        fp,
                        mod_dst / rel_fp,
                        rel_to=mod_src,
                        confine_root=src_root,
                        allowed_exts=ALLOWED_MODEL_EXTS,
                        max_bytes=max_bytes,
                        sanitize_replacements=study_sanitize,
                        excluded_counter=excluded_by_reason,
                        exclude_patterns=norm_exclude_patterns,
                    ):
                        model_file_list.append(rel_fp.as_posix())

        reproduce_script = (
            f"studies/{sid}/model/reproduce.py" if (mod_dst / "reproduce.py").is_file() else None
        )

        # Safe non-sealed training data from data_collected/ and/or data/
        data_files_list: list[str] = []
        bundled_data_dirs: list[str] = []
        for data_dir_name in ("data_collected", "data"):
            src_data_dir: Path | None = None
            for base_d in (app_dir, src_root):
                cand_d = base_d / data_dir_name
                if cand_d.is_symlink():
                    excluded_by_reason["symlink_or_escape"] += 1
                    break
                if cand_d.is_dir():
                    src_data_dir = cand_d
                    break
            if src_data_dir is None:
                continue
            dst_data_dir = dst_study / data_dir_name
            dir_copied = 0
            for fp in sorted(src_data_dir.rglob("*")):
                if fp.is_symlink() or fp.is_file():
                    rel_fp = fp.relative_to(src_data_dir)
                    if _copy_if_safe(
                        fp,
                        dst_data_dir / rel_fp,
                        rel_to=src_data_dir,
                        confine_root=src_root,
                        allowed_exts=ALLOWED_DATA_EXTS,
                        max_bytes=max_bytes,
                        sanitize_replacements=study_sanitize,
                        excluded_counter=excluded_by_reason,
                        exclude_patterns=norm_exclude_patterns,
                    ):
                        data_files_list.append(f"{data_dir_name}/{rel_fp.as_posix()}")
                        dir_copied += 1
            if dir_copied > 0:
                bundled_data_dirs.append(data_dir_name)
                total_data_files_copied += dir_copied

        aud = audit_by_id.get(sid, {})
        studies_manifest.append(
            {
                "study_id": sid,
                "wave": st.get("wave"),
                "status": st.get("status", "active"),
                "verify_ok": aud.get("verify_ok"),
                "study_admission": aud.get("study_admission"),
                "quarantined": is_study_quarantined(aud, st),
                "holdout_looks": aud.get("holdout_looks"),
                "open_pivotal_count": aud.get("open_pivotal_count"),
                "run_open_findings_count": aud.get("run_open_findings_count"),
                "run_open_high_findings_count": aud.get("run_open_high_findings_count"),
                "run_open_pivotal_fixable_count": aud.get("run_open_pivotal_fixable_count"),
                "run_recheck_verdict": aud.get("run_recheck_verdict"),
                "tier_counts": aud.get("tier_counts"),
                "parameter_health": aud.get("parameter_health"),
                "reproduce_script": reproduce_script,
                "data_dirs": bundled_data_dirs,
                "data_files": data_files_list,
                "files": copied_files,
                "output_files": output_file_list,
                "model_files": model_file_list,
            }
        )

    # 4b. Copy optional extra provenance directories/files (commissions, custom scripts, lit-audit outputs, etc.)
    extra_includes_manifest: list[dict[str, Any]] = []
    for inc_dest_raw, inc_src in resolved_includes:
        if inc_src.is_file():
            if inc_dest_raw is None:
                dest_rel = PurePosixPath("provenance") / inc_src.name
            else:
                dest_p = _safe_relative_bundle_dest(inc_dest_raw)
                if inc_dest_raw.endswith("/") or (not dest_p.suffix and inc_src.suffix):
                    dest_rel = dest_p / inc_src.name
                else:
                    dest_rel = dest_p
            dst_file = dst_root / Path(*dest_rel.parts)
            inc_sanitize = sanitize_pairs + [(str(inc_src.parent), str(dest_rel.parent))]
            copied_list: list[str] = []
            if _copy_if_safe(
                inc_src,
                dst_file,
                rel_to=inc_src.parent,
                confine_root=inc_src.parent,
                max_bytes=max_bytes,
                sanitize_replacements=inc_sanitize,
                excluded_counter=excluded_by_reason,
                exclude_patterns=norm_exclude_patterns,
            ):
                copied_list.append(dest_rel.as_posix())
            extra_includes_manifest.append(
                {
                    "dest": dest_rel.as_posix(),
                    "kind": "file",
                    "files": copied_list,
                }
            )
        elif inc_src.is_dir():
            dest_rel_dir = (
                _safe_relative_bundle_dest(inc_dest_raw)
                if inc_dest_raw is not None
                else PurePosixPath("provenance") / inc_src.name
            )
            dst_inc_dir = dst_root / Path(*dest_rel_dir.parts)
            inc_sanitize = sanitize_pairs + [(str(inc_src), dest_rel_dir.as_posix())]
            copied_list = []
            for fp in sorted(inc_src.rglob("*")):
                if fp.is_symlink() or fp.is_file():
                    rel_fp = fp.relative_to(inc_src)
                    if _copy_if_safe(
                        fp,
                        dst_inc_dir / rel_fp,
                        rel_to=inc_src,
                        confine_root=inc_src,
                        max_bytes=max_bytes,
                        sanitize_replacements=inc_sanitize,
                        excluded_counter=excluded_by_reason,
                        exclude_patterns=norm_exclude_patterns,
                    ):
                        copied_list.append((dest_rel_dir / PurePosixPath(rel_fp.as_posix())).as_posix())
            extra_includes_manifest.append(
                {
                    "dest": dest_rel_dir.as_posix(),
                    "kind": "dir",
                    "files": copied_list,
                }
            )

    quarantine_warnings = audit_quarantine_compliance(ledger, audit_by_id, brief_md=brief_md_text)
    total_excluded = sum(excluded_by_reason.values())

    # 5. Write REPRODUCE.md, AI_README.md, and MANIFEST.json
    repro_path = dst_root / "REPRODUCE.md"
    repro_path.write_text(
        _render_reproduce_md(bundle_title, version_label, studies_manifest),
        encoding="utf-8",
    )

    ai_readme_path = dst_root / "AI_README.md"
    ai_readme_path.write_text(
        _render_ai_readme(
            bundle_title=bundle_title,
            version_label=version_label,
            brief_stem=detected_brief_stem,
            studies_manifest=studies_manifest,
            review_provenance=review_provenance,
            quarantine_warnings=quarantine_warnings,
            pending_studies=pending_list,
            data_files_copied=total_data_files_copied,
            excluded_count=total_excluded,
            max_data_file_mb=max_data_file_mb,
            extra_includes_manifest=extra_includes_manifest,
        ),
        encoding="utf-8",
    )

    manifest_integrity = _compute_bundle_integrity(dst_root)
    manifest_obj = {
        "bundle_title": bundle_title,
        "bundle_version": version_label,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ai_readme_md": "AI_README.md",
        "reproduce_md": "REPRODUCE.md",
        "integrity": manifest_integrity,
        "review_provenance": review_provenance,
        "quarantine_warnings": quarantine_warnings,
        "hygiene": {
            "max_data_file_mb": max_data_file_mb,
            "data_files_copied": total_data_files_copied,
            "excluded_count": total_excluded,
            "excluded_by_reason": dict(excluded_by_reason),
            "exclude_patterns": norm_exclude_patterns,
        },
        "synthesis": {
            "brief_md": f"synthesis/{detected_brief_stem}.md" if detected_brief_stem else None,
            "brief_docx": (
                f"synthesis/{detected_brief_stem}.docx"
                if (detected_brief_stem and (syn_dir / f"{detected_brief_stem}.docx").is_file())
                else None
            ),
            "evidence_packets_index": (
                "synthesis/EVIDENCE_PACKETS_INDEX.md"
                if (syn_dir / "EVIDENCE_PACKETS_INDEX.md").is_file()
                else None
            ),
            "ledger_dir": "synthesis/ledger",
            "audits_dir": "synthesis/audits",
            "figures_dir": "synthesis/figures" if (syn_dir / "figures").is_dir() else None,
        },
        "extra_includes": extra_includes_manifest,
        "pending_studies": pending_list,
        "study_count": len(studies_manifest),
        "studies": studies_manifest,
    }
    manifest_path = dst_root / "MANIFEST.json"
    manifest_path.write_text(
        sanitize_local_paths(json.dumps(manifest_obj, indent=2), extra_replacements=sanitize_pairs),
        encoding="utf-8",
    )

    # 6. Fail-closed hygiene verification
    hygiene_errors = audit_bundle_hygiene(dst_root, max_data_file_mb=max_data_file_mb)
    if hygiene_errors:
        raise RuntimeError("Bundle hygiene audit failed:\n- " + "\n- ".join(hygiene_errors))

    # 7. Optional verified ZIP archive
    zip_out_path: Path | None = None
    if zip_output:
        zip_out_path = (
            Path(zip_path).resolve()
            if zip_path is not None
            else dst_root.with_name(f"{dst_root.name}.zip")
        )
        zip_out_path.parent.mkdir(parents=True, exist_ok=True)
        if zip_out_path.exists():
            zip_out_path.unlink()
        with zipfile.ZipFile(zip_out_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            for fp in sorted(dst_root.rglob("*")):
                if fp.is_file() and fp.resolve() != zip_out_path:
                    zf.write(fp, arcname=f"{dst_root.name}/{fp.relative_to(dst_root).as_posix()}")
        with zipfile.ZipFile(zip_out_path, "r") as zf:
            bad = zf.testzip()
            if bad is not None:
                raise RuntimeError(f"Corrupt ZIP entry detected: {bad}")

    return {
        "ok": True,
        "out_dir": str(dst_root),
        "zip": str(zip_out_path) if zip_out_path else None,
        "manifest": str(manifest_path),
        "ai_readme": str(ai_readme_path),
        "reproduce_md": str(repro_path),
        "study_count": len(studies_manifest),
        "data_files_copied": total_data_files_copied,
        "excluded_count": total_excluded,
        "excluded_by_reason": dict(excluded_by_reason),
        "review_provenance": review_provenance,
        "quarantine_warnings": quarantine_warnings,
        "extra_includes": extra_includes_manifest,
        "hygiene_ok": True,
        "bundle_sha256": manifest_integrity["bundle_sha256"],
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 256)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _compute_bundle_integrity(bundle_root: Path) -> dict[str, Any]:
    """Hash every regular file in `bundle_root` (excluding `MANIFEST.json`) and detect any symlinks."""
    resolved_root = bundle_root.resolve()
    files: dict[str, str] = {}
    symlink_paths: list[str] = []
    unreadable_paths: list[str] = []
    for fp in sorted(bundle_root.rglob("*")):
        rel = fp.relative_to(bundle_root).as_posix()
        if fp.is_symlink():
            symlink_paths.append(rel)
            continue
        if not fp.is_file():
            continue
        if rel == "MANIFEST.json":
            continue
        try:
            if not fp.resolve(strict=True).is_relative_to(resolved_root):
                symlink_paths.append(rel)
                continue
            files[rel] = _sha256_file(fp)
        except OSError:
            unreadable_paths.append(rel)
    agg = "\n".join(f"{rel}:{digest}" for rel, digest in sorted(files.items())).encode("utf-8")
    out: dict[str, Any] = {
        "algorithm": "sha256",
        "file_count": len(files),
        "bundle_sha256": hashlib.sha256(agg).hexdigest(),
        "files": files,
    }
    if symlink_paths:
        out["symlink_paths"] = symlink_paths
    if unreadable_paths:
        out["unreadable_paths"] = unreadable_paths
    return out


def verify_bundle_manifest(bundle_dir: Path | str) -> dict[str, Any]:
    """Verify every file on disk inside `bundle_dir` matches the frozen SHA-256 digests in `MANIFEST.json`."""
    raw_root = Path(bundle_dir)
    if raw_root.is_symlink() or not raw_root.is_dir():
        return {
            "ok": False,
            "checked_files": 0,
            "modified_files": [],
            "missing_files": [],
            "extra_files": [],
            "bundle_sha256_ok": False,
            "errors": [f"Bundle root is missing or a symlink: {bundle_dir}"],
        }
    root = raw_root.resolve()
    manifest_p = root / "MANIFEST.json"
    if manifest_p.is_symlink():
        return {
            "ok": False,
            "checked_files": 0,
            "modified_files": [],
            "missing_files": [],
            "extra_files": [],
            "bundle_sha256_ok": False,
            "errors": ["MANIFEST.json must not be a symlink"],
        }
    if not manifest_p.is_file():
        return {
            "ok": False,
            "checked_files": 0,
            "modified_files": [],
            "missing_files": ["MANIFEST.json"],
            "extra_files": [],
            "bundle_sha256_ok": False,
            "errors": ["MANIFEST.json not found"],
        }
    try:
        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    except Exception as exc:
        return {
            "ok": False,
            "checked_files": 0,
            "modified_files": [],
            "missing_files": [],
            "extra_files": [],
            "bundle_sha256_ok": False,
            "errors": [f"MANIFEST.json unreadable: {exc}"],
        }
    integrity = manifest.get("integrity")
    if not isinstance(integrity, dict) or not isinstance(integrity.get("files"), dict):
        return {
            "ok": False,
            "checked_files": 0,
            "modified_files": [],
            "missing_files": [],
            "extra_files": [],
            "bundle_sha256_ok": False,
            "errors": ["MANIFEST.json has no SHA-256 integrity manifest block"],
        }

    errors: list[str] = []
    if integrity.get("algorithm") != "sha256":
        errors.append(f"Unsupported or missing integrity algorithm: {integrity.get('algorithm')!r}")

    expected: dict[str, str] = {}
    for raw_k, raw_v in integrity["files"].items():
        k = str(raw_k)
        if not k or k.startswith("/") or "\\" in k or ".." in Path(k).parts:
            errors.append(f"Invalid manifest path entry: {k!r}")
            continue
        expected[k] = str(raw_v)

    declared_count = integrity.get("file_count")
    if declared_count is not None and declared_count != len(integrity["files"]):
        errors.append(f"Manifest file_count ({declared_count}) does not match files map ({len(integrity['files'])})")

    actual_info = _compute_bundle_integrity(root)
    actual: dict[str, str] = actual_info["files"]
    for sp in actual_info.get("symlink_paths", []):
        errors.append(f"Forbidden symlink or root escape inside bundle: {sp}")
    for up in actual_info.get("unreadable_paths", []):
        errors.append(f"Unreadable file inside bundle: {up}")

    missing_files = sorted(k for k in expected if k not in actual)
    extra_files = sorted(k for k in actual if k not in expected)
    modified_files = sorted(k for k in expected if k in actual and actual[k] != expected[k])
    expected_root_hash = str(integrity.get("bundle_sha256") or "")
    bundle_sha256_ok = bool(expected_root_hash) and (actual_info["bundle_sha256"] == expected_root_hash)

    for p in missing_files:
        errors.append(f"Missing file: {p}")
    for p in modified_files:
        errors.append(f"Modified file (SHA-256 drift): {p}")
    for p in extra_files:
        errors.append(f"Unexpected extra file: {p}")
    if not bundle_sha256_ok and not errors:
        errors.append("Aggregate bundle_sha256 mismatch")

    return {
        "ok": len(errors) == 0 and bundle_sha256_ok,
        "checked_files": len(expected),
        "modified_files": modified_files,
        "missing_files": missing_files,
        "extra_files": extra_files,
        "bundle_sha256_ok": bundle_sha256_ok,
        "errors": errors,
    }


build_bundle = build_inspectable_bundle
verify_bundle = verify_bundle_manifest
