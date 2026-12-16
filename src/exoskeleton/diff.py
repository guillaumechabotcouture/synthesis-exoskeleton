"""Deterministic, human-readable diff between two ledger release snapshots."""

from __future__ import annotations

from typing import Any

_SECTIONS = ("facts", "studies", "claims", "critiques", "notes", "studies_audit")


def _clean_md_val(val: Any) -> str:
    s = str(val).replace("\n", " ").replace("`", "'")
    return s[:160] + ("..." if len(s) > 160 else "")


def diff_snapshots(prev: dict[str, Any], curr: dict[str, Any]) -> dict[str, Any]:
    """Compare two exported snapshots across ledger sections AND studies_audit."""
    diff: dict[str, Any] = {}
    for section in _SECTIONS:
        old_map = prev.get(section, {}) or {}
        new_map = curr.get(section, {}) or {}
        added = sorted(k for k in new_map if k not in old_map)
        removed = sorted(k for k in old_map if k not in new_map)
        changed: list[dict[str, Any]] = []
        for k in sorted(set(old_map).intersection(new_map)):
            old_item = old_map[k]
            new_item = new_map[k]
            if not (isinstance(old_item, dict) and isinstance(new_item, dict)):
                if old_item != new_item:
                    changed.append(
                        {"id": k, "changed_fields": ["value"], "before": {"value": old_item}, "after": {"value": new_item}}
                    )
                continue
            changed_fields = sorted(
                f
                for f in set(old_item).union(new_item)
                if old_item.get(f) != new_item.get(f)
            )
            if changed_fields:
                changed.append(
                    {
                        "id": k,
                        "changed_fields": changed_fields,
                        "before": {f: old_item.get(f) for f in changed_fields},
                        "after": {f: new_item.get(f) for f in changed_fields},
                    }
                )
        diff[section] = {"added": added, "removed": removed, "changed": changed}
    return diff


def format_diff_markdown(diff: dict[str, Any]) -> str:
    """Render a release diff as concise Markdown for human review."""
    lines = ["# Release Diff Since Previous Snapshot", ""]
    any_change = False
    for section in _SECTIONS:
        sec = diff.get(section, {})
        added = sec.get("added", [])
        removed = sec.get("removed", [])
        changed = sec.get("changed", [])
        if not (added or removed or changed):
            continue
        any_change = True
        lines.append(f"## {section.replace('_', ' ').title()}")
        if added:
            lines.append(f"- **Added ({len(added)}):** {', '.join(added)}")
        if removed:
            lines.append(f"- **Removed ({len(removed)}):** {', '.join(removed)}")
        for item in changed:
            fields = ", ".join(item["changed_fields"])
            lines.append(f"- **Changed `{item['id']}`** ({fields})")
            for f in item["changed_fields"]:
                lines.append(
                    f"  - `{f}`: `{_clean_md_val(item['before'].get(f))}` -> `{_clean_md_val(item['after'].get(f))}`"
                )
        lines.append("")

    if not any_change:
        lines.append("No differences detected.")
    return "\n".join(lines).strip() + "\n"
