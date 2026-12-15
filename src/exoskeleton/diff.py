"""Deterministic, human-readable diff between two ledger release snapshots."""

from __future__ import annotations

from typing import Any


def diff_snapshots(prev: dict[str, Any], curr: dict[str, Any]) -> dict[str, Any]:
    """Compare two exported snapshots across facts, studies, claims, critiques, and notes."""
    diff: dict[str, Any] = {}
    for section in ("facts", "studies", "claims", "critiques", "notes"):
        old_map = prev.get(section, {}) or {}
        new_map = curr.get(section, {}) or {}
        added = sorted(k for k in new_map if k not in old_map)
        removed = sorted(k for k in old_map if k not in new_map)
        changed: list[dict[str, Any]] = []
        for k in sorted(set(old_map).intersection(new_map)):
            if old_map[k] != new_map[k]:
                changed_fields = sorted(
                    f
                    for f in set(old_map[k]).union(new_map[k])
                    if old_map[k].get(f) != new_map[k].get(f)
                )
                changed.append(
                    {
                        "id": k,
                        "changed_fields": changed_fields,
                        "before": {f: old_map[k].get(f) for f in changed_fields},
                        "after": {f: new_map[k].get(f) for f in changed_fields},
                    }
                )
        diff[section] = {"added": added, "removed": removed, "changed": changed}
    return diff


def format_diff_markdown(diff: dict[str, Any]) -> str:
    """Render a release diff as concise Markdown for human review."""
    lines = ["# Release Diff Since Previous Snapshot", ""]
    any_change = False
    for section in ("facts", "studies", "claims", "critiques", "notes"):
        sec = diff.get(section, {})
        added = sec.get("added", [])
        removed = sec.get("removed", [])
        changed = sec.get("changed", [])
        if not (added or removed or changed):
            continue
        any_change = True
        lines.append(f"## {section.capitalize()}")
        if added:
            lines.append(f"- **Added ({len(added)}):** {', '.join(added)}")
        if removed:
            lines.append(f"- **Removed ({len(removed)}):** {', '.join(removed)}")
        for item in changed:
            fields = ", ".join(item["changed_fields"])
            lines.append(f"- **Changed `{item['id']}`** ({fields})")
            for f in item["changed_fields"]:
                lines.append(f"  - `{f}`: `{item['before'].get(f)}` -> `{item['after'].get(f)}`")
        lines.append("")

    if not any_change:
        lines.append("No differences detected.")
    return "\n".join(lines).strip() + "\n"
