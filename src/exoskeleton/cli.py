"""Command-line interface for Synthesis Exoskeleton."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from exoskeleton.audit import audit_studies_registry
from exoskeleton.diff import diff_snapshots, format_diff_markdown
from exoskeleton.ledger import export_snapshot, load_ledger, validate_ledger


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="exoskeleton",
        description="Minimal living-synthesis ledger validator, study auditor, and release differ.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate", help="Validate a local ledger directory.")
    p_val.add_argument("ledger_dir", help="Path to local ledger directory.")
    p_val.add_argument("--snapshot-out", help="Optional path to write JSON snapshot.")

    p_aud = sub.add_parser("audit", help="Deterministically audit studies in a local studies.yaml.")
    p_aud.add_argument("studies_yaml", help="Path to local studies.yaml file.")
    p_aud.add_argument("-o", "--output", help="Optional JSON output path.")

    p_diff = sub.add_parser("diff", help="Diff two exported JSON snapshots.")
    p_diff.add_argument("prev_snapshot", help="Previous snapshot JSON.")
    p_diff.add_argument("curr_snapshot", help="Current snapshot JSON.")
    p_diff.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON instead of Markdown.")

    args = parser.parse_args(argv)

    if args.command == "validate":
        ledger = load_ledger(args.ledger_dir)
        errors = validate_ledger(ledger)
        if args.snapshot_out:
            Path(args.snapshot_out).write_text(
                json.dumps(export_snapshot(ledger), indent=2), encoding="utf-8"
            )
        counts = {k: len(v) for k, v in ledger.items()}
        status = "PASS" if not errors else "FAIL"
        print(f"[exoskeleton validate] {status} — {counts}")
        for err in errors:
            print(f"  ERROR: {err}")
        return 0 if not errors else 1

    if args.command == "audit":
        results = audit_studies_registry(args.studies_yaml)
        payload = json.dumps(results, indent=2)
        if args.output:
            Path(args.output).write_text(payload, encoding="utf-8")
            print(f"[exoskeleton audit] Wrote {len(results)} studies to {args.output}")
        else:
            print(payload)
        return 0

    if args.command == "diff":
        prev = json.loads(Path(args.prev_snapshot).read_text(encoding="utf-8"))
        curr = json.loads(Path(args.curr_snapshot).read_text(encoding="utf-8"))
        d = diff_snapshots(prev, curr)
        if args.as_json:
            print(json.dumps(d, indent=2))
        else:
            print(format_diff_markdown(d))
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
