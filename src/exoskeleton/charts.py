"""Reusable, data-driven 300-DPI synthesis chart builders.

Invariants enforced:
  - Uses scoped matplotlib rc_context (no global state mutation) and closes figures in `finally`.
  - Disables `$` math-mode parsing cleanly and formats log axes as plain numbers.
  - Stable model-identity coloring across rows in observed-vs-predicted plots.
  - Safe output filename checks (no traversal or collisions) and writes `figures_manifest.json`.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

import yaml

TIER_COLORS = {
    "high_confidence": "#1b7837",
    "directional_conditional": "#2166ac",
    "evidence_limited": "#e08214",
    "exploratory_withheld": "#999999",
    "do_not_fund": "#b2182b",
    "retracted": "#b2182b",
}

TIER_LABELS = {
    "high_confidence": "High Confidence",
    "directional_conditional": "Directional / Conditional",
    "evidence_limited": "Evidence-Limited",
    "exploratory_withheld": "Exploratory / Withheld",
    "do_not_fund": "Do Not Fund / Reject",
    "retracted": "Retracted",
}

_RC_STYLE = {
    "text.parse_math": False,
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.edgecolor": "#cccccc",
    "axes.linewidth": 0.8,
}


def _safe_filename(name: str) -> str:
    p = Path(name)
    if p.is_absolute() or p.name != name or ".." in p.parts or "/" in name or "\\" in name:
        raise ValueError(f"Unsafe chart filename: {name!r}")
    return name


def _import_matplotlib() -> tuple[Any, Any]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        return matplotlib, plt
    except ImportError as exc:
        raise RuntimeError(
            "matplotlib is required to render figures. Install with `pip install 'synthesis-exoskeleton[charts]'`."
        ) from exc


def plot_study_scorecard(
    studies_audit: dict[str, dict[str, Any]],
    out_path: Path | str,
    title: str = "Study Epistemic Scorecard & Validation Error",
    naive_benchmark_wape: float | None = None,
) -> Path:
    """Two-panel figure: claim-tier composition per study + holdout WAPE vs benchmark."""
    _, plt = _import_matplotlib()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    study_ids = sorted(studies_audit.keys())
    if not study_ids:
        raise ValueError("studies_audit is empty; cannot plot scorecard")

    tiers = [
        ("high_confidence", "High Confidence"),
        ("directional_conditional", "Directional"),
        ("evidence_limited", "Evidence-Limited"),
        ("exploratory_withheld", "Exploratory / Withheld"),
        ("retracted", "Retracted"),
    ]

    with plt.rc_context(_RC_STYLE):
        fig_h = max(3.8, 0.55 * len(study_ids) + 2.0)
        fig, (ax1, ax2) = plt.subplots(
            1, 2, figsize=(12.8, fig_h), gridspec_kw={"width_ratios": [1.3, 1.0]}
        )
        try:
            y_pos = list(range(len(study_ids)))
            labels = []
            for sid in study_ids:
                adm = studies_audit[sid].get("study_admission")
                labels.append(f"{sid} [BLOCKED]" if adm == "block" else sid)

            lefts = [0] * len(study_ids)
            for tkey, tlabel in tiers:
                vals = [
                    int((studies_audit[sid].get("tier_counts") or {}).get(tkey, 0))
                    for sid in study_ids
                ]
                if tkey == "retracted" and not any(vals):
                    continue
                ax1.barh(y_pos, vals, left=lefts, color=TIER_COLORS[tkey], label=tlabel, height=0.62)
                lefts = [a + b for a, b in zip(lefts, vals)]

            ax1.set_yticks(y_pos)
            ax1.set_yticklabels(labels, fontsize=9.5)
            ax1.invert_yaxis()
            ax1.set_xlabel("Formal Claims Count", fontsize=10)
            ax1.set_title("Formal Epistemic Tier Breakdown", fontsize=11, fontweight="bold")
            ax1.legend(
                loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False, fontsize=8.5
            )
            ax1.grid(axis="x", linestyle="--", alpha=0.35)
            ax1.spines["top"].set_visible(False)
            ax1.spines["right"].set_visible(False)

            wapes: list[float | None] = []
            host_baselines: list[float | None] = []
            beats_flags: list[bool | None] = []
            for sid in study_ids:
                rec = studies_audit[sid] or {}
                w = rec.get("holdout_wape")
                w_f: float | None = None
                if w is not None and not isinstance(w, bool):
                    try:
                        cand_w = float(w)
                        if math.isfinite(cand_w):
                            w_f = cand_w
                    except (TypeError, ValueError):
                        pass
                wapes.append(w_f)

                hb_nested = rec.get("holdout_baseline_benchmarks")
                hb_dict = hb_nested if isinstance(hb_nested, dict) else {}
                raw_hb = rec.get("host_baseline_wape")
                if raw_hb is None:
                    raw_hb = hb_dict.get("flat_last_train_wape")
                hb_f: float | None = None
                if raw_hb is not None and not isinstance(raw_hb, bool):
                    try:
                        cand_hb = float(raw_hb)
                        if math.isfinite(cand_hb):
                            hb_f = cand_hb
                    except (TypeError, ValueError):
                        pass
                host_baselines.append(hb_f)

                raw_beats = rec.get("beats_flat_last_train")
                if not isinstance(raw_beats, bool):
                    raw_beats = hb_dict.get("beats_flat_last_train")
                if isinstance(raw_beats, bool):
                    beats_flags.append(raw_beats)
                elif w_f is not None and hb_f is not None:
                    beats_flags.append(w_f <= hb_f)
                else:
                    beats_flags.append(None)

            has_per_study_baselines = any(
                hb is not None or b is not None for hb, b in zip(host_baselines, beats_flags)
            )
            bar_vals = [w * 100.0 if w is not None else 0.0 for w in wapes]
            bar_cols: list[str] = []
            if has_per_study_baselines:
                for w, beats in zip(wapes, beats_flags):
                    if w is None:
                        bar_cols.append("#dddddd")
                    elif beats is True:
                        bar_cols.append("#2b8cbe")
                    elif beats is False:
                        bar_cols.append("#8c2d04")
                    else:
                        bar_cols.append("#888888")
            else:
                for w in wapes:
                    if w is None:
                        bar_cols.append("#dddddd")
                    elif naive_benchmark_wape is None:
                        bar_cols.append("#2b8cbe")
                    elif w <= naive_benchmark_wape:
                        bar_cols.append("#2b8cbe")
                    else:
                        bar_cols.append("#8c2d04")

            ax2.barh(y_pos, bar_vals, color=bar_cols, height=0.62, zorder=2)
            max_x = max(
                bar_vals + [hb * 100.0 for hb in host_baselines if hb is not None] + [20.0]
            )
            if has_per_study_baselines:
                from matplotlib.lines import Line2D
                from matplotlib.patches import Patch

                has_any_marker = False
                for i, hb in enumerate(host_baselines):
                    if hb is not None:
                        has_any_marker = True
                        hb_pct = hb * 100.0
                        ax2.plot(
                            [hb_pct, hb_pct],
                            [i - 0.31, i + 0.31],
                            color="#b2182b",
                            linewidth=2.0,
                            zorder=4,
                        )
                        ax2.scatter([hb_pct], [i], color="#b2182b", marker="d", s=24, zorder=5)

                r_handles: list[Any] = [
                    Patch(facecolor="#2b8cbe", label="Beats own baseline"),
                    Patch(facecolor="#8c2d04", label="> own baseline"),
                ]
                if any(w is not None and b is None for w, b in zip(wapes, beats_flags)):
                    r_handles.append(Patch(facecolor="#888888", label="No host baseline"))
                if has_any_marker:
                    r_handles.append(
                        Line2D(
                            [0],
                            [0],
                            color="#b2182b",
                            marker="d",
                            markersize=5,
                            linewidth=1.6,
                            label="Own flat baseline",
                        )
                    )
                ax2.legend(
                    handles=r_handles,
                    loc="upper center",
                    bbox_to_anchor=(0.5, -0.14),
                    ncol=2,
                    frameon=False,
                    fontsize=8.0,
                )
            elif naive_benchmark_wape is not None:
                from matplotlib.lines import Line2D
                from matplotlib.patches import Patch

                bm_pct = naive_benchmark_wape * 100.0
                max_x = max(max_x, bm_pct)
                ax2.axvline(
                    bm_pct,
                    color="#b2182b",
                    linestyle="--",
                    linewidth=1.4,
                    zorder=3,
                )
                r_handles = [
                    Patch(facecolor="#2b8cbe", label=f"≤ {bm_pct:.1f}%"),
                    Patch(facecolor="#8c2d04", label=f"> {bm_pct:.1f}%"),
                    Line2D([0], [0], color="#b2182b", linestyle="--", linewidth=1.4, label=f"Benchmark ({bm_pct:.1f}%)"),
                ]
                ax2.legend(
                    handles=r_handles,
                    loc="upper center",
                    bbox_to_anchor=(0.5, -0.14),
                    ncol=3,
                    frameon=False,
                    fontsize=8.0,
                )

            for i, (w, bv, hb) in enumerate(zip(wapes, bar_vals, host_baselines)):
                lbl = f"{bv:.1f}%" if w is not None else "n/a"
                txt_x = bv + max_x * 0.02
                if has_per_study_baselines and hb is not None:
                    hb_pct = hb * 100.0
                    if hb_pct >= bv and (hb_pct - bv) < max_x * 0.14:
                        txt_x = hb_pct + max_x * 0.025
                ax2.text(
                    txt_x,
                    i,
                    lbl,
                    va="center",
                    fontsize=8.3,
                    color="#222222",
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=1.0),
                    zorder=6,
                )

            ax2.set_yticks(y_pos)
            ax2.set_yticklabels([""] * len(study_ids))
            ax2.invert_yaxis()
            ax2.set_xlabel("Holdout WAPE (%)", fontsize=10)
            ax2.set_title("Out-of-Sample Forecast Error", fontsize=11, fontweight="bold")
            ax2.set_xlim(0, max_x * 1.24)
            ax2.grid(axis="x", linestyle="--", alpha=0.35)
            ax2.spines["top"].set_visible(False)
            ax2.spines["right"].set_visible(False)

            fig.suptitle(title, fontsize=13, fontweight="bold", y=0.99)
            fig.tight_layout(rect=[0, 0, 1, 0.94])
            fig.savefig(out, dpi=300, bbox_inches="tight")
        finally:
            plt.close(fig)
    return out


def plot_interval_comparison(
    items: Sequence[dict[str, Any]],
    out_path: Path | str,
    title: str = "Estimates & Uncertainty Ranges",
    xlabel: str = "Estimate",
    thresholds: Sequence[tuple[float, str]] = (),
    log_scale: bool = False,
) -> Path:
    """Horizontal point + interval forest plot with tier legend and safe axis bounds."""
    _, plt = _import_matplotlib()
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not items:
        raise ValueError("items is empty; cannot plot interval comparison")

    with plt.rc_context(_RC_STYLE):
        fig_h = max(3.8, 0.56 * len(items) + 2.0)
        fig, ax = plt.subplots(figsize=(11.0, fig_h))
        try:
            labels = [str(it["label"]) for it in items]
            y_pos = list(range(len(items)))
            all_vals: list[float] = []
            seen_tiers: list[str] = []

            for i, it in enumerate(items):
                pt = float(it["point"])
                lo = float(pt if it.get("low") is None else it["low"])
                hi = float(pt if it.get("high") is None else it["high"])
                if not all(math.isfinite(x) for x in (pt, lo, hi)):
                    raise ValueError(f"Non-finite interval values for '{it['label']}'")
                if log_scale and min(pt, lo, hi) <= 0:
                    raise ValueError(f"Log-scale interval requires positive values for '{it['label']}'")
                all_vals.extend([pt, lo, hi])

                tier_key = str(it.get("tier") or "")
                color = TIER_COLORS.get(tier_key, str(it.get("color", "#2166ac")))
                if tier_key in TIER_COLORS and tier_key not in seen_tiers:
                    seen_tiers.append(tier_key)

                ax.plot([lo, hi], [i, i], color=color, linewidth=2.4, solid_capstyle="round", zorder=3)
                ax.scatter([pt], [i], color=color, s=55, zorder=4)
                note = it.get("annotation")
                if note:
                    ax.text(
                        hi * (1.14 if log_scale else 1.0),
                        i,
                        f"  {note}" if not log_scale else str(note),
                        va="center",
                        fontsize=8.3,
                        color="#222222",
                        bbox=dict(facecolor="white", edgecolor="none", alpha=0.92, pad=1.2),
                        zorder=5,
                    )

            validated_thresh: list[tuple[float, str]] = []
            for raw_val, tlabel in thresholds:
                tv = float(raw_val)
                if not math.isfinite(tv):
                    raise ValueError(f"Non-finite threshold value for '{tlabel}': {raw_val!r}")
                if log_scale and tv <= 0:
                    raise ValueError(f"Log-scale threshold requires positive value for '{tlabel}': {raw_val!r}")
                validated_thresh.append((tv, str(tlabel)))

            sorted_thresh = sorted(validated_thresh, key=lambda x: x[0])
            for t_idx, (val, tlabel) in enumerate(sorted_thresh):
                all_vals.append(val)
                ax.axvline(val, color="#666666", linestyle="--", linewidth=1.2, alpha=0.75, zorder=1)
                if len(sorted_thresh) >= 2:
                    ha = "right" if t_idx == 0 else "left"
                    x_pos = val * 0.90 if (log_scale and t_idx == 0) else (val * 1.12 if log_scale else val)
                else:
                    ha = "center"
                    x_pos = val
                ax.text(
                    x_pos,
                    -0.58,
                    tlabel,
                    ha=ha,
                    va="bottom",
                    fontsize=8.3,
                    fontweight="bold",
                    color="#444444",
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=0.8),
                    zorder=6,
                )

            min_v, max_v = min(all_vals), max(all_vals)
            if log_scale:
                ax.set_xscale("log")
                ax.xaxis.set_major_formatter(
                    FuncFormatter(lambda x, _: f"{x:,.0f}" if x >= 1 else f"{x:g}")
                )
                ax.set_xlim(min_v * 0.65, max_v * 11.5)
            else:
                span = max(1e-9, max_v - min_v)
                ax.set_xlim(min_v - 0.08 * span, max_v + 0.35 * span)

            if seen_tiers:
                handles = [
                    Line2D([0], [0], color=TIER_COLORS[t], marker="o", linewidth=2.4, label=TIER_LABELS[t])
                    for t in seen_tiers
                ]
                ax.legend(
                    handles=handles,
                    loc="upper center",
                    bbox_to_anchor=(0.5, -0.15),
                    ncol=min(4, len(handles)),
                    frameon=False,
                    fontsize=8.5,
                )

            ax.set_yticks(y_pos)
            ax.set_yticklabels(labels, fontsize=9.5)
            ax.invert_yaxis()
            ax.set_xlabel(xlabel, fontsize=10)
            ax.set_title(title, fontsize=12, fontweight="bold", pad=28)
            ax.grid(axis="x", linestyle="--", alpha=0.35)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

            fig.tight_layout()
            fig.savefig(out, dpi=300, bbox_inches="tight")
        finally:
            plt.close(fig)
    return out


def plot_observed_vs_predicted(
    checks: Sequence[dict[str, Any]],
    out_path: Path | str,
    title: str = "External Reality Checks: Observed vs. Frozen Model Predictions",
    xlabel: str = "Effect Ratio / Metric",
    observed_label: str = "Observed (95% CI)",
    null_line: float | None = 1.0,
) -> Path:
    """Compare observed trial/survey benchmarks against frozen models with stable model colors."""
    _, plt = _import_matplotlib()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not checks:
        raise ValueError("checks is empty; cannot plot observed vs predicted")

    model_palette = ["#2166ac", "#d95f02", "#7570b3", "#1b9e77", "#e7298a", "#66a61e"]
    # Assign deterministic color and vertical slot by unique model identity across ALL rows
    model_names: list[str] = []
    for chk in checks:
        for pred in chk.get("predictions", []):
            pname = str(pred.get("model") or "Model")
            if pname not in model_names:
                model_names.append(pname)
    model_to_idx = {name: idx for idx, name in enumerate(model_names)}
    n_models = max(1, len(model_names))
    slot_step = min(0.16, 0.55 / max(1, n_models))

    with plt.rc_context(_RC_STYLE):
        fig_h = max(3.8, 0.85 * len(checks) + 1.8)
        fig, ax = plt.subplots(figsize=(10.8, fig_h))
        try:
            legend_seen: set[str] = set()
            for i, chk in enumerate(checks):
                obs = float(chk["observed"])
                obs_lo = float(obs if chk.get("obs_low") is None else chk["obs_low"])
                obs_hi = float(obs if chk.get("obs_high") is None else chk["obs_high"])
                lbl = observed_label if "Observed" not in legend_seen else None
                legend_seen.add("Observed")
                ax.plot([obs_lo, obs_hi], [i - 0.16, i - 0.16], color="#111111", linewidth=2.5)
                ax.scatter([obs], [i - 0.16], color="#111111", marker="D", s=55, zorder=5, label=lbl)

                for pred in chk.get("predictions", []):
                    pname = str(pred.get("model") or "Model")
                    midx = model_to_idx[pname]
                    col = model_palette[midx % len(model_palette)]
                    offset = 0.04 + midx * slot_step
                    p_pt = float(pred["point"])
                    p_lo = float(p_pt if pred.get("low") is None else pred["low"])
                    p_hi = float(p_pt if pred.get("high") is None else pred["high"])
                    plbl = pname if pname not in legend_seen else None
                    legend_seen.add(pname)
                    ax.plot([p_lo, p_hi], [i + offset, i + offset], color=col, linewidth=2.0, alpha=0.88)
                    ax.scatter([p_pt], [i + offset], color=col, s=42, zorder=4, label=plbl)

            if null_line is not None:
                ax.axvline(null_line, color="#888888", linestyle=":", linewidth=1.2)

            ax.set_yticks(list(range(len(checks))))
            ax.set_yticklabels([str(c["label"]) for c in checks], fontsize=9.5)
            ax.invert_yaxis()
            ax.set_xlabel(xlabel, fontsize=10)
            ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
            ax.legend(
                loc="upper center",
                bbox_to_anchor=(0.5, -0.16),
                ncol=2,
                frameon=False,
                fontsize=8.5,
            )
            ax.grid(axis="x", linestyle="--", alpha=0.35)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

            fig.tight_layout()
            fig.savefig(out, dpi=300, bbox_inches="tight")
        finally:
            plt.close(fig)
    return out


def generate_standard_charts(
    out_dir: Path | str,
    *,
    studies_audit: dict[str, dict[str, Any]] | None = None,
    chart_specs_path: Path | str | None = None,
    ledger_dir: Path | str | None = None,
    studies_audit_path: Path | str | None = None,
) -> list[dict[str, str]]:
    """Generate configured standard + bespoke LLM-authored figures and write `figures_manifest.json`."""
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    generated: list[dict[str, str]] = []
    used_names: set[str] = set()

    def _register(fname: str, caption: str, anchor: str | None = None) -> None:
        if fname in used_names:
            raise ValueError(f"Duplicate chart filename in specs: '{fname}'")
        used_names.add(fname)
        entry: dict[str, str] = {"filename": fname, "caption": caption}
        if anchor:
            entry["anchor"] = anchor
        generated.append(entry)

    specs: dict[str, Any] = {}
    specs_base = Path.cwd()
    if chart_specs_path is not None:
        cp = Path(chart_specs_path)
        if not cp.is_file():
            raise FileNotFoundError(f"Chart specs file does not exist: {cp}")
        specs_base = cp.parent.resolve()
        specs = yaml.safe_load(cp.read_text(encoding="utf-8")) or {}

    if studies_audit:
        sc_cfg = specs.get("scorecard", {})
        fname = _safe_filename(sc_cfg.get("filename", "fig1_study_scorecard.png"))
        plot_study_scorecard(
            studies_audit,
            dest / fname,
            title=sc_cfg.get("title", "Study Epistemic Scorecard & Validation Error"),
            naive_benchmark_wape=sc_cfg.get("naive_benchmark_wape"),
        )
        _register(
            fname,
            sc_cfg.get("caption", "Formal claim-tier composition and holdout error across studies."),
            sc_cfg.get("anchor"),
        )

    for idx, ic in enumerate(specs.get("interval_charts", []), start=2):
        fname = _safe_filename(ic.get("filename", f"fig{idx}_intervals.png"))
        thresholds = [(float(t["value"]), str(t["label"])) for t in ic.get("thresholds", [])]
        plot_interval_comparison(
            ic["items"],
            dest / fname,
            title=ic.get("title", "Comparison Across Options"),
            xlabel=ic.get("xlabel", "Estimate"),
            thresholds=thresholds,
            log_scale=bool(ic.get("log_scale", False)),
        )
        _register(fname, ic.get("caption", ic.get("title", fname)), ic.get("anchor"))

    for idx, rc in enumerate(specs.get("reality_checks", []), start=1):
        fname = _safe_filename(rc.get("filename", f"fig_reality_check_{idx}.png"))
        plot_observed_vs_predicted(
            rc["checks"],
            dest / fname,
            title=rc.get("title", "Observed vs. Predicted Reality Checks"),
            xlabel=rc.get("xlabel", "Effect Ratio"),
            observed_label=rc.get("observed_label", "Observed (95% CI)"),
            null_line=rc.get("null_line", 1.0),
        )
        _register(fname, rc.get("caption", rc.get("title", fname)), rc.get("anchor"))

    # Execute bespoke LLM-authored figure scripts cleanly (grounded via --ledger & --audit)
    for cf in specs.get("custom_figures", []):
        fname = _safe_filename(str(cf["filename"]))
        script_raw = Path(str(cf["script"]))
        script_path = script_raw if script_raw.is_absolute() else (specs_base / script_raw).resolve()
        if not script_path.is_file():
            raise FileNotFoundError(f"Custom chart script does not exist: {script_path}")
        out_img = dest / fname
        cmd = [sys.executable, str(script_path), "--out", str(out_img)]
        if ledger_dir is not None:
            cmd += ["--ledger", str(Path(ledger_dir).resolve())]
        if studies_audit_path is not None:
            cmd += ["--audit", str(Path(studies_audit_path).resolve())]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Custom chart script '{script_path.name}' failed (rc={proc.returncode}): "
                f"{(proc.stderr or proc.stdout).strip()[-400:]}"
            )
        if not out_img.is_file() or out_img.stat().st_size == 0:
            raise RuntimeError(f"Custom chart script '{script_path.name}' did not produce {out_img}")
        _register(fname, str(cf.get("caption") or cf.get("title") or fname), cf.get("anchor"))

    (dest / "figures_manifest.json").write_text(json.dumps(generated, indent=2), encoding="utf-8")
    return generated
