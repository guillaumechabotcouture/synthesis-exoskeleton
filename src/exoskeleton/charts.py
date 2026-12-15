"""Reusable, data-driven 300-DPI synthesis chart builders.

Requires optional dependency `matplotlib` (lazy-imported so core CLI stays lean).
Disables matplotlib `$` math-mode parsing globally so currency labels never glitch.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import yaml

# Colorblind-safe editorial palette
TIER_COLORS = {
    "high_confidence": "#1b7837",
    "directional_conditional": "#2166ac",
    "evidence_limited": "#e08214",
    "exploratory_withheld": "#999999",
    "retracted": "#b2182b",
}


def _import_matplotlib() -> tuple[Any, Any]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams["text.parse_math"] = False
        plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
        plt.rcParams["axes.edgecolor"] = "#cccccc"
        plt.rcParams["axes.linewidth"] = 0.8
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
    ]

    fig_h = max(3.6, 0.55 * len(study_ids) + 1.8)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, fig_h), gridspec_kw={"width_ratios": [1.3, 1.0]})

    y_pos = list(range(len(study_ids)))
    lefts = [0] * len(study_ids)
    for tkey, tlabel in tiers:
        vals = [int((studies_audit[sid].get("tier_counts") or {}).get(tkey, 0)) for sid in study_ids]
        ax1.barh(y_pos, vals, left=lefts, color=TIER_COLORS[tkey], label=tlabel, height=0.62)
        lefts = [a + b for a, b in zip(lefts, vals)]

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(study_ids, fontsize=9.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("Formal Claims Count", fontsize=10)
    ax1.set_title("Formal Epistemic Tier Breakdown", fontsize=11, fontweight="bold")
    ax1.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        ncol=2,
        frameon=False,
        fontsize=8.5,
    )
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    wapes = [studies_audit[sid].get("holdout_wape") for sid in study_ids]
    bar_vals = [float(w) * 100.0 if w is not None else 0.0 for w in wapes]
    bar_cols = []
    for w in wapes:
        if w is None:
            bar_cols.append("#dddddd")
        elif naive_benchmark_wape is not None and float(w) <= naive_benchmark_wape:
            bar_cols.append("#1b7837")
        else:
            bar_cols.append("#d95f02")

    ax2.barh(y_pos, bar_vals, color=bar_cols, height=0.62)
    for i, (w, bv) in enumerate(zip(wapes, bar_vals)):
        lbl = f"{bv:.1f}%" if w is not None else "n/a"
        ax2.text(bv + 0.8, i, lbl, va="center", fontsize=8.5, color="#333333")
    if naive_benchmark_wape is not None:
        bm_pct = naive_benchmark_wape * 100.0
        ax2.axvline(bm_pct, color="#b2182b", linestyle="--", linewidth=1.4, label=f"Naive benchmark ({bm_pct:.1f}%)")
        ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), frameon=False, fontsize=8.5)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([""] * len(study_ids))
    ax2.invert_yaxis()
    ax2.set_xlabel("Holdout WAPE (%)", fontsize=10)
    ax2.set_title("Out-of-Sample Forecast Error", fontsize=11, fontweight="bold")
    ax2.set_xlim(0, max(bar_vals + [25.0]) * 1.22)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_interval_comparison(
    items: Sequence[dict[str, Any]],
    out_path: Path | str,
    title: str = "Intervention Estimates & Uncertainty Ranges",
    xlabel: str = "Estimate",
    thresholds: Sequence[tuple[float, str]] = (),
    log_scale: bool = False,
) -> Path:
    """Horizontal point + interval forest plot with optional threshold lines."""
    _, plt = _import_matplotlib()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not items:
        raise ValueError("items is empty; cannot plot interval comparison")

    fig_h = max(3.5, 0.55 * len(items) + 1.6)
    fig, ax = plt.subplots(figsize=(10.5, fig_h))

    labels = [str(it["label"]) for it in items]
    y_pos = list(range(len(items)))

    for i, it in enumerate(items):
        pt = float(it["point"])
        lo = float(it.get("low", pt))
        hi = float(it.get("high", pt))
        color = TIER_COLORS.get(str(it.get("tier", "")), str(it.get("color", "#2166ac")))
        ax.plot([lo, hi], [i, i], color=color, linewidth=2.4, solid_capstyle="round")
        ax.scatter([pt], [i], color=color, s=55, zorder=4)
        note = it.get("annotation")
        if note:
            ax.text(hi, i, f"  {note}", va="center", fontsize=8.5, color="#333333")

    for val, tlabel in thresholds:
        ax.axvline(val, color="#666666", linestyle="--", linewidth=1.2, alpha=0.8)
        ax.text(val, -0.55, tlabel, ha="center", va="bottom", fontsize=8.5, color="#444444")

    if log_scale:
        from matplotlib.ticker import FuncFormatter

        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(
            FuncFormatter(lambda x, _: f"{x:,.0f}" if x >= 1 else f"{x:g}")
        )
        max_hi = max(float(it.get("high", it["point"])) for it in items)
        min_lo = min(float(it.get("low", it["point"])) for it in items)
        ax.set_xlim(max(1e-3, min_lo * 0.65), max_hi * 4.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=16)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_observed_vs_predicted(
    checks: Sequence[dict[str, Any]],
    out_path: Path | str,
    title: str = "External Reality Checks: Observed vs. Frozen Model Predictions",
    xlabel: str = "Effect Ratio / Metric",
    null_line: float | None = 1.0,
) -> Path:
    """Compare observed trial/survey benchmarks against one or more frozen models."""
    _, plt = _import_matplotlib()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not checks:
        raise ValueError("checks is empty; cannot plot observed vs predicted")

    fig_h = max(3.6, 0.78 * len(checks) + 1.8)
    fig, ax = plt.subplots(figsize=(10.5, fig_h))
    model_palette = ["#2166ac", "#d95f02", "#7570b3", "#1b9e77"]
    legend_seen: set[str] = set()

    for i, chk in enumerate(checks):
        obs = float(chk["observed"])
        obs_lo = float(chk.get("obs_low", obs))
        obs_hi = float(chk.get("obs_high", obs))
        lbl = "Observed (95% CI)" if "Observed" not in legend_seen else None
        legend_seen.add("Observed")
        ax.plot([obs_lo, obs_hi], [i - 0.14, i - 0.14], color="#111111", linewidth=2.5)
        ax.scatter([obs], [i - 0.14], color="#111111", marker="D", s=55, zorder=5, label=lbl)

        preds = chk.get("predictions", [])
        for j, pred in enumerate(preds):
            pname = str(pred.get("model", f"Model {j + 1}"))
            col = model_palette[j % len(model_palette)]
            offset = 0.08 + j * 0.16
            p_pt = float(pred["point"])
            p_lo = float(pred.get("low", p_pt))
            p_hi = float(pred.get("high", p_pt))
            plbl = pname if pname not in legend_seen else None
            legend_seen.add(pname)
            ax.plot([p_lo, p_hi], [i + offset, i + offset], color=col, linewidth=2.0, alpha=0.85)
            ax.scatter([p_pt], [i + offset], color=col, s=42, zorder=4, label=plbl)

    if null_line is not None:
        ax.axvline(null_line, color="#888888", linestyle=":", linewidth=1.2)

    ax.set_yticks(list(range(len(checks))))
    ax.set_yticklabels([str(c["label"]) for c in checks], fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.legend(loc="best", frameon=True, fontsize=8.5)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def generate_standard_charts(
    out_dir: Path | str,
    *,
    studies_audit: dict[str, dict[str, Any]] | None = None,
    chart_specs_path: Path | str | None = None,
) -> list[dict[str, str]]:
    """Generate configured figures into `out_dir` and return figure manifest entries."""
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    generated: list[dict[str, str]] = []

    specs: dict[str, Any] = {}
    if chart_specs_path and Path(chart_specs_path).exists():
        specs = yaml.safe_load(Path(chart_specs_path).read_text(encoding="utf-8")) or {}

    if studies_audit:
        sc_cfg = specs.get("scorecard", {})
        p = plot_study_scorecard(
            studies_audit,
            dest / "fig1_study_scorecard.png",
            title=sc_cfg.get("title", "Study Epistemic Scorecard & Validation Error"),
            naive_benchmark_wape=sc_cfg.get("naive_benchmark_wape"),
        )
        generated.append(
            {
                "filename": p.name,
                "caption": sc_cfg.get(
                    "caption",
                    "Formal claim-tier composition and out-of-sample forecast error across studies.",
                ),
            }
        )

    for idx, ic in enumerate(specs.get("interval_charts", []), start=2):
        fname = ic.get("filename", f"fig{idx}_intervals.png")
        thresholds = [(float(t["value"]), str(t["label"])) for t in ic.get("thresholds", [])]
        p = plot_interval_comparison(
            ic["items"],
            dest / fname,
            title=ic.get("title", "Comparison Across Options"),
            xlabel=ic.get("xlabel", "Estimate"),
            thresholds=thresholds,
            log_scale=bool(ic.get("log_scale", False)),
        )
        generated.append({"filename": p.name, "caption": ic.get("caption", ic.get("title", fname))})

    for idx, rc in enumerate(specs.get("reality_checks", []), start=1):
        fname = rc.get("filename", f"fig_reality_check_{idx}.png")
        p = plot_observed_vs_predicted(
            rc["checks"],
            dest / fname,
            title=rc.get("title", "Observed vs. Predicted Reality Checks"),
            xlabel=rc.get("xlabel", "Effect Ratio"),
            null_line=rc.get("null_line", 1.0),
        )
        generated.append({"filename": p.name, "caption": rc.get("caption", rc.get("title", fname))})

    return generated
