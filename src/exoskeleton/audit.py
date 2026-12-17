"""Deterministic forensic auditor for computational/modeling study outputs.

Invariants enforced:
  - Missing evidence stays `None` (unknown), never silently coerced to `0` or `clean=True`.
  - Full floating-point and scientific-notation parsing (`8e-2` -> `0.08`, never `8.0`).
  - Relative paths in `studies.yaml` resolve against `studies.yaml.parent`.
"""

from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path
from typing import Any

import yaml

_FLOAT_RE = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"

QUARANTINED_ADMISSIONS = frozenset(
    {
        "exploratory_withheld",
        "pivotal_blocked",
        "block",
        "blocked",
        "withheld",
        "rejected",
        "fail",
        "failed",
    }
)

_POLICY_MAGNITUDE_RE = re.compile(
    r"(?:"
    r"\$\s*[0-9][0-9,]*(?:\.[0-9]+)?(?:\s*[kKmMbB])?(?:/[A-Za-z][A-Za-z0-9_-]*)?"
    r"|\b(?:USD|EUR)\s*[0-9][0-9,]*(?:\.[0-9]+)?(?:\s*[kKmMbB])?(?:/[A-Za-z][A-Za-z0-9_-]*)?"
    r"|\b(?:ICER|NMB|ROI|BCR)\b[^\n|.;]{0,30}[0-9]"
    r"|\b[0-9][0-9,]*(?:\.[0-9]+)?\s*(?:per\s+(?:DALY|QALY|YLL|LYG|case|death|life|unit|person|averted)|/\s*(?:DALY|QALY|YLL|LYG|case|death|unit))\b"
    r"|\b[0-9]+(?:\.[0-9]+)?%\s*(?:reduction|decrease|increase|averted|lower|higher|fewer|more|drop|gain|incidence|mortality)\b"
    r")",
    re.IGNORECASE,
)

_INLINE_QUARANTINE_RE = re.compile(
    r"\b(?:quarantin\w*|do\s+not\s+cite|not\s+for\s+policy|diagnostic\s+only)\b",
    re.IGNORECASE,
)

_EXEMPT_HEADING_RE = re.compile(
    r"(?:quarantined\s+diagnostics|do\s+not\s+cite|exploratory\s*[/&]\s*withheld|"
    r"overturned\s*&\s*retracted|do-not-regress|"
    r"validation\s*&\s*reproducibility\s+scorecard|references\s*&\s*auditable\s+sources|"
    r"open\s+critiques|logical-link\s+audits)",
    re.IGNORECASE,
)

_ENGINE_BURNIN_RE = re.compile(
    r"\b(?:burn[_-]?in|nburn|dt_burn|equilib\w*|steady[_-]?state|stationar\w*|spin[_-]?up)\b",
    re.IGNORECASE,
)


def is_study_quarantined(study_audit: dict[str, Any] | None) -> bool:
    """Return True if a study's admission indicates failed validation / policy quarantine."""
    if not isinstance(study_audit, dict):
        return False
    adm = str(study_audit.get("study_admission") or "").strip().lower().replace("-", "_").replace(" ", "_")
    if not adm:
        return False
    if adm in QUARANTINED_ADMISSIONS:
        return True
    return any(tok in adm for tok in ("withheld", "blocked", "block", "reject", "quarantin"))


def is_claim_quarantined(
    claim: dict[str, Any],
    studies_audit: dict[str, dict[str, Any]] | None = None,
) -> bool:
    """Return True if a claim is `exploratory_withheld` or backed solely by quarantined studies."""
    if str(claim.get("tier") or "").strip().lower() == "exploratory_withheld":
        return True
    if not studies_audit:
        return False
    sup_facts = [str(x).strip() for x in (claim.get("supported_by_facts") or []) if x is not None and str(x).strip()]
    sup_studies = [str(x).strip() for x in (claim.get("supported_by_studies") or []) if x is not None and str(x).strip()]
    if sup_facts or not sup_studies:
        return False
    return all(is_study_quarantined(studies_audit.get(sid)) for sid in sup_studies)


def _extract_policy_magnitudes(text: str, limit: int = 6) -> list[str]:
    seen: list[str] = []
    for m in _POLICY_MAGNITUDE_RE.finditer(text or ""):
        tok = " ".join(m.group(0).split()).strip()
        if tok and tok not in seen:
            seen.append(tok)
            if len(seen) >= limit:
                break
    return seen


def _flatten_table_text(table: Any) -> str:
    if not table:
        return ""
    parts: list[str] = []
    if isinstance(table, dict):
        for h in table.get("headers") or []:
            parts.append(str(h))
        for r in table.get("rows") or []:
            if isinstance(r, (list, tuple)):
                parts.extend(str(c) for c in r)
            else:
                parts.append(str(r))
    elif isinstance(table, list):
        for row in table:
            if isinstance(row, dict):
                parts.extend(f"{k}: {v}" for k, v in row.items())
            else:
                parts.append(str(row))
    return " ".join(parts)


def check_markdown_quarantine_leaks(
    md_text: str,
    studies_audit: dict[str, dict[str, Any]],
    ledger: dict[str, dict[str, dict[str, Any]]] | None = None,
) -> list[dict[str, Any]]:
    """Flag headline/policy sections in Markdown that quote magnitudes from quarantined studies."""
    if not md_text or not studies_audit:
        return []

    quarantined_ids: set[str] = {
        str(sid).strip()
        for sid, aud in studies_audit.items()
        if str(sid).strip() and is_study_quarantined(aud)
    }
    if ledger:
        for cid, claim in (ledger.get("claims") or {}).items():
            if claim.get("tier") == "retracted" or claim.get("superseded_by"):
                continue
            if is_claim_quarantined(claim, studies_audit):
                quarantined_ids.add(str(cid).strip())

    if not quarantined_ids:
        return []

    id_patterns = [
        (qid, re.compile(rf"(?<![A-Za-z0-9_-]){re.escape(qid)}(?![A-Za-z0-9_-])"))
        for qid in sorted(quarantined_ids)
    ]

    warnings: list[dict[str, Any]] = []
    heading_stack: dict[int, str] = {}
    current_heading = "(document root)"

    for line_no, raw_line in enumerate(md_text.splitlines(), start=1):
        s = raw_line.strip()
        m_h = re.match(r"^(#{1,4})\s+(.*)$", s)
        if m_h:
            lvl = len(m_h.group(1))
            title = m_h.group(2).strip()
            for deeper in [k for k in heading_stack if k >= lvl]:
                del heading_stack[deeper]
            heading_stack[lvl] = title
            current_heading = title
            continue

        if not s:
            continue

        if any(_EXEMPT_HEADING_RE.search(h) for h in heading_stack.values()):
            continue

        matched_ids = [qid for qid, pat in id_patterns if pat.search(s)]
        if not matched_ids:
            continue

        mags = _extract_policy_magnitudes(s)
        if not mags:
            continue

        # Mask matched study/claim IDs before checking for an explicit quarantine disclaimer
        masked = s
        for qid, pat in id_patterns:
            if qid in matched_ids:
                masked = pat.sub("", masked)
        if _INLINE_QUARANTINE_RE.search(masked):
            continue

        warnings.append(
            {
                "scope": "brief_markdown",
                "section": current_heading,
                "line_no": line_no,
                "referenced_ids": matched_ids,
                "quoted_magnitudes": mags,
                "message": (
                    f"Section '{current_heading}' (line {line_no}) quotes policy/ICER magnitude(s) "
                    f"{mags} alongside quarantined study/claim {matched_ids} outside a "
                    f"'Quarantined Diagnostics — Do Not Cite for Policy' section."
                ),
            }
        )

    return warnings


def audit_quarantine_compliance(
    ledger: dict[str, dict[str, dict[str, Any]]],
    studies_audit: dict[str, dict[str, Any]],
    brief_md: str | None = None,
) -> list[dict[str, Any]]:
    """Flag headline claims or synthesis sections leaking numbers from withheld/blocked studies."""
    warnings: list[dict[str, Any]] = []
    if not studies_audit:
        return warnings

    claims = ledger.get("claims") or {}
    for cid in sorted(claims):
        c = claims[cid]
        tier = str(c.get("tier") or "").strip().lower()
        if tier in ("retracted", "exploratory_withheld") or c.get("superseded_by"):
            continue
        sup_studies = [str(s).strip() for s in (c.get("supported_by_studies") or []) if s is not None and str(s).strip()]
        q_studies = [sid for sid in sup_studies if is_study_quarantined(studies_audit.get(sid))]
        if not q_studies:
            continue

        if c.get("quarantine_separated") is True:
            continue

        policy_chunks = [
            str(c.get("headline") or ""),
            str(c.get("claim") or ""),
            str(c.get("range_summary") or ""),
            str(c.get("conditional_inference") or ""),
            _flatten_table_text(c.get("evidence_table")),
        ]
        combined_text = " ".join(ch for ch in policy_chunks if ch.strip())
        if re.search(r"quarantined\s+diagnostics|do\s+not\s+cite\s+for\s+policy", combined_text, re.IGNORECASE):
            continue

        mags = _extract_policy_magnitudes(combined_text)
        sup_facts = [str(x).strip() for x in (c.get("supported_by_facts") or []) if x is not None and str(x).strip()]
        admitted_studies = [sid for sid in sup_studies if sid not in q_studies]
        exclusively_quarantined = (not sup_facts) and (not admitted_studies)

        if mags or exclusively_quarantined:
            admissions = {sid: studies_audit[sid].get("study_admission") for sid in q_studies}
            mag_note = f" (magnitudes: {', '.join(mags)})" if mags else ""
            warnings.append(
                {
                    "scope": "claim",
                    "claim_id": cid,
                    "tier": c.get("tier"),
                    "quarantined_studies": q_studies,
                    "admissions": admissions,
                    "quoted_magnitudes": mags,
                    "message": (
                        f"Claim {cid} (tier='{c.get('tier')}') references quarantined study(ies) "
                        f"{q_studies} ({admissions}){mag_note} without explicit quarantine separation."
                    ),
                }
            )

    if brief_md is not None:
        warnings.extend(check_markdown_quarantine_leaks(brief_md, studies_audit, ledger=ledger))

    return warnings


def _first_not_none(*vals: Any) -> Any:
    for v in vals:
        if v is not None:
            return v
    return None


def _finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) else None
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        try:
            f = float(s)
            return f if math.isfinite(f) else None
        except ValueError:
            return None
    return None


def _extract_interval(val: Any) -> tuple[float, float] | None:
    if isinstance(val, (list, tuple)) and len(val) == 2:
        lo = _finite_float(val[0])
        hi = _finite_float(val[1])
        if lo is not None and hi is not None and lo <= hi:
            return lo, hi
        return None
    if isinstance(val, dict):
        for lo_k, hi_k in (
            ("low", "high"),
            ("lo", "hi"),
            ("p025", "p975"),
            ("q025", "q975"),
            ("lower", "upper"),
            ("lower_95", "upper_95"),
            ("ci_low", "ci_high"),
            ("min", "max"),
        ):
            lo = _finite_float(val.get(lo_k))
            hi = _finite_float(val.get(hi_k))
            if lo is not None and hi is not None and lo <= hi:
                return lo, hi
    return None


_BURNIN_DURATION_TOKENS = (
    "step",
    "year",
    "nburn",
    "iter",
    "epoch",
    "duration",
    "period",
    "horizon",
    "length",
    "cycles",
)


def _classify_burnin_value(val: Any, key_lower: str = "") -> str | None:
    """Classify a single burn-in / equilibrium / stationarity entry as passed | failed | logged | None."""
    if val is None or val == "" or val == {} or val == []:
        return None
    if isinstance(val, bool):
        return "passed" if val else "failed"
    if isinstance(val, (int, float)):
        if not math.isfinite(float(val)):
            return "failed"
        is_duration = (
            key_lower in ("burnin", "burn_in", "spinup", "spin_up")
            or any(tok in key_lower for tok in _BURNIN_DURATION_TOKENS)
        )
        if is_duration and float(val) <= 0:
            return "failed"
        return "logged"
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("fail", "failed", "false", "error", "diverged", "non_stationary", "not_converged"):
            return "failed"
        if s in ("pass", "passed", "ok", "true", "converged", "stationary"):
            return "passed"
        return "logged"
    if isinstance(val, dict):
        saw_pass = False
        for bk in (
            "passed",
            "ok",
            "converged",
            "stationary",
            "equilibrium_reached",
            "burnin_ok",
            "burnin_dt_matches_prod_dt",
        ):
            if bk in val:
                bv = val[bk]
                if bv is False:
                    return "failed"
                if bv is True:
                    saw_pass = True
        for sk in ("status", "result", "verdict"):
            if sk in val and val[sk] is not None:
                sv = str(val[sk]).strip().lower()
                if sv in ("fail", "failed", "false", "error", "diverged", "non_stationary", "not_converged"):
                    return "failed"
                if sv in ("pass", "passed", "ok", "true", "converged", "stationary"):
                    saw_pass = True
        for nk in ("steps", "n_steps", "years", "n_years", "burn_in_years", "burnin_years", "burn_in_steps", "burnin_steps"):
            if nk in val and val[nk] is not None:
                fv = _finite_float(val[nk])
                if fv is not None and fv <= 0:
                    return "failed"
        return "passed" if saw_pass else "logged"
    return "logged"


def _inspect_burnin_metadata(cal: dict[str, Any]) -> tuple[bool, str | None]:
    """Detect burn-in equilibrium / stationarity metadata and status in calibration.json.

    Returns `(has_burnin_check, burnin_check_status)` where `burnin_check_status` is
    `'passed' | 'failed' | 'logged' | None` and `has_burnin_check` is `True` only when
    burn-in metadata is present and NOT failed.
    """
    statuses: list[str] = []

    def _walk(obj: Any, parents: tuple[str, ...]) -> None:
        if not isinstance(obj, dict):
            return
        for k, v in obj.items():
            kl = str(k).strip().lower()
            matched = False
            if any(
                tok in kl
                for tok in (
                    "burnin_check",
                    "burn_in_check",
                    "burnin_equilib",
                    "burn_in_equilib",
                    "burnin_stationar",
                    "burn_in_stationar",
                    "equilib",
                    "steady_state",
                    "steadystate",
                    "spinup_check",
                    "spin_up_check",
                )
            ):
                matched = True
            elif (
                any(tok in kl for tok in ("burnin", "burn_in", "spinup", "spin_up"))
                and not any(
                    p in ("sampler", "smc_telemetry", "mcmc", "sampler_history")
                    for p in parents
                )
            ):
                matched = True
            elif (
                "stationar" in kl
                and not any(
                    excl in kl
                    for excl in ("fold", "rolling", "wape", "non_stationar", "nonstationar", "justified", "justification")
                )
                and not any(
                    p in ("rolling_origin", "memo_gates", "gates", "gate_table")
                    for p in parents
                )
            ):
                matched = True

            if matched:
                st = _classify_burnin_value(v, key_lower=kl)
                if st is not None:
                    statuses.append(st)
            if isinstance(v, dict):
                _walk(v, parents + (kl,))

    _walk(cal, ())
    if not statuses:
        return False, None
    if "failed" in statuses:
        return False, "failed"
    if "passed" in statuses:
        return True, "passed"
    return True, "logged"


def _param_entry_has_tension(info: dict[str, Any]) -> bool:
    for zk in ("z_shift", "prior_z_shift", "prior_posterior_z", "z_vs_prior", "prior_posterior_z_shift"):
        z = _finite_float(info.get(zk))
        if z is not None and abs(z) > 2.5:
            return True

    post_med: float | None = None
    for mk in ("post_median", "posterior_median", "median", "p50", "q50"):
        post_med = _finite_float(info.get(mk))
        if post_med is not None:
            break

    prior_ci: tuple[float, float] | None = None
    for ck in ("prior_95ci", "prior_ci95", "prior_ci_95", "prior_ci", "prior_interval", "prior_95_ci"):
        prior_ci = _extract_interval(info.get(ck))
        if prior_ci is not None:
            break
    if prior_ci is None:
        for lo_k, hi_k in (
            ("prior_ci_low", "prior_ci_high"),
            ("prior_p025", "prior_p975"),
            ("prior_q025", "prior_q975"),
            ("prior_low", "prior_high"),
            ("prior_lower_95", "prior_upper_95"),
        ):
            lo = _finite_float(info.get(lo_k))
            hi = _finite_float(info.get(hi_k))
            if lo is not None and hi is not None and lo <= hi:
                prior_ci = (lo, hi)
                break

    if prior_ci is not None and post_med is not None:
        if post_med < prior_ci[0] or post_med > prior_ci[1]:
            return True

    p_mean = _finite_float(info.get("prior_mean"))
    p_sd = _finite_float(info.get("prior_sd") if info.get("prior_sd") is not None else info.get("prior_std"))
    center = post_med
    if center is None:
        for fk in ("post_mean", "posterior_mean", "mean"):
            center = _finite_float(info.get(fk))
            if center is not None:
                break
    if p_mean is not None and p_sd is not None and p_sd > 0 and center is not None:
        if abs(center - p_mean) / p_sd > 2.5:
            return True

    return False


def _extract_tension_flags(cal: dict[str, Any]) -> list[str]:
    flags: set[str] = set()
    _PARAM_CONTAINER_KEYS = {
        "parameters",
        "posterior_summary",
        "posterior_summaries",
        "parameter_summary",
        "parameter_summaries",
        "prior_posterior",
        "prior_posterior_comparison",
        "prior_posterior_summary",
        "prior_posterior_summaries",
        "posterior",
        "posteriors",
    }

    def _walk(obj: Any, parents: tuple[str, ...]) -> None:
        if not isinstance(obj, dict):
            return

        # Paired sibling dicts format: e.g. prior_95ci + posterior_median
        prior_ci_map = None
        for pk in ("prior_95ci", "prior_ci95", "prior_ci_95", "priors"):
            if isinstance(obj.get(pk), dict):
                prior_ci_map = obj[pk]
                break
        post_med_map = None
        for mk in ("posterior_median", "post_median", "posteriors"):
            if isinstance(obj.get(mk), dict):
                post_med_map = obj[mk]
                break
        if isinstance(prior_ci_map, dict) and isinstance(post_med_map, dict):
            for pname, pval in prior_ci_map.items():
                if pname not in post_med_map:
                    continue
                pval_post = post_med_map[pname]
                med = (
                    _finite_float(
                        _first_not_none(
                            pval_post.get("median"),
                            pval_post.get("post_median"),
                            pval_post.get("p50"),
                        )
                    )
                    if isinstance(pval_post, dict)
                    else _finite_float(pval_post)
                )
                ci = (
                    _extract_interval(
                        _first_not_none(
                            pval.get("ci95"),
                            pval.get("ci_95"),
                            pval.get("prior_95ci"),
                            pval,
                        )
                    )
                    if isinstance(pval, dict)
                    else _extract_interval(pval)
                )
                if ci is not None and med is not None and (med < ci[0] or med > ci[1]):
                    flags.add(str(pname))
                elif isinstance(pval, dict):
                    pm = _finite_float(_first_not_none(pval.get("mean"), pval.get("prior_mean")))
                    ps = _finite_float(_first_not_none(pval.get("sd"), pval.get("prior_sd")))
                    ctr = med
                    if ctr is None and isinstance(pval_post, dict):
                        ctr = _finite_float(
                            _first_not_none(pval_post.get("mean"), pval_post.get("post_mean"))
                        )
                    if pm is not None and ps is not None and ps > 0 and ctr is not None:
                        if abs(ctr - pm) / ps > 2.5:
                            flags.add(str(pname))

        for k, v in obj.items():
            kl = str(k).strip().lower()
            if kl == "pre_calibration" or "synthetic_recovery" in kl:
                continue
            if isinstance(v, dict):
                if kl in _PARAM_CONTAINER_KEYS:
                    for pname, pinfo in v.items():
                        if isinstance(pinfo, dict) and _param_entry_has_tension(pinfo):
                            flags.add(str(pname))
                _walk(v, parents + (kl,))

    _walk(cal, ())

    # Deduplicate bare param names already represented with a hypothesis prefix (e.g. H1.beta vs beta)
    prefixed_tails = {f.split(".", 1)[1] for f in flags if "." in f}
    cleaned = [f for f in flags if not ("." not in f and f in prefixed_tails)]
    return sorted(cleaned)


def _extract_fixed_params_info(cal: dict[str, Any]) -> tuple[int, bool]:
    fixed_names: set[str] = set()
    stage1_declared = False

    def _collect_names(val: Any) -> None:
        if isinstance(val, list):
            for item in val:
                if isinstance(item, str) and item.strip():
                    fixed_names.add(item.strip())
        elif isinstance(val, dict):
            for k, v in val.items():
                if isinstance(v, list):
                    for item in v:
                        if isinstance(item, str) and item.strip():
                            fixed_names.add(item.strip())
                elif isinstance(v, dict) and str(k).strip().lower() in (
                    "summary",
                    "posteriors",
                    "parameters",
                    "fixed_from_stage1",
                    "propagated",
                    "propagation",
                ):
                    _collect_names(v)
                elif isinstance(v, dict) and re.fullmatch(r"H\d+[a-zA-Z0-9_]*", str(k).strip()):
                    _collect_names(v)
                else:
                    ks = str(k).strip()
                    if ks and ks.lower() not in (
                        "ess",
                        "rhat_max",
                        "n_lik_evals",
                        "sampler",
                        "sources",
                        "note",
                        "notes",
                        "years",
                    ):
                        fixed_names.add(ks)

    def _walk(obj: Any) -> None:
        nonlocal stage1_declared
        if not isinstance(obj, dict):
            return
        for k, v in obj.items():
            kl = str(k).strip().lower()
            if kl in ("fixed_parameters", "fixed_params", "fixed_from_stage1", "fixed_not_calibrated"):
                if v:
                    _collect_names(v)
            elif kl in ("stage1_micro", "stage1_micro_calibration"):
                if isinstance(v, dict) and len(v) > 0:
                    stage1_declared = True
                    for subk in ("summary", "posteriors", "fixed_from_stage1", "parameters"):
                        if subk in v:
                            _collect_names(v[subk])
                    for propk in ("propagated", "propagation"):
                        if isinstance(v.get(propk), dict) and isinstance(v[propk].get("parameters"), dict):
                            _collect_names(v[propk]["parameters"])
                    for hk, hv in v.items():
                        hkl = str(hk).strip().lower()
                        if hkl in (
                            "summary",
                            "posteriors",
                            "fixed_from_stage1",
                            "parameters",
                            "propagated",
                            "propagation",
                            "sources",
                            "note",
                            "notes",
                            "sampler",
                            "ess",
                            "rhat_max",
                            "n_lik_evals",
                        ):
                            continue
                        if isinstance(hv, dict):
                            matched_nested = False
                            for subk in ("summary", "posteriors", "fixed_from_stage1", "parameters"):
                                if subk in hv:
                                    _collect_names(hv[subk])
                                    matched_nested = True
                            for propk in ("propagated", "propagation"):
                                if isinstance(hv.get(propk), dict) and isinstance(hv[propk].get("parameters"), dict):
                                    _collect_names(hv[propk]["parameters"])
                                    matched_nested = True
                            if not matched_nested and any(
                                sk in hv for sk in ("mean", "median", "sd", "std", "value", "fixed", "ci_low", "ci_high")
                            ):
                                fixed_names.add(str(hk).strip())
                        elif isinstance(hv, (int, float)) and not isinstance(hv, bool):
                            fixed_names.add(str(hk).strip())
            elif isinstance(v, dict):
                _walk(v)

    _walk(cal)
    count = len(fixed_names)
    if stage1_declared and count == 0:
        count = 1
    return count, stage1_declared


def _extract_rhat_ess(cal: dict[str, Any]) -> tuple[float | None, float | None]:
    primary_rhats: list[float] = []
    fallback_rhats: list[float] = []
    primary_ess: list[float] = []
    fallback_ess: list[float] = []

    _SKIP_SUBSTRS = (
        "target",
        "threshold",
        "limit",
        "required",
        "rule",
        "eligibility",
        "prespecified",
        "gate",
        "criteria",
        "criterion",
        "passed",
        "history",
        "note",
        "retry",
        "restart",
        "first_run",
        "attempt",
        "folds",
        "fold_",
        "fold1",
        "fold2",
        "fold3",
        "_fold",
        "rolling_origin",
        "particle_filter",
        "state_space_likelihood",
        "boxloop",
        "prototype",
        "pre_calibration",
        "synthetic_recovery",
        "stage1_micro",
    )

    def _should_skip_key(kl: str) -> bool:
        if (
            kl in ("met", "ok", "ro1", "ro2", "ro3", "ro4")
            or kl.endswith(("_met", "_ok"))
            or kl.startswith(("met_", "ok_"))
        ):
            return True
        return any(tok in kl for tok in _SKIP_SUBSTRS)

    _PRIMARY_RHAT = {"rhat_max", "max_rhat", "posterior_rhat", "rhat", "max_r_hat", "r_hat_max"}
    _FALLBACK_RHAT = {"max_fold_rhat", "fold_rhat_max"}
    _BY_PARAM_RHAT = {"rhat_by_param", "rhat_per_param"}
    _PRIMARY_ESS = {
        "ess",
        "ess_min",
        "min_ess",
        "posterior_ess",
        "ess_bulk",
        "ess_tail",
        "bulk_ess_min",
        "tail_ess_min",
        "min_bulk_ess",
        "min_tail_ess",
    }
    _FALLBACK_ESS = {"min_fold_ess", "fold_ess"}
    _BY_PARAM_ESS = {"ess_by_param", "ess_per_param"}

    def _collect_shallow(obj: Any, *, collect_rhat: bool = True, collect_ess: bool = True) -> None:
        if not isinstance(obj, dict):
            return
        for k, v in obj.items():
            kl = str(k).strip().lower()
            is_fallback = kl in _FALLBACK_RHAT or kl in _FALLBACK_ESS
            if not is_fallback and _should_skip_key(kl):
                continue
            if collect_rhat:
                if kl in _PRIMARY_RHAT:
                    f = _finite_float(v)
                    if f is not None:
                        primary_rhats.append(f)
                elif kl in _FALLBACK_RHAT:
                    f = _finite_float(v)
                    if f is not None:
                        fallback_rhats.append(f)
                elif kl in _BY_PARAM_RHAT and isinstance(v, dict):
                    for pv in v.values():
                        f = _finite_float(pv)
                        if f is not None:
                            primary_rhats.append(f)
            if collect_ess:
                if kl in _PRIMARY_ESS:
                    f = _finite_float(v)
                    if f is not None:
                        primary_ess.append(f)
                elif kl in _FALLBACK_ESS:
                    if isinstance(v, dict):
                        for pv in v.values():
                            f = _finite_float(pv)
                            if f is not None:
                                fallback_ess.append(f)
                    else:
                        f = _finite_float(v)
                        if f is not None:
                            fallback_ess.append(f)
                elif kl in _BY_PARAM_ESS and isinstance(v, dict):
                    for pv in v.values():
                        f = _finite_float(pv)
                        if f is not None:
                            primary_ess.append(f)

    # 1. Check canonical posterior scopes first (avoids CV folds, retry histories, particle-filter inner audits)
    _SUBSCOPES = (
        "sampler",
        "diagnostics",
        "mcmc",
        "convergence",
        "convergence_metrics",
        "metrics",
        "posterior",
        "posterior_diagnostics",
    )
    _collect_shallow(cal)
    for sk in _SUBSCOPES:
        if isinstance(cal.get(sk), dict):
            _collect_shallow(cal[sk])
    hyps = cal.get("hypotheses")
    if isinstance(hyps, dict):
        for hv in hyps.values():
            if isinstance(hv, dict):
                _collect_shallow(hv)
                for sk in _SUBSCOPES:
                    if isinstance(hv.get(sk), dict):
                        _collect_shallow(hv[sk])

    # 2. Only scan nested dicts for whichever metric(s) are still missing
    need_rhat = not primary_rhats
    need_ess = not primary_ess
    if need_rhat or need_ess:
        def _walk_guarded(obj: Any) -> None:
            if not isinstance(obj, dict):
                return
            _collect_shallow(obj, collect_rhat=need_rhat, collect_ess=need_ess)
            for k, v in obj.items():
                kl = str(k).strip().lower()
                if _should_skip_key(kl):
                    continue
                if isinstance(v, dict):
                    _walk_guarded(v)

        _walk_guarded(cal)

    rhat_max = max(primary_rhats) if primary_rhats else (max(fallback_rhats) if fallback_rhats else None)
    ess_min = min(primary_ess) if primary_ess else (min(fallback_ess) if fallback_ess else None)
    return rhat_max, ess_min


def extract_parameter_health(
    out_dir: Path | str,
    app_dir: Path | str | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Inspect `output/calibration.json` and `model/engine.py` for compact physics & parameter health."""
    out_p = Path(out_dir)
    app_p = Path(app_dir) if app_dir is not None else out_p.parent
    errors: list[str] = []

    cal, err = _load_json(out_p / "calibration.json")
    if err:
        errors.append(err)

    post_diag, pd_err = _load_json(out_p / "posterior_diagnostics.json")
    if pd_err:
        errors.append(pd_err)

    engine_path: Path | None = None
    for cand in (
        app_p / "model" / "engine.py",
        out_p.parent / "model" / "engine.py",
        out_p / "model" / "engine.py",
        app_p / "engine.py",
    ):
        if cand.is_file():
            engine_path = cand
            break

    engine_has_burnin: bool | None = None
    if engine_path is not None:
        try:
            eng_txt = engine_path.read_text(encoding="utf-8", errors="ignore")
            engine_has_burnin = bool(_ENGINE_BURNIN_RE.search(eng_txt))
        except Exception as exc:
            errors.append(f"{engine_path.name}: {exc}")

    if cal is None and post_diag is None:
        return (
            {
                "calibration_exists": False,
                "posterior_diagnostics_exists": False,
                "engine_exists": engine_path is not None,
                "has_burnin_check": False,
                "burnin_check_status": None,
                "engine_has_burnin_or_equilibrium": engine_has_burnin,
                "prior_posterior_tension_flags": [],
                "fixed_params_declared": 0,
                "stage1_micro_declared": False,
                "rhat_max": None,
                "ess_min": None,
                "convergence_source_mismatch": False,
            },
            errors,
        )

    fixed_count, stage1_declared = _extract_fixed_params_info(cal) if cal is not None else (0, False)
    cal_rhat, cal_ess = _extract_rhat_ess(cal) if cal is not None else (None, None)
    pd_rhat, pd_ess = _extract_rhat_ess(post_diag) if post_diag is not None else (None, None)
    has_burnin, burnin_status = _inspect_burnin_metadata(cal) if cal is not None else (False, None)

    rhat_candidates = [v for v in (cal_rhat, pd_rhat) if v is not None]
    ess_candidates = [v for v in (cal_ess, pd_ess) if v is not None]
    rhat_max = max(rhat_candidates) if rhat_candidates else None
    ess_min = min(ess_candidates) if ess_candidates else None

    convergence_source_mismatch = False
    if cal_rhat is not None and pd_rhat is not None:
        if pd_rhat > 1.10 and (cal_rhat <= 1.10 or pd_rhat > cal_rhat + 0.05):
            convergence_source_mismatch = True
    if cal_ess is not None and pd_ess is not None:
        if pd_ess < 500 and (cal_ess >= 500 or (cal_ess > 0 and pd_ess < 0.80 * cal_ess)):
            convergence_source_mismatch = True
    if convergence_source_mismatch:
        errors.append(
            f"convergence_source_mismatch: calibration.json (rhat={cal_rhat}, ess={cal_ess}) "
            f"masks worse posterior_diagnostics.json (rhat={pd_rhat}, ess={pd_ess})"
        )

    return (
        {
            "calibration_exists": cal is not None,
            "posterior_diagnostics_exists": post_diag is not None,
            "engine_exists": engine_path is not None,
            "has_burnin_check": has_burnin,
            "burnin_check_status": burnin_status,
            "engine_has_burnin_or_equilibrium": engine_has_burnin,
            "prior_posterior_tension_flags": _extract_tension_flags(cal) if cal is not None else [],
            "fixed_params_declared": fixed_count,
            "stage1_micro_declared": stage1_declared,
            "rhat_max": rhat_max,
            "ess_min": ess_min,
            "calibration_rhat_max": cal_rhat,
            "calibration_ess_min": cal_ess,
            "posterior_diagnostics_rhat_max": pd_rhat,
            "posterior_diagnostics_ess_min": pd_ess,
            "convergence_source_mismatch": convergence_source_mismatch,
        },
        errors,
    )


def _parse_float(val: Any) -> tuple[float | None, bool]:
    """Return `(value, is_malformed)`. Empty strings return `(None, False)`."""
    if val is None:
        return None, False
    s = str(val).strip()
    if s == "":
        return None, False
    try:
        return float(s), False
    except (TypeError, ValueError):
        return None, True


def _load_json(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    if not path.exists():
        return None, None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return None, f"{path.name}: expected JSON object"
        return data, None
    except Exception as exc:
        return None, f"{path.name}: {exc}"


def audit_scenarios_csv(csv_path: Path) -> dict[str, Any]:
    """Check numeric integrity of a scenarios.csv file (empty, malformed, NaN, Inf, CrI order)."""
    if not csv_path.exists():
        return {"exists": False, "clean": False, "reason": "missing_file"}

    n_rows = 0
    n_nan = 0
    n_inf = 0
    n_malformed = 0
    n_bad_cri = 0
    n_point_outside_cri = 0
    n_numeric_checked = 0
    metrics: set[str] = set()

    with csv_path.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        cols = reader.fieldnames or []
        pt_col = next((c for c in ("point", "median", "p50", "mean", "value", "estimate") if c in cols), None)
        lo_col = next((c for c in ("ci_low", "p025", "lo", "low", "q025", "lower_95") if c in cols), None)
        hi_col = next((c for c in ("ci_high", "p975", "hi", "high", "q975", "upper_95") if c in cols), None)
        checked_cols = [c for c in (pt_col, lo_col, hi_col) if c is not None]

        for row in reader:
            n_rows += 1
            if "metric" in row and row["metric"]:
                metrics.add(row["metric"])
            vals: dict[str, float | None] = {}
            for col in checked_cols:
                v, malformed = _parse_float(row.get(col))
                if malformed:
                    n_malformed += 1
                    vals[col] = None
                    continue
                if v is not None:
                    n_numeric_checked += 1
                    if math.isnan(v):
                        n_nan += 1
                    elif math.isinf(v):
                        n_inf += 1
                vals[col] = v

            if lo_col and hi_col:
                lo = vals.get(lo_col)
                hi = vals.get(hi_col)
                pt = vals.get(pt_col) if pt_col else None
                if lo is not None and hi is not None and math.isfinite(lo) and math.isfinite(hi):
                    tol = max(1e-12, 1e-9 * max(abs(lo), abs(hi)))
                    if lo > hi + tol:
                        n_bad_cri += 1
                    if pt is not None and math.isfinite(pt):
                        pt_tol = max(1e-12, 1e-6 * max(abs(lo), abs(hi), abs(pt)))
                        if pt < lo - pt_tol or pt > hi + pt_tol:
                            n_point_outside_cri += 1

    has_schema = len(checked_cols) > 0
    clean = (
        has_schema
        and n_rows > 0
        and n_numeric_checked > 0
        and n_nan == 0
        and n_inf == 0
        and n_malformed == 0
        and n_bad_cri == 0
    )
    return {
        "exists": True,
        "rows": n_rows,
        "matched_columns": {"point": pt_col, "ci_low": lo_col, "ci_high": hi_col},
        "numeric_checked": n_numeric_checked,
        "n_metrics": len(metrics),
        "nan_count": n_nan,
        "inf_count": n_inf,
        "malformed_count": n_malformed,
        "bad_cri_order": n_bad_cri,
        "point_outside_cri": n_point_outside_cri,
        "clean": clean,
    }


def _parse_open_pivotal_cell(raw_val: str) -> list[str] | None:
    s = raw_val.strip()
    if not s or s.lower() in ("none", "[]", "n/a", "-"):
        return []
    if s.startswith("["):
        try:
            parsed = json.loads(s)
            if isinstance(parsed, list):
                return [str(x) for x in parsed]
        except Exception:
            pass
    # Handle Wave-1 comma-separated IDs (e.g. "math:1, signoff:2")
    parts = [p.strip().strip("'\"") for p in s.split(",") if p.strip()]
    return parts if parts else None


def _parse_governance_appendix(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"exists": False}
    text = path.read_text(encoding="utf-8")
    out: dict[str, Any] = {"exists": True, "open_pivotal_count": None}

    m_adm = re.search(r"`study_admission`\s*\|\s*([a-zA-Z0-9_\-]+)", text)
    if m_adm:
        out["study_admission"] = m_adm.group(1)

    m_tiers = re.search(r"`tier_counts`\s*\|\s*(\{[^|\n]+\})", text)
    if m_tiers:
        try:
            out["tier_counts"] = json.loads(m_tiers.group(1).strip())
        except Exception:
            out["tier_counts_parse_error"] = m_tiers.group(1).strip()

    m_open = re.search(r"`open_pivotal_fixable`\s*\|\s*([^|\n]+)", text)
    if m_open:
        parsed_open = _parse_open_pivotal_cell(m_open.group(1))
        if parsed_open is not None:
            out["open_pivotal_fixable"] = parsed_open
            out["open_pivotal_count"] = len(parsed_open)

    for key in ("posterior_ess", "posterior_rhat", "holdout_wape"):
        m = re.search(rf'"{key}":\s*({_FLOAT_RE})', text)
        if m:
            try:
                out[key] = float(m.group(1))
            except ValueError:
                pass
    return out


def audit_study_dir(study_dir: Path | str, study_id: str | None = None) -> dict[str, Any]:
    """Audit a single study directory (accepts job root or output/ dir)."""
    root = Path(study_dir)
    if (
        (root / "scenarios.csv").exists()
        or (root / "answer.json").exists()
        or (root / "calibration.json").exists()
    ):
        out_dir = root
        app_dir = root.parent
    elif (root / "out" / "app" / "output").exists():
        out_dir = root / "out" / "app" / "output"
        app_dir = root / "out" / "app"
    elif (root / "output").exists():
        out_dir = root / "output"
        app_dir = root
    else:
        return {"study_id": study_id or root.name, "exists": False, "path": str(root)}

    errors: list[str] = []
    meta, e1 = _load_json(app_dir / "v3_run_meta.json")
    if meta is None and e1 is None:
        meta, e1 = _load_json(out_dir / "v3_run_meta.json")
    if e1:
        errors.append(e1)
    meta = meta or {}

    seal, e2 = _load_json(out_dir / "holdout_seal_audit.json")
    if e2:
        errors.append(e2)
    seal = seal or {}

    gov = _parse_governance_appendix(out_dir / "governance_appendix.md")
    scen = audit_scenarios_csv(out_dir / "scenarios.csv")
    param_health, e_ph = extract_parameter_health(out_dir, app_dir=app_dir)
    errors.extend(e_ph)

    # Graceful fallbacks when governance_appendix.md is absent (e.g., Stage 5 skipped)
    verify_rep, _ = _load_json(app_dir / "v3_verify_report.json")
    if verify_rep is None:
        verify_rep, _ = _load_json(out_dir / "v3_verify_report.json")
    verify_rep = verify_rep or {}
    verify_metrics = verify_rep.get("metrics") if isinstance(verify_rep.get("metrics"), dict) else {}

    holdout_wape = gov.get("holdout_wape")
    if holdout_wape is None:
        holdout_wape = _finite_float(verify_metrics.get("holdout_wape"))

    def _is_pivotal_impact(raw: Any) -> bool:
        imp = str(raw or "").strip().lower()
        return (
            "pivotal" in imp
            and "non_pivotal" not in imp
            and "non-pivotal" not in imp
            and "not pivotal" not in imp
        )

    open_pivotal_count = gov.get("open_pivotal_count")
    if open_pivotal_count is None:
        crit_json, _ = _load_json(app_dir / "cross_model_critique.json")
        if isinstance(crit_json, dict) and isinstance(crit_json.get("critical_issues"), list):
            open_pivotal_count = sum(
                1
                for issue in crit_json["critical_issues"]
                if isinstance(issue, dict) and _is_pivotal_impact(issue.get("decision_impact"))
            )

    tier_counts = gov.get("tier_counts")
    if tier_counts is None:
        ans_json, _ = _load_json(out_dir / "answer.json")
        if isinstance(ans_json, dict):
            tc: dict[str, int] = {}
            if isinstance(ans_json.get("claim_tiers"), dict):
                for tv in ans_json["claim_tiers"].values():
                    k_t = str(tv).strip()
                    if k_t:
                        tc[k_t] = tc.get(k_t, 0) + 1
            elif isinstance(ans_json.get("claims"), dict):
                for cv in ans_json["claims"].values():
                    if isinstance(cv, dict) and cv.get("tier"):
                        k_t = str(cv["tier"]).strip()
                        if k_t:
                            tc[k_t] = tc.get(k_t, 0) + 1
            if tc:
                tier_counts = tc

    gov_ess = gov.get("posterior_ess")
    ph_ess = param_health.get("ess_min") if isinstance(param_health, dict) else None
    ess_vals = [v for v in (gov_ess, ph_ess) if v is not None]
    posterior_ess = min(ess_vals) if ess_vals else None

    gov_rhat = gov.get("posterior_rhat")
    ph_rhat = param_health.get("rhat_max") if isinstance(param_health, dict) else None
    rhat_vals = [v for v in (gov_rhat, ph_rhat) if v is not None]
    posterior_rhat = max(rhat_vals) if rhat_vals else None

    study_admission = gov.get("study_admission")
    if study_admission is None:
        hard_codes = verify_rep.get("hard_codes") if isinstance(verify_rep.get("hard_codes"), list) else []
        has_open_piv = open_pivotal_count is not None and open_pivotal_count > 0
        convergence_failed = (
            (posterior_rhat is not None and posterior_rhat > 1.20)
            or (posterior_ess is not None and posterior_ess < 500)
        )
        if meta.get("verify_ok") is False:
            if (
                hard_codes == ["HOLDOUT_LOOKS_MISMATCH"]
                and seal.get("frozen_integrity_ok") is True
                and not has_open_piv
                and not convergence_failed
            ):
                study_admission = "admit_scoped"
            else:
                study_admission = "exploratory_withheld"
        elif meta.get("verify_ok") is True:
            study_admission = "pivotal_blocked" if (has_open_piv or convergence_failed) else "admit_scoped"

    cost = meta.get("total_cost_usd")
    if cost is None:
        cost = meta.get("cost_usd")

    admission_probe = dict(gov)
    if study_admission is not None:
        admission_probe["study_admission"] = study_admission

    skipped_checks: list[dict[str, str]] = []
    if not meta:
        skipped_checks.append({"check": "run_metadata", "reason": "v3_run_meta.json missing or unreadable"})
    if not seal:
        skipped_checks.append({"check": "holdout_seal", "reason": "holdout_seal_audit.json missing or unreadable"})
    if holdout_wape is None:
        skipped_checks.append({"check": "holdout_wape", "reason": "holdout_wape not present in governance or verify report"})
    if not scen.get("exists"):
        skipped_checks.append({"check": "scenarios_csv_integrity", "reason": "scenarios.csv missing"})
    if not param_health.get("calibration_exists"):
        skipped_checks.append({"check": "calibration_convergence", "reason": "calibration.json missing or unreadable"})
    elif posterior_rhat is None or posterior_ess is None:
        skipped_checks.append({"check": "mcmc_rhat_ess", "reason": "rhat/ess diagnostics not present in calibration or governance"})
    if not param_health.get("engine_exists"):
        skipped_checks.append({"check": "engine_burnin_scan", "reason": "model/engine.py not found"})

    return {
        "study_id": study_id or root.name,
        "exists": True,
        "output_dir": str(out_dir),
        "verify_ok": meta.get("verify_ok"),
        "cost_usd": cost,
        "study_admission": study_admission,
        "quarantined": is_study_quarantined(admission_probe),
        "tier_counts": tier_counts,
        "open_pivotal_count": open_pivotal_count,
        "posterior_ess": posterior_ess,
        "posterior_rhat": posterior_rhat,
        "holdout_wape": holdout_wape,
        "holdout_looks": seal.get("holdout_looks"),
        "seal_status": seal.get("seal_status"),
        "scenarios": scen,
        "parameter_health": param_health,
        "skipped_checks": skipped_checks,
        "errors": errors,
    }


audit_study = audit_study_dir


def audit_studies_registry(studies_yaml: Path | str) -> dict[str, dict[str, Any]]:
    """Audit every study listed in a project-local studies.yaml file."""
    path = Path(studies_yaml)
    if not path.is_file():
        raise FileNotFoundError(f"Studies registry does not exist: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    items = raw if isinstance(raw, list) else raw.get("studies", [])
    if not isinstance(items, list):
        raise ValueError(f"{path}: expected list of studies")

    results: dict[str, dict[str, Any]] = {}
    for item in items:
        if not isinstance(item, dict) or not item.get("study_id") or not item.get("path"):
            raise ValueError(f"{path}: each study entry requires 'study_id' and 'path'")
        sid = str(item["study_id"]).strip()
        if sid in results:
            raise ValueError(f"{path}: duplicate study_id '{sid}'")
        study_path = Path(str(item["path"]))
        if not study_path.is_absolute():
            study_path = (path.parent / study_path).resolve()
        results[sid] = audit_study_dir(study_path, study_id=sid)
        results[sid]["wave"] = item.get("wave")
        results[sid]["status"] = item.get("status", "active")
    return results


_INV_WORD_SCALE = {"thousand": "K", "million": "M", "billion": "B", "bn": "B", "trillion": "T"}
_INV_CURRENCY_RE = re.compile(
    r"(?<![A-Za-z0-9_.])"
    r"(?:(?P<sign1>(?<![0-9])[-−])?\s*(?:\$\s*|\bUSD\s+)(?P<sign2>[-−])?)"
    r"(?P<num>[0-9][0-9,]*(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)"
    r"(?:(?:\s*(?P<suf>[kKmMbBtT])(?![A-Za-z]))|(?:\s+(?P<word>thousand|million|billion|bn|trillion)\b))?",
    re.IGNORECASE,
)
_INV_PERCENT_RANGE_RE = re.compile(
    r"(?<![A-Za-z0-9_.])(?P<sign1>(?<![0-9])[-−])?(?P<lo>[0-9][0-9,]*(?:\.[0-9]+)?)\s*[–—-]\s*"
    r"(?P<sign2>[-−])?(?P<hi>[0-9][0-9,]*(?:\.[0-9]+)?)\s*%"
)
_INV_PERCENT_RE = re.compile(
    r"(?<![A-Za-z0-9_.])(?P<sign>(?<![0-9])[-−])?(?P<num>[0-9][0-9,]*(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)\s*%"
)
_INV_MULT_RE = re.compile(
    r"(?<![A-Za-z0-9_.])(?P<sign>(?<![0-9])[-−])?(?P<num>[0-9][0-9,]*(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)\s*[x×](?![A-Za-z0-9_])"
)
_INV_NUM_CITE_RE = re.compile(r"\[(\d+(?:\s*(?:,|–|—|-)\s*\d+)*)\]")
_INV_STUDY_CITE_RE = re.compile(r"\[(S\d+(?:\s*(?:,|–|—|-)\s*S?\d+)*)\]")
_INV_LINK_DEF_RE = re.compile(r"^\s*\[\d+\]\s*:")
_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")


def _is_fence_toggle(line: str, active_fence: str | None) -> tuple[bool, str | None]:
    """Track Markdown fenced code blocks (``` or ~~~) cleanly."""
    m = _FENCE_RE.match(line)
    if not m:
        return False, active_fence
    tok = m.group(1)
    if active_fence is None:
        return True, tok[0]
    if tok[0] == active_fence:
        return True, None
    return False, active_fence


def parse_single_markdown_image(line: str) -> tuple[str, str] | None:
    """Parse a standalone Markdown image line `![caption](path)` with balanced brackets.

    Allows nested brackets inside the caption (e.g., `![Figure 8. Note `[S20]` and [1].](fig.png)`),
    while rejecting multiple images on a single line (`![A](a.png) ![B](b.png)`) so neither image
    is ever silently dropped.
    """
    s = line.strip()
    if not s.startswith("!["):
        return None
    n = len(s)
    pos = 2
    depth = 1
    in_code = False
    while pos < n:
        ch = s[pos]
        if ch == "`":
            in_code = not in_code
            pos += 1
            continue
        if not in_code:
            if ch == "\\" and pos + 1 < n:
                pos += 2
                continue
            if ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
                if depth == 0:
                    break
        pos += 1
    if depth != 0 or pos + 1 >= n or s[pos + 1] != "(":
        return None
    cap = s[2:pos].strip()
    url_start = pos + 2
    close_paren = s.find(")", url_start)
    if close_paren == -1:
        return None
    if s[close_paren + 1 :].strip():
        # Trailing content (e.g., a second image on the same line) is not a single standalone image
        return None
    rel = s[url_start:close_paren].strip()
    if not rel or any(ws in rel for ws in (" ", "\t", "\n")):
        return None
    return cap, rel


def _extract_invariance_tokens(md_text: str) -> tuple[set[str], set[str]]:
    """Extract normalized salient numeric tokens (currency, %, multipliers) and citation brackets."""
    numbers: set[str] = set()
    citations: set[str] = set()
    active_fence: str | None = None

    for raw_ln in (md_text or "").splitlines():
        toggled, active_fence = _is_fence_toggle(raw_ln, active_fence)
        if toggled or active_fence is not None:
            continue

        for m in _INV_CURRENCY_RE.finditer(raw_ln):
            sign = "-" if (m.group("sign1") or m.group("sign2")) else ""
            val = m.group("num").replace(",", "").lower()
            suf = (m.group("suf") or "").upper()
            if not suf and m.group("word"):
                suf = _INV_WORD_SCALE.get(m.group("word").lower(), "")
            numbers.add(f"{sign}${val}{suf}")

        for m in _INV_PERCENT_RANGE_RE.finditer(raw_ln):
            s1 = "-" if m.group("sign1") else ""
            s2 = "-" if m.group("sign2") else ""
            numbers.add(f"{s1}{m.group('lo').replace(',', '')}%")
            numbers.add(f"{s2}{m.group('hi').replace(',', '')}%")

        for m in _INV_PERCENT_RE.finditer(raw_ln):
            sign = "-" if m.group("sign") else ""
            val = m.group("num").replace(",", "").lower()
            numbers.add(f"{sign}{val}%")

        for m in _INV_MULT_RE.finditer(raw_ln):
            sign = "-" if m.group("sign") else ""
            val = m.group("num").replace(",", "").lower()
            numbers.add(f"{sign}{val}x")

        if _INV_LINK_DEF_RE.match(raw_ln):
            continue

        for m in _INV_NUM_CITE_RE.finditer(raw_ln):
            for chunk in m.group(1).split(","):
                chunk = chunk.strip()
                if not chunk:
                    continue
                m_rng = re.fullmatch(r"(\d+)\s*[–—-]\s*(\d+)", chunk)
                if m_rng:
                    lo, hi = int(m_rng.group(1)), int(m_rng.group(2))
                    if 1 <= lo <= hi and lo < 1900 and hi < 1900 and (hi - lo) <= 50:
                        for n in range(lo, hi + 1):
                            citations.add(f"[{n}]")
                elif chunk.isdigit():
                    n = int(chunk)
                    if 1 <= n < 1900:
                        citations.add(f"[{n}]")

        for m in _INV_STUDY_CITE_RE.finditer(raw_ln):
            for chunk in m.group(1).split(","):
                chunk = chunk.strip()
                if not chunk:
                    continue
                m_rng = re.fullmatch(r"S?(\d+)\s*[–—-]\s*S?(\d+)", chunk)
                if m_rng:
                    lo, hi = int(m_rng.group(1)), int(m_rng.group(2))
                    if 1 <= lo <= hi and (hi - lo) <= 50:
                        for n in range(lo, hi + 1):
                            citations.add(f"[S{n}]")
                else:
                    m_single = re.fullmatch(r"S?(\d+)", chunk)
                    if m_single:
                        citations.add(f"[S{int(m_single.group(1))}]")

    return numbers, citations


def check_numeric_invariance(
    before_md: str,
    after_md: str,
    *,
    allow_additions: bool = False,
) -> dict[str, Any]:
    """Verify a prose polish pass neither dropped nor hallucinated salient numbers or citations.

    Covers currency literals (with K/M/B/T and word scales), percentages (including ranges and
    signs), multipliers (`2.4x`), and numeric/study citation brackets (`[1]`, `[S1]`). Plain
    unqualified counts (`n=450`, `p<0.05`) and set-multiplicity duplicates are outside this
    lightweight guard. When `allow_additions=True`, `ok` checks strictly that no verified
    numbers or citations were dropped while still surfacing `added_numbers` / `added_citations`
    for targeted skeptic review.
    """
    before_nums, before_cites = _extract_invariance_tokens(before_md)
    after_nums, after_cites = _extract_invariance_tokens(after_md)

    missing_numbers = sorted(before_nums - after_nums)
    added_numbers = sorted(after_nums - before_nums)
    missing_citations = sorted(before_cites - after_cites)
    added_citations = sorted(after_cites - before_cites)

    ok = (
        not (missing_numbers or missing_citations)
        if allow_additions
        else not (missing_numbers or added_numbers or missing_citations or added_citations)
    )
    return {
        "ok": ok,
        "missing_numbers": missing_numbers,
        "added_numbers": added_numbers,
        "missing_citations": missing_citations,
        "added_citations": added_citations,
    }


def audit_document_structure(
    md_text: str,
    *,
    base_dir: Path | str | None = None,
    allowed_files: set[Path] | None = None,
) -> list[dict[str, Any]]:
    """Deterministic structural hygiene check for compiled Markdown briefs.

    Catches recurring restructuring bugs automatically (ignoring fenced code blocks):
      1. Duplicate global `H1`/`H2` headings or duplicate `H3`/`H4` subheadings within a section.
      2. Non-sequential or duplicated `Figure N` captions (`1..K`).
      3. Malformed `![...` image lines, multi-image lines, unsafe/escaping paths, or missing files.
      4. Dangling `Chapter N`, `Appendix X`, or `Table N.M` references lacking a matching heading/label.
    """
    warnings: list[dict[str, Any]] = []
    lines = md_text.splitlines()
    base = Path(base_dir).resolve() if base_dir is not None else None
    allowed_resolved = {Path(p).resolve() for p in allowed_files} if allowed_files is not None else None

    seen_top_headings: dict[str, int] = {}
    seen_scoped_headings: dict[tuple[str, int, str], int] = {}
    current_h2 = ""
    current_h3 = ""
    declared_chapters: set[int] = set()
    declared_appendices: set[str] = set()
    declared_tables: set[str] = set()
    fig_nums: list[tuple[int, int, int | None]] = []
    prose_lines: list[tuple[int, str]] = []

    active_fence: str | None = None
    for lineno, raw in enumerate(lines, start=1):
        toggled, active_fence = _is_fence_toggle(raw, active_fence)
        if toggled or active_fence is not None:
            continue
        prose_lines.append((lineno, raw))

        s = raw.strip()
        m_h = re.match(r"^(#{1,4})\s+(.+)$", s)
        if m_h:
            level = len(m_h.group(1))
            title = m_h.group(2).strip()
            norm_key = re.sub(r"\s+", " ", title).lower()
            if level <= 2:
                if norm_key in seen_top_headings:
                    warnings.append(
                        {
                            "kind": "duplicate_heading",
                            "line": lineno,
                            "message": f"Duplicate heading '{title}' (first seen on line {seen_top_headings[norm_key]}).",
                        }
                    )
                else:
                    seen_top_headings[norm_key] = lineno
                if level == 2:
                    current_h2 = norm_key
                    current_h3 = ""
                else:
                    current_h2 = ""
                    current_h3 = ""
            else:
                scope = current_h2 if level == 3 else f"{current_h2} > {current_h3}"
                scoped_key = (scope, level, norm_key)
                if scoped_key in seen_scoped_headings:
                    warnings.append(
                        {
                            "kind": "duplicate_heading",
                            "line": lineno,
                            "message": (
                                f"Duplicate subheading '{title}' within the same section "
                                f"(first seen on line {seen_scoped_headings[scoped_key]})."
                            ),
                        }
                    )
                else:
                    seen_scoped_headings[scoped_key] = lineno
                if level == 3:
                    current_h3 = norm_key

            m_ch = re.match(r"^Chapter\s+(\d+)\b", title, re.IGNORECASE)
            if m_ch:
                declared_chapters.add(int(m_ch.group(1)))
            m_app = re.match(r"^Appendix\s+([A-Z])\b", title)
            if m_app:
                declared_appendices.add(m_app.group(1))

        # Explicit table labels/captions (e.g. `**Table 1.1.**` or `### Table 2.1`)
        m_tbl_decl = re.match(r"^(?:#{1,4}\s+|\*{1,2})Table\s+(\d+\.\d+)\b", s)
        if m_tbl_decl:
            declared_tables.add(m_tbl_decl.group(1))

        if s.startswith("!["):
            parsed_img = parse_single_markdown_image(s)
            if parsed_img is None:
                warnings.append(
                    {
                        "kind": "malformed_image",
                        "line": lineno,
                        "message": f"Malformed or multi-image Markdown line {lineno}: {s[:80]}",
                    }
                )
            else:
                cap, rel = parsed_img
                m_fnum = re.match(r"^Figure\s+(\d+)(?:\.(\d+))?\b", cap, re.IGNORECASE)
                if m_fnum:
                    maj = int(m_fnum.group(1))
                    mino = int(m_fnum.group(2)) if m_fnum.group(2) is not None else None
                    fig_nums.append((lineno, maj, mino))
                if base is not None:
                    if "\x00" in rel or Path(rel).is_absolute():
                        warnings.append(
                            {
                                "kind": "unsafe_image_path",
                                "line": lineno,
                                "message": f"Unsafe figure path '{rel}' on line {lineno}.",
                            }
                        )
                    else:
                        try:
                            img_p = (base / rel).resolve()
                        except (OSError, ValueError):
                            warnings.append(
                                {
                                    "kind": "unsafe_image_path",
                                    "line": lineno,
                                    "message": f"Invalid figure path '{rel}' on line {lineno}.",
                                }
                            )
                        else:
                            if base not in img_p.parents and img_p != base:
                                warnings.append(
                                    {
                                        "kind": "unsafe_image_path",
                                        "line": lineno,
                                        "message": f"Referenced figure escapes base directory: '{rel}' (line {lineno}).",
                                    }
                                )
                            elif not img_p.is_file():
                                warnings.append(
                                    {
                                        "kind": "missing_image_file",
                                        "line": lineno,
                                        "message": f"Referenced figure file not found: '{rel}' (line {lineno}).",
                                    }
                                )
                            elif allowed_resolved is not None and img_p not in allowed_resolved:
                                warnings.append(
                                    {
                                        "kind": "untracked_image_file",
                                        "line": lineno,
                                        "message": (
                                            f"Referenced figure '{rel}' exists on disk but is not in the "
                                            f"active release manifest (line {lineno})."
                                        ),
                                    }
                                )

    # Check sequential Figure numbering (global 1..K, or chapter-scoped X.1..X.K when minor numbers are used)
    if fig_nums:
        has_minor = any(mino is not None for _, _, mino in fig_nums)
        if not has_minor:
            expected = list(range(1, len(fig_nums) + 1))
            actual = [maj for _, maj, _ in fig_nums]
            if actual != expected:
                warnings.append(
                    {
                        "kind": "nonsequential_figures",
                        "line": fig_nums[0][0],
                        "message": f"Figure numbering is {actual}, expected sequential {expected}.",
                    }
                )
        else:
            by_chapter: dict[int, list[tuple[int, int]]] = {}
            for ln_no, maj, mino in fig_nums:
                if mino is None:
                    warnings.append(
                        {
                            "kind": "nonsequential_figures",
                            "line": ln_no,
                            "message": f"Mixed global 'Figure {maj}' and chapter-scoped 'Figure X.Y' numbering.",
                        }
                    )
                else:
                    by_chapter.setdefault(maj, []).append((ln_no, mino))
            for maj, items in by_chapter.items():
                exp_min = list(range(1, len(items) + 1))
                act_min = [m for _, m in items]
                if act_min != exp_min:
                    warnings.append(
                        {
                            "kind": "nonsequential_figures",
                            "line": items[0][0],
                            "message": f"Chapter {maj} figure numbering is {act_min}, expected sequential {exp_min}.",
                        }
                    )

    # Cross-reference checks across non-fenced prose lines only
    if declared_chapters:
        for lineno, raw in prose_lines:
            for m in re.finditer(r"\bChapter\s+(\d+)\b", raw):
                cnum = int(m.group(1))
                if cnum not in declared_chapters:
                    warnings.append(
                        {
                            "kind": "dangling_chapter_ref",
                            "line": lineno,
                            "message": f"Reference to 'Chapter {cnum}' on line {lineno}, but declared chapters are {sorted(declared_chapters)}.",
                        }
                    )

    if declared_appendices:
        for lineno, raw in prose_lines:
            for m in re.finditer(r"\bAppendix\s+([A-Z])\b", raw):
                altr = m.group(1)
                if altr not in declared_appendices:
                    warnings.append(
                        {
                            "kind": "dangling_appendix_ref",
                            "line": lineno,
                            "message": f"Reference to 'Appendix {altr}' on line {lineno}, but declared appendices are {sorted(declared_appendices)}.",
                        }
                    )

    # Check referenced `Table X.Y` have matching declared captions (strip ONLY the leading declaration prefix)
    referenced_tables: dict[str, int] = {}
    for lineno, raw in prose_lines:
        scan_text = raw
        m_decl = re.match(r"^\s*(?:#{1,4}\s+|\*{1,2})Table\s+(\d+\.\d+)\b", raw)
        if m_decl:
            scan_text = raw[m_decl.end() :]
        for m in re.finditer(r"\bTable\s+(\d+\.\d+)\b", scan_text):
            tid = m.group(1)
            referenced_tables.setdefault(tid, lineno)
    for tid, lineno in sorted(referenced_tables.items()):
        if tid not in declared_tables:
            warnings.append(
                {
                    "kind": "missing_table_caption",
                    "line": lineno,
                    "message": f"Prose references 'Table {tid}' (line {lineno}) without a matching bold/heading caption '**Table {tid}. ...**'.",
                }
            )

    return warnings
