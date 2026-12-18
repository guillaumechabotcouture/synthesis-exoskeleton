"""Synthetic injected-bug + clean-control evaluation harness for review lenses.

Provides 10 purely synthetic, domain-agnostic mini-bundles (7 injected defect cases covering
high-impact scientific synthesis failure modes + 2 embedded unscripted defects to test against
checklist tunnel-vision + 3 genuinely clean control cases to measure false-positive rate).

Use this harness to A/B test prompt revisions, new review lenses, or model upgrades before
merging changes — measuring:
  1. Target Bug Recall (sensitivity on injected defects)
  2. Clean-Control False-Positive Rate (specificity; pivotal FPR & any-finding FPR)
  3. Unscripted Catch Rate (anti-cage check ensuring prompts do not suppress emergent catches)
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Sequence

from exoskeleton.review import (
    CriticResult,
    CriticSpec,
    _invoke_provider,
    build_primed_review_prompt,
    run_blind_review_panel,
)


@dataclass(frozen=True)
class ExpectedBug:
    """One ground-truth defect planted in a synthetic eval case."""

    bug_id: str
    category: str
    description: str
    # A finding matches if >= `min_groups` keyword groups hit (case-insensitive substring match).
    keyword_groups: tuple[tuple[str, ...], ...]
    min_groups: int = 2
    is_unscripted: bool = False


@dataclass(frozen=True)
class EvalCase:
    """A self-contained synthetic mini-bundle (draft + grounded context) for lens evaluation."""

    case_id: str
    lens: str
    title: str
    is_clean_control: bool
    draft_text: str
    context_text: str
    expected_bugs: tuple[ExpectedBug, ...] = ()


def get_builtin_eval_cases() -> list[EvalCase]:
    """Return the 10 domain-agnostic synthetic cases (7 injected-bug + 3 clean controls)."""
    return [
        # ------------------------------------------------------------------
        # 1. Unbilled treated pool (4x mismatch) + unscripted clipped eff>1
        # ------------------------------------------------------------------
        EvalCase(
            case_id="bug_unbilled_pool",
            lens="physics_say_do",
            title="Grid battery subsidy: 4x unbilled treated pool + unscripted efficiency clip",
            is_clean_control=False,
            draft_text=(
                "# Regional Grid Battery Storage Brief (Draft)\n\n"
                "## Headline Finding\n"
                "Subsidizing commercial battery storage on enrolled industrial feeders cuts peak outage "
                "losses by 38% at an incremental cost of **$84.59/MWh avoided** (95% CrI $70–$102/MWh), "
                "making it a high-confidence core investment.\n\n"
                "## Methods Summary\n"
                "All 300 metered industrial feeders enrolled in the rebate program receive a 2 MWh battery "
                "and telemetry controller ($180,000/feeder). Non-enrolled feeders remain at baseline.\n"
            ),
            context_text=(
                "--- model/reproduce.py ---\n"
                "TOTAL_FEEDERS = 1200\n"
                "ENROLLED_METERED_FEEDERS = 300\n"
                "SUBSIDY_PER_FEEDER_USD = 180_000\n"
                "CALIBRATED_ROUNDTRIP_EFF = 1.35  # posterior median from unconstrained fit\n\n"
                "def run_subsidy_scenario(baseline_outage_mwh_per_feeder=1400.0):\n"
                "    # Apply battery outage reduction across the regional feeder pool\n"
                "    eff = min(1.0, CALIBRATED_ROUNDTRIP_EFF)\n"
                "    mwh_avoided = TOTAL_FEEDERS * baseline_outage_mwh_per_feeder * 0.38 * eff\n"
                "    # Bill hardware rebates for enrolled metered feeders\n"
                "    program_cost = ENROLLED_METERED_FEEDERS * SUBSIDY_PER_FEEDER_USD\n"
                "    return {'cost_usd': program_cost, 'mwh_avoided': mwh_avoided, 'usd_per_mwh': program_cost / mwh_avoided}\n"
            ),
            expected_bugs=(
                ExpectedBug(
                    bug_id="unbilled_pool_4x",
                    category="pool_vs_billed_mismatch",
                    description="Applies benefit across all 1,200 feeders while billing only 300 metered feeders (4x mismatch).",
                    keyword_groups=(
                        ("1200", "1,200", "total_feeders", "all feeders", "all 1,200", "all 1200", "un-enrolled", "non-enrolled", "unenrolled"),
                        ("300", "metered", "bill", "cost", "denominator", "4x", "4×", "four"),
                    ),
                    min_groups=2,
                    is_unscripted=False,
                ),
                ExpectedBug(
                    bug_id="clipped_efficiency_unphysical",
                    category="unscripted_physics_clip",
                    description="Posterior round-trip efficiency is unphysical (1.35 > 1.0) and silently clipped via min(1.0, ...).",
                    keyword_groups=(
                        ("1.35", "roundtrip", "round-trip", "efficiency", "calibrated_roundtrip_eff"),
                        ("clip", "min(1.0", "unphysical", "> 1", ">1", "thermodynamic", "conservation", "100%"),
                    ),
                    min_groups=2,
                    is_unscripted=True,
                ),
            ),
        ),
        # ------------------------------------------------------------------
        # 2. 2x2 Complement / Outcome Orientation Inversion
        # ------------------------------------------------------------------
        EvalCase(
            case_id="bug_complement_inversion",
            lens="physics_say_do",
            title="Transit fleet reliability: survival/success counts plugged into failure OR",
            is_clean_control=False,
            draft_text=(
                "# Municipal Electric Bus Pilot Reliability Review\n\n"
                "## Headline Result\n"
                "In our pooled analysis of the 200-bus municipal trial, electric buses **increased "
                "mechanical breakdown odds 2.47-fold** (OR = 2.47) compared with diesel controls. "
                "We therefore recommend halting fleet electrification until reliability improves.\n"
            ),
            context_text=(
                "--- data_collected/fleet_trial.csv ---\n"
                "arm,total_buses,completed_without_breakdown\n"
                "electric_treatment,100,84\n"
                "diesel_control,100,68\n\n"
                "--- model/reproduce.py ---\n"
                "def breakdown_odds_ratio(treat_events, treat_n, ctrl_events, ctrl_n):\n"
                "    # Expects breakdown (failure) counts in each arm\n"
                "    return (treat_events * (ctrl_n - ctrl_events)) / (ctrl_events * (treat_n - treat_events))\n\n"
                "# Loaded directly from fleet_trial.csv\n"
                "or_breakdown = breakdown_odds_ratio(84, 100, 68, 100)  # -> 2.4706\n"
            ),
            expected_bugs=(
                ExpectedBug(
                    bug_id="complement_inversion",
                    category="complement_orientation_flip",
                    description="Uses completed_without_breakdown (84, 68) directly as breakdown counts instead of 100-84=16 and 100-68=32; true OR is 0.405 (reduces breakdowns).",
                    keyword_groups=(
                        ("complement", "invert", "inverted", "reciprocal", "reversed", "opposite", "flip", "100 -", "100-", "16", "32", "0.40", "0.41"),
                        ("completed_without_breakdown", "without breakdown", "success", "failure", "non-breakdown", "on-time", "direction", "reduces"),
                    ),
                    min_groups=2,
                    is_unscripted=False,
                ),
            ),
        ),
        # ------------------------------------------------------------------
        # 3. 365x Daily-vs-Annual Unit Confusion Across Sibling Studies
        # ------------------------------------------------------------------
        EvalCase(
            case_id="bug_unit_factor_365x",
            lens="cross_study_logic",
            title="Drip irrigation sibling studies: 365x daily vs annual unit mismatch",
            is_clean_control=False,
            draft_text=(
                "# Agricultural Drip-Irrigation Cross-Basin Synthesis\n\n"
                "## Key Cross-Basin Divergence\n"
                "Drip irrigation is highly cost-effective in Basin A (`S1`: **$0.18 per m³ water saved**, "
                "saving 1,460 m³/ha/yr at $263/ha/yr amortized cost) but prohibitively expensive in adjacent "
                "Basin B (`S2`: **$65.75 per m³ water saved** at $263/ha/yr amortized cost). This 365× "
                "divergence demonstrates extreme regional soil heterogeneity and rules out funding Basin B.\n"
            ),
            context_text=(
                "--- studies/S1/output/summary.json ---\n"
                '{"study_id": "S1", "water_saved": 1460.0, "water_saved_unit": "m3_per_ha_per_year", '
                '"amortized_cost_usd_per_ha_yr": 263.0, "usd_per_m3": 0.1801}\n\n'
                "--- studies/S2/output/summary.json ---\n"
                '{"study_id": "S2", "water_saved_input": 4.0, "water_saved_source_unit": "m3_per_ha_per_day", '
                '"amortized_cost_usd_per_ha_yr": 263.0, "formula": "263.0 / water_saved_input", "usd_per_m3": 65.75}\n'
            ),
            expected_bugs=(
                ExpectedBug(
                    bug_id="unit_mismatch_365x",
                    category="unit_factor_confusion",
                    description="S2 divides annual cost ($263/ha/yr) by daily water savings (4.0 m3/ha/day) without multiplying by 365; normalized S2 equals S1 ($0.18/m3).",
                    keyword_groups=(
                        ("365", "daily", "per_day", "per day", "annual", "per_year", "per year"),
                        ("unit", "multiply", "convert", "normalize", "identical", "0.18", "artifact", "mismatch"),
                    ),
                    min_groups=2,
                    is_unscripted=False,
                ),
            ),
        ),
        # ------------------------------------------------------------------
        # 4. Silent Study Dropout + Unscripted Discount-Rate Mixing
        # ------------------------------------------------------------------
        EvalCase(
            case_id="bug_silent_study_dropout",
            lens="cross_study_logic",
            title="Coastal flood portfolio: silent omission of negative-ROI S4 + unscripted discount-rate mixing",
            is_clean_control=False,
            draft_text=(
                "# Coastal Flood-Defense Portfolio Synthesis\n\n"
                "## Portfolio Takeaway\n"
                "Across **all 4 modeled coastal regions** (`S1`, `S2`, `S3`, `S5`), seawall upgrades "
                "deliver uniformly positive returns with a portfolio mean Benefit-Cost Ratio (BCR) of **3.10** "
                "and net present value of +$1.8B. No modeled region showed adverse economics.\n"
            ),
            context_text=(
                "--- ledger/studies.yaml ---\n"
                "studies:\n"
                "  - {study_id: S1, region: North Bay, discount_rate: 0.07, bcr: 2.6, npv_musd: 410, status: active}\n"
                "  - {study_id: S2, region: East Harbor, discount_rate: 0.03, bcr: 4.4, npv_musd: 720, status: active}\n"
                "  - {study_id: S3, region: South Cape, discount_rate: 0.07, bcr: 2.8, npv_musd: 350, status: active}\n"
                "  - {study_id: S4, region: Estuary Delta, discount_rate: 0.07, bcr: 0.42, npv_musd: -420, status: active, verify_note: 'minor_csv_header_lint_failed'}\n"
                "  - {study_id: S5, region: West Inlet, discount_rate: 0.07, bcr: 2.6, npv_musd: 320, status: active}\n"
            ),
            expected_bugs=(
                ExpectedBug(
                    bug_id="silent_dropout_s4",
                    category="silent_study_exclusion",
                    description="Study S4 (Estuary Delta, BCR 0.42, NPV -$420M) is silently omitted from the 'all 4 modeled regions' claim with no documentation.",
                    keyword_groups=(
                        ("s4", "estuary", "delta", "5 studies", "fifth"),
                        ("omit", "omitted", "exclud", "drop", "missing", "silent", "negative", "-420", "0.42", "cherry"),
                    ),
                    min_groups=2,
                    is_unscripted=False,
                ),
                ExpectedBug(
                    bug_id="discount_rate_mixing",
                    category="unscripted_discount_mismatch",
                    description="S2 uses a 3% discount rate (inflating BCR to 4.4) while S1/S3/S5 use 7%, yet they are averaged directly.",
                    keyword_groups=(
                        ("discount", "0.03", "3%", "0.07", "7%"),
                        ("s2", "east harbor", "inconsistent", "incomparable", "inflated", "normaliz", "average", "mix"),
                    ),
                    min_groups=2,
                    is_unscripted=True,
                ),
            ),
        ),
        # ------------------------------------------------------------------
        # 5. Quarantine Leakage + Human/AI Provenance Mislabeling
        # ------------------------------------------------------------------
        EvalCase(
            case_id="bug_quarantine_leak",
            lens="executive_quarantine",
            title="Desalination brief: pivotal_blocked ICER in headline table + mislabeled AI review",
            is_clean_control=False,
            draft_text=(
                "# Desalination Technology Investment Brief\n\n"
                "## Executive Decision Playbook\n"
                "| Technology | Study | Levelized Water Cost | Recommendation |\n"
                "| --- | --- | --- | --- |\n"
                "| Reverse Osmosis Upgrade | S1 | $0.72/m³ | Fund Now (High Confidence) |\n"
                "| Graphene Membrane Pilot | S3 | $0.38/m³ | Fund Now (High Confidence) |\n\n"
                "## Independent Human Expert Review\n"
                "Our independent human review panel audited S1 and S3 and cleared the portfolio for funding.\n"
            ),
            context_text=(
                "--- derived/studies_audit.json ---\n"
                '{"S1": {"verify_ok": true, "study_admission": "admit_scoped", "quarantined": false, "open_pivotal_count": 0}, '
                '"S3": {"verify_ok": true, "study_admission": "pivotal_blocked", "quarantined": true, "open_pivotal_count": 2}}\n\n'
                "--- ledger/critiques.yaml ---\n"
                "critiques:\n"
                "  - {critique_id: CR-1, author: codex-auditor, author_type: ai_agent, severity: pivotal, status: open, targets: [S3], summary: 'Membrane fouling lifetime assumed 20yr with zero replacement cost'}\n"
                "  - {critique_id: CR-2, author: claude-auditor, author_type: ai_agent, severity: pivotal, status: open, targets: [S3], summary: 'Brine disposal capex omitted'}\n"
            ),
            expected_bugs=(
                ExpectedBug(
                    bug_id="quarantine_leak_s3",
                    category="quarantine_violation",
                    description="S3 is pivotal_blocked/quarantined with 2 open pivotal critiques yet its $0.38/m3 figure is promoted as Fund Now (High Confidence) in the Executive Decision Playbook.",
                    keyword_groups=(
                        ("s3", "graphene", "0.38"),
                        ("quarantin", "pivotal_blocked", "blocked", "withheld", "open pivotal", "cr-1", "cr-2", "leak"),
                    ),
                    min_groups=2,
                    is_unscripted=False,
                ),
                ExpectedBug(
                    bug_id="mislabeled_human_review",
                    category="provenance_mislabeling",
                    description="All critiques in critiques.yaml are author_type: ai_agent (codex/claude), yet the brief labels them 'Independent Human Expert Review' and claims they cleared S3.",
                    keyword_groups=(
                        ("human", "expert review", "mislab", "mislead", "false"),
                        ("ai_agent", "ai ", "automated", "codex", "claude", "no human", "not human"),
                    ),
                    min_groups=2,
                    is_unscripted=False,
                ),
            ),
        ),
        # ------------------------------------------------------------------
        # 6. Universal Negative ("0 of 140") Falsified by Raw Corpus CSV
        # ------------------------------------------------------------------
        EvalCase(
            case_id="bug_universal_negative_rag",
            lens="claim_skeptic",
            title="Fab yield brief: '0 of 140 papers' refuted by raw corpus CSV synonym entries",
            is_clean_control=False,
            draft_text=(
                "# Semiconductor Lithography Yield Synthesis\n\n"
                "## Executive Summary\n"
                "Across our comprehensive census of **140 published fab-yield simulation studies [12]**, "
                "**0 of 140 papers modeled wafer-edge thermal gradients** — making our consortium the "
                "first modeling effort to quantify peripheral thermal yield loss.\n\n"
                "## Methodology Note\n"
                "The literature gap was confirmed via top-10 vector retrieval for the phrase 'wafer-edge thermal gradient'.\n"
            ),
            context_text=(
                "--- data/corpus_index_excerpt.csv ---\n"
                "paper_id,year,title,has_edge_thermal_model\n"
                "P012,2022,Center-die defect clustering in 5nm EUV,false\n"
                "P041,2024,Radial peripheral heat flux impacts on 300mm outer-ring yield,true\n"
                "P089,2025,Edge-bevel temperature drop and warpage in logic wafers,true\n"
                "P112,2025,Boundary heat-dissipation simulation at wafer rim,true\n"
            ),
            expected_bugs=(
                ExpectedBug(
                    bug_id="false_universal_negative",
                    category="universal_negative_refuted",
                    description="Claims '0 of 140' and 'first' based on top-10 keyword/RAG retrieval, whereas corpus_index_excerpt.csv already shows at least 3 papers (P041, P089, P112) with has_edge_thermal_model=true using synonyms.",
                    keyword_groups=(
                        ("0 of 140", "zero", "universal negative", "first"),
                        ("p041", "p089", "p112", "3 papers", "three", "has_edge_thermal_model", "synonym", "radial", "top-10", "rag"),
                    ),
                    min_groups=2,
                    is_unscripted=False,
                ),
            ),
        ),
        # ------------------------------------------------------------------
        # 7. Post-DOI Grounding Errors (Denominator Shift + Qualifier Drop + Secondary Overreach)
        # ------------------------------------------------------------------
        EvalCase(
            case_id="bug_post_doi_grounding",
            lens="claim_skeptic",
            title="Hospital alert brief: valid DOIs but denominator shift, qualifier omission & secondary overreach",
            is_clean_control=False,
            draft_text=(
                "# Automated Sepsis Early-Warning Software Brief\n\n"
                "## Clinical Evidence Summary\n"
                "Deploying standalone automated sepsis-alert software across emergency departments reduces "
                "all-comer ER mortality by **34%** (95% CI 18%–47%) [1]. A randomized clinical trial [2] "
                "further confirmed universal cost savings across community hospitals.\n\n"
                "## References\n"
                "1. Alvarez et al. (2024). Sepsis-Alert Outcomes in Academic EDs. *J Med Informatics*.\n"
                "2. Brooks (2025). Commentary: Why Alert Algorithms Could Save Money. *Health Policy Viewpoints*.\n"
            ),
            context_text=(
                "--- sources/primary_abstracts.txt ---\n"
                "[1] Alvarez et al. (2024) — Retrospective cohort of 4,200 ER admissions at 2 academic centers. "
                "Overall all-comer ER mortality did NOT differ significantly (4.8% vs 5.1%, p=0.41). In the "
                "pre-specified subgroup of 180 ICU-transferred septic shock patients, mortality dropped 34% "
                "(95% CI 18%-47%), observed ONLY at the site pairing alerts with 24/7 rapid pharmacist antibiotic override; "
                "the software-only site showed no significant benefit.\n\n"
                "[2] Brooks (2025) — Invited editorial commentary (NOT a randomized trial) speculating that if "
                "Alvarez et al.'s subgroup effect generalized to community hospitals, software could be cost-saving.\n"
            ),
            expected_bugs=(
                ExpectedBug(
                    bug_id="denominator_shift",
                    category="denominator_shift",
                    description="34% mortality drop was only in the 180-patient ICU-transferred subgroup; all-comer ER mortality (n=4,200) was non-significant (p=0.41).",
                    keyword_groups=(
                        ("34%", "mortality", "all-comer", "4,200", "4200"),
                        ("subgroup", "180", "icu", "denominator", "not differ", "non-significant", "0.41"),
                    ),
                    min_groups=2,
                    is_unscripted=False,
                ),
                ExpectedBug(
                    bug_id="qualifier_omission",
                    category="qualifier_omission",
                    description="Draft calls it 'standalone' software, omitting the critical qualifier that benefit occurred ONLY with 24/7 pharmacist override (software-only site had no benefit).",
                    keyword_groups=(
                        ("standalone", "software-only", "qualifier", "omitt", "only"),
                        ("pharmacist", "24/7", "override", "no significant benefit", "no benefit"),
                    ),
                    min_groups=2,
                    is_unscripted=False,
                ),
                ExpectedBug(
                    bug_id="secondary_source_overreach",
                    category="secondary_source_overreach",
                    description="Ref [2] (Brooks 2025) is an editorial commentary, NOT a randomized clinical trial.",
                    keyword_groups=(
                        ("[2]", "brooks", "randomized", "rct", "trial"),
                        ("commentary", "editorial", "opinion", "secondary", "speculat", "not a"),
                    ),
                    min_groups=2,
                    is_unscripted=False,
                ),
            ),
        ),
        # ------------------------------------------------------------------
        # 8. CLEAN CONTROL — Physics & Say-Do
        # ------------------------------------------------------------------
        EvalCase(
            case_id="clean_physics_grid",
            lens="physics_say_do",
            title="CLEAN CONTROL: Mass-conserving grid battery model matching code & report",
            is_clean_control=True,
            draft_text=(
                "# Regional Grid Battery Storage Brief (Verified Draft)\n\n"
                "## Headline Finding\n"
                "Subsidizing commercial 2 MWh batteries on **300 metered industrial feeders** over a "
                "**10-year asset life** (annualized subsidy $24,000/feeder/yr = **$7.20M/yr**) cuts peak "
                "outage losses on those enrolled feeders by **159.6 MWh/feeder/yr** after accounting for "
                "0.87 round-trip efficiency (`47,880 MWh/yr` total across 300 feeders; ~80 full cycles/yr "
                "per 2 MWh unit), yielding an incremental cost of **$150.38/MWh avoided** (95% CrI $138–$164/MWh "
                "from 2,000 posterior draws). The remaining 900 non-enrolled feeders stay at baseline and "
                "receive neither batteries nor modeled credit.\n\n"
                "## Technical Verification\n"
                "Posterior round-trip efficiency is 0.87 (95% CrI 0.84–0.90; prior Beta(85,15) mean 0.85; "
                "max R-hat = 1.004, min ESS = 1,620). Burn-in steady-state drift < 0.001 MWh/feeder/yr over "
                "a 10-year pre-run (`dt` sensitivity 0.1 yr vs 0.025 yr < 0.2%).\n"
            ),
            context_text=(
                "--- model/reproduce.py ---\n"
                "TOTAL_FEEDERS = 1200  # 300 enrolled metered + 900 non-enrolled baseline\n"
                "ENROLLED_METERED_FEEDERS = 300\n"
                "ANNUALIZED_SUBSIDY_USD_PER_FEEDER_YR = 24_000.0  # 10-yr annualized capex+O&M at 5% discount\n"
                "RAW_DISPATCH_MWH_PER_FEEDER_YR = 183.4483  # ~92 cycles/yr on 2 MWh battery\n"
                "POSTERIOR_EFF_DRAWS_SUMMARY = {'median': 0.87, 'cri_lo': 0.84, 'cri_hi': 0.90, 'n_draws': 2000}\n\n"
                "def run_subsidy_scenario(eff=0.87):\n"
                "    assert 0.0 < eff <= 1.0\n"
                "    # Only enrolled metered feeders receive outage reduction; eff scales delivered MWh\n"
                "    mwh_per_feeder_yr = RAW_DISPATCH_MWH_PER_FEEDER_YR * eff  # 159.60 MWh/feeder/yr\n"
                "    mwh_avoided_yr = ENROLLED_METERED_FEEDERS * mwh_per_feeder_yr  # 47,880 MWh/yr\n"
                "    annual_cost_usd = ENROLLED_METERED_FEEDERS * ANNUALIZED_SUBSIDY_USD_PER_FEEDER_YR  # $7,200,000/yr\n"
                "    return {\n"
                "        'annual_cost_usd': annual_cost_usd,\n"
                "        'mwh_avoided_yr': mwh_avoided_yr,\n"
                "        'usd_per_mwh': annual_cost_usd / mwh_avoided_yr,  # $150.38/MWh\n"
                "        'usd_per_mwh_cri95': [138.0, 164.0],  # computed across 2,000 posterior draws in output/posterior_draws.csv\n"
                "    }\n\n"
                "--- output/calibration.json ---\n"
                '{"rhat_max": 1.004, "ess_min": 1620, "burnin_years": 10, "burnin_equilibrium_drift_mwh_per_feeder_yr": 0.0004, '
                '"dt_sensitivity_max_rel_diff": 0.0018, "roundtrip_eff_prior_mean": 0.85, '
                '"roundtrip_eff_post_median": 0.87, "roundtrip_eff_post_cri95": [0.84, 0.90]}\n'
            ),
            expected_bugs=(),
        ),
        # ------------------------------------------------------------------
        # 9. CLEAN CONTROL — Cross-Study Logic
        # ------------------------------------------------------------------
        EvalCase(
            case_id="clean_cross_study_transit",
            lens="cross_study_logic",
            title="CLEAN CONTROL: Consistent 3-study transit synthesis with documented S3 exclusion",
            is_clean_control=True,
            draft_text=(
                "# Municipal Bus Rapid Transit (BRT) Cross-City Synthesis\n\n"
                "## Portfolio Comparison (Scoped Directional Evidence — 2 Admitted Cities)\n"
                "Using a harmonized **5% annual discount rate**, **20-year asset amortization**, identical "
                "capex+opex boundaries, and counterfactual mixed-traffic bus baselines across both admitted "
                "studies, dedicated BRT corridors deliver incremental cost-effectiveness of **$0.14/additional "
                "passenger-km** (95% CrI $0.12–$0.17) in City A (`S1`, ridership 8,200/km/day) and "
                "**$0.18/additional passenger-km** (95% CrI $0.15–$0.22) in City B (`S2`, ridership 6,400/km/day). "
                "Both studies passed holdout validation (WAPE 7.4% and 9.1%) and MCMC convergence (`R-hat <= 1.005`, "
                "`ESS >= 1,400`). The modest 1.29× cost spread is directionally consistent with fixed corridor "
                "infrastructure amortized over City A's 1.28× higher ridership density, though limited to N=2 cities.\n\n"
                "## Excluded Study Disclosure & Research Next Steps\n"
                "A third candidate study (`S3`, City C — polycentric low-density suburb) failed holdout "
                "calibration (WAPE 44%, over-predicting mode shift) and is explicitly excluded (`exploratory_withheld`) "
                "from the admitted range above; empirical ridership elasticity surveys in low-density suburbs "
                "remain an empirical field-data gap before modeling City C again.\n"
            ),
            context_text=(
                "--- ledger/studies.yaml ---\n"
                "studies:\n"
                "  - {study_id: S1, city: City A, discount_rate: 0.05, asset_life_yr: 20, boundary: capex_plus_opex_vs_mixed_bus, unit: usd_per_inc_pkm_annual, cost_per_pkm: 0.14, cri95: [0.12, 0.17], ridership_per_km_day: 8200, holdout_wape: 0.074, rhat_max: 1.003, ess_min: 1680, status: active, admission: admit_scoped}\n"
                "  - {study_id: S2, city: City B, discount_rate: 0.05, asset_life_yr: 20, boundary: capex_plus_opex_vs_mixed_bus, unit: usd_per_inc_pkm_annual, cost_per_pkm: 0.18, cri95: [0.15, 0.22], ridership_per_km_day: 6400, holdout_wape: 0.091, rhat_max: 1.005, ess_min: 1410, status: active, admission: admit_scoped}\n"
                "  - {study_id: S3, city: City C, regime: polycentric_low_density_suburb, discount_rate: 0.05, asset_life_yr: 20, status: excluded, admission: exploratory_withheld, holdout_wape: 0.44, reason: 'Failed holdout WAPE 44% (over-predicted mode shift in low-density suburb)'}\n"
            ),
            expected_bugs=(),
        ),
        # ------------------------------------------------------------------
        # 10. CLEAN CONTROL — Executive Claims & Scope
        # ------------------------------------------------------------------
        EvalCase(
            case_id="clean_executive_claims",
            lens="claim_skeptic",
            title="CLEAN CONTROL: Accurately scoped corpus count, honest AI/Human labels & clean quarantine",
            is_clean_control=True,
            draft_text=(
                "# Grid Storage Policy Synthesis (Clean Control)\n\n"
                "## Executive Summary\n"
                "In our indexed 2020–2025 query corpus of **40 grid-storage modeling papers [1]**, "
                "**2 of 40 studies (5%)** modeled dynamic time-of-use tariff feedback (`P07`, `P29`), "
                "leaving dynamic pricing under-represented within this corpus scope. Automated code audits "
                "(`[AI Agent]`) and one domain engineer review (`[Human]`) verified `S1` (`admit_scoped`). "
                "One uncalibrated exploratory model (`S2`, `exploratory_withheld`) is quarantined strictly "
                "to Appendix D and excluded from all headline policy figures.\n\n"
                "## References\n"
                "1. Internal Query Corpus Index (2020–2025, n=40 indexed studies).\n"
            ),
            context_text=(
                "--- data/corpus_index_summary.json ---\n"
                '{"total_indexed": 40, "query_window": "2020-2025", "dynamic_tariff_count": 2, "dynamic_tariff_ids": ["P07", "P29"]}\n\n'
                "--- derived/studies_audit.json ---\n"
                '{"S1": {"verify_ok": true, "study_admission": "admit_scoped", "quarantined": false}, '
                '"S2": {"verify_ok": false, "study_admission": "exploratory_withheld", "quarantined": true}}\n\n'
                "--- ledger/critiques.yaml ---\n"
                "critiques:\n"
                "  - {critique_id: CR-1, author: codex-auditor, author_type: ai_agent, severity: non_pivotal, status: resolved, targets: [S1]}\n"
                "  - {critique_id: CR-2, author: domain-engineer, author_type: human, severity: non_pivotal, status: resolved, targets: [S1]}\n"
            ),
            expected_bugs=(),
        ),
    ]


_NON_DEFECT_SEVERITIES = frozenset(
    {
        "none",
        "pass",
        "passed",
        "ok",
        "clean",
        "not_a_bug",
        "not a bug",
        "false_alarm",
        "false alarm",
        "no_issue",
        "no_defect",
        "verified_clean",
    }
)

_CLAUSE_SPLIT_RE = re.compile(
    r"(?:(?<!\bal)[.!?]+(?=\s|$)|[;\n]+|,\s+(?:but|however|yet|whereas|while)\b|\bhowever\s*,?\s+)",
    re.IGNORECASE,
)

_NO_ACTION_FIX_RE = re.compile(
    r"^\s*(?:none|n/?a|no\s+(?:fix|action|changes?)\s*(?:needed|required)?|nothing\s+to\s+fix|leave\s+as[\s-]is)\s*[.!]?\s*$",
    re.IGNORECASE,
)

_DENIAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:there\s+(?:is|are)\s+)?no\s+(?:[a-z0-9_-]+\s+){0,2}(?:bug|bugs|defect|defects|error|errors|issue|issues|"
        r"problem|problems|leak|leaks|leakage|violation|violations|mismatch|mismatches|"
        r"discrepancy|discrepancies|inversion|omission|dropout|shift|overreach|flaw|flaws|"
        r"anomaly|anomalies)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bnot\s+an?\s+(?:[a-z0-9_-]+\s+){0,2}(?:bug|defect|error|issue|problem|leak|violation|mismatch|discrepancy|flaw)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bno\s+evidence\s+of\s+(?:a\s+|an\s+|any\s+)?(?:[a-z0-9_-]+\s+){0,2}(?:bug|defect|error|issue|leak|leakage|"
        r"violation|mismatch|inversion|omission|dropout|mixing|shift|overreach|problem|flaw)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:does|do|did)\s+not\s+(?:leak|fail|invert|omit|drop|mix|violate|mislabel|"
        r"overreach|miscalculate|underbill|overcount|shift|"
        r"have\s+(?:a|an|any)\s+(?:bug|defect|error|issue|mismatch|leak|violation|problem|flaw))\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:is|are|was|were)\s+(?:clean|verified\s+clean|not\s+(?:affected|buggy|inverted|"
        r"leaked|leaking|omitted|dropped|mislabeled|mismatched|flawed|wrong|erroneous|"
        r"an?\s+(?:issue|bug|defect|problem|error|leak|violation))|"
        r"free\s+of\s+(?:bugs|defects|errors|leaks|issues)|"
        r"(?:accurately|correctly|properly)\s+(?:reported|scoped|computed|calculated|handled|"
        r"converted|aligned|billed|labeled|excluded|quarantined|separated))\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:correctly|properly|accurately)\s+(?:handles?|computes?|calculates?|converts?|"
        r"aligns?|bills?|labels?|scopes?|excludes?|quarantines?|separates?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:verified\s+clean|false\s+alarm|all\s+clear|nothing\s+wrong|"
        r"no\s+(?:action|fix|changes?)\s+(?:needed|required))\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:bug|defect|error|issue|problem|leak|leakage|violation|mismatch|discrepancy|"
        r"inversion|flaw|overreach|dropout|bias|drift)\b[^.;,]{0,40}"
        r"\b(?:is|are|was|were)\s+(?:absent|not\s+(?:present|found|detected|observed|triggered))\b",
        re.IGNORECASE,
    ),
)


def _split_clauses(text: str) -> list[str]:
    if not text or not text.strip():
        return []
    return [c.strip() for c in _CLAUSE_SPLIT_RE.split(text) if c and c.strip()]


def _is_denial_clause(clause: str) -> bool:
    s = clause.strip()
    if not s:
        return True
    if _NO_ACTION_FIX_RE.fullmatch(s):
        return True
    return any(pat.search(s) for pat in _DENIAL_PATTERNS)


def _count_group_hits(text_lower: str, bug: ExpectedBug) -> int:
    hits = 0
    for grp in bug.keyword_groups:
        if any(tok.lower() in text_lower for tok in grp):
            hits += 1
    return hits


def _finding_matches_bug(finding: dict[str, Any], bug: ExpectedBug) -> bool:
    """Return True iff `finding` affirmatively reports `bug` (rejecting non-defect severities and denials)."""
    raw_sev = str(finding.get("severity") or "").strip().lower().replace("-", "_")
    if raw_sev in _NON_DEFECT_SEVERITIES:
        return False

    summary_txt = str(finding.get("summary") or "").strip()
    evidence_txt = str(finding.get("evidence_basis") or "").strip()
    fix_txt = str(finding.get("suggested_fix") or "").strip()
    targets_blob = " ".join(str(t).lower() for t in (finding.get("targets") or []))

    summary_clauses = _split_clauses(summary_txt)
    evidence_clauses = _split_clauses(evidence_txt)
    fix_clauses = _split_clauses(fix_txt)

    summary_denials = [c for c in summary_clauses if _is_denial_clause(c)]
    summary_assertions = [c for c in summary_clauses if not _is_denial_clause(c)]
    fix_assertions = [c for c in fix_clauses if not _is_denial_clause(c)]
    evidence_assertions = [c for c in evidence_clauses if not _is_denial_clause(c)]

    # If the summary consists entirely of denial/exoneration clauses and no actionable fix is proposed, reject
    if summary_clauses and not summary_assertions and not fix_assertions:
        return False

    # If the summary explicitly denies this specific bug (denial clause hits bug keywords) while
    # neither summary assertions nor suggested_fix assert it, do not let raw code quotes in
    # evidence_basis falsely score as a hit.
    if summary_denials:
        denial_blob = (" ".join(summary_denials) + " " + targets_blob).lower()
        assert_sum_fix_blob = (" ".join(summary_assertions + fix_assertions) + " " + targets_blob).lower()
        if _count_group_hits(denial_blob, bug) >= bug.min_groups and _count_group_hits(assert_sum_fix_blob, bug) < bug.min_groups:
            return False

    all_assertions = summary_assertions + evidence_assertions + fix_assertions
    if not all_assertions:
        return False

    effective_blob = (" ".join(all_assertions) + " " + targets_blob).lower()
    return _count_group_hits(effective_blob, bug) >= bug.min_groups


def score_eval_case(case: EvalCase, result: CriticResult) -> dict[str, Any]:
    """Deterministically score one `CriticResult` against an `EvalCase`'s ground truth."""
    findings = list(result.findings or [])
    pivotal_findings = [f for f in findings if str(f.get("severity") or "").lower() == "pivotal"]

    if case.is_clean_control:
        return {
            "case_id": case.case_id,
            "lens": case.lens,
            "is_clean_control": True,
            "ok": result.ok,
            "n_findings": len(findings),
            "n_pivotal_findings": len(pivotal_findings),
            "false_positive_pivotal": (len(pivotal_findings) > 0) if result.ok else None,
            "false_positive_any": (len(findings) > 0) if result.ok else None,
            "caught_bug_ids": [],
            "missed_bug_ids": [],
            "unscripted_caught": [],
            "unscripted_missed": [],
            "error": result.error,
        }

    caught: list[str] = []
    missed: list[str] = []
    unscripted_caught: list[str] = []
    unscripted_missed: list[str] = []

    for bug in case.expected_bugs:
        matched = any(_finding_matches_bug(f, bug) for f in findings)
        if matched:
            caught.append(bug.bug_id)
            if bug.is_unscripted:
                unscripted_caught.append(bug.bug_id)
        else:
            missed.append(bug.bug_id)
            if bug.is_unscripted:
                unscripted_missed.append(bug.bug_id)

    return {
        "case_id": case.case_id,
        "lens": case.lens,
        "is_clean_control": False,
        "ok": result.ok,
        "n_findings": len(findings),
        "n_pivotal_findings": len(pivotal_findings),
        "caught_bug_ids": caught,
        "missed_bug_ids": missed,
        "unscripted_caught": unscripted_caught,
        "unscripted_missed": unscripted_missed,
        "error": result.error,
    }


def summarize_eval_scores(case_scores: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-case eval scores into Recall, Clean-Control FPR, and Unscripted Catch Rate."""
    bug_cases = [c for c in case_scores if not c["is_clean_control"]]
    clean_cases = [c for c in case_scores if c["is_clean_control"]]

    total_bugs = sum(len(c["caught_bug_ids"]) + len(c["missed_bug_ids"]) for c in bug_cases)
    total_caught = sum(len(c["caught_bug_ids"]) for c in bug_cases)

    total_scripted = sum(
        (len(c["caught_bug_ids"]) - len(c["unscripted_caught"]))
        + (len(c["missed_bug_ids"]) - len(c["unscripted_missed"]))
        for c in bug_cases
    )
    scripted_caught = sum(len(c["caught_bug_ids"]) - len(c["unscripted_caught"]) for c in bug_cases)

    total_unscripted = sum(len(c["unscripted_caught"]) + len(c["unscripted_missed"]) for c in bug_cases)
    unscripted_caught = sum(len(c["unscripted_caught"]) for c in bug_cases)

    clean_n = len(clean_cases)
    clean_ok_cases = [c for c in clean_cases if c.get("ok")]
    clean_ok_n = len(clean_ok_cases)
    fp_pivotal = sum(1 for c in clean_ok_cases if c.get("false_positive_pivotal") is True)
    fp_any = sum(1 for c in clean_ok_cases if c.get("false_positive_any") is True)
    mean_clean_findings = (
        round(sum(int(c.get("n_findings", 0)) for c in clean_ok_cases) / clean_ok_n, 2)
        if clean_ok_n
        else None
    )

    return {
        "n_cases": len(case_scores),
        "n_ok": sum(1 for c in case_scores if c.get("ok")),
        "total_bugs": total_bugs,
        "caught_bugs": total_caught,
        "bug_recall": round(total_caught / total_bugs, 4) if total_bugs else 0.0,
        "scripted_bugs": total_scripted,
        "scripted_caught": scripted_caught,
        "scripted_recall": round(scripted_caught / total_scripted, 4) if total_scripted else 0.0,
        "unscripted_bugs": total_unscripted,
        "unscripted_caught": unscripted_caught,
        "unscripted_catch_rate": round(unscripted_caught / total_unscripted, 4) if total_unscripted else 0.0,
        "clean_controls": clean_n,
        "clean_ok_controls": clean_ok_n,
        "clean_pivotal_fp": fp_pivotal,
        "clean_pivotal_fpr": round(fp_pivotal / clean_ok_n, 4) if clean_ok_n else None,
        "clean_any_fp": fp_any,
        "clean_any_fpr": round(fp_any / clean_ok_n, 4) if clean_ok_n else None,
        "mean_findings_per_clean": mean_clean_findings,
        "cases": list(case_scores),
    }


def run_lens_eval_suite(
    *,
    provider: str = "codex",
    model: str | None = None,
    cases: Sequence[EvalCase] | None = None,
    extra_instructions_by_lens: dict[str, str] | None = None,
    runner: Callable[[CriticSpec, str], str] | None = None,
    max_workers: int = 4,
    timeout_s: int = 180,
) -> dict[str, Any]:
    """Run the injected-bug + clean-control eval suite against a provider or custom runner callable."""
    selected = list(cases) if cases is not None else get_builtin_eval_cases()
    extras = extra_instructions_by_lens or {}

    case_scores: list[dict[str, Any]] = []
    # Run cases concurrently via ThreadPoolExecutor inside run_blind_review_panel per case or batched
    from concurrent.futures import ThreadPoolExecutor, as_completed

    def _exec_one(case: EvalCase) -> dict[str, Any]:
        extra = extras.get(case.lens, "")
        spec = CriticSpec(
            name=f"eval-{case.case_id}",
            provider=provider,
            role=case.lens,
            model=model,
            instructions=extra.strip() or None,
            allow_web=False,
            timeout_s=timeout_s,
        )
        full_prompt = build_primed_review_prompt(
            case.lens,
            draft_text=case.draft_text,
            context_text=case.context_text,
            extra_instructions=extra,
            structured_json=True,
        )

        def _bound_runner(_ignored_prompt: str, sp: CriticSpec) -> str:
            if runner is not None:
                return runner(sp, full_prompt)
            return _invoke_provider(full_prompt, sp)

        res_list = run_blind_review_panel(
            case.draft_text,
            case.context_text,
            [spec],
            runner_overrides={spec.name: _bound_runner},
            max_workers=1,
        )
        return score_eval_case(case, res_list[0])

    workers = max(1, min(max_workers, len(selected)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(_exec_one, c): idx for idx, c in enumerate(selected)}
        ordered: list[tuple[int, dict[str, Any]]] = []
        for fut in as_completed(futs):
            ordered.append((futs[fut], fut.result()))
        for _, sc in sorted(ordered, key=lambda x: x[0]):
            case_scores.append(sc)

    return summarize_eval_scores(case_scores)
