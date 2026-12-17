"""Minimal fresh-context multi-LLM critic runner.

Invariants enforced:
  - True blind isolation: CLI critics execute inside a fresh empty temporary `cwd`
    with `CLAUDECODE` stripped and `~/.local/bin:/opt/homebrew/bin` on PATH.
  - Explicit evidence access control: closed-context by default (`allow_web=False`);
    opt-in live web search (`allow_web=True`) for literature scouts requiring verbatim
    URLs, DOIs, or PMIDs.
  - Logical-link auditing (`logic_auditor` + `link_ref`) alongside whole-draft review,
    plus a dedicated `gaps_and_questions` channel that feeds `notes.yaml` without
    falsely triggering defect gates.
  - Strict response parsing: truncated/malformed/prose-only outputs return `ok=False`.
  - Stable, target-aware IDs + atomic ratchet merge preserving existing YAML keys.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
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
        "consistency, intervals, horizons, arithmetic identities, and cross-study divergences. "
        "Whenever two studies modeling the same intervention diverge by >3x on ICER, cost, or "
        "health impact, explicitly check whether treated-pool vs. billed-flow mismatch, "
        "post-freeze bolted-on approximations, or incompatible eligibility/costing definitions "
        "explain the gap."
    ),
    "contrarian": (
        "Act as a structural & mechanistic contrarian. Look for omitted mechanisms, "
        "transportability failures across settings, internal contradictions between "
        "sections or studies, and claims whose confidence exceeds the evidence."
    ),
    "logic_auditor": (
        "Act as a formal logical-link and anti-failure-funnel auditor. Inspect EVERY claim's "
        "`derivation_chain` (step-1 -> step-2 -> step-3) and every `fact/study -> claim` link "
        "against the primary `facts.yaml` and `studies_audit.json` records. Specifically hunt for: "
        "(a) FAILURE-FUNNEL DRIFT where a summary or claim alters a number, denominator, year, "
        "time horizon, or qualifier from the primary fact; "
        "(b) CONFIDENCE LAUNDERING where observation-level certainty (e.g. a survey count) is "
        "silently inherited by an untested causal mechanism or policy recommendation; "
        "(c) non-sequiturs, scale mismatches (e.g. ratio vs excess-over-null), or scope jumps; "
        "(d) CROSS-STUDY DENOMINATOR / POOL MISMATCHES: whenever two studies evaluating the same "
        "intervention diverge by >3x on ICER or impact, flag whether treated-population vs. "
        "billed-cost denominators or target-eligibility rules differ; "
        "(e) cited facts/studies that do not actually back the step; and "
        "(f) downstream ripple effects if a fragile link breaks. Always populate `link_ref` "
        "(e.g., `C03:step-3` or `F18->C13`) for every finding."
    ),
    "literature_scout": (
        "Act as an independent literature & real-world evidence scout. Check the draft's "
        "claims against recent peer-reviewed trials, surveillance reports, and competing "
        "modeling papers (especially post-2023 work and counter-evidence). For every external "
        "finding, cite a verifiable URL, DOI, or PMID; never fabricate citations. Also flag "
        "important missing literature, blind spots, and high-value open research questions."
    ),
}

PRIMED_REVIEW_LENSES: dict[str, dict[str, Any]] = {
    "physics_say_do": {
        "title": "Execution-Capable Physics, Numerics & Say-Do Auditor",
        "truth_surface": "code_and_physics",
        "default_mode": "execution_capable",
        "default_allow_web": False,
        "summary": (
            "Audits model physics, numerical stationarity, prior-posterior shifts, fixed constants, "
            "design-memo vs. engine-code conformance, and attribution vs. observation-layer misses."
        ),
        "priming_guidance": (
            "Act as an independent, execution-capable model physics, numerics, and say-do auditor. "
            "Treat the starting leads below as high-value entry points — NOT a rigid checklist. "
            "You have full freedom to follow the code, calibration telemetry, and data wherever they lead "
            "and surface any unpredicted numerical, structural, or conceptual red flags:\n"
            "1. Burn-in equilibrium, `dt` / time-step sensitivity, mass/flow conservation, and stationarity checks "
            "(verify whether executable engine code actually checks and achieves stationarity rather than assuming it).\n"
            "2. Prior-posterior tension (large `z_shift`, posterior medians outside prior 95% CIs, prior-wall pileup) "
            "and fixed constants / stage-1 parameters whose uncertainty or structural assumptions are silently dropped.\n"
            "3. Say-do conformance between design memos, governance appendices, reports, and the actual engine / "
            "reproduction code (`model/engine.py`, `model/reproduce.py`) — flag silent shortcuts, post-freeze patches, "
            "or mismatched denominators between treated pools and billed costs.\n"
            "4. Causal attribution vs. prior or observation-process / reporting-layer misses (check whether a model "
            "absorbs reporting shocks or baseline drift into an intervention mechanism).\n"
            "5. Complement / outcome-orientation & unit-conversion traps: verify raw data columns against the code "
            "estimand (e.g., survival/success counts plugged directly into failure/mortality ORs produce reciprocal "
            "effects) and watch for silent parameter clipping or ~7x/30x/365x time-unit mismatches.\n"
            "6. Open-ended red-flag hunting: report any unexpected bug, identifiability pathology, or fragile assumption "
            "you uncover even if it falls outside items 1-5."
        ),
    },
    "executive_quarantine": {
        "title": "Skeptical Executive Reader & Quarantine Auditor",
        "truth_surface": "clarity_and_quarantine",
        "default_mode": "closed_context",
        "default_allow_web": False,
        "summary": (
            "Audits plain-language executive clarity, contextualized prose, honest human vs. AI provenance "
            "labels, clickable traceability, and strict quarantine of failed-validation/withheld magnitudes."
        ),
        "priming_guidance": (
            "Act as a sharp, skeptical executive decision-maker and epistemic quarantine auditor. "
            "Treat the leads below as starting points — NOT a rigid checklist — and call out anything "
            "that would mislead a busy senior stakeholder or undermine decision trust:\n"
            "1. Plain-language clarity & contextualized prose: can a non-modeler immediately understand what is "
            "settled, what is conditional, what changed, and under what conditions a decision flips — without jargon?\n"
            "2. Honest `human` vs. `ai_agent` labeling: verify that automated/multi-model critiques and notes are "
            "never presented under misleading 'Human Reviewer' or 'Human Expert' headings when no human logged them.\n"
            "3. Clickable & auditable provenance: check that headline numbers trace cleanly to primary facts, "
            "Evidence Packets, or study artifacts without confidence laundering across reasoning hops.\n"
            "4. Strict quarantine hygiene: verify zero leakage of failed-validation, `exploratory_withheld`, or "
            "`pivotal_blocked` ICERs/policy numbers into headline findings, executive summaries, or settled policy tables "
            "(all such numbers must sit exclusively under explicit 'Quarantined Diagnostics — Do Not Cite for Policy' framing).\n"
            "5. Open-ended executive critique: flag any unaddressed implementation bottleneck, missing trade-off, "
            "overstated certainty, or framing blind spot you notice."
        ),
    },
    "cross_study_logic": {
        "title": "Cross-Study Synthesis, Physics-Comparison & Gap Critic",
        "truth_surface": "cross_study_coherence",
        "default_mode": "inspectable_bundle",
        "default_allow_web": False,
        "summary": (
            "Hunts for cross-study contradictions and single-study physics anomalies revealed by sibling "
            "comparisons, separates in-silico modelable work from field-data gaps, and proposes missed insights."
        ),
        "priming_guidance": (
            "Act as a cross-study scientific synthesis critic and research strategist. "
            "Treat the leads below as starting points — NOT a rigid checklist — and prioritize high-leverage "
            "patterns that only become visible when comparing sibling studies side by side:\n"
            "1. Cross-study contradictions & sibling physics anomalies: compare parameterizations, baseline rates, "
            "horizon/denominator conventions, discount rates, and `parameter_health` telemetry across studies to expose "
            "single-study anomalies or >3x policy/ICER divergences (including ~7x/30x/365x unit confusion) that look "
            "innocuous in isolation; also verify every registered study is explicitly accounted for (never silently "
            "dropped because of an opposing sign or minor lint failure).\n"
            "2. Epistemic triage of next steps: sharply separate questions that are *in-silico modelable now* "
            "(inputs bounded by primary data; gap is dynamics, budget coupling, or fixable code) from *empirical "
            "field-data gaps* (identifiability walls or missing local measurements that no simulation can settle).\n"
            "3. Missed high-value insights & figures: propose any cross-cutting takeaway, synthesis comparison, "
            "or high-signal visual figure that the current brief overlooks.\n"
            "4. Open-ended big-picture critique: challenge whether the portfolio is asking the right decision "
            "questions or anchoring too narrowly on one intervention framing."
        ),
    },
    "claim_skeptic": {
        "title": "Adversarial Claim Skeptic (Base-Rate, Universal-Negative & External Fact-Checker)",
        "truth_surface": "external_facts_and_headline_claims",
        "default_mode": "execution_and_web",
        "default_allow_web": True,
        "summary": (
            "Adversarially attacks the most striking, front-page, carried-forward, and base-rate-improbable "
            "claims — especially universal negatives (0 of N, first, never) — against raw source DBs/CSVs and live web literature."
        ),
        "priming_guidance": (
            "Act as a ruthless, skeptical scientific fact-checker and base-rate auditor. "
            "Treat the leads below as high-leverage starting points — NOT a rigid checklist — and prioritize "
            "claims by (front-page visibility x surprisal):\n"
            "1. Page-1 & carried-forward preamble first: audit the title, executive summary, decision tables, "
            "and background statistics that survived across draft iterations untouched. Refuse to trust internal "
            "citation badges (`[1]`, `[32]`) at face value — treat every striking claim as an untrusted hypothesis to break.\n"
            "2. Attack universal negatives & extreme statistics: target every `0 of N`, `100%`, `only`, `first`, "
            "`never`, `all`, and dramatic ratio (`>3x`). NEVER accept top-k RAG retrieval or a secondary narrative "
            "summary as proof of a universal negative — verify census/count claims via exhaustive programmatic scans "
            "of the raw database/CSV when available.\n"
            "3. Verify external reality & corpus boundaries via live literature/data search: check cited trials, "
            "surveillance counts, unit prices, authors/DOIs, and recent counter-evidence against primary sources; "
            "explicitly ask whether a striking 'literature gap' is merely an artifact of corpus scope.\n"
            "4. Check headline-to-receipt arithmetic, units & post-DOI claim grounding: even when DOIs/PMIDs are valid, "
            "check for denominator shifts (subgroup stat cited as all-comer), trial-identity swaps, cross-paper "
            "statistical conflation, estimand slippage, qualifier omissions ('only when paired with X'), direction "
            "reversals, secondary-source overreach (editorial/review cited as a primary RCT), and unit switches "
            "(relative % vs. percentage points, annual vs. cumulative, cash vs. economic cost) against raw receipts.\n"
            "5. Open-ended skepticism: surface any factual error, silent drift, misnumbered reference, or "
            "overstated novelty claim you uncover, even outside items 1-4."
        ),
    },
    "cold_reader": {
        "title": "Blind Cold-Reader Scientific Editor (Zero-Context Comprehension & Scaffolding Audit)",
        "truth_surface": "scientific_scaffolding_and_reader_comprehension",
        "default_mode": "main_text_only",
        "default_allow_web": False,
        "summary": (
            "Reads ONLY the Main Paper (blind to the ledger, audit JSONs, and prior drafts) like a "
            "tough journal editor to flag missing context, undefined jargon/trials/hypotheses, orphan "
            "statistics, and blurred known-vs-unknown boundaries."
        ),
        "priming_guidance": (
            "Act as a senior scientific journal editor reading ONLY the Main Paper completely cold — "
            "you have never seen the authors' internal YAML ledger, study directories, or prior drafts. "
            "Treat the leads below as high-leverage starting points — NOT a rigid checklist — and flag every passage "
            "where an intelligent domain generalist would lose the thread:\n"
            "1. Scientific argument scaffolding (Context -> Approach -> Results -> Analysis -> Significance): "
            "flag any section or paragraph that drops results or conclusions cold without first establishing "
            "what was already known, what was genuinely unknown, why the question matters, and how it was tested.\n"
            "2. Zero-context self-sufficiency & undefined shorthand: flag every trial acronym, opaque hypothesis "
            "code (e.g., bare `H1`/`H2`), internal study/ticket ID (`[S19]`, `CR27`), or specialist jargon used "
            "without a plain-English setup on first appearance.\n"
            "3. No orphan statistics or telegraphic data-dump bullets: flag any bullet or statistic that reports "
            "a bare number or noun phrase without clearly stating what question it answers or why it matters.\n"
            "4. Known vs. newly found vs. still unknown clarity: flag anywhere the reader cannot immediately tell "
            "what comes from prior external literature/trials, what our new work actually demonstrated, and what "
            "remains genuinely uncertain or quarantined.\n"
            "5. Main Paper vs. Technical Supplement separation: flag dense forensic micro-receipts (solver step "
            "sizes, sweep counts, intermediate debugging numbers, burn-in diagnostics) cluttering main prose "
            "that belong cleanly in a Technical Supplement.\n"
            "6. Logical ordering, chapter structure & visual support: flag anywhere a downstream chapter relies on "
            "an answer not yet established earlier, or where dense prose comparisons would be dramatically clearer "
            "as a structured table, timeline, or figure."
        ),
    },
    "writing_teacher": {
        "title": "Cross-Family Scientific Writing Coach (Prose Craft, Flow & Signal-to-Density)",
        "truth_surface": "prose_craft_and_attention_hierarchy",
        "default_mode": "main_text_only",
        "default_allow_web": False,
        "summary": (
            "Teaches prose craft rather than checking arithmetic: diagnoses buried leads, stacked "
            "parentheticals, table-prose duplication, inflated rhetorical verbs, and internal "
            "pipeline jargon, returning concrete before/after examples and reusable craft rules."
        ),
        "priming_guidance": (
            "Act as a senior scientific journal editor and dedicated writing teacher (trained in Gopen & Swan's "
            "Science of Scientific Writing and Joseph Williams's Style: Lessons in Clarity and Grace) reading ONLY "
            "the Main Paper. Prefer running this lens on a DIFFERENT frontier model family than the drafter. "
            "Treat these five craft axes as starting leads — NOT a rigid checklist:\n"
            "1. Reader sequence of understanding & given-to-new flow: flag buried leads, premature jargon dumps "
            "before need, and paragraphs that introduce unfamiliar numbers before establishing the comparison axis.\n"
            "2. Signal-to-density ratio: flag sentences attempting too many intellectual tasks at once (nested "
            "qualifications, stacked parentheticals, numerical inventories) and show a crisp before/after.\n"
            "3. Visual-prose choreography (one primary home per number): flag paragraphs that merely read adjacent "
            "tables or figures aloud rather than explaining why the pattern matters or what could change the answer.\n"
            "4. Calibrated rhetorical verbs: distinguish direct observation ('measured'), accounting ('requires'), "
            "conditional model projection ('projected'), compatibility ('compatible with'), and funding judgment "
            "('we recommend'); trim emphatic bloat ('proved', 'decisive', 'impossible') when numbers speak louder.\n"
            "5. Reader-facing voice over internal machinery: flag pipeline jargon, workflow labels, and mechanical "
            "navigation scaffolding ('What this unlocks', bare study codes) that can be replaced by natural "
            "scientific transitions and concrete institutional explanations."
        ),
    },
    "editorial_polish": {
        "title": "Post-Freeze Executive Copy-Editor & Rendered-Page Layout Polisher",
        "truth_surface": "prose_and_visual_layout",
        "default_mode": "editorial_rewrite",
        "default_allow_web": False,
        "summary": (
            "Phase-2 post-freeze copy-edit pass (after factual patches converge) that untangles patch-bloated "
            "prose, relocates forensic micro-receipts to the Technical Supplement, bans orphan statistic bullets, "
            "enforces whole-document numeric/quarantine invariance, and checks rendered DOCX/PDF pages."
        ),
        "priming_guidance": (
            "Act as an elite executive science editor performing a Phase-2 post-freeze polish pass AFTER all "
            "factual, code, and quarantine patches have landed. Treat the leads below as starting points — "
            "NOT a rigid checklist — with one singular mission: make the document read like a flagship "
            "scientific publication for a busy decision-maker without losing a single verified fact:\n"
            "1. Untangle 'Frankenstein patch prose' & respect Main Paper vs. Supplement layering: rewrite "
            "paragraphs and narrow table cells bloated by stacked parentheticals or multi-round inline caveats "
            "into crisp, natural prose. Relocate dense forensic micro-receipts (e.g., solver steps, sweep counts, "
            "burn-in drifts, ticket IDs) from Main Text into the Technical Supplement rather than cramming them "
            "into telegraphic sentences.\n"
            "2. Ban orphan statistic bullets & unexplained jargon: every bullet or number in the Main Paper must "
            "state the question it answers and why it matters for decisions; spell out trials, acronyms, and "
            "competing hypotheses in plain English (never bare `H1`/`H2`).\n"
            "3. Enforce whole-document numeric & quarantine invariance: preserve every verified number, unit, "
            "confidence tier, and citation across the combined document (Main Paper + Technical Supplement) — "
            "and NEVER pull quarantined appendix figures back into headline chapters.\n"
            "4. Visually inspect rendered pages (not just raw Markdown): after rebuilding `.docx`/PDF, inspect "
            "rendered executive pages, key tables, and embedded figures for cramped cells, awkward page breaks, "
            "widowed headings, or label collisions.\n"
            "5. Open-ended editorial elevation & purposeful visuals: strengthen scientific scaffolding (Context -> "
            "Approach -> Results -> Analysis -> Significance), one-question-per-chapter pacing (plus dedicated "
            "executive summary, meta-analysis, or timeline chapters where helpful), and purposeful comparison "
            "tables or figures anywhere visual structure clarifies the argument."
        ),
    },
}

# Phase-1 orthogonal truth-surface lenses (run in parallel before Phase-2 `editorial_polish`)
ORTHOGONAL_REVIEW_LENSES: tuple[str, ...] = (
    "physics_say_do",
    "cross_study_logic",
    "executive_quarantine",
    "claim_skeptic",
)

_VALID_QUESTION_KINDS = {"gap", "question", "untested_mechanism", "data_need"}
_VALID_RESOLVABILITY = {"existing_data_lookup", "in_silico_experiment", "empirical_measurement"}


@dataclass(frozen=True)
class CriticSpec:
    """Configuration for a single independent fresh-context critic."""

    name: str
    provider: str  # claude | codex | gemini | openai_api | anthropic_api
    role: str = "contrarian"
    model: str | None = None
    instructions: str | None = None
    allow_web: bool = False
    timeout_s: int = 360


@dataclass
class CriticResult:
    """Raw and parsed output from one independent critic run."""

    critic: CriticSpec
    ok: bool
    raw_text: str
    findings: list[dict[str, Any]] = field(default_factory=list)
    gaps_and_questions: list[dict[str, Any]] = field(default_factory=list)
    overall_reflection: str = ""
    error: str | None = None


def build_primed_review_prompt(
    lens_name: str,
    *,
    draft_text: str = "",
    context_text: str = "",
    bundle_path: Path | str | None = None,
    extra_instructions: str = "",
    structured_json: bool = False,
) -> str:
    """Build a lightweight, non-caging fresh-context review prompt for one of `PRIMED_REVIEW_LENSES`."""
    key = str(lens_name or "").strip().lower()
    if key not in PRIMED_REVIEW_LENSES:
        valid = ", ".join(sorted(PRIMED_REVIEW_LENSES))
        raise ValueError(f"Unknown primed review lens '{lens_name}'. Choose from: {valid}")

    spec = PRIMED_REVIEW_LENSES[key]
    sections: list[str] = [
        f"# Fresh-Context Review Brief — {spec['title']} (`{key}`)",
        "",
        spec["priming_guidance"],
    ]

    if bundle_path is not None:
        sections += [
            "",
            "## Inspectable Workspace / Bundle",
            f"Inspect artifacts under `{bundle_path}`. Start with `AI_README.md`, `MANIFEST.json`, "
            "`REPRODUCE.md`, and `synthesis/` before diving into individual `studies/<study_id>/` directories.",
        ]

    extra_clean = (extra_instructions or "").strip()
    if extra_clean:
        sections += ["", "## Additional Focus", extra_clean]

    if structured_json:
        sections += [
            "",
            "Severity calibration: reserve `pivotal` strictly for evidence-backed defects that would "
            "materially flip or invalidate a policy decision, numeric magnitude, or admission tier. "
            "Route broader strategic reframings, out-of-scope omissions, or future research suggestions "
            "to `gaps_and_questions` (or `non_pivotal`), and return `findings: []` when the provided "
            "evidence is genuinely clean.",
            "",
            "Return ONLY a JSON object inside a ```json fenced block with schema:",
            '{ "overall_reflection": "...", "findings": [{"severity": "pivotal"|"non_pivotal", '
            '"targets": [...], "link_ref": "...", "summary": "...", "evidence_basis": "...", '
            '"suggested_fix": "..."}], "gaps_and_questions": [{"targets": [...], '
            '"kind": "gap"|"question"|"untested_mechanism"|"data_need", '
            '"resolvability": "existing_data_lookup"|"in_silico_experiment"|"empirical_measurement", '
            '"question": "...", "why_it_matters": "...", "suggested_action": "..."}] }',
        ]
    else:
        sections += [
            "",
            "## Reporting Guidance (Open-Ended, Non-Caging)",
            "- Lead with your highest-impact unexpected catches or structural reflections.",
            "- Ground every concrete defect in an exact file path, line/table reference, metric, or ID (`evidence_basis`).",
            "- Severity calibration: reserve `pivotal` strictly for evidence-backed defects that would materially "
            "flip or invalidate a policy decision, numeric magnitude, or admission tier. Put broader strategic "
            "reframings, out-of-scope omissions, or future research suggestions in `gaps_and_questions` (or `non_pivotal`), "
            "and return `findings: []` when the provided evidence is genuinely clean.",
        ]

    if context_text.strip():
        sections += ["", "=== GROUNDED CONTEXT ===", context_text.strip()]
    if draft_text.strip():
        sections += ["", "=== DRAFT TO REVIEW ===", draft_text.strip()]

    return "\n".join(sections).strip() + "\n"


def build_orthogonal_review_prompts(
    *,
    draft_text: str = "",
    context_text: str = "",
    bundle_path: Path | str | None = None,
    extra_instructions: str = "",
    structured_json: bool = False,
    lenses: Sequence[str] = ORTHOGONAL_REVIEW_LENSES,
) -> dict[str, str]:
    """Build prompts across all orthogonal truth-surface lenses for systematic multi-angle review."""
    return {
        lens: build_primed_review_prompt(
            lens,
            draft_text=draft_text,
            context_text=context_text,
            bundle_path=bundle_path,
            extra_instructions=extra_instructions,
            structured_json=structured_json,
        )
        for lens in lenses
    }


def build_orthogonal_critic_specs(
    provider: str,
    *,
    model: str | None = None,
    bundle_path: Path | str | None = None,
    allow_web_for_external: bool = True,
    allow_web_all: bool = False,
    timeout_s: int = 360,
    lenses: Sequence[str] = ORTHOGONAL_REVIEW_LENSES,
) -> list[CriticSpec]:
    """Create one fresh-context CriticSpec per orthogonal truth-surface lens.

    By default, enables live web search automatically for lenses marked `default_allow_web=True`
    (currently `claim_skeptic`) while keeping internal code/quarantine/cross-study lenses focused
    on workspace artifacts unless `allow_web_all=True`.
    """
    specs: list[CriticSpec] = []
    for lens in lenses:
        key = str(lens or "").strip().lower()
        if key not in PRIMED_REVIEW_LENSES:
            valid = ", ".join(sorted(PRIMED_REVIEW_LENSES))
            raise ValueError(f"Unknown primed review lens '{lens}'. Choose from: {valid}")
        spec = PRIMED_REVIEW_LENSES[key]
        instr = str(spec["priming_guidance"])
        if bundle_path is not None:
            instr = f"{instr}\nInspectable bundle path: {bundle_path}"
        lens_web = bool(allow_web_all or (allow_web_for_external and spec.get("default_allow_web", False)))
        specs.append(
            CriticSpec(
                name=f"{provider}-{key}",
                provider=provider,
                role=key,
                model=model,
                instructions=instr,
                allow_web=lens_web,
                timeout_s=timeout_s,
            )
        )
    return specs


def build_critic_prompt(
    draft_text: str,
    context_text: str,
    critic: CriticSpec,
) -> str:
    """Build an isolated, self-contained critique prompt (with optional web & link guidance)."""
    lens_guidance = PRIMED_REVIEW_LENSES.get(critic.role, {}).get("priming_guidance")
    role_guidance = (
        critic.instructions
        or ROLE_PROMPTS.get(critic.role)
        or lens_guidance
        or f"Act as an independent scientific reviewer focusing on: {critic.role}."
    )
    if critic.allow_web:
        web_guidance = (
            "LIVE WEB / LITERATURE SEARCH IS ENABLED AND REQUIRED for this review. "
            "You MUST actively execute live web searches (`WebSearch`/`WebFetch` or `web_search`) "
            "to verify recent literature, trials, surveillance tables, and pricing — do NOT answer "
            "external checks purely from memory. Every external source you cite MUST include a "
            "verbatim URL, DOI, or PMID retrieved during this session in `evidence_basis`. If live "
            "search fails or is unreachable, explicitly prefix `evidence_basis` with `UNVERIFIED_OFFLINE:` "
            "so the pipeline never mistakes memory guesses for verified external lookups."
        )
    else:
        web_guidance = (
            "CLOSED-CONTEXT MODE: Audit strictly against the GROUNDED CONTEXT and DRAFT "
            "below (do not fabricate external citations)."
        )

    return (
        f"You are an independent scientific reviewer ({critic.name}, role: {critic.role}).\n"
        f"{role_guidance}\n"
        f"{web_guidance}\n\n"
        "Review the DRAFT below against the GROUNDED CONTEXT. Do not assume the draft is right. "
        "Be concise, concrete, and cite exact numbers, logical steps (`link_ref`), or IDs.\n\n"
        "Return ONLY a JSON object inside a ```json fenced block with schema:\n"
        "{\n"
        '  "overall_reflection": "<optional 1-2 paragraph big-picture critique: are we asking the right question, missing a paradigm, or overly anchored on one framing?>",\n'
        '  "findings": [\n'
        "    {\n"
        '      "severity": "pivotal" | "non_pivotal",\n'
        '      "targets": ["<claim_id_or_study_id_or_fact_id_or_general>"],\n'
        '      "link_ref": "<optional specific derivation step or edge, e.g. C03:step-3 or F18->C13>",\n'
        '      "summary": "<one-sentence concrete defect, logical leap, omission, or counter-evidence>",\n'
        '      "evidence_basis": "<exact data/table/study/URL/DOI/PMID backing this critique>",\n'
        '      "suggested_fix": "<what should change, qualify, or downgrade>"\n'
        "    }\n"
        "  ],\n"
        '  "gaps_and_questions": [\n'
        "    {\n"
        '      "targets": ["<claim_id_or_general>"],\n'
        '      "kind": "gap" | "question" | "untested_mechanism" | "data_need",\n'
        '      "resolvability": "existing_data_lookup" | "in_silico_experiment" | "empirical_measurement",\n'
        '      "question": "<high-value open question, blind spot, or missing test/data>",\n'
        '      "why_it_matters": "<how answering this could change a decision or credence>",\n'
        '      "suggested_action": "<concrete study, data lookup, or modeling check>"\n'
        "    }\n"
        "  ]\n"
        "}\n"
        'If there are no issues in a list, return an empty array `[]`.\n\n'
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


def extract_review_payload(
    raw_text: str,
) -> tuple[list[dict[str, Any]] | None, list[dict[str, Any]], str | None]:
    """Strictly parse `{"findings": [...], "gaps_and_questions": [...]}` from critic output."""
    candidates: list[str] = []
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
            if not all(isinstance(x, dict) for x in items):
                return None, [], "malformed findings list (non-object element)"
            raw_gaps = parsed.get("gaps_and_questions")
            if raw_gaps is None:
                gaps: list[dict[str, Any]] = []
            elif isinstance(raw_gaps, list) and all(isinstance(x, dict) for x in raw_gaps):
                gaps = raw_gaps
            else:
                return None, [], "malformed gaps_and_questions list (expected list of objects)"
            return items, gaps, None

    return None, [], "no valid JSON `{\"findings\": [...]}` envelope found (truncated or non-JSON output)"


def extract_overall_reflection(raw_text: str) -> str:
    """Extract optional free-form `overall_reflection` essay from critic JSON output."""
    candidates: list[str] = []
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
        if isinstance(parsed, dict) and isinstance(parsed.get("overall_reflection"), str):
            return parsed["overall_reflection"].strip()
    return ""


def extract_findings(raw_text: str) -> tuple[list[dict[str, Any]] | None, str | None]:
    """Backwards-compatible strict findings extractor."""
    findings, _, err = extract_review_payload(raw_text)
    return findings, err


def _normalize_severity(raw: Any) -> str:
    s = str(raw if raw is not None else "non_pivotal").strip().lower().replace("-", "_").replace(" ", "_")
    if s in ("non_pivotal", "not_pivotal", "minor", "low"):
        return "non_pivotal"
    if s in ("pivotal", "critical", "high", "pivotal_direction", "pivotal_magnitude"):
        return "pivotal"
    raise ValueError(f"Unrecognized critique severity: {raw!r}")


def _normalize_targets(raw_targets: Any) -> list[str]:
    if raw_targets is None:
        return ["general"]
    if isinstance(raw_targets, str):
        return [raw_targets.strip()] if raw_targets.strip() else ["general"]
    return [str(t).strip() for t in raw_targets if t is not None and str(t).strip()] or ["general"]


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


def _build_cli_command(critic: CriticSpec) -> list[str]:
    """Construct exact CLI argv for claude, codex, or gemini respecting `allow_web`."""
    provider = critic.provider.lower()
    if provider == "claude":
        if critic.allow_web:
            cmd = [
                "claude",
                "--print",
                "--permission-mode=bypassPermissions",
                "--tools=WebSearch,WebFetch",
                "--allowedTools=WebSearch,WebFetch",
                "--disallowedTools=Write,Edit,Bash,Read,Glob,Grep",
                "--output-format",
                "text",
                "--no-session-persistence",
            ]
        else:
            cmd = [
                "claude",
                "--print",
                "--permission-mode=bypassPermissions",
                "--tools=",
                "--disallowedTools=Write,Edit,Bash,WebFetch,WebSearch,Read,Glob,Grep",
                "--output-format",
                "text",
                "--no-session-persistence",
            ]
        if critic.model:
            cmd += ["--model", critic.model]
        cmd.append("--")
        return cmd

    if provider == "codex":
        cmd = ["codex"]
        if critic.allow_web:
            cmd.append("--search")
        cmd += [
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
        return cmd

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
        return cmd

    raise ValueError(f"Unsupported CLI provider: '{critic.provider}'")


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

    if provider in ("claude", "gemini"):
        return _run_cli_subprocess(_build_cli_command(critic), prompt, critic.timeout_s)

    if provider == "codex":
        raw = _run_cli_subprocess(_build_cli_command(critic), prompt, critic.timeout_s)
        text, err = parse_codex_jsonl(raw)
        if err:
            raise RuntimeError(err)
        return text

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
            model=critic.model or "claude-sonnet-4-6",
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
            findings, raw_gaps, parse_err = extract_review_payload(raw)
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
                targets = _normalize_targets(f.get("targets"))
                link_ref = str(f.get("link_ref") or "").strip() or None
                sig_payload = f"{spec.provider}|{spec.role}|{','.join(sorted(targets))}|{link_ref or ''}|{summary}"
                sig = hashlib.sha256(sig_payload.encode("utf-8")).hexdigest()[:8]
                item: dict[str, Any] = {
                    "critique_id": f"CR-{spec.provider}-{sig}",
                    "author": spec.name,
                    "author_type": "ai_agent",
                    "provider": spec.provider,
                    "model": spec.model,
                    "role": spec.role,
                    "web_enabled": spec.allow_web,
                    "severity": sev,
                    "status": "open",
                    "targets": targets,
                    "summary": summary,
                    "evidence_basis": str(f.get("evidence_basis") or "").strip(),
                    "suggested_fix": str(f.get("suggested_fix") or "").strip(),
                }
                if link_ref:
                    item["link_ref"] = link_ref
                normalized.append(item)

            norm_gaps: list[dict[str, Any]] = []
            for g in raw_gaps:
                qtext = str(g.get("question") or g.get("text") or g.get("summary") or "").strip()
                if not qtext:
                    continue
                targets = _normalize_targets(g.get("targets"))
                raw_kind = str(g.get("kind") or "question").strip().lower().replace("-", "_").replace(" ", "_")
                kind = raw_kind if raw_kind in _VALID_QUESTION_KINDS else "question"
                qsig = hashlib.sha256(
                    f"{spec.provider}|{spec.role}|{','.join(sorted(targets))}|{qtext}".encode("utf-8")
                ).hexdigest()[:8]
                gap_entry: dict[str, Any] = {
                    "note_id": f"Q-{spec.provider}-{qsig}",
                    "author": spec.name,
                    "author_type": "ai_agent",
                    "provider": spec.provider,
                    "role": spec.role,
                    "kind": kind,
                    "targets": targets,
                    "text": qtext,
                    "why_it_matters": str(g.get("why_it_matters") or "").strip(),
                    "suggested_action": str(g.get("suggested_action") or "").strip(),
                }
                raw_res = str(g.get("resolvability") or "").strip().lower().replace("-", "_").replace(" ", "_")
                if raw_res in _VALID_RESOLVABILITY:
                    gap_entry["resolvability"] = raw_res
                norm_gaps.append(gap_entry)

            return CriticResult(
                critic=spec,
                ok=True,
                raw_text=raw,
                findings=normalized,
                gaps_and_questions=norm_gaps,
                overall_reflection=extract_overall_reflection(raw),
            )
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


def _atomic_ratchet_merge(
    path: Path,
    section: str,
    id_field: str,
    new_items: Sequence[dict[str, Any]],
) -> dict[str, int]:
    doc: dict[str, Any] = {}
    existing: list[dict[str, Any]] = []
    if path.exists():
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            doc = dict(raw)
            existing = list(raw.get(section) or [])
        elif isinstance(raw, list):
            existing = list(raw)
        elif raw is not None:
            raise ValueError(f"{path}: unexpected YAML structure for {section} file")

    seen_ids = {str(item.get(id_field)) for item in existing}
    added = 0
    for item in new_items:
        iid = str(item[id_field])
        if iid in seen_ids:
            continue
        existing.append(item)
        seen_ids.add(iid)
        added += 1

    doc[section] = existing
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(
        yaml.safe_dump(doc, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    os.replace(tmp_path, path)
    return {"added": added, "total": len(existing)}


def merge_critiques_yaml(
    critiques_path: Path | str,
    panel_results: Sequence[CriticResult],
) -> dict[str, int]:
    """Atomically ratchet-append newly found critiques while preserving unrelated YAML keys."""
    items = [f for res in panel_results if res.ok for f in res.findings]
    return _atomic_ratchet_merge(Path(critiques_path), "critiques", "critique_id", items)


def merge_notes_yaml(
    notes_path: Path | str,
    panel_results: Sequence[CriticResult],
) -> dict[str, int]:
    """Atomically ratchet-append surfaced gaps & open questions into `notes.yaml`."""
    items = [q for res in panel_results if res.ok for q in res.gaps_and_questions]
    return _atomic_ratchet_merge(Path(notes_path), "notes", "note_id", items)


NATO_REVIEWER_ALIASES: tuple[str, ...] = (
    "alfa",
    "bravo",
    "charlie",
    "delta",
    "echo",
    "foxtrot",
    "golf",
    "hotel",
    "india",
    "juliet",
    "kilo",
    "lima",
)

_CONCERN_STOPWORDS = frozenset(
    {
        "about", "after", "against", "also", "been", "being", "between", "both",
        "claim", "claims", "could", "does", "draft", "from", "have", "into",
        "model", "models", "more", "must", "only", "other", "over", "report",
        "should", "study", "studies", "than", "that", "their", "them", "these",
        "this", "those", "under", "using", "very", "what", "when", "where",
        "which", "while", "with", "without", "would",
    }
)


def _nato_alias(index: int) -> str:
    if index < len(NATO_REVIEWER_ALIASES):
        return NATO_REVIEWER_ALIASES[index]
    return f"reviewer_{index + 1}"


def _serialize_review_entry(label: str, res: CriticResult) -> dict[str, Any]:
    clean_findings: list[dict[str, Any]] = []
    for f in res.findings:
        clean_findings.append(
            {
                "severity": f.get("severity"),
                "targets": _normalize_targets(f.get("targets")),
                "summary": f.get("summary"),
                "evidence_basis": f.get("evidence_basis", ""),
                "suggested_fix": f.get("suggested_fix", ""),
                **({"link_ref": f["link_ref"]} if f.get("link_ref") else {}),
            }
        )
    return {
        "reviewer": label,
        "ok": res.ok,
        "overall_reflection": res.overall_reflection,
        "findings": clean_findings,
        "gaps_and_questions": [
            {
                "kind": g.get("kind"),
                "targets": _normalize_targets(g.get("targets")),
                "text": g.get("text"),
                "why_it_matters": g.get("why_it_matters", ""),
            }
            for g in res.gaps_and_questions
        ],
    }


def blind_review_panel(
    panel_results: Sequence[CriticResult],
    *,
    shuffle_seed: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, str]]]:
    """Strip provider/model/critic names and relabel reviewers with neutral NATO phonetic aliases.

    Returns `(blinded_reviews, alias_map)` where `alias_map[alias]` records the original
    critic name, provider, model, and role for post-synthesis unblinding.
    """
    indices = list(range(len(panel_results)))
    if shuffle_seed is not None:
        random.Random(shuffle_seed).shuffle(indices)

    blinded: list[dict[str, Any]] = []
    alias_map: dict[str, dict[str, str]] = {}
    for pos, orig_idx in enumerate(indices):
        res = panel_results[orig_idx]
        alias = _nato_alias(pos)
        alias_map[alias] = {
            "name": res.critic.name,
            "provider": res.critic.provider,
            "model": str(res.critic.model or ""),
            "role": res.critic.role,
        }
        blinded.append(_serialize_review_entry(alias, res))
    return blinded, alias_map


def build_meta_review_prompt(
    panel_results: Sequence[CriticResult],
    *,
    blind: bool = True,
    shuffle_seed: int | None = None,
) -> tuple[str, dict[str, dict[str, str]]]:
    """Build a meta-synthesis prompt over multi-reviewer outputs (NATO-blinded by default).

    Returns `(prompt_text, alias_map)`. Both `blind=True` and `blind=False` serialize identical
    fields and honor `shuffle_seed` for strict A/B label-flip parity.
    """
    if blind:
        entries, alias_map = blind_review_panel(panel_results, shuffle_seed=shuffle_seed)
        reviewer_labels = [e["reviewer"] for e in entries]
    else:
        indices = list(range(len(panel_results)))
        if shuffle_seed is not None:
            random.Random(shuffle_seed).shuffle(indices)
        entries = []
        alias_map = {}
        seen_labels: dict[str, int] = {}
        for orig_idx in indices:
            res = panel_results[orig_idx]
            base_label = f"{res.critic.name} ({res.critic.provider}/{res.critic.model or 'default'})"
            count = seen_labels.get(base_label, 0) + 1
            seen_labels[base_label] = count
            label = base_label if count == 1 else f"{base_label} #{count}"
            alias_map[label] = {
                "name": res.critic.name,
                "provider": res.critic.provider,
                "model": str(res.critic.model or ""),
                "role": res.critic.role,
            }
            entries.append(_serialize_review_entry(label, res))
        reviewer_labels = [e["reviewer"] for e in entries]

    reviews_blob = json.dumps(entries, indent=2)
    labels_json = ", ".join(f'"{lbl}": true/false' for lbl in reviewer_labels)
    prompt = (
        "You are an impartial scientific meta-reviewer synthesizing independent peer reviews.\n"
        "Judge every finding strictly on the strength of its evidence, arithmetic, and code/source "
        "receipts — NEVER by reviewer identity or stylistic confidence.\n\n"
        "Tasks:\n"
        "1. Merge duplicate concerns raised by multiple reviewers into single canonical items.\n"
        "2. Preserve high-evidence catches raised by only ONE reviewer (a unique valid catch is "
        "often the highest-value finding; do not wash it out by majority vote).\n"
        "3. Reject unsupported or weak complaints with a brief evidence-based reason.\n\n"
        "Return a concise meta-summary followed by ONE fenced ```json block with this exact schema:\n"
        "```json\n"
        "{\n"
        '  "concerns_matrix": [\n'
        "    {\n"
        '      "concern": "Concise statement of the distinct issue",\n'
        '      "severity": "pivotal" | "non_pivotal",\n'
        '      "verdict": "retain" | "reject",\n'
        f'      "reviewers": {{{labels_json}}},\n'
        '      "rationale": "One-sentence evidence basis for verdict"\n'
        "    }\n"
        "  ]\n"
        "}\n"
        "```\n\n"
        f"=== INDEPENDENT REVIEWS ===\n{reviews_blob}\n"
    )
    return prompt, alias_map


def _concern_tokens(finding: dict[str, Any]) -> set[str]:
    text = f"{finding.get('summary', '')} {finding.get('evidence_basis', '')}".lower()
    return {
        t
        for t in re.findall(r"[a-z0-9_]{3,}", text)
        if t not in _CONCERN_STOPWORDS
    }


def build_concerns_matrix(
    panel_results: Sequence[CriticResult],
    *,
    use_aliases: bool = False,
    similarity_threshold: float = 0.32,
) -> dict[str, Any]:
    """Deterministically group findings across reviewers into a boolean `concerns × reviewers` matrix."""
    labels: list[str] = []
    reviewer_ok: dict[str, bool] = {}
    alias_map: dict[str, dict[str, str]] = {}
    seen_names: dict[str, int] = {}
    for idx, res in enumerate(panel_results):
        if use_aliases:
            lbl = _nato_alias(idx)
        else:
            base = res.critic.name
            cnt = seen_names.get(base, 0) + 1
            seen_names[base] = cnt
            lbl = base if cnt == 1 else f"{base}#{cnt}"
        labels.append(lbl)
        reviewer_ok[lbl] = bool(res.ok)
        alias_map[lbl] = {
            "name": res.critic.name,
            "provider": res.critic.provider,
            "model": str(res.critic.model or ""),
            "role": res.critic.role,
        }

    clusters: list[dict[str, Any]] = []
    for lbl, res in zip(labels, panel_results):
        if not res.ok:
            continue
        for f in res.findings:
            toks = _concern_tokens(f)
            targets = set(_normalize_targets(f.get("targets")))
            sev = _normalize_severity(f.get("severity"))
            best_idx = -1
            best_score = 0.0
            for ci, cl in enumerate(clusters):
                # Never collapse two distinct findings from the same reviewer into one row
                if cl["reviewers"].get(lbl) is True:
                    continue
                if targets != {"general"} and cl["targets"] != {"general"} and not (targets & cl["targets"]):
                    continue
                union = toks | cl["tokens"]
                if not union:
                    continue
                sim = len(toks & cl["tokens"]) / len(union)
                if sim >= similarity_threshold and sim > best_score:
                    best_score = sim
                    best_idx = ci
            if best_idx >= 0:
                cl = clusters[best_idx]
                cl["reviewers"][lbl] = True
                cl["tokens"] |= toks
                merged_targets = (cl["targets"] | targets) - {"general"}
                cl["targets"] = merged_targets or {"general"}
                if sev == "pivotal":
                    cl["severity"] = "pivotal"
            else:
                rev_flags: dict[str, bool | None] = {
                    r_lbl: (True if r_lbl == lbl else (False if reviewer_ok[r_lbl] else None))
                    for r_lbl in labels
                }
                clusters.append(
                    {
                        "concern": str(f.get("summary") or "").strip(),
                        "severity": sev,
                        "targets": set(targets),
                        "reviewers": rev_flags,
                        "tokens": set(toks),
                    }
                )

    rows: list[dict[str, Any]] = []
    for cl in clusters:
        n_flagged = sum(1 for v in cl["reviewers"].values() if v is True)
        rows.append(
            {
                "concern": cl["concern"],
                "severity": cl["severity"],
                "targets": sorted(cl["targets"]),
                "reviewers": cl["reviewers"],
                "n_flagged": n_flagged,
            }
        )
    rows.sort(key=lambda r: (0 if r["severity"] == "pivotal" else 1, -r["n_flagged"], r["concern"].lower()))
    return {
        "reviewers": labels,
        "reviewer_ok": reviewer_ok,
        "alias_map": alias_map,
        "concerns": rows,
    }


def format_concerns_matrix_markdown(matrix: dict[str, Any]) -> str:
    """Render a `build_concerns_matrix` dict as a compact Markdown table."""
    reviewers = list(matrix.get("reviewers") or [])
    concerns = list(matrix.get("concerns") or [])
    if not concerns or not reviewers:
        return ""
    header = "| Concern | Severity | Targets | " + " | ".join(reviewers) + " |"
    sep = "| --- | --- | --- | " + " | ".join(["---"] * len(reviewers)) + " |"
    lines = [header, sep]
    for row in concerns:
        concern_txt = str(row["concern"]).replace("\n", " ").replace("|", "\\|")
        if len(concern_txt) > 120:
            concern_txt = concern_txt[:117] + "..."
        tgts = ", ".join(row.get("targets") or ["general"]).replace("|", "\\|")
        marks = []
        for r in reviewers:
            val = row["reviewers"].get(r)
            marks.append("✓" if val is True else ("ERR" if val is None else "—"))
        lines.append(f"| {concern_txt} | {row['severity']} | {tgts} | " + " | ".join(marks) + " |")
    return "\n".join(lines)


def format_review_digest(
    panel_results: Sequence[CriticResult],
    *,
    include_concerns_matrix: bool = True,
    blind_matrix: bool = False,
) -> str:
    """Render a concise Markdown digest of independent multi-model critiques & open questions."""
    lines = ["# Independent Multi-Model Review Digest", ""]
    if include_concerns_matrix and len(panel_results) >= 2:
        matrix = build_concerns_matrix(panel_results, use_aliases=blind_matrix)
        md_tbl = format_concerns_matrix_markdown(matrix)
        if md_tbl:
            lines.append("## Cross-Reviewer Concerns Matrix")
            lines.append("")
            lines.append(md_tbl)
            lines.append("")
    for res in panel_results:
        mode = "web-enabled" if res.critic.allow_web else "closed-context"
        header = f"## {res.critic.name} (`{res.critic.provider}` · role: `{res.critic.role}` · {mode})"
        lines.append(header)
        if not res.ok:
            lines.append(f"- **ERROR:** {res.error}")
            lines.append("")
            continue
        if res.overall_reflection:
            lines.append(f"> **Big-Picture Reflection:** {res.overall_reflection}")
            lines.append("")
        if not res.findings:
            lines.append("- No substantive defects flagged.")
        else:
            for f in res.findings:
                targets = ", ".join(f["targets"]) if f["targets"] else "general"
                link_tag = f" · link `{f['link_ref']}`" if f.get("link_ref") else ""
                lines.append(
                    f"- **[{f['severity'].upper()}] `{f['critique_id']}`** ({targets}{link_tag}): {f['summary']}"
                )
                if f.get("evidence_basis"):
                    lines.append(f"  - *Basis:* {f['evidence_basis']}")
                if f.get("suggested_fix"):
                    lines.append(f"  - *Fix:* {f['suggested_fix']}")
        if res.gaps_and_questions:
            lines.append("")
            lines.append("### Gaps, Blind Spots & Open Questions")
            for g in res.gaps_and_questions:
                targets = ", ".join(g["targets"]) if g["targets"] else "general"
                lines.append(
                    f"- **[{str(g.get('kind', 'question')).upper()}] `{g['note_id']}`** ({targets}): {g['text']}"
                )
                if g.get("why_it_matters"):
                    lines.append(f"  - *Why it matters:* {g['why_it_matters']}")
                if g.get("suggested_action"):
                    lines.append(f"  - *Suggested action:* {g['suggested_action']}")
        lines.append("")
    return "\n".join(lines).strip() + "\n"
