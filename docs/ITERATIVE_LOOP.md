# Iterative Investigative Loop (`exoskeleton iterate` — Hybrid C+D)

`exoskeleton iterate` is the core multi-LLM verification loop introduced in `v1.0.0`. Instead of repeatedly asking an LLM to "critique and rewrite" prose, it combines **cross-provider closed-context triage**, **parallel read-only code & data forensics**, **receipt-preserving structured YAML patching**, and a **fresh read-only Gatekeeper**.

---

## 1. Why Hybrid C+D? (Empirical Benchmark Basis)

During development, we ran a strictly blinded 4-architecture benchmark starting from an identical flawed multi-study interim draft, prior baseline, deterministic audit JSON, and 13 raw computational study directories (containing real code-level accounting bugs, transcription errors, scale confusions, and unverified figures). An independent anonymized blind judge scored all 4 architectures on a 10-point ground-truth rubric plus regression safety:

| Rank | Architecture Tested | Blind Score | End-to-End Time | Key Empirical Finding |
|---:|---|---:|---:|---|
| **1** | **Arm C:** Triage → Parallel Read-Only Micro-Investigators → Patch → Read-Only Verifier | **7.0 / 10** | **~10.3 min** *(fastest)* | Broadest accurate reconciliation across quantitative, clinical, and code checks; parallel micro-investigators cut wall time while inspecting exact `model/*.py` lines. |
| **2** | **Arm D:** Unconstrained Parallel Read-Only Specialists (Code / Quant / Logic) → Synthesize → Read-Only Gatekeeper | **6.0 / 10** | **~12.1 min** | Deepest unconstrained code bug hunting (caught silent double-discounting bugs triage never suspected) **and** proved a Round-2 Gatekeeper catches & retracts Round-1 specialist false positives. |
| **3** | **Arm B:** Cross-Provider Closed-Context Text Loop (2 rounds, no file/code access) | **5.0 / 10** | **~11.1 min** | Strong on transcription drift and unit/specificity math, but structurally blind to raw code/table artifacts (`0` on code-level bugs) and introduced accounting regressions. |
| **4** | **Arm A:** Same-Model Prose-Only Self-Refine (2 rounds, no baseline, no files) | **0.0 / 10** | **~12.8 min** *(slowest)* | **Failure funnel in action:** missed every real defect *and* hallucinated false bugs (inventing geographic reclassifications and misreading `null` diagnostics as crashes). |

### Four Concrete Lessons Baked Into `iterate.py`

1. **Never use same-model prose self-refinement.** Without external ground truth or read-only file access, self-critique loops hallucinate errors while burning the most time.
2. **Pair targeted triage tickets (Arm C) with one unconstrained wild-card hunter (Arm D).** Triage guarantees broad checklist coverage across claims; the wild-card hunter catches silent code/costing bugs (e.g., double-applied factors or unbilled population flows) that triage cannot see from summaries alone.
3. **Eliminate "Compression Drop" via structured claim patching.** Even when Round-1 investigators found exact `file:line` bugs in Arms B and C, full-prose rewriters quietly compressed verified receipts out of the final draft. `iterate.py` assigns deterministic `receipt_id`s and patches structured YAML claim fields instead of rewriting prose, with a Python check (`find_dropped_receipts`) catching any silent omission.
4. **Always close with a fresh read-only Gatekeeper.** In Arm D, a Round-1 specialist misread gross vs. net cash lines in a model script; the fresh Round-2 Gatekeeper opened the raw file, falsified the specialist's claim, and retracted it before finalization.

---

## 2. The Four Stages of `Hybrid C+D`

```mermaid
sequenceDiagram
    participant L as Local YAML Ledger
    participant S1a as Stage 1a: Triage (Closed-Context)
    participant S1b as Stage 1b: Parallel Read-Only Team
    participant Py as Deterministic Receipt Audit
    participant S1c as Stage 1c: Structured Patch Proposer
    participant S2 as Stage 2: Read-Only Gatekeeper
    participant Val as validate_ledger()

    L->>S1a: Ledger + audit JSON + prior baseline + draft
    S1a-->>Py: direct_fixes (R-D*) + up to 4 tickets (T1..Tk)
    par Parallel Read-Only Sandboxes (studies_root)
        S1a->>S1b: Targeted Micro-Investigators (T1..Tk)
        S1a->>S1b: Wild-Card Code/Data Bug Hunter (W1)
    end
    S1b-->>Py: Verified findings with file:line receipts (R-T*, R-W1*)
    Py->>S1c: Numbered receipt bundle + current YAML ledger
    S1c-->>Py: claim_patches, new_critiques, updates, explicit rejections
    Py->>Py: find_dropped_receipts() flags any omitted receipt_id
    Py->>S2: Proposed patches + dropped_receipt_ids + touched claims
    S2->>S2: Inspect raw studies_root read-only (<=16 cmds)
    S2-->>Val: approve / revise / reject / restore verdicts
    Val->>L: Atomic YAML commit (only with --apply AND 0 errors)
```

### Stage 1a — Cross-Provider Closed-Context Triage
- **Default provider:** `codex` (isolated empty temporary directory; cannot read or mutate project files).
- **Inputs:** Current YAML ledger, plus optional `--studies-audit`, `--prior-baseline`, and `--draft`.
- **Outputs:**
  - `direct_fixes` (`R-D1..R-Dn`): transcription, arithmetic, unit, scale, and quarantine errors verifiable directly from supplied inputs.
  - `tickets` (`T1..Tk`, default max `4`): focused forensic questions requiring raw code/table inspection — explicitly triggered by `>3×` cross-study divergences (checking treated-pool vs. billed-flow mismatches and post-freeze shortcuts), suspicious magnitudes, or quarantined figures leaking into headline claims.

### Stage 1b — Parallel Read-Only Investigation Fan-Out
- **Default provider:** `codex` executed with `--sandbox read-only` rooted at `studies_root` (when using `claude`, `--disallowedTools=Write,Edit,Bash,WebFetch,WebSearch` restricts it strictly to `Read,Glob,Grep`).
- **Workers run concurrently** via `ThreadPoolExecutor`:
  - **Targeted Micro-Investigators (`T1..Tk`):** One focused worker per triage ticket, budgeted to `~12` targeted read/grep operations.
  - **Wild-Card Code & Data Hunter (`W1`, disable via `--no-wildcard`):** Unconstrained bug hunter scanning `model/*.py`, `output/*.csv`, and `output/report.md` for silent double-counting, operator-split shortcuts, sign inversions, estimand mismatches, and withheld regime flips.
- **Receipt discipline:** Every finding gets a deterministic `receipt_id` (`R-T1-1`, `R-W1-1`, etc.) and must cite a concrete `relative/path:Lstart-Lend` or exact CSV row. Findings whose ticket returned `status: "refuted"` are automatically excluded.

### Stage 1c — Structured Claim-Level Patch Proposal
- **Default provider:** `claude` (`claude-sonnet-4-6`, cross-provider to Stage 1a/1b, closed-context).
- **Strict accounting:** Every `receipt_id` from Stage 1a and Stage 1b must appear either inside `receipt_ids` on a proposed patch (`claim_patches`, `new_critiques`, `critique_updates`, `new_notes`) OR inside `explicitly_rejected` with a written reason.
- **Deterministic drop audit:** Python immediately runs `find_dropped_receipts(evidence_bundle, proposal)`. Any silently omitted receipt is flagged and forwarded directly to Stage 2.

### Stage 2 — Fresh Read-Only Anti-Failure-Funnel Gatekeeper
- **Default provider:** `codex` (`--sandbox read-only` rooted at `studies_root`, budgeted to `~16` targeted checks).
- **Four mandatory checks:**
  1. **False-Positive Retraction:** Verifies proposed numbers, code-line claims, gross-vs-net accounting, and units directly against raw files; sets `verdict: "reject"` or `"revise"` (with `revised_fields` and exact `file:line` refutation receipt) whenever a Stage-1 investigator misread a source.
  2. **Compression-Drop Recovery:** Inspects `dropped_receipt_ids` and emits `restored_patches` for any consequential dropped finding.
  3. **Anti-Regression Guard:** Verifies untouched primary anchors remain intact, quarantined estimates are not promoted, and no `high_confidence` claim sits over an unresolved pivotal critique.
  4. **Residual Risk Sign-Off:** Emits `overall_verdict` (`pass` | `pass_with_revisions` | `needs_attention`) plus optional `residual_risks`.

---

## 3. Safety, Dry-Run Default & Checkpointing

### Non-Destructive Dry-Run by Default
Running `exoskeleton iterate` without `--apply` **never modifies `ledger_dir`**. It still validates the full gatekept patch plan in memory via `validate_ledger()` and writes:

```text
<out_dir>/
├── checkpoints/
│   ├── r1_stage1a_triage.json
│   ├── r1_stage1b_T1.json
│   ├── ...
│   ├── r1_stage1b_W1_wildcard.json
│   ├── r1_stage1c_patch_proposal.json
│   └── r1_stage2_gatekeeper.json
├── final_patch_plan.json    # Complete machine-readable verdicts, receipts & timings
└── ITERATION_REPORT.md      # Scannable human review report (tickets, receipts, retractions, patches)
```

### Atomic Validation Gate on `--apply`
Inspect `ITERATION_REPORT.md` first, then re-run the exact same command with `--apply`:
- Because checkpoint resume is **enabled by default** (`resume=True`), re-running with `--apply` executes **zero additional LLM calls** and immediately validates + commits the already-gatekept patch plan!
- Before touching any file on disk, `apply_patch_plan_to_ledger()` builds a deep copy of the ledger, rejects unknown `claim_id` / `critique_id` targets, preserves untouched YAML keys, appends `iteration_receipts` provenance, and runs `validate_ledger()`.
- If `validate_ledger()` reports **even one error**, disk files remain completely untouched and the CLI exits with code `1`.
- When validation passes, `claims.yaml`, `critiques.yaml`, and `notes.yaml` are updated atomically via temp-file + `os.replace()`.

### Multi-Round Execution (`--max-rounds 2`)
By default `max_rounds=1` (sufficient for most synthesis passes). When `--max-rounds 2` is passed, Round 2 executes **only if** Round 1's Gatekeeper returns `overall_verdict: "needs_attention"` with non-empty `residual_risks` — feeding those residual risks directly into Round 2's Stage 1a Triage prompt.

---

## 4. Usage Examples

### Standard Dry-Run Review + Inspect + Zero-Cost Apply
```bash
# Step 1: Run Hybrid C+D in safe dry-run mode (checkpoints every stage)
exoskeleton iterate /path/to/ledger /path/to/studies_root /path/to/derived/iter_v3 \
  --studies-audit /path/to/derived/studies_audit.json \
  --prior-baseline /path/to/releases/v2/READOUT_BRIEF_v2.md \
  --draft /path/to/working_draft.md

# Step 2: Inspect human-readable report & gatekeeper retractions
cat /path/to/derived/iter_v3/ITERATION_REPORT.md

# Step 3: Commit validated patches atomically (resumes from checkpoints -> 0 new LLM calls!)
exoskeleton iterate /path/to/ledger /path/to/studies_root /path/to/derived/iter_v3 \
  --studies-audit /path/to/derived/studies_audit.json \
  --prior-baseline /path/to/releases/v2/READOUT_BRIEF_v2.md \
  --draft /path/to/working_draft.md \
  --apply
```

### Python API Example
```python
from exoskeleton import IterateConfig, run_hybrid_iteration

cfg = IterateConfig(
    triage_provider="codex",
    investigator_provider="codex",
    patcher_provider="claude",
    gatekeeper_provider="codex",
    max_tickets=4,
    include_wildcard=True,
    max_rounds=1,
    apply=False,
)

result = run_hybrid_iteration(
    ledger_dir="/path/to/ledger",
    studies_root="/path/to/studies_root",
    out_dir="/path/to/derived/iter_v3",
    config=cfg,
    studies_audit_path="/path/to/derived/studies_audit.json",
    prior_baseline_path="/path/to/releases/v2/READOUT_BRIEF_v2.md",
)
print(result.overall_verdict, result.approved_patches, result.rejected_patches)
```
