# Adaptive Hybrid Campaign Agent — PRD & Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a configurable, reproducible Gemini-powered hybrid campaign allocation agent and independent 500-case evaluator that generates `output.csv`, `code/evaluation/evaluation.md`, `code/evaluation/usage_report.md`, and scored traces for HackerRank Orchestrate December 2026 ("Are the Campaigns Working?").

**Architecture:** A deterministic Python Evidence & Accountant Engine enforces `as_of` cutoffs, snapshot deduplication, pooling, guardrails, and budget/capacity caps across all 8 SQLite databases. A single-loop Gemini Strategist Agent handles simple cases in 1 LLM call using a fast model, with callable tools for the Accountant (`solve_allocation`), Test Feasibility Calculator, Math Scratchpad, Peer Lookup, and a one-time cached Multimodal Media Inspector (covering all 88 assets: 60 JPGs + 28 MP4s). A zero-cost Deterministic Verifier checks every output and automatically escalates failing or high-risk cases to a stronger configurable model for repair, while an Independent Evaluator replays ground-truth checks + selective LLM rubric grading across all 500 traces.

**Tech Stack:** Python 3.14, `sqlite3` (stdlib), `google-genai` (Google AI Studio API), `pydantic>=2.0`, `python-dotenv`, `pytest` (dev/tests).

**Spec:** `docs/ideas/adaptive-hybrid-campaign-agent.md`

---

## Global Constraints

- Entry command `python3 code/main.py` MUST read inputs from `dataset/` (never modifying `dataset/`) and write valid UTF-8, LF-ended `output.csv` at the repository root.
- Exact `output.csv` header: `case_id,allocations_json,unallocated_budget_usd,decision_metrics_json,creative_recommendations_json,comparisons_json,evidence_refs_json,rationale`.
- Exact row count: 500 data rows matching every `case_id` in `dataset/marketing_requests.csv` (one row per request, compact single-line JSON arrays `[]` in every `*_json` column, JSON `null` for pending/undefined, numeric `0` for confirmed zero).
- Strict temporal cutoff `as_of`: no evidence with `delivery_date > as_of`, `reported_on > as_of`, or `effective_on > as_of` may influence any decision or citation.
- `unallocated_budget_usd` is computed from rollout allocations alone (`budget_usd - sum(allocation_usd)`). Proposed test costs never reduce `unallocated_budget_usd`.
- Every stage's Gemini model MUST be independently configurable via environment variables (`MEDIA_MODEL`, `FAST_MODEL`, `STRONG_MODEL`, `EVAL_MODEL`, `EXTRACTOR_MODEL`) with zero hardcoded API keys.
- Never edit `output.csv` by hand or post-patch individual rows; fix code and rerun `python3 code/main.py`.
- Keep `dataset/`, `.env`, virtual environments, and caches out of `code.zip`; runtime rebuilds media cache automatically if missing.
- Keep `log.txt` updated at the repo root and keep `docs/`, `log.txt`, and submission archives out of `code.zip`.

---

## PRD: Complete Edge-Case Matrix & 6-Variation Extension Map

### Confirmed Dataset Edge Cases (Must Handle Deterministically or Explicitly)

| # | Category | Confirmed Trap in `dataset/` | Required Behavior |
|---|---|---|---|
| 1 | Temporal Snapshots | `outcome_reports` (167 multi-snapshot pairs) & `secondary_reports` (76 multi-snapshot pairs) contain revised counts and `null -> 0` settlements | Select ONLY the latest row per `(delivery_id, event/metric)` where `reported_on <= as_of`. Never `SUM` snapshots. |
| 2 | Dual-Date Limits | `ad_limits` (194 multi-row pairs) has both `reported_on` and `effective_on` (e.g., future restock reported early) | Filter `reported_on <= as_of AND effective_on <= as_of`; pick latest `effective_on`, tie-break latest `reported_on`. |
| 3 | Review Windows | `secondary_reports.window_days` spans `{2,3,4,5,6,7,8}` | Compare against campaign brief's required review window; flag shorter settled windows as `partial_window` where applicable. |
| 4 | Null vs Zero vs Unavailable | Pending rows have `count=NULL`/`numerator=NULL` + `settles_on`; settled zeros have `0`; `outcomes=0` yields undefined CPA | `pending` -> `value: null, meets_limit: null`; settled zero -> `value: 0`; zero denominator/outcomes -> `status: "unavailable", value: null`. Never fund non-confirmed or failing ads. |
| 5 | 3 Objectives | `cost_per_outcome` (418), `net_value` (52), `max_confirmed_outcomes` (30) | `cost_per_outcome`: minimize `spend/outcomes`. `net_value`: `outcomes*(outcome_value_usd - incentive_cost_usd) - spend_usd`, never fund `net_value <= 0`. `max_confirmed_outcomes`: maximize confirmed outcomes/spend (calibrate exact tie-breaking on `case_03` & all 37 samples). |
| 6 | Double Caps & Zero Budget | `case_scopes.max_spend_usd`, `ad_limits.max_spend_usd`, `ad_limits.remaining_capacity`, plus `budget_usd == 0` (`case_34`) or all-blocked (`case_13`) | Cap each `(ad_id, scope_id)` by `min(scope_cap, ad_cap, capacity_cap_usd)` AND cap total spend per `scope_id` by `scope.max_spend_usd`. Allow `allocations_json = []`. |
| 7 | Multi-Delivery Pooling | 10 `(scope_id, ad_id)` pairs and multi-delivery A/B arms have >1 delivery | Pool raw totals: `sum(spend)/sum(outcomes)` and `sum(numerator)/sum(denominator)`. Never average rates. |
| 8 | City Collisions & Languages | Same city with 2 scopes (`eligible=1` vs `eligible=0`, `case_02`); 22 audience languages in `case_scopes` | Always key by `scope_id`, never city name. Detect copy language vs. `case_scopes.language`. |
| 9 | Hidden Prose in `ad_limits.reason` | Test pricing, setup fees, daily assignment capacity, review days, and creative/market disqualifiers appear in `ad_limits.reason` | Pass full active `ad_limits.reason` text into the Evidence Dossier and Verifier smell-tests. |
| 10 | Test Feasibility (~210/500 cases) | Arm media cost + one-time setup fees; delivery days `ceil(req/daily)` + review days from day 0 start date | Compute deterministically via `calc_test_feasibility` tool; emit `estimated_cost_usd`, `available_for_test_usd`, `fits_budget`, and `fits_deadline` (when deadline given). |
| 11 | Video Timestamps & Images (~205/500) | 28 MP4s + 60 JPGs + `video_segment_metrics.sqlite` (CTA clicks per 100 playbacks) | Inspect each media file once, cache shot-by-shot timestamps + OCR + visual inventory, cross-check against `video_segment_metrics` bounds. |
| 12 | A/B Isolation & Peers (~279/500) | `ab_tests` (`changed_element`, `held_fixed`, `assignment_method`); `ads.ad_source == 'peer'` | Only credit an isolated element when audience/placement/offer/copy held fixed. Use peer ads for creative ideas; benchmark numbers only if goal/audience/window match. |
| 13 | Analytical Word Problems (~42+/500) | Break-even late-order tolerances (`case_03`), reversal sensitivity (`case_27`), pending what-if comparisons (`case_04`) | Solve with deterministic `math_scratchpad` tool and report exact answers in `rationale`. |

### Modular Feature-Flag Map for All 6 Variations

All 6 variations from brainstorming/idea-refine are designed as clean, toggleable modules so we ship Direction 3 immediately and can turn on or tune any variation without architectural rework:

| Variation | Module / Hook | Default in MVP | Config Toggle / How to Enable Later |
|---|---|---|---|
| **V1: Constraint-First Extractor (Option B)** | `code/prose_extractor.py` | Off on fast path (Accountant called as tool instead) | `ENABLE_STAGE1_EXTRACTOR=true` (or auto-trigger on high-complexity prose) runs `EXTRACTOR_MODEL` before Accountant |
| **V2: 88-Asset Media Atlas + 30-Brief Rulebook** | `code/media_inspector.py`, `code/brief_parser.py` | **ON** (lazy per-asset caching to `code/.cache/media_atlas.json`) | `--prewarm-media` CLI flag pre-compiles all 88 assets + 30 briefs upfront |
| **V3: Accountant + Feasibility + Scratchpad Tools** | `code/tools.py` | **ON** (always exposed to Strategist via Gemini function calling) | Modular tool registry — easy to add domain calculators |
| **V4: 37-Sample Calibration Harness** | `code/calibrate.py` | **ON** (runs before 500-case execution) | `python3 code/calibrate.py --mode accountant` (0 cost) or `--mode full` |
| **V5: Per-Stage Model Config & Flash→Pro Escalation** | `code/config.py`, `code/router.py` | **ON** (1 Fast call default; auto-escalates to Strong on risk/failure) | `FAST_MODEL`, `STRONG_MODEL`, `MEDIA_MODEL`, `EVAL_MODEL`, `ESCALATION_MODE=auto\|always_strong\|fast_only` |
| **V6: Unified Verifier + Independent 500-Case Evaluator** | `code/verifier.py`, `code/evaluation/main.py` | **ON** (deterministic replay on all 500 + selective LLM judge) | `EVAL_LLM_MODE=selective\|all\|off` |

---

## Review Focus

1. **Future-date leakage (`as_of` violation):** An `outcome_report`, `secondary_report`, `ab_test`, or `ad_limit` (`reported_on > as_of` OR `effective_on > as_of`) leaks into metrics, allocations, or `evidence_refs_json` — must be rejected at both SQL layer and Verifier layer.
2. **Snapshot double-counting vs. latest-revision selection:** Multiple snapshots for the same `(delivery_id, event)` or `(delivery_id, metric)` must pick the latest `reported_on <= as_of`, never sum across snapshots, while distinct deliveries for the same `(scope_id, ad_id)` MUST be pooled by summing raw numerators/denominators.
3. **Budget & multi-cap reconciliation:** Funding an ineligible scope (`eligible == 0`), exceeding `case_scopes.max_spend_usd` across multiple ads in the same scope, exceeding `ad_limits.max_spend_usd` or `remaining_capacity`, or having `sum(allocation_usd) + unallocated_budget_usd != budget_usd` (within floating-point tolerance) must fail verification and trigger repair.
4. **Prose-only constraints & hidden `ad_limits.reason` rules:** Cases where the prose closes a market (`case_04`), sets `budget_usd == 0` (`case_34`), embeds test pricing/schedule in `ad_limits.reason`, or asks a break-even/sensitivity sub-question (`case_03`, `case_27`) must not be blindly overwritten by the baseline table allocation.
5. **Rate-limit interruption & partial run recovery:** If Google AI Studio returns HTTP 429 / 503 mid-run at case 247/500, exponential backoff + per-case JSONL checkpointing must resume cleanly from case 248 with zero duplicate rows and accurate cumulative token/cost tracking in `evaluation/usage_report.md`.

---

## File Structure

```text
code/
├── requirements.txt           # Pinned Python dependencies (google-genai, pydantic, python-dotenv, pytest)
├── README.md                  # Solution setup, env vars, exact reproduction command, methodology
├── config.py                  # Per-stage model config, pricing table, feature flags (V1–V6), rate-limit settings
├── schemas.py                 # Pydantic models matching output.csv contract, EvidenceDossier, AgentTrace, UsageRecord
├── db_loader.py               # Strict as_of SQLite evidence retriever (all 8 DBs + campaign_briefs/)
├── accountant.py              # Deterministic pooled metrics engine + multi-cap optimizer (all 3 objectives)
├── calculator.py              # Deterministic test-feasibility (cost + calendar) & safe math scratchpad
├── media_inspector.py         # One-time cached multimodal video/image inspector (V2) + video_segment_metrics aligner
├── prose_extractor.py         # Optional Stage-1 prose constraint extractor hook (V1, toggleable)
├── tools.py                   # Gemini function-calling tool wrappers (Accountant, Feasibility, Math, Media, Peers)
├── verifier.py                # Deterministic invariant checker + prose smell-tests (returns structured repair errors)
├── router.py                  # Complexity classifier + Flash->Pro escalation policy (V5)
├── llm_client.py              # Google AI Studio wrapper with retries, exponential backoff, token & cost metering
├── agent.py                   # Single-loop adaptive Strategist agent + Verifier repair loop + trace recorder
├── calibrate.py               # 37-sample Practice Exam diff-scorer (accountant-only & full end-to-end, V4)
├── main.py                    # CLI entrypoint: runs 500 scored requests with checkpointing, writes ../output.csv
├── evaluation/
│   ├── main.py                # Independent 500-case replay evaluator + selective LLM rubric judge (V6)
│   ├── evaluation.md          # Generated: one verdict per scored case_id (500 verdicts)
│   └── usage_report.md        # Generated: full-run provider/model calls, tokens, and cost breakdown
├── prompts/
│   ├── strategist_system.md   # Core Strategist system prompt + output contract instructions
│   ├── media_inspect.md       # Timestamped video shot-log & image inspection prompt
│   ├── prose_extract.md       # Optional V1 Stage-1 extractor prompt
│   └── eval_judge.md          # Selective LLM evaluator rubric prompt
└── tests/
    ├── test_db_loader.py      # Temporal cutoff, snapshot dedup, effective_on, pooling tests
    ├── test_accountant.py     # All 3 objectives, double caps, negative net_value, 37-sample match tests
    ├── test_calculator.py     # Test cost, shortfall, day-0 calendar math, safe expression evaluator tests
    ├── test_verifier.py       # Hard invariant + prose smell-test + Review Focus edge-case tests
    └── test_pipeline.py       # Mocked end-to-end Strategist + escalation + checkpoint resume + CSV contract tests
```

---

## Implementation Tasks

### Task 1: Project Scaffolding, Config Registry, Schemas & Usage Ledger

**Files:**
- Create: `code/requirements.txt`, `code/config.py`, `code/schemas.py`
- Test: `code/tests/test_config_schemas.py`

**Interfaces:**
- Produces:
  - `Config.from_env() -> Config` (fields: `gemini_api_key`, `fast_model`, `strong_model`, `media_model`, `eval_model`, `extractor_model`, `enable_stage1_extractor`, `escalation_mode`, `eval_llm_mode`, `max_retries`, `max_concurrency`, `rpm_limit`, `dataset_dir`, `output_csv_path`, `checkpoint_dir`, `cache_dir`, `trace_dir`)
  - `MODEL_PRICING_USD_PER_1M: dict[str, tuple[float, float]]` (input/output rates per model)
  - Pydantic models: `AllocationItem`, `MetricValue`, `SecondaryMetricValue`, `DecisionMetricItem`, `CreativeRecommendation`, `ComparisonItem`, `EvidenceRef`, `CasePlan`, `UsageRecord`, `AgentTrace`
  - `CasePlan.to_csv_row() -> dict[str, str]` (exact 8 columns, compact single-line JSON, `null` vs `0` preserved)

- [ ] **Step 1: Write failing tests for `Config.from_env()` and `CasePlan.to_csv_row()`**
  - Verify per-stage model env overrides (`FAST_MODEL`, `STRONG_MODEL`, `MEDIA_MODEL`, `EVAL_MODEL`, `EXTRACTOR_MODEL`), compact single-line JSON serialization, `[]` for empty lists, `null` for `None`, and numeric `0` preserved (not coerced to `null`).
- [ ] **Step 2: Run `pytest code/tests/test_config_schemas.py -v` and confirm FAIL**
- [ ] **Step 3: Create `code/requirements.txt`, `code/config.py`, and `code/schemas.py`**
  - Set up a local `.venv` (outside `code/`) and install `code/requirements.txt`.
- [ ] **Step 4: Run `pytest code/tests/test_config_schemas.py -v` and confirm PASS**

---

### Task 2: Strict `as_of` SQLite Evidence Loader & Brief Reader

**Files:**
- Create: `code/db_loader.py`
- Test: `code/tests/test_db_loader.py`

**Interfaces:**
- Consumes: `Config` from `code/config.py`
- Produces:
  - `EvidenceStore(dataset_dir: Path)`
  - `EvidenceStore.load_requests(csv_path: Path) -> list[dict]`
  - `EvidenceStore.get_case_raw_evidence(request: dict) -> dict` returning:
    - `brief_text: str`, `brief_path: str`
    - `scopes: list[dict]` (all scopes for `case_id`, preserving `eligible` and `max_spend_usd`)
    - `deliveries: list[dict]` (`delivery_date <= as_of`, joined with `ads` metadata)
    - `outcomes_latest: dict[tuple[str, str], dict]` (latest snapshot per `(delivery_id, event)` with `reported_on <= as_of`)
    - `secondary_latest: dict[tuple[str, str], dict]` (latest snapshot per `(delivery_id, metric)` with `reported_on <= as_of`)
    - `active_ad_limits: dict[tuple[str, str], dict]` (latest per `(scope_id, ad_id)` with `reported_on <= as_of AND effective_on <= as_of`, plus all visible limit notes)
    - `ab_tests: list[dict]` (`reported_on <= as_of`, grouped by `comparison_id` & `arm_id`)
    - `video_segments: dict[str, list[dict]]` (`reported_on <= as_of`, keyed by `delivery_id`)
    - `peer_ads: list[dict]` (`ad_source == 'peer'` for `campaign_id`, plus any peer deliveries/reports with `reported_on <= as_of`)

- [ ] **Step 1: Write failing tests in `code/tests/test_db_loader.py`**
  - Pin Review Focus #1 & #2 directly against real SQLite fixtures from `dataset/`:
    - `delivery_1000` (2 snapshots: 140 on Aug 20 vs 70 on Aug 28) returns `140` when `as_of=2026-08-25` and `70` when `as_of=2026-08-28`.
    - `delivery_1010` returns `count=None` (`pending`) on `2026-08-20` and `count=0` on `2026-08-24`.
    - `scope_1017 / ad_50` returns `max_spend_usd=0.0, remaining_capacity=0` when `as_of=2026-12-18` (ignoring the `effective_on=2026-12-21` future restock even though `reported_on=2026-12-17`).
    - `case_01` returns Boston & Seattle scopes, `ab-test_01`, and treats `delivery_04` secondary metric as pending on `2026-06-05`.
- [ ] **Step 2: Run `pytest code/tests/test_db_loader.py -v` and confirm FAIL**
- [ ] **Step 3: Implement `code/db_loader.py`**
- [ ] **Step 4: Run `pytest code/tests/test_db_loader.py -v` and confirm PASS**

---

### Task 3: Deterministic Accountant Engine & 37-Sample Calibration Harness (V4)

**Files:**
- Create: `code/accountant.py`, `code/calibrate.py`
- Test: `code/tests/test_accountant.py`

**Interfaces:**
- Consumes: `EvidenceStore.get_case_raw_evidence(request)` from `code/db_loader.py`
- Produces:
  - `compute_decision_metrics(request: dict, raw_evidence: dict) -> list[dict]` (pooled per `(ad_id, scope_id)` with exact `spend_usd`, `qualifying_outcomes`, `primary`, `secondary`, `status`, `meets_limit`, `evidence_ids`)
  - `solve_allocation(request: dict, metrics: list[dict], raw_evidence: dict, exclude_scopes: list[str] | None = None, exclude_ads: list[str] | None = None, extra_scope_caps: dict[str, float] | None = None, extra_ad_caps: dict[str, float] | None = None) -> dict` returning `{"allocations": [...], "unallocated_budget_usd": float, "cap_notes": [...]}`
  - `evaluate_ab_tests(request: dict, raw_evidence: dict) -> list[dict]` (pooled per-arm primary & secondary metrics, isolation check)
  - `calibrate.py` CLI (`--mode accountant` runs all 37 sample cases at $0 API cost and prints exact per-case diff on allocations, unallocated budget, and metrics against `dataset/sample_output.csv`)

- [ ] **Step 1: Write failing tests in `code/tests/test_accountant.py`**
  - Test pooling across multiple deliveries (`sum/sum`, never rate average).
  - Test `cost_per_outcome` (`case_01`, `case_02`, `case_04`), `max_confirmed_outcomes` (`case_03`), `net_value` (`case_12`, `case_27` including negative `net_value <= 0` exclusion), `>=` operator (`case_11`, `case_14`), zero-allocation (`case_13`), zero-budget (`case_34`), and `exclude_scopes` override (`case_04` Boston closed).
  - Test double-capping (`case_scopes.max_spend_usd` across multiple ads in one scope AND `ad_limits.max_spend_usd` AND `remaining_capacity`).
- [ ] **Step 2: Run `pytest code/tests/test_accountant.py -v` and confirm FAIL**
- [ ] **Step 3: Implement `code/accountant.py` and `code/calibrate.py`**
- [ ] **Step 4: Run `python3 code/calibrate.py --mode accountant` against all 37 samples**
  - Inspect EVERY mismatch between Accountant baseline and `dataset/sample_output.csv` (distinguishing table-logic bugs vs. genuine prose-only rules like *"Boston is closed"* in `case_04`). Fix every deterministic rule until table-driven cases match 100%!
- [ ] **Step 5: Run `pytest code/tests/test_accountant.py -v` and confirm PASS**

---

### Task 4: Deterministic Test-Feasibility & Math Scratchpad Calculator (V3)

**Files:**
- Create: `code/calculator.py`
- Test: `code/tests/test_calculator.py`

**Interfaces:**
- Produces:
  - `calc_test_feasibility(arm_media_usd: float, num_arms: int = 2, setup_fee_usd: float = 0.0, available_for_test_usd: float = 0.0, required_per_arm: int | None = None, available_per_arm: int | None = None, daily_per_arm: int | None = None, start_date: str | None = None, review_days: int | None = None, target_deadline: str | None = None) -> dict`
  - `math_scratchpad(expression: str) -> dict` (AST-whitelisted safe arithmetic: `+ - * / // % ** abs round ceil floor min max`, zero `eval` of arbitrary code)
  - `compute_secondary_tolerance(numerator: int, denominator: int, operator: str, limit_pct: float) -> dict` (exact max tolerable numerator / shortfall for break-even questions like `case_03`)

- [ ] **Step 1: Write failing tests in `code/tests/test_calculator.py`**
  - Verify `case_636` ($25/arm, $60 available -> `estimated_cost_usd=50`, `fits_budget=True`, room=$10) and `case_637` ($30 available -> `fits_budget=False`, shortfall=$20).
  - Verify day-0 calendar rule from real `ad_limits.reason` (start Jan 28, 15 needed/arm, 18/day -> `ceil(15/18)=1` delivery day + 2 review days = Jan 31).
  - Verify `case_03` tolerance calculation and safe AST sandbox rejection of unsafe expressions (`__import__`).
- [ ] **Step 2: Run `pytest code/tests/test_calculator.py -v` and confirm FAIL**
- [ ] **Step 3: Implement `code/calculator.py`**
- [ ] **Step 4: Run `pytest code/tests/test_calculator.py -v` and confirm PASS**

---

### Task 5: Google AI Studio Client, Usage Tracker & One-Time Cached Media Inspector (V2)

**Files:**
- Create: `code/llm_client.py`, `code/media_inspector.py`, `code/prompts/media_inspect.md`
- Test: `code/tests/test_media_inspector.py`

**Interfaces:**
- Consumes: `Config`, `UsageRecord` from `code/config.py`, `code/schemas.py`
- Produces:
  - `GeminiClient(config: Config)` with `generate(...)`, tool-calling support, exponential backoff on 429/503, and automatic `UsageRecord` logging per call (provider, model, stage, input_tokens, output_tokens, estimated_cost_usd).
  - `MediaInspector(client: GeminiClient, cache_path: Path)`
  - `MediaInspector.inspect_asset(ad_id: str, media_path: Path, ad_copy: str | None, video_segments: list[dict] | None = None) -> dict`
    - Checks `cache_path` first (returns cached entry with 0 API calls if present).
    - On cache miss: inspects JPG or MP4 via Gemini native multimodal API (`config.media_model`), extracts visual inventory, on-screen text/OCR, detected copy/visual language, and for videos a **second-by-second shot timeline** (`start_sec`, `end_sec`, `visual`, `on_screen_text`, `audio_or_narration`, `cta_moment`) cross-referenced with `video_segment_metrics` bounds, then atomically persists to cache.
  - `MediaInspector.prewarm_all(ads_db_path: Path, media_root: Path) -> dict` (optional `--prewarm-media` mode).

- [ ] **Step 1: Write failing unit tests in `code/tests/test_media_inspector.py`** (mocked Gemini client verifying cache hit = 0 API calls, cache miss = 1 API call + atomic write, video timeline schema, and retry backoff on 429).
- [ ] **Step 2: Run `pytest code/tests/test_media_inspector.py -v` and confirm FAIL**
- [ ] **Step 3: Implement `code/llm_client.py`, `code/media_inspector.py`, and `code/prompts/media_inspect.md`**
- [ ] **Step 4: Run `pytest code/tests/test_media_inspector.py -v` and confirm PASS**
- [ ] **Step 5: Live smoke test (once `GEMINI_API_KEY` is provided):** Inspect `case_01` / `case_34` Starbucks video (`ad_13`) and verify extracted `00:03–00:04` phone shot matches `sample_output.csv`!

---

### Task 6: Tool Registry, Optional Stage-1 Extractor Hook (V1), Verifier & Escalation Router (V5)

**Files:**
- Create: `code/tools.py`, `code/verifier.py`, `code/router.py`, `code/prose_extractor.py`, `code/prompts/prose_extract.md`
- Test: `code/tests/test_verifier.py`

**Interfaces:**
- Consumes: `accountant.py`, `calculator.py`, `media_inspector.py`, `db_loader.py`
- Produces:
  - `CaseToolset(request, raw_evidence, metrics, media_inspector)` exposing 5 callable tools to Gemini:
    1. `solve_allocation_tool(exclude_scopes, exclude_ads, extra_scope_caps, extra_ad_caps)`
    2. `calc_test_feasibility_tool(...)`
    3. `math_scratchpad_tool(expression)`
    4. `inspect_creative_tool(ad_id)`
    5. `get_peer_ads_tool()`
  - `verify_case_plan(plan: CasePlan, request: dict, raw_evidence: dict, computed_metrics: list[dict], tool_calls: list[dict]) -> VerificationResult` (`passed: bool`, `hard_errors: list[str]`, `warnings: list[str]`)
  - `should_escalate(request: dict, raw_evidence: dict, verification: VerificationResult | None, config: Config) -> tuple[bool, str]` (routes to `STRONG_MODEL` on any `hard_error`, prose smell-test warning, or high-complexity signals like multi-delivery pooling + A/B + test pricing)
  - `extract_prose_constraints(...)` (V1 hook, invoked when `config.enable_stage1_extractor` is enabled)

- [ ] **Step 1: Write failing tests in `code/tests/test_verifier.py`** covering all 5 Review Focus failure modes:
  - Rejects future `source_id` (`reported_on > as_of` or `effective_on > as_of`).
  - Rejects ineligible scope, scope-cap breach across 2 ads in same scope, `ad_limit` breach, budget sum mismatch, funding a `pending` or `meets_limit == False` ad, and negative `net_value` funding.
  - Flags prose smell-tests (e.g., question mentions `$25` test price but `comparisons_json` lacks `estimated_cost_usd`/`fits_budget`; question mentions `timestamp` but `creative_recommendations_json` lacks `reference`).
- [ ] **Step 2: Run `pytest code/tests/test_verifier.py -v` and confirm FAIL**
- [ ] **Step 3: Implement `code/tools.py`, `code/verifier.py`, `code/router.py`, `code/prose_extractor.py`, and `code/prompts/prose_extract.md`**
- [ ] **Step 4: Run `pytest code/tests/test_verifier.py -v` and confirm PASS**

---

### Task 7: Adaptive Strategist Agent, Checkpointing Runner & `code/main.py`

**Files:**
- Create: `code/agent.py`, `code/prompts/strategist_system.md`
- Modify: `code/main.py`
- Test: `code/tests/test_pipeline.py`

**Interfaces:**
- Consumes: `Config`, `EvidenceStore`, `accountant`, `CaseToolset`, `verify_case_plan`, `should_escalate`, `GeminiClient`
- Produces:
  - `CampaignAgent(config, store, client, media_inspector).solve_case(request: dict) -> tuple[CasePlan, AgentTrace]`
    - Flow: Build `as_of` dossier + baseline allocation → (optional V1 extractor if enabled) → 1 Gemini Strategist turn with tool calling (`FAST_MODEL`, or `STRONG_MODEL` if router pre-flags) → Deterministic Verifier → if errors/warnings, auto-escalate to `STRONG_MODEL` with exact error feedback (up to 2 repair retries) → return validated `CasePlan` + full `AgentTrace`.
  - `code/main.py` CLI:
    - Default `python3 code/main.py` runs all 500 cases from `dataset/marketing_requests.csv`, checkpoints each completed case to `code/.checkpoints/` (resumes cleanly on restart), saves scored traces to `code/traces/`, saves usage ledger to `code/traces/usage.jsonl`, and writes `output.csv` at the repository root in exact `marketing_requests.csv` order.
    - Supports `--input`, `--output`, `--limit`, `--case-ids`, `--fresh`, `--prewarm-media`.

- [ ] **Step 1: Write failing tests in `code/tests/test_pipeline.py`** (mocked Gemini client testing: 1-call happy path, tool call to `solve_allocation_tool` overriding baseline for prose exclusion, Verifier failure triggering `STRONG_MODEL` repair, checkpoint resume skipping completed cases without duplicating rows, exact `output.csv` header & compact JSON contract).
- [ ] **Step 2: Run `pytest code/tests/test_pipeline.py -v` and confirm FAIL**
- [ ] **Step 3: Implement `code/prompts/strategist_system.md`, `code/agent.py`, and `code/main.py`**
- [ ] **Step 4: Run `pytest code/tests/test_pipeline.py -v` and confirm PASS**

---

### Task 8: Independent 500-Case Evaluator & Usage Report Generator (V6)

**Files:**
- Create: `code/prompts/eval_judge.md`
- Modify: `code/evaluation/main.py`
- Generates: `code/evaluation/evaluation.md`, `code/evaluation/usage_report.md`
- Test: `code/tests/test_evaluator.py`

**Interfaces:**
- Consumes: `output.csv`, `dataset/marketing_requests.csv`, `EvidenceStore`, `code/traces/*.json`, `code/traces/usage.jsonl`
- Produces:
  - `python3 code/evaluation/main.py`:
    - Replays independent deterministic checks from raw SQLite DBs for every single scored `case_id` across 3 axes required by `problem_statement.md`: **Evidence** (scope, brief, `as_of` cutoff), **Reasoning** (exact pooled math, creative grounding, A/B design + cost/timing feasibility), **Decision** (objective, eligibility, budget reconciliation, caps, secondary limit).
    - Optionally invokes `EVAL_MODEL` (`EVAL_LLM_MODE=selective|all|off`) to grade creative quality, A/B design rigor, and rationale completeness on creative/A/B/flagged cases.
    - Writes `code/evaluation/evaluation.md` with **one explicit verdict (`PASS` / `WARN` / `FAIL`) + reason + key trace steps per scored `case_id`** (500/500 coverage).
    - Writes `code/evaluation/usage_report.md` summarizing providers, model names, call counts, input/output tokens, total & average tokens per request, estimated total & per-request cost, with per-model breakdowns and overall totals for the exact run that produced `output.csv`.

- [ ] **Step 1: Write failing tests in `code/tests/test_evaluator.py`** verifying 1-verdict-per-case coverage, independent detection of a tampered allocation or future `source_id`, and exact token/cost aggregation math in `usage_report.md`.
- [ ] **Step 2: Run `pytest code/tests/test_evaluator.py -v` and confirm FAIL**
- [ ] **Step 3: Implement `code/prompts/eval_judge.md` and `code/evaluation/main.py`**
- [ ] **Step 4: Run `pytest code/tests/test_evaluator.py -v` and confirm PASS**

---

### Task 9: 37-Sample End-to-End Calibration & Prompt/Rule Tuning

**Files:**
- Update: `code/calibrate.py` (add `--mode full` end-to-end scoring against `dataset/sample_output.csv`)

- [ ] **Step 1: Run `python3 code/calibrate.py --mode full` on all 37 sample requests using live `GEMINI_API_KEY`**
- [ ] **Step 2: Inspect every discrepancy** across allocations, unallocated budget, decision metrics, creative timestamps, A/B test fields, and citations.
- [ ] **Step 3: Tune prompts / Accountant edge cases / Verifier smell-tests** (and decide whether V1 `ENABLE_STAGE1_EXTRACTOR` is needed for any failure class). Re-run until sample accuracy is maximized and all unit tests pass.

---

### Task 10: Full 500-Case Scored Run, Full Evaluation, Documentation & Clean Verification

**Files:**
- Create: `code/README.md`
- Generates: `output.csv` (repo root), `code/evaluation/evaluation.md`, `code/evaluation/usage_report.md`, `code/traces/`

- [ ] **Step 1: Run `python3 code/main.py --fresh`** on all 500 scored requests in `dataset/marketing_requests.csv` (monitoring rate limits/escalation rate via checkpoint progress).
- [ ] **Step 2: Run `python3 code/evaluation/main.py`** to produce `code/evaluation/evaluation.md` (500 verdicts) and `code/evaluation/usage_report.md`.
- [ ] **Step 3: Audit any `FAIL` / `WARN` verdicts in `evaluation.md`:** Fix root causes in `code/` and rerun affected pipeline cleanly (never hand-edit `output.csv`!).
- [ ] **Step 4: Run automated contract verification on root `output.csv`:** exact header, 500 unique `case_id`s matching `marketing_requests.csv`, UTF-8 LF, valid compact single-line JSON arrays, zero `NaN`/`Infinity`, zero unverified future `source_id`s.
- [ ] **Step 5: Write `code/README.md`** documenting setup, env vars (`GEMINI_API_KEY`, per-stage model overrides), exact reproduction commands (`python3 code/main.py` & `python3 code/evaluation/main.py`), how comparisons & evaluator work, and nondeterminism/cost notes.
- [ ] **Step 6: Stop before packaging/uploading** — await explicit user request to prepare `code.zip` and `chat_transcript.zip` per `SUBMISSION.md` and Orchestrate MCP guidelines.
