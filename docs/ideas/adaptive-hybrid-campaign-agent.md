# Adaptive Hybrid Campaign Agent

## Problem Statement
How might we build a configurable Gemini-powered marketing agent that delivers accurate, cutoff-safe budget allocations, creative recommendations, and A/B test plans across all 500 scored requests — plus a rigorous 500-case evaluator — while staying fast, reproducible, and resilient to Google AI Studio rate limits?

## Recommended Direction
Use an **Adaptive Hybrid "Deterministic Sandwich" Agent** built around four composable layers:

1. **Deterministic Evidence & Accountant Engine (Python):** Enforces strict `as_of` cutoffs across all 8 SQLite databases (latest snapshots for outcomes/secondary metrics, `reported_on <= as_of AND effective_on <= as_of` for `ad_limits`, `window_days` checks for `partial_window`, raw count pooling for multi-delivery placements/arms, and double-capped budgets across scopes, ad limits, and unit capacity). Produces a verified Evidence Dossier plus a baseline math-optimal allocation for all 3 objectives (`cost_per_outcome`, `net_value`, `max_confirmed_outcomes`).
2. **One-Time Cached Multimodal Media Inspector:** Because only 88 media files (60 JPGs, 28 MP4s) exist across all 500 cases, each image or video is inspected by Gemini's native multimodal API **once** (producing timestamped video shot logs aligned with `video_segment_metrics`, OCR/visual details, and copy language) and cached locally for reuse across every subsequent case. The cache builds automatically at runtime if absent, preserving clean reproducibility for `code.zip`.
3. **Adaptive Tool-Calling Strategist + Strict Verifier & Escalation:** Simple cases resolve in **1 LLM call** using a fast, configurable Gemini model (e.g., Flash). The agent has direct tool-calling access to the **Accountant** (`solve_allocation`), **Test Feasibility Calculator** (arm cost + setup fees + delivery/review calendar math), **Math Scratchpad** (break-even/sensitivity word problems), and **Creative/Peer Inspector** whenever prose rules (`question`, `campaign_briefs`, or `ad_limits.reason`) modify the baseline. Every response runs through a zero-cost Python Verifier (checking budget reconciliation, caps, eligibility, `as_of` provenance, exact metric values, JSON schema, and prose-rule smell tests). Only cases that fail verification or trigger high-complexity risk flags automatically escalate to a stronger configurable model (e.g., Pro) for targeted repair (max 2 retries). Every case is checkpointed to disk for crash/rate-limit resume, and every trace feeds an **Independent Evaluator** that outputs `evaluation/evaluation.md` (one verdict per scored case) and `evaluation/usage_report.md`.

## Key Assumptions to Validate
- [ ] **Accountant matches ground truth 37/37:** Validate deterministic SQL joins, snapshot deduplication, `effective_on` filtering, `net_value` ranking, `max_confirmed_outcomes` tie-breaking, `remaining_capacity` conversion, and `partial_window` rules directly against `dataset/sample_output.csv` (0 LLM cost) before running any paid API calls.
- [ ] **Gemini video timestamps match `video_segment_metrics`:** Test the multimodal inspector on `case_01` and `case_34` (Starbucks video cases) and verify extracted opening/demo timestamps align with `sample_output.csv` and `video_segment_metrics.sqlite`.
- [ ] **Google AI Studio quota supports ~700–900 calls + <=88 media calls:** Verify exact active rate limits (RPM/RPD) for the chosen Flash & Pro models with a quick smoke test and tune concurrency/backoff accordingly.
- [ ] **Prose-only constraints are reliably caught in 1 pass + verifier smell-test:** Verify on tricky sample cases (`case_02`, `case_04`, `case_13`, `case_27`, `case_636`, `case_637`) that hidden exclusions and test parameters in `question` and `ad_limits.reason` trigger the Accountant/Feasibility tools accurately.

## MVP Scope
**In (Core Build Order):**
1. Configurable model registry (`MEDIA_MODEL`, `FAST_MODEL`, `STRONG_MODEL`, `EVAL_MODEL`, optional `EXTRACTOR_MODEL` via env/config) + token/cost tracker + per-case checkpointing & exponential backoff.
2. Deterministic Evidence Engine + Accountant Solver + 37-sample automated calibration harness.
3. On-demand cached multimodal creative inspector (88 assets max) + Accountant, Test Feasibility, Math Scratchpad, and Peer Lookup tools.
4. Adaptive single-call Strategist + Deterministic Verifier + Pro Escalation repair loop writing compliant `output.csv` via `python3 code/main.py`.
5. Independent 500-case Evaluator generating `evaluation/evaluation.md`, `evaluation/usage_report.md`, and structured scored traces inside `code/`.

**Out (Deferred / Modular Flags — implementable later if 37-sample calibration shows a gap):**
- Always-on Stage-1 prose constraint extractor on every case (supported as an optional config flag `ENABLE_STAGE1_EXTRACTOR=true`, off by default).
- Full LLM-judge pass across all 500 cases if rate limits are tight (deterministic replay across all 500 + configurable selective LLM-judge rubric).

## Not Doing (and Why)
- **Pure LLM-driven SQL/math (Approach 1)** — High risk of `as_of` leaks, Simpson's paradox pooling bugs, and cap violations across 500 cases.
- **Always-on 2-stage LLM extraction by default (Direction 2)** — Doubles base API calls (~1,200+) and creates Stage-1 lock-in errors when most cases need no prose override.
- **Multi-agent debate / 4-agent chain (Approach 3)** — 4x+ latency and API cost with context drift and negligible accuracy benefit.
- **Hand-editing or post-patching `output.csv`** — Explicitly forbidden by submission rules; all fixes must live in `code/` and regenerate cleanly via `python3 code/main.py`.
- **Shipping pre-baked media caches or `dataset/` files inside `code.zip`** — Keeps `code.zip` clean and reproducible; the runtime builds/populates its cache automatically on first access.

## Open Questions
- Which exact Google AI Studio model IDs and rate-limit tier (Free vs. Pay-as-you-go) will be active once `GEMINI_API_KEY` is configured?
