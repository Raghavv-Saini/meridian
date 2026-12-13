# Meridian: adaptive hybrid campaign agent

A deterministic Evidence/Accountant engine builds an `as_of`-bounded dossier and a baseline allocation. A single Gemini Strategist call (with tools) refines it and writes the `output.csv` row. A zero-cost verifier checks every row and escalates failures to a stronger model. An independent evaluator replays checks over all cases.

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r code/requirements.txt
cp .env.example .env   # or export variables directly; never commit real keys
```

## Environment variables
| Variable | Purpose | Default |
|---|---|---|
| `GEMINI_API_KEY` | Google AI Studio key (`GOOGLE_API_KEY` also read) | required |
| `FAST_MODEL` | Strategist default model | `gemini-3.5-flash-lite` |
| `STRONG_MODEL` | Escalation/repair model | `gemini-3.5-flash` |
| `MEDIA_MODEL` | Image/video inspector | `gemini-3.5-flash-lite` |
| `EVAL_MODEL` | LLM judge | `gemini-3.5-flash-lite` |
| `EXTRACTOR_MODEL` | Stage-1 prose extractor | `gemini-3.5-flash-lite` |

Feature flags (V1-V6):
- V1 `ENABLE_STAGE1_EXTRACTOR=true|false` (default false): constraint extractor before the Accountant.
- V2 media atlas: on; lazily cached in `code/.cache/`. Pre-warm with `--prewarm-media`.
- V3 tools (accountant, feasibility, scratchpad, creative, peers): always on.
- V4 calibration: `python3 code/calibrate.py --mode accountant|full`.
- V5 `ESCALATION_MODE=auto|always_strong|fast_only` (default auto).
- V6 `EVAL_LLM_MODE=selective|all|off` (default selective).

Other tuning: `MAX_REPAIR_RETRIES`, `MAX_API_RETRIES`, `MAX_CONCURRENCY`, `RPM_LIMIT`, `LLM_TEMPERATURE`, `DATASET_DIR`, `OUTPUT_CSV_PATH`, `CACHE_DIR`, `CHECKPOINT_DIR`, `TRACE_DIR`.

## Reproduce
```bash
export GEMINI_API_KEY=...        # your own key
python3 code/main.py             # writes output.csv at repo root, traces, usage data
python3 code/evaluation/main.py  # writes code/evaluation/evaluation.md and usage_report.md
```
Runs checkpoint per case and resume without duplicating rows.

## How it works
- **Comparisons:** the dossier contains recorded tests (only those complete by `as_of`). Completed tests are reported as `analyzed` with arm IDs and per-arm primary/secondary results; arms spanning several deliveries are pooled from summed counts when valid. New tests are `proposed` with a decision rule, priced by the feasibility tool against remaining budget and any deadline.
- **Media caching:** each of the 88 assets (JPG/MP4) is inspected once by `MEDIA_MODEL` and stored in `code/.cache/media_atlas.json` (shots, on-screen text, timestamps). Later cases reuse it; a missing cache rebuilds automatically.
- **Verifier escalation:** the verifier checks schema, null/0 use, citations `<= as_of`, budget sums, caps, and limits. On errors or high-risk signals (multi-delivery pooling with A/B and test pricing) the case reruns on `STRONG_MODEL` with the exact errors, up to `MAX_REPAIR_RETRIES`.
- **Evaluator:** replays deterministic checks over every trace, then (per `EVAL_LLM_MODE`) uses `code/prompts/eval_judge.md` to grade Evidence, Reasoning, Decision as PASS/WARN/FAIL on creative, A/B, and flagged cases. Writes one verdict per case to `evaluation.md` and token/cost totals to `usage_report.md`.

## Nondeterminism and cost
- The Accountant, verifier, and deterministic evaluator are reproducible. LLM output may vary slightly between runs even at temperature 0; media descriptions are frozen once cached.
- Most cases use one fast-model call; cost rises with escalations, media pre-warm, and `EVAL_LLM_MODE=all`. Cost is estimated from the pricing table in `code/config.py` and reported in `usage_report.md`. Free-tier rate limits are handled by `RPM_LIMIT` and retries.
