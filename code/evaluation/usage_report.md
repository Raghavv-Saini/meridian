# Token Usage and Cost Report

## Overall Run Summary

| Metric | Value |
| --- | --- |
| Requests in Run | 500 |
| Usage Data Source | `usage.jsonl` |
| Model Providers | `google-ai-studio` |
| Models Used | `gemini-3.1-flash-lite`, `gemini-3.5-flash`, `gemini-3.5-flash-lite`, `gemma-4-31b-it` |
| Total Model Calls | 741 |
| Total Input Tokens | 4,479,908 |
| Total Output Tokens | 394,830 |
| Total Tokens | 4,956,842 |
| Average Tokens / Request | 9,913.7 |
| Estimated Total Cost (USD) | $0.613554 |
| Estimated Cost / Request (USD) | $0.001227 |

## Per-Model Breakdown

| Provider | Model | Calls | Input Tokens | Output Tokens | Total Tokens | Avg Tokens / Request | Est. Total Cost (USD) | Est. Cost / Request (USD) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `google-ai-studio` | `gemini-3.1-flash-lite` | 211 | 1,252,349 | 123,329 | 1,375,678 | 2,751.4 | $0.174572 | $0.000349 |
| `google-ai-studio` | `gemini-3.5-flash` | 4 | 14,834 | 2,211 | 23,436 | 46.9 | $0.009977 | $0.000020 |
| `google-ai-studio` | `gemini-3.5-flash-lite` | 465 | 3,012,793 | 242,962 | 3,255,755 | 6,511.5 | $0.398477 | $0.000797 |
| `google-ai-studio` | `gemma-4-31b-it` | 61 | 199,932 | 26,328 | 301,973 | 603.9 | $0.030528 | $0.000061 |
| **Overall Total** | **All Models** | **741** | **4,479,908** | **394,830** | **4,956,842** | **9,913.7** | **$0.613554** | **$0.001227** |

## Run & Model Disclosure

- This run combines traces across multiple Google AI Studio Free Tier models (`gemini-3.1-flash-lite`, `gemini-3.5-flash`, `gemini-3.5-flash-lite`, `gemma-4-31b-it`) due to checkpoint-resumed execution and targeted case reruns.
- All calls were executed on Google AI Studio Free Tier (`$0` out-of-pocket); estimated USD costs above reflect published per-token reference rates in `code/config.py`.

## Per-Stage Breakdown

| Stage | Calls | Input Tokens | Output Tokens | Total Tokens | Avg Tokens / Request | Est. Total Cost (USD) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `creative_gate` | 61 | 184,128 | 25,213 | 274,467 | 548.9 | $0.036110 |
| `fast` | 630 | 3,931,576 | 336,483 | 4,268,059 | 8,536.1 | $0.527764 |
| `repair` | 50 | 364,204 | 33,134 | 414,316 | 828.6 | $0.049680 |
