# 2026 Global News Dataset — Gemma 4 Generation Pipeline

Resumable pipeline that parses 1,060 global news events from `news_cycle_doc.md` and runs `gemma-4-31b-it` (with Google Search grounding and thinking tokens enabled) across every event, saving parsed fields and the complete raw API response to a crash-safe JSONL file.

## Directory Layout

- `news_cycle_doc.md` — Source list of 1,060 numbered 2026 global news events across 16 categories.
- `markdown_news_parser.py` — Parses `news_cycle_doc.md` into structured `NewsEvent(id, batch, category, event)` objects with unique-ID validation.
- `system_prompt.md` — System instructions sent to Gemma 4 for each briefing.
- `run_gemma_news.py` — Main concurrent, resumable API runner with `tqdm` progress tracking.
- `config.py` *(gitignored, local only)* — Defines `GEMINI_API_KEY = "..."`.
- `output/gemma4_news_raw.jsonl` — Successful API responses (one JSON object per line, flushed and `fsync`ed after every event).
- `output/gemma4_news_raw.errors.jsonl` — Permanent failures after retries are exhausted (automatically retried on the next run).
- `gemma_google_search.py` — Original rough prototype script kept for reference.

## Setup

1. Activate the `random` conda environment (requires `google-genai` and `tqdm`):
   ```bash
   conda activate random
   ```
2. Create `news_dataset/config.py` (ignored by git) with your Gemini API key:
   ```python
   GEMINI_API_KEY = "your-api-key-here"
   ```

## Usage

Inspect the parsed events and category counts:
```bash
python news_dataset/markdown_news_parser.py
```

Dry-run to verify input parsing and resume state without making API calls:
```bash
python news_dataset/run_gemma_news.py --dry-run
```

Smoke-test on the first 3 pending events:
```bash
python news_dataset/run_gemma_news.py --limit 3
```

Run the full 1,060-event collection (safe to stop with `Ctrl+C` and re-run anytime):
```bash
python news_dataset/run_gemma_news.py --workers 5
```

### Common CLI Flags

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--input` | `news_dataset/news_cycle_doc.md` | Input Markdown file of numbered events |
| `--output` | `news_dataset/output/gemma4_news_raw.jsonl` | Output JSONL for successful responses |
| `--errors` | `<output_stem>.errors.jsonl` | Output JSONL for failed events |
| `--system-prompt` | `news_dataset/system_prompt.md` | System prompt file |
| `--model` | `gemma-4-31b-it` | Gemini/Gemma model ID |
| `--thinking-level` | `MINIMAL` | `MINIMAL`, `LOW`, `MEDIUM`, or `HIGH` |
| `--no-thoughts` | `false` | Disable `include_thoughts` in `ThinkingConfig` |
| `--no-search` | `false` | Disable Google Search grounding |
| `--workers` | `5` | Concurrent worker threads |
| `--max-retries` | `6` | Retry attempts per event with jittered exponential backoff |
| `--timeout` | `180.0` | Per-request HTTP timeout in seconds |
| `--start-id` / `--end-id` | `None` | Inclusive event ID range filter |
| `--limit` | `None` | Max pending events to process in this run |
| `--dry-run` | `false` | Validate parsing and resume state without calling the API |

## Resumability & Fault Tolerance

- **Pause / Resume**: On startup, `run_gemma_news.py` scans the output `.jsonl` for completed `id`s and skips them. Any truncated/corrupted trailing line from an abrupt crash is skipped with a warning.
- **Graceful Shutdown**: Pressing `Ctrl+C` once stops submitting new work and lets in-flight requests finish and flush to disk. Pressing `Ctrl+C` a second time exits immediately.
- **Error Retries**: Transient failures (network drops, timeouts, 429 rate limits, 5xx errors) are retried with exponential backoff + jitter. Non-retryable client errors (`400`/`401`/`403`/`404`) fail fast. Events that still fail are logged to `.errors.jsonl` and automatically retried on the next run since they are not written to the main `.jsonl`.

## Output JSONL Schema

Each line in `output/gemma4_news_raw.jsonl` is a JSON object containing:
- **Event metadata**: `id`, `batch`, `category`, `event`, `user_query`
- **Run config & stats**: `model`, `thinking_level`, `include_thoughts`, `google_search`, `attempts`, `latency_s`, `created_at_utc`
- **Parsed response**: `thought_text`, `answer_text`, `finish_reason`, `usage_metadata`, `grounding_metadata`
- **Full raw payload**: `raw_response` (complete `GenerateContentResponse.model_dump(mode="json")`)
