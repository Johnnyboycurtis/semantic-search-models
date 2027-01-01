#!/usr/bin/env python3
"""Run Gemma 4 across 2026 news events and save resumable JSONL output."""

from __future__ import annotations

import argparse
import json
import random
import time
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from google import genai
from google.genai import errors, types
from tqdm import tqdm

from config import GEMINI_API_KEY
from markdown_news_parser import NewsEvent, parse_news_markdown

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = SCRIPT_DIR / "news_cycle_doc.md"
DEFAULT_OUTPUT = SCRIPT_DIR / "output" / "gemma4_news_raw.jsonl"
DEFAULT_SYSTEM_PROMPT = SCRIPT_DIR / "system_prompt.md"
DEFAULT_MODEL = "gemma-4-31b-it"
USER_PROMPT_PREFIX = (
    "Please provide an expansive, deep-dive walkthrough and commentary on the "
    "following subject:"
)
FATAL_STATUS_CODES = frozenset({400, 401, 403, 404, 500, 503})


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_completed_ids(output_path: Path) -> set[int]:
    """Return event IDs already saved in output_path, skipping malformed lines."""
    if not output_path.exists():
        return set()

    completed: set[int] = set()
    with output_path.open(encoding="utf-8") as f:
        for line_num, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                event_id = json.loads(line).get("id")
            except json.JSONDecodeError:
                tqdm.write(f"[warn] Skipping malformed line {output_path}:{line_num}")
                continue
            if isinstance(event_id, int):
                completed.add(event_id)
    return completed


def write_jsonl(handle: Any, record: dict[str, Any]) -> None:
    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    handle.flush()


def extract_response(response: types.GenerateContentResponse) -> dict[str, Any]:
    """Extract thoughts, answer, usage, grounding metadata, and raw payload."""
    thoughts: list[str] = []
    answers: list[str] = []
    finish_reason: str | None = None
    grounding: dict[str, Any] | None = None

    if response.candidates:
        cand = response.candidates[0]
        finish_reason = str(cand.finish_reason) if cand.finish_reason is not None else None
        if cand.grounding_metadata is not None:
            grounding = cand.grounding_metadata.model_dump(mode="json")
        if cand.content and cand.content.parts:
            for part in cand.content.parts:
                if not part.text:
                    continue
                (thoughts if part.thought else answers).append(part.text)

    if not answers and response.text:
        answers.append(response.text)

    usage = response.usage_metadata.model_dump(mode="json") if response.usage_metadata else None
    return {
        "thought_text": "\n".join(thoughts),
        "answer_text": "\n".join(answers),
        "finish_reason": finish_reason,
        "usage_metadata": usage,
        "grounding_metadata": grounding,
        "raw_response": response.model_dump(mode="json"),
    }


def fetch_event(
    client: genai.Client,
    event: NewsEvent,
    *,
    model: str,
    config: types.GenerateContentConfig,
    thinking_level: str,
    include_thoughts: bool,
    google_search: bool,
    max_retries: int = 6,
    base_delay: float = 2.0,
    max_delay: float = 90.0,
) -> tuple[bool, dict[str, Any]]:
    """Call the API for one event with jittered exponential backoff."""
    user_query = f"Event #{event.id} ({event.category}): {event.event}"
    contents = [
        types.Content(
            role="user",
            parts=[
                types.Part.from_text(text=USER_PROMPT_PREFIX),
                types.Part.from_text(text=user_query),
            ],
        )
    ]

    started = time.monotonic()
    last_error: Exception | None = None
    attempts = 0

    for attempt in range(1, max_retries + 1):
        attempts = attempt
        try:
            response = client.models.generate_content(
                model=model,
                contents=contents,
                config=config,
            )
            extracted = extract_response(response)
            if not extracted["answer_text"] and not extracted["thought_text"]:
                raise RuntimeError(
                    f"Empty response (finish_reason={extracted['finish_reason']})"
                )
            return True, {
                "id": event.id,
                "batch": event.batch,
                "category": event.category,
                "event": event.event,
                "user_query": user_query,
                "model": model,
                "thinking_level": thinking_level,
                "include_thoughts": include_thoughts,
                "google_search": google_search,
                "attempts": attempts,
                "latency_s": round(time.monotonic() - started, 3),
                "created_at_utc": utc_now(),
                **extracted,
            }
        except Exception as exc:
            last_error = exc
            is_fatal = (
                isinstance(exc, errors.APIError) and exc.code in FATAL_STATUS_CODES
            )
            if is_fatal or attempt == max_retries:
                break
            cap = min(max_delay, base_delay * (2 ** (attempt - 1)))
            delay = random.uniform(cap * 0.5, cap)
            tqdm.write(
                f"[retry] #{event.id} ({attempt}/{max_retries}): "
                f"{type(exc).__name__}: {exc} — sleeping {delay:.1f}s"
            )
            time.sleep(delay)

    return False, {
        "id": event.id,
        "batch": event.batch,
        "category": event.category,
        "event": event.event,
        "model": model,
        "attempts": attempts,
        "latency_s": round(time.monotonic() - started, 3),
        "error_type": type(last_error).__name__,
        "error_code": getattr(last_error, "code", None),
        "error_message": str(last_error),
        "created_at_utc": utc_now(),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--errors", type=Path, default=None)
    parser.add_argument("--system-prompt", type=Path, default=DEFAULT_SYSTEM_PROMPT)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--thinking-level",
        default="MINIMAL",
        choices=("MINIMAL", "LOW", "MEDIUM", "HIGH"),
    )
    parser.add_argument("--no-thoughts", action="store_true")
    parser.add_argument("--no-search", action="store_true")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--max-retries", type=int, default=6)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--start-id", type=int, default=None)
    parser.add_argument("--end-id", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def select_events(
    input_path: Path,
    completed: set[int],
    *,
    start_id: int | None,
    end_id: int | None,
    limit: int | None,
) -> tuple[list[NewsEvent], list[NewsEvent], list[NewsEvent]]:
    """Return (all_events, selected_events, pending_events)."""
    all_events = parse_news_markdown(input_path)
    selected = [
        e
        for e in all_events
        if (start_id is None or e.id >= start_id)
        and (end_id is None or e.id <= end_id)
    ]
    pending = [e for e in selected if e.id not in completed]
    if limit is not None:
        pending = pending[:limit]
    return all_events, selected, pending


def build_client_and_config(
    args: argparse.Namespace,
) -> tuple[genai.Client, types.GenerateContentConfig]:
    """Build the GenAI client and GenerateContentConfig from CLI args."""
    system_prompt = args.system_prompt.read_text(encoding="utf-8").strip()
    include_thoughts = not args.no_thoughts
    google_search = not args.no_search

    client = genai.Client(
        api_key=GEMINI_API_KEY,
        http_options=types.HttpOptions(timeout=int(args.timeout * 1000)),
    )
    config = types.GenerateContentConfig(
        thinking_config=types.ThinkingConfig(
            thinking_level=args.thinking_level,
            include_thoughts=include_thoughts,
        ),
        tools=[types.Tool(google_search=types.GoogleSearch())] if google_search else None,
        system_instruction=[types.Part.from_text(text=system_prompt)],
    )
    return client, config


def run_batch(
    client: genai.Client,
    config: types.GenerateContentConfig,
    pending: list[NewsEvent],
    *,
    args: argparse.Namespace,
    errors_path: Path,
    bar_total: int,
    bar_initial: int,
) -> tuple[int, int, int, int]:
    """Process pending events concurrently and stream results to JSONL files."""
    args.output.parent.mkdir(parents=True, exist_ok=True)
    errors_path.parent.mkdir(parents=True, exist_ok=True)

    ok_count = err_count = total_tokens = thought_tokens = 0
    executor = ThreadPoolExecutor(max_workers=args.workers)
    try:
        with (
            args.output.open("a", encoding="utf-8") as out_f,
            errors_path.open("a", encoding="utf-8") as err_f,
            tqdm(
                total=bar_total,
                initial=bar_initial,
                unit="event",
                desc="Gemma4 News",
                dynamic_ncols=True,
            ) as pbar,
        ):
            futures: dict[Future[tuple[bool, dict[str, Any]]], NewsEvent] = {
                executor.submit(
                    fetch_event,
                    client,
                    event,
                    model=args.model,
                    config=config,
                    thinking_level=args.thinking_level,
                    include_thoughts=not args.no_thoughts,
                    google_search=not args.no_search,
                    max_retries=args.max_retries,
                ): event
                for event in pending
            }
            for future in as_completed(futures):
                event = futures[future]
                success, record = future.result()
                if success:
                    write_jsonl(out_f, record)
                    ok_count += 1
                    usage = record["usage_metadata"] or {}
                    total_tokens += usage.get("total_token_count") or 0
                    thought_tokens += usage.get("thoughts_token_count") or 0
                else:
                    write_jsonl(err_f, record)
                    err_count += 1
                    tqdm.write(
                        f"[error] #{event.id}: {record['error_type']}: "
                        f"{record['error_message']}"
                    )
                pbar.update(1)
                pbar.set_postfix(
                    ok=ok_count,
                    err=err_count,
                    tok=total_tokens,
                    think_tok=thought_tokens,
                    last=event.id,
                )
    except KeyboardInterrupt:
        print("\nInterrupted — cancelling queued tasks and waiting for in-flight requests...")
        executor.shutdown(wait=True, cancel_futures=True)
        raise
    else:
        executor.shutdown(wait=True)

    return ok_count, err_count, total_tokens, thought_tokens


def main() -> int:
    args = parse_args()
    errors_path = args.errors or args.output.with_name(f"{args.output.stem}.errors.jsonl")
    completed = load_completed_ids(args.output)
    all_events, selected, pending = select_events(
        args.input,
        completed,
        start_id=args.start_id,
        end_id=args.end_id,
        limit=args.limit,
    )
    already_done = sum(1 for e in selected if e.id in completed)

    print(
        f"Events: {len(all_events)} total | {len(selected)} selected | "
        f"{already_done} completed | {len(pending)} pending"
    )
    print(f"Output: {args.output} | Errors: {errors_path}")
    print(
        f"Config: model={args.model}, thinking={args.thinking_level}, "
        f"thoughts={not args.no_thoughts}, search={not args.no_search}, workers={args.workers}"
    )
    if args.dry_run or not pending:
        return 0

    client, config = build_client_and_config(args)
    bar_total = len(pending) if args.limit is not None else len(selected)
    bar_initial = 0 if args.limit is not None else already_done

    try:
        ok_count, err_count, total_tokens, thought_tokens = run_batch(
            client,
            config,
            pending,
            args=args,
            errors_path=errors_path,
            bar_total=bar_total,
            bar_initial=bar_initial,
        )
    except KeyboardInterrupt:
        return 130

    print(
        f"\nDone | Saved: {ok_count} | Failed: {err_count} | "
        f"Tokens: {total_tokens:,} (thoughts: {thought_tokens:,})"
    )
    return 1 if err_count else 0


if __name__ == "__main__":
    raise SystemExit(main())
