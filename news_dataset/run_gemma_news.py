#!/usr/bin/env python3
"""
run_gemma_news.py

Resumable, concurrent runner that sends each 2026 news event from
news_cycle_doc.md to Gemma 4 via the Google GenAI API, capturing thinking
tokens, grounding metadata, and the full raw API response to a JSONL file.

Features:
- Pause/resume: reads completed event IDs from the output JSONL and skips them.
- Crash-safe writes: appends + flushes + fsyncs every record under a lock;
  tolerates a truncated trailing line on resume.
- Separate errors log: failures go to <output_stem>.errors.jsonl so re-running
  automatically retries failed events.
- Graceful shutdown: Ctrl+C / SIGTERM finishes in-flight requests and stops cleanly.
- Exponential backoff with jitter for 429s, 5xxs, timeouts, and network drops.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import signal
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from tqdm import tqdm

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


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_completed_ids(output_path: Path) -> Tuple[Set[int], int]:
    """
    Scan an existing output JSONL file for completed event IDs.

    Returns (completed_ids, malformed_line_count).
    Malformed lines (e.g. from a mid-write crash) are skipped with a warning.
    """
    completed: Set[int] = set()
    malformed = 0
    if not output_path.exists():
        return completed, malformed

    with output_path.open("r", encoding="utf-8") as f:
        for line_num, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                event_id = record.get("id")
                if isinstance(event_id, int):
                    completed.add(event_id)
                else:
                    malformed += 1
            except json.JSONDecodeError:
                malformed += 1
                tqdm.write(
                    f"[warn] Skipping malformed JSON at {output_path}:{line_num}"
                )

    return completed, malformed


def extract_response_fields(response: Any) -> Dict[str, Any]:
    """
    Extract convenient top-level fields (thoughts, answer, usage, grounding)
    alongside the full raw Pydantic model dump.
    """
    thought_chunks: List[str] = []
    answer_chunks: List[str] = []
    finish_reason: Optional[str] = None
    grounding_metadata: Any = None

    candidates = getattr(response, "candidates", None) or []
    if candidates:
        cand = candidates[0]
        fr = getattr(cand, "finish_reason", None)
        finish_reason = str(fr) if fr is not None else None

        gm = getattr(cand, "grounding_metadata", None)
        if gm is not None:
            grounding_metadata = (
                gm.model_dump(mode="json") if hasattr(gm, "model_dump") else gm
            )

        content = getattr(cand, "content", None)
        parts = getattr(content, "parts", None) or [] if content else []
        for part in parts:
            text = getattr(part, "text", None)
            if not text:
                continue
            if getattr(part, "thought", False):
                thought_chunks.append(text)
            else:
                answer_chunks.append(text)

    # Fallback if candidate parts didn't yield answer text
    if not answer_chunks:
        fallback_text = getattr(response, "text", None)
        if fallback_text:
            answer_chunks.append(fallback_text)

    usage = getattr(response, "usage_metadata", None)
    usage_dict = (
        usage.model_dump(mode="json")
        if usage is not None and hasattr(usage, "model_dump")
        else None
    )

    raw_response = (
        response.model_dump(mode="json")
        if hasattr(response, "model_dump")
        else str(response)
    )

    return {
        "thought_text": "\n".join(thought_chunks),
        "answer_text": "\n".join(answer_chunks),
        "finish_reason": finish_reason,
        "usage_metadata": usage_dict,
        "grounding_metadata": grounding_metadata,
        "raw_response": raw_response,
    }


def is_fatal_api_error(exc: Exception) -> bool:
    """
    Return True for non-retryable client/auth errors (e.g. bad API key, invalid
    model or request schema) where retrying would only waste time.
    """
    code = getattr(exc, "code", None)
    if isinstance(code, int) and code in (400, 401, 403, 404):
        return True
    return False


class GemmaNewsRunner:
    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        system_prompt: str,
        thinking_level: str,
        include_thoughts: bool,
        use_google_search: bool,
        timeout_seconds: float,
        max_retries: int,
        base_delay: float,
        max_delay: float,
        stop_event: threading.Event,
    ) -> None:
        from google import genai
        from google.genai import types

        self.types = types
        self.model = model
        self.thinking_level = thinking_level
        self.include_thoughts = include_thoughts
        self.use_google_search = use_google_search
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.max_delay = max_delay
        self.stop_event = stop_event

        # google-genai HttpOptions.timeout is in milliseconds.
        http_options = types.HttpOptions(timeout=int(timeout_seconds * 1000))
        self.client = genai.Client(api_key=api_key, http_options=http_options)

        tools = (
            [types.Tool(google_search=types.GoogleSearch())]
            if use_google_search
            else None
        )
        thinking_config = types.ThinkingConfig(
            thinking_level=thinking_level,
            include_thoughts=include_thoughts,
        )
        self.config = types.GenerateContentConfig(
            thinking_config=thinking_config,
            tools=tools,
            system_instruction=[types.Part.from_text(text=system_prompt)],
        )

    def _sleep_interruptible(self, seconds: float) -> bool:
        """Sleep up to `seconds`, returning True immediately if stop_event is set."""
        return self.stop_event.wait(timeout=seconds)

    def process_event(self, event: NewsEvent) -> Tuple[bool, Dict[str, Any]]:
        """
        Call the API for a single NewsEvent with retries and exponential backoff.

        Returns (success, record_dict).
        """
        user_query = f"Event #{event.id} ({event.category}): {event.event}"
        contents = [
            self.types.Content(
                role="user",
                parts=[
                    self.types.Part.from_text(text=USER_PROMPT_PREFIX),
                    self.types.Part.from_text(text=user_query),
                ],
            )
        ]

        last_error: Optional[Exception] = None
        t0 = time.monotonic()

        for attempt in range(1, self.max_retries + 1):
            if self.stop_event.is_set():
                return False, {
                    "id": event.id,
                    "batch": event.batch,
                    "category": event.category,
                    "event": event.event,
                    "error_type": "Interrupted",
                    "error_message": "Stopped before request due to shutdown signal.",
                    "attempts": attempt - 1,
                    "created_at_utc": utc_now_iso(),
                }

            try:
                response = self.client.models.generate_content(
                    model=self.model,
                    contents=contents,
                    config=self.config,
                )
                extracted = extract_response_fields(response)

                if not extracted["answer_text"] and not extracted["thought_text"]:
                    raise RuntimeError(
                        f"Empty model response (finish_reason={extracted['finish_reason']})"
                    )

                latency_s = round(time.monotonic() - t0, 3)
                record: Dict[str, Any] = {
                    "id": event.id,
                    "batch": event.batch,
                    "category": event.category,
                    "event": event.event,
                    "user_query": user_query,
                    "model": self.model,
                    "thinking_level": self.thinking_level,
                    "include_thoughts": self.include_thoughts,
                    "google_search": self.use_google_search,
                    "attempts": attempt,
                    "latency_s": latency_s,
                    "created_at_utc": utc_now_iso(),
                    **extracted,
                }
                return True, record

            except Exception as exc:  # noqa: BLE001
                last_error = exc
                if is_fatal_api_error(exc) or attempt == self.max_retries:
                    break

                # Exponential backoff with full jitter
                cap = min(self.max_delay, self.base_delay * (2 ** (attempt - 1)))
                delay = random.uniform(cap * 0.5, cap)
                tqdm.write(
                    f"[retry] Event #{event.id} attempt {attempt}/{self.max_retries} "
                    f"failed ({type(exc).__name__}: {exc}). Retrying in {delay:.1f}s..."
                )
                if self._sleep_interruptible(delay):
                    break

        latency_s = round(time.monotonic() - t0, 3)
        error_record: Dict[str, Any] = {
            "id": event.id,
            "batch": event.batch,
            "category": event.category,
            "event": event.event,
            "model": self.model,
            "attempts": attempt,
            "latency_s": latency_s,
            "error_type": type(last_error).__name__ if last_error else "UnknownError",
            "error_code": getattr(last_error, "code", None),
            "error_message": str(last_error) if last_error else "Unknown error",
            "created_at_utc": utc_now_iso(),
        }
        return False, error_record


def append_jsonl(
    file_handle: Any, lock: threading.Lock, record: Dict[str, Any]
) -> None:
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with lock:
        file_handle.write(line)
        file_handle.flush()
        os.fsync(file_handle.fileno())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Gemma 4 across 2026 news events with resumable JSONL output."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help=f"Input Markdown file (default: {DEFAULT_INPUT})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Output JSONL for successful responses (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--errors",
        type=Path,
        default=None,
        help="Errors JSONL path (default: <output_stem>.errors.jsonl alongside --output)",
    )
    parser.add_argument(
        "--system-prompt",
        type=Path,
        default=DEFAULT_SYSTEM_PROMPT,
        help=f"System prompt text/markdown file (default: {DEFAULT_SYSTEM_PROMPT})",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Model ID (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--thinking-level",
        default="MINIMAL",
        choices=["MINIMAL", "LOW", "MEDIUM", "HIGH"],
        help="ThinkingConfig.thinking_level (default: MINIMAL)",
    )
    parser.add_argument(
        "--no-thoughts",
        action="store_true",
        help="Disable include_thoughts in ThinkingConfig",
    )
    parser.add_argument(
        "--no-search",
        action="store_true",
        help="Disable Google Search grounding tool",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=5,
        help="Number of concurrent worker threads (default: 5)",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=6,
        help="Max attempts per event before logging to errors.jsonl (default: 6)",
    )
    parser.add_argument(
        "--base-delay",
        type=float,
        default=2.0,
        help="Base retry backoff delay in seconds (default: 2.0)",
    )
    parser.add_argument(
        "--max-delay",
        type=float,
        default=90.0,
        help="Maximum retry backoff delay in seconds (default: 90.0)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=180.0,
        help="Per-request HTTP timeout in seconds (default: 180.0)",
    )
    parser.add_argument(
        "--start-id",
        type=int,
        default=None,
        help="Optional minimum event ID to include (inclusive)",
    )
    parser.add_argument(
        "--end-id",
        type=int,
        default=None,
        help="Optional maximum event ID to include (inclusive)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional max number of pending events to process in this run",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Parse input, check resume state, and exit without calling the API",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.workers < 1:
        print("Error: --workers must be >= 1", file=sys.stderr)
        return 2

    errors_path = (
        args.errors
        if args.errors is not None
        else args.output.with_name(f"{args.output.stem}.errors.jsonl")
    )

    if not args.system_prompt.exists():
        print(
            f"Error: System prompt file not found: {args.system_prompt}",
            file=sys.stderr,
        )
        return 2
    system_prompt = args.system_prompt.read_text(encoding="utf-8").strip()

    all_events = parse_news_markdown(args.input)
    selected_events = [
        e
        for e in all_events
        if (args.start_id is None or e.id >= args.start_id)
        and (args.end_id is None or e.id <= args.end_id)
    ]

    completed_ids, malformed_lines = load_completed_ids(args.output)
    pending_events = [e for e in selected_events if e.id not in completed_ids]

    if args.limit is not None:
        pending_events = pending_events[: args.limit]

    already_done_in_selection = sum(
        1 for e in selected_events if e.id in completed_ids
    )

    print(
        f"Loaded {len(all_events)} total events | "
        f"Selected: {len(selected_events)} | "
        f"Already completed: {already_done_in_selection} | "
        f"To process this run: {len(pending_events)}"
    )
    if malformed_lines:
        print(f"Warning: Skipped {malformed_lines} malformed line(s) in {args.output}")
    print(f"Output JSONL: {args.output}")
    print(f"Errors JSONL: {errors_path}")
    print(
        f"Config: model={args.model}, thinking_level={args.thinking_level}, "
        f"include_thoughts={not args.no_thoughts}, google_search={not args.no_search}, "
        f"workers={args.workers}"
    )

    if args.dry_run:
        if pending_events:
            print(f"\nFirst pending event: {pending_events[0]}")
            print(f"Last pending event:  {pending_events[-1]}")
        else:
            print("\nNothing pending to run.")
        return 0

    if not pending_events:
        print("All selected events are already completed.")
        return 0

    try:
        from config import GEMINI_API_KEY as api_key
    except ImportError:
        print(
            "Error: Could not import GEMINI_API_KEY from news_dataset/config.py.",
            file=sys.stderr,
        )
        return 1

    if not api_key:
        print(
            "Error: GEMINI_API_KEY in news_dataset/config.py is empty.",
            file=sys.stderr,
        )
        return 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    errors_path.parent.mkdir(parents=True, exist_ok=True)

    stop_event = threading.Event()
    interrupt_count = 0

    def handle_signal(signum: int, _frame: Any) -> None:
        nonlocal interrupt_count
        interrupt_count += 1
        if interrupt_count == 1:
            tqdm.write(
                "\n[signal] Graceful shutdown requested — finishing in-flight "
                "requests and saving progress. Press Ctrl+C again to force quit."
            )
            stop_event.set()
        else:
            tqdm.write("\n[signal] Second interrupt received — exiting immediately.")
            os._exit(130)

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    runner = GemmaNewsRunner(
        api_key=api_key,
        model=args.model,
        system_prompt=system_prompt,
        thinking_level=args.thinking_level,
        include_thoughts=not args.no_thoughts,
        use_google_search=not args.no_search,
        timeout_seconds=args.timeout,
        max_retries=args.max_retries,
        base_delay=args.base_delay,
        max_delay=args.max_delay,
        stop_event=stop_event,
    )

    out_lock = threading.Lock()
    err_lock = threading.Lock()
    ok_count = 0
    err_count = 0
    total_tokens = 0
    thought_tokens = 0

    # Keep total bar aligned with full selection unless --limit was passed
    bar_total = (
        len(pending_events) if args.limit is not None else len(selected_events)
    )
    bar_initial = 0 if args.limit is not None else already_done_in_selection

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
        concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor,
    ):
        # Submit in bounded windows so Ctrl+C stops promptly without queueing
        # all 1,060 tasks into the executor immediately.
        pending_iter = iter(pending_events)
        in_flight: Dict[concurrent.futures.Future[Tuple[bool, Dict[str, Any]]], NewsEvent] = {}

        def submit_next() -> bool:
            if stop_event.is_set():
                return False
            try:
                ev = next(pending_iter)
            except StopIteration:
                return False
            fut = executor.submit(runner.process_event, ev)
            in_flight[fut] = ev
            return True

        for _ in range(args.workers):
            if not submit_next():
                break

        while in_flight:
            done, _ = concurrent.futures.wait(
                in_flight.keys(),
                return_when=concurrent.futures.FIRST_COMPLETED,
            )
            for fut in done:
                ev = in_flight.pop(fut)
                try:
                    success, record = fut.result()
                except Exception as exc:  # noqa: BLE001
                    success = False
                    record = {
                        "id": ev.id,
                        "batch": ev.batch,
                        "category": ev.category,
                        "event": ev.event,
                        "error_type": type(exc).__name__,
                        "error_message": str(exc),
                        "created_at_utc": utc_now_iso(),
                    }

                if success:
                    append_jsonl(out_f, out_lock, record)
                    ok_count += 1
                    usage = record.get("usage_metadata") or {}
                    total_tokens += int(usage.get("total_token_count") or 0)
                    thought_tokens += int(usage.get("thoughts_token_count") or 0)
                else:
                    # Don't pollute errors.jsonl with shutdown-cancelled tasks
                    if record.get("error_type") != "Interrupted":
                        append_jsonl(err_f, err_lock, record)
                        err_count += 1
                        tqdm.write(
                            f"[error] Event #{ev.id} failed permanently: "
                            f"{record.get('error_type')}: {record.get('error_message')}"
                        )

                pbar.update(1)
                pbar.set_postfix(
                    ok=ok_count,
                    err=err_count,
                    tok=total_tokens,
                    think_tok=thought_tokens,
                    last=ev.id,
                )

                submit_next()

    remaining = len(pending_events) - ok_count
    print(
        f"\nRun finished | Saved this run: {ok_count} | Failed: {err_count} | "
        f"Remaining: {remaining} | Total tokens: {total_tokens:,} "
        f"(thoughts: {thought_tokens:,})"
    )
    return 1 if err_count > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
