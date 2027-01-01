"""
markdown_news_parser.py

Parses 2026 global news cycle Markdown documents (e.g. news_cycle_doc.md) into
structured NewsEvent objects with event ID, batch, category, and event text.
"""

from __future__ import annotations

import argparse
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Union

ITEM_PATTERN = re.compile(r"^(\d+)\.\s+(.*)$")
BATCH_PATTERN = re.compile(r"^##\s+(.*)$")
CATEGORY_PATTERN = re.compile(r"^###\s+(.*)$")
H1_PATTERN = re.compile(r"^#\s+(.*)$")


@dataclass(frozen=True)
class NewsEvent:
    id: int
    batch: str
    category: str
    event: str

    def to_dict(self) -> Dict[str, Union[int, str]]:
        return asdict(self)


def parse_news_markdown(
    file_path: Union[str, Path],
    strict_unique_ids: bool = True,
) -> List[NewsEvent]:
    """
    Parse a Markdown file of numbered news events into a list of NewsEvent objects.

    Tracks `##` headings as `batch` and `###` headings as `category`.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Markdown file not found: {path.resolve()}")

    events: List[NewsEvent] = []
    seen_ids: set[int] = set()
    current_batch = "Default"
    current_category = "Uncategorized"

    with path.open("r", encoding="utf-8") as f:
        for line_num, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue

            if H1_PATTERN.match(line):
                continue

            batch_match = BATCH_PATTERN.match(line)
            if batch_match:
                current_batch = batch_match.group(1).strip()
                continue

            cat_match = CATEGORY_PATTERN.match(line)
            if cat_match:
                current_category = cat_match.group(1).strip()
                continue

            item_match = ITEM_PATTERN.match(line)
            if item_match:
                event_id = int(item_match.group(1))
                event_text = item_match.group(2).strip()

                if strict_unique_ids and event_id in seen_ids:
                    raise ValueError(
                        f"Duplicate event ID {event_id} at {path}:{line_num}"
                    )
                seen_ids.add(event_id)

                events.append(
                    NewsEvent(
                        id=event_id,
                        batch=current_batch,
                        category=current_category,
                        event=event_text,
                    )
                )

    return events


def parse_markdown_to_list(
    file_path: Union[str, Path], include_metadata: bool = False
) -> List[Union[str, Dict[str, Union[int, str]]]]:
    """Backward-compatible wrapper returning either flat strings or dicts."""
    events = parse_news_markdown(file_path)
    if include_metadata:
        return [e.to_dict() for e in events]
    return [e.event for e in events]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect and validate a parsed news cycle Markdown file."
    )
    parser.add_argument(
        "file",
        nargs="?",
        default=str(Path(__file__).with_name("news_cycle_doc.md")),
        help="Path to the Markdown file (default: news_cycle_doc.md)",
    )
    args = parser.parse_args()

    events = parse_news_markdown(args.file)
    ids = [e.id for e in events]
    print(f"Parsed {len(events)} events from {args.file}")
    if events:
        print(f"ID range: {min(ids)}..{max(ids)}")
        counts = Counter(e.category for e in events)
        print(f"Categories ({len(counts)}):")
        for cat, count in counts.items():
            print(f"  - {cat}: {count}")
        print("\nFirst event:", events[0])
        print("Last event:", events[-1])


if __name__ == "__main__":
    main()
