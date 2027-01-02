"""
Stage 5A: Dataset Preparation for Supervised Hard-Negative Contrastive Fine-Tuning.

Builds and caches the 15 named dataset splits (from 13 Hugging Face repos) defined
in STAGE5_DATASET_AND_LOSS_PLAN.md, plus the held-out Philosophy validation split.
Each split is saved individually under OUTPUT_DIR/<name>/ so interrupted runs skip
already-built splits and resume cleanly.

Usage:
    python stage5_dataset.py          # Build full ~1.06M-row mix
    python stage5_dataset.py --smoke  # Build tiny 200-row-per-split smoke test
"""

import argparse
import json
import os
import random
import re

from datasets import Dataset, load_dataset

# --- Configuration ---
OUTPUT_DIR = "datasets/stage5_datasets"
SEED = 42

QUERY_PREFIX = "search_query: "
DOC_PREFIX = "search_document: "

# Minimum quality scores for filtering nvidia/Retrieval-Synthetic-NVDocs-v1 pairs.
NVDOCS_MIN_OVERALL_SCORE = 4.0
NVDOCS_MIN_CONTEXT_SUPPORT = 4

# Target row counts per split (None = keep all rows).
TARGETS = {
    "msmarco": 250_000,
    "gooaq": 100_000,
    "natural_questions": 95_000,
    "hotpotqa": None,
    "trivia_qa": None,
    "stackexchange_money": None,
    "financial_qa_10k": None,
    "bekko_codesearch": None,
    "specter": 100_000,
    "miriad_qa": 90_000,
    "bekko_pubmed": None,
    "bekko_arxiv": None,
    "miriad_default": 75_000,
    "mldr": None,
    "nvdocs": 15_000,
    "philosophy": None,
    "world_events_2026": None,
}

BEKKO_NEG_COLS = [f"neg_{i}" for i in range(8, 16)]
BEKKO_NUM_NEGS = 3
MULTI_NEG_KEEP = 3

WHITESPACE_RE = re.compile(r"\s+")
NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]")


def normalize_text(text: str) -> str:
    """Lowercase, strip punctuation, and collapse whitespace for overlap checks."""
    cleaned = NON_ALNUM_RE.sub(" ", text.lower())
    return WHITESPACE_RE.sub(" ", cleaned).strip()


def text_ngrams(normalized: str, n: int = 6) -> set[str]:
    """Return word n-grams for approximate substring decontamination."""
    words = normalized.split()
    if len(words) < n:
        return set()
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def load_fiqa_query_filter() -> tuple[set[str], set[str]]:
    """Load BeIR/fiqa queries to decontaminate StackExchange Money."""
    print("Loading BeIR/fiqa queries for decontamination...", flush=True)
    fiqa_queries = load_dataset("BeIR/fiqa", "queries", split="queries")
    exact_set = set()
    ngram_set = set()
    for row in fiqa_queries:
        norm = normalize_text(row["text"])
        if not norm:
            continue
        exact_set.add(norm)
        ngram_set.update(text_ngrams(norm, n=6))
    print(
        f"Loaded {len(exact_set):,} normalized FiQA queries "
        f"({len(ngram_set):,} 6-grams).",
        flush=True,
    )
    return exact_set, ngram_set


def is_fiqa_overlap(query: str, exact_set: set[str], ngram_set: set[str]) -> bool:
    """Return True if a candidate query matches a FiQA query exactly or by 6-gram."""
    norm = normalize_text(query)
    if not norm:
        return True
    if norm in exact_set:
        return True
    candidate_ngrams = text_ngrams(norm, n=6)
    return bool(candidate_ngrams and (candidate_ngrams & ngram_set))


def subsample(ds: Dataset, max_rows: int | None, seed: int = SEED) -> Dataset:
    """Deterministically shuffle and cap a dataset if max_rows is set."""
    if max_rows is None or len(ds) <= max_rows:
        return ds
    return ds.shuffle(seed=seed).select(range(max_rows))


def is_valid_row(row: dict, cols: list[str]) -> bool:
    """Return True when every required text column is a non-empty string."""
    return all(isinstance(row[c], str) and bool(row[c].strip()) for c in cols)


def format_and_prefix(
    ds: Dataset,
    mapping: dict[str, str],
    doc_cols: list[str],
    max_rows: int | None,
) -> Dataset:
    """Select/rename columns, drop empty rows, subsample, and prepend task prefixes."""
    keep_src = list(mapping.keys())
    ds = ds.select_columns(keep_src)
    for src, dst in mapping.items():
        if src != dst:
            ds = ds.rename_column(src, dst)

    all_cols = ["anchor"] + doc_cols
    ds = ds.filter(is_valid_row, fn_kwargs={"cols": all_cols}, num_proc=4)
    ds = subsample(ds, max_rows)

    def add_prefixes(batch: dict) -> dict:
        out = {"anchor": [QUERY_PREFIX + q.strip() for q in batch["anchor"]]}
        for col in doc_cols:
            out[col] = [DOC_PREFIX + t.strip() for t in batch[col]]
        return out

    return ds.map(add_prefixes, batched=True, num_proc=4)


def split_exists(output_dir: str, name: str) -> bool:
    """Return True if a named split has already been saved to disk."""
    return os.path.isfile(os.path.join(output_dir, name, "dataset_info.json"))


def save_split(output_dir: str, name: str, ds: Dataset) -> None:
    """Save a processed dataset split to OUTPUT_DIR/<name>/."""
    dest = os.path.join(output_dir, name)
    os.makedirs(output_dir, exist_ok=True)
    ds.save_to_disk(dest)
    print(f"[SAVED] {name}: {len(ds):,} rows | cols={ds.column_names} -> {dest}", flush=True)


def build_bekko(config: str, max_rows: int | None) -> Dataset:
    """Load a bekko config and sample deeper negatives (neg_8..neg_15)."""
    ds = load_dataset("hotchpotch/bekko-embedding-v1-hard-negatives", config, split="train")
    ds = subsample(ds, max_rows)

    rng = random.Random(SEED)
    anchors, positives = [], []
    neg_lists = [[] for _ in range(BEKKO_NUM_NEGS)]

    for row in ds:
        query = row["query"]
        pos = row["pos"]
        if not (isinstance(query, str) and query.strip() and isinstance(pos, str) and pos.strip()):
            continue
        pool = [row[c] for c in BEKKO_NEG_COLS if isinstance(row[c], str) and row[c].strip()]
        if len(pool) < BEKKO_NUM_NEGS:
            continue
        picked = rng.sample(pool, BEKKO_NUM_NEGS)
        anchors.append(QUERY_PREFIX + query.strip())
        positives.append(DOC_PREFIX + pos.strip())
        for i, neg in enumerate(picked):
            neg_lists[i].append(DOC_PREFIX + neg.strip())

    data = {"anchor": anchors, "positive": positives}
    for i in range(BEKKO_NUM_NEGS):
        data[f"negative_{i + 1}"] = neg_lists[i]
    return Dataset.from_dict(data)


def build_miriad(config: str, text_col: str, max_rows: int) -> Dataset:
    """Stream a subset of tomaarsen/miriad-4.4M-split without full multi-GB download."""
    stream = load_dataset("tomaarsen/miriad-4.4M-split", config, split="train", streaming=True)
    anchors, positives = [], []
    for row in stream:
        q = row["question"]
        p = row[text_col]
        if not (isinstance(q, str) and q.strip() and isinstance(p, str) and p.strip()):
            continue
        anchors.append(QUERY_PREFIX + q.strip())
        positives.append(DOC_PREFIX + p.strip())
        if len(anchors) >= max_rows:
            break
    return Dataset.from_dict({"anchor": anchors, "positive": positives})


def build_stackexchange_money(max_rows: int | None) -> Dataset:
    """Load StackExchange Money and drop rows overlapping BeIR/fiqa queries."""
    exact_set, ngram_set = load_fiqa_query_filter()
    ds = load_dataset("mlfoundations-dev/stackexchange_money", split="train")
    before = len(ds)
    ds = ds.filter(
        lambda row: not is_fiqa_overlap(row["instruction"], exact_set, ngram_set)
    )
    print(
        f"StackExchange Money decontaminated: kept {len(ds):,} / {before:,} rows "
        f"(dropped {before - len(ds):,} overlapping FiQA queries).",
        flush=True,
    )
    return format_and_prefix(
        ds,
        mapping={"instruction": "anchor", "completion": "positive"},
        doc_cols=["positive"],
        max_rows=max_rows,
    )


def build_nvdocs(max_rows: int) -> Dataset:
    """Extract high-scoring chunk-level triplets from nvidia/Retrieval-Synthetic-NVDocs-v1."""
    ds = load_dataset("nvidia/Retrieval-Synthetic-NVDocs-v1", split="train")
    rng = random.Random(SEED)
    anchors, positives, negatives = [], [], []

    for row in ds:
        chunks = row["chunks"]
        if len(chunks) < 2:
            continue
        chunk_by_id = {c["chunk_id"]: c["text"] for c in chunks}
        qa_pairs = row["deduplicated_qa_pairs"]
        evals = row["qa_evaluations"]["evaluations"]

        for pair, ev in zip(qa_pairs, evals):
            if ev["overall"]["score"] < NVDOCS_MIN_OVERALL_SCORE:
                continue
            if ev["context_support"]["score"] < NVDOCS_MIN_CONTEXT_SUPPORT:
                continue

            seg_ids = [sid for sid in pair["segment_ids"] if sid in chunk_by_id]
            if not seg_ids:
                continue
            neg_ids = [cid for cid in chunk_by_id if cid not in seg_ids]
            if not neg_ids:
                continue

            query = pair["question"]
            pos_text = "\n\n".join(chunk_by_id[sid] for sid in seg_ids)
            neg_text = chunk_by_id[rng.choice(neg_ids)]
            if not (query.strip() and pos_text.strip() and neg_text.strip()):
                continue

            anchors.append(QUERY_PREFIX + query.strip())
            positives.append(DOC_PREFIX + pos_text.strip())
            negatives.append(DOC_PREFIX + neg_text.strip())

            if len(anchors) >= max_rows:
                return Dataset.from_dict(
                    {"anchor": anchors, "positive": positives, "negative": negatives}
                )

    return Dataset.from_dict(
        {"anchor": anchors, "positive": positives, "negative": negatives}
    )


def build_world_events_2026(max_rows: int | None) -> Dataset:
    """Flatten event and JSON-encoded web_search_queries against answer_text."""
    ds = load_dataset("johnnyboycurtis/2026-World-Events", split="train")
    anchors, positives = [], []

    for row in ds:
        answer = row["answer_text"]
        if not (isinstance(answer, str) and answer.strip()):
            continue
        doc = DOC_PREFIX + answer.strip()
        queries = []

        event = row["event"]
        if isinstance(event, str) and event.strip():
            queries.append(event.strip())

        raw_wsq = row["web_search_queries"]
        if isinstance(raw_wsq, str) and raw_wsq.strip():
            parsed = json.loads(raw_wsq)
            for q in parsed:
                if isinstance(q, str) and q.strip():
                    queries.append(q.strip())

        for q in dict.fromkeys(queries):
            anchors.append(QUERY_PREFIX + q)
            positives.append(doc)

    result = Dataset.from_dict({"anchor": anchors, "positive": positives})
    return subsample(result, max_rows)


def build_all(output_dir: str, smoke: bool) -> None:
    """Build and cache every Stage 5 dataset split (skipping already-saved ones)."""

    def cap(name: str) -> int | None:
        if smoke:
            return 200
        return TARGETS[name]

    multi_neg_cols = [f"negative_{i}" for i in range(1, MULTI_NEG_KEEP + 1)]
    multi_neg_map = {f"negative_{i}": f"negative_{i}" for i in range(1, MULTI_NEG_KEEP + 1)}

    builders = {
        "msmarco": lambda: format_and_prefix(
            load_dataset(
                "sentence-transformers/msmarco-co-condenser-margin-mse-sym-mnrl-mean-v1",
                "triplet",
                split="train",
            ),
            {"query": "anchor", "positive": "positive", "negative": "negative"},
            ["positive", "negative"],
            cap("msmarco"),
        ),
        "gooaq": lambda: format_and_prefix(
            load_dataset("tomaarsen/gooaq-hard-negatives", "triplet-5", split="train"),
            {"question": "anchor", "answer": "positive", **multi_neg_map},
            ["positive", *multi_neg_cols],
            cap("gooaq"),
        ),
        "natural_questions": lambda: format_and_prefix(
            load_dataset(
                "tomaarsen/natural-questions-hard-negatives", "triplet-5", split="train"
            ),
            {"query": "anchor", "answer": "positive", **multi_neg_map},
            ["positive", *multi_neg_cols],
            cap("natural_questions"),
        ),
        "hotpotqa": lambda: format_and_prefix(
            load_dataset("sentence-transformers/hotpotqa", "triplet", split="train"),
            {"anchor": "anchor", "positive": "positive", "negative": "negative"},
            ["positive", "negative"],
            cap("hotpotqa"),
        ),
        "trivia_qa": lambda: format_and_prefix(
            load_dataset(
                "sentence-transformers/trivia-qa-triplet", "triplet", split="train"
            ),
            {"anchor": "anchor", "positive": "positive", "negative": "negative"},
            ["positive", "negative"],
            cap("trivia_qa"),
        ),
        "stackexchange_money": lambda: build_stackexchange_money(cap("stackexchange_money")),
        "financial_qa_10k": lambda: format_and_prefix(
            load_dataset("virattt/financial-qa-10K", split="train"),
            {"question": "anchor", "context": "positive"},
            ["positive"],
            cap("financial_qa_10k"),
        ),
        "bekko_codesearch": lambda: build_bekko("codesearch", cap("bekko_codesearch")),
        "specter": lambda: format_and_prefix(
            load_dataset("sentence-transformers/specter", "triplet", split="train"),
            {"anchor": "anchor", "positive": "positive", "negative": "negative"},
            ["positive", "negative"],
            cap("specter"),
        ),
        "miriad_qa": lambda: build_miriad("question-answer", "answer", cap("miriad_qa")),
        "bekko_pubmed": lambda: build_bekko("pubmed", cap("bekko_pubmed")),
        "bekko_arxiv": lambda: build_bekko("arxiv", cap("bekko_arxiv")),
        "miriad_default": lambda: build_miriad(
            "default", "passage_text", cap("miriad_default")
        ),
        "mldr": lambda: format_and_prefix(
            load_dataset("sentence-transformers/mldr", "en-triplet", split="train"),
            {"anchor": "anchor", "positive": "positive", "negative": "negative"},
            ["positive", "negative"],
            cap("mldr"),
        ),
        "nvdocs": lambda: build_nvdocs(cap("nvdocs")),
        "philosophy": lambda: format_and_prefix(
            load_dataset(
                "johnnyboycurtis/Philosophical-Triplets-Retrieval", split="train"
            ),
            {"query": "anchor", "positive": "positive", "negative": "negative"},
            ["positive", "negative"],
            cap("philosophy"),
        ),
        "philosophy_val": lambda: format_and_prefix(
            load_dataset(
                "johnnyboycurtis/Philosophical-Triplets-Retrieval", split="validation"
            ),
            {"query": "anchor", "positive": "positive", "negative": "negative"},
            ["positive", "negative"],
            200 if smoke else None,
        ),
        "world_events_2026": lambda: build_world_events_2026(cap("world_events_2026")),
    }

    for name, fn in builders.items():
        if split_exists(output_dir, name):
            print(f"[SKIP] {name} already cached at {output_dir}/{name}", flush=True)
            continue
        print(f"\n[BUILD] {name}...", flush=True)
        save_split(output_dir, name, fn())


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Stage 5 cached datasets.")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Cap every split to 200 rows for a fast end-to-end smoke test.",
    )
    parser.add_argument(
        "--output-dir",
        default=OUTPUT_DIR,
        help=f"Directory to save cached splits (default: {OUTPUT_DIR}).",
    )
    args = parser.parse_args()
    build_all(args.output_dir, smoke=args.smoke)
    print(f"\nStage 5 dataset preparation complete -> {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
