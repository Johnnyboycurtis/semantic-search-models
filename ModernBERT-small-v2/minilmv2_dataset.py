"""
Dataset preparation and caching for Stage 3 MiniLMv2 distillation.

Packs text from the base parquet dataset and optional extra CSV into fixed-length
chunks (with zero padding) and caches the resulting Arrow dataset to disk.
Can be run standalone to pre-build the cache, or imported by minilmv2_distill.py.
"""

import os
from datasets import Dataset, concatenate_datasets, load_dataset, load_from_disk
from transformers import AutoTokenizer

# --- Default Configuration (used when run standalone) ---
TEACHER_ID = "Alibaba-NLP/gte-modernbert-base"
TRAIN_FILE = "/home/jonathan/Projects/semantic-search-models/ModernBERT-small-v2/mlm/data/mlm_dataset.parquet"
EXTRA_CSV_FILE = "/home/jonathan/Projects/semantic-search-models/data/gemma4_knowledge.csv"
MAX_LENGTH = 2048
DATASET_CACHE_DIR = "/home/jonathan/Projects/semantic-search-models/ModernBERT-small-v2/mlm/data/packed_with_gemma4"


def tokenize_fn(batch: dict, tokenizer, max_length: int) -> dict:
    """Tokenize each document individually, truncating and padding to max_length."""
    texts = [t if isinstance(t, str) else "" for t in batch["text"]]
    return tokenizer(
        texts,
        truncation=True,
        max_length=max_length,
        padding="max_length",
        return_token_type_ids=False,
    )


def load_or_build_dataset(
    train_file: str,
    tokenizer,
    max_length: int,
    cache_dir: str,
    extra_csv_file: str | None = None,
) -> Dataset:
    """Load the packed tokenized dataset from disk if cached, otherwise build and cache it."""
    if os.path.exists(os.path.join(cache_dir, "dataset_info.json")):
        print(f"Loading cached dataset from {cache_dir}", flush=True)
        tokenized = load_from_disk(cache_dir)
    else:
        print(f"Building and caching dataset to {cache_dir}...", flush=True)
        raw_ds = load_dataset("parquet", data_files={"train": train_file})["train"] #.select(range(1000))
        print(f"Loaded parquet dataset: {len(raw_ds):,} rows", flush=True)
        datasets_to_merge = [raw_ds.select_columns(["text"])]

        if extra_csv_file:
            print(f"Attaching extra CSV dataset from {extra_csv_file}...", flush=True)
            extra_ds = load_dataset("csv", data_files={"train": extra_csv_file})["train"] #.select(range(500))
            print(f"Loaded extra CSV dataset: {len(extra_ds):,} rows", flush=True)
            datasets_to_merge.append(extra_ds.select_columns(["text"]))

        combined_ds = (
            concatenate_datasets(datasets_to_merge)
            if len(datasets_to_merge) > 1
            else datasets_to_merge[0]
        )
        print(f"Combined dataset: {len(combined_ds):,} rows", flush=True)
        tokenized = combined_ds.map(
            tokenize_fn,
            batched=True,
            fn_kwargs={"tokenizer": tokenizer, "max_length": max_length},
            remove_columns=combined_ds.column_names,
            num_proc=8,
        )
        parent_dir = os.path.dirname(cache_dir)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        tokenized.save_to_disk(cache_dir)

    tokenized.set_format(type="torch", columns=["input_ids", "attention_mask"])
    return tokenized


def main():
    tokenizer = AutoTokenizer.from_pretrained(TEACHER_ID)
    ds = load_or_build_dataset(
        TRAIN_FILE,
        tokenizer,
        MAX_LENGTH,
        DATASET_CACHE_DIR,
        extra_csv_file=EXTRA_CSV_FILE,
    )
    print(f"Dataset ready: {len(ds)} rows of length {MAX_LENGTH}.")


if __name__ == "__main__":
    main()
