"""
Stage 4A: Precompute Teacher Embedding Vectors for Dense Retrieval Distillation.

Encodes text from the base MLM parquet corpus + optional gemma4_knowledge.csv
using Alibaba-NLP/gte-modernbert-base and caches the resulting 1D vectors to
disk so Stage 4B (distil_train.py) does not need to keep the teacher on GPU.

Supports two projection modes:
  - PROJECTION_MODE = "svd"  (default, drop-in compatible with distil_train.py):
      Projects 768 -> 384 dims using UNCENTERED exact SVD (matching the Stage 1
      GUIDE principle from mlm/init_model_mlm.py so the origin and cosine
      geometry are preserved — unlike PCA, which mean-centers around mu).
  - PROJECTION_MODE = "none":
      Saves the full 768-dim teacher embeddings untouched (zero projection loss).
      Use this if Stage 4B uses a temporary Linear(384 -> 768) head or a
      dimension-agnostic pairwise similarity loss (cos(s_i, s_j) ~= cos(t_i, t_j)).
"""

import logging
import time
from pathlib import Path

import numpy as np
import torch
from datasets import concatenate_datasets, load_dataset
from sentence_transformers import SentenceTransformer, models

# --- Configuration ---
TEACHER_MODEL_NAME = "Alibaba-NLP/gte-modernbert-base"

# Student output embedding dimension (ModernBERT-small-v2 = 384).
STUDENT_DIMENSION = 384

# "svd"  -> uncentered exact SVD 768 -> 384 (drop-in for distil_train.py)
# "none" -> keep full 768-dim teacher vectors (no lossy compression)
PROJECTION_MODE = "svd"

RANDOM_SEED = 42

# Input corpora (same two sources used in Stage 3 MiniLMv2 distillation, plus
# the small high-quality Philosophy-of-Economics Hugging Face dataset).
# Paths are relative to ModernBERT-small-v2/ (adjust if running from elsewhere).
INPUT_PARQUET_PATH = "mlm/data/mlm_dataset.parquet"
EXTRA_CSV_PATH = "../data/gemma4_knowledge.csv"  # Set to None to skip
EXTRA_HF_DATASET = "johnnyboycurtis/Philosophy-of-Economics"  # Set to None to skip
EXTRA_HF_COLUMNS = ("text", "gemma4_text")  # Flattened into separate 'text' rows (~1,842 rows)

# Scientific / technical / StackOverflow corpus from BRIGHT-Pro (7 splits, 526,319 rows).
# Note: Only the 'documents' passages are loaded (no queries or relevance labels).
BRIGHT_DATASET = "yale-nlp/Bright-Pro"  # Set to None to skip
BRIGHT_CONFIG = "documents"
BRIGHT_TEXT_COLUMN = "content"

# Stage 4A dataset budget (~1.92M diverse rows total):
# - 1,000,000 rows from mlm_dataset.parquet (MS MARCO + Phil + NPR + Wiki40B)
# - All 388,334 rows from gemma4_knowledge.csv
# - All 526,319 rows from yale-nlp/Bright-Pro (documents)
# - All 1,842 rows from johnnyboycurtis/Philosophy-of-Economics
# Set any value to None to encode the entire source.
MAX_PARQUET_ROWS = 1_000_000
MAX_CSV_ROWS = None
MAX_BRIGHT_ROWS = None

OUTPUT_DATASET_PATH = "datasets/distillation_train_dataset"
TEACHER_REDUCED_SAVE_PATH = Path("teacher_model_reduced")

# Encoding settings tuned to be safe on an 8 GB RTX 4070 Laptop GPU.
# - MAX_SEQ_LENGTH = 2048 matches Stage 3 / student context length.
# - INFERENCE_BATCH_SIZE = 32 keeps peak VRAM comfortable on 8 GB (bump to
#   64-128 on an A100).
# - MAP_BATCH_SIZE = 1024 feeds a larger chunk to teacher_model.encode() at
#   once; SentenceTransformer internally sorts by length inside each encode()
#   call so similarly sized docs batch together, cutting padding & VRAM spikes.
MAX_SEQ_LENGTH = 2048
INFERENCE_BATCH_SIZE = 64
MAP_BATCH_SIZE = 1024

# Number of random documents used to fit the uncentered SVD projection matrix.
# 2,000 samples is noisy when estimating 384 directions; 20,000 is much cleaner
# and only takes a few extra seconds to encode.
SVD_SAMPLE_SIZE = 20_000

DTYPE = torch.bfloat16
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

logging.basicConfig(
    format="%(asctime)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S", level=logging.INFO
)


def load_combined_corpus(
    parquet_path: str,
    extra_csv_path: str | None = None,
    extra_hf_dataset: str | None = None,
    extra_hf_columns: tuple[str, ...] = ("text",),
    bright_dataset: str | None = None,
    bright_config: str = "documents",
    bright_text_column: str = "content",
    max_parquet_rows: int | None = None,
    max_csv_rows: int | None = None,
    max_bright_rows: int | None = None,
):
    """Load base parquet, optional CSV, optional HF dataset, and optional BRIGHT-Pro docs as 'text'."""
    logging.info(f"Loading parquet dataset from: {parquet_path}")
    parquet_ds = load_dataset("parquet", data_files=parquet_path, split="train")
    if "text" not in parquet_ds.column_names:
        raise ValueError(f"Missing 'text' column in parquet: {parquet_ds.column_names}")

    if max_parquet_rows is not None:
        n = min(len(parquet_ds), max_parquet_rows)
        parquet_ds = parquet_ds.select(range(n))
        logging.info(f"Subsampled parquet dataset to {n:,} rows for QA.")
    else:
        logging.info(f"Loaded full parquet dataset: {len(parquet_ds):,} rows.")

    datasets_to_merge = [parquet_ds.select_columns(["text"])]

    if extra_csv_path:
        logging.info(f"Loading extra CSV dataset from: {extra_csv_path}")
        csv_ds = load_dataset("csv", data_files=extra_csv_path, split="train")
        if "text" not in csv_ds.column_names:
            raise ValueError(f"Missing 'text' column in CSV: {csv_ds.column_names}")

        if max_csv_rows is not None:
            n = min(len(csv_ds), max_csv_rows)
            csv_ds = csv_ds.select(range(n))
            logging.info(f"Subsampled CSV dataset to {n:,} rows for QA.")
        else:
            logging.info(f"Loaded full CSV dataset: {len(csv_ds):,} rows.")

        datasets_to_merge.append(csv_ds.select_columns(["text"]))

    if extra_hf_dataset:
        logging.info(
            f"Loading extra HF dataset from: {extra_hf_dataset} (columns: {list(extra_hf_columns)})"
        )
        hf_ds = load_dataset(extra_hf_dataset, split="train")
        missing = [c for c in extra_hf_columns if c not in hf_ds.column_names]
        if missing:
            raise ValueError(f"Missing columns {missing} in {extra_hf_dataset}: {hf_ds.column_names}")

        # Flatten each requested text column into its own 'text' row.
        hf_parts = [
            hf_ds.select_columns([col]).rename_column(col, "text")
            if col != "text"
            else hf_ds.select_columns(["text"])
            for col in extra_hf_columns
        ]
        hf_flat = concatenate_datasets(hf_parts) if len(hf_parts) > 1 else hf_parts[0]
        logging.info(f"Loaded extra HF dataset (flattened): {len(hf_flat):,} rows.")
        datasets_to_merge.append(hf_flat)

    if bright_dataset:
        logging.info(f"Loading BRIGHT-Pro dataset: {bright_dataset} (config='{bright_config}', all splits)")
        bright_dict = load_dataset(bright_dataset, bright_config)
        bright_parts = []
        for split_name, split_ds in bright_dict.items():
            if bright_text_column not in split_ds.column_names:
                raise ValueError(
                    f"Missing '{bright_text_column}' in {bright_dataset}/{split_name}: {split_ds.column_names}"
                )
            renamed = split_ds.select_columns([bright_text_column]).rename_column(
                bright_text_column, "text"
            )
            bright_parts.append(renamed)
            logging.info(f"  - {split_name}: {len(renamed):,} rows")

        bright_all = concatenate_datasets(bright_parts)
        if max_bright_rows is not None:
            n = min(len(bright_all), max_bright_rows)
            bright_all = bright_all.shuffle(seed=RANDOM_SEED).select(range(n))
            logging.info(f"Subsampled BRIGHT-Pro to {n:,} rows (shuffled across all splits) for QA.")
        else:
            logging.info(f"Loaded full BRIGHT-Pro corpus: {len(bright_all):,} rows.")
        datasets_to_merge.append(bright_all)

    combined = (
        concatenate_datasets(datasets_to_merge)
        if len(datasets_to_merge) > 1
        else datasets_to_merge[0]
    )

    # Drop any null or empty rows so teacher_model.encode() never crashes mid-run.
    before = len(combined)
    combined = combined.filter(
        lambda x: isinstance(x["text"], str) and len(x["text"].strip()) > 0,
        num_proc=4,
    )
    dropped = before - len(combined)
    if dropped:
        logging.info(f"Dropped {dropped:,} null/empty rows.")

    logging.info(f"Combined dataset ready: {len(combined):,} rows.")
    return combined


def attach_uncentered_svd_projection(
    teacher_model: SentenceTransformer,
    dataset,
    target_dim: int,
    sample_size: int,
    batch_size: int,
    device: str,
    dtype: torch.dtype,
    seed: int,
) -> float:
    """
    Fit an uncentered exact SVD projection (teacher_dim -> target_dim) and attach
    it as a bias-free Dense layer on the teacher model (moved to `device`).

    Why uncentered SVD instead of PCA?
      - Standard PCA subtracts the mean vector (E - mu), which shifts the origin
        and distorts dot products / cosine similarity geometry.
      - Uncentered SVD factorizes E = U @ diag(S) @ Vt directly around the origin.
        Taking M = Vt[:target_dim, :] gives an orthonormal projection matrix
        (M @ M.T = I) that maximizes retained energy in Frobenius norm while
        preserving the origin.
    """
    teacher_dim = teacher_model.get_sentence_embedding_dimension()
    n_samples = min(len(dataset), sample_size)
    logging.info(
        f"Computing uncentered SVD ({teacher_dim} -> {target_dim}) on {n_samples:,} random rows..."
    )

    svd_sample = dataset.shuffle(seed=seed).select(range(n_samples))
    with torch.inference_mode():
        # Convert to float32 numpy for numerically accurate exact SVD.
        sample_embeddings = teacher_model.encode(
            svd_sample["text"],
            batch_size=batch_size,
            convert_to_numpy=True,
            show_progress_bar=True,
        ).astype(np.float32)

    # Exact deterministic SVD without mean-centering.
    _, singular_values, vt = np.linalg.svd(sample_embeddings, full_matrices=False)

    # Report how much total signal energy is kept after truncation (1.0 = lossless).
    total_energy = float(np.sum(singular_values ** 2))
    retained_energy = float(np.sum(singular_values[:target_dim] ** 2) / total_energy)
    logging.info(
        f"Uncentered SVD retained energy ({teacher_dim} -> {target_dim}): {retained_energy:.2%}"
    )

    # Build a bias-free Dense projection layer and move it to the SAME device as
    # the teacher model (fixes the CPU/CUDA mismatch bug from the earlier script).
    dense = models.Dense(
        in_features=teacher_dim,
        out_features=target_dim,
        bias=False,
        activation_function=torch.nn.Identity(),
    )
    svd_weights = torch.tensor(vt[:target_dim, :], dtype=dtype, device=device)
    dense.linear.weight = torch.nn.Parameter(svd_weights)
    dense.to(device)
    teacher_model.add_module("dense", dense)

    logging.info(
        f"SVD projection layer attached on {device}. New teacher output dim: {target_dim}"
    )
    return retained_energy


def main():
    total_start = time.perf_counter()

    # 1. Load Teacher Model
    t0 = time.perf_counter()
    logging.info(f"Loading teacher model: {TEACHER_MODEL_NAME} on {DEVICE}")
    teacher_model = SentenceTransformer(
        TEACHER_MODEL_NAME,
        device=DEVICE,
        model_kwargs={
            "attn_implementation": "sdpa",
            "dtype": DTYPE,
        },
    )
    teacher_model.max_seq_length = MAX_SEQ_LENGTH
    teacher_model.eval()
    logging.info(f"Teacher model loaded in {time.perf_counter() - t0:.2f}s")

    # 2. Load Combined Corpus (parquet + optional gemma4_knowledge.csv)
    t0 = time.perf_counter()
    dataset = load_combined_corpus(
        parquet_path=INPUT_PARQUET_PATH,
        extra_csv_path=EXTRA_CSV_PATH,
        extra_hf_dataset=EXTRA_HF_DATASET,
        extra_hf_columns=EXTRA_HF_COLUMNS,
        bright_dataset=BRIGHT_DATASET,
        bright_config=BRIGHT_CONFIG,
        bright_text_column=BRIGHT_TEXT_COLUMN,
        max_parquet_rows=MAX_PARQUET_ROWS,
        max_csv_rows=MAX_CSV_ROWS,
        max_bright_rows=MAX_BRIGHT_ROWS,
    )
    logging.info(f"Corpus loaded & filtered in {time.perf_counter() - t0:.2f}s")

    # 3. Optional Dimensionality Reduction (768 -> 384)
    teacher_dim = teacher_model.get_sentence_embedding_dimension()
    if PROJECTION_MODE == "svd" and STUDENT_DIMENSION < teacher_dim:
        t0 = time.perf_counter()
        attach_uncentered_svd_projection(
            teacher_model=teacher_model,
            dataset=dataset,
            target_dim=STUDENT_DIMENSION,
            sample_size=SVD_SAMPLE_SIZE,
            batch_size=INFERENCE_BATCH_SIZE,
            device=DEVICE,
            dtype=DTYPE,
            seed=RANDOM_SEED,
        )
        logging.info(f"SVD fitting & attachment finished in {time.perf_counter() - t0:.2f}s")
    elif PROJECTION_MODE == "none":
        logging.info(
            f"PROJECTION_MODE='none': keeping full {teacher_dim}-dim teacher vectors "
            "(zero compression loss; Stage 4B will need a 384->768 head or pairwise loss)."
        )
    else:
        logging.info(
            f"No dimension reduction applied (mode={PROJECTION_MODE}, "
            f"teacher={teacher_dim}, student={STUDENT_DIMENSION})."
        )

    # 4. Precompute Teacher Embeddings (with per-batch & total timing)
    total_rows = len(dataset)
    num_batches = (total_rows + MAP_BATCH_SIZE - 1) // MAP_BATCH_SIZE
    logging.info(
        f"Encoding {total_rows:,} rows across {num_batches} map batches "
        f"(inference_batch_size={INFERENCE_BATCH_SIZE}, map_batch_size={MAP_BATCH_SIZE})..."
    )

    encode_start = time.perf_counter()
    batch_stats = {"idx": 0, "rows_done": 0, "times": []}

    def map_embeddings(batch):
        b_start = time.perf_counter()
        with torch.inference_mode():
            embeddings = teacher_model.encode(
                batch["text"],
                batch_size=INFERENCE_BATCH_SIZE,
                show_progress_bar=False,
                convert_to_tensor=True,
            )
        b_time = time.perf_counter() - b_start
        b_rows = len(batch["text"])
        batch_stats["idx"] += 1
        batch_stats["rows_done"] += b_rows
        batch_stats["times"].append(b_time)
        rows_per_sec = b_rows / max(b_time, 1e-6)
        elapsed = time.perf_counter() - encode_start
        avg_rate = batch_stats["rows_done"] / max(elapsed, 1e-6)
        eta_sec = (total_rows - batch_stats["rows_done"]) / max(avg_rate, 1e-6)
        logging.info(
            f"[Batch {batch_stats['idx']}/{num_batches}] "
            f"{b_rows} rows in {b_time:.2f}s ({rows_per_sec:.1f} rows/s) | "
            f"avg {avg_rate:.1f} rows/s | ETA {eta_sec / 60:.1f}m"
        )
        # Store as float16 numpy arrays to cut disk usage in half vs. float32.
        return {"label": embeddings.half().cpu().numpy()}

    distill_dataset = dataset.map(
        map_embeddings,
        batched=True,
        batch_size=MAP_BATCH_SIZE,
    )
    encode_time = time.perf_counter() - encode_start
    avg_batch_time = sum(batch_stats["times"]) / max(1, len(batch_stats["times"]))
    logging.info(
        f"Encoding complete in {encode_time:.2f}s ({encode_time / 60:.2f}m) | "
        f"avg {avg_batch_time:.2f}s/map-batch ({total_rows / max(encode_time, 1e-6):.1f} rows/s)"
    )

    # 5. Save Dataset (and Reduced Teacher if SVD was attached)
    t0 = time.perf_counter()
    logging.info(f"Saving pre-computed dataset to: {OUTPUT_DATASET_PATH}")
    distill_dataset.save_to_disk(OUTPUT_DATASET_PATH)

    if PROJECTION_MODE == "svd" and STUDENT_DIMENSION < teacher_dim:
        teacher_model.save(str(TEACHER_REDUCED_SAVE_PATH))
        logging.info(f"SVD-reduced teacher model saved to: {TEACHER_REDUCED_SAVE_PATH}")
    logging.info(f"Saving finished in {time.perf_counter() - t0:.2f}s")

    total_time = time.perf_counter() - total_start
    logging.info(
        f"Stage 4A data preparation complete! Total time: {total_time:.2f}s ({total_time / 60:.2f}m)"
    )


if __name__ == "__main__":
    main()
