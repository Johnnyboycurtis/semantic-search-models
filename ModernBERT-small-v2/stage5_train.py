"""
Stage 5B: Supervised Hard-Negative Contrastive Fine-Tuning (with Crash-Safe Resume).

Loads the cached multi-dataset splits produced by stage5_dataset.py, attaches the
tailored Sentence Transformers v5+ loss assigned to each dataset in
STAGE5_DATASET_AND_LOSS_PLAN.md, and trains for 1 epoch on a single GPU using
float32 master weights with bfloat16 autocast and gradient checkpointing.

Re-running this script after a crash or disconnect automatically resumes from
the newest complete checkpoint in OUTPUT_DIR.
"""

import os
import re

import torch
from datasets import load_from_disk
from sentence_transformers import SentenceTransformer
from sentence_transformers.base.sampler import BatchSamplers
from sentence_transformers.sentence_transformer.evaluation import TripletEvaluator
from sentence_transformers.sentence_transformer.losses import (
    CachedGISTEmbedLoss,
    CachedMultipleNegativesRankingLoss,
)
from sentence_transformers.sentence_transformer.trainer import SentenceTransformerTrainer
from sentence_transformers.sentence_transformer.training_args import (
    SentenceTransformerTrainingArguments,
)

# --- Configuration ---
STUDENT_MODEL_PATH = "ModernBERT-small-distilled-v2/final"
GUIDE_MODEL_ID = "Alibaba-NLP/gte-modernbert-base"
DATASET_DIR = "datasets/stage5_datasets"
OUTPUT_DIR = "ModernBERT-small-v2-stage5"

MAX_SEQ_LENGTH = 2048
EPOCHS = 1
LEARNING_RATE = 3e-5
WARMUP_RATIO = 0.1
WEIGHT_DECAY = 0.01

# Effective batch size for in-batch negatives (decoupled from VRAM via GradCache).
BATCH_SIZE = 128
MINI_BATCH_SIZE = 32
LONG_MINI_BATCH_SIZE = 16

SCALE = 20.0
TEMPERATURE = 0.05
GIST_MARGIN = 0.05
HARDNESS_STRENGTH = 5.0

EVAL_STEPS = 1000
SAVE_STEPS = 1000
LOGGING_STEPS = 100

# Tailored loss groups matching STAGE5_DATASET_AND_LOSS_PLAN.md.
GIST_DATASETS = (
    "stackexchange_money",
    "bekko_codesearch",
    "bekko_pubmed",
    "bekko_arxiv",
    "miriad_qa",
    "miriad_default",
    "philosophy",
    "world_events_2026",
)
CMNRL_4DIR_DATASETS = (
    "hotpotqa",
    "trivia_qa",
    "financial_qa_10k",
    "specter",
    "mldr",
)
CMNRL_HARD_DATASETS = (
    "msmarco",
    "gooaq",
    "natural_questions",
    "nvdocs",
)
LONG_CONTEXT_DATASETS = {"miriad_default", "mldr", "nvdocs", "world_events_2026"}


def find_latest_valid_checkpoint(output_dir: str) -> str | None:
    """Return the newest complete checkpoint-* directory in output_dir, or None."""
    if not os.path.isdir(output_dir):
        return None
    candidates = []
    for name in os.listdir(output_dir):
        match = re.fullmatch(r"checkpoint-(\d+)", name)
        if not match:
            continue
        ckpt_path = os.path.join(output_dir, name)
        required = ("trainer_state.json", "optimizer.pt", "scheduler.pt")
        if all(os.path.isfile(os.path.join(ckpt_path, f)) for f in required):
            candidates.append((int(match.group(1)), ckpt_path))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def load_stage5_datasets(dataset_dir: str) -> tuple[dict, object]:
    """Load all cached Stage 5 training splits and the held-out Philosophy eval split."""
    all_names = (*GIST_DATASETS, *CMNRL_4DIR_DATASETS, *CMNRL_HARD_DATASETS)
    train_datasets = {}
    for name in all_names:
        path = os.path.join(dataset_dir, name)
        if not os.path.isfile(os.path.join(path, "dataset_info.json")):
            raise FileNotFoundError(
                f"Missing cached split '{name}' at {path}. Run stage5_dataset.py first."
            )
        ds = load_from_disk(path)
        train_datasets[name] = ds
        print(f"Loaded {name}: {len(ds):,} rows | cols={ds.column_names}", flush=True)

    val_path = os.path.join(dataset_dir, "philosophy_val")
    if not os.path.isfile(os.path.join(val_path, "dataset_info.json")):
        raise FileNotFoundError(
            f"Missing held-out eval split at {val_path}. Run stage5_dataset.py first."
        )
    val_ds = load_from_disk(val_path)
    print(f"Loaded philosophy_val: {len(val_ds):,} rows", flush=True)
    return train_datasets, val_ds


def build_losses(
    model: SentenceTransformer,
    guide: SentenceTransformer,
) -> dict:
    """Create the per-dataset loss mapping matching STAGE5_DATASET_AND_LOSS_PLAN.md."""
    losses = {}

    for name in GIST_DATASETS:
        mbs = LONG_MINI_BATCH_SIZE if name in LONG_CONTEXT_DATASETS else MINI_BATCH_SIZE
        losses[name] = CachedGISTEmbedLoss(
            model=model,
            guide=guide,
            temperature=TEMPERATURE,
            mini_batch_size=mbs,
            margin_strategy="relative",
            margin=GIST_MARGIN,
            contrast_positives=False,
        )

    for name in CMNRL_4DIR_DATASETS:
        mbs = LONG_MINI_BATCH_SIZE if name in LONG_CONTEXT_DATASETS else MINI_BATCH_SIZE
        losses[name] = CachedMultipleNegativesRankingLoss(
            model=model,
            scale=SCALE,
            mini_batch_size=mbs,
            directions=("query_to_doc", "query_to_query", "doc_to_query", "doc_to_doc"),
            partition_mode="joint",
        )

    for name in CMNRL_HARD_DATASETS:
        mbs = LONG_MINI_BATCH_SIZE if name in LONG_CONTEXT_DATASETS else MINI_BATCH_SIZE
        losses[name] = CachedMultipleNegativesRankingLoss(
            model=model,
            scale=SCALE,
            mini_batch_size=mbs,
            directions=("query_to_doc",),
            partition_mode="joint",
            hardness_mode="hard_negatives",
            hardness_strength=HARDNESS_STRENGTH,
        )

    return losses


def main() -> None:
    print(f"Loading student model from: {STUDENT_MODEL_PATH}", flush=True)
    # Keep student master weights in float32; bf16=True handles mixed-precision autocast.
    student_model = SentenceTransformer(
        STUDENT_MODEL_PATH,
        model_kwargs={"attn_implementation": "sdpa", "device_map": "cuda"},
    )
    student_model.max_seq_length = MAX_SEQ_LENGTH
    for param in student_model.parameters():
        param.requires_grad = True

    print(f"Loading frozen guide model: {GUIDE_MODEL_ID}", flush=True)
    guide_model = SentenceTransformer(
        GUIDE_MODEL_ID,
        model_kwargs={
            "dtype": torch.bfloat16,
            "attn_implementation": "sdpa",
            "device_map": "cuda",
        },
    )
    guide_model.max_seq_length = MAX_SEQ_LENGTH
    guide_model.eval()
    for param in guide_model.parameters():
        param.requires_grad = False

    train_datasets, val_ds = load_stage5_datasets(DATASET_DIR)
    loss_map = build_losses(student_model, guide_model)

    evaluator = TripletEvaluator(
        anchors=val_ds["anchor"],
        positives=val_ds["positive"],
        negatives=val_ds["negative"],
        name="philosophy-val",
        batch_size=MINI_BATCH_SIZE,
    )

    args = SentenceTransformerTrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=MINI_BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        warmup_steps=WARMUP_RATIO,
        lr_scheduler_type="cosine",
        weight_decay=WEIGHT_DECAY,
        adam_beta2=0.98,
        optim="adamw_torch_fused",
        bf16=True,
        fp16=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        group_by_length=True,
        eval_strategy="steps",
        eval_steps=EVAL_STEPS,
        save_strategy="steps",
        save_steps=SAVE_STEPS,
        save_total_limit=3,
        logging_steps=LOGGING_STEPS,
        load_best_model_at_end=True,
        metric_for_best_model="eval_philosophy-val_cosine_accuracy",
        run_name="modernbert-stage5-contrastive",
    )

    trainer = SentenceTransformerTrainer(
        model=student_model,
        args=args,
        train_dataset=train_datasets,
        loss=loss_map,
        evaluator=evaluator,
    )

    last_checkpoint = find_latest_valid_checkpoint(OUTPUT_DIR)
    if last_checkpoint:
        print(f"Resuming Stage 5 training from checkpoint: {last_checkpoint}", flush=True)
    else:
        print("Starting Stage 5 contrastive fine-tuning from scratch...", flush=True)
    trainer.train(resume_from_checkpoint=last_checkpoint)

    final_dir = os.path.join(OUTPUT_DIR, "final")
    student_model.save(final_dir)
    print(f"Finished! Final Stage 5 model saved to {final_dir}", flush=True)


if __name__ == "__main__":
    main()
