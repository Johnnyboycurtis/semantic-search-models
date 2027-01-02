"""
Stage 4: Dense Retrieval Distillation.

Aligns the MiniLMv2-distilled student's final 384-dim sentence embeddings to
pre-computed teacher embeddings from teacher_model_reduced using a combined
MSE + Cosine Distance loss, evaluated on held-out MSE (mse-dev).
"""

import os
import re

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_from_disk
from sentence_transformers import SentenceTransformer, evaluation
from sentence_transformers.trainer import SentenceTransformerTrainer
from sentence_transformers.training_args import SentenceTransformerTrainingArguments

# --- Configuration ---
TEACHER_MODEL_PATH = "teacher_model_reduced"
STUDENT_MODEL_PATH = "/content/drive/MyDrive/data/models/minilmv2-student/final"
DATASET_DIR = "datasets/stage4_distillation_train_dataset"
OUTPUT_DIR = "ModernBERT-small-distilled-v2"

BATCH_SIZE = 64
MAX_SEQ_LENGTH = 2048
EVAL_SPLIT_SIZE = 2000
LEARNING_RATE = 1e-4
EPOCHS = 2
COSINE_WEIGHT = 0.5


class CosinePlusMSELoss(nn.Module):
    """Combines MSE and cosine distance against pre-computed teacher embeddings."""

    def __init__(self, model: SentenceTransformer, cosine_weight: float = 0.5):
        super().__init__()
        self.model = model
        self.cosine_weight = cosine_weight

    def forward(self, sentence_features, labels):
        # Shape: batch size, student hidden dimension (384)
        student_embs = self.model(sentence_features[0])["sentence_embedding"]
        target_embs = labels.to(device=student_embs.device, dtype=student_embs.dtype)

        mse = F.mse_loss(student_embs, target_embs)
        cosine_dist = (1.0 - F.cosine_similarity(student_embs, target_embs, dim=-1)).mean()
        return mse + self.cosine_weight * cosine_dist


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


def load_datasets(dataset_dir: str, eval_split_size: int):
    """Load the pre-computed dataset and hold out a deterministic MSE eval split."""
    print(f"Loading pre-computed dataset from: {dataset_dir}")
    full_dataset = load_from_disk(dataset_dir)

    if "text" in full_dataset.column_names:
        full_dataset = full_dataset.rename_column("text", "sentence")

    print(f"Dataset Columns: {full_dataset.column_names}")

    # Hold out eval_split_size rows so mse-dev does not evaluate on training rows.
    eval_size = min(eval_split_size, max(1, len(full_dataset) // 10))
    splits = full_dataset.train_test_split(test_size=eval_size, seed=42)
    train_dataset = splits["train"]
    eval_sample = splits["test"]
    print(f"Train rows: {len(train_dataset):,} | Held-out MSE eval rows: {len(eval_sample):,}")
    return train_dataset, eval_sample


def load_models(teacher_path: str, student_path: str, max_seq_length: int):
    """Load the bf16 eval-only teacher and fp32-master-weight trainable student."""
    print(f"Loading Teacher Model from: {teacher_path}")
    teacher_model = SentenceTransformer(
        teacher_path,
        model_kwargs={
            "torch_dtype": torch.bfloat16,
            "attn_implementation": "sdpa",
            "device_map": "cuda",
        },
    )

    # Load student with float32 master weights; bf16=True in TrainingArguments handles autocast.
    print(f"Loading Student Model from: {student_path}")
    student_model = SentenceTransformer(
        student_path,
        model_kwargs={
            "dtype": torch.float32,
            "attn_implementation": "sdpa",
            "device_map": "cuda",
        },
    )
    student_model.max_seq_length = max_seq_length
    # Enable gradient checkpointing directly on the underlying HF backbone to avoid
    # transformers v5 Trainer passing `every_n_layers` to SentenceTransformer's wrapper.
    student_model[0].auto_model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    for param in student_model.parameters():
        param.requires_grad = True
    return teacher_model, student_model


def train_student(
    student_model: SentenceTransformer,
    teacher_model: SentenceTransformer,
    train_dataset,
    eval_sample,
    output_dir: str,
):
    """Run dense retrieval distillation, resuming from the latest valid checkpoint if present."""
    print("Preparing Evaluator...")
    eval_sentences = eval_sample["sentence"]
    dev_evaluator = evaluation.MSEEvaluator(
        source_sentences=eval_sentences,
        target_sentences=eval_sentences,
        teacher_model=teacher_model,
        name="mse-dev",
    )

    train_loss = CosinePlusMSELoss(model=student_model, cosine_weight=COSINE_WEIGHT)

    args = SentenceTransformerTrainingArguments(
        output_dir=output_dir,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        warmup_steps=0.1,
        lr_scheduler_type="cosine",
        weight_decay=0.01,
        adam_beta2=0.98,
        optim="adamw_torch_fused",
        bf16=True,
        fp16=False,
        eval_strategy="steps",
        eval_steps=1000,
        save_strategy="steps",
        save_steps=1000,
        save_total_limit=3,
        logging_steps=100,
        run_name="modernbert-distillation",
        load_best_model_at_end=True,
        metric_for_best_model="eval_mse-dev_negative_mse",
    )

    trainer = SentenceTransformerTrainer(
        model=student_model,
        args=args,
        train_dataset=train_dataset,
        loss=train_loss,
        evaluator=dev_evaluator,
    )

    last_checkpoint = find_latest_valid_checkpoint(output_dir)
    if last_checkpoint:
        print(f"Resuming dense retrieval distillation from checkpoint: {last_checkpoint}")
    else:
        print("Starting dense retrieval distillation from scratch...")
    trainer.train(resume_from_checkpoint=last_checkpoint)

    print(f"Saving final model to {output_dir}/final")
    student_model.save(f"{output_dir}/final")


def main():
    train_dataset, eval_sample = load_datasets(DATASET_DIR, EVAL_SPLIT_SIZE)
    teacher_model, student_model = load_models(
        TEACHER_MODEL_PATH, STUDENT_MODEL_PATH, MAX_SEQ_LENGTH
    )
    train_student(student_model, teacher_model, train_dataset, eval_sample, OUTPUT_DIR)


if __name__ == "__main__":
    main()
