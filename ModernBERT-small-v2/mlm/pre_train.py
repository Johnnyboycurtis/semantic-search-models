"""
Phase 1A: MLM Pre-training at 2,048-token context length.

Trains the GUIDE-initialized student (./models/base-model) on the dataset
with frozen tok_embeddings and saves the checkpoint to ./modernbert-small-mlm/final.
If downstream chunks exceed 2,048 tokens, optionally run pre_train_phase1b_optional.py
after this script completes.
"""

import os
import torch
import transformers
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForMaskedLM,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)
from transformers.trainer_utils import get_last_checkpoint

set_seed(42)

# Check runtime versions (Colab uses transformers 5.x, which removed TrainingArguments.group_by_length)
print(f"--- Versions | torch: {torch.__version__} | transformers: {transformers.__version__} ---")

INIT_MODEL_PATH = "/content/drive/MyDrive/data/models/base-model"
TRAIN_FILE = "/content/drive/MyDrive/data/mlm_dataset.parquet"
OUTPUT_DIR = "/content/drive/MyDrive/data/models/mlm-model"

N_CORES = 8
EVAL_SIZE = 2000


# 1. FIND THE ACTUAL LAST CHECKPOINT
last_checkpoint = None
if os.path.isdir(OUTPUT_DIR):
    last_checkpoint = get_last_checkpoint(OUTPUT_DIR)
    if last_checkpoint:
        print(f"--- Found Actual Last Checkpoint: {last_checkpoint} ---")

# 2. LOAD MODEL (untied so decoder.weight trains while tok_embeddings stays frozen)
print("--- Loading Model ---")
load_path = last_checkpoint if last_checkpoint else INIT_MODEL_PATH
model = AutoModelForMaskedLM.from_pretrained(
    load_path,
    dtype=torch.float32,  # Master weights in fp32; mixed-precision training in bf16
    attn_implementation="sdpa",
    tie_word_embeddings=False,
)

# On a fresh start from INIT_MODEL_PATH, warm-start the untied MLM decoder from tok_embeddings
if not last_checkpoint and hasattr(model, "decoder"):
    with torch.no_grad():
        model.decoder.weight.copy_(
            model.model.embeddings.tok_embeddings.weight.detach().clone()
        )

# Freeze only the token embedding lookup table (keep embeddings.norm & decoder trainable)
model.model.embeddings.tok_embeddings.weight.requires_grad = False

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
print(f"--- Parameters | Trainable: {trainable:,} | Frozen: {frozen:,} ---")

tokenizer = AutoTokenizer.from_pretrained(INIT_MODEL_PATH)

# 3. DATASET & TRAIN/TEST SPLIT
print("--- Preparing Dataset ---")
raw_dataset = load_dataset("parquet", data_files={"train": TRAIN_FILE})["train"]

# Hold out exactly 2,000 records deterministically
split_dataset = raw_dataset.train_test_split(test_size=EVAL_SIZE, seed=42)
print(f"--- Split Sizes | Train: {len(split_dataset['train']):,} | Eval: {len(split_dataset['test']):,} ---")

def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=2048,
        return_special_tokens_mask=True,
        return_token_type_ids=False,
    )

tokenized_datasets = split_dataset.map(
    tokenize_function, batched=True, remove_columns=["text"], num_proc=N_CORES
)

data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer, mlm=True, mlm_probability=0.30
)

# 4. TRAINING ARGUMENTS
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=1,
    fp16=False,
    bf16=True,
    per_device_train_batch_size=64,
    per_device_eval_batch_size=64,
    gradient_accumulation_steps=2,
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={
        "use_reentrant": False
    },  # Required with frozen inputs
    optim="adamw_torch_fused",
    learning_rate=5e-4,
    lr_scheduler_type="cosine",
    warmup_steps=1000,
    weight_decay=0.01,
    log_level="info",
    logging_first_step=True,
    logging_steps=50,
    eval_strategy="steps",
    eval_steps=2500,
    save_strategy="steps",
    save_steps=2500,
    save_total_limit=4,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    dataloader_num_workers=N_CORES,
)

class PlainTextLogCallback(TrainerCallback):
    """Print flushed plain-text logs so Colab displays progress reliably."""

    def on_log(self, args, state, control, logs=None, **kwargs):
        if state.is_world_process_zero and logs:
            print(f"Step {state.global_step} | {logs}", flush=True)


trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["test"],
    data_collator=data_collator,
    callbacks=[PlainTextLogCallback()],
)

# 5. EXECUTION
print("--- Starting / Resuming Student Pre-training ---")
trainer.train(resume_from_checkpoint=last_checkpoint)

# 6. SAVE
trainer.save_model(f"{OUTPUT_DIR}/final")
tokenizer.save_pretrained(f"{OUTPUT_DIR}/final")

