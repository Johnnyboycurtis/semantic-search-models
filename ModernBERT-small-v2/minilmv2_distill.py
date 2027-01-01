"""
Stage 3: MiniLMv2 Multi-Head Self-Attention Relation Distillation.

Transfers Q-Q, K-K, and V-V self-attention relations from an upper-middle global layer
of Alibaba-NLP/gte-modernbert-base (22 layers, 768-dim, 12 heads, layer 18) into the last
global layer of ModernBERT-small-v2 (12 layers, 384-dim, 6 heads, layer 9) using 48 relation
heads. All student weights remain unfrozen.
"""

import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from datasets import load_from_disk
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup
from transformers.models.modernbert.modeling_modernbert import apply_rotary_pos_emb

# --- Configuration ---
TEACHER_ID = "Alibaba-NLP/gte-modernbert-base"
STUDENT_PATH = "/home/jonathan/Projects/semantic-search-models/ModernBERT-small-v2/mlm/models" #"/content/drive/MyDrive/data/models/mlm-model-unfrozen/final/"
DATASET_CACHE_DIR = "/home/jonathan/Projects/semantic-search-models/ModernBERT-small-v2/mlm/data/packed_with_gemma4" # f"/content/drive/MyDrive/data/minilmv2_packed_{MAX_LENGTH}_with_gemma4"
OUTPUT_DIR = "/home/jonathan/Projects/semantic-search-models/ModernBERT-small-v2/mlm/minilmv2-student" #"/content/drive/MyDrive/data/models/minilmv2-student"

TEACHER_LAYER_IDX = 18  # Upper-middle global layer (~86% depth of 22-layer teacher, 0-indexed)
STUDENT_LAYER_IDX = 9   # Last global layer of 12-layer student (matches full_attention + rope_theta=160k)
RELATION_HEADS = 48     # Decouples 12-head teacher from 6-head student
MAX_LENGTH = 2048
BATCH_SIZE = 4
GRAD_ACCUM_STEPS = 4    # Effective batch size = 16 (32,768 tokens/step)
LEARNING_RATE = 3e-4
NUM_STEPS = 20000       # Optimizer steps
WARMUP_STEPS = 1000
VAL_CHUNKS = 256
VAL_EVERY = 500
LOG_EVERY = 100
SAVE_EVERY = 2500


class QKVHook:
    """Captures the fused Wqkv output and layer position_embeddings from ModernBERT attention."""

    def __init__(self, attn_module: nn.Module):
        self.qkv = None
        self.position_embeddings = None
        self.head_dim = attn_module.head_dim
        self._pre_handle = attn_module.register_forward_pre_hook(self._pre_hook, with_kwargs=True)
        self._qkv_handle = attn_module.Wqkv.register_forward_hook(self._qkv_hook)

    def _pre_hook(self, _module, args, kwargs):
        if "position_embeddings" in kwargs and kwargs["position_embeddings"] is not None:
            self.position_embeddings = kwargs["position_embeddings"]
        elif len(args) > 1:
            self.position_embeddings = args[1]

    def _qkv_hook(self, _module, _inputs, output):
        self.qkv = output

    def clear(self):
        self.qkv = None
        self.position_embeddings = None

    def remove(self):
        self.clear()
        self._pre_handle.remove()
        self._qkv_handle.remove()


def _to_relation_probs(
    x: torch.Tensor,
    num_relation_heads: int,
    attention_mask: torch.Tensor,
    return_log_probs: bool = False,
) -> torch.Tensor:
    """Reshape Q/K/V into relation heads and return masked scaled dot-product probabilities."""
    batch_size, seq_len, hidden_dim = x.shape
    rel_head_dim = hidden_dim // num_relation_heads

    # Shape: batch size, relation heads, sequence length, relation head dimension
    x = x.view(batch_size, seq_len, num_relation_heads, rel_head_dim).transpose(1, 2).float()
    # Scaled dot-product relation scores in fp32: batch, relation heads, seq_len, seq_len
    scores = torch.matmul(x, x.transpose(-1, -2)) / math.sqrt(rel_head_dim)

    # Mask out any padding positions so pad tokens never receive attention mass
    # Shape: batch size, 1, 1, sequence length
    key_mask = attention_mask.unsqueeze(1).unsqueeze(2).bool()
    scores = scores.masked_fill(~key_mask, torch.finfo(scores.dtype).min)
    return F.log_softmax(scores, dim=-1) if return_log_probs else F.softmax(scores, dim=-1)


def compute_self_attention_relations(
    qkv: torch.Tensor,
    num_relation_heads: int,
    attention_mask: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    head_dim: int = 64,
    return_log_probs: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Split fused Wqkv output into Q, K, V, apply RoPE to Q/K before re-splitting
    into relation heads, and return scaled dot-product relation distributions.
    """
    # Handle both padded (batch, seq_len, 3 * hidden) and unpadded (tokens, 3 * hidden)
    if qkv.dim() == 2:
        raise ValueError(
            "Received unpadded 2D QKV tensor; pass sequences without padding "
            "or pack chunks to MAX_LENGTH so attention_mask is all ones."
        )
    assert position_embeddings is not None, "Expected position_embeddings from attention pre-hook."

    batch_size, seq_len, three_hidden = qkv.shape
    hidden_dim = three_hidden // 3

    num_attn_heads = hidden_dim // head_dim
    qkv_heads = qkv.view(batch_size, seq_len, 3, num_attn_heads, head_dim)
    q_h, k_h, v_h = qkv_heads.unbind(dim=2)
    q_h = q_h.transpose(1, 2)
    k_h = k_h.transpose(1, 2)
    cos, sin = position_embeddings
    q_h, k_h = apply_rotary_pos_emb(q_h, k_h, cos, sin, unsqueeze_dim=1)
    q = q_h.transpose(1, 2).reshape(batch_size, seq_len, hidden_dim)
    k = k_h.transpose(1, 2).reshape(batch_size, seq_len, hidden_dim)
    v = v_h.reshape(batch_size, seq_len, hidden_dim)

    return (
        _to_relation_probs(q, num_relation_heads, attention_mask, return_log_probs),
        _to_relation_probs(k, num_relation_heads, attention_mask, return_log_probs),
        _to_relation_probs(v, num_relation_heads, attention_mask, return_log_probs),
    )


def minilmv2_relation_loss(
    t_rels: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    s_log_rels: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute average KL-divergence across Q-Q, K-K, and V-V relations over valid tokens."""
    # Shape: batch size, 1, sequence length, 1
    valid_query_mask = attention_mask.unsqueeze(1).unsqueeze(-1).float()
    num_valid_tokens = valid_query_mask.sum().clamp(min=1.0)
    num_rel_heads = t_rels[0].shape[1]

    total_kl = 0.0
    for t_prob, s_log_prob in zip(t_rels, s_log_rels):
        # F.kl_div expects log-probabilities as input and probabilities as target
        kl = F.kl_div(s_log_prob, t_prob, reduction="none")
        # Sum over key dimension, mask out padded query positions, average over heads and tokens
        kl = (kl.sum(dim=-1, keepdim=True) * valid_query_mask).sum()
        total_kl = total_kl + kl / (num_rel_heads * num_valid_tokens)

    return total_kl / 3.0


def dynamic_trim_collate_fn(batch: list[dict]) -> dict[str, torch.Tensor]:
    """Stack right-padded sequences and trim trailing padding to the longest item in the batch."""
    input_ids = torch.stack([item["input_ids"] for item in batch])
    attention_mask = torch.stack([item["attention_mask"] for item in batch])
    max_valid = max(1, int(attention_mask.sum(dim=1).max().item()))
    # Round up to a multiple of 8 (capped at sequence length) for A100 Tensor Core alignment
    max_valid = min(input_ids.shape[1], ((max_valid + 7) // 8) * 8)
    return {
        "input_ids": input_ids[:, :max_valid],
        "attention_mask": attention_mask[:, :max_valid],
    }


def evaluate_val_loss(
    teacher: nn.Module,
    student: nn.Module,
    teacher_hook: QKVHook,
    student_hook: QKVHook,
    val_loader: DataLoader,
    device: torch.device,
) -> float:
    """Compute average MiniLMv2 relation KL loss on the held-out validation chunks."""
    student.eval()
    total_loss = 0.0
    num_batches = 0
    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            teacher(input_ids=input_ids, attention_mask=attention_mask)
            t_rels = compute_self_attention_relations(
                teacher_hook.qkv,
                RELATION_HEADS,
                attention_mask,
                teacher_hook.position_embeddings,
                teacher_hook.head_dim,
            )
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=(device.type == "cuda"),
            ):
                student(input_ids=input_ids, attention_mask=attention_mask)
            s_rels = compute_self_attention_relations(
                student_hook.qkv,
                RELATION_HEADS,
                attention_mask,
                student_hook.position_embeddings,
                student_hook.head_dim,
                return_log_probs=True,
            )
            total_loss += minilmv2_relation_loss(t_rels, s_rels, attention_mask).item()
            teacher_hook.clear()
            student_hook.clear()
            num_batches += 1
    student.train()
    return total_loss / max(1, num_batches)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Loading teacher: {TEACHER_ID}")
    teacher = AutoModel.from_pretrained(
        TEACHER_ID, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device)
    teacher.eval()
    for param in teacher.parameters():
        param.requires_grad = False

    print(f"Loading student: {STUDENT_PATH}")
    student = AutoModel.from_pretrained(
        STUDENT_PATH, dtype=torch.float32, attn_implementation="sdpa"
    ).to(device)
    student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    student.train()
    for param in student.parameters():
        param.requires_grad = True  # Keep all student weights unfrozen

    tokenizer = AutoTokenizer.from_pretrained(TEACHER_ID)

    if not os.path.exists(os.path.join(DATASET_CACHE_DIR, "dataset_info.json")):
        raise FileNotFoundError(
            f"Cached dataset not found at {DATASET_CACHE_DIR}. "
            "Run minilmv2_dataset.py first to build it."
        )
    print(f"Loading cached dataset from {DATASET_CACHE_DIR}", flush=True)
    tokenized = load_from_disk(DATASET_CACHE_DIR)
    tokenized.set_format(type="torch", columns=["input_ids", "attention_mask"])
    val_size = min(VAL_CHUNKS, max(1, len(tokenized) // 10))
    splits = tokenized.train_test_split(test_size=val_size, seed=42)
    loader = DataLoader(
        splits["train"],
        batch_size=BATCH_SIZE,
        shuffle=True,
        drop_last=True,
        pin_memory=True,
        num_workers=4,
        collate_fn=dynamic_trim_collate_fn,
    )
    val_loader = DataLoader(
        splits["test"],
        batch_size=BATCH_SIZE,
        shuffle=False,
        drop_last=False,
        pin_memory=True,
        num_workers=4,
        collate_fn=dynamic_trim_collate_fn,
    )

    teacher_hook = QKVHook(teacher.layers[TEACHER_LAYER_IDX].attn)
    student_hook = QKVHook(student.layers[STUDENT_LAYER_IDX].attn)

    optimizer = torch.optim.AdamW(
        student.parameters(),
        lr=LEARNING_RATE,
        betas=(0.9, 0.98),
        weight_decay=0.01,
        fused=torch.cuda.is_available(),
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=WARMUP_STEPS, num_training_steps=NUM_STEPS
    )

    micro_step = 0
    opt_step = 0
    accum_loss = 0.0
    optimizer.zero_grad()

    print("Starting MiniLMv2 relation distillation...", flush=True)
    while opt_step < NUM_STEPS:
        for batch in loader:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)

            with torch.no_grad():
                teacher(input_ids=input_ids, attention_mask=attention_mask)
                t_rels = compute_self_attention_relations(
                    teacher_hook.qkv,
                    RELATION_HEADS,
                    attention_mask,
                    teacher_hook.position_embeddings,
                    teacher_hook.head_dim,
                )

            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=(device.type == "cuda"),
            ):
                student(input_ids=input_ids, attention_mask=attention_mask)
            s_rels = compute_self_attention_relations(
                student_hook.qkv,
                RELATION_HEADS,
                attention_mask,
                student_hook.position_embeddings,
                student_hook.head_dim,
                return_log_probs=True,
            )

            loss = minilmv2_relation_loss(t_rels, s_rels, attention_mask) / GRAD_ACCUM_STEPS
            loss.backward()
            teacher_hook.clear()
            student_hook.clear()

            micro_step += 1
            accum_loss += loss.item()

            if micro_step % GRAD_ACCUM_STEPS == 0:
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                opt_step += 1

                if opt_step % LOG_EVERY == 0 or opt_step == 1:
                    lr = scheduler.get_last_lr()[0]
                    print(
                        f"Step {opt_step}/{NUM_STEPS} | Relation KL Loss: {accum_loss:.4f} | LR: {lr:.2e}",
                        flush=True,
                    )
                accum_loss = 0.0

                if opt_step % VAL_EVERY == 0:
                    val_loss = evaluate_val_loss(
                        teacher, student, teacher_hook, student_hook, val_loader, device
                    )
                    print(
                        f"Step {opt_step}/{NUM_STEPS} | Val Relation KL Loss: {val_loss:.4f}",
                        flush=True,
                    )

                if opt_step % SAVE_EVERY == 0:
                    ckpt_dir = f"{OUTPUT_DIR}/checkpoint-{opt_step}"
                    student.save_pretrained(ckpt_dir)
                    tokenizer.save_pretrained(ckpt_dir)
                    print(f"Saved checkpoint to {ckpt_dir}", flush=True)

                if opt_step >= NUM_STEPS:
                    break

    teacher_hook.remove()
    student_hook.remove()
    del teacher
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    student.save_pretrained(f"{OUTPUT_DIR}/final")
    tokenizer.save_pretrained(f"{OUTPUT_DIR}/final")
    print(f"Finished! Final model saved to {OUTPUT_DIR}/final")


if __name__ == "__main__":
    main()
