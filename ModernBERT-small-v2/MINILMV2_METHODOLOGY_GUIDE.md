# MiniLMv2 Self-Attention Relation Distillation Guide (`minilmv2_distill.py`)

This document explains **what [minilmv2_distill.py](file:///home/jonathan/Projects/semantic-search-models/ModernBERT-small-v2/minilmv2_distill.py) does, why each piece is designed the way it is, and how to read the training results**, written for someone seeing MiniLMv2 distillation for the first time.

---

## 1. The Big Picture

Your **teacher** (`Alibaba-NLP/gte-modernbert-base`) is a strong, large model, and your **student** (`ModernBERT-small-v2`) is smaller and faster.

There are two ways to teach a student from a teacher:
1. **Output-vector distillation (Stage 4 — `distil_train.py`):** Show the student the teacher's final 1D sentence embedding vector and say *"make your output vector point in the same direction."*
2. **Internal attention distillation (Stage 3 — `minilmv2_distill.py`):** Look *inside* the Transformer and teach the student **how the teacher reads and connects tokens** (e.g., linking pronouns to nouns, modifiers to subjects, or questions to answers) before Stage 4 ever aligns the final vector space.

> **Analogy:** Stage 3 teaches an apprentice the *reading comprehension* of an expert reader. Stage 4 teaches them how to *file books onto your library's shelves* (semantic search space).

> **Note — Stage 3 is optional, not mandatory:** You *can* go straight from longer MLM pretraining (Stage 2) to dense vector distillation (Stage 4). Stage 3 is a bet that transferring *how the teacher reads* via dense token-to-token attention supervision gives Stages 4 and 5 a **higher ceiling**, especially on longer documents and harder reasoning. To verify whether it paid off, compare Stage 4 trained from `minilmv2-student/final` against Stage 4 trained directly from `mlm-model-unfrozen/final`.

---

## 2. Teacher vs. Student Architectures

| Property | Teacher (`gte-modernbert-base`) | Student (`ModernBERT-small-v2`) |
| :--- | :---: | :---: |
| Layers | `22` | `12` |
| Hidden size | `768` | `384` |
| Native attention heads | `12` (`64` dim/head) | `6` (`64` dim/head) |
| Alternating attention | Global every 3rd layer (`0, 3, ..., 18, 21`) | Global every 3rd layer (`0, 3, 6, 9`) |
| Global `rope_theta` | `160000.0` | `160000.0` |
| Local `rope_theta` (window `128`) | `10000.0` | `10000.0` |
| **Hooked layer in `minilmv2_distill.py`** | **`teacher.layers[18]` (global)** | **`student.layers[9]` (global)** |
| Relation heads (`RELATION_HEADS`) | `48` (`16` dim/head) | `48` (`8` dim/head) |
| Weights during Stage 3 | Frozen (`bfloat16`) | All unfrozen (`float32` master + `bfloat16` autocast) |

---

## 3. End-to-End Pipeline

```mermaid
flowchart TD
    A["Cached Dataset (stage_3_packed_with_gemma4)<br/>input_ids + attention_mask"] --> B["dynamic_trim_collate_fn<br/>Trim trailing pad & round up to multiple of 8"]
    B --> C["Frozen Teacher (bfloat16)<br/>Hook layers[18].attn"]
    B --> D["Trainable Student (fp32 master + bf16 autocast)<br/>Hook layers[9].attn"]
    C --> E["compute_self_attention_relations<br/>Split Q,K,V -> Apply RoPE -> 48 relation heads -> softmax"]
    D --> F["compute_self_attention_relations<br/>Split Q,K,V -> Apply RoPE -> 48 relation heads -> log_softmax"]
    E --> G["minilmv2_relation_loss (fp32)<br/>Average KL(Q-Q, K-K, V-V) over valid tokens"]
    F --> G
    G --> H["Backward -> clip_grad_norm_(1.0) -> AdamW step"]
```

---

## 4. Why Layer 18 → Layer 9 Matters (Global vs. Local Attention)

Unlike classic BERT (where every layer attends globally over the whole sequence), **ModernBERT alternates two different layer types** (`global_attn_every_n_layers = 3`):
- **Global layers (`full_attention`):** See the entire sequence, with `rope_theta = 160000.0`.
- **Local layers (`sliding_attention`):** Only see a 128-token local window, with `rope_theta = 10000.0`.

In the 12-layer student (`0`–`11`):
- `layers[9]` is the **last global layer** (`full_attention`, `rope_theta = 160000.0`).
- `layers[10]` and `layers[11]` (`layers[-1]`) are **local sliding-window layers** (`sliding_attention`, `rope_theta = 10000.0`).

Earlier versions of the script hooked `student.layers[-1]` (layer 11, local) to imitate `teacher.layers[18]` (global). That created a **16× RoPE frequency mismatch** and trained a 128-token window layer to chase full-sequence relationships it cannot see at inference time. Switching to `STUDENT_LAYER_IDX = 9` aligns both the attention type and `rope_theta`.

*(Leaving layers 10 and 11 above the distilled layer is normal — Stage 4 will adapt them for pooled retrieval.)*

---

## 5. Step-by-Step Code Walkthrough

### A. `QKVHook`
Registers two PyTorch hooks on the target attention module (`teacher.layers[18].attn` and `student.layers[9].attn`):
- A **forward pre-hook** to capture `position_embeddings` (`cos`, `sin` for RoPE).
- A **forward hook** on `Wqkv` to capture the fused `(batch, seq_len, 3 * hidden_dim)` tensor containing Queries, Keys, and Values.
- `hook.clear()` releases references after each backward pass so activations do not leak VRAM.

### B. `compute_self_attention_relations`
1. Splits the fused `Wqkv` tensor into `Q`, `K`, and `V` using the layer's **native attention heads** (`head_dim = 64`: 12 heads for teacher, 6 heads for student).
2. Applies **RoPE (`apply_rotary_pos_emb`)** to `Q` and `K` on those native 64-dim heads (leaving `V` unrotated), because ModernBERT defines positional rotations per native head.
3. Flattens `Q`, `K`, and `V` back to `(batch, seq_len, hidden_dim)` and passes each to `_to_relation_probs`.

### C. `_to_relation_probs` & the 48 Relation Heads
The teacher has `12` heads and the student has `6`, so you cannot compare head `i` to head `i` directly. MiniLMv2 solves this by **re-splitting** `Q`, `K`, and `V` into the same number of fine-grained **relation heads** (`RELATION_HEADS = 48`):
- Teacher: `768 / 48 = 16` dims per relation head
- Student: `384 / 48 = 8` dims per relation head

For each of `Q`, `K`, and `V`, it computes a scaled dot-product **self-relation matrix** in `float32`:
$$\text{Relation}(X) = \text{softmax}\left(\frac{X X^\top}{\sqrt{d_r}}\right)$$
Its shape is `(batch, 48, seq_len, seq_len)` — identical for both teacher and student, so **no projection layer is needed**. Padding keys (`attention_mask == 0`) are masked with the minimum `float32` value before `softmax` / `log_softmax` so pad tokens never receive attention mass.

### D. `minilmv2_relation_loss`
Computes **KL-divergence** (`F.kl_div(s_log_prob, t_prob, reduction="none")`) for all three relations (`Q-Q`, `K-K`, `V-V`):
- Masks out padded *query* positions via `valid_query_mask`.
- Sums over the key dimension, averages over `48` relation heads and valid tokens, then averages equally across `Q-Q`, `K-K`, and `V-V`.

### E. `dynamic_trim_collate_fn`
The cached dataset stores one document per row right-padded to `MAX_LENGTH = 2048`. For each batch, `dynamic_trim_collate_fn`:
1. Finds the longest valid document in the batch (`max_valid`).
2. Rounds `max_valid` up to the nearest **multiple of 8** (capped at `2048`) for A100 Tensor Core alignment.
3. Slices `input_ids` and `attention_mask` to `[:, :max_valid]`, eliminating unnecessary trailing padding without rebuilding the dataset on disk.

---

## 6. Why Stage 3 Runs the Teacher On the Fly (vs. Stage 4)

- **Stage 3 (`minilmv2_distill.py`):** Each relation matrix is `(48, seq_len, seq_len)` in `float32`. At `seq_len = 2048`, storing all three matrices (`Q-Q`, `K-K`, `V-V`) takes **`3 × 0.75 GiB = 2.25 GiB` per sequence**. Caching those to disk is impractical, so the dataset only stores `input_ids` and `attention_mask`, and the frozen teacher runs on the fly.
- **Stage 4 (`create_distil_dataset.py` + `distil_train.py`):** Compares a single 1D `384`-dim pooled embedding vector per document, which is tiny to store on disk — so Stage 4 precomputes and caches teacher vectors ahead of time.

---

## 7. Precision & GPU Memory

- **Why `student` uses `float32` master weights + `bfloat16` autocast:** If the student weights themselves are stored in `bfloat16` (only 7 mantissa bits), tiny AdamW updates late in cosine decay can round back to zero and stall convergence. Keeping master weights in `float32` with `torch.autocast(..., dtype=torch.bfloat16)` preserves precision while keeping `bfloat16` speed.
- **Why `BATCH_SIZE = 4` OOMs an L4 (22 GB) but fits an A100 (80 GB):** At `seq_len = 2048`, each `float32` relation matrix costs `0.75 GiB` per sample, and `6` matrices are live at once (`t_q, t_k, t_v, s_q, s_k, s_v`) plus backward intermediates.
  - **L4 (22 GB):** use `BATCH_SIZE = 1`, `GRAD_ACCUM_STEPS = 16`
  - **A100 40 GB:** use `BATCH_SIZE = 2`, `GRAD_ACCUM_STEPS = 8`
  - **A100 80 GB:** `BATCH_SIZE = 4`, `GRAD_ACCUM_STEPS = 4`

---

## 8. How to Monitor & Evaluate Training

1. **Watch `Val Relation KL Loss` (every `500` steps):** Each `LOG_EVERY = 100` training print is a single optimizer step (`16` sequences), so it bounces naturally. Validation runs on the same `256` held-out rows and gives the true trend. It should drop steadily and plateau well below its starting value (it will never reach `0.0` because the student is smaller than the teacher).
2. **Remember a falling loss curve alone isn't proof the wiring is right:** When `student.layers[11]` was mismatched to `teacher.layers[18]`, loss still dropped from `4.92 → 2.58` because short-range attention inside the 128-token window was easy to imitate. Always verify `layer_types` and `rope_theta` when hooking into alternating-attention models.
3. **Do not judge Stage 3 by MTEB / cosine similarity yet:** `Q·Qᵀ`, `K·Kᵀ`, and `V·Vᵀ` dot products are rotation-invariant, and Stage 3 performs no pooling or contrastive alignment. The real test of Stage 3 is running **Stage 4 (`distil_train.py`)** from `minilmv2-student/final` and comparing its NanoBEIR (`MSMARCO` / `HotpotQA`) convergence speed and score against a baseline that skipped Stage 3.
