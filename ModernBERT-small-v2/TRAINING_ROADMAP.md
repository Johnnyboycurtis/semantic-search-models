# ModernBERT-small-v2 Training Roadmap

This guide lays out the end-to-end training pipeline for `ModernBERT-small-v2` (twelve layers, three hundred eighty-four dimensions, six attention heads, two-thousand-forty-eight-token max context) on a single NVIDIA A100 GPU, using `Alibaba-NLP/gte-modernbert-base` as the teacher.

Every stage below has one specific job, and each design choice is explained so anyone reading the repository can immediately see *why* it is done this way.

---

## Stage 1: GUIDE Initialization (Completed)

- **Script:** `ModernBERT-small-v2/mlm/init_model_mlm.py`
- **Output Checkpoint:** `ModernBERT-small-v2/mlm/models/base-model`
- **Why We Do This Instead of Random Init or Copying All Layers:**
  - **Frequency-Weighted SVD (`768 -> 384`, no mean-centering):** Standard PCA subtracts the mean vector, which shifts the origin of the embedding space and distorts attention dot products and layer norms. Operating directly with SVD preserves pairwise dot products (`87.03%` variance retained). Weighting token counts with square-root smoothing on `johnnyboycurtis/Philosophy-of-Economics` prioritizes high-value vocabulary while keeping unweighted token norms intact.
  - **Project Layer Zero Only (Leave Layers 1–11 Random):** Per the GUIDE paper (Tables seven and eight), projecting more than Layer zero traps deeper layers in rigid teacher subspaces and degrades final quality. Layer zero acts as the local syntax and cleanup layer; leaving Layers one through eleven random lets them organize freely around the three-hundred-eighty-four-dimension width.
  - **Bridge `Wqkv` and Output Projections (`Wo`, `mlp.Wo`) with the SVD Basis:** Multiplying `Wqkv` by the SVD basis `M` and `Wo` / `mlp.Wo` by `M^T` keeps the residual stream in the same compressed coordinate system. Heads and paired GeGLU neurons are selected by joint L2 norm so the highest-energy teacher components survive.
  - **2,048-Token Context Inheriting Teacher RoPE:** `build_student_config` constructs `ModernBertConfig` with `max_position_embeddings=2048` (matching realistic one-to-two-thousand-token training data) while copying `rope_parameters`, `global_attn_every_n_layers`, and `layer_norm_eps` from `gte-modernbert-base`.

---

## Stage 2: Short, Targeted MLM Warmup (Next Step)

- **Scripts:** `ModernBERT-small-v2/mlm/pre_train.py` (and `ModernBERT-small-v2/mlm/pre_train_phase1b_optional.py` if longer context is needed)
- **Input Checkpoint:** `ModernBERT-small-v2/mlm/models/base-model`
- **Why We Run a Short Warmup:** Because Stage 1 only projected Layer zero and left Layers one through eleven randomly initialized, a short, targeted MLM warmup (around five thousand to ten thousand steps at thirty percent masking and one-thousand-twenty-four-token context) wakes up Layers one through eleven and stabilizes their GeGLU and residual representations before MiniLMv2. Freezing `tok_embeddings` while untying and training `decoder.weight` protects the SVD-initialized token vectors during this warmup.

---

## Stage 3: MiniLMv2 Relation Distillation

- **Script:** `ModernBERT-small-v2/minilmv2_distill.py`
- **Input Checkpoint:** Output checkpoint from Stage 2 (`mlm-model-unfrozen/final`), with **all student weights unfrozen** (including `tok_embeddings` and Layer zero so the full network can co-adapt).
- **Output Checkpoint:** `./minilmv2-student/final`
- **What It Teaches the Model (Internal Engine):** Instead of looking at final sentence vectors, MiniLMv2 works inside the Transformer on raw, unlabeled text packed into exact two-thousand-forty-eight-token chunks (`MAX_LENGTH = 2048`, all-ones attention mask so ModernBERT keeps `Wqkv` hooks three-dimensional with zero padding waste). It teaches your student's final layer (layer eleven) to mimic the Query-Query, Key-Key, and Value-Value attention relations of teacher layer seventeen using forty-eight relation heads.
- **How the Pipeline Works:**
  - **Hooking `Wqkv`:** `QKVHook` captures the fused `Wqkv` projection from frozen `teacher.layers[17]` (roughly eighty percent depth) and trainable `student.layers[-1]`, then splits it into `Q`, `K`, and `V`.
  - **Forty-Eight Relation Heads (`float32`):** `_to_relation_probs` reshapes `Q`, `K`, and `V` into forty-eight relation heads (sixteen dimensions per head for the seven-hundred-sixty-eight-dim teacher, eight for the three-hundred-eighty-four-dim student), casts to `float32`, and computes scaled dot-product softmax probability maps across the sequence. Because these maps are sequence-length by sequence-length, the student learns directly from the wider teacher with no projection layer.
  - **Relation KL-Divergence Loss:** `minilmv2_relation_loss` averages KL-divergence from teacher to student across Query-Query, Key-Key, and Value-Value, valid tokens, and all forty-eight relation heads.
  - **Optimization:** Runs `AdamW` (`lr=3e-4`, `betas=(0.9, 0.98)`, `fused=True`) with gradient clipping at `1.0` and a cosine schedule over twenty thousand optimizer steps (one thousand warmup steps).
- **Why It Matters:** It transfers *how the teacher reads and connects tokens* directly into your six-head student without needing matching head counts.

---

## Stage 4: Dense Retrieval Distillation

- **Script:** `ModernBERT-small-v2/distil_train.py`
- **Input Checkpoint:** `./minilmv2-student/final` loaded as a `SentenceTransformer` (mean pooling plus L2 normalization, all weights unfrozen).
- **Output Checkpoint:** `ModernBERT-small-distilled-v2/final`
- **What It Teaches the Model (Output Search Space):** Aligns the student's final three-hundred-eighty-four-dimension sentence vectors to `gte-modernbert-base`'s embedding geometry using **Cosine Distance plus MSE** (`CosinePlusMSELoss`) against pre-computed teacher embeddings, evaluated on NanoBEIR (`MSMARCO` and `HotpotQA`).
- **Why It Matters:** Stage 3 aligned the student's internal attention; Stage 4 places the final pooled vectors into the right neighborhood for semantic search.

---

## Stage 5: Supervised Hard-Negative Fine-Tuning

- **Input Checkpoint:** `ModernBERT-small-distilled-v2/final`
- **What It Teaches the Model (Precision Ranking):** Following the Nomic Embed recipe, train for **one epoch** on curated query-passage pairs using `search_query` and `search_document` prefixes, InfoNCE loss, and seven randomly sampled hard negatives per query.
- **Why It Matters:** Teaches the model to separate true answers from "almost-right" distractors that share keywords with the query.

---

## Consolidated Engineering Principles

- **Why All Student Weights Stay Unfrozen:** GUIDE is a warm start, not a lock. Because compressing seven hundred sixty-eight dimensions down to three hundred eighty-four is lossy, keeping `tok_embeddings` and Layer zero trainable lets the entire network co-adapt.
- **Single-A100 VRAM & Optimizer Playbook:** Always use `bfloat16` mixed precision with `sdpa` attention and `gradient_checkpointing` (`use_reentrant=False`). Use `adamw_torch_fused` when VRAM allows, or `adamw_bnb_8bit` if you need to save optimizer memory. For dense distillation (Stage 4), pre-compute teacher embeddings to disk so the teacher does not occupy VRAM during training.
