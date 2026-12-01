# Technical Proposal: MiniLMv2 Self-Attention Relation Distillation for ModernBERT-small-v2

**Author:** Lead ML Engineer  
**Target Model:** `ModernBERT-small-v2` (twelve layers, three hundred eighty-four hidden dimensions, six attention heads, two-thousand-forty-eight-token context)  
**Teacher Model:** `Alibaba-NLP/gte-modernbert-base` (twenty-two layers, seven hundred sixty-eight hidden dimensions, twelve attention heads)  
**Implementation:** `ModernBERT-small-v2/minilmv2_distill.py`

---

## 1. Executive Summary and Starting Point

We are starting from a **pre-initialized** student model: `ModernBERT-small-v2` has already received its vocabulary and Layer zero structure from `gte-modernbert-base` via frequency-weighted SVD (GUIDE) and completed Masked Language Modeling warmup across all twelve layers. That gives us a stable, language-aware backbone—but it does not yet know how a strong retrieval teacher reads, weights, and connects tokens across long contexts.

Before we align final pooled sentence vectors in Stage 4, I propose running **MiniLMv2 Multi-Head Self-Attention Relation Distillation** as Stage 3. Instead of judging the student only on its final output vector, this stage opens up the Transformer and teaches the student's final attention layer to mirror the internal token-to-token reasoning patterns of the teacher.

---

## 2. Teacher and Student Architectures

Both models share the ModernBERT bidirectional encoder family—using Rotary Position Embeddings (RoPE), GeGLU feed-forward blocks, pre-layer normalization, and `sdpa` attention—while differing in depth, width, and attention head count.

### Teacher: `Alibaba-NLP/gte-modernbert-base`
* **Depth and Width:** Twenty-two Transformer layers with a seven-hundred-sixty-eight-dimension hidden size.
* **Attention Heads:** Twelve attention heads (sixty-four dimensions per head), giving a fused `Wqkv` projection output of two thousand three hundred four dimensions.
* **Vocabulary:** Fifty thousand three hundred sixty-eight subword tokens.
* **Role in Stage 3:** Completely frozen in `eval()` mode (`requires_grad = False`). We hook `teacher.layers[18].attn` (an upper-middle global attention layer at roughly eighty-six percent depth) as our relational target.

### Student: `ModernBERT-small-v2` (Deep and Narrow)
* **Depth and Width:** Twelve Transformer layers with a three-hundred-eighty-four-dimension hidden size (roughly half the depth and half the width of the teacher).
* **Attention Heads:** Six attention heads (sixty-four dimensions per head, matching the teacher's per-head dimension at half the head count), giving a fused `Wqkv` projection output of one thousand one hundred fifty-two dimensions.
* **GeGLU Feed-Forward Size:** Seven hundred sixty-eight intermediate dimensions (a four-times pre-gate expansion on the three-hundred-eighty-four-dimension residual stream).
* **Context and RoPE:** Native two-thousand-forty-eight-token maximum sequence length, inheriting `rope_parameters`, `global_attn_every_n_layers`, and `layer_norm_eps` directly from `gte-modernbert-base`.
* **Pre-Initialized State:** Its fifty-thousand-three-hundred-sixty-eight-token embedding table and Layer zero were initialized via frequency-weighted SVD and GUIDE projection, and all twelve layers completed both frozen and unfrozen Masked Language Modeling warmup.
* **Role in Stage 3:** Fully unfrozen in `train()` mode (`requires_grad = True`) with gradient checkpointing (`use_reentrant=False`). We hook `student.layers[-1].attn` (layer eleven, the final layer) to align its post-RoPE attention relations to the teacher.

---

## 3. Why Internal Attention Distillation Comes Before Vector Alignment

If we jump straight from Masked Language Modeling to final sentence-vector distillation, the student only receives feedback at the pooling layer—telling it *where* a passage should land in the embedding space, but not *how* to route information between words inside the network to get there.

By distilling self-attention relations first, we transfer the teacher's internal reading mechanics—how it links queries to modifiers, resolves coreference, and weighs key phrases across a passage. That gives Stage 4 a much stronger geometric foundation when it maps pooled embeddings into the final retrieval space.

---

## 4. Distillation Methodology

### A. Single Upper-Middle Global Layer Transfer
Rather than building a brittle one-to-one mapping across all twelve student layers and twenty-two teacher layers, we transfer knowledge from **one** upper-middle global attention layer—`teacher.layers[18]` (roughly eighty-six percent depth, since ModernBERT places global attention every third layer)—directly into the student's **final** layer (`student.layers[-1]`).

* **Why upper-middle depth:** In deep teachers (twenty-two to twenty-four layers), upper-middle layers carry rich semantic relationships without being overly specialized to the teacher's final output head.
* **Why only the student's final layer:** Leaving Layers zero through ten unconstrained lets the student's earlier blocks organize freely around its narrower three-hundred-eighty-four-dimension width while ensuring its top layer produces teacher-like relational structure.

### B. Decoupling Attention Heads with Forty-Eight Relation Heads
Our teacher has twelve attention heads and our student has six, which breaks standard attention-map distillation. MiniLMv2 solves this cleanly:

* **Apply RoPE first, then re-split:** In ModernBERT, Rotary Position Embeddings are applied inside attention after `Wqkv` splits into sixty-four-dimension heads. Our hook captures both `Wqkv` and the layer's `position_embeddings`, applies RoPE to Queries and Keys per sixty-four-dimension head (leaving Values unrotated), and *then* concatenates and re-splits each tensor into **forty-eight relation heads**.
* **Matching probability grids:** That gives sixteen dimensions per relation head for the teacher and eight dimensions per relation head for the student. When we compute scaled dot-product similarity across all token pairs and apply softmax, both models produce **forty-eight matching sequence-length by sequence-length probability grids**—completely independent of hidden dimension or attention head count.

### C. Query-Query, Key-Key, and Value-Value Relations
For every relation head, we compute three token-to-token probability distributions:

* **Query-Query (Q-Q):** Captures which tokens are searching for similar contextual signals.
* **Key-Key (K-K):** Captures which tokens advertise similar semantic roles or attributes.
* **Value-Value (V-V):** Captures which tokens pass along similar content representations.

We skip the remaining six cross-relations (such as Query-Key and Key-Value) because the MiniLMv2 ablations show Q-Q, K-K, and V-V deliver nearly the same accuracy at a fraction of the memory and compute cost.

### D. KL-Divergence Objective in Float32
We minimize the average KL-divergence from the teacher's probability distributions to the student's across all valid tokens, all forty-eight relation heads, and all three relation types (Q-Q, K-K, and V-V). Because `softmax` and `log` lose accuracy in `bfloat16` on small probabilities, we cast the relation head tensors to `float32` right before computing the dot products and KL loss.

---

## 5. Training Pipeline and Engineering Design

### A. Exact Chunk Packing (`MAX_LENGTH = 2048`)
* **Zero padding waste:** `pack_tokenize_fn` tokenizes raw text without truncation, concatenates token IDs into one continuous stream, and slices exact two-thousand-forty-eight-token chunks with an all-ones attention mask.
* **Why all-ones matters for ModernBERT:** ModernBERT's `sdpa` path unpads tensors into two dimensions whenever padding tokens exist. Packing exact chunks keeps `Wqkv` hook outputs three-dimensional (batch size by sequence length by three times hidden size) and exercises the model's full two-thousand-forty-eight-token RoPE context.

### B. Full Co-Adaptation (All Student Weights Unfrozen)
* The teacher stays frozen in `eval()` mode (`requires_grad = False`).
* Every student parameter—including `tok_embeddings` and Layer zero—stays trainable (`requires_grad = True`) so the entire three-hundred-eighty-four-dimension network can co-adapt to the teacher's attention geometry.

### C. Single-A100 Memory and Optimization Plan
* **Mixed precision and checkpointing:** Both models load in `bfloat16` with `sdpa` attention, and the student enables gradient checkpointing (`use_reentrant=False`) to keep activation memory low.
* **Batching and accumulation:** We run `BATCH_SIZE = 4` with `GRAD_ACCUM_STEPS = 4` (effective batch size sixteen, or thirty-two thousand seven hundred sixty-eight tokens per optimizer update) so the forty-eight-head two-thousand-forty-eight-by-two-thousand-forty-eight `float32` relation matrices fit comfortably within eighty gigabytes of VRAM.
* **Optimizer-step-based scheduling:** `step` tracks real optimizer updates (not micro-batches), so changing `BATCH_SIZE` or `GRAD_ACCUM_STEPS` never distorts the schedule. We use fused `AdamW` (`lr = 3e-4`, `betas = (0.9, 0.98)`, `weight_decay = 0.01`), gradient clipping at `1.0`, one thousand warmup steps, and cosine decay over twenty thousand optimizer steps.

---

## 6. Error Tracking and Handoff to Stage 4

* **Stage 3 error metric:** Progress is monitored via the Relation KL-Divergence Loss logged on step one and every one hundred optimizer steps, plus a held-out validation split of two hundred fifty-six packed chunks evaluated every five hundred optimizer steps, with checkpoints saved every two thousand five hundred optimizer steps.
* **Downstream handoff:** The resulting checkpoint (`minilmv2-student/final`) feeds directly into Stage 4 (`distil_train.py`), where we align final pooled sentence vectors using Cosine plus MSE loss and evaluate real retrieval metrics on NanoBEIR (`MSMARCO` and `HotpotQA`), followed by Stage 5 supervised hard-negative fine-tuning.
