# Technical Proposal: GUIDE Initialization and Two-Phase Masked Language Modeling Warmup for ModernBERT-small-v2

**Author:** Lead ML Engineer  
**Target Model:** `ModernBERT-small-v2` (twelve layers, three hundred eighty-four hidden dimensions, six attention heads, seven-hundred-sixty-eight-dimension GeGLU intermediate width, two-thousand-forty-eight-token maximum context)  
**Teacher Model:** `Alibaba-NLP/gte-modernbert-base` (twenty-two layers, seven hundred sixty-eight hidden dimensions, twelve attention heads, fifty thousand three hundred sixty-eight vocabulary tokens)  
**Implementations:** `ModernBERT-small-v2/mlm/init_model_mlm.py`, `ModernBERT-small-v2/mlm/pre_train.py`, and `ModernBERT-small-v2/mlm/pre_train_unfrozen.py`

---

## 1. Executive Summary

Building a compact, high-accuracy semantic embedding model from scratch is compute-intensive and often struggles to match the linguistic depth of larger pretrained Transformers. For `ModernBERT-small-v2`, our goal is a deep-and-narrow twelve-layer, three-hundred-eighty-four-dimension bidirectional encoder capable of two-thousand-forty-eight-token retrieval—roughly half the depth and half the width of `Alibaba-NLP/gte-modernbert-base`.

Rather than initializing all twelve layers randomly or relying on naive layer dropping, this proposal lays out a three-step foundation before Stage 3 (MiniLMv2 relation distillation):

* **Stage 1 — GUIDE Structural Initialization (`init_model_mlm.py`):** Compresses the teacher's token embedding table from seven hundred sixty-eight to three hundred eighty-four dimensions using frequency-weighted exact SVD (without mean-centering) and projects **only Layer zero** into the compressed subspace, leaving Layers one through eleven randomly initialized.
* **Stage 2A — Frozen-Embedding MLM Warmup (`pre_train.py`):** Runs one epoch of Masked Language Modeling at thirty percent masking probability with `tok_embeddings` frozen and an untied `decoder.weight` warm-started from `tok_embeddings`. This wakes up the randomly initialized Layers one through eleven and stabilizes their GeGLU and residual representations without distorting the SVD-initialized token vectors.
* **Stage 2B — Unfrozen MLM Co-Adaptation (`pre_train_unfrozen.py`):** Runs a second one-epoch pass on the same corpus with **every parameter unfrozen** (`frozen = 0`) at a five-times lower learning rate (`1e-4`), allowing `tok_embeddings`, Layer zero, and Layers one through eleven to co-adapt smoothly in the compressed three-hundred-eighty-four-dimension space.

---

## 2. Target Architecture: Teacher vs. Student

Both models belong to the ModernBERT bidirectional encoder family, using Rotary Position Embeddings (RoPE), GeGLU feed-forward blocks, pre-layer normalization, and alternating global and local sliding-window attention (`global_attn_every_n_layers = 3`, `local_attention = 128`).

### Teacher: `Alibaba-NLP/gte-modernbert-base`
* **Depth and Width:** Twenty-two Transformer layers with a seven-hundred-sixty-eight-dimension hidden size.
* **Attention Heads:** Twelve attention heads at sixty-four dimensions per head (fused `Wqkv` projection output of two thousand three hundred four dimensions).
* **Vocabulary:** Fifty thousand three hundred sixty-eight subword tokens.

### Student: `ModernBERT-small-v2` (Deep and Narrow)
* **Depth and Width:** Twelve Transformer layers with a three-hundred-eighty-four-dimension hidden size. Following the deep-and-narrow design principle, keeping twelve layers preserves multi-hop compositional reasoning while halving the width cuts activation and vector-storage footprints.
* **Attention Heads:** Six attention heads at sixty-four dimensions per head (fused `Wqkv` output of one thousand one hundred fifty-two dimensions). Keeping the per-head dimension at sixty-four matches the teacher's attention head geometry and preserves tensor-core efficiency.
* **GeGLU Feed-Forward Width:** `intermediate_size = 768` post-gate (meaning the pre-gate `Wi` projection is one thousand five hundred thirty-six dimensions, a four-times pre-gate expansion on the three-hundred-eighty-four-dimension residual stream, with all dimensions multiples of sixty-four).
* **Context and RoPE Inheritance:** `build_student_config` sets `max_position_embeddings = 2048` while copying `rope_parameters`, `global_attn_every_n_layers`, `local_attention`, and `layer_norm_eps` directly from `gte-modernbert-base`.

---

## 3. Stage 1: GUIDE Structural Initialization (`init_model_mlm.py`)

### A. Why Uncentered SVD Preserves Dot Products (vs. PCA Mean-Centering)
Standard random initialization forces a narrow student to re-learn fifty thousand three hundred sixty-eight token representations from zero. Conversely, standard Principal Component Analysis (PCA) subtracts the mean embedding vector `mu` (`E_centered = E_T - mu`) before decomposing.

Mathematically, shifting the origin by `mu` alters every pairwise dot product: `(x - mu)^T (y - mu) = x^T y - mu^T (x + y) + mu^T mu`. In a Transformer, changing token dot products and shifting the origin directly distorts LayerNorm means and variances as well as downstream attention scores.

Following **GUIDE** (Trinh, Menghani, and Vee, 2025, `arXiv:2510.06502v1`), we instead compute an exact Singular Value Decomposition (SVD) **without mean-centering**. Because the resulting projection matrix `M` (shape seven hundred sixty-eight by three hundred eighty-four) has orthonormal columns (`M^T M = I_384`), `E_S = E_T @ M` is the optimal rank-three-hundred-eighty-four orthogonal projection in Frobenius norm while preserving the origin of the space.

### B. Frequency-Weighted SVD and Unweighted Projection Math
Not all tokens in the vocabulary matter equally for downstream retrieval. To prioritize tokens that actually appear in realistic academic, economic, and general-domain prose:

1. **Corpus Aggregation:** We load up to fifty thousand rows from `johnnyboycurtis/Philosophy-of-Economics` and concatenate a shuffled sample of **one hundred thousand rows** from `sentence-transformers/npr` (`seed = 12345`, formatted as `title` plus double newline plus `body`).
2. **Token Counting:** We tokenize the combined text stream up to `STUDENT_MAX_LENGTH = 2048` and accumulate raw token frequencies `count[i]` for every token ID `i` from `0` to `50,367`.
3. **Square-Root Smoothing:** We compute per-token weights as `w[i] = sqrt(count[i] + 1.0)`, and explicitly set `w[pad_token_id] = 0.0` so padding never steers the subspace. Square-root smoothing prevents ultra-frequent stopwords (like "the" or punctuation) from completely dominating the basis while still down-weighting unused tokens.
4. **Exact SVD:** We scale each row of the teacher's embedding table `E_T` (shape `50,368` by `768`) by its weight: `E_weighted[i, :] = E_T[i, :] * w[i]`. We then factorize `E_weighted = U @ diag(S) @ Vt` and take the top three hundred eighty-four right singular vectors transposed: `M = Vt[:384, :].T` (shape `768` by `384`).
5. **Retained Variance Calculation:** The fraction of frequency-weighted variance retained is `sum(S[:384]^2) / sum(S^2)`, which equals **eighty-five point three one percent** on the combined corpus (since squared singular values equal the eigenvalues of `E_weighted^T @ E_weighted`).
6. **Unweighted Projection:** Crucially, we project the **unweighted** teacher embedding table `E_S = E_T @ M` (shape `50,368` by `384`) and zero out the `[PAD]` row. If we had used `E_weighted @ M`, rare tokens would have been shrunk by `sqrt(1)` relative to frequent tokens, corrupting token L2 norms. Projecting unweighted `E_T` uses the frequency-optimal subspace `M` while keeping every token's true vector norm intact.

### C. Projecting Layer Zero Only (Leaving Layers 1–11 Random)
A central empirical finding in the GUIDE paper (Tables seven and eight) is that projecting more than the first Transformer block actually *degrades* final student quality—and naive `first-N` uniform layer selection performs worse than random initialization at scale. Deeper projected layers become trapped in rigid teacher subspaces.

Accordingly, `project_layer` transfers **only Layer zero** (`teacher.layers[0]` into `student.layers[0]`), using `M` and `M^T` to keep the residual stream in the exact same compressed coordinate system:

* **Residual-Stream Invariance (`M` on inputs, `M^T` on outputs):** If a student hidden vector is `h_S = h_T @ M` (shape `1` by `384`), then multiplying a teacher input weight matrix `W_in` on the right by `M` yields `h_S @ (W_in @ M)^T = h_T @ (M @ M^T) @ W_in^T`, which approximates `h_T @ W_in^T` inside the teacher's full seven-hundred-sixty-eight-dimension space. Conversely, multiplying an output weight matrix `W_out` on the left by `M^T` (`M^T @ W_out`) projects the intermediate result back into the student's three-hundred-eighty-four-dimension residual stream.
* **Attention Bridging and Head Selection (`Wqkv` and `Wo`):**
  1. Project `t_wqkv_proj = t_wqkv @ M` (shape `2304` by `384`) and `t_wo_proj = M^T @ t_wo` (shape `384` by `768`).
  2. Split `t_wqkv_proj` along rows into `Q`, `K`, and `V` (each `768` by `384`), and reshape each into twelve attention heads of shape `12` by `64` by `384`. Reshape `t_wo_proj` into `384` by `12` by `64`.
  3. Rank all twelve heads by their **joint L2 norm** across all four matrices: for each head `h`, `head_score[h] = sqrt(sum(Q[h]^2) + sum(K[h]^2) + sum(V[h]^2) + sum(t_wo_proj[:, h, :]^2))`.
  4. Select the top six heads sorted in their original order and concatenate them back into `s_wqkv_final` (shape `1152` by `384`) and `s_wo_final` (shape `384` by `384`).
* **GeGLU MLP Bridging and Paired Neuron Selection (`Wi` and `mlp.Wo`):**
  1. Project `t_wi_proj = t_wi @ M` (shape `2304` by `384`) and `t_mlp_wo_proj = M^T @ t_mlp_wo` (shape `384` by `1152`).
  2. Split `t_wi_proj` into paired Gate (`1152` by `384`) and Value (`1152` by `384`) blocks. Because GeGLU computes `gelu(x @ W_gate^T) * (x @ W_val^T)`, Gate row `n` and Value row `n` must stay paired.
  3. Rank all one thousand one hundred fifty-two paired neurons by their **joint L2 norm**: for each neuron `n`, `neuron_score[n] = sqrt(sum(Gate[n]^2) + sum(Val[n]^2) + sum(t_mlp_wo_proj[:, n]^2))`.
  4. Select the top seven hundred sixty-eight neurons in their original order to form `s_wi_final` (shape `1536` by `384`) and `s_mlp_wo_final` (shape `384` by `768`).
* **Layers One Through Eleven:** Remain randomly initialized so they can organize freely around the three-hundred-eighty-four-dimension width during warmup.

### D. Startup Verification
Before saving `./models/base-model`, `init_model_mlm.py` runs two sanity checks: loading the checkpoint as `ModernBertForMaskedLM` (`tie_word_embeddings=False`) to confirm finite logits and loss, and loading it as a `SentenceTransformer` to confirm three-hundred-eighty-four-dimension embedding output.

---

## 4. Stage 2A: Frozen-Embedding MLM Warmup (`pre_train.py`)

### A. Why Run MLM Warmup Before Distillation
Although GUIDE gives us a strong token embedding table and Layer zero, **eleven of our twelve layers are still completely random**. Jumping straight into Stage 3 (MiniLMv2) would force those eleven random layers to learn syntax, lexical semantics, and GeGLU feature representations solely from backpropagated attention-map KL-divergence at layer eleven.

Moreover, in **MiniLMv2** (Wang et al., 2021, Section five point one), the authors specifically observed that students trained purely with relation distillation can trail MLM-trained baselines on grammatical acceptability (CoLA), and that MLM supervision strengthens fine-grained linguistic structure. Finally, in the GUIDE paper itself, GUIDE initialization combined nearly additively with knowledge distillation when paired with a language-modeling prediction objective.

### B. Protecting SVD Embeddings with Untied Decoder Warm-Start
During Stage 2A, we want Layers one through eleven to wake up and align with Layer zero's coordinate system—**without** letting large, noisy gradients from randomly initialized layers scramble our SVD-compressed token embeddings on step one:

* **Untied MLM Head Warm-Start:** We load `./models/base-model` via `AutoModelForMaskedLM` with `tie_word_embeddings=False`, and copy `tok_embeddings.weight` into `model.decoder.weight` before training.
* **Frozen Lookup Table, Trainable Decoder:** We set `model.model.embeddings.tok_embeddings.weight.requires_grad = False` (nineteen point three four million frozen parameters), leaving `embeddings.norm`, Layers zero through eleven, and `decoder` trainable (thirty-seven point two four million trainable parameters). The untied `decoder.weight` absorbs the token-prediction objective while `tok_embeddings` stays anchored.

### C. Objective Function, Schedule Math, and `transformers` 5.x Choices
* **Masked Language Modeling Loss (`mlm_probability = 0.30`):** `DataCollatorForLanguageModeling` randomly selects thirty percent of non-special tokens as the masked set `M` (replacing eighty percent with `[MASK]`, ten percent with random vocabulary tokens, and leaving ten percent unchanged). The loss averages negative log-likelihood over `M`: `L_MLM = -(1 / |M|) * sum_{t in M} log(softmax(h_t @ W_dec^T + b_dec)[y_t])`. Using thirty percent masking (double the classic BERT fifteen percent rate) forces deeper contextual reasoning across longer spans.
* **Corpus and Split:** Loads the multi-domain `mlm_dataset.parquet` corpus (~5.3 million rows combining MS MARCO, Stanford Encyclopedia of Philosophy, NPR, and FineWiki English), deterministically holds out `EVAL_SIZE = 2000` records (`seed = 42`), and tokenizes up to `max_length = 2048`.
* **Precision, Optimizer, and Cosine Schedule:** Master weights load in `float32` with `bf16 = True` mixed precision, `sdpa` attention, gradient checkpointing (`use_reentrant=False`, required when inputs to the Transformer are frozen), and `optim = "adamw_torch_fused"` (`weight_decay = 0.01`, `max_grad_norm = 1.0`). The learning rate warms up linearly from `0` to `lr_peak = 5e-4` over `warmup_steps = 1000`, then decays via `lr(t) = 0.5 * lr_peak * (1 + cos(pi * (t - 1000) / (T - 1000)))` over **one epoch** (`T` total optimizer steps).
* **`transformers` 5.x Compatibility:** In `transformers` five point x (5.17 / 5.22 on Colab), `group_by_length` was removed from `TrainingArguments` in favor of `train_sampling_strategy`. We intentionally keep default `"random"` sampling because `"batch_rebalance"` or `"group_by_length"` without a precomputed `"length"` column triggers a single-threaded Python scan over all five point three million Arrow rows at startup. We also set `log_level = "info"`, `logging_first_step = True`, and attach `PlainTextLogCallback` (`print(..., flush=True)`) so Colab displays plain-text loss updates immediately rather than hiding them inside an HTML widget.

---

## 5. Stage 2B: Full Unfrozen MLM Co-Adaptation (`pre_train_unfrozen.py`)

### A. Why a Second Unfrozen Pass Is Essential
GUIDE compression from seven hundred sixty-eight to three hundred eighty-four dimensions is inherently lossy (retaining eighty-five point three one percent variance). Once Stage 2A has awakened Layers one through eleven and stabilized their residual streams, keeping `tok_embeddings` frozen permanently would prevent the vocabulary table from adjusting to the newly formed internal representations.

Stage 2B loads the Stage 2A checkpoint (`mlm-model/final`) and sets `requires_grad = True` on **every parameter in the model** (`frozen = 0`).

### B. Controlled Co-Adaptation Settings
* **Five-Times Lower Learning Rate:** Because the model is already warmed up and `tok_embeddings` is now trainable, we lower `learning_rate` from `5e-4` down to **`1e-4`** (one times ten to the minus four) with `warmup_steps = 1000` and cosine decay for **one epoch** on the exact same dataset and deterministic `2,000`-row eval split. This lets the token embeddings, Layer zero, and Layers one through eleven co-adapt smoothly without destabilizing the SVD geometry.
* **Single-A100 VRAM and Logits Upcast Math:** With `per_device_train_batch_size = 16`, `gradient_accumulation_steps = 4` (effective batch sixty-four, or one hundred thirty-one thousand seventy-two tokens per optimizer step at `max_length = 2048`), and `vocab_size = 50,368`, the output logits tensor has shape `16` by `2048` by `50,368`. Even in `bfloat16` (`3.30` gigabytes), `CrossEntropyLoss` upcasts logits to `float32` (`6.60` gigabytes) and allocates matching `log_softmax` and gradient buffers (~`15` to `20` gigabytes total). Combined with first-step kernel compilation, VRAM peaks near eighty gigabytes on step one before settling to a steady **~52 gigabytes** at one hundred percent GPU utilization.

---

## 6. Verification and Handoff to Stage 3

Both Stage 2A and Stage 2B evaluate `eval_loss` every `2,000`–`2,500` steps on the deterministic two-thousand-example holdout with `load_best_model_at_end = True`. The resulting checkpoint (`mlm-model-unfrozen/final`) is a fully co-adapted, two-thousand-forty-eight-token `ModernBERT-small-v2` base model—ready to be loaded via `AutoModel` in Stage 3 (`minilmv2_distill.py`), where `teacher.layers[18]` transfers `gte-modernbert-base`'s post-RoPE retrieval attention relations into the student's final layer.

---

## 7. References

1. **GUIDE:** Khoa Trinh, Gaurav Menghani, and Erik Vee. *Guided Initialization and Distillation of Embeddings (GUIDE)*. Google Research, October 2025 (`arXiv:2510.06502v1`).
2. **MiniLMv2:** Wenhui Wang, Hangbo Bao, Shaohan Huang, Li Dong, and Furu Wei. *MiniLMv2: Multi-Head Self-Attention Relation Distillation for Compressing Pretrained Transformers*. Microsoft Research, ACL-IJCNLP 2021 (`arXiv:2012.15828v2`).
3. **MiniLM:** Wenhui Wang, Furu Wei, Li Dong, Hangbo Bao, Nan Yang, and Ming Zhou. *MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers*. Microsoft Research, NeurIPS 2020 (`arXiv:2002.10957v2`).
4. **ModernBERT & GTE-ModernBERT:** Hugging Face `transformers` ModernBERT architecture (`ModernBertConfig`, `ModernBertModel`, `ModernBertForMaskedLM`) and `Alibaba-NLP/gte-modernbert-base`.
5. **BERT & RoBERTa MLM:** Jacob Devlin et al. (2018), *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding* (`arXiv:1810.04805`); Yinhan Liu et al. (2019), *RoBERTa: A Robustly Optimized BERT Pretraining Approach* (`arXiv:1907.11692`).
