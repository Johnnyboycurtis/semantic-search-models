# ModernBERT-small-v2 Training Roadmap

This guide lays out the end-to-end training pipeline for `ModernBERT-small-v2` (twelve layers, three hundred eighty-four dimensions, six attention heads, two-thousand-forty-eight-token max context) on a single NVIDIA A100 GPU, using `Alibaba-NLP/gte-modernbert-base` as the teacher.

Every stage below has one specific job, and each design choice is explained so anyone reading the repository can immediately see *why* it is done this way.

---

## How the Stages Connect (The Big Picture)

If you are new to training embedding models, think of building a search model like training a new research librarian. We do not dump every skill on the model at once. Instead, each stage teaches one clear layer of understanding, giving the next stage a stronger starting point:

- **Stage 1 — Giving the Student a Head Start (Smart Initialization):** Instead of starting from complete random noise, we shrink the teacher's vocabulary and first layer down to fit our smaller student. *(What it learns: a clean starting vocabulary and basic structure so it does not have to start from zero. Why it matters: saves massive training time on a single GPU.)*
- **Stage 2 — Learning to Read (Masked Language Modeling / Fill-in-the-Blank):** We hide about thirty percent of the words in a passage and ask the student to guess the missing words from the surrounding text. *(What it learns: English grammar, word meanings in context, and everyday facts. Why it comes before Stage 3: most of the student's layers started blank after Stage 1, and you cannot teach someone to analyze a library before they can read a sentence.)*
- **Stage 3 — Learning How an Expert Connects Ideas (MiniLMv2 Attention Distillation):** Instead of checking final answers, we peek *inside* the larger teacher model while it reads and train the smaller student's final global layer to pay attention to the same relationships between words. *(What it learns: reading comprehension—linking pronouns to nouns, modifiers to subjects, and connecting clues spread far apart in a long document. Why it comes between Stage 2 and Stage 4: guessing missing words only teaches local clues. Stage 3 teaches the student **how** the teacher reads a document before Stage 4 ever asks it **where** to put that document on a map.)*
- **Stage 4 — Learning Where Documents Belong on a Map (Dense Retrieval Distillation):** For every document, the model now summarizes the whole text into a single point in space. We train the student to place each document in the same neighborhood where the teacher placed it. *(What it learns: whole-document meaning—putting articles about the same topic close together even when they use different words, and keeping unrelated topics far apart. Why it comes after Stage 3: without Stage 3, the student is only told **where** a document landed, without seeing the internal reading process that put it there.)*
- **Stage 5 — On-the-Job Search Practice (Supervised Hard-Negative Fine-Tuning):** The model now sees real short user questions paired with the one passage that actually answers each question, plus several almost-right decoys (hard negatives) that share keywords but do not answer the question. We also add simple tags—`search_query` and `search_document`—so the model knows short questions and longer passages play different roles. *(What it learns: how to ignore keyword traps and reshape the Stage 4 map so short, messy questions land right next to their true answers across everyday domains like finance, tech help, and science. Why it comes last: Stage 4 excels at matching two similar full paragraphs; Stage 5 sharpens the model for real-world search queries.)*

In one line: **Stage 1 gives it a head start, Stage 2 teaches it to read words, Stage 3 teaches it to connect ideas inside a document, Stage 4 teaches it where whole documents live on a map, and Stage 5 teaches it how to answer real search questions without getting fooled by look-alikes.**

---

## Stage 1: GUIDE Initialization (Completed)

- **Script:** `ModernBERT-small-v2/mlm/init_model_mlm.py`
- **Output Checkpoint:** `ModernBERT-small-v2/mlm/models/base-model`
- **Why We Do This Instead of Random Init or Copying All Layers:**
  - **Frequency-Weighted SVD (`768 -> 384`, no mean-centering):** Standard PCA subtracts the mean vector, which shifts the origin of the embedding space and distorts attention dot products and layer norms. Operating directly with SVD preserves pairwise dot products (`85.31%` variance retained). Weighting token counts with square-root smoothing on `johnnyboycurtis/Philosophy-of-Economics` plus a one-hundred-thousand-row shuffled sample (`seed = 12345`) of `sentence-transformers/npr` prioritizes high-value vocabulary while keeping unweighted token norms intact.
  - **Project Layer Zero Only (Leave Layers 1–11 Random):** Per the GUIDE paper (Tables seven and eight), projecting more than Layer zero traps deeper layers in rigid teacher subspaces and degrades final quality. Layer zero acts as the local syntax and cleanup layer; leaving Layers one through eleven random lets them organize freely around the three-hundred-eighty-four-dimension width.
  - **Bridge `Wqkv` and Output Projections (`Wo`, `mlp.Wo`) with the SVD Basis:** Multiplying `Wqkv` by the SVD basis `M` and `Wo` / `mlp.Wo` by `M^T` keeps the residual stream in the same compressed coordinate system. Heads and paired GeGLU neurons are selected by joint L2 norm so the highest-energy teacher components survive.
  - **2,048-Token Context Inheriting Teacher RoPE:** `build_student_config` constructs `ModernBertConfig` with `max_position_embeddings=2048` (matching realistic one-to-two-thousand-token training data) while copying `rope_parameters`, `global_attn_every_n_layers`, and `layer_norm_eps` from `gte-modernbert-base`.

---

## Stage 2: Two-Phase MLM Warmup (Completed)

- **Scripts:** `ModernBERT-small-v2/mlm/pre_train.py` (frozen `tok_embeddings`, `lr=5e-4`) followed by `ModernBERT-small-v2/mlm/pre_train_unfrozen.py` (all weights unfrozen, `lr=1e-4`)
- **Input Checkpoint:** `ModernBERT-small-v2/mlm/models/base-model`
- **Why We Run a Two-Phase Warmup:** Because Stage 1 only projected Layer zero and left Layers one through eleven randomly initialized, Stage 2A runs one epoch at thirty percent masking and two-thousand-forty-eight-token context with `tok_embeddings` frozen and an untied warm-started `decoder.weight` to wake up Layers one through eleven without scrambling the SVD token vectors. Stage 2B then runs one unfrozen epoch at a five-times lower learning rate (`1e-4`) so `tok_embeddings`, Layer zero, and Layers one through eleven co-adapt smoothly.

---

## Stage 3: MiniLMv2 Relation Distillation (Next Step)

- **Script:** `ModernBERT-small-v2/minilmv2_distill.py` (dataset prep & caching in `ModernBERT-small-v2/minilmv2_dataset.py`)
- **Input Checkpoint:** Output checkpoint from Stage 2B (`mlm-model-unfrozen/final`), with **all student weights unfrozen** (including `tok_embeddings` and Layer zero so the full network can co-adapt).
- **Output Checkpoint:** `./minilmv2-student/final`
- **What It Teaches the Model (Internal Engine):** Instead of looking at final sentence vectors, MiniLMv2 works inside the Transformer on raw, unlabeled text (the base parquet corpus merged with `gemma4_knowledge.csv`, tokenized to `MAX_LENGTH = 2048` and cached via `minilmv2_dataset.py`). It teaches your student's final layer (layer eleven) to mimic the post-RoPE Query-Query, Key-Key, and Value-Value attention relations of teacher global layer eighteen using forty-eight relation heads.
- **Why Stage 3 Runs the Teacher On the Fly (vs. Stage 4 Precomputed Vectors):**
  - **Stage 3 (`minilmv2_distill.py`)** distills internal `48 × seq_len × seq_len` self-attention relation matrices (Q-Q, K-K, V-V) for every sequence. At `seq_len = 2048`, those three matrices would take hundreds of megabytes *per sequence* to store on disk, so the dataset only stores tokenized `input_ids` and `attention_mask`, and the frozen teacher runs **on the fly** during training.
  - **Stage 4 (`create_distil_dataset.py` + `distil_train.py`)** distills the final 1D pooled sentence embedding vector (a single 384-dim vector per document after PCA). Those 1D vectors are tiny to store on disk, which is why Stage 4 precomputes and caches teacher vectors ahead of time.
- **How the Pipeline Works:**
  - **Hooking `attn` + Applying RoPE:** `QKVHook` captures both `Wqkv` and `position_embeddings` (`cos`, `sin`) from frozen `teacher.layers[18].attn` (global attention at roughly eighty-six percent depth) and trainable `student.layers[-1].attn`, applies RoPE to Queries and Keys on the sixty-four-dimension heads first (leaving Values unrotated), and then re-splits into forty-eight relation heads.
  - **Forty-Eight Relation Heads (`float32`):** `_to_relation_probs` reshapes `Q`, `K`, and `V` into forty-eight relation heads (sixteen dimensions per head for the seven-hundred-sixty-eight-dim teacher, eight for the three-hundred-eighty-four-dim student), casts to `float32`, and computes scaled dot-product softmax probability maps for the teacher and `F.log_softmax` for the student. Because these maps are sequence-length by sequence-length, the student learns directly from the wider teacher with no projection layer.
  - **Relation KL-Divergence Loss & Validation:** `minilmv2_relation_loss` uses `F.kl_div(s_log_prob, t_prob, reduction="none")` averaged across Query-Query, Key-Key, and Value-Value, valid tokens, and all forty-eight relation heads (eliminating any `1e-9` clamp dead-zone), with a two-hundred-fifty-six-chunk held-out validation split evaluated every five hundred optimizer steps.
  - **Optimization:** Runs `AdamW` (`lr=3e-4`, `betas=(0.9, 0.98)`, `fused=True`) with gradient clipping at `1.0`, `hook.clear()` after each backward pass, and a cosine schedule over twenty thousand optimizer steps (one thousand warmup steps).
- **Why It Matters:** It transfers *how the teacher reads and connects tokens* directly into your six-head student without needing matching head counts. Stage 3 is **optional** (you *can* go straight from longer MLM → Stage 4 as in the earlier `v2.0` baseline) — it is a bet that giving all 12 internal layers dense token-to-token attention supervision yields a higher ceiling in Stages 4 and 5, especially on longer documents and harder reasoning. Compare Stage 4 starting from `minilmv2-student/final` against Stage 4 starting from `mlm-model-unfrozen/final` to measure the actual payoff.
- **How to Evaluate Stage 3 (And Why Not to Judge It by MTEB / Cosine Similarity Yet):**
  - **What Stage 3 actually optimizes:** The KL-divergence loss only supervises *relative token-to-token attention patterns* inside the Transformer (`Q·Qᵀ`, `K·Kᵀ`, `V·Vᵀ` dot products at layer 11). Those dot products are **rotation- and scale-invariant** — the student can match the teacher's exact attention geometry while its raw hidden vectors still point in a completely arbitrary coordinate system (not trained for mean-pooling or cosine search).
  - **What is never trained in Stage 3:** Neither mean-pooling nor contrastive/embedding-space alignment happens here. There is no loss telling the model "put similar sentences close together in 384-dim cosine space" or "push unrelated sentences apart."
  - **Consequence:** Running MTEB or checking raw cosine similarity directly on `minilmv2-student/final` right after Stage 3 will likely look unimpressive or even worse than a Stage-4-only model — that does **not** mean Stage 3 failed!
  - **How to actually judge success:**
    1. **During Stage 3:** Watch `Val Relation KL Loss` (every `500` steps on the held-out `256` examples). It should drop steadily from its initial value (e.g., `~4.9`) and plateau well below it without climbing back up. (It won't reach `0.0` due to the 384-dim/12-layer vs. 768-dim/22-layer capacity gap.)
    2. **After Stage 4 (the real test):** Run Stage 4 (`distil_train.py`) starting from `minilmv2-student/final` and compare its NanoBEIR (`MSMARCO` / `HotpotQA`) score and convergence speed against your baseline that skipped Stage 3. If Stage 3 worked, Stage 4 should converge faster and/or reach a higher retrieval score.

---

## Stage 4: Dense Retrieval Distillation

- **Script:** `ModernBERT-small-v2/distil_train.py`
- **Input Checkpoint:** `./minilmv2-student/final` loaded as a `SentenceTransformer` (mean pooling plus L2 normalization, all weights unfrozen).
- **Output Checkpoint:** `ModernBERT-small-distilled-v2/final`
- **What It Teaches the Model (Output Search Space):** Aligns the student's final three-hundred-eighty-four-dimension sentence vectors to `gte-modernbert-base`'s embedding geometry using **Cosine Distance plus MSE** (`CosinePlusMSELoss`) against pre-computed teacher embeddings, evaluated on NanoBEIR (`MSMARCO` and `HotpotQA`).
- **Why It Matters:** Stage 3 aligned the student's internal attention; Stage 4 places the final pooled vectors into the right neighborhood for semantic search.
- **Watchouts (from `v2.0` MTEB Benchmarks):**
  - **Teacher Prefix Consistency:** Verify whether `gte-modernbert-base` pre-computations use task prefixes or raw text, so Stage 4 does not bake in a prefix convention that conflicts with Stage 5.
  - **Symmetric vs. Asymmetric Split:** `v2.0` (which stopped at dense MSE distillation) matched `all-MiniLM-L6-v2` on symmetric paragraph retrieval (`ArguAna`: `0.5067` vs. `0.5017`) but trailed on short-query asymmetric retrieval (`SciFact`, `NFCorpus`, `FiQA2018`). Do not expect Stage 4 alone to close the asymmetric gap—that is Stage 5's job.

---

## Stage 5: Supervised Hard-Negative Fine-Tuning

> [!IMPORTANT]
> **Data Diversity Reminder (do not skip!):** Stages 3 and 4 rely heavily on `mlm_dataset.parquet` (`5.30M` rows) + `gemma4_knowledge.csv` (`388k` rows, Wiki40B-derived), which skews encyclopedic. For Stage 5, combine the **user's curated use-case query+document dataset** with diverse general asymmetric QA/search datasets (e.g., MS MARCO, Natural Questions, StackExchange/FiQA-style forum QA, scientific/biomedical QA). Watch the sampling ratio if the curated set is much smaller than the general sets, and keep `search_query` / `search_document` prefixes consistent across both.

- **Input Checkpoint:** `ModernBERT-small-distilled-v2/final`
- **What It Teaches the Model (Precision Ranking):** Following the Nomic Embed recipe, train for **one epoch** on curated query-passage pairs using `search_query` and `search_document` prefixes, InfoNCE loss, and seven randomly sampled hard negatives per query.
- **Why It Matters:** Teaches the model to separate true answers from "almost-right" distractors that share keywords with the query.
- **Watchouts:**
  - **Asymmetric Domain & Query-Length Coverage:** Include diverse short-query-to-long-passage QA pairs (e.g., MS MARCO, Natural Questions, StackExchange/FiQA-style forum QA) so the model generalizes beyond Wikipedia/encyclopedic prose (`v2.0` lagged furthest on `FiQA2018`: `0.1908` vs. `0.3687`).
  - **Evaluation Prompt Alignment:** Keep the `search_query` and `search_document` prefixes consistent between Stage 5 training, inference, and `mteb` evaluation configs.

---

## Consolidated Engineering Principles

- **Why All Student Weights Stay Unfrozen:** GUIDE is a warm start, not a lock. Because compressing seven hundred sixty-eight dimensions down to three hundred eighty-four is lossy, keeping `tok_embeddings` and Layer zero trainable lets the entire network co-adapt.
- **Single-A100 VRAM & Optimizer Playbook:** Always use `bfloat16` mixed precision with `sdpa` attention and `gradient_checkpointing` (`use_reentrant=False`). Use `adamw_torch_fused` when VRAM allows, or `adamw_bnb_8bit` if you need to save optimizer memory. For dense distillation (Stage 4), pre-compute teacher embeddings to disk so the teacher does not occupy VRAM during training.
- **Inference & Benchmarking Precision:** Because `ModernBERT-small-v2` is a 12-layer encoder supporting up to `2,048` tokens (vs. 6-layer / `256`-token baselines like `all-MiniLM-L6-v2`), `FP32` evaluation can be ~3x slower on longer corpora (`FiQA2018`: `205.4s` vs. `67.2s`). Pass `model_kwargs={"torch_dtype": "bfloat16"}` (or `"float16"`) during `mteb` benchmarks and serving.
