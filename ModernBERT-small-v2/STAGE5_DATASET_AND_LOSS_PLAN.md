# Stage 5: Dataset & Loss Plan (`ModernBERT-small-v2`)

This document tracks the **thirteen locked-in Hugging Face datasets** (fifteen configs/splits, roughly **1.06 million rows**) for Stage 5 (Supervised Hard-Negative Contrastive Fine-Tuning), how each dataset is transformed into a standard format, and the **specific Sentence Transformers v5 loss configuration** assigned to each dataset.

---

## 1. Loss Selection Strategy (Evaluated Against Sentence Transformers v5)

There is no single "one size fits all" loss. Instead of applying the same default everywhere, we match **three distinct loss configurations** to each dataset's exact structure and false-negative risk—while explicitly skipping losses built for other tasks.

### The Three Loss Configurations We Use

- **A. `CachedGISTEmbedLoss` (Guide-Filtered In-Batch Contrastive Loss):**
  - Uses frozen `Alibaba-NLP/gte-modernbert-base` as `guide=` to automatically discard **false negatives** inside each batch (`margin_strategy="relative"`, `margin=0.05`, `temperature=0.05`, `mini_batch_size=32`, `contrast_positives=False` for retrieval).
  - **Best for:** Pair or triplet datasets mined automatically (web Q&A, StackExchange, biomedical, arXiv, code search) where another document in the batch—or even a mined negative—might accidentally be a valid answer.
  - **Sampler:** `BatchSamplers.NO_DUPLICATES`.
  - **Trade-off:** Slower than CMNRL because the guide model encodes each batch too, so we reserve it for the datasets with the highest false-negative risk (or swap to CMNRL if you want faster iteration).

- **B. `CachedMultipleNegativesRankingLoss` — GTE Four-Direction Variant (`cmnrl_4dir`):**
  - Uses `directions=("query_to_doc", "query_to_query", "doc_to_query", "doc_to_doc")`, `partition_mode="joint"`, `scale=20.0`, `mini_batch_size=32`.
  - **Best for:** Clean **two-column `(anchor, positive)` pairs** and **single-negative `(anchor, positive, negative)` triplets** where you want the strongest possible signal per batch (matching the GTE paper's improved contrastive loss).
  - **Sampler:** `BatchSamplers.NO_DUPLICATES`.

- **C. `CachedMultipleNegativesRankingLoss` — Forward InfoNCE + Hardness Weighting (`cmnrl_hard`):**
  - Uses `directions=("query_to_doc",)`, `partition_mode="joint"`, `scale=20.0`, `mini_batch_size=32`, `hardness_mode="hard_negatives"`, `hardness_strength=5.0` (the EmbeddingGemma recipe built into Sentence Transformers v5).
  - **Best for:** **Multi-negative n-tuples** (`anchor`, `positive`, `negative_1`, ..., `negative_k`) or curated hard-negative triplets where the explicit negatives are trustworthy and deserve extra focus over random in-batch negatives.
  - **Sampler:** `BatchSamplers.NO_DUPLICATES`.

### Optional Wrappers & Follow-Up Losses (Not Required for First Run)

- **`MatryoshkaLoss` (Optional Wrapper):** If you want truncatable embeddings (for example, `matryoshka_dims=[384, 256, 128, 64]`), wrap any of the three `Cached*` losses above in `MatryoshkaLoss`. *(Do NOT use `Matryoshka2dLoss` or `AdaptiveLayerLoss`, which explicitly reject `Cached*` losses.)*
- **`DistillKLDivLoss` / `MarginMSELoss` (Optional Stage 5B / Score Distillation):** Only useful if you precompute teacher scalar scores `[teacher(q, pos), teacher(q, neg_i)]` for every row. They transfer fine-grained ranking order on a fixed set of negatives, without in-batch negatives. Great as a short follow-up polish, not needed for the main Stage 5 run.
- **`GlobalOrthogonalRegularizationLoss` (Optional Regularizer):** Can be added as a small auxiliary loss if embedding similarity distributions ever look overly clustered, though CMNRL/GIST at large batch size usually prevents collapse on its own.

### Losses Explicitly Ruled Out for Stage 5

- **`BatchAllTripletLoss`, `BatchHardTripletLoss`, `BatchSemiHardTripletLoss`, `BatchHardSoftMarginTripletLoss`:** Require integer class labels with at least two examples per class (classification/re-ID style), not retrieval pairs.
- **`ContrastiveLoss`, `OnlineContrastiveLoss`:** Require binary `0` or `1` labeled pairs with a fixed margin; weaker than InfoNCE because they do not rank across a batch.
- **`ContrastiveTensionLoss`, `ContrastiveTensionLossInBatchNegatives`:** Unsupervised single-sentence losses.
- **`CoSENTLoss`, `CosineSimilarityLoss`, `AnglELoss`:** Built for continuous similarity scores (STS benchmarks). *(We can revisit `CoSENTLoss` or `AnglELoss` only if we later add STS regression data.)*
- **`DenoisingAutoEncoderLoss`:** Unsupervised TSDAE reconstruction—wrong stage.
- **`SoftmaxLoss`:** Classifier head for NLI / multi-class pair labels.
- **`TripletLoss`:** Single-negative fixed-margin loss with no in-batch negatives; strictly dominated by `CachedMultipleNegativesRankingLoss` and `CachedGISTEmbedLoss`.
- **`MultipleNegativesSymmetricRankingLoss`, `CachedMultipleNegativesSymmetricRankingLoss`:** Deprecated in Sentence Transformers v5 (merged into `MultipleNegativesRankingLoss` / `CachedMultipleNegativesRankingLoss` via `directions` and `partition_mode`).

---

## 2. How Different Formats Train Together in `SentenceTransformerTrainer`

You do **not** need to merge pairs and triplets into one table. Pass a **dictionary of named datasets** and a matching **dictionary of losses**:

- Every dataset gets its own homogeneous batches (all pairs together, all triplets together, all n-tuples together).
- Every dataset uses the same exact task prefixes:
  - Queries get `"search_query: "` prepended.
  - Positives and negatives get `"search_document: "` prepended.
- Standard column names after preprocessing:
  - Pair datasets: `anchor`, `positive`
  - Single-negative triplet datasets: `anchor`, `positive`, `negative`
  - Multi-negative triplet datasets: `anchor`, `positive`, `negative_1`, ..., `negative_k`
- **Batching:** Use `batch_sampler=BatchSamplers.NO_DUPLICATES` and `group_by_length=True` (so long-context rows batch together instead of padding short batches out to 2,048 tokens).

---

## 3. Dataset-by-Dataset Plan (~1.06M Target Rows Total)

### Group A: Web Search (350,000 rows)

- **1. `sentence-transformers/msmarco-co-condenser-margin-mse-sym-mnrl-mean-v1`**
  - **Config / Split:** `triplet` / `train` (502.9K available, 237.8 MB parquet).
  - **Target sample:** 250,000 rows.
  - **Raw columns:** `query`, `positive`, `negative`.
  - **Transform:** Rename `query` to `anchor`. Prepend task prefixes.
  - **Assigned Loss:** `CachedMultipleNegativesRankingLoss` (**`cmnrl_hard`**: `directions=("query_to_doc",)`, `hardness_mode="hard_negatives"`, `hardness_strength=5.0`).
  - **Why this loss:** Dense-mined MS MARCO negatives are strong asymmetric search distractors; hardness weighting puts extra focus on separating the true passage from the close distractor. *(Alternative: `CachedGISTEmbedLoss` if you want extra false-negative safety on MS MARCO's unlabeled passages.)*

- **2. `tomaarsen/gooaq-hard-negatives`** *(replaces raw `gooaq` pairs)*
  - **Config / Split:** `triplet-5` / `train` (2.29M available, 2.4 GB parquet).
  - **Target sample:** 100,000 rows.
  - **Raw columns:** `question`, `answer`, `negative_1` through `negative_5`.
  - **Transform:** Rename `question` to `anchor`, `answer` to `positive`, keep `negative_1` through `negative_3` (or all 5 if speed/VRAM allows). Prepend task prefixes.
  - **Assigned Loss:** `CachedMultipleNegativesRankingLoss` (**`cmnrl_hard`**: `directions=("query_to_doc",)`, `hardness_mode="hard_negatives"`, `hardness_strength=5.0`).
  - **Why this loss:** Docs specifically recommend standard forward `("query_to_doc",)` InfoNCE for multi-negative n-tuples, and `gooaq-hard-negatives` already skipped the top 10 closest docs during mining to suppress false negatives.

### Group B: Multi-Hop & Open-Domain Wikipedia QA (239,800 rows)

- **3. `tomaarsen/natural-questions-hard-negatives`** *(replaces raw `natural-questions` pairs)*
  - **Config / Split:** `triplet-5` / `train` (96.7K available, 240.2 MB parquet).
  - **Target sample:** 95,000 rows.
  - **Raw columns:** `query`, `answer`, `negative_1` through `negative_5`.
  - **Transform:** Rename `query` to `anchor`, `answer` to `positive`, keep `negative_1` through `negative_3` (or all 5). Prepend task prefixes.
  - **Assigned Loss:** `CachedMultipleNegativesRankingLoss` (**`cmnrl_hard`**: `directions=("query_to_doc",)`, `hardness_mode="hard_negatives"`, `hardness_strength=5.0`).
  - **Why this loss:** Multi-negative n-tuple format with pre-filtered hard negatives (`range_min=10`).

- **4. `sentence-transformers/hotpotqa`**
  - **Config / Split:** `triplet` / `train` (84.5K available, 53.1 MB parquet). *(Do NOT use `triplet-all`.)*
  - **Target sample:** All 84,500 rows.
  - **Raw columns:** `anchor`, `positive`, `negative`.
  - **Transform:** Already in `anchor`, `positive`, `negative` format. Prepend task prefixes.
  - **Assigned Loss:** `CachedMultipleNegativesRankingLoss` (**`cmnrl_4dir`**: `directions=("query_to_doc", "query_to_query", "doc_to_query", "doc_to_doc")`, `partition_mode="joint"`).
  - **Why this loss:** Single-negative triplets — GTE's four-direction contrastive loss pulls multi-hop queries toward their supporting paragraphs while separating different questions and passages from each other.

- **5. `sentence-transformers/trivia-qa-triplet`**
  - **Config / Split:** `triplet` / `train` (60.3K available, 52.4 MB parquet). *(Do NOT use `triplet-all`.)*
  - **Target sample:** All 60,300 rows.
  - **Raw columns:** `anchor`, `positive`, `negative`.
  - **Transform:** Already in `anchor`, `positive`, `negative` format. Prepend task prefixes.
  - **Assigned Loss:** `CachedMultipleNegativesRankingLoss` (**`cmnrl_4dir`**).
  - **Why this loss:** Clean single-negative factual triplets benefit from the stronger four-direction joint softmax.

### Group C: Finance & Technical Prose (75,000 rows)

- **6. `mlfoundations-dev/stackexchange_money`**
  - **Config / Split:** `default` / `train` (50.0K available, 167.5 MB parquet).
  - **Target sample:** ~48,000 rows (after decontamination).
  - **Raw columns:** `instruction`, `completion`, `conversations`.
  - **Transform:** Rename `instruction` to `anchor` and `completion` to `positive` (drop `conversations`). **Required decontamination:** load `BeIR/fiqa` test queries and drop any row with normalized exact or high n-gram overlap. Prepend task prefixes.
  - **Assigned Loss:** **`CachedGISTEmbedLoss`** (`guide=gte-modernbert-base`, `margin_strategy="relative"`, `margin=0.05`, `contrast_positives=False`).
  - **Why this loss:** Many personal-finance StackExchange threads ask near-duplicate questions (taxes, IRAs, index funds). Using `gte-modernbert-base` as a guide prevents punishing valid related finance answers inside the same batch.

- **7. `virattt/financial-qa-10K`**
  - **Config / Split:** `default` / `train` (7.0K available, 1.6 MB parquet).
  - **Target sample:** All 7,000 rows.
  - **Raw columns:** `question`, `answer`, `context`, `ticker`, `filing`.
  - **Transform:** Use `question` as `anchor` and **`context`** (not `answer`) as `positive` for asymmetric question-to-SEC-passage retrieval. Drop `answer`, `ticker`, `filing`. Prepend task prefixes.
  - **Assigned Loss:** `CachedMultipleNegativesRankingLoss` (**`cmnrl_4dir`**).
  - **Why this loss:** Small, clean pair set tied to distinct company 10-K passages; four-direction InfoNCE maximizes signal per row.

- **8. `hotchpotch/bekko-embedding-v1-hard-negatives` (`codesearch`)**
  - **Config / Split:** `codesearch` / `train` (20.0K available, 185.4 MB parquet).
  - **Target sample:** All 20,000 rows.
  - **Raw columns:** `query`, `pos`, `neg_1` through `neg_15`.
  - **Transform:** Rename `query` to `anchor`, `pos` to `positive`. Sample 1 to 3 negatives from `neg_8` through `neg_15`. Prepend task prefixes.
  - **Assigned Loss:** **`CachedGISTEmbedLoss`** (`guide=gte-modernbert-base`, `margin_strategy="relative"`, `margin=0.05`, `contrast_positives=False`).
  - **Why this loss:** Code and technical doc snippets frequently overlap across functions; guide filtering protects against accidental false negatives while keeping the hard mined signal.

### Group D: Scientific & Biomedical (230,000 rows)

- **9. `sentence-transformers/specter`**
  - **Config / Split:** `triplet` / `train` (684.1K available, 62.2 MB parquet).
  - **Target sample:** 100,000 rows.
  - **Raw columns:** `anchor`, `positive`, `negative`.
  - **Transform:** Already in `anchor`, `positive`, `negative` format. Prepend task prefixes.
  - **Assigned Loss:** `CachedMultipleNegativesRankingLoss` (**`cmnrl_4dir`**).
  - **Why this loss:** Citation triplets are already cleanly structured with explicit hard negatives; four-direction InfoNCE gives strong scientific domain geometry (`scidocs`).

- **10. `tomaarsen/miriad-4.4M-split` (`question-answer`)**
  - **Config / Split:** `question-answer` / `train` (4.47M available; stream 1 shard).
  - **Target sample:** 90,000 rows.
  - **Raw columns:** `question`, `answer`.
  - **Transform:** Stream 90K rows. Rename `question` to `anchor`, `answer` to `positive`. Prepend task prefixes.
  - **Assigned Loss:** **`CachedGISTEmbedLoss`** (`guide=gte-modernbert-base`, `margin_strategy="relative"`, `margin=0.05`, `contrast_positives=False`).
  - **Why this loss:** Large medical QA corpora often contain multiple valid answers to overlapping clinical topics; guide filtering protects against false negatives in-batch.

- **11. `hotchpotch/bekko-embedding-v1-hard-negatives` (`pubmed` and `arxiv`)**
  - **Config / Split:** `pubmed` / `train` (20K, 268.8 MB) and `arxiv` / `train` (20K, 223.4 MB).
  - **Target sample:** 40,000 rows total (20K `pubmed` + 20K `arxiv`).
  - **Raw columns:** `query`, `pos`, `neg_1` through `neg_15`.
  - **Transform:** Rename `query` to `anchor`, `pos` to `positive`. Sample 1 to 3 negatives from `neg_8` through `neg_15`. Prepend task prefixes.
  - **Assigned Loss:** **`CachedGISTEmbedLoss`** (`guide=gte-modernbert-base`, `margin_strategy="relative"`, `margin=0.05`, `contrast_positives=False`).
  - **Why this loss:** Specialist PubMed and arXiv queries have many topically close abstracts; guide filtering prevents penalizing valid near-positives.

### Group E: Long-Context Asymmetric Retrieval, 500–2,048 Tokens (100,000 rows)

- **12. `tomaarsen/miriad-4.4M-split` (`default`)**
  - **Config / Split:** `default` / `train` (4.47M available; stream 1–2 shards; avg 941 tokens/passage).
  - **Target sample:** 75,000 rows.
  - **Raw columns:** `question`, `passage_text`.
  - **Transform:** Stream 75K rows. Rename `question` to `anchor`, `passage_text` to `positive`. Prepend task prefixes.
  - **Assigned Loss:** **`CachedGISTEmbedLoss`** (smaller `mini_batch_size=8` or `16` for 1,000–2,048 token passages, `contrast_positives=False`).
  - **Why this loss:** Long biomedical passages frequently share diseases/treatments; guide filtering keeps in-batch negatives clean while exercising the 2,048-token RoPE window.

- **13. `sentence-transformers/mldr`**
  - **Config / Split:** `en-triplet` / `train` (10.0K available, 210.6 MB parquet).
  - **Target sample:** All 10,000 rows.
  - **Raw columns:** `anchor`, `positive`, `negative`.
  - **Transform:** Already in `anchor`, `positive`, `negative` format. Prepend task prefixes.
  - **Assigned Loss:** `CachedMultipleNegativesRankingLoss` (**`cmnrl_4dir`**, smaller `mini_batch_size=8` or `16`).
  - **Why this loss:** Clean curated long-document triplets from BGE-M3.

- **14. `nvidia/Retrieval-Synthetic-NVDocs-v1`**
  - **Config / Split:** `default` / `train` (15.1K source documents, 494.7 MB parquet).
  - **Target sample:** ~15,000 extracted QA pairs (filtered to high `qa_evaluations` scores).
  - **Raw columns used:** `deduplicated_qa_pairs`, `qa_evaluations`, `chunks` (or `text`).
  - **Transform:**
    - Filter `deduplicated_qa_pairs` via `qa_evaluations["evaluations"]` keeping high `overall.score` and `context_support.score`.
    - Set `anchor` to `pair["question"]`.
    - **Chunk-level mode (recommended):** Match `pair["segment_ids"]` to `row["chunks"][*]["chunk_id"]` and join as `positive`. Pick one unreferenced chunk from the **same document** as `negative` (free, ultra-hard in-document distractor).
    - **Full-document mode (alternative):** Pair `question` with `row["text"]` (truncated to 2,048 tokens).
    - Prepend task prefixes.
  - **Assigned Loss:**
    - Chunk-level with unreferenced chunk negative: `CachedMultipleNegativesRankingLoss` (**`cmnrl_hard`**: `directions=("query_to_doc",)`, `hardness_mode="hard_negatives"`, `hardness_strength=5.0`).
    - Full-document pair mode: `CachedMultipleNegativesRankingLoss` (**`cmnrl_4dir`**).
  - **License note:** CC-BY-4.0, with upstream Llama 3.1/3.3 synthetic output caveats if redistributing fine-tuned models commercially.

### Group F: Target Domain — Philosophy (68,000 rows)

- **15. `johnnyboycurtis/Philosophical-Triplets-Retrieval`**
  - **Config / Split:** `train` split (68.0K rows; keep `validation` 2.0K and `test` 3.2K held out).
  - **Target sample:** All 68,000 rows.
  - **Raw columns:** `query`, `positive`, `negative`, `text_chunk`.
  - **Transform:** Rename `query` to `anchor`, drop `text_chunk`. Prepend task prefixes.
  - **Assigned Loss:** **`CachedGISTEmbedLoss`** (`guide=gte-modernbert-base`, `margin_strategy="relative"`, `margin=0.05`, `contrast_positives=False`).
  - **Why this loss:** Because every batch contains only philosophy questions and passages, multiple rows in a batch can share the same philosopher, essay, or overlapping concept. Using `gte-modernbert-base` as a guide protects against false negatives without forcing related philosophy topics apart.

### Group G: Post-Cutoff World Events (6,356 flattened Q-A pairs from 1,167 articles)

- **16. `johnnyboycurtis/2026-World-Events`**
  - **Config / Split:** `default` / `train` (1,167 rows, 16.5 MB CSV).
  - **Raw columns used:** `event`, `web_search_queries` (JSON-encoded list string), `answer_text`.
  - **Transform:** Parse `web_search_queries` with `json.loads`, flatten both `event` and each search query into separate `(anchor, positive)` pairs against `answer_text`, deduplicate identical queries per row, and prepend task prefixes.
  - **Assigned Loss:** **`CachedGISTEmbedLoss`** (`guide=gte-modernbert-base`, `margin_strategy="relative"`, `margin=0.05`, `contrast_positives=False`, `mini_batch_size=16`).
  - **Why this loss:** Multiple queries share the same `answer_text`, and separate events often cover the same country or election cycle. Paired with `BatchSamplers.NO_DUPLICATES`, guide filtering protects against false negatives between closely related 2026 news summaries.

---

## 4. Recommended Stage 5 Training Defaults (Single A100)

- **Starting checkpoint:** Stage 4B output (`ModernBERT-small-distilled-v2/final`).
- **Guide model (for `CachedGISTEmbedLoss`):** Frozen `Alibaba-NLP/gte-modernbert-base` loaded in `bfloat16` with `sdpa`.
- **Max sequence length:** `2048` (matching Stages 2, 3, and 4).
- **Epochs:** `1` (prevents memorizing specific query-negative pairs).
- **Learning rate:** `2e-5` to `5e-5`, cosine decay, `warmup_steps=0.1` (10% warmup), `weight_decay=0.01`, `adam_beta2=0.98`.
- **Precision & memory:** `float32` student master weights with `bf16=True` and `gradient_checkpointing=True` (`use_reentrant=False`).
- **Batching:** `BatchSamplers.NO_DUPLICATES`, `group_by_length=True`, effective batch size `128` (with `mini_batch_size=32` for short/medium datasets and `8`–`16` for Group E long-context datasets).
- **Evaluation:** Track held-out `Philosophical-Triplets-Retrieval` `validation` during training, then run `beir` on your laptop Tier 1 Core Four (`fiqa`, `scifact`, `nfcorpus`, `arguana`) + optional Tier 2 (`scidocs`, `trec-covid`, `webis-touche2020`) using `"search_query: "` and `"search_document: "` prefixes.

---

## 5. Summary of Total Mix

- **Group A (Web Search):** 350,000 rows (~33%) — `cmnrl_hard`
- **Group B (Multi-Hop & Wiki QA):** 239,800 rows (~23%) — `cmnrl_hard` (NQ) + `cmnrl_4dir` (HotpotQA, TriviaQA)
- **Group C (Finance & Tech):** 75,000 rows (~7%) — `CachedGISTEmbedLoss` (StackExchange Money, CodeSearch) + `cmnrl_4dir` (Financial QA 10K)
- **Group D (Scientific & Biomedical):** 230,000 rows (~22%) — `cmnrl_4dir` (SPECTER) + `CachedGISTEmbedLoss` (MIRIAD QA, PubMed, arXiv)
- **Group E (Long-Context Asymmetric):** 100,000 rows (~9%) — `CachedGISTEmbedLoss` (MIRIAD default) + `cmnrl_4dir` (MLDR) + `cmnrl_hard` / `cmnrl_4dir` (NVDocs-v1)
- **Group F (Philosophy):** 68,000 rows (~6%) — `CachedGISTEmbedLoss`
- **Group G (2026 World Events):** 6,356 pairs from 1,167 articles (`event` + `web_search_queries`) (<1%) — `CachedGISTEmbedLoss`
- **Dropped:** `yahoo-answers` (too noisy), `FinGPT/fingpt-fiqa_qa` (high `BeIR/fiqa` test leakage risk).
- **Grand Total:** **~1,069,156 rows** (14 distinct Hugging Face repos, 17 training splits + `philosophy_val`).
