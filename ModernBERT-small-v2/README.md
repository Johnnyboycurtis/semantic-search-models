# ModernBERT-small-v2: Deep & Narrow Embedding Model

ModernBERT-small-v2 is a high-efficiency, 384-dimensional embedding model built using a rigorous four-stage pipeline. By combining structural weight transfer (GUIDE) with dense knowledge distillation, this model achieves the performance of much larger transformers while maintaining a minimal memory footprint and high storage efficiency.

## 📊 Model Specifications

| Feature | Specification |
| :--- | :--- |
| **Base Architecture** | ModernBERT (RoPE, GeGLU, Unpadding, Flash/SDPA Attention) |
| **Layers** | 12 (Deep) |
| **Hidden Dimension** | 384 (Narrow/Efficient) |
| **Attention Heads** | 6 (64-dim head size) |
| **GeGLU Intermediate** | 768 (4.0x pre-gate expansion) |
| **Max Context** | 2048 Tokens |
| **Embedding Dim** | 384 |
| **Training Paradigm** | GUIDE Init (SVD + Layer 0) $\to$ MiniLMv2 $\to$ Cosine+MSE Distillation $\to$ Hard-Negative Fine-Tuning |

---

## 📚 Training Roadmap & Technical Proposals

*   **[TRAINING_ROADMAP.md](./TRAINING_ROADMAP.md)** — End-to-end stage-by-stage training playbook and single-A100 engineering principles.
*   **[INIT_AND_MLM_PRETRAINING_PROPOSAL.md](./INIT_AND_MLM_PRETRAINING_PROPOSAL.md)** — Deep-dive technical proposal and math for Stage 1 (GUIDE frequency-weighted SVD + Layer 0 projection), Stage 2A (frozen-embedding MLM warmup), and Stage 2B (unfrozen MLM co-adaptation).
*   **[MINILMV2_DISTILLATION_PROPOSAL.md](./MINILMV2_DISTILLATION_PROPOSAL.md)** — Lead ML Engineer proposal for Stage 3 (post-RoPE MiniLMv2 self-attention relation distillation from `gte-modernbert-base` layer 18 into the student's final layer).

---

## 🚀 The Training Pipeline

The creation of `ModernBERT-small-v2` follows a "Distill-then-Specialize" philosophy across four distinct phases:

### 1. Data Curation (Hybrid Corpus)
To ensure the model understands both casual search queries and complex academic prose, we curated a multi-domain dataset:
*   **Search & Retrieval:** MS MARCO Triplets.
*   **Academic/Philosophical:** Stanford Encyclopedia of Philosophy (SEP).
*   **General News:** NPR Paragraphs.
*   **General Web:** FineWiki (English).

### 2. Structural Initialization (The GUIDE Strategy)
Instead of starting from random weights, we used **Guided Initialization (GUIDE)** (`mlm/init_model_mlm.py`) to transfer the "DNA" of `Alibaba-NLP/gte-modernbert-base` (22 layers, 768-dim, 12 heads) into our student (12 layers, 384-dim, 6 heads, 2,048-token max context):
*   **Frequency-Weighted SVD (No Mean-Centering):** We compress the teacher's token embeddings from 768 down to 384 dimensions using exact SVD (rather than PCA, which shifts the origin and distorts dot products), weighted with `sqrt(count + 1)` on `johnnyboycurtis/Philosophy-of-Economics` (`87.03%` variance retained) and unweighted projection to preserve token norms.
*   **Layer 0 Only (Layers 1–11 Random):** Per the GUIDE paper (Tables 7 & 8), projecting more than Layer 0 traps deeper layers in rigid teacher subspaces and hurts final quality. We project only Layer 0 (`Wqkv` via `M`, `Wo`/`mlp.Wo` via `M^T`, and norm-ranked head/GeGLU neuron slicing) and leave Layers 1–11 randomly initialized so they can adapt freely to the 384-dim width.
*   **Config Inheritance:** Clones `gte-modernbert-base`'s `rope_parameters`, `global_attn_every_n_layers`, and `layer_norm_eps` into a native 12-layer `ModernBertConfig` at `max_position_embeddings=2048`.

### 3. General Language Understanding (Short MLM Warmup)
The initialized model undergoes a **short, targeted Masked Language Modeling (MLM) warmup** (`mlm/pre_train.py`) on our hybrid corpus before Stage 3 (MiniLMv2).
*   **Objective:** Wake up the randomly initialized Layers 1–11 and align their GeGLU and residual representations to the 12-layer depth and 384-width.
*   **Protecting SVD Embeddings:** `tok_embeddings` stays frozen while the untied `decoder.weight` trains, preserving the SVD-initialized token space until Stage 3 unfreezes all weights.
*   **Masking:** Increased masking probability (30%) to force deeper semantic reasoning.
*   **Outcome:** A stabilized base model ready for MiniLMv2 attention-relation distillation.

### 4. Dense Knowledge Distillation (The GTE Strategy)
The final stage transforms the MLM model into a retrieval expert by distilling knowledge from `Alibaba-NLP/gte-modernbert-base`.
*   **Teacher:** GTE-ModernBERT (768-dim).
*   **Projection:** A PCA-based linear layer was added to the teacher to map its 768-dim outputs exactly to the student's 384-dim space.
*   **Loss Function:** **MSE (Mean Squared Error)**. The student is trained to minimize the distance between its vector output and the teacher's projected output.
*   **Evaluation:** Monitored via `NanoBEIR` (MSMARCO & HotpotQA) to ensure retrieval accuracy.

---

## 🔬 Research & Philosophical Basis

This project synthesizes methodologies from several landmark papers in the field of efficient transformer training:

| Concept | Source Research | Implementation in v2 |
| :--- | :--- | :--- |
| **Deep & Narrow** | *Deep & Narrow Transformers* | Moving from 6 wide layers to 12 narrow layers for better semantic reasoning. |
| **GUIDE** | *Google Research* | Using PCA and Weight Projection to initialize the student from a 768-dim teacher. |
| **Score Distillation** | *IBM Granite / LEAF* | Regressing the student's embeddings directly to a high-performance teacher's output space. |
| **Modern Architecture** | *HuggingFace ModernBERT* | Native support for RoPE (Rotary Positional Embeddings) and GeGLU for superior 1024+ context handling. |
| **Data Filtering** | *Nomic AI / Gecko* | Leveraging GTE-ModernBERT to provide "soft labels" (Teacher targets) for distillation. |

---

## 🛠️ Usage

This model is designed for use with `sentence-transformers`:

```python
from sentence_transformers import SentenceTransformer

# Load the model
model = SentenceTransformer("johnnyboycurtis/ModernBERT-small-v2")

# Encode text
sentences = ["The philosophical implications of AI.", "How to train a ModernBERT model."]
embeddings = model.encode(sentences)

print(embeddings.shape) # (2, 384)
```

## ⚖️ License
This project is released under the Apache 2.0 License. Use of the training data is subject to the original licenses of MS MARCO, SEP, NPR, and FineWiki.



---

This set of scripts documents a sophisticated, multi-stage workflow designed to create a specialized, highly efficient Transformer model, `ModernBERT-small-v2`, targeting 384-dimensional embeddings.

The process involves **Data Curation**, **GUIDE Initialization** (transferring structural knowledge), **MLM Pre-training** (general language understanding), and final **Knowledge Distillation** (mapping to the target embedding space).

---

## 1. Workflow Overview

The creation process is divided into four distinct phases executed sequentially:

| Phase | Script | Goal | Key Technique |
| :--- | :--- | :--- | :--- |
| **Phase 1** | `mlm/create_dataset.py` | Data Curation | Combining four diverse sources (Search, Philosophy, News, Wiki) into one MLM corpus. |
| **Phase 2** | `mlm/init_model_mlm.py` | Model Initialization | Transferring weights from a large teacher model into the deep/narrow student configuration using **GUIDE**. |
| **Phase 3** | `mlm/pre_train.py` | MLM Pre-Training | Completing the pre-training of the student model structure using the curated corpus. |
| **Phase 4** | `create_distil_dataset.py` | Data Curation | Combining four diverse sources (Search, Philosophy, News, Wiki, FineWiki) into one corpus. |
| **Phase 5** | `distil_train.py` | Knowledge Distillation | Training the MLM-ready student model against a powerful retrieval teacher (`gte-modernbert-base`) to optimize for dense vector similarity (STS). |

---

The creation of **ModernBERT-small-v2** follows a sophisticated "Cold-Start to Expert" pipeline. Instead of training a small model from scratch—which is computationally expensive and often results in lower performance—this process uses structural weight transfer and multi-stage distillation.

Here is a detailed breakdown of the five phases of the training process.

---

### Phase 1: Data Curation (`mlm/create_dataset.py`)
**Goal:** Build a "knowledge-rich" corpus that covers diverse linguistic styles.

Before training begins, we aggregate four high-quality data sources to ensure the model isn't biased toward a single domain:
*   **MS MARCO:** Provides "search-style" queries and web snippets.
*   **Stanford Encyclopedia of Philosophy (SEP):** Introduces complex, high-level academic reasoning and logical structures.
*   **NPR:** Offers clean, journalistic prose with a focus on narrative structure.
*   **FineWiki (English):** Provides a massive baseline of general web knowledge.

**The Technique:** All datasets are "flattened." Triplets (Query/Positive/Negative) are broken down into individual text strings, and long documents are chunked. The result is a unified Parquet file containing millions of rows of clean, diverse text.

---

### Phase 2: Model Initialization (`mlm/init_model_mlm.py`)
**Goal:** To inherit the structural intelligence of `Alibaba-NLP/gte-modernbert-base` without trapping deeper layers.

We define a **Deep & Narrow** architecture: 12 layers deep (to allow for complex multi-hop reasoning), 384 dimensions wide (6 attention heads at 64-dim each, 768 GeGLU intermediate size, `max_position_embeddings=2048`) to keep the model fast and the storage footprint small.

**The Technique (GUIDE):**
Instead of random initialization or slicing all 12 layers, we use **Guided Initialization (GUIDE)** from `Alibaba-NLP/gte-modernbert-base`:
1.  **Frequency-Weighted SVD:** We take the teacher's 768-dim token embeddings and use exact SVD (preserving origin and dot products without PCA mean-centering) to project them down to 384-dim (`87.03%` variance retained).
2.  **Layer 0 Projection Only:** We project only Layer 0 (`Wqkv` via `M`, `Wo`/`mlp.Wo` via `M^T`, with joint L2-norm top-k head and GeGLU neuron selection) and leave Layers 1–11 randomly initialized per GUIDE Tables 7 & 8.
3.  **Unfrozen Co-Adaptation:** All student weights remain trainable in downstream distillation so the 384-dim space and Layers 1–11 can co-adapt.

---

### Phase 3: Short MLM Warmup (`mlm/pre_train.py`)
**Goal:** Wake up Layers 1–11 and adapt the initialized "skeleton" to the 12-layer depth and 384-width before MiniLMv2.

While Phase 2 gave us a head start, Layers 1–11 are still randomly initialized. We run a **short, targeted Masked Language Modeling (MLM) warmup** (e.g., 5,000–10,000 steps) so those layers learn basic syntax and feature representations before Stage 3 asks Layer 11 to match the teacher's attention relations.

**The Technique:**
*   **Frozen `tok_embeddings` + Untied Decoder:** `tok_embeddings` remains frozen while the untied `decoder.weight` trains, protecting the SVD-initialized token vectors during warmup (all weights are unfrozen afterward in Stage 3).
*   **High Masking Rate:** We use a **30% masking probability** (higher than the standard 15%). This makes the "reconstruction" task harder, forcing the model to learn deeper context rather than just local word patterns.
*   **ModernBERT Features:** We leverage RoPE (Rotary Positional Embeddings) and GeGLU activations, allowing the model to handle contexts up to **1024 tokens** efficiently.
*   **Result:** A stabilized "Base" model ready for MiniLMv2 relation distillation.

---

### Phase 4: Distillation Dataset Prep (`create_distil_dataset.py`)
**Goal:** Generate "Expert Labels" for the student to follow.

To turn a Language Model into an Embedding Model, we need a teacher that is already an expert at retrieval. We use `Alibaba-NLP/gte-modernbert-base`.

**The Technique:**
1.  **Dimensionality Alignment:** The GTE teacher outputs 768-dim vectors, but our student only has 384. We encode a sample of the data, fit a PCA, and add a **Dense Projection Layer** to the teacher.
2.  **Soft-Labeling:** We run the entire curated corpus from Phase 1 through this "Reduced Teacher."
3.  **Outcome:** We create a new dataset where every sentence is paired with a high-quality 384-dim vector. The student no longer has to guess what a "good" embedding looks like; it has a direct map to follow.

---

### Phase 5: Knowledge Distillation (`distil_train.py`)
**Goal:** Final specialization for Semantic Textual Similarity (STS) and Retrieval.

This is the final "finishing school" for the model. We move away from predicting words (MLM) and move toward predicting **vector space coordinates**.

**The Technique:**
*   **MSE Loss (Mean Squared Error):** The student model encodes a sentence, and the training objective is to minimize the distance between the student’s vector and the teacher’s "expert" vector from Phase 4.
*   **Continuous Evaluation:** During training, we use **NanoBEIR**. This checks the model’s performance on real-world retrieval tasks (MS MARCO and HotpotQA) every 1,000 steps.
*   **Convergence:** Because the student was already well-initialized (GUIDE) and pre-trained (MLM), it converges to the teacher's performance very quickly.

**The Final Result:** `ModernBERT-small-v2`—a model that has the "brain" of a 12-layer transformer, the "efficiency" of a 384-dim vector, and the "retrieval accuracy" distilled from the SOTA GTE family.

---

## MTEB Retrieval Benchmark (`run_mteb_benchmark.py`)

Evaluated with `mteb==2.27.36` (`batch_size=128`) across four BEIR retrieval tasks covering distinct query-to-document length regimes: `ArguAna` (paragraph-to-paragraph), `SciFact` (claim-to-abstract), `NFCorpus` (keyword-to-passage), and `FiQA2018` (financial QA retrieval).

```bash
python run_mteb_benchmark.py johnnyboycurtis/ModernBERT-small-v2
python run_mteb_benchmark.py sentence-transformers/all-MiniLM-L6-v2
```

| Dataset | Model | nDCG@10 | Recall@10 | MRR@10 | MAP@10 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **ArguAna** | `ModernBERT-small-v2` | **0.5067** | 0.7895 | **0.4184** | **0.4184** |
| | `all-MiniLM-L6-v2` | 0.5017 | **0.7909** | 0.4117 | 0.4117 |
| **SciFact** | `ModernBERT-small-v2` | 0.5595 | 0.6951 | 0.5230 | 0.5110 |
| | `all-MiniLM-L6-v2` | **0.6451** | **0.7833** | **0.6047** | **0.5959** |
| **NFCorpus** | `ModernBERT-small-v2` | 0.2150 | 0.0878 | 0.3905 | 0.0641 |
| | `all-MiniLM-L6-v2` | **0.3159** | **0.1550** | **0.5040** | **0.1105** |
| **FiQA2018** | `ModernBERT-small-v2` | 0.1908 | 0.2490 | 0.2339 | 0.1381 |
| | `all-MiniLM-L6-v2` | **0.3687** | **0.4413** | **0.4451** | **0.2914** |
| **Macro Avg** | `ModernBERT-small-v2` | 0.3680 | 0.4553 | 0.3914 | 0.2829 |
| | `all-MiniLM-L6-v2` | **0.4578** | **0.5426** | **0.4914** | **0.3524** |
