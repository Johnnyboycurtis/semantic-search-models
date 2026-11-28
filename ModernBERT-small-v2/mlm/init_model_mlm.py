import copy
import os
import shutil

import numpy as np
import torch
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from transformers import (
    AutoModel,
    AutoTokenizer,
    ModernBertConfig,
    ModernBertForMaskedLM,
    ModernBertModel,
)

# ==========================================
# PART 1: Configuration
# ==========================================

TEACHER_ID = "Alibaba-NLP/gte-modernbert-base"
DEFAULT_DATASET_ID = "johnnyboycurtis/Philosophy-of-Economics"
NPR_DATASET_ID = "sentence-transformers/npr"
NPR_SAMPLE_SIZE = 100000
NPR_SAMPLE_SEED = 12345
OUTPUT_PATH = "./models/base-model"
STUDENT_MAX_LENGTH = 2048  # Realistic 1k-2k token target for the small model

# Per the GUIDE paper (Tables 7 & 8), initialize only Layer 0 from the teacher
# and leave Layers 1-11 randomly initialized so deeper layers can freely adapt
# to the 384-dim width.


def build_student_config(teacher_config: ModernBertConfig) -> ModernBertConfig:
    """Build a 12-layer, 384-dim student config inheriting RoPE/attention settings."""
    return ModernBertConfig(
        hidden_size=384,
        num_hidden_layers=12,
        num_attention_heads=6,
        intermediate_size=768,  # 4.0x GeGLU expansion (384 * 4 / 2)
        hidden_activation=teacher_config.hidden_activation,
        max_position_embeddings=STUDENT_MAX_LENGTH,
        vocab_size=teacher_config.vocab_size,
        pad_token_id=teacher_config.pad_token_id,
        global_attn_every_n_layers=teacher_config.global_attn_every_n_layers,
        local_attention=teacher_config.local_attention,
        rope_parameters=copy.deepcopy(teacher_config.rope_parameters),
        layer_norm_eps=teacher_config.layer_norm_eps,
    )


def _copy_weight(param: torch.nn.Parameter, array: np.ndarray) -> None:
    """Copy a NumPy weight array into a PyTorch Parameter in-place with matching dtype."""
    with torch.no_grad():
        param.copy_(torch.from_numpy(array).to(device=param.device, dtype=param.dtype))


# ==========================================
# PART 2: GUIDE Initialization
# ==========================================


def project_layer(
    t_layer: torch.nn.Module,
    s_layer: torch.nn.Module,
    M: np.ndarray,
    t_num_heads: int,
    s_num_heads: int,
) -> None:
    """Project a single teacher ModernBERT layer into a student layer using basis M."""
    t_hidden, s_hidden = M.shape
    head_dim = s_hidden // s_num_heads
    assert (
        t_hidden // t_num_heads == head_dim
    ), f"Head dim mismatch: teacher {t_hidden // t_num_heads} vs student {head_dim}"

    # ---------------------------------------------------------
    # 1. Attention Inputs (Wqkv) & Output (Wo)
    # Teacher: Wqkv [2304, 768], Wo [768, 768]
    # Student: Wqkv [1152, 384], Wo [384, 384]
    # ---------------------------------------------------------
    t_wqkv = t_layer.attn.Wqkv.weight.detach().numpy()
    t_wo = t_layer.attn.Wo.weight.detach().numpy()

    assert t_wqkv.shape == (
        3 * t_hidden,
        t_hidden,
    ), f"Unexpected Wqkv shape: {t_wqkv.shape}"
    assert t_wo.shape == (t_hidden, t_hidden), f"Unexpected Wo shape: {t_wo.shape}"

    # Project input space of Wqkv (768 -> 384) and output space of Wo (768 -> 384)
    t_wqkv_proj = np.dot(t_wqkv, M)  # [3 * t_hidden, s_hidden]
    t_wo_proj = np.dot(M.T, t_wo)  # [s_hidden, t_hidden]

    # Split Q, K, V blocks and reshape into per-head slices: [t_num_heads, head_dim, s_hidden]
    t_q, t_k, t_v = np.split(t_wqkv_proj, 3, axis=0)
    assert t_q.shape == (t_hidden, s_hidden)

    t_q_heads = t_q.reshape(t_num_heads, head_dim, s_hidden)
    t_k_heads = t_k.reshape(t_num_heads, head_dim, s_hidden)
    t_v_heads = t_v.reshape(t_num_heads, head_dim, s_hidden)
    t_wo_heads = t_wo_proj.reshape(s_hidden, t_num_heads, head_dim)

    # Rank teacher heads by joint L2 norm (Q/K/V + Wo) and keep top-k in original order
    head_scores = np.sqrt(
        np.sum(t_q_heads**2, axis=(1, 2))
        + np.sum(t_k_heads**2, axis=(1, 2))
        + np.sum(t_v_heads**2, axis=(1, 2))
        + np.sum(t_wo_heads**2, axis=(0, 2))
    )
    top_heads = np.sort(np.argsort(head_scores)[-s_num_heads:])

    s_q = t_q_heads[top_heads].reshape(s_num_heads * head_dim, s_hidden)
    s_k = t_k_heads[top_heads].reshape(s_num_heads * head_dim, s_hidden)
    s_v = t_v_heads[top_heads].reshape(s_num_heads * head_dim, s_hidden)

    s_wqkv_final = np.concatenate([s_q, s_k, s_v], axis=0)  # [1152, 384]
    s_wo_final = t_wo_heads[:, top_heads, :].reshape(
        s_hidden, s_num_heads * head_dim
    )  # [384, 384]

    assert s_wqkv_final.shape == tuple(s_layer.attn.Wqkv.weight.shape)
    assert s_wo_final.shape == tuple(s_layer.attn.Wo.weight.shape)

    _copy_weight(s_layer.attn.Wqkv.weight, s_wqkv_final)
    _copy_weight(s_layer.attn.Wo.weight, s_wo_final)

    # ---------------------------------------------------------
    # 2. MLP Input (Wi) & Output (Wo) - GeGLU Handling
    # Teacher: Wi [2304, 768] (1152 Gate + 1152 Value), Wo [768, 1152]
    # Student: Wi [1536, 384] (768 Gate + 768 Value),   Wo [384, 768]
    # ---------------------------------------------------------
    t_wi = t_layer.mlp.Wi.weight.detach().numpy()
    t_mlp_wo = t_layer.mlp.Wo.weight.detach().numpy()

    t_inter = t_mlp_wo.shape[1]
    s_inter = s_layer.mlp.Wo.weight.shape[1]

    assert t_wi.shape == (2 * t_inter, t_hidden), f"Unexpected Wi shape: {t_wi.shape}"
    assert t_mlp_wo.shape == (
        t_hidden,
        t_inter,
    ), f"Unexpected MLP Wo shape: {t_mlp_wo.shape}"

    # Project input space of Wi (768 -> 384) and output space of MLP Wo (768 -> 384)
    t_wi_proj = np.dot(t_wi, M)  # [2 * t_inter, s_hidden]
    t_mlp_wo_proj = np.dot(M.T, t_mlp_wo)  # [s_hidden, t_inter]

    # Split Gate/Value blocks to keep paired GeGLU neurons aligned
    t_wi_gate, t_wi_val = np.split(t_wi_proj, 2, axis=0)
    assert t_wi_gate.shape == (t_inter, s_hidden)
    assert t_wi_val.shape == (t_inter, s_hidden)

    # Rank GeGLU neurons by joint L2 norm (Wi gate/value + Wo column) and keep top-k in order
    neuron_scores = np.sqrt(
        np.sum(t_wi_gate**2, axis=1)
        + np.sum(t_wi_val**2, axis=1)
        + np.sum(t_mlp_wo_proj**2, axis=0)
    )
    top_neurons = np.sort(np.argsort(neuron_scores)[-s_inter:])

    s_wi_gate = t_wi_gate[top_neurons, :]
    s_wi_val = t_wi_val[top_neurons, :]
    s_wi_final = np.concatenate([s_wi_gate, s_wi_val], axis=0)  # [1536, 384]
    s_mlp_wo_final = t_mlp_wo_proj[:, top_neurons]  # [384, 768]

    assert s_wi_final.shape == tuple(s_layer.mlp.Wi.weight.shape)
    assert s_mlp_wo_final.shape == tuple(s_layer.mlp.Wo.weight.shape)

    _copy_weight(s_layer.mlp.Wi.weight, s_wi_final)
    _copy_weight(s_layer.mlp.Wo.weight, s_mlp_wo_final)


def initialize_with_guide(DATASET_FILE_PATH: str | None = None) -> ModernBertModel:
    print(f"Loading Teacher ({TEACHER_ID}) for GUIDE initialization...")
    teacher = AutoModel.from_pretrained(
        TEACHER_ID, trust_remote_code=True, torch_dtype=torch.float32
    )

    student_config = build_student_config(teacher.config)

    print("Initializing Blank Student...")
    student = ModernBertModel(student_config).to(dtype=torch.float32)

    # --- Step A: Compress Embeddings via Frequency-Weighted Exact SVD ---
    print("GUIDE Step A: Compressing Embeddings (768 -> 384) via Frequency-Weighted SVD...")

    # 1. Load corpus sample (local parquet if provided, otherwise default HF dataset)
    tokenizer = AutoTokenizer.from_pretrained(TEACHER_ID)
    if DATASET_FILE_PATH:
        sample_ds = load_dataset(
            "parquet",
            data_files={"train": DATASET_FILE_PATH},
            split="train[:50000]",
        )
    else:
        print(f"Loading default dataset: {DEFAULT_DATASET_ID}")
        sample_ds = load_dataset(DEFAULT_DATASET_ID, split="train")
        if len(sample_ds) > 50000:
            sample_ds = sample_ds.select(range(50000))

    if "gemma4_text" in sample_ds.column_names:
        texts = [
            f"{t or ''}\n{g or ''}".strip()
            for t, g in zip(sample_ds["text"], sample_ds["gemma4_text"])
        ]
    else:
        texts = [t or "" for t in sample_ds["text"]]

    print(f"Loading NPR sample ({NPR_SAMPLE_SIZE} rows, seed={NPR_SAMPLE_SEED}): {NPR_DATASET_ID}")
    npr_ds = load_dataset(NPR_DATASET_ID, split="train").shuffle(seed=NPR_SAMPLE_SEED)
    npr_ds = npr_ds.select(range(min(NPR_SAMPLE_SIZE, len(npr_ds))))
    texts.extend(
        f"{title or ''} \n\n {body or ''}".strip()
        for title, body in zip(npr_ds["title"], npr_ds["body"])
    )

    counts = np.zeros(teacher.config.vocab_size, dtype=np.float64)
    for i in range(0, len(texts), 1000):
        batch_ids = tokenizer(
            texts[i : i + 1000], truncation=True, max_length=STUDENT_MAX_LENGTH
        )["input_ids"]
        flat_ids = np.fromiter((tid for seq in batch_ids for tid in seq), dtype=np.int64)
        counts += np.bincount(flat_ids, minlength=teacher.config.vocab_size)

    # Smooth with sqrt(count + 1); zero out [PAD] so padding doesn't steer the basis
    weights = np.sqrt(counts + 1.0)
    weights[teacher.config.pad_token_id] = 0.0

    # 2. Exact SVD on frequency-weighted embeddings (deterministic)
    E_T = teacher.embeddings.tok_embeddings.weight.detach().cpu().numpy()
    E_weighted = E_T * weights[:, None]

    _, S, Vt = np.linalg.svd(E_weighted, full_matrices=False)
    M = Vt[: student_config.hidden_size].T  # Orthonormal [768, 384] basis

    retained = (S[: student_config.hidden_size] ** 2).sum() / (S**2).sum()
    print(f"Frequency-Weighted SVD retained variance: {retained:.2%}")

    # 3. Project the UNWEIGHTED embeddings into basis M so token norms stay intact
    E_S = E_T @ M
    _copy_weight(student.embeddings.tok_embeddings.weight, E_S)

    # Safeguard: ensure [PAD] token embedding remains strictly zero.
    with torch.no_grad():
        student.embeddings.tok_embeddings.weight[teacher.config.pad_token_id].zero_()
    print("Embeddings initialized via frequency-weighted SVD projection.")

    # --- Step B: Project Layer 0 Only (Layers 1-11 stay randomly initialized) ---
    print("GUIDE Step B: Projecting Layer 0 only (leaving Layers 1-11 random)...")
    project_layer(
        teacher.layers[0],
        student.layers[0],
        M,
        t_num_heads=teacher.config.num_attention_heads,
        s_num_heads=student_config.num_attention_heads,
    )

    print("Layer 0 initialized via Projection + Norm-Ranked Slicing; Layers 1-11 random.")

    return student


# ==========================================
# PART 3: Save and Verify
# ==========================================


def main(DATASET_FILE_PATH: str) -> None:
    if os.path.exists(OUTPUT_PATH):
        shutil.rmtree(OUTPUT_PATH)

    # Initialize
    hf_model = initialize_with_guide(DATASET_FILE_PATH=DATASET_FILE_PATH)

    # Save Model
    print(f"Saving initialized model to {OUTPUT_PATH}...")
    hf_model.save_pretrained(OUTPUT_PATH)

    # Save Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(TEACHER_ID)
    tokenizer.save_pretrained(OUTPUT_PATH)

    # Verify loading for Phase 1 (MLM Pre-training)
    print("Verifying load as ModernBertForMaskedLM (tie_word_embeddings=False)...")
    mlm_model = ModernBertForMaskedLM.from_pretrained(
        OUTPUT_PATH, tie_word_embeddings=False, torch_dtype=torch.float32
    )
    mlm_model.eval()
    sample_inputs = tokenizer(
        "The quick brown fox jumps over the lazy dog.", return_tensors="pt"
    )
    with torch.no_grad():
        outputs = mlm_model(**sample_inputs, labels=sample_inputs["input_ids"])

    seq_len = sample_inputs["input_ids"].shape[1]
    expected_shape = (1, seq_len, mlm_model.config.vocab_size)
    assert (
        outputs.logits.shape == expected_shape
    ), f"Expected logits shape {expected_shape}, got {outputs.logits.shape}"
    assert torch.isfinite(
        outputs.loss
    ), "MLM dummy forward pass produced non-finite loss."
    assert torch.isfinite(
        outputs.logits
    ).all(), "MLM dummy forward pass produced non-finite logits."
    print(
        f"MLM verification passed (logits={tuple(outputs.logits.shape)}, loss={outputs.loss.item():.4f})."
    )

    # Verify loading for Phase 2/3 (Contrastive Fine-tuning)
    print("Verifying load as SentenceTransformer...")
    # Force float32 loading during CPU/offline verification
    st_model = SentenceTransformer(
        OUTPUT_PATH, model_kwargs={"torch_dtype": torch.float32}
    )
    emb = st_model.encode("The quick brown fox jumps over the lazy dog.")
    assert emb.shape == (
        st_model[0].auto_model.config.hidden_size,
    ), f"Unexpected SentenceTransformer embedding shape: {emb.shape}"
    print("Success! Model is ready for pre-training.")


if __name__ == "__main__":
    main(None)
