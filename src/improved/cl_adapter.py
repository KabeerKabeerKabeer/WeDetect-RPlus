"""Module 1: Cross-Lingual Residual Alignment Adapter (CL-Adapter).

Addresses WeDetect's English/cross-lingual retrieval collapse caused by Chinese-dominant
fine-tuning of XLM-RoBERTa. Trains a lightweight residual projection adapter on leak-free
LVIS + seen-COCO bilingual concept pairs with Cosine Alignment + Symmetric InfoNCE +
Anchor Identity Preservation losses while keeping XLM-RoBERTa completely frozen.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

EN_PROMPT_TEMPLATES: Tuple[str, ...] = (
    "{}",
    "a photo of a {}",
    "a {}",
    "an image of a {}",
)


class CrossLingualResidualAdapter(nn.Module):
    """Lightweight residual MLP aligning multilingual XLM-RoBERTa prompts onto WeDetect's anchor manifold."""

    def __init__(self, embed_dim: int = 768, hidden_dim: int = 384, dropout: float = 0.1) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.norm = nn.LayerNorm(embed_dim)
        self.fc1 = nn.Linear(embed_dim, hidden_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, embed_dim)
        # Residual gate initialized small for stable early optimization
        self.alpha = nn.Parameter(torch.tensor(0.25))

        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: Tensor) -> Tensor:
        x_norm = F.normalize(x, dim=-1, p=2)
        delta = self.fc2(self.drop(self.act(self.fc1(self.norm(x_norm)))))
        out = x_norm + self.alpha * delta
        return F.normalize(out, dim=-1, p=2)


def _symmetric_infonce(pred: Tensor, target: Tensor, temperature: float = 0.07) -> Tensor:
    logits = torch.matmul(pred, target.T) / temperature
    labels = torch.arange(pred.size(0), device=pred.device)
    loss_i2t = F.cross_entropy(logits, labels)
    loss_t2i = F.cross_entropy(logits.T, labels)
    return 0.5 * (loss_i2t + loss_t2i)


def train_cl_adapter(
    text_encoder: nn.Module,
    bilingual_pairs: List[Tuple[str, str]],
    cfg: dict,
    save_path: Path,
    device: str = "cuda",
) -> Tuple[CrossLingualResidualAdapter, Dict[str, List[float]]]:
    """Train CL-Adapter on leak-free (English, Chinese) pairs using frozen XLM-RoBERTa features."""
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    text_encoder.eval()
    for p in text_encoder.parameters():
        p.requires_grad_(False)

    en_texts = [en for en, _ in bilingual_pairs]
    zh_texts = [zh for _, zh in bilingual_pairs]

    print(f"[CL-Adapter] Extracting frozen XLM-RoBERTa embeddings for {len(bilingual_pairs)} leak-free pairs...")
    with torch.no_grad():
        zh_anchors = text_encoder.encode_normalized(zh_texts, batch_size=128).to(dev)
        # Pre-extract bare + templated English embeddings for fast multi-template alignment
        en_template_bank = []
        for tmpl in EN_PROMPT_TEMPLATES:
            prompted = [tmpl.format(t) for t in en_texts]
            emb = text_encoder.encode_normalized(prompted, batch_size=128).to(dev)
            en_template_bank.append(emb)
        # Shape: (num_templates, N, 768)
        en_template_bank = torch.stack(en_template_bank, dim=0)

    # Diagnostic before training: mean cosine similarity between raw English and Chinese anchors
    raw_cos = F.cosine_similarity(en_template_bank[0], zh_anchors, dim=-1).mean().item()
    print(f"[CL-Adapter] Pre-training EN<->ZH mean cosine similarity: {raw_cos:.4f}")

    adapter = CrossLingualResidualAdapter(
        embed_dim=768,
        hidden_dim=cfg["cl_adapter"]["hidden_dim"],
        dropout=cfg["cl_adapter"]["dropout"],
    ).to(dev)

    optimizer = torch.optim.AdamW(
        adapter.parameters(),
        lr=float(cfg["cl_adapter"]["lr"]),
        weight_decay=float(cfg["cl_adapter"]["weight_decay"]),
    )
    epochs = int(cfg["cl_adapter"]["epochs"])
    batch_size = int(cfg["cl_adapter"]["batch_size"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    tau = float(cfg["cl_adapter"]["temperature"])
    lam_cos = float(cfg["cl_adapter"]["lambda_cos"])
    lam_nce = float(cfg["cl_adapter"]["lambda_nce"])
    lam_id = float(cfg["cl_adapter"]["lambda_id"])

    n_pairs = len(bilingual_pairs)
    g = torch.Generator(device="cpu").manual_seed(int(cfg["project"]["seed"]))
    all_perm = torch.randperm(n_pairs, generator=g)
    n_val = max(60, int(0.12 * n_pairs))
    val_idx = all_perm[:n_val].to(dev)
    train_idx_pool = all_perm[n_val:].to(dev)

    history = {"epoch": [], "loss": [], "cos_sim_en_zh": [], "val_cos_sim_en_zh": [], "cos_sim_zh_id": []}
    best_val_cos = -1.0
    best_state = None

    adapter.train()
    for epoch in range(1, epochs + 1):
        perm = train_idx_pool[torch.randperm(train_idx_pool.numel(), generator=g).to(dev)]
        epoch_loss = 0.0
        n_steps = 0

        for start in range(0, perm.numel(), batch_size):
            idx = perm[start : start + batch_size]
            if idx.numel() < 8:
                continue
            target_zh = zh_anchors[idx]

            # Sample bare + random prompt template per step for template invariance
            tmpl_id = int(torch.randint(0, len(EN_PROMPT_TEMPLATES), (1,)).item())
            src_en_bare = en_template_bank[0, idx]
            src_en_tmpl = en_template_bank[tmpl_id, idx]

            pred_bare = adapter(src_en_bare)
            pred_tmpl = adapter(src_en_tmpl)
            pred_zh = adapter(target_zh)

            loss_cos = 0.5 * (
                (1.0 - F.cosine_similarity(pred_bare, target_zh, dim=-1)).mean()
                + (1.0 - F.cosine_similarity(pred_tmpl, target_zh, dim=-1)).mean()
            )
            loss_nce = 0.5 * (
                _symmetric_infonce(pred_bare, target_zh, tau)
                + _symmetric_infonce(pred_tmpl, target_zh, tau)
            )
            loss_id = (1.0 - F.cosine_similarity(pred_zh, target_zh, dim=-1)).mean()

            loss = lam_cos * loss_cos + lam_nce * loss_nce + lam_id * loss_id
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 2.0)
            optimizer.step()

            epoch_loss += float(loss.item())
            n_steps += 1

        scheduler.step()
        with torch.no_grad():
            adapter.eval()
            aligned_train = adapter(en_template_bank[0, train_idx_pool])
            cos_en = F.cosine_similarity(aligned_train, zh_anchors[train_idx_pool], dim=-1).mean().item()
            aligned_val = adapter(en_template_bank[0, val_idx])
            val_cos = F.cosine_similarity(aligned_val, zh_anchors[val_idx], dim=-1).mean().item()
            cos_zh = F.cosine_similarity(adapter(zh_anchors), zh_anchors, dim=-1).mean().item()
            if val_cos > best_val_cos:
                best_val_cos = val_cos
                best_state = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}
            adapter.train()

        history["epoch"].append(epoch)
        history["loss"].append(epoch_loss / max(1, n_steps))
        history["cos_sim_en_zh"].append(cos_en)
        history["val_cos_sim_en_zh"].append(val_cos)
        history["cos_sim_zh_id"].append(cos_zh)

        if epoch in (1, 10, 20, 40, 60, epochs):
            print(
                f"[CL-Adapter] Epoch {epoch:03d}/{epochs} | loss={history['loss'][-1]:.4f} | "
                f"train cos={cos_en:.4f} | val cos={val_cos:.4f} (raw {raw_cos:.4f}) | ZH id={cos_zh:.4f}"
            )

    if best_state is not None:
        adapter.load_state_dict(best_state)
    adapter.eval()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": adapter.state_dict(),
            "embed_dim": adapter.embed_dim,
            "hidden_dim": adapter.hidden_dim,
            "raw_cos_sim": raw_cos,
            "final_cos_sim": history["cos_sim_en_zh"][-1],
            "history": history,
        },
        save_path,
    )
    print(f"[CL-Adapter] Saved adapter weights to {save_path}")
    return adapter, history


@torch.no_grad()
def encode_with_cl_adapter(
    text_encoder: nn.Module,
    cl_adapter: CrossLingualResidualAdapter,
    class_names: Sequence[str],
    use_prompt_ensemble: bool = True,
) -> Tensor:
    """Encode open-vocabulary class names via XLM-RoBERTa + CL-Adapter (+ multi-template ensemble)."""
    cl_adapter.eval()
    text_encoder.eval()

    if not use_prompt_ensemble:
        raw = text_encoder.encode_normalized(class_names)
        return cl_adapter(raw)

    # Multi-template prototype ensembling (bare class gets 2x weight for crisp specificity)
    weights = [0.40, 0.20, 0.20, 0.20]
    accum = None
    for tmpl, w in zip(EN_PROMPT_TEMPLATES, weights):
        prompted = [tmpl.format(name) for name in class_names]
        raw = text_encoder.encode_normalized(prompted)
        proj = cl_adapter(raw)
        accum = proj * w if accum is None else accum + proj * w
    return F.normalize(accum, dim=-1, p=2)
