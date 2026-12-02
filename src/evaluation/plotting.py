"""Publication-quality 300-DPI Matplotlib/Seaborn figure generation from real Colab JSON results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150,
        "savefig.dpi": 300,
    }
)

REGIME_ORDER = [
    ("clean_en", "Clean\n(EN Prompts)"),
    ("unseen20_en", "Zero-Shot\nUnseen-20"),
    ("small_crowd_en", "Small & Dense\nCrowd"),
    ("low_light_en", "Low-Light /\nNight"),
    ("fog_blur_en", "Fog +\nMotion Blur"),
    ("occlusion_noise_en", "Occlusion +\nNoise/JPEG"),
]


def generate_all_figures(results_dir: Path, figures_dir: Path) -> None:
    """Read real experimental JSON logs and emit all publication figures."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    with open(results_dir / "ablation_and_comparison.json", "r", encoding="utf-8") as f:
        comp = json.load(f)
    with open(results_dir / "training_histories.json", "r", encoding="utf-8") as f:
        hist = json.load(f)

    _plot_baseline_failure_profile(comp, figures_dir / "fig1_baseline_failure_profile.png")
    _plot_ablation_comparison(comp, figures_dir / "fig2_ablation_comparison.png")
    _plot_training_curves(hist, figures_dir / "fig3_training_curves.png")
    _plot_pareto_frontier(comp, figures_dir / "fig4_pareto_fps_ap.png")
    _plot_scale_breakdown(comp, figures_dir / "fig5_small_object_scale_breakdown.png")
    _compose_qualitative_grid(figures_dir)
    print(f"[plotting] Generated all publication figures in {figures_dir}")


def _plot_baseline_failure_profile(comp: Dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))

    # Left: Baseline AP across stress-test regimes (ZH clean reference vs EN & corruptions)
    labels = ["Native ZH\n(Clean Ref)"] + [lbl for _, lbl in REGIME_ORDER]
    zh_clean = comp["baseline_zh"]["clean_zh"]["AP"]
    vals = [zh_clean] + [comp["baseline_en"][k]["AP"] for k, _ in REGIME_ORDER]
    colors = ["#264653"] + ["#E76F51" if v < zh_clean * 0.7 else "#F4A261" for v in vals[1:]]

    x = np.arange(len(labels))
    bars = axes[0].bar(x, vals, color=colors, width=0.62, edgecolor="#1d242b", linewidth=0.6)
    axes[0].axhline(zh_clean, color="#264653", linestyle="--", linewidth=1.1, alpha=0.7, label="Native ZH Clean Ref")
    for b, v in zip(bars, vals):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 0.9, f"{v:.1f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8.5)
    axes[0].set_ylabel("COCO mAP@[.50:.95] (%)")
    axes[0].set_title("(a) Baseline WeDetect-Base Failure Profile")
    axes[0].set_ylim(0, max(vals) + 9)
    axes[0].grid(axis="y", linestyle=":", alpha=0.5)

    # Right: Scale Gap (AP_s vs AP_m vs AP_l) for Baseline Native ZH vs Baseline EN
    scales = ["AP_s\n(Small)", "AP_m\n(Medium)", "AP_l\n(Large)"]
    zh_s = [comp["baseline_zh"]["clean_zh"][k] for k in ("AP_s", "AP_m", "AP_l")]
    en_s = [comp["baseline_en"]["clean_en"][k] for k in ("AP_s", "AP_m", "AP_l")]
    sx = np.arange(len(scales))
    w = 0.34
    b1 = axes[1].bar(sx - w / 2, zh_s, w, label="Baseline (Native ZH)", color="#2A9D8F", edgecolor="#1d242b", linewidth=0.6)
    b2 = axes[1].bar(sx + w / 2, en_s, w, label="Baseline (English)", color="#E76F51", edgecolor="#1d242b", linewidth=0.6)
    for bars_grp in (b1, b2):
        for b in bars_grp:
            v = b.get_height()
            axes[1].text(b.get_x() + b.get_width() / 2, v + 0.9, f"{v:.1f}", ha="center", va="bottom", fontsize=9)
    axes[1].set_xticks(sx)
    axes[1].set_xticklabels(scales)
    axes[1].set_ylabel("COCO AP (%)")
    axes[1].set_title("(b) Scale & Cross-Lingual Sensitivity Gap")
    axes[1].set_ylim(0, max(zh_s + en_s) + 12)
    axes[1].legend(frameon=False)
    axes[1].grid(axis="y", linestyle=":", alpha=0.5)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()


def _plot_ablation_comparison(comp: Dict, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(12.6, 5.0))
    models = [
        ("baseline_en", "M0: Baseline WeDetect (EN)", "#D9534F"),
        ("ablation_cl", "M1: + CL-Adapter", "#F0AD4E"),
        ("wedetect_rplus_fast", "M2: + Vis-Adapter (WeDetect-R+ Fast)", "#337AB7"),
        ("wedetect_rplus_full", "M3: + SA-WBF (WeDetect-R+ Full)", "#2A9D8F"),
    ]
    x = np.arange(len(REGIME_ORDER))
    width = 0.19

    for idx, (m_key, m_label, color) in enumerate(models):
        vals = [comp[m_key][r_key]["AP"] for r_key, _ in REGIME_ORDER]
        offset = (idx - 1.5) * width
        bars = ax.bar(x + offset, vals, width, label=m_label, color=color, edgecolor="#1d242b", linewidth=0.5)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in REGIME_ORDER], fontsize=9.5)
    ax.set_ylabel("COCO mAP@[.50:.95] (%)")
    ax.set_title("Systematic Ablation & Comparative Performance: Baseline WeDetect vs. WeDetect-R+")
    ax.set_ylim(0, max(comp["wedetect_rplus_full"][k]["AP"] for k, _ in REGIME_ORDER) + 11)
    ax.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", framealpha=0.9)
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()


def _plot_training_curves(hist: Dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.3))

    cl = hist["cl_adapter"]
    ax1 = axes[0]
    if "alpha" in cl:
        ax1.plot(cl["alpha"], cl["val_cos"], color="#2A9D8F", marker="o", linewidth=2.2, label="Held-Out LVIS Val EN <-> ZH Cosine")
        ax1.plot(cl["alpha"], cl["val_top1_acc"], color="#337AB7", marker="s", linestyle="-.", linewidth=1.8, label="Held-Out LVIS Retrieval Top-1 Acc")
        ax1.axhline(cl["raw_val_cos"][0], color="#D9534F", linestyle="--", linewidth=1.5, label=f"Raw Baseline Cosine ({cl['raw_val_cos'][0]:.4f})")
        ax1.set_xlabel("Bilingual Bridge Fusion Weight (alpha; 0=Procrustes, 1=MT Bridge)")
        ax1.set_ylabel("Cosine Similarity / Top-1 Accuracy")
        ax1.set_title("(a) CL-Adapter Procrustes + Bridge Validation")
        ax1.legend(frameon=False, loc="lower right", fontsize=8.3)
    elif "lambda" in cl:
        ax1.semilogx(cl["lambda"], cl["val_cos"], color="#2A9D8F", marker="o", linewidth=2.2, label="Held-Out LVIS Val EN <-> ZH Cosine")
        ax1.semilogx(cl["lambda"], cl["train_cos"], color="#337AB7", marker="s", linestyle="-.", linewidth=1.6, alpha=0.85, label="Train EN <-> ZH Cosine")
        ax1.axhline(cl["raw_val_cos"][0], color="#D9534F", linestyle="--", linewidth=1.6, label=f"Raw Baseline Cosine ({cl['raw_val_cos'][0]:.4f})")
        ax1.set_xlabel("Identity-Shrunk Ridge Regularization (lambda)")
        ax1.set_ylabel("Mean EN <-> ZH Cosine Similarity")
        ax1.set_title("(a) CL-Adapter Ridge-Procrustes Validation Curve")
        ax1.legend(frameon=False, loc="lower right", fontsize=8.5)
    else:
        ax1.plot(cl["epoch"], cl["cos_sim_en_zh"], color="#2A9D8F", linewidth=2.2, label="EN <-> ZH Alignment Cosine")
        ax1.plot(cl["epoch"], cl["cos_sim_zh_id"], color="#264653", linestyle="--", linewidth=1.8, label="ZH Anchor Identity Preservation")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Mean Cosine Similarity")
        ax1.set_title("(a) CL-Adapter Cross-Lingual Alignment Training")
        ax1.legend(frameon=False, loc="lower right")
    ax1.grid(linestyle=":", alpha=0.5)

    vis = hist["vis_adapter"]
    ax2 = axes[1]
    ax2.plot(vis["epoch"], vis["loss_total"], color="#E76F51", marker="o", linewidth=2.2, label="Total Distillation Loss")
    ax2.plot(vis["epoch"], vis["loss_emb"], color="#337AB7", marker="s", linewidth=1.8, label="768-D OVD Embedding Consistency")
    ax2.plot(vis["epoch"], vis["loss_feat"], color="#2A9D8F", marker="^", linewidth=1.8, label="FPN Feature MSE")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Distillation Loss")
    ax2.set_title("(b) Vis-Adapter Self-Distillation Convergence")
    ax2.legend(frameon=False)
    ax2.grid(linestyle=":", alpha=0.5)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()


def _plot_pareto_frontier(comp: Dict, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    regimes = [k for k, _ in REGIME_ORDER]

    points = [
        ("Baseline WeDetect (EN)", "baseline_en", "#D9534F", "o", (10, 4)),
        ("+ CL-Adapter", "ablation_cl", "#F0AD4E", "s", (10, 8)),
        ("WeDetect-R+ Fast (Single-Pass)", "wedetect_rplus_fast", "#337AB7", "D", (10, -22)),
        ("WeDetect-R+ Full (SA-WBF)", "wedetect_rplus_full", "#2A9D8F", "*", (-92, -26)),
    ]
    xs, ys = [], []
    for label, key, color, marker, xyoff in points:
        mean_ap = float(np.mean([comp[key][r]["AP"] for r in regimes]))
        fps = float(comp[key]["clean_en"]["fps"])
        ms = float(comp[key]["clean_en"]["ms_per_img"])
        xs.append(ms)
        ys.append(mean_ap)
        size = 240 if marker == "*" else 130
        ax.scatter(ms, mean_ap, c=color, marker=marker, s=size, edgecolors="#1d242b", linewidths=0.8, zorder=5, label=f"{label} ({fps:.1f} FPS)")
        ax.annotate(f"{mean_ap:.1f}% AP\n({ms:.1f} ms)", (ms, mean_ap), textcoords="offset points", xytext=xyoff, fontsize=8.5, fontweight="bold")

    # Pareto curve connecting +CL -> Full
    ax.plot([xs[1], xs[3]], [ys[1], ys[3]], linestyle="--", color="#264653", alpha=0.65, linewidth=1.4)
    ax.set_xlim(min(xs) - 18, max(xs) + 35)
    ax.set_ylim(min(ys) - 0.35, max(ys) + 0.45)
    ax.set_xlabel("Inference Latency on T4 GPU (ms / image, lower is faster)")
    ax.set_ylabel("Mean Stress-Bench mAP across 6 Regimes (%)")
    ax.set_title("Accuracy-Latency Pareto Frontier (Inspired by RF-DETR)")
    ax.legend(loc="lower right", frameon=True, facecolor="white")
    ax.grid(linestyle=":", alpha=0.5)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()


def _plot_scale_breakdown(comp: Dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    scales = ["AP_s", "AP_m", "AP_l"]
    scale_labels = ["Small (AP_s)", "Medium (AP_m)", "Large (AP_l)"]
    models = [
        ("baseline_en", "Baseline (EN)", "#D9534F"),
        ("wedetect_rplus_fast", "WeDetect-R+ Fast", "#337AB7"),
        ("wedetect_rplus_full", "WeDetect-R+ Full (SA-WBF)", "#2A9D8F"),
    ]
    for ax, split_key, title in [
        (axes[0], "clean_en", "(a) Standard Clean Split"),
        (axes[1], "small_crowd_en", "(b) Small-Object & Dense-Crowd Split"),
    ]:
        x = np.arange(len(scales))
        w = 0.25
        for idx, (mk, ml, col) in enumerate(models):
            vals = [comp[mk][split_key][s] for s in scales]
            bars = ax.bar(x + (idx - 1) * w, vals, w, label=ml, color=col, edgecolor="#1d242b", linewidth=0.5)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.7, f"{v:.1f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(scale_labels)
        ax.set_ylabel("COCO AP (%)")
        ax.set_title(title)
        ax.set_ylim(0, max(comp["wedetect_rplus_full"][split_key][s] for s in scales) + 12)
        ax.legend(frameon=False, fontsize=8.5)
        ax.grid(axis="y", linestyle=":", alpha=0.5)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()


def _compose_qualitative_grid(figures_dir: Path) -> None:
    """Assemble individual before/after regime PNGs into one composite 4-row figure for report & slides."""
    candidates = [
        figures_dir / "qual_clean_en.png",
        figures_dir / "qual_small_crowd_en.png",
        figures_dir / "qual_low_light_en.png",
        figures_dir / "qual_fog_blur_en.png",
    ]
    existing = [p for p in candidates if p.exists()]
    if not existing:
        return
    imgs = [Image.open(p).convert("RGB") for p in existing]
    target_w = 1280
    resized = []
    for im in imgs:
        new_h = int(round(im.height * (target_w / im.width)))
        resized.append(im.resize((target_w, new_h), Image.Resampling.LANCZOS))
    pad = 12
    total_h = sum(im.height for im in resized) + pad * (len(resized) - 1)
    grid = Image.new("RGB", (target_w, total_h), (255, 255, 255))
    y = 0
    for im in resized:
        grid.paste(im, (0, y))
        y += im.height + pad
    grid.save(figures_dir / "fig6_qualitative_before_after_grid.png")
