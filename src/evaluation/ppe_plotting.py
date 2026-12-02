"""Publication-grade 300-DPI Factory Safety & PPE Monitoring Figures from Real Colab JSONs."""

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

PPE_REGIMES = [
    ("clean", "Clean\nFactory CCTV"),
    ("small_site", "Small / Distant\nPPE & Crowd"),
    ("low_light", "Night-Shift /\nLow-Light"),
    ("fog_blur", "Industrial Dust\n/ Fog + Blur"),
    ("occlusion_noise", "Scaffolding Occl.\n+ CCTV Noise"),
]

PPE_CLASSES = ["helmet", "no-helmet", "no-vest", "person", "vest"]


def generate_all_ppe_figures(results_dir: Path, figures_dir: Path) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    with open(results_dir / "ppe_ablation_results.json", "r", encoding="utf-8") as f:
        comp = json.load(f)
    with open(results_dir / "ppe_training_history.json", "r", encoding="utf-8") as f:
        hist = json.load(f)

    _plot_ppe_baseline_failures(comp, figures_dir / "ppe_fig1_baseline_failures.png")
    _plot_ppe_ablation_regimes(comp, figures_dir / "ppe_fig2_ablation_regimes.png")
    _plot_ppe_per_class_and_machinery(comp, figures_dir / "ppe_fig3_per_class_and_machinery.png")
    _plot_ppe_training_and_pareto(comp, hist, figures_dir / "ppe_fig4_training_and_pareto.png")
    _compose_ppe_hud_grid(figures_dir)
    print(f"[PPE-Plot] Generated all Factory Safety 300-DPI figures in {figures_dir}")


def _plot_ppe_baseline_failures(comp: Dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.6))

    # Left: Per-Class Zero-Shot Baseline AP (exposing negation blindness on no-helmet / no-vest!)
    zh_cls = [comp["m0_baseline_zh"]["clean"]["per_class_AP"].get(c, 0.0) for c in PPE_CLASSES]
    en_cls = [comp["m0_baseline_en"]["clean"]["per_class_AP"].get(c, 0.0) for c in PPE_CLASSES]
    x = np.arange(len(PPE_CLASSES))
    w = 0.35
    b1 = axes[0].bar(x - w / 2, zh_cls, w, label="Baseline WeDetect (Native ZH)", color="#264653", edgecolor="#1d242b", linewidth=0.6)
    b2 = axes[0].bar(x + w / 2, en_cls, w, label="Baseline WeDetect (English)", color="#E76F51", edgecolor="#1d242b", linewidth=0.6)
    for grp in (b1, b2):
        for b in grp:
            v = b.get_height()
            axes[0].text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(PPE_CLASSES)
    axes[0].set_ylabel("COCO mAP@[.50:.95] (%)")
    axes[0].set_title("(a) Zero-Shot Negation & PPE Domain Blindness")
    axes[0].set_ylim(0, max(zh_cls + en_cls + [20.0]) + 12)
    axes[0].legend(frameon=False)
    axes[0].grid(axis="y", linestyle=":", alpha=0.5)

    # Right: Zero-Shot Baseline across 5 Industrial Stress Regimes
    r_labels = [lbl for _, lbl in PPE_REGIMES]
    zh_r = [comp["m0_baseline_zh"][k]["AP"] for k, _ in PPE_REGIMES]
    en_r = [comp["m0_baseline_en"][k]["AP"] for k, _ in PPE_REGIMES]
    rx = np.arange(len(r_labels))
    b3 = axes[1].bar(rx - w / 2, zh_r, w, label="Baseline (Native ZH)", color="#2A9D8F", edgecolor="#1d242b", linewidth=0.6)
    b4 = axes[1].bar(rx + w / 2, en_r, w, label="Baseline (English)", color="#D9534F", edgecolor="#1d242b", linewidth=0.6)
    for grp in (b3, b4):
        for b in grp:
            v = b.get_height()
            axes[1].text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    axes[1].set_xticks(rx)
    axes[1].set_xticklabels(r_labels, fontsize=8.4)
    axes[1].set_ylabel("COCO mAP@[.50:.95] (%)")
    axes[1].set_title("(b) Baseline Collapse Under Factory Stress Regimes")
    axes[1].set_ylim(0, max(zh_r + en_r + [20.0]) + 10)
    axes[1].legend(frameon=False)
    axes[1].grid(axis="y", linestyle=":", alpha=0.5)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()


def _plot_ppe_ablation_regimes(comp: Dict, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(12.6, 5.0))
    models = [
        ("m0_baseline_en", "M0: Zero-Shot WeDetect (EN)", "#D9534F"),
        ("m1_cl_bridge", "M1: + CL-Bridge (Zero-Shot)", "#F0AD4E"),
        ("m2_safeppe_fast", "M2: WeDetect-SafePPE Fast (CCTV)", "#337AB7"),
        ("m3_safeppe_full", "M3: WeDetect-SafePPE Full (+SA-WBF)", "#2A9D8F"),
    ]
    x = np.arange(len(PPE_REGIMES))
    w = 0.19
    max_v = 0.0
    for idx, (mk, ml, col) in enumerate(models):
        vals = [comp[mk][rk]["AP"] for rk, _ in PPE_REGIMES]
        max_v = max(max_v, max(vals))
        bars = ax.bar(x + (idx - 1.5) * w, vals, w, label=ml, color=col, edgecolor="#1d242b", linewidth=0.5)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in PPE_REGIMES], fontsize=9.5)
    ax.set_ylabel("COCO mAP@[.50:.95] (%)")
    ax.set_title("Factory Safety PPE Ablation: Zero-Shot WeDetect vs. WeDetect-SafePPE Across 5 Regimes")
    ax.set_ylim(0, max_v + 13)
    ax.legend(loc="upper right", ncol=2, frameon=True, facecolor="white")
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()


def _plot_ppe_per_class_and_machinery(comp: Dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.7), gridspec_kw={"width_ratios": [1.55, 1.0]})

    # Left: Per-Class AP50 on Clean Factory CCTV (M0 EN vs M2 Fast vs M3 Full)
    x = np.arange(len(PPE_CLASSES))
    w = 0.25
    for idx, (mk, ml, col) in enumerate([
        ("m0_baseline_en", "M0: Baseline WeDetect (EN)", "#D9534F"),
        ("m2_safeppe_fast", "M2: SafePPE Fast", "#337AB7"),
        ("m3_safeppe_full", "M3: SafePPE Full (SA-WBF)", "#2A9D8F"),
    ]):
        vals = [comp[mk]["clean"]["per_class_AP50"].get(c, 0.0) for c in PPE_CLASSES]
        bars = axes[0].bar(x + (idx - 1) * w, vals, w, label=ml, color=col, edgecolor="#1d242b", linewidth=0.5)
        for b, v in zip(bars, vals):
            axes[0].text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(PPE_CLASSES)
    axes[0].set_ylabel("Per-Class AP@50 (%)")
    axes[0].set_title("(a) PPE Compliance & Violation Detection (AP@50)")
    axes[0].set_ylim(0, 118)
    axes[0].legend(frameon=False, fontsize=8.3, loc="upper right", ncol=1)
    axes[0].grid(axis="y", linestyle=":", alpha=0.5)

    # Right: Industrial Safety KPI (Violation F1) + Cross-Domain Zero-Shot Heavy Machinery Retention
    kpis = ["PPE Violation\nF1 Score", "Zero-Shot Heavy\nMachinery AP50"]
    b_vals = [
        comp["m0_baseline_en"]["clean"].get("violation_f1", 0.0),
        comp["zero_shot_machinery"]["baseline_en"]["AP50"],
    ]
    s_vals = [
        comp["m3_safeppe_full"]["clean"].get("violation_f1", 0.0),
        comp["zero_shot_machinery"]["safeppe_ovd"]["AP50"],
    ]
    kx = np.arange(len(kpis))
    kw = 0.32
    bk = axes[1].bar(kx - kw / 2, b_vals, kw, label="Baseline WeDetect (EN)", color="#D9534F", edgecolor="#1d242b", linewidth=0.6)
    sk = axes[1].bar(kx + kw / 2, s_vals, kw, label="WeDetect-SafePPE (Ours)", color="#2A9D8F", edgecolor="#1d242b", linewidth=0.6)
    for grp in (bk, sk):
        for b in grp:
            v = b.get_height()
            axes[1].text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    axes[1].set_xticks(kx)
    axes[1].set_xticklabels(kpis)
    axes[1].set_ylabel("Score (%)")
    axes[1].set_title("(b) Safety KPI & Zero-Shot OVD Retention")
    axes[1].set_ylim(0, max(b_vals + s_vals + [40.0]) + 16)
    axes[1].legend(frameon=False, fontsize=8.5)
    axes[1].grid(axis="y", linestyle=":", alpha=0.5)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()


def _plot_ppe_training_and_pareto(comp: Dict, hist: Dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5))

    # Left: SafePPE Training Loss Curves (Cls + Box + OVD Preservation Distillation)
    h = hist["safeppe_training"]
    axes[0].plot(h["epoch"], h["loss_total"], color="#E76F51", marker="o", linewidth=2.2, label="Total Loss")
    axes[0].plot(h["epoch"], h["loss_box"], color="#337AB7", marker="s", linewidth=1.8, label="CIoU Box Loss")
    axes[0].plot(h["epoch"], h["loss_cls"], color="#2A9D8F", marker="^", linewidth=1.8, label="TAL Classification BCE")
    axes[0].plot(h["epoch"], h["loss_ovd"], color="#6A4C93", marker="d", linestyle="--", linewidth=1.6, label="OVD Distillation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("(a) SafePPE Frozen-Backbone Training Convergence")
    axes[0].legend(frameon=False, fontsize=8.5)
    axes[0].grid(linestyle=":", alpha=0.5)

    # Right: Accuracy vs. Latency Pareto Frontier (RF-DETR inspired)
    rkeys = [k for k, _ in PPE_REGIMES]
    pts = [
        ("M0: Baseline (EN)", "m0_baseline_en", "#D9534F", "o", (12, 8)),
        ("M1: + CL-Bridge", "m1_cl_bridge", "#F0AD4E", "s", (12, -22)),
        ("M2: SafePPE Fast (CCTV)", "m2_safeppe_fast", "#337AB7", "D", (10, -20)),
        ("M3: SafePPE Full (SA-WBF)", "m3_safeppe_full", "#2A9D8F", "*", (-95, -24)),
    ]
    xs, ys = [], []
    for label, mk, col, marker, off in pts:
        mean_ap = float(np.mean([comp[mk][r]["AP"] for r in rkeys]))
        ms = float(comp[mk]["clean"]["ms_per_img"])
        fps = float(comp[mk]["clean"]["fps"])
        xs.append(ms)
        ys.append(mean_ap)
        axes[1].scatter(ms, mean_ap, c=col, marker=marker, s=220 if marker == "*" else 120, edgecolors="#1d242b", linewidths=0.8, zorder=5, label=f"{label} ({fps:.1f} FPS)")
        axes[1].annotate(f"{mean_ap:.1f}% AP\n({ms:.1f} ms)", (ms, mean_ap), textcoords="offset points", xytext=off, fontsize=8.3, fontweight="bold")
    axes[1].plot(xs[2:], ys[2:], linestyle="--", color="#264653", alpha=0.65, linewidth=1.4)
    axes[1].set_xlim(min(xs) - 18, max(xs) + 38)
    axes[1].set_ylim(min(ys) - 3.0, max(ys) + 5.0)
    axes[1].set_xlabel("Inference Latency on T4 GPU (ms / image)")
    axes[1].set_ylabel("Mean 5-Regime Factory PPE mAP (%)")
    axes[1].set_title("(b) Accuracy-Latency Pareto Frontier (RF-DETR View)")
    axes[1].legend(loc="lower right", frameon=True, facecolor="white", fontsize=8.0)
    axes[1].grid(linestyle=":", alpha=0.5)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()


def _compose_ppe_hud_grid(figures_dir: Path) -> None:
    candidates = [
        figures_dir / "ppe_hud_low_light.png",
        figures_dir / "ppe_hud_occlusion_noise.png",
        figures_dir / "ppe_hud_clean.png",
        figures_dir / "ppe_hud_machinery_hazard.png",
    ]
    existing = [p for p in candidates if p.exists()]
    if not existing:
        return
    imgs = [Image.open(p).convert("RGB") for p in existing]
    target_w = 1280
    resized = [im.resize((target_w, int(round(im.height * (target_w / im.width)))), Image.Resampling.LANCZOS) for im in imgs]
    pad = 12
    total_h = sum(im.height for im in resized) + pad * (len(resized) - 1)
    grid = Image.new("RGB", (target_w, total_h), (255, 255, 255))
    y = 0
    for im in resized:
        grid.paste(im, (0, y))
        y += im.height + pad
    grid.save(figures_dir / "ppe_fig5_surveillance_hud_grid.png")
