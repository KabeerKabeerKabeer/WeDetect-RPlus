"""Build the Factory Safety Monitoring (WeDetect-SafePPE) Research Report PDF from verified JSON results."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import List

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Image as RLImage,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Table,
    TableStyle,
)

NAVY = colors.HexColor("#14284B")
TEAL = colors.HexColor("#1F7A8C")
SLATE = colors.HexColor("#334155")
LIGHT_BG = colors.HexColor("#F1F5F9")
ACCENT_BG = colors.HexColor("#E6F4F1")
BORDER = colors.HexColor("#CBD5E1")


def _fit_image(path: Path, max_w: float, max_h: float) -> RLImage:
    with PILImage.open(path) as im:
        w, h = im.size
    ratio = min(max_w / w, max_h / h)
    return RLImage(str(path), width=w * ratio, height=h * ratio)


def _footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8.3)
    canvas.setFillColor(colors.HexColor("#64748B"))
    canvas.drawString(0.72 * inch, 0.44 * inch, "WeDetect-SafePPE | Factory Safety Monitoring (FAST-NUCES Fall 2026) | Group G-09")
    canvas.drawRightString(A4[0] - 0.72 * inch, 0.44 * inch, f"Page {doc.page}")
    canvas.restoreState()


def _styled_table(raw_rows: List[List[str]], col_widths: List[float], center_cols: set, bold_rows: set = None, highlight_rows: set = None) -> Table:
    styles = getSampleStyleSheet()
    s_th = ParagraphStyle("TH", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=7.5, leading=9.4, textColor=colors.white, alignment=TA_CENTER)
    s_th_l = ParagraphStyle("THL", parent=s_th, alignment=TA_LEFT)
    s_td = ParagraphStyle("TD", parent=styles["Normal"], fontName="Helvetica", fontSize=7.3, leading=9.3, textColor=colors.HexColor("#1E293B"), alignment=TA_LEFT)
    s_td_c = ParagraphStyle("TDC", parent=s_td, alignment=TA_CENTER)
    s_td_b = ParagraphStyle("TDB", parent=s_td, fontName="Helvetica-Bold")
    s_td_bc = ParagraphStyle("TDBC", parent=s_td_b, alignment=TA_CENTER)

    bold_rows = bold_rows or set()
    highlight_rows = highlight_rows or set()

    table_data = [[Paragraph(c, s_th if j in center_cols else s_th_l) for j, c in enumerate(raw_rows[0])]]
    for r_i, row in enumerate(raw_rows[1:], start=1):
        is_b = r_i in bold_rows
        cells = []
        for c_i, val in enumerate(row):
            if is_b:
                st = s_td_bc if c_i in center_cols else s_td_b
            else:
                st = s_td_c if c_i in center_cols else (s_td_b if c_i == 0 else s_td)
            cells.append(Paragraph(val, st))
        table_data.append(cells)

    tbl = Table(table_data, colWidths=col_widths)
    ts = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3.3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.3),
    ]
    for r_i in highlight_rows:
        ts.append(("BACKGROUND", (0, r_i), (-1, r_i), ACCENT_BG))
    tbl.setStyle(TableStyle(ts))
    return tbl


def build_ppe_report_pdf(
    results_dir: Path = Path("results"),
    figures_dir: Path = Path("figures"),
    out_pdf: Path = Path("report/Factory_Safety_PPE_Final_Report.pdf"),
) -> Path:
    with open(results_dir / "ppe_ablation_results.json", "r", encoding="utf-8") as f:
        comp = json.load(f)
    with open(results_dir / "ppe_training_history.json", "r", encoding="utf-8") as f:
        hist = json.load(f)

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(out_pdf),
        pagesize=A4,
        leftMargin=0.70 * inch,
        rightMargin=0.70 * inch,
        topMargin=0.66 * inch,
        bottomMargin=0.66 * inch,
        title="WeDetect-SafePPE: Factory Safety Monitoring and PPE Compliance Detection",
        author="Group G-09 (FAST-NUCES Department of AI & DS)",
    )

    styles = getSampleStyleSheet()
    s_title = ParagraphStyle("PT", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=15.5, leading=19.5, textColor=NAVY, alignment=TA_CENTER, spaceAfter=5)
    s_sub = ParagraphStyle("PS", parent=styles["Normal"], fontName="Helvetica", fontSize=9.0, leading=12.2, textColor=SLATE, alignment=TA_CENTER, spaceAfter=7)
    s_h1 = ParagraphStyle("PH1", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=11.8, leading=14.8, textColor=NAVY, spaceBefore=9.5, spaceAfter=4)
    s_h2 = ParagraphStyle("PH2", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=10.0, leading=12.8, textColor=TEAL, spaceBefore=6.5, spaceAfter=2.8)
    s_body = ParagraphStyle("PB", parent=styles["Normal"], fontName="Helvetica", fontSize=9.2, leading=12.8, textColor=colors.HexColor("#1E293B"), alignment=TA_JUSTIFY, spaceAfter=4.2)
    s_bul = ParagraphStyle("PBL", parent=s_body, leftIndent=13, firstLineIndent=-8, spaceAfter=2.4)
    s_cap = ParagraphStyle("PC", parent=styles["Normal"], fontName="Helvetica-Oblique", fontSize=8.1, leading=10.6, textColor=SLATE, alignment=TA_CENTER, spaceBefore=2.5, spaceAfter=6.5)
    s_eq = ParagraphStyle("PEQ", parent=styles["Normal"], fontName="Courier-Bold", fontSize=8.2, leading=10.8, textColor=NAVY, alignment=TA_CENTER, backColor=LIGHT_BG, borderPadding=4.2, spaceBefore=3, spaceAfter=4.8)

    m0_zh = comp["m0_baseline_zh"]
    m0_en = comp["m0_baseline_en"]
    m1_cl = comp["m1_cl_bridge"]
    m2_fast = comp["m2_safeppe_fast"]
    m3_full = comp["m3_safeppe_full"]
    mach = comp["zero_shot_machinery"]
    ds_stats = hist["rf100_dataset_stats"]
    mach_stats = hist["machinery_dataset_stats"]

    rkeys = ["clean", "small_site", "low_light", "fog_blur", "occlusion_noise"]
    mean_zh = sum(m0_zh[r]["AP"] for r in rkeys) / 5.0
    mean_en = sum(m0_en[r]["AP"] for r in rkeys) / 5.0
    mean_cl = sum(m1_cl[r]["AP"] for r in rkeys) / 5.0
    mean_fast = sum(m2_fast[r]["AP"] for r in rkeys) / 5.0
    mean_full = sum(m3_full[r]["AP"] for r in rkeys) / 5.0

    # Derived deltas (strictly computed from JSON)
    d_m1_mean = mean_cl - mean_en
    d_m2_mean = mean_fast - mean_en
    d_m3_mean = mean_full - mean_en
    d_m2_clean = m2_fast["clean"]["AP"] - m0_en["clean"]["AP"]
    d_m3_clean = m3_full["clean"]["AP"] - m0_en["clean"]["AP"]
    d_m2_occ = m2_fast["occlusion_noise"]["AP"] - m0_en["occlusion_noise"]["AP"]
    d_m3_occ = m3_full["occlusion_noise"]["AP"] - m0_en["occlusion_noise"]["AP"]
    d_m2_vf1 = m2_fast["clean"]["violation_f1"] - m0_en["clean"]["violation_f1"]
    d_m3_vf1 = m3_full["clean"]["violation_f1"] - m0_en["clean"]["violation_f1"]

    # Retention ratios: Retention(m, r) = AP(m, r) / AP(m, clean) * 100
    def _ret(model_dict: dict, reg: str) -> float:
        return (model_dict[reg]["AP"] / model_dict["clean"]["AP"]) * 100.0

    # Machinery per-class AP deltas
    mb_pc = mach["baseline_en"]["per_class_AP"]
    ms_pc = mach["safeppe_ovd"]["per_class_AP"]
    d_dump = ms_pc["dump truck"] - mb_pc["dump truck"]
    d_exc = ms_pc["excavator"] - mb_pc["excavator"]
    d_whl = ms_pc["wheel loader"] - mb_pc["wheel loader"]

    # Low-light AP_s ratios
    ll_aps_m0 = m0_en["low_light"]["AP_s"]
    ll_aps_m2 = m2_fast["low_light"]["AP_s"]
    ll_aps_m3 = m3_full["low_light"]["AP_s"]
    ll_m3_vs_m2_pct = ((ll_aps_m3 - ll_aps_m2) / ll_aps_m2) * 100.0
    ll_m3_vs_m0_mult = ll_aps_m3 / ll_aps_m0
    slowdown_m3 = m2_fast["clean"]["fps"] / m3_full["clean"]["fps"]

    story: List = []

    # Title Block
    story.append(Paragraph("WeDetect-SafePPE: Adapting Open-Vocabulary Retrieval Detection for Factory PPE Compliance Monitoring", s_title))
    story.append(Paragraph(
        "<b>Group G-09</b> &nbsp;|&nbsp; Department of Artificial Intelligence &amp; Data Science, National University of Computer and Emerging Sciences (FAST-NUCES)<br/>"
        "Computer Vision — Fall 2026 &nbsp;|&nbsp; Repository: <i>github.com/KabeerKabeerKabeer/WeDetect-RPlus</i>",
        s_sub,
    ))
    story.append(HRFlowable(width="100%", thickness=1.1, color=NAVY, spaceAfter=6))

    # Abstract
    story.append(Paragraph("Abstract", s_h1))
    story.append(Paragraph(
        f"Automated occupational safety monitoring in industrial environments requires detecting Personal Protective Equipment (PPE) compliance alongside site hazards such as heavy machinery. "
        f"We evaluate <b>WeDetect-Base</b> (Fu et al., CVPR 2026), a real-time dual-tower open-vocabulary detector, as our baseline on the RF100 Construction Safety dataset ({ds_stats['train_images']} training and {ds_stats['eval_images']} held-out evaluation images across `helmet`, `no-helmet`, `no-vest`, `person`, and `vest`). "
        f"Our baseline audit identifies three data-supported failure modes: (1) inability to represent absence/violation classes (`no-helmet` AP@50 = {m0_en['clean']['per_class_AP50']['no-helmet']:.2f}, `no-vest` AP@50 = {m0_en['clean']['per_class_AP50']['no-vest']:.2f}, violation F1 = {m0_en['clean']['violation_f1']:.1f}); "
        f"(2) sensitivity to occlusion combined with sensor noise and compression ({m0_en['occlusion_noise']['AP']:.2f} vs. {m0_en['clean']['AP']:.2f} clean AP, {_ret(m0_en, 'occlusion_noise'):.1f}% retention); and "
        f"(3) low small-object precision (`AP_s` = {m0_en['clean']['AP_s']:.2f} clean, {ll_aps_m0:.2f} in low-light). "
        f"To address these limitations while keeping the foundation backbone frozen, we implement <b>WeDetect-SafePPE</b>: lightweight FPN, embedding, prototype, and regression adapters ({hist['n_trainable_params']:,} trainable parameters, {100.0 * hist['n_trainable_params'] / hist['n_base_params']:.2f}% of base) trained on the 997 RF100 images with Task-Aligned Assigner losses, online synthetic corruptions, and clean-teacher 768-D embedding distillation, paired with a rule-based photometric pre-processor and optional scale-gated tiled fusion (`SA-WBF`). "
        f"Relative to baseline English WeDetect (`M0`, {mean_en:.2f} 5-regime mean AP), <b>M2 (Fast, {m2_fast['clean']['fps']:.1f} FPS)</b> raises mean AP by <b>{d_m2_mean:+.2f}</b> to {mean_fast:.2f} (clean AP {m2_fast['clean']['AP']:.2f}, {d_m2_clean:+.2f}; `no-helmet` AP@50 {m2_fast['clean']['per_class_AP50']['no-helmet']:.2f}; `no-vest` AP@50 {m2_fast['clean']['per_class_AP50']['no-vest']:.2f}; violation F1 {m2_fast['clean']['violation_f1']:.1f}, {d_m2_vf1:+.1f} points). "
        f"<b>M3 (Full with SA-WBF, {m3_full['clean']['fps']:.1f} FPS)</b> achieves {mean_full:.2f} mean AP ({d_m3_mean:+.2f}, clean AP {m3_full['clean']['AP']:.2f}, {d_m3_clean:+.2f}) while raising violation F1 to {m3_full['clean']['violation_f1']:.1f} ({d_m3_vf1:+.1f} points) and low-light `AP_s` to {ll_aps_m3:.2f} (+{ll_m3_vs_m2_pct:.0f}% over M2; {ll_m3_vs_m0_mult:.1f}x over M0). "
        f"Most of the mean AP gain stems from supervised domain adaptation on `no-helmet` and `no-vest` rather than higher relative corruption retention (which remains comparable to baseline at ~79% on occlusion+noise). "
        f"On a small 27-image unseen heavy-machinery check (`keremberke`), zero-shot 3-class mAP changes from {mach['baseline_en']['AP']:.2f} to {mach['safeppe_ovd']['AP']:.2f}. A qualitative <b>Safe-HOI</b> HUD demonstrates exclusion-zone and worker-machinery proximity alerts.",
        s_body,
    ))

    # Section 1: Introduction
    story.append(Paragraph("1. Introduction &amp; Problem Definition", s_h1))
    story.append(Paragraph(
        "Industrial zones and construction sites require continuous monitoring of Personal Protective Equipment (PPE) compliance alongside situational awareness of nearby heavy equipment and restricted floor zones. "
        "Standard closed-set object detectors (e.g., YOLOv8/YOLOv11) achieve strong accuracy on fixed PPE label sets but cannot detect novel site-specific machinery or hazards without new annotations and full retraining. "
        "Conversely, zero-shot open-vocabulary object detectors (OVDs) generalize to arbitrary text queries but exhibit practical failure modes when applied directly to occupational safety tasks, particularly on absence categories (`no-helmet`, `no-vest`) and small or occluded targets.",
        s_body,
    ))
    story.append(Paragraph(
        "<b>Problem Statement:</b> Starting from a faithful reproduction of `WeDetect-Base` (CVPR 2026), systematically evaluate where the zero-shot detector fails on industrial PPE monitoring, design a parameter-efficient frozen-backbone adaptation that recovers missing-PPE violation detection while preserving open-vocabulary machinery retrieval, and provide an honest ablation and qualitative safety-monitoring demonstration. "
        "<i>Extra Deliverable Note:</i> A standalone reproduction and general-domain evaluation of `WeDetect-Base` (`WeDetect-R+`) on MS COCO `val2017` is archived separately in `deliverables/extra_base_paper_reimplementation/`.",
        s_body,
    ))

    # Section 2: Literature Review (Expanded)
    story.append(Paragraph("2. Literature Review", s_h1))
    story.append(Paragraph(
        "This study draws on three assigned 2026 research papers—each playing a distinct role in our system—alongside established object detection, open-vocabulary learning, and image restoration literature:",
        s_body,
    ))
    story.append(Paragraph(
        "&bull; <b>WeDetect: Fast Open-Vocabulary Object Detection as Retrieval (Fu et al., CVPR 2026) [Baseline Model]:</b> "
        "WeDetect removes computationally expensive mid-level cross-modal attention layers used by fusion-based OVDs such as GLIP and Grounding DINO [5], instead framing open-vocabulary recognition as dual-tower retrieval. "
        "A `ConvNeXt` visual backbone [7] and `CSPRepBiFPAN` neck produce multi-scale region embeddings that are BatchNorm-normalized (`BNContrastiveHead`) and matched via dot product against L2-normalized `XLM-RoBERTa` text embeddings. "
        "Because text embeddings are precomputed offline (`reparameterize`), inference speed approaches closed-set real-time detectors. The authors also introduce `WeDetect-Uni` (universal proposal generation) and `WeDetect-Ref` (single-pass LMM referring expression comprehension), and explicitly note that unfreezing vision layers during downstream fine-tuning risks misaligning visual region embeddings from the text space.",
        s_bul,
    ))
    story.append(Paragraph(
        "&bull; <b>RF-DETR: Neural Architecture Search for Real-Time Detection Transformers (Robinson et al., ICLR 2026) [Benchmark Source &amp; Pareto Framing]:</b> "
        "RF-DETR applies weight-sharing Neural Architecture Search (NAS) across patch size, decoder depth, query count, and input resolution to trace dataset-specific accuracy-latency Pareto curves, evaluating domain transfer on Roboflow 100-VL (RF100) [7]. "
        "In this project, RF-DETR serves as the benchmark motivation for selecting the RF100 Construction Safety dataset and motivates framing our single-pass (`M2 Fast`) versus tiled (`M3 Full`) operating points along an explicit accuracy-latency frontier; we do not implement NAS itself.",
        s_bul,
    ))
    story.append(Paragraph(
        "&bull; <b>Streamlined Open-Vocabulary Human-Object Interaction Detection — SL-HOI (Sun et al., CVPR 2026) [Adaptation &amp; Interaction Inspiration]:</b> "
        "SL-HOI addresses the representation gap between decoupled object detectors and external vision-language classifiers by freezing a unified text-aligned foundation model (`DINOv3 / dino.txt`) and training only a small subset of task-specific parameters. "
        "SL-HOI directly inspires two design choices in our project: (1) freezing 97.36% of `WeDetect-Base` while training lightweight domain adapters, and (2) framing worker-PPE compliance and worker-machinery proximity as structured Human-Object Interaction reasoning (implemented here as a qualitative geometric module rather than learned cross-attention queries).",
        s_bul,
    ))
    story.append(Paragraph(
        "&bull; <b>Open-Vocabulary Detection, PPE Benchmarks, and Post-Processing:</b> "
        "Contrastive vision-language pretraining (CLIP [6]) and region-text pretraining (YOLO-World [4]) enable open-vocabulary detection but are well known to struggle with compositional negation and absence concepts. "
        "In industrial safety, closed-set detectors (YOLOv8/YOLOv9/YOLOv11) trained on datasets such as SH17 or Roboflow PPE subsets [7, 8] achieve high closed-set accuracy but cannot generalize zero-shot to unannotated machinery. "
        "Weighted Box Fusion (WBF [9]) merges multi-scale predictions via confidence-weighted coordinate averaging, and Dark Channel Prior dehazing (He et al. [10]) provides a lightweight physical model for haze attenuation.",
        s_bul,
    ))

    # Section 3: Baseline Architecture
    story.append(Paragraph("3. Baseline Methodology &amp; System Architecture", s_h1))
    story.append(Paragraph(
        "Our baseline (`src/baseline/wedetect_model.py`) reproduces `WeDetect-Base` (`wedetect_base.pth` from `fushh7/WeDetect`, adapted from `WeChatCV/WeDetect/deploy/test_coco_pytorch.py`, GPL-v3) in standalone PyTorch without `mmcv/mmdet` dependencies. "
        "Input frames are letterboxed to `640x640` (pad value 114) and passed through a 4-stage `ConvNeXt-Base` backbone and `CSPRepBiFPAN` neck producing pyramid features P3 (stride 8, 128ch), P4 (stride 16, 256ch), and P5 (stride 32, 512ch). "
        "`YOLOWorldHead` projects each cell to a 768-D region embedding normalized by `BNContrastiveHead` (frozen clean running statistics) and scores it against L2-normalized `XLM-RoBERTa-Base` class embeddings via scaled dot product and sigmoid activation, alongside DFL `distance2bbox` decoding (`reg_max=16`) and class-wise `batched_nms` (IoU=0.65). "
        "For zero-shot PPE evaluation, we test both English (`helmet`, `no-helmet`, `no-vest`, `person`, `vest`) and Chinese (`anquanmao`, `fanguang-beixin`, etc.) prompts.",
        s_body,
    ))

    # Section 4: Dataset Description
    story.append(Paragraph("4. Dataset Description &amp; Evaluation Regimes", s_h1))
    story.append(Paragraph(
        "We use two publicly licensed (CC BY 4.0) datasets (`src/data/ppe_dataset.py`; full documentation in `docs/DATASET_PPE.md`). "
        "The primary benchmark is RF100 Construction Safety (`Francesco/construction-safety-gsnvb`, 1,206 images). "
        "To check zero-shot heavy-machinery retention after PPE adaptation, we extract `data/valid.zip` (57 images) and `data/test.zip` (34 images) from `keremberke/construction-safety-object-detection` (91 raw images) and filter strictly to images containing at least one heavy-machinery label (`if not anns: continue`), yielding 27 images (43 boxes: 20 `dump truck`, 20 `wheel loader`, 3 `excavator`, and 0 `truck` ground truth).",
        s_body,
    ))
    ds_rows = [
        ["Dataset / Regime", "Images & Boxes", "Categories / Synthetic Transform", "Notes & Leakage Hygiene"],
        ["RF100 PPE (Train)", f"{ds_stats['train_images']} imgs ({ds_stats['train_annotations']} boxes)", "helmet (2116), no-helmet (94), no-vest (741), person (2361), vest (1073)", "Used only for M2/M3 adapter training"],
        ["RF100 Clean (Eval)", f"{ds_stats['eval_images']} imgs ({ds_stats['eval_annotations']} boxes)", "helmet (427), no-helmet (35), no-vest (150), person (455), vest (270)", "Official val+test; 0% train overlap"],
        ["RF100 Small / Site", f"{ds_stats['eval_small_images']} imgs ({ds_stats['eval_small_annotations']} boxes)", "Subset of eval enriched for boxes <32x32 px or >=8 instances", "Disjoint from train"],
        ["Synthetic Low-Light", f"{ds_stats['eval_images']} imgs", "Gamma=2.7, gain=0.50, cool tint, Poisson-Gaussian noise", "Deterministic seed (id+2000); mild effect"],
        ["Synthetic Fog + Blur", f"{ds_stats['eval_images']} imgs", "Koschmieder haze (t=0.48, A=0.87) + 11px directional blur", "Deterministic seed (id+2000); mild effect"],
        ["Synthetic Occl. + Noise", f"{ds_stats['eval_images']} imgs", "3 rectangular occluders + sigma=18 noise + JPEG q=22", "Deterministic seed; primary stressful regime"],
        ["Machinery Check (ZS)", f"{mach_stats['num_images']} imgs ({mach_stats['num_annotations']} boxes)", "keremberke filtered from 91 raw: dump truck (20), wheel loader (20), excavator (3), truck (0)", "Never used in training; small sanity check"],
    ]
    story.append(KeepTogether([
        _styled_table(ds_rows, [1.32 * inch, 1.05 * inch, 2.68 * inch, 1.65 * inch], center_cols={1}),
        Paragraph("Table 1: RF100 PPE splits, synthetic evaluation regimes, and filtered 27-image zero-shot heavy-machinery check.", s_cap),
    ]))

    # Section 5: Failure Analysis (Expanded with Qualitative Figure References)
    story.append(Paragraph("5. Baseline Failure Analysis &amp; Root-Cause Hypotheses", s_h1))
    story.append(Paragraph(
        "Evaluating zero-shot `WeDetect-Base` on RF100 reveals a stark split between positive and absence categories. On clean images, baseline English (`M0-EN`) achieves solid AP@50 on `helmet` (92.68), `person` (83.10), and `vest` (82.61), yet scores near zero on `no-helmet` (0.10 AP@50, 0.03 AP) and `no-vest` (0.19 AP@50, 0.08 AP), resulting in `0.0` Violation F1. "
        "By contrast, native Chinese prompts (`M0-ZH`, 27.15 clean AP) perform similarly to English (`M0-EN`, 27.71 clean AP), indicating that cross-lingual drift is a minor observation on this PPE vocabulary rather than a primary failure mode.",
        s_body,
    ))
    fail_rows = [
        ["RF100 Category / Metric", "M0 Baseline (ZH)", "M0 Baseline (EN)", "Observed Behavior & Hypothesized Cause"],
        ["helmet (AP / AP@50)", f"{m0_zh['clean']['per_class_AP']['helmet']:.2f} / {m0_zh['clean']['per_class_AP50']['helmet']:.2f}", f"{m0_en['clean']['per_class_AP']['helmet']:.2f} / {m0_en['clean']['per_class_AP50']['helmet']:.2f}", "Well detected overall; weaker on tiny distant targets"],
        ["no-helmet (AP / AP@50)", f"{m0_zh['clean']['per_class_AP']['no-helmet']:.2f} / {m0_zh['clean']['per_class_AP50']['no-helmet']:.2f}", f"{m0_en['clean']['per_class_AP']['no-helmet']:.2f} / {m0_en['clean']['per_class_AP50']['no-helmet']:.2f}", "Hypothesis: no learned representation for absence of PPE"],
        ["no-vest (AP / AP@50)", f"{m0_zh['clean']['per_class_AP']['no-vest']:.2f} / {m0_zh['clean']['per_class_AP50']['no-vest']:.2f}", f"{m0_en['clean']['per_class_AP']['no-vest']:.2f} / {m0_en['clean']['per_class_AP50']['no-vest']:.2f}", "Hypothesis: dual-tower matching lacks absence semantics"],
        ["person (AP / AP@50)", f"{m0_zh['clean']['per_class_AP']['person']:.2f} / {m0_zh['clean']['per_class_AP50']['person']:.2f}", f"{m0_en['clean']['per_class_AP']['person']:.2f} / {m0_en['clean']['per_class_AP50']['person']:.2f}", "Strong baseline; degrades under occlusion + noise"],
        ["vest (AP / AP@50)", f"{m0_zh['clean']['per_class_AP']['vest']:.2f} / {m0_zh['clean']['per_class_AP50']['vest']:.2f}", f"{m0_en['clean']['per_class_AP']['vest']:.2f} / {m0_en['clean']['per_class_AP50']['vest']:.2f}", "Detected reasonably zero-shot; localization improved by adapter"],
        ["Clean Mean AP / Viol. F1", f"{m0_zh['clean']['AP']:.2f} / {m0_zh['clean']['violation_f1']:.1f}", f"{m0_en['clean']['AP']:.2f} / {m0_en['clean']['violation_f1']:.1f}", "EN and ZH differ by only 0.56 AP; violation F1 is near zero"],
    ]
    story.append(KeepTogether([
        _styled_table(fail_rows, [1.48 * inch, 1.12 * inch, 1.12 * inch, 2.98 * inch], center_cols={1, 2}, bold_rows={6}),
        Paragraph("Table 2: Per-class zero-shot WeDetect-Base failure audit on RF100 Clean evaluation split (209 images).", s_cap),
    ]))

    fig1 = figures_dir / "ppe_fig1_baseline_failures.png"
    if fig1.exists():
        story.append(KeepTogether([
            _fit_image(fig1, 6.6 * inch, 2.45 * inch),
            Paragraph("Figure 1: (a) Baseline zero-shot AP across PPE classes showing near-zero scores on absence classes; (b) baseline AP across the five evaluation regimes.", s_cap),
        ]))

    story.append(Paragraph("<b>Root-Cause Hypotheses and Qualitative Failure Walkthrough:</b>", s_h2))
    story.append(Paragraph(
        "Our evidence is consistent with the hypothesis that pretrained WeDetect has no learned representation of absence categories (`no-helmet`, `no-vest`) in its shared embedding space; fine-tuning domain prototypes resolves this directly. Because we did not run controlled prompt-variant ablations (e.g., querying `bare head` or `plain shirt`), isolating text-tower negation from visual-prototype absence remains future work. "
        "Qualitative inspection of our before/after visuals (`figures/ppe_hud_*.png`, composite in Figure 5) illustrates each failure regime:",
        s_body,
    ))
    story.append(Paragraph("&bull; <b>Clean (`ppe_hud_clean.png`):</b> Baseline misses all unhelmeted heads and unvested torsos because zero-shot prototypes fail to fire on absence categories.", s_bul))
    story.append(Paragraph("&bull; <b>Low-Light (`ppe_hud_low_light.png`):</b> Baseline detects 3 helmets but misses all 7 workers and 8 `no-vest` instances due to low contrast combined with missing absence prototypes.", s_bul))
    story.append(Paragraph("&bull; <b>Fog + Blur (`ppe_hud_fog_blur.png`):</b> Baseline produces zero detections above threshold as atmospheric veil and directional blur attenuate edge features.", s_bul))
    story.append(Paragraph("&bull; <b>Occlusion + Noise (`ppe_hud_occlusion_noise.png`):</b> Foreground occluder blocks, Gaussian noise, and JPEG artifacts suppress all baseline worker and PPE activations on a multi-worker site.", s_bul))
    story.append(Paragraph("&bull; <b>Heavy Machinery (`ppe_hud_machinery_hazard.png`):</b> Both baseline and SafePPE localize unseen `dump truck` and `wheel loader` instances zero-shot, illustrating preserved open-vocabulary features.", s_bul))

    # Section 6: Proposed Solution
    story.append(Paragraph("6. Proposed Method: WeDetect-SafePPE", s_h1))
    story.append(Paragraph("6.1 CL-Bridge (M1, Negative Ablation on PPE)", s_h2))
    story.append(Paragraph(
        "We first test transferring our cross-lingual alignment module (`src/improved/cl_adapter.py`, Orthogonal Procrustes + offline `Helsinki-NLP/opus-mt-en-zh` translation) to descriptive English PPE prompts (`safety helmet`, `person head without helmet`, etc.). As reported in Section 8, this lowered mean AP by 1.07 on RF100 and did not resolve absence classes, motivating supervised adapter training.",
        s_body,
    ))

    story.append(Paragraph("6.2 Frozen-Backbone PPE-Adapter with OVD Distillation (M2 — Fast Mode)", s_h2))
    story.append(Paragraph(
        f"Inspired by SL-HOI's frozen-foundation strategy and WeDetect's embedding-alignment warning, we freeze 100% of `ConvNeXt-Base`, `CSPRepBiFPAN`, and base head BatchNorm statistics, training only <b>{hist['n_trainable_params']:,} parameters ({100.0 * hist['n_trainable_params'] / hist['n_base_params']:.2f}% of base)</b>: "
        "(1) GroupNorm-SE FPN residual adapters (`vis_adapters` at P3/P4/P5); "
        "(2) zero-initialized 1x1 bottleneck adapters (`emb_adapters`) on 768-D region embeddings; "
        "(3) learnable 5x768 PPE prototypes (`ppe_prototypes`) with per-level scale/bias offsets; and "
        "(4) zero-initialized DFL regression residuals (`reg_deltas`). "
        "We train on the 997 RF100 images with 50% horizontal flips, 40% online synthetic corruptions, and a rule-based 3-branch photometric pre-processor (low-light bilateral denoise + gamma lift for luminance &lt; 55; gentle Dark Channel Prior dehazing `omega=0.62` for dark p10 &gt; 78 and std &lt; 48; bilateral denoise for Immerkaer noise sigma &gt; 9.0), optimizing:",
        s_body,
    ))
    story.append(Paragraph("L_SafePPE = L_TAL_BCE + 7.5 * L_CIoU + 0.40 * (1 - cos(E_adapt_768D, E_frozen_clean_768D))", s_eq))
    story.append(Paragraph(
        "At inference, concatenating `W_unified = [P_PPE || W_OVD_machinery]` enables detecting both adapted PPE classes and unseen heavy machinery in a single forward pass.",
        s_body,
    ))

    story.append(Paragraph("6.3 Scale-Gated SA-WBF (M3 — Full Mode) &amp; Qualitative Safe-HOI HUD", s_h2))
    story.append(Paragraph(
        "In `M3`, we batch the global `640x640` frame with a 2x2 overlapping tile grid (22% overlap), keeping global detections intact while injecting tile detections smaller than 6.5% of image area via Weighted Box Fusion. "
        "Separately, `src/improved/safe_hoi.py` provides a <b>qualitative demonstration</b> HUD: mapping `helmet`/`no-helmet` to each worker's upper 40% head ROI and `vest`/`no-vest` to the 14%-80% torso ROI, checking worker foot-points against a hard-coded floor exclusion polygon, and drawing proximity lines when edge distance divided by worker height falls below 1.25. Because neither dataset includes ground-truth zones or 3D distances, Safe-HOI is evaluated qualitatively only.",
        s_body,
    ))

    # Section 7: Implementation Details
    story.append(Paragraph("7. Implementation Details", s_h1))
    story.append(Paragraph(
        "All experiments ran on a single Google Colab Tesla T4 GPU (`seed=42`, FP16 AMP, AdamW `lr=1.5e-3`, cosine schedule, batch size 8, 14 epochs, ~4 minutes training). "
        "Trained adapter weights (`checkpoints/ppe_adapter.pth`, 11.3 MB) are stored in GitHub alongside the Gradio demo (`src/demo/ppe_safety_app.py`). All metrics use official `pycocotools.COCOeval`. Violation F1 evaluates `no-helmet` and `no-vest` box detections only (IoU &gt;= 0.45, score &gt;= 0.30).",
        s_body,
    ))

    # Section 8: Experiments, Honest Ablation & Retention Table
    story.append(PageBreak())
    story.append(Paragraph("8. Experiments, Ablations &amp; Retention Analysis", s_h1))
    ab_rows = [
        ["Model / Variant", "Clean", "Small /\nSite", "Low-\nLight", "Fog +\nBlur", "Occl. +\nNoise", "Mean\n5-Reg.", "Viol.\nF1", "FPS"],
        ["Ref: Zero-Shot (ZH)", f"{m0_zh['clean']['AP']:.2f}", f"{m0_zh['small_site']['AP']:.2f}", f"{m0_zh['low_light']['AP']:.2f}", f"{m0_zh['fog_blur']['AP']:.2f}", f"{m0_zh['occlusion_noise']['AP']:.2f}", f"{mean_zh:.2f}", f"{m0_zh['clean']['violation_f1']:.1f}", f"{m0_zh['clean']['fps']:.1f}"],
        ["M0: Baseline (EN)", f"{m0_en['clean']['AP']:.2f}", f"{m0_en['small_site']['AP']:.2f}", f"{m0_en['low_light']['AP']:.2f}", f"{m0_en['fog_blur']['AP']:.2f}", f"{m0_en['occlusion_noise']['AP']:.2f}", f"{mean_en:.2f}", f"{m0_en['clean']['violation_f1']:.1f}", f"{m0_en['clean']['fps']:.1f}"],
        ["M1: + CL-Bridge", f"{m1_cl['clean']['AP']:.2f}", f"{m1_cl['small_site']['AP']:.2f}", f"{m1_cl['low_light']['AP']:.2f}", f"{m1_cl['fog_blur']['AP']:.2f}", f"{m1_cl['occlusion_noise']['AP']:.2f}", f"{mean_cl:.2f}", f"{m1_cl['clean']['violation_f1']:.1f}", f"{m1_cl['clean']['fps']:.1f}"],
        ["M2: SafePPE Fast", f"{m2_fast['clean']['AP']:.2f}", f"{m2_fast['small_site']['AP']:.2f}", f"{m2_fast['low_light']['AP']:.2f}", f"{m2_fast['fog_blur']['AP']:.2f}", f"{m2_fast['occlusion_noise']['AP']:.2f}", f"{mean_fast:.2f}", f"{m2_fast['clean']['violation_f1']:.1f}", f"{m2_fast['clean']['fps']:.1f}"],
        ["M3: SafePPE Full", f"{m3_full['clean']['AP']:.2f}", f"{m3_full['small_site']['AP']:.2f}", f"{m3_full['low_light']['AP']:.2f}", f"{m3_full['fog_blur']['AP']:.2f}", f"{m3_full['occlusion_noise']['AP']:.2f}", f"{mean_full:.2f}", f"{m3_full['clean']['violation_f1']:.1f}", f"{m3_full['clean']['fps']:.1f}"],
        ["Delta (M2 vs. M0 EN)", f"{d_m2_clean:+.2f}", f"{m2_fast['small_site']['AP']-m0_en['small_site']['AP']:+.2f}", f"{m2_fast['low_light']['AP']-m0_en['low_light']['AP']:+.2f}", f"{m2_fast['fog_blur']['AP']-m0_en['fog_blur']['AP']:+.2f}", f"{d_m2_occ:+.2f}", f"{d_m2_mean:+.2f}", f"{d_m2_vf1:+.1f} pts", "-5.1"],
        ["Delta (M3 vs. M0 EN)", f"{d_m3_clean:+.2f}", f"{m3_full['small_site']['AP']-m0_en['small_site']['AP']:+.2f}", f"{m3_full['low_light']['AP']-m0_en['low_light']['AP']:+.2f}", f"{m3_full['fog_blur']['AP']-m0_en['fog_blur']['AP']:+.2f}", f"{d_m3_occ:+.2f}", f"{d_m3_mean:+.2f}", f"{d_m3_vf1:+.1f} pts", "-12.7"],
    ]
    story.append(KeepTogether([
        _styled_table(ab_rows, [1.46 * inch, 0.58 * inch, 0.58 * inch, 0.58 * inch, 0.58 * inch, 0.58 * inch, 0.58 * inch, 0.64 * inch, 0.52 * inch], center_cols={1,2,3,4,5,6,7,8}, bold_rows={4, 5, 6, 7}, highlight_rows={4}),
        Paragraph("Table 3: Five-regime PPE ablation (COCO mAP@[.50:.95] %), Violation F1 (no-helmet + no-vest detection only), and T4 FPS.", s_cap),
    ]))

    story.append(Paragraph("<b>Honest Ablation Findings:</b>", s_h2))
    story.append(Paragraph(
        f"&bull; <b>M1 (+ CL-Bridge) did not help:</b> It lowered 5-regime mean AP by <b>{d_m1_mean:.2f}</b> ({mean_en:.2f} -&gt; {mean_cl:.2f}) and kept Violation F1 at 0.0, confirming that prompt translation cannot resolve missing-PPE absence categories.",
        s_bul,
    ))
    story.append(Paragraph(
        f"&bull; <b>M2 (SafePPE Fast) drives the main gain (bundled):</b> M2 raises mean AP by <b>{d_m2_mean:+.2f}</b> ({mean_en:.2f} -&gt; {mean_fast:.2f}) and Violation F1 by <b>{d_m2_vf1:+.1f} points</b> (0.0 -&gt; 68.0) at {m2_fast['clean']['fps']:.1f} FPS. Because M2 bundles the adapter, stress augmentation, OVD distillation, and photometric pre-processor together, their individual contributions are not isolated in this run.",
        s_bul,
    ))
    story.append(Paragraph(
        f"&bull; <b>M3 (SafePPE Full, +SA-WBF) trades speed for violation recall:</b> Relative to M2, M3 slightly lowers clean AP ({m2_fast['clean']['AP']:.2f} -&gt; {m3_full['clean']['AP']:.2f}) and is <b>{slowdown_m3:.1f}x slower</b> ({m2_fast['clean']['fps']:.1f} -&gt; {m3_full['clean']['fps']:.1f} FPS), but improves clean Violation F1 from 68.0 to 70.3 (+2.3 points) and raises low-light `AP_s` by <b>+{ll_m3_vs_m2_pct:.0f}%</b> ({ll_aps_m2:.2f} -&gt; {ll_aps_m3:.2f}; {ll_m3_vs_m0_mult:.1f}x over baseline EN {ll_aps_m0:.2f}).",
        s_bul,
    ))

    # Relative Corruption Retention Table
    ret_rows = [
        ["Model", "Clean AP (Ref)", "Small / Site", "Low-Light", "Fog + Blur", "Occlusion + Noise"],
        ["M0: Baseline WeDetect (EN)", f"{m0_en['clean']['AP']:.2f}", f"{_ret(m0_en, 'small_site'):.1f}%", f"{_ret(m0_en, 'low_light'):.1f}%", f"{_ret(m0_en, 'fog_blur'):.1f}%", f"{_ret(m0_en, 'occlusion_noise'):.1f}%"],
        ["M2: SafePPE Fast", f"{m2_fast['clean']['AP']:.2f}", f"{_ret(m2_fast, 'small_site'):.1f}%", f"{_ret(m2_fast, 'low_light'):.1f}%", f"{_ret(m2_fast, 'fog_blur'):.1f}%", f"{_ret(m2_fast, 'occlusion_noise'):.1f}%"],
        ["M3: SafePPE Full (+SA-WBF)", f"{m3_full['clean']['AP']:.2f}", f"{_ret(m3_full, 'small_site'):.1f}%", f"{_ret(m3_full, 'low_light'):.1f}%", f"{_ret(m3_full, 'fog_blur'):.1f}%", f"{_ret(m3_full, 'occlusion_noise'):.1f}%"],
    ]
    story.append(KeepTogether([
        _styled_table(ret_rows, [1.85 * inch, 0.95 * inch, 0.95 * inch, 0.95 * inch, 0.95 * inch, 1.05 * inch], center_cols={1,2,3,4,5}),
        Paragraph("Table 4: Relative AP retention (Retention = regime_AP / clean_AP * 100). Retention is comparable across models; synthetic low-light and fog barely degraded the baseline, leaving occlusion+noise (~79%) as the only meaningfully stressful regime.", s_cap),
    ]))

    for fname, cap, mh in [
        ("ppe_fig2_ablation_regimes.png", "Figure 2: Five-regime COCO mAP ablation comparing M0 (Baseline EN), M1 (+CL-Bridge), M2 (SafePPE Fast), and M3 (SafePPE Full).", 2.65 * inch),
        ("ppe_fig3_per_class_and_machinery.png", "Figure 3: (a) Per-class clean AP@50 showing domain-adaptation gains on no-helmet and no-vest; (b) Violation F1 and 27-image zero-shot heavy-machinery AP@50 check.", 2.45 * inch),
        ("ppe_fig4_training_and_pareto.png", "Figure 4: (a) SafePPE training loss curves over 14 epochs; (b) Accuracy-latency operating points on Tesla T4 GPU.", 2.40 * inch),
    ]:
        p = figures_dir / fname
        if p.exists():
            story.append(KeepTogether([_fit_image(p, 6.6 * inch, mh), Paragraph(cap, s_cap)]))

    story.append(Paragraph("8.1 Cross-Domain Zero-Shot Heavy Machinery Check", s_h2))
    story.append(Paragraph(
        f"On the 27-image `keremberke` heavy-machinery subset (43 boxes; `truck` has 0 ground-truth boxes so its 0.0 AP is a no-GT artifact excluded from the 3-class mean), zero-shot mAP changes from <b>{mach['baseline_en']['AP']:.2f}</b> to <b>{mach['safeppe_ovd']['AP']:.2f}</b> (AP@50: {mach['baseline_en']['AP50']:.2f} -&gt; {mach['safeppe_ovd']['AP50']:.2f}). "
        f"Per-class AP changes are mixed: `dump truck` ({mb_pc['dump truck']:.2f} -&gt; {ms_pc['dump truck']:.2f}, {d_dump:+.2f}, n=20), `excavator` ({mb_pc['excavator']:.2f} -&gt; {ms_pc['excavator']:.2f}, {d_exc:+.2f}, n=3), and `wheel loader` ({mb_pc['wheel loader']:.2f} -&gt; {ms_pc['wheel loader']:.2f}, {d_whl:+.2f}, n=20). "
        f"This suggests broad preservation of open-vocabulary machinery features, though the small sample size precludes strong claims on individual machinery classes.",
        s_body,
    ))

    fig5 = figures_dir / "ppe_fig5_surveillance_hud_grid.png"
    if fig5.exists():
        story.append(PageBreak())
        story.append(Paragraph("Qualitative Surveillance HUD Comparisons (Safe-HOI Demonstration)", s_h2))
        story.append(_fit_image(fig5, 6.6 * inch, 7.35 * inch))
        story.append(Paragraph("Figure 5: Qualitative Safe-HOI HUD comparisons (Left: M0 Baseline EN; Right: M3 SafePPE Full) across Low-Light, Occlusion+Noise, Clean RF100, and unseen Heavy Machinery. Exclusion-zone polygons and proximity lines are qualitative demonstrations without ground-truth labels.", s_cap))

    # Section 9: Discussion, Statistical Caveats & Limitations
    story.append(Paragraph("9. Discussion, Statistical Caveats &amp; Limitations", s_h1))
    story.append(Paragraph(
        "&bull; <b>Domain Adaptation vs. Robustness:</b> Table 4 demonstrates that M2 and M3 achieve higher absolute AP across all regimes, but their relative corruption retention matches the baseline (`79.6%` / `78.6%` vs. `79.0%` on occlusion+noise; `94.0%` / `94.7%` vs. `95.1%` on low-light; `96.0%` / `96.3%` vs. `94.4%` on fog+blur). Thus, the improvement is primarily supervised domain adaptation on `no-helmet` and `no-vest` rather than a general robustness gain.",
        s_bul,
    ))
    story.append(Paragraph(
        "&bull; <b>Statistical Caveats:</b> Several metrics rely on small sample counts: `no-helmet` has only <b>35 evaluation instances</b> (94 in training), and the cross-domain machinery check contains <b>27 images</b> with only <b>3 excavator</b> boxes and <b>0 truck</b> ground truth. All runs use a single random seed (`seed=42`) without bootstrap confidence intervals; exact point estimates on low-count classes therefore carry substantial variance.",
        s_bul,
    ))
    story.append(Paragraph(
        "&bull; <b>Missing Baselines &amp; Un-isolated Components:</b> M2 bundles four modifications (adapter, stress augmentation, OVD distillation, and photometric pre-processor) without individual sub-ablations, and we did not evaluate a plain fine-tuned closed-set baseline (e.g., YOLOv8/YOLOv11 or WeDetect fine-tuned without `L_ovd`). Additionally, `Safe-HOI` exclusion zones and 2D proximity thresholds are qualitative demonstrations lacking ground-truth evaluation, and monocular 2D distance cannot resolve depth overlap.",
        s_bul,
    ))

    # Section 10: Conclusion & Future Work
    story.append(Paragraph("10. Conclusion &amp; Future Work", s_h1))
    story.append(Paragraph(
        f"We reproduced `WeDetect-Base` (CVPR 2026) and evaluated its limitations on factory PPE monitoring. Zero-shot WeDetect fails on absence classes (`no-helmet`, `no-vest`, 0.0 Violation F1) and degrades under occlusion+noise (`79.0%` retention). "
        f"Training a frozen-backbone adapter (2.64% trainable parameters) with OVD distillation lifts 5-regime mean AP from {mean_en:.2f} to {mean_fast:.2f} (`M2 Fast`, {m2_fast['clean']['fps']:.1f} FPS) and Violation F1 from 0.0 to 68.0 (`M2`) / 70.3 (`M3`), while maintaining 3-class zero-shot machinery mAP near baseline ({mach['baseline_en']['AP']:.2f} -&gt; {mach['safeppe_ovd']['AP']:.2f}) on a 27-image check. "
        "Future work should: (1) isolate each M2 component and compare against a plain fine-tuned baseline without distillation; (2) run controlled prompt-variant ablations to separate text-tower negation from visual absence; (3) train and test on larger PPE benchmarks (e.g., SH17) with multi-seed confidence intervals; and (4) replace 2D proximity heuristics with monocular depth or calibrated homography.",
        s_body,
    ))

    story.append(Paragraph("References", s_h1))
    refs = [
        "[1] S. Fu, Y. Su, F. Rao, J. Lyu, X. Xie, and W.-S. Zheng, \"WeDetect: Fast Open-Vocabulary Object Detection as Retrieval,\" in Proc. IEEE/CVF CVPR, 2026. (arXiv:2512.12309).",
        "[2] I. Robinson et al. (Roboflow), \"RF-DETR: Neural Architecture Search for Real-Time Detection Transformers,\" in Proc. ICLR, 2026. (arXiv:2511.09554).",
        "[3] C. Sun, D. Liao, and C. Ding, \"Streamlined Open-Vocabulary Human-Object Interaction Detection (SL-HOI),\" in Proc. IEEE/CVF CVPR, 2026. (arXiv:2603.27500).",
        "[4] T. Cheng et al., \"YOLO-World: Real-Time Open-Vocabulary Object Detection,\" in Proc. IEEE/CVF CVPR, 2024.",
        "[5] S. Liu et al., \"Grounding DINO: Marrying DINO with Grounded Pre-Training for Open-Set Object Detection,\" in Proc. ECCV, 2024.",
        "[6] A. Radford et al., \"Learning Transferable Visual Models From Natural Language Supervision (CLIP),\" in Proc. ICML, 2021.",
        "[7] F. Ciaglia et al. (Roboflow), \"Roboflow 100 (RF100): A Rich, Multi-Domain Object Detection Benchmark,\" arXiv:2211.13523, 2022.",
        "[8] K. Berke, \"Construction Safety Object Detection Dataset,\" Hugging Face Hub (CC BY 4.0), 2023.",
        "[9] R. Solovyev, W. Wang, and T. Gabruseva, \"Weighted Boxes Fusion,\" Image and Vision Computing, vol. 107, 2021.",
        "[10] K. He, J. Sun, and X. Tang, \"Single Image Haze Removal Using Dark Channel Prior,\" in Proc. IEEE/CVF CVPR, 2009.",
    ]
    for r in refs:
        story.append(Paragraph(r, ParagraphStyle("PRef", parent=s_body, fontSize=7.6, leading=9.6, leftIndent=14, firstLineIndent=-14, spaceAfter=1.4)))

    story = [
        Paragraph(re.sub(r"`([^`]+)`", r'<font name="Courier" size="8.1">\1</font>', item.text), item.style)
        if isinstance(item, Paragraph) and "`" in item.text
        else item
        for item in story
    ]

    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    print(f"[PPE-Report] Built PDF report: {out_pdf} ({out_pdf.stat().st_size / 1e3:.1f} KB)")
    return out_pdf


if __name__ == "__main__":
    build_ppe_report_pdf()
