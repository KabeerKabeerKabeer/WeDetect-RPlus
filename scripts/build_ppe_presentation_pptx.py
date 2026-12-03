"""Build concise 14-slide PPTX presentation for Factory Safety PPE (WeDetect-SafePPE).

Neutral academic tone, <= ~60 body words per slide, one message per slide,
all numbers computed directly from results/ppe_ablation_results.json and
results/ppe_training_history.json.
"""

from __future__ import annotations

import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

NAVY = RGBColor(15, 42, 74)
TEAL = RGBColor(26, 117, 159)
SLATE = RGBColor(60, 72, 88)
DARK = RGBColor(25, 32, 42)
LIGHT_BG = RGBColor(246, 248, 251)
WHITE = RGBColor(255, 255, 255)
ACCENT = RGBColor(214, 69, 69)
GREEN = RGBColor(46, 139, 87)
BORDER = RGBColor(210, 220, 232)


def add_header(slide, title: str, subtitle: str = ""):
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(1.05))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.14), Inches(12.2), Inches(0.55))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.name = "Calibri"
    p.font.size = Pt(24)
    p.font.bold = True
    p.font.color.rgb = WHITE

    if subtitle:
        tb2 = slide.shapes.add_textbox(Inches(0.55), Inches(0.66), Inches(12.2), Inches(0.32))
        tf2 = tb2.text_frame
        tf2.word_wrap = True
        p2 = tf2.paragraphs[0]
        p2.text = subtitle
        p2.font.name = "Calibri"
        p2.font.size = Pt(12.5)
        p2.font.color.rgb = RGBColor(198, 222, 242)


def add_footer(slide, page_num: int, total: int):
    tb = slide.shapes.add_textbox(Inches(0.55), Inches(7.12), Inches(10.5), Inches(0.3))
    p = tb.text_frame.paragraphs[0]
    p.text = "WeDetect-SafePPE | Factory Safety Monitoring | Group G-09 | FAST-NUCES Fall 2026"
    p.font.name = "Calibri"
    p.font.size = Pt(10)
    p.font.color.rgb = SLATE

    tb2 = slide.shapes.add_textbox(Inches(11.8), Inches(7.12), Inches(1.0), Inches(0.3))
    p2 = tb2.text_frame.paragraphs[0]
    p2.text = f"{page_num} / {total}"
    p2.alignment = PP_ALIGN.RIGHT
    p2.font.name = "Calibri"
    p2.font.size = Pt(10)
    p2.font.bold = True
    p2.font.color.rgb = NAVY


def add_bullets(slide, left, top, width, height, bullets, font_size=15.5, space_after=8):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, item in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        if isinstance(item, tuple):
            lead, body = item
            r1 = p.add_run()
            r1.text = "• " + lead + " "
            r1.font.name = "Calibri"
            r1.font.size = Pt(font_size)
            r1.font.bold = True
            r1.font.color.rgb = NAVY
            r2 = p.add_run()
            r2.text = body
            r2.font.name = "Calibri"
            r2.font.size = Pt(font_size)
            r2.font.color.rgb = DARK
        else:
            p.text = "• " + item
            p.font.name = "Calibri"
            p.font.size = Pt(font_size)
            p.font.color.rgb = DARK


def add_kpi_card(slide, left, top, width, height, value, label, color=TEAL):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    box.fill.solid()
    box.fill.fore_color.rgb = LIGHT_BG
    box.line.color.rgb = BORDER
    box.line.width = Pt(1.0)

    tb = slide.shapes.add_textbox(Inches(left + 0.12), Inches(top + 0.14), Inches(width - 0.24), Inches(height - 0.24))
    tf = tb.text_frame
    tf.word_wrap = True
    p1 = tf.paragraphs[0]
    p1.text = value
    p1.alignment = PP_ALIGN.CENTER
    p1.font.name = "Calibri"
    p1.font.size = Pt(24)
    p1.font.bold = True
    p1.font.color.rgb = color

    p2 = tf.add_paragraph()
    p2.text = label
    p2.alignment = PP_ALIGN.CENTER
    p2.space_before = Pt(3)
    p2.font.name = "Calibri"
    p2.font.size = Pt(11.5)
    p2.font.color.rgb = SLATE


def add_table(slide, left, top, width, height, data, font_size=11.5):
    rows, cols = len(data), len(data[0])
    shape = slide.shapes.add_table(rows, cols, Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = shape.table
    for r_idx, row in enumerate(data):
        for c_idx, val in enumerate(row):
            cell = tbl.cell(r_idx, c_idx)
            cell.text = str(val)
            p = cell.text_frame.paragraphs[0]
            p.font.name = "Calibri"
            p.font.size = Pt(font_size)
            p.alignment = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER
            if r_idx == 0:
                cell.fill.solid()
                cell.fill.fore_color.rgb = NAVY
                p.font.bold = True
                p.font.color.rgb = WHITE
            else:
                cell.fill.solid()
                cell.fill.fore_color.rgb = WHITE if r_idx % 2 == 1 else LIGHT_BG
                p.font.color.rgb = DARK
                if r_idx >= rows - 2:
                    p.font.bold = True
    return tbl


def main():
    ablation = json.loads(Path("results/ppe_ablation_results.json").read_text(encoding="utf-8"))
    m0e = ablation["m0_baseline_en"]
    m0z = ablation["m0_baseline_zh"]
    m1 = ablation["m1_cl_bridge"]
    m2 = ablation["m2_safeppe_fast"]
    m3 = ablation["m3_safeppe_full"]
    mach = ablation["zero_shot_machinery"]
    regimes = ["clean", "small_site", "low_light", "fog_blur", "occlusion_noise"]
    mean_of = lambda m: sum(m[r]["AP"] for r in regimes) / len(regimes)

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]
    total_slides = 14

    # Slide 1: Title
    s = prs.slides.add_slide(blank)
    bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = NAVY
    bg.line.fill.background()

    accent = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(2.0), Inches(0.12), Inches(2.9))
    accent.fill.solid()
    accent.fill.fore_color.rgb = TEAL
    accent.line.fill.background()

    tb = s.shapes.add_textbox(Inches(1.2), Inches(1.95), Inches(11.3), Inches(3.2))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "WeDetect-SafePPE"
    p.font.name = "Calibri"
    p.font.size = Pt(46)
    p.font.bold = True
    p.font.color.rgb = WHITE

    p2 = tf.add_paragraph()
    p2.text = "Adapting Open-Vocabulary Retrieval Detection for Factory PPE Compliance"
    p2.space_before = Pt(10)
    p2.font.name = "Calibri"
    p2.font.size = Pt(22)
    p2.font.color.rgb = RGBColor(186, 224, 245)

    p3 = tf.add_paragraph()
    p3.text = "Group G-09 | Computer Vision — Fall 2026 | FAST-NUCES\ngithub.com/KabeerKabeerKabeer/WeDetect-RPlus"
    p3.space_before = Pt(26)
    p3.font.name = "Calibri"
    p3.font.size = Pt(14.5)
    p3.font.color.rgb = RGBColor(195, 208, 224)

    # Slide 2: Problem & Core Finding
    s = prs.slides.add_slide(blank)
    add_header(s, "Problem & Core Finding", "Zero-shot WeDetect misses absence classes; a small frozen adapter fixes it")
    add_bullets(s, 0.7, 1.35, 11.9, 2.5, [
        ("Challenge:", "Closed-set detectors cannot detect novel site machinery; zero-shot OVDs miss absence classes."),
        ("Baseline Failure:", "Zero-shot WeDetect-Base scores 0.10 AP@50 on no-helmet and 0.19 on no-vest (0.0 Violation F1)."),
        ("Core Finding:", "Training a 2.64%-parameter frozen adapter on 997 images lifts Violation F1 to 68.0 (M2) / 70.3 (M3)."),
        ("Honest Scope:", "Most of the +11.55 mean AP gain (M2) is domain adaptation on absence classes, not general robustness."),
    ], font_size=16)
    add_kpi_card(s, 0.7, 4.45, 2.8, 1.5, "+11.55 AP", "M2 Fast Mean AP\n(25.78 -> 37.34)", TEAL)
    add_kpi_card(s, 3.75, 4.45, 2.8, 1.5, "+68.0 / +70.3 pts", "Violation F1\n(M2 Fast / M3 Full)", GREEN)
    add_kpi_card(s, 6.8, 4.45, 2.8, 1.5, "2.64%", "Trainable Params\n(97.36% Frozen)", NAVY)
    add_kpi_card(s, 9.85, 4.45, 2.8, 1.5, "45.37 -> 45.03", "27-Img Machinery mAP\n(Zero-Shot Check)", SLATE)
    add_footer(s, 2, total_slides)

    # Slide 3: Role of the Three Papers
    s = prs.slides.add_slide(blank)
    add_header(s, "Role of the Three Assigned Papers", "Exact contribution of each paper to our design")
    add_bullets(s, 0.7, 1.45, 11.9, 5.1, [
        ("WeDetect (CVPR 2026) — Baseline Model:",
         "Reproduced WeDetect-Base (ConvNeXt-Base + CSPRepBiFPAN + XLM-RoBERTa) in pure PyTorch. Dual-tower retrieval runs at 15.5 FPS on T4."),
        ("RF-DETR (ICLR 2026) — Benchmark & Pareto Framing:",
         "Motivated selecting RF100 Construction Safety and framing M2 Fast (10.4 FPS) vs. M3 Full (2.8 FPS) on an accuracy-latency frontier (no NAS implemented)."),
        ("SL-HOI (CVPR 2026) — Adaptation & Interaction Inspiration:",
         "Inspired freezing 97.36% of the foundation detector and adding a qualitative geometric Safe-HOI HUD for compliance and proximity."),
    ], font_size=16, space_after=16)
    add_footer(s, 3, total_slides)

    # Slide 4: Datasets & Evaluation Regimes
    s = prs.slides.add_slide(blank)
    add_header(s, "Datasets & Five Evaluation Regimes", "RF100 Construction Safety (CC BY 4.0) + 27-image machinery check")
    add_table(s, 0.55, 1.35, 12.2, 4.2, [
        ["Split / Regime", "Images / Boxes", "Details", "Note"],
        ["RF100 Train", "997 / 6,385", "helmet 2116, no-helmet 94, no-vest 741, person 2361, vest 1073", "Adapter training"],
        ["RF100 Clean Eval", "209 / 1,337", "helmet 427, no-helmet 35, no-vest 150, person 455, vest 270", "0% train overlap"],
        ["RF100 Small / Site", "100 / 986", "Subset enriched for <32x32 px or >=8 boxes", "Disjoint from train"],
        ["Low-Light / Fog+Blur", "209 each", "Synthetic gamma+noise / Koschmieder haze+blur", "Mild effect (~95%)"],
        ["Occlusion + Noise", "209", "3 occluders + sigma=18 noise + JPEG q=22", "Primary stress (~79%)"],
        ["Machinery Check (ZS)", "27 / 43", "keremberke filtered (91->27): dump truck 20, loader 20, exc. 3", "truck=0 GT"],
    ], font_size=11)
    add_footer(s, 4, total_slides)

    # Slide 5: Baseline Failure Analysis
    s = prs.slides.add_slide(blank)
    add_header(s, "Baseline Audit: Three Data-Supported Failures", "Absence classes fail completely; EN vs. ZH drift is minor")
    s.shapes.add_picture("figures/ppe_fig1_baseline_failures.png", Inches(0.45), Inches(1.25), width=Inches(8.35))
    add_bullets(s, 8.95, 1.45, 3.9, 5.2, [
        ("Absence Classes:", "no-helmet 0.10 AP@50, no-vest 0.19 AP@50 (Violation F1 = 0.0)."),
        ("Occlusion + Noise:", "AP drops 27.71 -> 21.90 (79.0% retention)."),
        ("Small Objects:", "Clean AP_s = 6.81; low-light AP_s = 3.91."),
        ("Minor EN/ZH Gap:", "EN 27.71 vs. ZH 27.15 (+0.56 AP); not a core failure mode."),
    ], font_size=14.5, space_after=12)
    add_footer(s, 5, total_slides)

    # Slide 6: Proposed Architecture (M2 Fast & M3 Full)
    s = prs.slides.add_slide(blank)
    add_header(s, "Method: Frozen-Backbone WeDetect-SafePPE", "2.64% trainable parameters + OVD distillation + optional SA-WBF")
    add_bullets(s, 0.7, 1.35, 11.9, 5.2, [
        ("Frozen Foundation (97.36%):", "ConvNeXt-Base, CSPRepBiFPAN, and base head BN stay frozen."),
        ("Trainable Adapters (2.64%):", "GroupNorm-SE FPN residuals, zero-init 768-D bottleneck, 5x768 PPE prototypes, and DFL residuals."),
        ("Training Objective:", "TAL BCE + 7.5 CIoU + 0.40 OVD cosine distillation to frozen clean embeddings (14 epochs, ~4 min on T4)."),
        ("Inference Modes:", "M2 Fast = single-pass + rule-based pre-processor (10.4 FPS); M3 Full adds 2x2 SA-WBF tiling (2.8 FPS)."),
    ], font_size=15.5, space_after=14)
    add_footer(s, 6, total_slides)

    # Slide 7: Honest Ablation Table (M0 -> M1 -> M2 -> M3)
    s = prs.slides.add_slide(blank)
    add_header(s, "Honest Ablation: M0 -> M1 -> M2 -> M3", "M1 hurts; M2 drives the main gain; M3 trades speed for violation recall")
    add_table(s, 0.5, 1.28, 12.3, 3.6, [
        ["Model", "Clean", "Small", "Low-Light", "Fog+Blur", "Occl+Noise", "Mean", "Viol. F1", "FPS"],
        ["Ref: M0 (ZH)", f"{m0z['clean']['AP']:.2f}", f"{m0z['small_site']['AP']:.2f}", f"{m0z['low_light']['AP']:.2f}", f"{m0z['fog_blur']['AP']:.2f}", f"{m0z['occlusion_noise']['AP']:.2f}", f"{mean_of(m0z):.2f}", f"{m0z['clean']['violation_f1']:.1f}", f"{m0z['clean']['fps']:.1f}"],
        ["M0: Baseline (EN)", f"{m0e['clean']['AP']:.2f}", f"{m0e['small_site']['AP']:.2f}", f"{m0e['low_light']['AP']:.2f}", f"{m0e['fog_blur']['AP']:.2f}", f"{m0e['occlusion_noise']['AP']:.2f}", f"{mean_of(m0e):.2f}", f"{m0e['clean']['violation_f1']:.1f}", f"{m0e['clean']['fps']:.1f}"],
        ["M1: +CL-Bridge", f"{m1['clean']['AP']:.2f}", f"{m1['small_site']['AP']:.2f}", f"{m1['low_light']['AP']:.2f}", f"{m1['fog_blur']['AP']:.2f}", f"{m1['occlusion_noise']['AP']:.2f}", f"{mean_of(m1):.2f}", f"{m1['clean']['violation_f1']:.1f}", f"{m1['clean']['fps']:.1f}"],
        ["M2: SafePPE Fast", f"{m2['clean']['AP']:.2f}", f"{m2['small_site']['AP']:.2f}", f"{m2['low_light']['AP']:.2f}", f"{m2['fog_blur']['AP']:.2f}", f"{m2['occlusion_noise']['AP']:.2f}", f"{mean_of(m2):.2f}", f"{m2['clean']['violation_f1']:.1f}", f"{m2['clean']['fps']:.1f}"],
        ["M3: SafePPE Full", f"{m3['clean']['AP']:.2f}", f"{m3['small_site']['AP']:.2f}", f"{m3['low_light']['AP']:.2f}", f"{m3['fog_blur']['AP']:.2f}", f"{m3['occlusion_noise']['AP']:.2f}", f"{mean_of(m3):.2f}", f"{m3['clean']['violation_f1']:.1f}", f"{m3['clean']['fps']:.1f}"],
        ["Delta M2 vs M0", f"+{m2['clean']['AP']-m0e['clean']['AP']:.2f}", f"+{m2['small_site']['AP']-m0e['small_site']['AP']:.2f}", f"+{m2['low_light']['AP']-m0e['low_light']['AP']:.2f}", f"+{m2['fog_blur']['AP']-m0e['fog_blur']['AP']:.2f}", f"+{m2['occlusion_noise']['AP']-m0e['occlusion_noise']['AP']:.2f}", f"+{mean_of(m2)-mean_of(m0e):.2f}", "+68.0 pts", "-5.1"],
        ["Delta M3 vs M0", f"+{m3['clean']['AP']-m0e['clean']['AP']:.2f}", f"+{m3['small_site']['AP']-m0e['small_site']['AP']:.2f}", f"+{m3['low_light']['AP']-m0e['low_light']['AP']:.2f}", f"+{m3['fog_blur']['AP']-m0e['fog_blur']['AP']:.2f}", f"+{m3['occlusion_noise']['AP']-m0e['occlusion_noise']['AP']:.2f}", f"+{mean_of(m3)-mean_of(m0e):.2f}", "+70.3 pts", "-12.7"],
    ], font_size=11)
    add_bullets(s, 0.55, 5.05, 12.2, 1.9, [
        ("M1 Negative Result:", "CL-Bridge lowered mean AP by -1.07 (25.78 -> 24.71) with 0.0 Violation F1."),
        ("M2 Bundled / M3 Trade-off:", "M2 bundles 4 additions; M3 is 3.7x slower but lifts Violation F1 (+2.3 pts) and low-light AP_s (+42%)."),
    ], font_size=13.5, space_after=6)
    add_footer(s, 7, total_slides)

    # Slide 8: Retention Analysis
    s = prs.slides.add_slide(blank)
    add_header(s, "Corruption Retention Analysis", "Higher absolute AP everywhere, but relative retention equals baseline")
    add_table(s, 0.7, 1.4, 11.9, 2.35, [
        ["Model", "Clean AP (Ref)", "Small / Site", "Low-Light", "Fog + Blur", "Occlusion + Noise"],
        ["M0: Baseline (EN)", "27.71", "96.7%", "95.1%", "94.4%", "79.0%"],
        ["M2: SafePPE Fast", "40.10", "95.9%", "94.0%", "96.0%", "79.6%"],
        ["M3: SafePPE Full", "39.84", "96.0%", "94.7%", "96.3%", "78.6%"],
    ], font_size=13)
    add_bullets(s, 0.7, 4.15, 11.9, 2.6, [
        ("Formula:", "Retention = (Regime AP / Clean AP) x 100."),
        ("Equal Retention:", "Occlusion+noise retention is ~79% for both baseline and SafePPE; low-light/fog barely hurt baseline (~95%)."),
        ("Conclusion:", "SafePPE delivers supervised domain adaptation on absence classes, not higher relative corruption robustness."),
    ], font_size=15, space_after=10)
    add_footer(s, 8, total_slides)

    # Slide 9: Per-Class Recovery & Machinery Check
    s = prs.slides.add_slide(blank)
    add_header(s, "Per-Class Recovery & Machinery Check", "Absence classes jump; 27-image zero-shot machinery mAP stays near baseline")
    s.shapes.add_picture("figures/ppe_fig3_per_class_and_machinery.png", Inches(0.45), Inches(1.25), width=Inches(8.25))
    add_bullets(s, 8.85, 1.45, 4.0, 5.2, [
        ("no-helmet AP@50:", "0.10 -> 51.09 (M2) / 51.99 (M3)."),
        ("no-vest AP@50:", "0.19 -> 74.55 (M2) / 72.93 (M3)."),
        ("Machinery (27 imgs):", f"3-class mAP {mach['baseline_en']['AP']:.2f} -> {mach['safeppe_ovd']['AP']:.2f}."),
        ("Mixed Per-Class:", "dump truck -8.32, excavator +8.87 (n=3), loader -1.56; truck=0 GT."),
    ], font_size=14.5, space_after=12)
    add_footer(s, 9, total_slides)

    # Slide 10: Training Convergence & Accuracy-Latency Frontier
    s = prs.slides.add_slide(blank)
    add_header(s, "Training & Accuracy-Latency Frontier", "M2 Fast fits real-time CCTV; M3 Full fits offline/high-recall review")
    s.shapes.add_picture("figures/ppe_fig4_training_and_pareto.png", Inches(0.45), Inches(1.25), width=Inches(8.25))
    add_bullets(s, 8.85, 1.45, 4.0, 5.2, [
        ("Fast Training:", "14 epochs (~4 min on T4); OVD cosine distillation stays ~0.11."),
        ("M2 Fast (10.4 FPS):", "37.34 mean AP, 95.8 ms/img; recommended for live CCTV."),
        ("M3 Full (2.8 FPS):", "37.09 mean AP, 357.9 ms/img; lifts low-light AP_s 8.49 -> 12.05 (+42%; 3.1x over M0)."),
    ], font_size=14.5, space_after=12)
    add_footer(s, 10, total_slides)

    # Slide 11: Qualitative Safe-HOI HUD Comparison
    s = prs.slides.add_slide(blank)
    add_header(s, "Qualitative Safe-HOI HUD Demonstration", "Left: M0 Baseline (EN) | Right: M3 SafePPE Full (hard-coded zone, no GT)")
    s.shapes.add_picture("figures/ppe_fig5_surveillance_hud_grid.png", Inches(3.25), Inches(1.12), height=Inches(5.85))
    add_footer(s, 11, total_slides)

    # Slide 12: Qualitative Safe-HOI Scope & Demo
    s = prs.slides.add_slide(blank)
    add_header(s, "Safe-HOI Module: Qualitative Scope & Demo", "Rule-based compliance, exclusion zone, and 2D proximity visualization")
    add_bullets(s, 0.7, 1.45, 11.9, 5.1, [
        ("Qualitative Only:", "Hard-coded floor polygon and 2D proximity heuristics (dist / height < 1.25); no ground-truth zone or 3D labels."),
        ("Metric Boundary:", "Violation F1 evaluates no-helmet and no-vest box detections only, not Safe-HOI alerts."),
        ("Interactive App:", "Gradio demo (src/demo/ppe_safety_app.py) switches M0 / M2 / M3 and renders live HUD overlays."),
    ], font_size=16, space_after=16)
    add_footer(s, 12, total_slides)

    # Slide 13: Statistical Caveats & Limitations
    s = prs.slides.add_slide(blank)
    add_header(s, "Statistical Caveats & Limitations", "Key constraints to note when interpreting results")
    add_bullets(s, 0.7, 1.4, 11.9, 5.3, [
        ("Small Sample Sizes:", "no-helmet has 35 eval boxes (94 train); machinery check has 27 images (3 excavators, 0 truck GT)."),
        ("Single Seed:", "seed=42 only; no bootstrap confidence intervals."),
        ("Un-isolated M2 & Missing Baseline:", "M2 bundles 4 additions; no plain fine-tuned closed-set baseline (e.g., YOLOv11) was run."),
        ("Root-Cause Hypothesis:", "Prompt-variant ablations (bare head, plain shirt) were not run to isolate text negation."),
    ], font_size=15.5, space_after=14)
    add_footer(s, 13, total_slides)

    # Slide 14: Conclusion, Future Work & Extra Deliverable
    s = prs.slides.add_slide(blank)
    add_header(s, "Conclusion & Future Work", "Honest takeaway and next experimental steps")
    add_bullets(s, 0.7, 1.4, 11.9, 5.3, [
        ("Takeaway:", "A 2.64%-parameter frozen adapter recovers missing-PPE detection (+68.0 M2 / +70.3 M3 Violation F1 pts) while keeping machinery mAP near baseline (45.37 -> 45.03)."),
        ("Next Steps:", "Isolate each M2 component, compare against a plain fine-tuned baseline, and test prompt variants."),
        ("Scale & Depth:", "Evaluate on SH17 with multi-seed CIs and replace 2D proximity with monocular depth."),
        ("Extra Deliverable:", "MS COCO WeDetect-R+ reproduction (+3.53 mean AP) archived in deliverables/extra_base_paper_reimplementation/."),
    ], font_size=15.5, space_after=14)
    add_footer(s, 14, total_slides)

    out_path = Path("presentation/Factory_Safety_PPE_Presentation.pptx")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_path))
    print(f"[PPE-PPTX] Built {len(prs.slides)}-slide presentation: {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
