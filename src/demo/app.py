"""Interactive Gradio Live Demo: Baseline WeDetect vs. WeDetect-R+ Side-by-Side Comparator.

Launch locally or inside Google Colab (`share=True`) for live presentation & demonstration.
Allows testing arbitrary open-vocabulary English prompts, preset failure-case scenarios
(low-light, fog/blur, occlusion/noise, small/dense scenes), and comparing Fast vs. Full modes.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import List, Tuple

import gradio as gr
import torch
import yaml
from PIL import Image

from src.baseline.wedetect_model import COCO_CLASSES_EN, load_wedetect_baseline
from src.data.corruptions import apply_corruption
from src.evaluation.benchmark import draw_detections_pil
from src.improved.cl_adapter import CrossLingualResidualAdapter, encode_with_cl_adapter
from src.improved.sa_wbf import WeDetectRPlusDetector
from src.improved.vis_adapter import WeDetectVisAdapterWrapper


def build_demo(
    checkpoint_path: str = "checkpoints/wedetect_base.pth",
    cl_adapter_path: str = "checkpoints/cl_adapter.pth",
    vis_adapter_path: str = "checkpoints/vis_adapter.pth",
    config_path: str = "configs/experiment_config.yaml",
) -> gr.Blocks:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    base_detector, text_encoder = load_wedetect_baseline(
        checkpoint_path=checkpoint_path,
        variant=cfg["baseline"]["variant"],
        language_model=cfg["baseline"]["language_model"],
        device=device,
    )

    cl_ckpt = torch.load(cl_adapter_path, map_location=device, weights_only=False)
    cl_adapter = CrossLingualResidualAdapter(
        embed_dim=cl_ckpt["embed_dim"],
        hidden_dim=cl_ckpt["hidden_dim"],
        bridge_weight=cl_ckpt.get("bridge_weight", 0.85),
        translator_model=cl_ckpt.get("translator_model", "Helsinki-NLP/opus-mt-en-zh"),
    ).to(device)
    cl_adapter.load_state_dict(cl_ckpt["state_dict"], strict=False)
    cl_adapter.eval()

    vis_ckpt = torch.load(vis_adapter_path, map_location=device, weights_only=False)
    vis_wrapper = WeDetectVisAdapterWrapper(
        base_detector, bottleneck_ratio=vis_ckpt["bottleneck_ratio"]
    ).to(device)
    vis_wrapper.adapters.load_state_dict(vis_ckpt["adapters_state_dict"])
    vis_wrapper.eval()

    engine = WeDetectRPlusDetector(base_detector, vis_wrapper=vis_wrapper, cfg=cfg)

    def run_comparison(
        image: Image.Image,
        prompt_text: str,
        corruption_mode: str,
        rplus_mode: str,
        score_thr: float,
    ) -> Tuple[Image.Image, Image.Image, str]:
        if image is None:
            raise gr.Error("Please upload an image or pick a preset example.")
        classes: List[str] = [c.strip() for c in prompt_text.split(",") if c.strip()]
        if not classes:
            classes = list(COCO_CLASSES_EN)

        eval_img = apply_corruption(image.convert("RGB"), corruption_mode, seed=42)

        # Baseline WeDetect (raw English prompts, single-pass)
        t0 = time.perf_counter()
        raw_en_emb = text_encoder.encode_normalized(classes)
        base_out = engine.predict_image(
            eval_img,
            raw_en_emb,
            use_vis_adapter=False,
            use_luminance_guard=False,
            use_sa_wbf=False,
            use_conflict_suppression=False,
        )
        t_base = (time.perf_counter() - t0) * 1000.0

        # WeDetect-R+ (CL-Adapter + Vis-Adapter + optional SA-WBF)
        use_wbf = "Full" in rplus_mode
        t1 = time.perf_counter()
        rplus_emb = encode_with_cl_adapter(text_encoder, cl_adapter, classes, use_prompt_ensemble=False)
        impr_out = engine.predict_image(
            eval_img,
            rplus_emb,
            use_vis_adapter=True,
            use_luminance_guard=True,
            use_sa_wbf=use_wbf,
            use_conflict_suppression=True,
        )
        t_impr = (time.perf_counter() - t1) * 1000.0

        n_base = int((base_out["scores"] >= score_thr).sum())
        n_impr = int((impr_out["scores"] >= score_thr).sum())
        mean_conf_base = float(base_out["scores"][base_out["scores"] >= score_thr].mean()) if n_base else 0.0
        mean_conf_impr = float(impr_out["scores"][impr_out["scores"] >= score_thr].mean()) if n_impr else 0.0

        vis_base = draw_detections_pil(
            eval_img, base_out["bboxes"], base_out["scores"], base_out["labels"], classes, score_thr=score_thr,
            title=f"Baseline WeDetect (EN) | {n_base} dets | {t_base:.1f} ms",
        )
        vis_impr = draw_detections_pil(
            eval_img, impr_out["bboxes"], impr_out["scores"], impr_out["labels"], classes, score_thr=score_thr,
            title=f"WeDetect-R+ ({'Full' if use_wbf else 'Fast'}) | {n_impr} dets | {t_impr:.1f} ms",
        )
        summary = (
            f"### Live Comparison Summary ({corruption_mode})\n"
            f"- **Queried Vocabulary ({len(classes)} classes)**: `{', '.join(classes[:12])}{'...' if len(classes) > 12 else ''}`\n"
            f"- **Baseline WeDetect**: `{n_base}` detections (mean conf `{mean_conf_base:.2f}`), latency `{t_base:.1f} ms`\n"
            f"- **WeDetect-R+ ({rplus_mode})**: `{n_impr}` detections (mean conf `{mean_conf_impr:.2f}`), latency `{t_impr:.1f} ms`"
        )
        return vis_base, vis_impr, summary

    with gr.Blocks(title="WeDetect-R+ Live Comparator", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            "# WeDetect-R+ vs. Baseline WeDetect (CVPR 2026) — Live Failure-Case Demo\n"
            "Compare the official **WeDetect-Base** retrieval detector against our **WeDetect-R+** "
            "(Cross-Lingual Adapter + Self-Distilled Visual Robustness Adapter + Scale-Aware WBF)."
        )
        with gr.Row():
            with gr.Column(scale=1):
                inp_img = gr.Image(type="pil", label="Input Image")
                prompt_box = gr.Textbox(
                    value="person, car, bicycle, bus, truck, traffic light, backpack, dog, chair, bottle",
                    label="Open-Vocabulary English Prompts (comma-separated)",
                )
                corr_drop = gr.Dropdown(
                    choices=["clean", "low_light", "fog_blur", "occlusion_noise"],
                    value="low_light",
                    label="Simulate Real-World Stress Condition",
                )
                mode_radio = gr.Radio(
                    choices=["WeDetect-R+ Fast (Single-Pass)", "WeDetect-R+ Full (SA-WBF Tiled)"],
                    value="WeDetect-R+ Full (SA-WBF Tiled)",
                    label="Operating Mode",
                )
                thr_slider = gr.Slider(0.10, 0.70, value=0.28, step=0.02, label="Confidence Threshold")
                run_btn = gr.Button("Run Side-by-Side Comparison", variant="primary")

            with gr.Column(scale=2):
                with gr.Row():
                    out_base = gr.Image(type="pil", label="Baseline WeDetect (CVPR 2026)")
                    out_impr = gr.Image(type="pil", label="WeDetect-R+ (Ours)")
                out_md = gr.Markdown()

        run_btn.click(
            fn=run_comparison,
            inputs=[inp_img, prompt_box, corr_drop, mode_radio, thr_slider],
            outputs=[out_base, out_impr, out_md],
        )
    return demo


if __name__ == "__main__":
    app = build_demo()
    app.launch(share=True)
