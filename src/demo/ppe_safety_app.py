"""Interactive Gradio Live Factory Safety Monitoring Demo: Baseline WeDetect vs. WeDetect-SafePPE.

Verifies real-time PPE compliance (Hardhat, Safety Vest, NO-Hardhat, NO-Vest),
Unauthorized Exclusion Zone Intrusion, and Worker <-> Heavy Machinery Proximity Hazards
with live simulation of Night-Shift Low-Light, Industrial Dust/Fog+Blur, and CCTV Noise.
"""

from __future__ import annotations

import time
from typing import Tuple

import gradio as gr
import torch
import yaml
from PIL import Image

from src.baseline.wedetect_model import load_wedetect_baseline
from src.data.corruptions import apply_corruption
from src.improved.cl_adapter import CrossLingualResidualAdapter, encode_with_cl_adapter
from src.improved.ppe_adapter import WeDetectSafePPEModel
from src.improved.sa_wbf import WeDetectRPlusDetector
from src.improved.safe_hoi import SafeHOIMonitor


def build_ppe_demo(
    base_checkpoint: str = "checkpoints/wedetect_base.pth",
    cl_adapter_path: str = "checkpoints/cl_adapter.pth",
    ppe_adapter_path: str = "checkpoints/ppe_adapter.pth",
    config_path: str = "configs/ppe_config.yaml",
) -> gr.Blocks:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    base_detector, text_encoder = load_wedetect_baseline(
        checkpoint_path=base_checkpoint,
        variant=cfg["baseline"]["variant"],
        language_model=cfg["baseline"]["language_model"],
        device=device,
        score_thr=0.01,
        nms_iou=0.65,
    )

    cl_ckpt = torch.load(cl_adapter_path, map_location=device, weights_only=False)
    cl_adapter = CrossLingualResidualAdapter(
        embed_dim=cl_ckpt["embed_dim"],
        hidden_dim=cl_ckpt["hidden_dim"],
        bridge_weight=cl_ckpt.get("bridge_weight", 0.40),
        translator_model=cl_ckpt.get("translator_model", "Helsinki-NLP/opus-mt-en-zh"),
    ).to(device)
    cl_adapter.load_state_dict(cl_ckpt["state_dict"], strict=False)
    cl_adapter.eval()

    ppe_ckpt = torch.load(ppe_adapter_path, map_location=device, weights_only=False)
    safeppe = WeDetectSafePPEModel(
        base_detector,
        init_ppe_embeddings=ppe_ckpt["ppe_prototypes"].to(device),
        bottleneck_ratio=ppe_ckpt["bottleneck_ratio"],
    ).to(device)
    safeppe.vis_adapters.load_state_dict(ppe_ckpt["vis_adapters"])
    safeppe.emb_adapters.load_state_dict(ppe_ckpt["emb_adapters"])
    safeppe.reg_deltas.load_state_dict(ppe_ckpt["reg_deltas"])
    with torch.no_grad():
        safeppe.ppe_prototypes.copy_(ppe_ckpt["ppe_prototypes"].to(device))
        safeppe.ppe_scale_delta.copy_(ppe_ckpt["ppe_scale_delta"].to(device))
        safeppe.ppe_bias_delta.copy_(ppe_ckpt["ppe_bias_delta"].to(device))
    safeppe.eval()

    base_engine = WeDetectRPlusDetector(base_detector, cfg=cfg)
    ppe_classes = cfg["dataset"]["ppe_classes_en"]

    def run_safety_audit(
        image: Image.Image,
        machinery_prompt: str,
        env_condition: str,
        mode: str,
        enable_zone: bool,
        conf_thr: float,
        prox_ratio: float,
    ) -> Tuple[Image.Image, Image.Image, str]:
        if image is None:
            raise gr.Error("Please upload a factory/construction surveillance frame.")
        machinery_list = [m.strip() for m in machinery_prompt.split(",") if m.strip()]
        if not machinery_list:
            machinery_list = list(cfg["dataset"]["ovd_machinery_en"])

        eval_img = apply_corruption(image.convert("RGB"), env_condition, seed=42)
        all_en_prompts = list(ppe_classes) + machinery_list

        # Baseline WeDetect (Zero-Shot English)
        t0 = time.perf_counter()
        raw_en_emb = text_encoder.encode_normalized(all_en_prompts)
        base_out = base_engine.predict_batch_fast(
            [eval_img], raw_en_emb, use_vis_adapter=False, use_luminance_guard=False, use_conflict_suppression=False
        )[0]
        t_base = (time.perf_counter() - t0) * 1000.0

        # WeDetect-SafePPE (Adapted PPE Prototypes + Zero-Shot CL-Bridged Heavy Machinery)
        t1 = time.perf_counter()
        ovd_mach_emb = encode_with_cl_adapter(text_encoder, cl_adapter, machinery_list)
        if "Full" in mode:
            impr_out = safeppe.predict_image_sa_wbf(
                eval_img, extra_ovd_embeddings=ovd_mach_emb, use_physics_restorer=True, cfg=cfg
            )
        else:
            impr_out = safeppe.predict_batch(
                [eval_img], extra_ovd_embeddings=ovd_mach_emb, use_physics_restorer=True
            )[0]
        t_impr = (time.perf_counter() - t1) * 1000.0

        monitor = SafeHOIMonitor(
            ppe_classes=ppe_classes,
            machinery_classes=machinery_list,
            worker_thr=conf_thr,
            ppe_thr=conf_thr,
            machinery_thr=max(0.22, conf_thr - 0.04),
            proximity_ratio_thr=prox_ratio,
            exclusion_zone_norm=cfg["safe_hoi"]["default_exclusion_zone_norm"],
        )
        hud_base, info_b = monitor.render_surveillance_hud(
            eval_img, base_out["bboxes"], base_out["scores"], base_out["labels"],
            title=f"Baseline WeDetect ({t_base:.0f} ms)", enable_exclusion_zone=enable_zone,
        )
        hud_impr, info_i = monitor.render_surveillance_hud(
            eval_img, impr_out["bboxes"], impr_out["scores"], impr_out["labels"],
            title=f"WeDetect-SafePPE ({t_impr:.0f} ms)", enable_exclusion_zone=enable_zone,
        )

        alerts_lines = []
        for wr in info_i["workers"]:
            if not wr.is_compliant:
                alerts_lines.append(f"- **Worker #{wr.worker_id}**: `{', '.join(wr.alerts)}`")
        if not alerts_lines:
            alerts_lines.append("- No active worker-level hazards detected.")

        md = (
            f"### Real-Time Factory Safety Audit (`{env_condition}` | `{mode}`)\n"
            f"| Metric | Baseline WeDetect (Zero-Shot) | **WeDetect-SafePPE (Ours)** |\n"
            f"|---|---:|---:|\n"
            f"| Workers Localized | {info_b['num_workers']} | **{info_i['num_workers']}** |\n"
            f"| Helmets / **NO-Helmet Violations** | {info_b['num_helmets']} / {info_b['num_no_helmets']} | **{info_i['num_helmets']} / {info_i['num_no_helmets']}** |\n"
            f"| Vests / **NO-Vest Violations** | {info_b['num_vests']} / {info_b['num_no_vests']} | **{info_i['num_vests']} / {info_i['num_no_vests']}** |\n"
            f"| Heavy Machinery Detected (Zero-Shot OVD) | {len(info_b['machines'])} | **{len(info_i['machines'])}** |\n"
            f"| Exclusion Zone Intrusions / Proximity Hazards | {info_b['zone_intrusions']} / {info_b['machinery_hazards']} | **{info_i['zone_intrusions']} / {info_i['machinery_hazards']}** |\n"
            f"| Inference Latency | {t_base:.1f} ms | **{t_impr:.1f} ms** |\n\n"
            f"#### Active Safe-HOI Alerts (WeDetect-SafePPE):\n" + "\n".join(alerts_lines)
        )
        return hud_base, hud_impr, md

    with gr.Blocks(title="WeDetect-SafePPE Factory Safety Monitoring", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            "# WeDetect-SafePPE: Real-Time Factory Safety & PPE Compliance Monitor\n"
            "**FAST-NUCES Group G-09** — Integrating **WeDetect (CVPR 2026)**, **RF-DETR (ICLR 2026)**, and **SL-HOI (CVPR 2026)** "
            "for live PPE verification, Exclusion Zone intrusion detection, and Heavy Machinery proximity alerts."
        )
        with gr.Row():
            with gr.Column(scale=1):
                inp_img = gr.Image(type="pil", label="Factory / Construction CCTV Frame")
                mach_box = gr.Textbox(
                    value="excavator, dump truck, truck, wheel loader, forklift, crane",
                    label="Open-Vocabulary Heavy Machinery Prompts (Zero-Shot)",
                )
                env_drop = gr.Dropdown(
                    choices=["clean", "low_light", "fog_blur", "occlusion_noise"],
                    value="clean",
                    label="Simulate Factory Environment Condition",
                )
                mode_rad = gr.Radio(
                    choices=["SafePPE Fast (Real-Time CCTV)", "SafePPE Full (SA-WBF Audit)"],
                    value="SafePPE Fast (Real-Time CCTV)",
                    label="Pareto Operating Mode",
                )
                zone_chk = gr.Checkbox(value=True, label="Enable Restricted Exclusion Zone Polygon")
                thr_sld = gr.Slider(0.15, 0.70, value=0.30, step=0.02, label="Detection Confidence Threshold")
                prox_sld = gr.Slider(0.50, 2.50, value=1.25, step=0.05, label="Machinery Proximity Danger Ratio (x worker height)")
                btn = gr.Button("Analyze Safety Compliance", variant="primary")
            with gr.Column(scale=2):
                with gr.Row():
                    out_b = gr.Image(type="pil", label="Baseline WeDetect (Zero-Shot)")
                    out_i = gr.Image(type="pil", label="WeDetect-SafePPE (Ours)")
                out_md = gr.Markdown()

        btn.click(
            fn=run_safety_audit,
            inputs=[inp_img, mach_box, env_drop, mode_rad, zone_chk, thr_sld, prox_sld],
            outputs=[out_b, out_i, out_md],
        )
    return demo


if __name__ == "__main__":
    app = build_ppe_demo()
    app.launch(share=True)
