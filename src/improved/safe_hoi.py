"""Module 4: Safe-HOI — Industrial Human-Object Interaction & Hazard Monitoring Engine.

Inspired by SL-HOI (CVPR 2026), translates raw PPE + Open-Vocabulary Heavy Machinery
detections into actionable real-time factory safety surveillance intelligence:
  1. Per-Worker Anatomical PPE Compliance Graph (Hardhat + High-Visibility Safety Vest)
  2. Unauthorized Personnel Exclusion Zone Intrusion Detection (configurable floor polygons)
  3. Scale-Normalized Worker <-> Heavy Machinery Proximity Hazard Detection
  4. Annotated Industrial CCTV Surveillance HUD Renderer
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image


@dataclass
class WorkerSafetyReport:
    worker_id: int
    bbox: Tuple[float, float, float, float]
    confidence: float
    helmet_status: str  # "COMPLIANT" | "VIOLATION" | "UNKNOWN"
    vest_status: str    # "COMPLIANT" | "VIOLATION" | "UNKNOWN"
    in_exclusion_zone: bool = False
    machinery_hazard: bool = False
    nearest_machinery: Optional[str] = None
    nearest_machinery_norm_dist: Optional[float] = None
    alerts: List[str] = field(default_factory=list)

    @property
    def is_compliant(self) -> bool:
        return (
            self.helmet_status != "VIOLATION"
            and self.vest_status != "VIOLATION"
            and not self.in_exclusion_zone
            and not self.machinery_hazard
        )


def _box_ioa(inner: np.ndarray, outer: np.ndarray) -> float:
    """Intersection over inner-box area (measures whether PPE item lies on worker's head/torso)."""
    x1 = max(float(inner[0]), float(outer[0]))
    y1 = max(float(inner[1]), float(outer[1]))
    x2 = min(float(inner[2]), float(outer[2]))
    y2 = min(float(inner[3]), float(outer[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    inner_area = max(1e-6, (float(inner[2]) - float(inner[0])) * (float(inner[3]) - float(inner[1])))
    return inter / inner_area


def _box_edge_distance(b1: np.ndarray, b2: np.ndarray) -> float:
    """Minimum Euclidean distance between two axis-aligned boxes (0.0 if overlapping)."""
    dx = max(0.0, max(float(b1[0]) - float(b2[2]), float(b2[0]) - float(b1[2])))
    dy = max(0.0, max(float(b1[1]) - float(b2[3]), float(b2[1]) - float(b1[3])))
    return float(np.hypot(dx, dy))


class SafeHOIMonitor:
    """Real-time Industrial Safety Compliance, Exclusion Zone & Machinery Proximity Engine."""

    def __init__(
        self,
        ppe_classes: Sequence[str] = ("helmet", "no-helmet", "no-vest", "person", "vest"),
        machinery_classes: Sequence[str] = ("excavator", "dump truck", "truck", "wheel loader", "forklift", "crane"),
        worker_thr: float = 0.30,
        ppe_thr: float = 0.28,
        machinery_thr: float = 0.28,
        proximity_ratio_thr: float = 1.25,
        exclusion_zone_norm: Optional[List[List[float]]] = None,
    ) -> None:
        self.ppe_classes = list(ppe_classes)
        self.machinery_classes = list(machinery_classes)
        self.all_classes = self.ppe_classes + self.machinery_classes
        self.num_ppe = len(self.ppe_classes)
        self.worker_thr = worker_thr
        self.ppe_thr = ppe_thr
        self.machinery_thr = machinery_thr
        self.proximity_ratio_thr = proximity_ratio_thr
        self.exclusion_zone_norm = exclusion_zone_norm or [
            [0.04, 0.62],
            [0.40, 0.62],
            [0.46, 0.96],
            [0.04, 0.96],
        ]

    def _zone_polygon_px(self, width: int, height: int) -> np.ndarray:
        pts = [[int(round(px * width)), int(round(py * height))] for px, py in self.exclusion_zone_norm]
        return np.asarray(pts, dtype=np.int32)

    def analyze_frame(
        self,
        img_width: int,
        img_height: int,
        bboxes: np.ndarray,
        scores: np.ndarray,
        labels: np.ndarray,
        enable_exclusion_zone: bool = True,
    ) -> Dict:
        """Build relational Safe-HOI compliance & hazard graph for a single surveillance frame."""
        idx_helmet = self.ppe_classes.index("helmet")
        idx_no_helmet = self.ppe_classes.index("no-helmet")
        idx_no_vest = self.ppe_classes.index("no-vest")
        idx_person = self.ppe_classes.index("person")
        idx_vest = self.ppe_classes.index("vest")

        workers, helmets, no_helmets, vests, no_vests, machines = [], [], [], [], [], []
        for box, sc, lbl in zip(bboxes, scores, labels):
            lbl_i = int(lbl)
            sc_f = float(sc)
            if lbl_i == idx_person and sc_f >= self.worker_thr:
                workers.append((box, sc_f))
            elif lbl_i == idx_helmet and sc_f >= self.ppe_thr:
                helmets.append((box, sc_f))
            elif lbl_i == idx_no_helmet and sc_f >= self.ppe_thr:
                no_helmets.append((box, sc_f))
            elif lbl_i == idx_vest and sc_f >= self.ppe_thr:
                vests.append((box, sc_f))
            elif lbl_i == idx_no_vest and sc_f >= self.ppe_thr:
                no_vests.append((box, sc_f))
            elif lbl_i >= self.num_ppe and sc_f >= self.machinery_thr:
                m_name = self.all_classes[lbl_i] if lbl_i < len(self.all_classes) else "machinery"
                machines.append((box, sc_f, m_name))

        zone_poly = self._zone_polygon_px(img_width, img_height) if enable_exclusion_zone else None

        worker_reports: List[WorkerSafetyReport] = []
        proximity_links = []

        for wid, (wbox, wsc) in enumerate(workers, start=1):
            x1, y1, x2, y2 = [float(v) for v in wbox]
            wh = max(1.0, y2 - y1)
            # Anatomical Head ROI (top 40% + slight upward margin for tall hardhats) & Torso ROI (15%-78%)
            head_roi = np.array([x1 - 0.08 * (x2 - x1), max(0.0, y1 - 0.12 * wh), x2 + 0.08 * (x2 - x1), y1 + 0.42 * wh])
            torso_roi = np.array([x1, y1 + 0.14 * wh, x2, y1 + 0.80 * wh])

            best_h = max((sc for b, sc in helmets if _box_ioa(b, head_roi) > 0.35), default=0.0)
            best_nh = max((sc for b, sc in no_helmets if _box_ioa(b, head_roi) > 0.35), default=0.0)
            if best_nh > best_h and best_nh > 0.0:
                helmet_status = "VIOLATION"
            elif best_h > 0.0:
                helmet_status = "COMPLIANT"
            else:
                helmet_status = "UNKNOWN"

            best_v = max((sc for b, sc in vests if _box_ioa(b, torso_roi) > 0.30), default=0.0)
            best_nv = max((sc for b, sc in no_vests if _box_ioa(b, torso_roi) > 0.30), default=0.0)
            if best_nv > best_v and best_nv > 0.0:
                vest_status = "VIOLATION"
            elif best_v > 0.0:
                vest_status = "COMPLIANT"
            else:
                vest_status = "UNKNOWN"

            # Exclusion Zone Intrusion check via worker ground foot-point
            in_zone = False
            if zone_poly is not None:
                foot_pt = ((x1 + x2) / 2.0, y2)
                in_zone = cv2.pointPolygonTest(zone_poly, foot_pt, False) >= 0

            # Worker <-> Heavy Machinery Scale-Normalized Proximity Hazard
            mach_hazard = False
            nearest_m_name = None
            nearest_norm_d = None
            nearest_m_box = None
            for mbox, msc, mname in machines:
                d_norm = _box_edge_distance(wbox, mbox) / wh
                if nearest_norm_d is None or d_norm < nearest_norm_d:
                    nearest_norm_d = d_norm
                    nearest_m_name = mname
                    nearest_m_box = mbox
            if nearest_norm_d is not None and nearest_norm_d < self.proximity_ratio_thr:
                mach_hazard = True
                proximity_links.append((wbox, nearest_m_box, nearest_m_name, nearest_norm_d))

            alerts = []
            if helmet_status == "VIOLATION":
                alerts.append("NO-HARDHAT")
            if vest_status == "VIOLATION":
                alerts.append("NO-VEST")
            if in_zone:
                alerts.append("ZONE INTRUSION")
            if mach_hazard:
                alerts.append(f"NEAR {nearest_m_name.upper()} ({nearest_norm_d:.2f}x)")

            worker_reports.append(
                WorkerSafetyReport(
                    worker_id=wid,
                    bbox=(x1, y1, x2, y2),
                    confidence=wsc,
                    helmet_status=helmet_status,
                    vest_status=vest_status,
                    in_exclusion_zone=in_zone,
                    machinery_hazard=mach_hazard,
                    nearest_machinery=nearest_m_name,
                    nearest_machinery_norm_dist=nearest_norm_d,
                    alerts=alerts,
                )
            )

        n_violations = sum(1 for r in worker_reports if not r.is_compliant)
        # Also count standalone unassociated no-helmet / no-vest detections (e.g., cropped upper-body CCTV)
        standalone_no_helmet = len(no_helmets)
        standalone_no_vest = len(no_vests)
        total_alerts = sum(len(r.alerts) for r in worker_reports)
        if not workers and (standalone_no_helmet or standalone_no_vest):
            total_alerts = standalone_no_helmet + standalone_no_vest

        return {
            "workers": worker_reports,
            "num_workers": len(worker_reports),
            "num_compliant_workers": len(worker_reports) - n_violations,
            "num_violation_workers": n_violations,
            "num_helmets": len(helmets),
            "num_no_helmets": len(no_helmets),
            "num_vests": len(vests),
            "num_no_vests": len(no_vests),
            "machines": machines,
            "proximity_links": proximity_links,
            "zone_poly": zone_poly,
            "zone_intrusions": sum(1 for r in worker_reports if r.in_exclusion_zone),
            "machinery_hazards": sum(1 for r in worker_reports if r.machinery_hazard),
            "total_alerts": total_alerts,
            "raw_ppe": {"helmets": helmets, "no_helmets": no_helmets, "vests": vests, "no_vests": no_vests},
        }

    def render_surveillance_hud(
        self,
        img: Image.Image,
        bboxes: np.ndarray,
        scores: np.ndarray,
        labels: np.ndarray,
        title: str = "WeDetect-SafePPE Surveillance HUD",
        enable_exclusion_zone: bool = True,
    ) -> Tuple[Image.Image, Dict]:
        """Render complete industrial CCTV overlay with PPE boxes, exclusion zone, machinery tethers & alert banner."""
        rgb = np.array(img.convert("RGB")).copy()
        h, w, _ = rgb.shape
        analysis = self.analyze_frame(w, h, bboxes, scores, labels, enable_exclusion_zone=enable_exclusion_zone)

        # 1. Draw semi-transparent Exclusion Zone polygon
        zone_poly = analysis["zone_poly"]
        if zone_poly is not None:
            overlay = rgb.copy()
            zone_color = (220, 38, 38) if analysis["zone_intrusions"] > 0 else (245, 158, 11)
            cv2.fillPoly(overlay, [zone_poly], zone_color)
            rgb = cv2.addWeighted(overlay, 0.22, rgb, 0.78, 0)
            cv2.polylines(rgb, [zone_poly], isClosed=True, color=zone_color, thickness=2)
            z_lbl = "EXCLUSION ZONE [INTRUSION!]" if analysis["zone_intrusions"] > 0 else "EXCLUSION ZONE"
            zx, zy = int(zone_poly[0][0]) + 4, max(16, int(zone_poly[0][1]) - 6)
            cv2.putText(rgb, z_lbl, (zx, zy), cv2.FONT_HERSHEY_SIMPLEX, 0.46, zone_color, 2, cv2.LINE_AA)

        # 2. Draw Heavy Machinery (open-vocabulary zero-shot detections) in Industrial Amber/Purple
        for mbox, msc, mname in analysis["machines"]:
            x1, y1, x2, y2 = [int(round(v)) for v in mbox]
            cv2.rectangle(rgb, (x1, y1), (x2, y2), (147, 51, 234), 2)
            lbl_txt = f"MACHINERY: {mname} {msc:.2f}"
            (tw, th), _ = cv2.getTextSize(lbl_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
            cv2.rectangle(rgb, (x1, max(0, y1 - th - 6)), (x1 + tw + 6, y1), (147, 51, 234), -1)
            cv2.putText(rgb, lbl_txt, (x1 + 3, max(th, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)

        # 3. Draw PPE Compliance & Violation boxes
        ppe_draw_specs = [
            (analysis["raw_ppe"]["helmets"], "helmet", (16, 185, 129)),       # Emerald green
            (analysis["raw_ppe"]["vests"], "vest", (34, 197, 94)),            # Green
            (analysis["raw_ppe"]["no_helmets"], "NO-HELMET", (239, 68, 68)),  # Red violation
            (analysis["raw_ppe"]["no_vests"], "NO-VEST", (249, 115, 22)),     # Orange violation
        ]
        for items, tag, col in ppe_draw_specs:
            for box, sc in items:
                x1, y1, x2, y2 = [int(round(v)) for v in box]
                cv2.rectangle(rgb, (x1, y1), (x2, y2), col, 2)
                txt = f"{tag} {sc:.2f}"
                (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
                ty1 = max(0, y1 - th - 5)
                cv2.rectangle(rgb, (x1, ty1), (x1 + tw + 5, ty1 + th + 5), col, -1)
                cv2.putText(rgb, txt, (x1 + 2, ty1 + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)

        # 4. Draw Workers with Safe-HOI Status Badges
        for wr in analysis["workers"]:
            x1, y1, x2, y2 = [int(round(v)) for v in wr.bbox]
            col = (22, 163, 74) if wr.is_compliant else (220, 38, 38)
            cv2.rectangle(rgb, (x1, y1), (x2, y2), col, 2)
            status_txt = f"W{wr.worker_id}: OK" if wr.is_compliant else f"W{wr.worker_id}: {' | '.join(wr.alerts)}"
            (tw, th), _ = cv2.getTextSize(status_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.43, 1)
            by = min(h - 4, y2 + th + 6)
            cv2.rectangle(rgb, (x1, by - th - 5), (min(w, x1 + tw + 6), by), col, -1)
            cv2.putText(rgb, status_txt, (x1 + 3, by - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 255, 255), 1, cv2.LINE_AA)

        # 5. Draw Crimson Proximity Hazard Tethers (Worker <-> Heavy Machinery)
        for wbox, mbox, mname, d_norm in analysis["proximity_links"]:
            wc = (int((wbox[0] + wbox[2]) / 2), int((wbox[1] + wbox[3]) / 2))
            mc = (int((mbox[0] + mbox[2]) / 2), int((mbox[1] + mbox[3]) / 2))
            cv2.line(rgb, wc, mc, (220, 38, 38), 3, cv2.LINE_AA)
            mid = ((wc[0] + mc[0]) // 2, (wc[1] + mc[1]) // 2)
            cv2.putText(rgb, f"HAZARD {d_norm:.1f}x", mid, cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 0), 2, cv2.LINE_AA)

        # 6. Top Surveillance HUD Header Bar
        has_alert = analysis["total_alerts"] > 0 or analysis["num_no_helmets"] > 0 or analysis["num_no_vests"] > 0
        bar_col = (153, 27, 27) if has_alert else (20, 40, 75)
        banner = np.full((38, w, 3), bar_col, dtype=np.uint8)
        summary = (
            f"{title} | Workers:{analysis['num_workers']} | "
            f"Helmet:{analysis['num_helmets']} No-H:{analysis['num_no_helmets']} "
            f"Vest:{analysis['num_vests']} No-V:{analysis['num_no_vests']} | "
            f"Mach:{len(analysis['machines'])}"
        )
        cv2.putText(banner, summary, (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA)
        out = np.vstack([banner, rgb])
        return Image.fromarray(out), analysis
