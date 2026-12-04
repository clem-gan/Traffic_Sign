# -*- coding: utf-8 -*-
"""基于本地 Ultralytics (YOLO26n + ECARes) 的交通标志单图推理引擎。"""

from __future__ import annotations

import base64
import io
import os
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# 在导入 ultralytics / torch 前配置无界面绘图与目录环境变量
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("POLARS_SKIP_CPU_CHECK", "1")
os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(tempfile.gettempdir()) / "yolo_cfg"))

REPO_ROOT = Path(__file__).resolve().parents[1]
ULTRA_ROOT = REPO_ROOT / "ultralytics"
if str(ULTRA_ROOT) not in sys.path:
    sys.path.insert(0, str(ULTRA_ROOT))

import torch  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402
from ultralytics import YOLO  # noqa: E402

from web.sign_catalog import get_sign_info  # noqa: E402


@dataclass(frozen=True)
class ModelSpec:
    """单个可用模型权重的元信息。"""

    model_id: str
    name: str
    rel_weight_path: str
    default_imgsz: int
    metrics: str
    recommended: bool = False


MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        model_id="E6_1024",
        name="Backbone ECARes (1024 · 推荐)",
        rel_weight_path="runs/train/tt100k45_yolo26n_eca_skip_res_1024/weights/best.pt",
        default_imgsz=1024,
        metrics="test mAP50-95: 0.7054, mAP50: 0.9155",
        recommended=True,
    ),
    ModelSpec(
        model_id="E1_1024",
        name="YOLO26n 基线 (1024)",
        rel_weight_path="runs/train/tt100k45_yolo26n_baseline_1024/weights/best.pt",
        default_imgsz=1024,
        metrics="test mAP50-95: 0.7014, mAP50: 0.9117",
    ),
    ModelSpec(
        model_id="E6_640",
        name="Backbone ECARes (640)",
        rel_weight_path="runs/train/tt100k45_yolo26n_eca_skip_res/weights/best.pt",
        default_imgsz=640,
        metrics="test mAP50-95: 0.6119, mAP50: 0.8197",
    ),
    ModelSpec(
        model_id="E1_640",
        name="YOLO26n 基线 (640)",
        rel_weight_path="runs/train/tt100k45_yolo26n_baseline/weights/best.pt",
        default_imgsz=640,
        metrics="test mAP50-95: 0.6049, mAP50: 0.8117",
    ),
    ModelSpec(
        model_id="E5_640",
        name="Backbone ECA (640)",
        rel_weight_path="runs/train/tt100k45_yolo26n_eca_skip/weights/best.pt",
        default_imgsz=640,
        metrics="test mAP50-95: 0.5983, mAP50: 0.8030",
    ),
    ModelSpec(
        model_id="E4_640",
        name="Head ECARes (640)",
        rel_weight_path="runs/train/tt100k45_yolo26n_eca_head_res/weights/best.pt",
        default_imgsz=640,
        metrics="test mAP50-95: 0.6019, mAP50: 0.8084",
    ),
    ModelSpec(
        model_id="E3_640",
        name="Head ECA (640)",
        rel_weight_path="runs/train/tt100k45_yolo26n_eca_head/weights/best.pt",
        default_imgsz=640,
        metrics="test mAP50-95: 0.6058, mAP50: 0.8109",
    ),
)


def _encode_crop_base64(
    image: Image.Image,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
) -> str:
    """以目标框为中心适当外扩 20% 并裁剪放大，返回 JPEG base64 Data URI。"""
    orig_w, orig_h = image.size
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    side = max(bw, bh)
    pad = side * 0.2
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    half = side / 2.0 + pad

    left = max(0, int(round(cx - half)))
    top = max(0, int(round(cy - half)))
    right = min(orig_w, int(round(cx + half)))
    bottom = min(orig_h, int(round(cy + half)))

    if right <= left or bottom <= top:
        left, top, right, bottom = 0, 0, min(orig_w, 1), min(orig_h, 1)

    patch = image.crop((left, top, right, bottom))
    pw, ph = patch.size
    max_dim = max(pw, ph)
    target = 160
    if max_dim < target:
        scale = target / max_dim
        new_size = (max(1, int(round(pw * scale))), max(1, int(round(ph * scale))))
        patch = patch.resize(new_size, Image.Resampling.LANCZOS)
    elif max_dim > 240:
        scale = 240 / max_dim
        new_size = (max(1, int(round(pw * scale))), max(1, int(round(ph * scale))))
        patch = patch.resize(new_size, Image.Resampling.LANCZOS)

    buf = io.BytesIO()
    patch.save(buf, format="JPEG", quality=90)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


class TrafficSignDetector:
    """线程安全的交通标志检测器，按需加载并缓存多模型权重。"""

    def __init__(self, repo_root: Path | None = None) -> None:
        self.repo_root = (repo_root or REPO_ROOT).resolve()
        self.available_specs: list[ModelSpec] = []
        self._spec_map: dict[str, ModelSpec] = {}

        for spec in MODEL_SPECS:
            weight_path = self.repo_root / spec.rel_weight_path
            if weight_path.exists():
                self.available_specs.append(spec)
                self._spec_map[spec.model_id] = spec

        if not self.available_specs:
            raise FileNotFoundError(
                f"在 {self.repo_root / 'runs' / 'train'} 下未找到任何可用的 best.pt 权重文件。"
            )

        self.default_model_id = self.available_specs[0].model_id
        self._models: dict[str, YOLO] = {}
        self._lock = threading.Lock()

        if torch.cuda.is_available():
            self.device: str | int = 0
            gpu_name = torch.cuda.get_device_name(0)
            self.device_label = f"CUDA ({gpu_name})"
        else:
            self.device = "cpu"
            self.device_label = "CPU"

    def list_models(self) -> list[dict[str, Any]]:
        """返回前端模型下拉框所需的可用模型列表。"""
        return [
            {
                "model_id": spec.model_id,
                "name": spec.name,
                "default_imgsz": spec.default_imgsz,
                "metrics": spec.metrics,
                "recommended": spec.recommended,
            }
            for spec in self.available_specs
        ]

    def _get_model(self, model_id: str) -> tuple[YOLO, ModelSpec]:
        if model_id not in self._spec_map:
            raise ValueError(f"未知或不可用的模型 ID: {model_id}")
        spec = self._spec_map[model_id]
        with self._lock:
            if model_id not in self._models:
                weight_path = self.repo_root / spec.rel_weight_path
                self._models[model_id] = YOLO(str(weight_path))
            return self._models[model_id], spec

    def detect_image(
        self,
        image_pil: Image.Image,
        model_id: str | None = None,
        conf: float = 0.25,
        iou: float = 0.45,
        imgsz: int | None = None,
        pad_closeup: bool = False,
    ) -> dict[str, Any]:
        """对单张 PIL 图像执行交通标志检测并返回结构化结果。"""
        selected_id = model_id or self.default_model_id
        model, spec = self._get_model(selected_id)
        effective_imgsz = imgsz if imgsz is not None else spec.default_imgsz

        orig_img = ImageOps.exif_transpose(image_pil).convert("RGB")
        orig_w, orig_h = orig_img.size

        pad_px = 0
        infer_img = orig_img
        if pad_closeup:
            pad_px = max(16, int(round(max(orig_w, orig_h) * 0.25)))
            canvas = Image.new("RGB", (orig_w + 2 * pad_px, orig_h + 2 * pad_px), (114, 114, 114))
            canvas.paste(orig_img, (pad_px, pad_px))
            infer_img = canvas

        t0 = time.perf_counter()
        with self._lock:
            results = model.predict(
                source=infer_img,
                imgsz=effective_imgsz,
                conf=conf,
                iou=iou,
                device=self.device,
                verbose=False,
            )
        total_ms = (time.perf_counter() - t0) * 1000.0

        result = results[0]
        speed = getattr(result, "speed", None) or {}
        names = getattr(result, "names", None) or getattr(model, "names", {})

        raw_detections: list[dict[str, Any]] = []
        boxes = result.boxes
        if boxes is not None and len(boxes) > 0:
            xyxy_list = boxes.xyxy.detach().cpu().tolist()
            conf_list = boxes.conf.detach().cpu().tolist()
            cls_list = boxes.cls.detach().cpu().tolist()

            for coords, score, cls_idx in zip(xyxy_list, conf_list, cls_list):
                x1, y1, x2, y2 = coords
                if pad_px > 0:
                    x1 -= pad_px
                    y1 -= pad_px
                    x2 -= pad_px
                    y2 -= pad_px

                x1 = max(0.0, min(float(orig_w), x1))
                y1 = max(0.0, min(float(orig_h), y1))
                x2 = max(0.0, min(float(orig_w), x2))
                y2 = max(0.0, min(float(orig_h), y2))

                bw = x2 - x1
                bh = y2 - y1
                if bw < 1.0 or bh < 1.0:
                    continue

                cls_int = int(cls_idx)
                code = str(names.get(cls_int, cls_int)) if isinstance(names, dict) else str(names[cls_int])
                sign_info = get_sign_info(code)
                is_small = max(bw, bh) < 32.0
                area_ratio = (bw * bh) / max(1, orig_w * orig_h)

                raw_detections.append(
                    {
                        "code": code,
                        "cn_name": sign_info["cn_name"],
                        "category": sign_info["category"],
                        "category_cn": sign_info["category_cn"],
                        "color": sign_info["color"],
                        "advice": sign_info["advice"],
                        "confidence": round(float(score), 4),
                        "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                        "width": round(bw, 1),
                        "height": round(bh, 1),
                        "area_ratio": round(area_ratio, 6),
                        "is_small": is_small,
                        "crop_base64": _encode_crop_base64(orig_img, x1, y1, x2, y2),
                    }
                )

        raw_detections.sort(key=lambda item: item["confidence"], reverse=True)
        for idx, item in enumerate(raw_detections, start=1):
            item["id"] = idx

        summary = {
            "total": len(raw_detections),
            "indicating": sum(1 for d in raw_detections if d["category"] == "indicating"),
            "warning": sum(1 for d in raw_detections if d["category"] == "warning"),
            "prohibitory": sum(1 for d in raw_detections if d["category"] == "prohibitory"),
            "small_count": sum(1 for d in raw_detections if d["is_small"]),
        }

        preprocess_ms = float(speed.get("preprocess", 0.0))
        inference_ms = float(speed.get("inference", 0.0))
        postprocess_ms = float(speed.get("postprocess", 0.0))
        fps = round(1000.0 / total_ms, 1) if total_ms > 0 else 0.0

        return {
            "model": {
                "model_id": spec.model_id,
                "name": spec.name,
                "default_imgsz": spec.default_imgsz,
                "metrics": spec.metrics,
            },
            "device": self.device_label,
            "image_size": {"width": orig_w, "height": orig_h},
            "params": {
                "conf": conf,
                "iou": iou,
                "imgsz": effective_imgsz,
                "pad_closeup": pad_closeup,
            },
            "timing": {
                "preprocess_ms": round(preprocess_ms, 2),
                "inference_ms": round(inference_ms, 2),
                "postprocess_ms": round(postprocess_ms, 2),
                "total_ms": round(total_ms, 2),
                "fps": fps,
            },
            "summary": summary,
            "detections": raw_detections,
        }
