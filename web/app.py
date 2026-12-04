# -*- coding: utf-8 -*-
"""FastAPI 服务：提供单图交通标志检测 API 与静态前端页面。"""

from __future__ import annotations

import base64
import binascii
import io
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from web.detector import REPO_ROOT, TrafficSignDetector
from web.sign_catalog import SIGN_CATALOG, get_sign_info, list_catalog

STATIC_DIR = Path(__file__).resolve().parent / "static"
TEST_IMAGES_DIR = REPO_ROOT / "datasets" / "TT100K-45" / "images" / "test"
TEST_LABELS_DIR = REPO_ROOT / "datasets" / "TT100K-45" / "labels" / "test"
CLASS_NAMES = list(SIGN_CATALOG.keys())
MAX_IMAGE_BYTES = 20 * 1024 * 1024


class DetectRequest(BaseModel):
    """单图检测请求参数（支持 base64 图片或内置示例名）。"""

    image_base64: str | None = None
    sample_name: str | None = None
    model_id: str | None = None
    conf: float = Field(default=0.25, ge=0.05, le=0.95)
    iou: float = Field(default=0.45, ge=0.10, le=0.90)
    imgsz: int | None = Field(default=None, ge=320, le=1536)
    pad_closeup: bool = False


@lru_cache(maxsize=1)
def get_detector() -> TrafficSignDetector:
    """延迟初始化全局检测器实例，避免导入阶段重复加载。"""
    return TrafficSignDetector(REPO_ROOT)


@lru_cache(maxsize=1)
def _curated_samples() -> list[dict[str, Any]]:
    """从本地 TT100K-45 test 集挑选最多 6 张多类别街景示例图。"""
    if not TEST_IMAGES_DIR.exists():
        return []

    image_files = sorted(TEST_IMAGES_DIR.glob("*.jpg"))
    if not image_files:
        return []

    candidates: list[dict[str, Any]] = []
    if TEST_LABELS_DIR.exists():
        for img_path in image_files:
            label_path = TEST_LABELS_DIR / f"{img_path.stem}.txt"
            if not label_path.exists():
                continue
            codes: list[str] = []
            categories: set[str] = set()
            try:
                lines = label_path.read_text(encoding="utf-8").splitlines()
            except OSError:
                continue
            for line in lines:
                parts = line.strip().split()
                if not parts:
                    continue
                try:
                    cls_idx = int(parts[0])
                except ValueError:
                    continue
                if 0 <= cls_idx < len(CLASS_NAMES):
                    code = CLASS_NAMES[cls_idx]
                    codes.append(code)
                    categories.add(get_sign_info(code)["category"])
            if 2 <= len(codes) <= 5:
                candidates.append(
                    {
                        "filename": img_path.name,
                        "label_count": len(codes),
                        "categories": sorted(categories),
                        "codes": codes,
                    }
                )
            if len(candidates) >= 120:
                break

    if not candidates:
        return [
            {"filename": p.name, "label_count": 0, "categories": [], "codes": []}
            for p in image_files[:6]
        ]

    # 优先挑选覆盖多种类别组合（含指示/警告/禁令）的样本
    candidates.sort(key=lambda c: (-len(c["categories"]), -c["label_count"], c["filename"]))
    selected: list[dict[str, Any]] = []
    seen_signatures: set[tuple[str, ...]] = set()

    for item in candidates:
        sig = tuple(sorted(set(item["codes"])))
        if sig not in seen_signatures:
            selected.append(item)
            seen_signatures.add(sig)
        if len(selected) >= 6:
            break

    if len(selected) < 6:
        chosen_names = {s["filename"] for s in selected}
        for item in candidates:
            if item["filename"] not in chosen_names:
                selected.append(item)
                chosen_names.add(item["filename"])
            if len(selected) >= 6:
                break

    return selected


def _decode_base64_image(raw_b64: str) -> Image.Image:
    payload = raw_b64.strip()
    if payload.startswith("data:"):
        _, sep, rest = payload.partition(",")
        if not sep:
            raise HTTPException(status_code=400, detail="无效的 Data URI 图片格式")
        payload = rest

    if len(payload) > MAX_IMAGE_BYTES * 4 // 3 + 64:
        raise HTTPException(status_code=413, detail="上传图片体积过大，请控制在 20 MB 以内")

    try:
        img_bytes = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(status_code=400, detail="图片 base64 解码失败") from exc

    if len(img_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="上传图片体积过大，请控制在 20 MB 以内")

    try:
        return Image.open(io.BytesIO(img_bytes))
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail="无法识别的图片文件，请上传 JPG/PNG/WebP/BMP 格式") from exc


def _load_sample_image(filename: str) -> Image.Image:
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="非法示例文件名")
    allowed = {item["filename"] for item in _curated_samples()}
    if filename not in allowed:
        raise HTTPException(status_code=404, detail="示例图片不存在")
    img_path = TEST_IMAGES_DIR / filename
    if not img_path.exists():
        raise HTTPException(status_code=404, detail="示例图片文件缺失")
    try:
        return Image.open(img_path)
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=500, detail="读取示例图片失败") from exc


app = FastAPI(
    title="基于深度学习的交通标志识别系统",
    description="YOLO26n + Backbone ECARes (TT100K-45) 单图可视化识别服务",
    version="1.0.0",
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def index() -> FileResponse:
    """返回系统首页。"""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/info")
def api_info() -> dict[str, Any]:
    """返回可用模型列表、运行设备及 45 类交通标志目录。"""
    detector = get_detector()
    catalog = list_catalog()
    return {
        "models": detector.list_models(),
        "default_model_id": detector.default_model_id,
        "device": detector.device_label,
        "class_count": len(catalog),
        "catalog": catalog,
    }


@app.get("/api/samples")
def api_samples() -> list[dict[str, Any]]:
    """返回内置 TT100K-45 测试集示例街景列表。"""
    return _curated_samples()


@app.get("/api/samples/{filename}")
def api_sample_file(filename: str) -> FileResponse:
    """返回指定内置示例图片文件。"""
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="非法示例文件名")
    allowed = {item["filename"] for item in _curated_samples()}
    if filename not in allowed:
        raise HTTPException(status_code=404, detail="示例图片不存在")
    img_path = TEST_IMAGES_DIR / filename
    if not img_path.exists():
        raise HTTPException(status_code=404, detail="示例图片文件缺失")
    return FileResponse(img_path)


@app.post("/api/detect")
async def api_detect(req: DetectRequest) -> dict[str, Any]:
    """执行单张图片的交通标志目标检测与语义解析。"""
    if req.image_base64:
        image_pil = _decode_base64_image(req.image_base64)
    elif req.sample_name:
        image_pil = _load_sample_image(req.sample_name)
    else:
        raise HTTPException(status_code=400, detail="请先上传图片或选择内置示例图")

    detector = get_detector()
    try:
        return await run_in_threadpool(
            detector.detect_image,
            image_pil=image_pil,
            model_id=req.model_id,
            conf=req.conf,
            iou=req.iou,
            imgsz=req.imgsz,
            pad_closeup=req.pad_closeup,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
