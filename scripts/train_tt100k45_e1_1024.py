# -*- coding: utf-8 -*-
"""
E1@1024：TT100K-45 YOLO26n 基线（E1）高分辨率对照训练脚本（imgsz=1024）

与 E6@1024 形成高分辨率双基线对照，除模型结构（无 ECARes）外超参完全一致。
默认 batch=4 以适配 8 GB 显存（nbs=64 自动梯度累积保持等效 batch 一致），
如显存充足可传 --batch 8。

用法：
    conda activate sign
    python scripts/train_tt100k45_e1_1024.py --dry-run
    python scripts/train_tt100k45_e1_1024.py
    python scripts/train_tt100k45_e1_1024.py --batch 8
"""

from __future__ import annotations

import argparse
from multiprocessing import freeze_support

from train_tt100k45_yolo26_eca_head_pretrained import PRETRAINED, train_overrides
from ultralytics import YOLO


def main() -> None:
    ap = argparse.ArgumentParser(description="E1@1024：YOLO26n 基线高分辨率对照训练")
    ap.add_argument("--dry-run", action="store_true", help="只打印配置与权重路径，不开始训练")
    ap.add_argument("--imgsz", type=int, default=1024, help="输入分辨率（默认 1024）")
    ap.add_argument("--batch", type=int, default=4, help="batch size（默认 4，显存充足可改 8）")
    ap.add_argument("--epochs", type=int, default=None, help="覆盖训练轮数（默认 300）")
    ap.add_argument("--fraction", type=float, default=None, help="只用部分训练数据（如 0.02 做冒烟测试）")
    ap.add_argument("--name", type=str, default="tt100k45_yolo26n_baseline_1024", help="输出目录名")
    args = ap.parse_args()

    overrides = train_overrides(PRETRAINED, name=args.name)
    overrides["imgsz"] = args.imgsz
    overrides["batch"] = args.batch
    if args.epochs is not None:
        overrides["epochs"] = args.epochs
    if args.fraction is not None:
        overrides["fraction"] = args.fraction
    overrides.pop("model", None)

    if args.dry_run:
        print(f"[dry-run] model={PRETRAINED}")
        print(f"[dry-run] imgsz={overrides['imgsz']}, batch={overrides['batch']}, epochs={overrides['epochs']}, name={overrides['name']}")
        return

    model = YOLO(PRETRAINED)
    model.train(**overrides)


if __name__ == "__main__":
    freeze_support()
    main()
