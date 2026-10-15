# -*- coding: utf-8 -*-
"""
方案A 训练脚本：YOLO26n + ECA（在 P3/P4/P5 三个检测头之前各插一个 ECA）

与 train_tt100k45_yolo26_eca.py 相比只改了两处：
  1. model 换成 yolo26-eca-head.yaml（ECA 从 backbone 尾部移到 head 三处）
  2. 输出目录名改为 tt100k45_yolo26n_eca_head_scratch

重要：本脚本是从 yaml **从零训练（随机初始化）**。
      要和 tt100k45_yolo26n_baseline（COCO 预训练权重）做公平对比，
      请改用 train_tt100k45_yolo26_eca_head_pretrained.py。

用法：
    conda activate sign
    python scripts\train_tt100k45_yolo26_eca_head.py --dry-run   # 只建模型自检，不训练
    python scripts\train_tt100k45_yolo26_eca_head.py             # 正式训练
"""

from __future__ import annotations

import argparse
import sys
from multiprocessing import freeze_support

# 与项目其它脚本保持一致：使用本仓库内的 ultralytics
ULTRA_ROOT = r"E:\Code\Python\Traffic_Sign\ultralytics"
if ULTRA_ROOT not in sys.path:
    sys.path.insert(0, ULTRA_ROOT)

from ultralytics import YOLO  # noqa: E402

PROJECT = r"E:\Code\Python\Traffic_Sign"
MODEL_YAML = rf"{PROJECT}\ultralytics\ultralytics\cfg\models\26\yolo26-eca-head.yaml"
DATA_YAML = rf"{PROJECT}\datasets\TT100K-45\TT100K-45.yaml"


def main(dry_run: bool = False):
    model = YOLO(MODEL_YAML)

    if dry_run:
        model.info()
        mods = list(model.model.model)
        print()
        print("Detect 输入层号  :", mods[-1].f)
        print("Detect 输入类型  :", [type(mods[i]).__name__ for i in mods[-1].f])
        print("ECA 层           :", [i for i, m in enumerate(mods) if type(m).__name__ == "ECA"])
        print("dry-run 结束：只构建了模型，未开始训练。")
        return

    results = model.train(
        data=DATA_YAML,

        # 基本训练参数
        epochs=300,
        imgsz=640,
        batch=8,
        workers=2,
        # 优化器
        optimizer="auto",
        # 数据增强
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=10.0,
        translate=0.1,
        scale=0.5,
        shear=2.0,
        perspective=0.0005,
        fliplr=0.0,

        # 保存
        project=rf"{PROJECT}\runs\train",
        name="tt100k45_yolo26n_eca_head_scratch",

        # 训练控制
        patience=50,
        save=True,
        plots=True,
        verbose=True,
    )

    print(results)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="方案A（检测头前 ECA）从零训练")
    ap.add_argument("--dry-run", action="store_true", help="只构建模型并自检，不训练")
    args = ap.parse_args()
    freeze_support()
    main(args.dry_run)