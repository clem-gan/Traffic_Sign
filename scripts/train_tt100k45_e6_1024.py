# -*- coding: utf-8 -*-
"""
E6@1024：Backbone ECARes（E6）高分辨率对照训练脚本（imgsz=1024）

与 E6@640 的唯一核心区别：imgsz 640 -> 1024（原图 2048x2048 的整 1/2 缩放）。
默认 batch=4 以适配 8 GB 显存（nbs=64 自动梯度累积保持等效 batch 一致），
如显存充足可传 --batch 8。

用法：
    conda activate sign
    python scripts/train_tt100k45_e6_1024.py --dry-run
    python scripts/train_tt100k45_e6_1024.py
    python scripts/train_tt100k45_e6_1024.py --batch 8
"""

from train_tt100k45_yolo26_eca_head_pretrained import run_cli

if __name__ == "__main__":
    run_cli(
        variant="eca_skip_res",
        default_imgsz=1024,
        default_batch=4,
        default_name="tt100k45_yolo26n_eca_skip_res_1024",
    )
