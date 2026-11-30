# -*- coding: utf-8 -*-
"""
E5：backbone skip 输出后 ECA（融合前通道校准）+ yolo26n.pt 预训练按层对齐迁移训练

与 E3 唯一区别：ECA 位置从检测头前移到 backbone 三个输出后（第 5/8/13 层）。
超参、数据、预训练起点完全一致，单变量对照"插入位置"。

用法：
    conda activate sign
    python scripts\train_tt100k45_e5_eca_skip.py --dry-run   # 只看迁移报告
    python scripts\train_tt100k45_e5_eca_skip.py             # 正式训练（300 epochs, patience=50）
"""

from train_tt100k45_yolo26_eca_head_pretrained import run_cli

if __name__ == "__main__":
    run_cli("eca_skip")