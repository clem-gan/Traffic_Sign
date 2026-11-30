# -*- coding: utf-8 -*-
"""
E6：backbone skip 输出后 ECARes（E5 的残差门控版）+ yolo26n.pt 预训练按层对齐迁移训练

与 E5 唯一区别：ECA -> ECARes；与 E4 唯一区别：插入位置。补齐 2x2 析因矩阵。
超参、数据、预训练起点完全一致。

用法：
    conda activate sign
    python scripts\train_tt100k45_e6_eca_skip_res.py --dry-run   # 只看迁移报告
    python scripts\train_tt100k45_e6_eca_skip_res.py             # 正式训练（300 epochs, patience=50）
"""

from train_tt100k45_yolo26_eca_head_pretrained import run_cli

if __name__ == "__main__":
    run_cli("eca_skip_res")