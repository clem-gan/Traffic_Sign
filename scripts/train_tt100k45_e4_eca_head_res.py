# -*- coding: utf-8 -*-
"""
E4：检测头前 ECARes（E3 的残差门控版）+ yolo26n.pt 预训练按层对齐迁移训练

与 E3（train_tt100k45_yolo26_eca_head_pretrained.py）唯一区别：ECA -> ECARes。
超参、数据、预训练起点完全一致，单变量对照"门控形式"。

用法：
    conda activate sign
    python scripts\train_tt100k45_e4_eca_head_res.py --dry-run   # 只看迁移报告
    python scripts\train_tt100k45_e4_eca_head_res.py             # 正式训练（300 epochs, patience=50）
"""

from train_tt100k45_yolo26_eca_head_pretrained import run_cli

if __name__ == "__main__":
    run_cli("eca_head_res")