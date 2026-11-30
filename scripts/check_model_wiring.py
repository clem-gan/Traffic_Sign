# -*- coding: utf-8 -*-
"""
模型结构（wiring）自检脚本

背景
----
往 yolo26.yaml 这类模型配置里插入新层（例如 ECA）时，后面所有层的编号会整体偏移。
如果忘了同步修改 Detect 的 from 索引，模型**不会报错**、也能正常训练，但检测头实际接
到了错误的位置（典型症状：Detect 接到 Concat / Upsample，而不是颈部 C3k2 的融合输出，
同时多出一个"算了但没人用"的融合块）。

本脚本会真正实例化模型并做一次前向，检查：
  1. Detect 每一路输入不能是 Concat / Upsample（索引漂移的典型症状）；
  2. Detect 三路输入必须是 3 个不同尺度，且由大到小（P3 -> P4 -> P5）；
  3. 是否存在"算了但没人用"的幽灵层；
  4. 可选：校验 ECA 层数量、Detect 输入通道数是否符合预期。

用法
----
    conda activate sign
    python check_model_wiring.py
    python check_model_wiring.py --model <path1.yaml> --model <path2.yaml>
    python check_model_wiring.py --model <path.yaml> --expect-eca 3 --expect-channels 64,128,256
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 与项目其它脚本保持一致：直接使用本仓库内的 ultralytics
ULTRA_ROOT = r"E:\Code\Python\Traffic_Sign\ultralytics"
if ULTRA_ROOT not in sys.path:
    sys.path.insert(0, ULTRA_ROOT)

import torch  # noqa: E402
from ultralytics import YOLO  # noqa: E402

DEFAULT_MODEL = (
    r"E:\Code\Python\Traffic_Sign\ultralytics\ultralytics\cfg\models\26\yolo26-eca-head.yaml"
)

# 这两个模块只负责"搬运 / 拼接"特征，出现在 Detect 输入端就说明索引漂移了
SHIFT_SYMPTOMS = {"Concat", "Upsample"}


def resolve_inputs(f, i):
    """把 yaml 的 from 索引解析成上一层输出的绝对层号（-1 表示上一层的输出）。"""
    if isinstance(f, int):
        return [i - 1] if f == -1 else [f]
    return [i - 1 if x == -1 else x for x in f]


def inspect(model_path, imgsz, expect_eca=None, expect_channels=None):
    """检查单个模型配置，返回问题列表（空列表表示接线正常）。"""
    path = Path(model_path)
    print("=" * 78)
    print(f"检查模型: {path}")
    print("=" * 78)
    if not path.is_file():
        print(f"  [错误] 文件不存在: {path}")
        return ["模型文件不存在"]

    net = YOLO(str(path)).model.eval()
    modules = list(net.model)
    n = len(modules)

    # 抓取一次前向中每层的输出形状
    shapes = {}
    handles = []
    for idx, mod in enumerate(modules):

        def hook(_m, _inp, out, idx=idx):
            t = out[0] if isinstance(out, (list, tuple)) else out
            if hasattr(t, "shape"):
                shapes[idx] = tuple(t.shape)

        handles.append(mod.register_forward_hook(hook))
    with torch.no_grad():
        net(torch.randn(1, 3, imgsz, imgsz))
    for h in handles:
        h.remove()

    # 层表
    print(f"{'idx':>4}  {'module':<12} {'from':<14} {'out shape':<20}")
    for idx, mod in enumerate(modules):
        print(f"{idx:>4}  {type(mod).__name__:<12} {str(getattr(mod, 'f', '')):<14} {str(shapes.get(idx, '')):<20}")

    problems = []

    # 1) Detect 接线
    detect = modules[-1]
    detect_f = [detect.f] if isinstance(detect.f, int) else list(detect.f)
    detect_types = [type(modules[i]).__name__ for i in detect_f]
    detect_shapes = [shapes.get(i) for i in detect_f]
    print()
    print(f"Detect 输入层号   : {detect_f}")
    print(f"Detect 输入类型   : {detect_types}")
    print(f"Detect 输入形状   : {detect_shapes}")

    bad = [i for i, t in zip(detect_f, detect_types) if t in SHIFT_SYMPTOMS]
    if bad:
        problems.append(
            f"Detect 接到了 {[type(modules[i]).__name__ for i in bad]}（层号 {bad}），"
            "说明插入新层后 from 索引没有同步偏移"
        )

    heights = [s[-2] for s in detect_shapes if s]
    if len(heights) == 3 and not heights[0] > heights[1] > heights[2]:
        problems.append(f"Detect 三路尺度不是由大到小的 3 个层级: {heights}")

    # 2) 幽灵层：没有任何层引用、也不是 Detect 的输入
    used = set()
    for idx, mod in enumerate(modules):
        for j in resolve_inputs(getattr(mod, "f", -1), idx):
            if 0 <= j < n:
                used.add(j)
    ghosts = [idx for idx in range(n - 1) if idx not in used]
    if ghosts:
        problems.append(
            "存在算了但没人使用的幽灵层: " + ", ".join(f"{i}({type(modules[i]).__name__})" for i in ghosts)
        )
    else:
        print("幽灵层            : 无")

    # 3) ECA / ECARes 概况
    eca_idx = [idx for idx, mod in enumerate(modules) if type(mod).__name__ in ("ECA", "ECARes")]
    print(f"ECA/ECARes 层     : {eca_idx}")
    for idx in eca_idx:
        k = tuple(modules[idx].conv.kernel_size)
        p = sum(x.numel() for x in modules[idx].parameters())
        print(f"    layer {idx:>3} ({type(modules[idx]).__name__}): kernel_size={k} params={p}")
    if expect_eca is not None and len(eca_idx) != expect_eca:
        problems.append(f"ECA/ECARes 层数 {len(eca_idx)} != 期望 {expect_eca}")

    # 4) Detect 输入通道数
    chs = [s[1] for s in detect_shapes if s]
    print(f"Detect 输入通道数 : {chs}")
    if expect_channels and chs != list(expect_channels):
        problems.append(f"Detect 输入通道数 {chs} != 期望 {list(expect_channels)}")

    # 5) 规模
    print(f"总层数 / 参数量   : {n} / {sum(p.numel() for p in net.parameters()):,}")
    print()
    if problems:
        print("结果: 发现问题")
        for p in problems:
            print(f"  [X] {p}")
    else:
        print("结果: 接线正常 (OK)")
    print()
    return problems


def main():
    ap = argparse.ArgumentParser(description="模型结构 (wiring) 自检")
    ap.add_argument("--model", action="append", default=None, help="模型 yaml 路径，可重复指定")
    ap.add_argument("--imgsz", type=int, default=640, help="前向输入尺寸，默认 640")
    ap.add_argument("--expect-eca", type=int, default=None, help="期望的 ECA/ECARes 层数量")
    ap.add_argument("--expect-channels", type=str, default=None, help="期望的 Detect 输入通道数，如 64,128,256")
    args = ap.parse_args()

    models = args.model or [DEFAULT_MODEL]
    expect_ch = [int(x) for x in args.expect_channels.split(",")] if args.expect_channels else None

    failed = []
    for path in models:
        if inspect(path, args.imgsz, args.expect_eca, expect_ch):
            failed.append(path)

    print("=" * 78)
    if failed:
        print(f"汇总: {len(failed)}/{len(models)} 个模型接线有问题")
        return 1
    print(f"汇总: {len(models)}/{len(models)} 个模型接线正常")
    return 0


if __name__ == "__main__":
    sys.exit(main())