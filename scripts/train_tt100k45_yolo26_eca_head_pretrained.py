# -*- coding: utf-8 -*-
"""
公平对比训练脚本：把 yolo26n.pt 的权重"按层对齐"灌进 yolo26-eca-head 模型后再训练

为什么需要专门写这个脚本
------------------------
yolo26-eca-head.yaml 在颈部插入了 3 个 ECA，导致其后所有层的**编号整体偏移 +1/+2/+3**。
ultralytics 自带的 model.load() 是按"参数名"匹配的，遇到这种偏移只能迁移到第一个 ECA
之前的那几层，后面全部对不上 —— 也就是说，直接 YOLO(yaml).load(pt) 只能拿到半个预训练。

本脚本的做法：
  1. 读出源模型 yolo26n.pt 与目标模型的层类型序列；
  2. 用序列对齐求出"目标层号 -> 源层号"的映射（ECA 是新增层，天然没有对应项）；
  3. 逐层把形状匹配的张量改名后迁移过去（ECA 层、分类头 cls 分支因形状不符会自动跳过）；
  4. 把初始化好的模型直接交给 DetectionTrainer —— 因为它是 nn.Module，
     BaseTrainer.setup_model() 会直接返回（trainer.py:866），不会重建、也不会丢权重。

这样得到的初始化和 tt100k45_yolo26n_baseline（YOLO(yolo26n.pt) + 同一份数据）在"预训练起点"
上是一致的，两个实验之间只差 ECA 这一个变量。

用法：
    conda activate sign
    python scripts\train_tt100k45_yolo26_eca_head_pretrained.py --dry-run   # 只看迁移报告，不训练
    python scripts\train_tt100k45_yolo26_eca_head_pretrained.py             # 正式训练
"""

from __future__ import annotations

import argparse
import difflib
import sys
import tempfile
from multiprocessing import freeze_support
from pathlib import Path

# 与项目其它脚本保持一致：使用本仓库内的 ultralytics
ULTRA_ROOT = r"E:\Code\Python\Traffic_Sign\ultralytics"
if ULTRA_ROOT not in sys.path:
    sys.path.insert(0, ULTRA_ROOT)

from ultralytics.models.yolo.detect import DetectionTrainer  # noqa: E402
from ultralytics.utils.patches import torch_load  # noqa: E402

PROJECT = r"E:\Code\Python\Traffic_Sign"
MODEL_YAML = rf"{PROJECT}\ultralytics\ultralytics\cfg\models\26\yolo26-eca-head.yaml"
DATA_YAML = rf"{PROJECT}\datasets\TT100K-45\TT100K-45.yaml"
PRETRAINED = rf"{PROJECT}\scripts\weights\yolo26n.pt"
RUN_NAME = "tt100k45_yolo26n_eca_head"


def train_overrides(project=rf"{PROJECT}\runs\train", name=RUN_NAME, exist_ok=False):
    """超参与 train_tt100k45_yolo26n.py / _eca.py 完全一致，只换了 model。"""
    return dict(
        model=MODEL_YAML,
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
        # 保存 / 训练控制
        project=project,
        name=name,
        exist_ok=exist_ok,
        patience=50,
        save=True,
        plots=True,
        verbose=True,
    )


def align_layers(src_types, tgt_types):
    """按顺序对齐两个层序列，返回 {目标层号: 源层号}。"""
    matcher = difflib.SequenceMatcher(None, src_types, tgt_types, autojunk=False)
    mapping = {}
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                mapping[j1 + k] = i1 + k
    return mapping


def transfer_weights(target, src_model):
    """把 src_model 里能对应上的权重按"层对齐"灌进 target。

    返回 (mapping, per_layer_counts, new_state_dict)
    """
    src_types = [type(m).__name__ for m in src_model.model]
    tgt_types = [type(m).__name__ for m in target.model]
    mapping = align_layers(src_types, tgt_types)

    # 自检：目标里没被对齐上的层，应该正好是新增的层
    unmapped = [i for i in range(len(tgt_types)) if i not in mapping]
    # 最后一层（Detect）必须对齐到源的最后一层
    if mapping.get(len(tgt_types) - 1) != len(src_types) - 1:
        raise RuntimeError(f"层对齐异常：Detect 未对齐到源 Detect（{mapping.get(len(tgt_types) - 1)} != {len(src_types) - 1}）")

    src_sd = src_model.float().state_dict()
    tgt_sd = target.state_dict()
    new_sd, per_layer = {}, {}
    for tgt_i, src_i in sorted(mapping.items()):
        prefix_src, prefix_tgt = f"model.{src_i}.", f"model.{tgt_i}."
        n = 0
        for k, v in src_sd.items():
            if k.startswith(prefix_src):
                tk = prefix_tgt + k[len(prefix_src):]
                if tk in tgt_sd and tgt_sd[tk].shape == v.shape:
                    new_sd[tk] = v
                    n += 1
        per_layer[tgt_i] = n
    return mapping, per_layer, new_sd, unmapped


def load_pretrained_module(path):
    """读取 .pt 检查点里的模型（优先 ema，与 ultralytics 的 load() 一致）。"""
    ckpt = torch_load(path, map_location="cpu")
    return ckpt.get("ema") or ckpt["model"]


def main(dry_run: bool = False, epochs: int | None = None, fraction: float | None = None, name: str | None = None):
    # dry-run 时把 runs 目录指向临时目录，避免在项目里留下空跑目录
    if dry_run:
        overrides = train_overrides(
            project=str(Path(tempfile.gettempdir()) / "ts_dryrun"), name="dryrun", exist_ok=True
        )
    else:
        overrides = train_overrides(name=name or RUN_NAME)
        if epochs is not None:
            overrides["epochs"] = epochs
        if fraction is not None:
            overrides["fraction"] = fraction

    trainer = DetectionTrainer(overrides=overrides)
    print(f"数据集类别数 nc = {trainer.data['nc']}")

    # 1) 按数据集的 nc 构建 ECA 模型（与 DetectionTrainer.get_model 内部完全一致）
    model = trainer.get_model(cfg=MODEL_YAML, weights=None, verbose=True)

    # 2) 按层对齐迁移预训练权重
    src = load_pretrained_module(PRETRAINED)
    if getattr(src, "is_fused", lambda: False)():
        print("注意：yolo26n.pt 是已 fuse 的推理权重，BN 等参数无法迁移（数量很少，影响有限）。")

    mapping, per_layer, new_sd, unmapped = transfer_weights(model, src)

    tgt_sd = model.state_dict()
    print()
    print("=" * 78)
    print("权重迁移报告")
    print("=" * 78)
    print(f"源模型    : {PRETRAINED}")
    print(f"           {len(src.model)} 层 / {sum(p.numel() for p in src.parameters()):,} 参数")
    print(f"目标模型  : {MODEL_YAML}")
    print(f"           {len(model.model)} 层 / {sum(p.numel() for p in model.parameters()):,} 参数")
    print(f"层对齐    : {len(mapping)} 个源层 -> 目标层")
    print(f"新增层    : {[(i, type(model.model[i]).__name__) for i in unmapped]}")
    print(f"迁移张量  : {len(new_sd)} / {len(tgt_sd)}")
    zero = [(i, type(model.model[i]).__name__) for i in sorted(per_layer) if per_layer[i] == 0]
    zero += [(i, type(model.model[i]).__name__ + ' [新增层]') for i in unmapped]
    print(f"未拿到预训练权重的层（预期 = 无参数的 Upsample/Concat + 新增的 ECA）: {sorted(zero)}")
    print("逐层迁移张量数:")
    for tgt_i, src_i in sorted(mapping.items()):
        t = type(model.model[tgt_i]).__name__
        print(f"   目标 {tgt_i:>3} ({t:<9}) <- 源 {src_i:>3}  迁移 {per_layer[tgt_i]:>3} 个张量")

    model.load_state_dict(new_sd, strict=False)

    # 3) 抽查：确认迁移真的生效（第 0 层卷积、以及第一个 ECA 之后的层）
    import torch  # noqa: PLC0415

    ck0_tgt = model.model[0].conv.weight.detach()
    ck0_src = src.model[0].conv.weight.detach()
    same0 = torch.equal(ck0_tgt, ck0_src)
    probe_tgt_i = 20          # 第一个 ECA 之后的 C3k2（源里是 19）
    probe_key = f"model.{probe_tgt_i}.cv1.conv.weight"
    same_probe = probe_key in new_sd and torch.equal(new_sd[probe_key], src.state_dict()[f"model.{mapping[probe_tgt_i]}.cv1.conv.weight"])
    print(f"抽查 layer 0 卷积   与源一致: {same0}")
    print(f"抽查 layer {probe_tgt_i} 卷积  与源一致: {same_probe}")

    # 4) 验证 trainer 会直接使用这个已初始化的模型（不会重建、不会丢权重）
    trainer.model = model
    kept = trainer.setup_model() is None and trainer.model is model
    print(f"trainer 保留已初始化的模型: {kept}   (setup_model 对 nn.Module 直接返回)")
    if not kept:
        raise RuntimeError("模型被 trainer 重建了，权重会丢失，请检查 ultralytics 版本")

    if dry_run:
        print()
        print("dry-run 结束：完成了模型构建 + 权重迁移 + trainer 校验，未开始训练。")
        return

    results = trainer.train()
    print(results)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="方案A（检测头前 ECA）+ yolo26n.pt 预训练迁移训练")
    ap.add_argument("--dry-run", action="store_true", help="只做权重迁移与校验，不训练")
    ap.add_argument("--epochs", type=int, default=None, help="覆盖训练轮数（默认 300），冒烟测试用 1")
    ap.add_argument("--fraction", type=float, default=None, help="只用部分训练数据（如 0.02 做冒烟测试）")
    ap.add_argument("--name", type=str, default=None, help="覆盖输出目录名（默认 tt100k45_yolo26n_eca_head）")
    args = ap.parse_args()
    freeze_support()
    main(args.dry_run, args.epochs, args.fraction, args.name)