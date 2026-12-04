# -*- coding: utf-8 -*-
"""在 TT100K-45 官方 test 集（3,071 张）上统一评估 E1 / E3 / E4 / E5 / E6。

用法（PowerShell）：
    conda activate sign
    python scripts/eval_test_set.py

可选参数：
    python scripts/eval_test_set.py --models E1 E5 E6
    python scripts/eval_test_set.py --batch 8 --workers 2
    python scripts/eval_test_set.py --dry-run
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import sys
import tempfile
from multiprocessing import freeze_support
from pathlib import Path

# 避免 Windows 下的无界面绘图、配置目录权限和 polars CPU 检测问题
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("POLARS_SKIP_CPU_CHECK", "1")
os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(tempfile.gettempdir()) / "yolo_cfg"))

REPO = Path(__file__).resolve().parents[1]
ULTRA_ROOT = REPO / "ultralytics"
if str(ULTRA_ROOT) not in sys.path:
    sys.path.insert(0, str(ULTRA_ROOT))

DATA_YAML = REPO / "datasets" / "TT100K-45" / "TT100K-45.yaml"
TRAIN_RUNS_DIR = REPO / "runs" / "train"
DEFAULT_OUT_DIR = REPO / "runs" / "eval_test"

EXPERIMENTS = [
    ("E1", "TT100K-45 基线", "tt100k45_yolo26n_baseline"),
    ("E3", "Head ECA", "tt100k45_yolo26n_eca_head"),
    ("E4", "Head ECARes", "tt100k45_yolo26n_eca_head_res"),
    ("E5", "Backbone ECA", "tt100k45_yolo26n_eca_skip"),
    ("E6", "Backbone ECARes", "tt100k45_yolo26n_eca_skip_res"),
    ("E1_1024", "TT100K-45 基线 (1024)", "tt100k45_yolo26n_baseline_1024"),
    ("E6_1024", "Backbone ECARes (1024)", "tt100k45_yolo26n_eca_skip_res_1024"),
]
DEFAULT_MODELS = ["E1", "E3", "E4", "E5", "E6"]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="在 TT100K-45 test 集上统一评估 E1/E3/E4/E5/E6 及 1024 高分辨率对照")
    ap.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
        choices=[e[0] for e in EXPERIMENTS],
        help="要评估的实验编号（默认 640 组: E1 E3 E4 E5 E6；1024 组可传 E1_1024 E6_1024）",
    )
    ap.add_argument("--weights", default="best.pt", help="权重文件名（默认 best.pt）")
    ap.add_argument("--imgsz", type=int, default=640, help="输入分辨率（默认 640）")
    ap.add_argument("--batch", type=int, default=16, help="评估 batch size（默认 16，显存紧张可改为 8）")
    ap.add_argument("--workers", type=int, default=2, help="DataLoader workers（默认 2）")
    ap.add_argument("--device", default="", help="设备，留空自动选择 GPU，或填 0 / cpu")
    ap.add_argument("--out", default=str(DEFAULT_OUT_DIR), help="结果输出目录")
    ap.add_argument("--no-plots", action="store_true", help="不生成混淆矩阵和 PR/F1 曲线图")
    ap.add_argument("--dry-run", action="store_true", help="只检查权重与数据路径，不执行评估")
    return ap.parse_args()


def print_markdown_table(rows: list[dict]) -> None:
    base_row = next((r for r in rows if r["exp"] == "E1"), None) or next(
        (r for r in rows if r["exp"] == "E1_1024"), None
    )
    base_exp = base_row["exp"] if base_row else None
    base_map95 = base_row["mAP50_95"] if base_row else None
    base_map50 = base_row["mAP50"] if base_row else None

    print("\n" + "=" * 100)
    print("TT100K-45 官方 test 集统一评估结果")
    print("=" * 100)
    header = "| 实验 | 方案 | Precision | Recall | mAP50 | 较基线 | mAP50-95 | 较基线 | mAP75 | Infer(ms) |"
    sep = "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    print(header)
    print(sep)
    for r in rows:
        d50 = f"{r['mAP50'] - base_map50:+.4f}" if base_map50 is not None and r["exp"] != base_exp else "—"
        d95 = f"{r['mAP50_95'] - base_map95:+.4f}" if base_map95 is not None and r["exp"] != base_exp else "—"
        print(
            f"| {r['exp']} | {r['desc']} | {r['precision']:.4f} | {r['recall']:.4f} | "
            f"{r['mAP50']:.4f} | {d50} | {r['mAP50_95']:.4f} | {d95} | "
            f"{r['mAP75']:.4f} | {r['infer_ms']:.2f} |"
        )
    print("=" * 100)


def main() -> int:
    args = parse_args()
    out_dir = Path(args.out).resolve()

    selected = [e for e in EXPERIMENTS if e[0] in args.models]
    print(f"数据配置: {DATA_YAML}")
    if not DATA_YAML.exists():
        raise FileNotFoundError(f"找不到数据配置: {DATA_YAML}")

    tasks = []
    for exp_id, desc, run_name in selected:
        weight_path = TRAIN_RUNS_DIR / run_name / "weights" / args.weights
        exists = weight_path.exists()
        print(f"  [{exp_id}] {desc:16s} -> {weight_path} ({'OK' if exists else 'MISSING'})")
        if not exists:
            raise FileNotFoundError(f"找不到权重文件: {weight_path}")
        tasks.append((exp_id, desc, run_name, weight_path))

    if args.dry_run:
        print("\n[dry-run] 路径检查全部通过，未执行评估。")
        return 0

    import torch
    from ultralytics import YOLO

    out_dir.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict] = []
    per_class_records: dict[int, dict] = {}
    class_names: dict[int, str] = {}

    for exp_id, desc, run_name, weight_path in tasks:
        print(f"\n>>> 开始评估 {exp_id} ({desc}) | 权重: {weight_path}")
        model = YOLO(str(weight_path))
        metrics = model.val(
            data=str(DATA_YAML),
            split="test",
            imgsz=args.imgsz,
            batch=args.batch,
            workers=args.workers,
            device=args.device,
            project=str(out_dir),
            name=f"{exp_id}_{run_name}",
            exist_ok=True,
            plots=not args.no_plots,
            verbose=True,
        )

        p = float(metrics.box.mp)
        r = float(metrics.box.mr)
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        speed = getattr(metrics, "speed", {}) or {}

        row = {
            "exp": exp_id,
            "desc": desc,
            "run_name": run_name,
            "weights": str(weight_path),
            "precision": round(p, 6),
            "recall": round(r, 6),
            "f1": round(f1, 6),
            "mAP50": round(float(metrics.box.map50), 6),
            "mAP75": round(float(metrics.box.map75), 6),
            "mAP50_95": round(float(metrics.box.map), 6),
            "preprocess_ms": round(float(speed.get("preprocess", 0.0)), 3),
            "infer_ms": round(float(speed.get("inference", 0.0)), 3),
            "postprocess_ms": round(float(speed.get("postprocess", 0.0)), 3),
        }
        summary_rows.append(row)

        # 记录每个类别的 AP50-95，方便后续做细粒度误差分析
        names = getattr(metrics, "names", None) or getattr(model, "names", {})
        if isinstance(names, dict) and not class_names:
            class_names = {int(k): str(v) for k, v in names.items()}
        maps = getattr(metrics.box, "maps", None)
        if maps is not None:
            for cls_idx, ap_val in enumerate(maps):
                rec = per_class_records.setdefault(
                    cls_idx, {"cls_id": cls_idx, "cls_name": class_names.get(cls_idx, str(cls_idx))}
                )
                rec[f"{exp_id}_mAP50_95"] = round(float(ap_val), 6)

        del model, metrics
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 保存汇总 CSV / JSON
    summary_csv = out_dir / "summary.csv"
    with open(summary_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    summary_json = out_dir / "summary.json"
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary_rows, f, ensure_ascii=False, indent=2)

    if per_class_records:
        per_class_csv = out_dir / "per_class_ap.csv"
        fieldnames = ["cls_id", "cls_name"] + [f"{r['exp']}_mAP50_95" for r in summary_rows]
        with open(per_class_csv, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for cls_idx in sorted(per_class_records):
                writer.writerow(per_class_records[cls_idx])

    print_markdown_table(summary_rows)
    print(f"\n汇总已保存至: {summary_csv}")
    print(f"JSON 已保存至: {summary_json}")
    if per_class_records:
        print(f"分类别 AP 已保存至: {out_dir / 'per_class_ap.csv'}")
    return 0


if __name__ == "__main__":
    freeze_support()
    sys.exit(main())
