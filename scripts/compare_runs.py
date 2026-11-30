"""对比多个 runs/train/<name>/results.csv，输出指标汇总表并绘制对比曲线。

用法:
    conda run --no-capture-output -n sign python scripts/compare_runs.py
    conda run --no-capture-output -n sign python scripts/compare_runs.py --runs a b c --out runs/train/_compare/cmp.png
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
RUNS_DIR = REPO / "runs" / "train"

DEFAULT_RUNS = [
    "tt100k45_yolo26n_baseline",
    "tt100k45_yolo26n_eca_head",
]


def load(name: str) -> pd.DataFrame:
    path = RUNS_DIR / name / "results.csv"
    if not path.exists():
        raise FileNotFoundError(f"找不到 {path}")
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    return df


def summarize(name: str, df: pd.DataFrame) -> dict:
    m95 = df["metrics/mAP50-95(B)"]
    m50 = df["metrics/mAP50(B)"]
    best95 = int(m95.idxmax())
    best50 = int(m50.idxmax())
    last = df.iloc[-1]
    best_row = df.loc[best95]
    return {
        "run": name,
        "epochs": int(df["epoch"].iloc[-1]),
        "best95": m95.max(),
        "best95_ep": int(df.loc[best95, "epoch"]),
        "gap_to_end": int(df["epoch"].iloc[-1]) - int(df.loc[best95, "epoch"]),
        "best50": m50.max(),
        "best50_ep": int(df.loc[best50, "epoch"]),
        "end95": last["metrics/mAP50-95(B)"],
        "end50": last["metrics/mAP50(B)"],
        "best_epoch_box": best_row["train/box_loss"],
        "best_epoch_val_box": best_row["val/box_loss"],
        "end_train_box": last["train/box_loss"],
        "end_val_box": last["val/box_loss"],
        "end_train_cls": last["train/cls_loss"],
        "end_val_cls": last["val/cls_loss"],
        "min_val_box": df["val/box_loss"].min(),
        "min_val_cls": df["val/cls_loss"].min(),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=DEFAULT_RUNS)
    ap.add_argument("--out", default=str(REPO / "runs" / "train" / "_compare" / "compare.png"))
    args = ap.parse_args()

    data = {}
    rows = []
    for name in args.runs:
        df = load(name)
        data[name] = df
        rows.append(summarize(name, df))

    table = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print("=" * 110)
    print("指标汇总")
    print("=" * 110)
    print(table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print()
    print("说明: gap_to_end = 总轮数 - 最佳轮数（越大说明后面越久没提升，接近收敛/过拟合）")
    print("      best_epoch_* = 最佳轮当时的 train/val 损失；end_* = 最后一轮的损失")

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for name, df in data.items():
        ep = df["epoch"]
        axes[0][0].plot(ep, df["metrics/mAP50-95(B)"], label=name)
        axes[0][0].axvline(df.loc[df["metrics/mAP50-95(B)"].idxmax(), "epoch"], ls=":", lw=1, alpha=0.6)
        axes[0][1].plot(ep, df["metrics/mAP50(B)"], label=name)
        axes[1][0].plot(ep, df["train/box_loss"], label=f"{name} train")
        axes[1][0].plot(ep, df["val/box_loss"], ls="--", label=f"{name} val")
        axes[1][1].plot(ep, df["train/cls_loss"], label=f"{name} train")
        axes[1][1].plot(ep, df["val/cls_loss"], ls="--", label=f"{name} val")

    titles = ["mAP50-95 (val)", "mAP50 (val)", "box loss (train vs val)", "cls loss (train vs val)"]
    for ax, title in zip(axes.ravel(), titles):
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes[0][0].set_ylabel("mAP")
    axes[0][1].set_ylabel("mAP")
    axes[1][0].set_ylabel("loss")
    axes[1][1].set_ylabel("loss")

    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    print(f"\n对比图已保存: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
