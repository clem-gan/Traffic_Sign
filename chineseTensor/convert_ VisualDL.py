import pandas as pd
from visualdl import LogWriter

csv_path = "E:/Code/Python/Traffic_Sign/runs/train/tt100k_baseline/results.csv"
# 注意：改成一个全新的、和 TensorBoard 日志不混在一起的目录
vdl_log_dir = "E:/Code/Python/Traffic_Sign/vdl_logs/tt100k_baseline"

df = pd.read_csv(csv_path)

# 你的 CSV 里实际存在的列 → VisualDL 里显示的标签
columns_to_log = {
    'train/box_loss': 'train/box_loss',
    'train/cls_loss': 'train/cls_loss',
    'train/l1_loss':  'train/l1_loss',
    'val/box_loss':   'val/box_loss',
    'val/cls_loss':   'val/cls_loss',
    'val/l1_loss':    'val/l1_loss',
    'metrics/precision(B)':  'metrics/precision',
    'metrics/recall(B)':     'metrics/recall',
    'metrics/mAP50(B)':      'metrics/mAP50',
    'metrics/mAP50-95(B)':   'metrics/mAP50-95',
    'lr/pg0': 'lr/pg0',
    'lr/pg1': 'lr/pg1',
    'lr/pg2': 'lr/pg2',
    'lr/pg3': 'lr/pg3',
    'lr/pg4': 'lr/pg4',
    'lr/pg5': 'lr/pg5',
    'lr/pg6': 'lr/pg6',
    'lr/pg7': 'lr/pg7',
}

with LogWriter(logdir=vdl_log_dir) as writer:
    for _, row in df.iterrows():
        epoch = int(row['epoch'])
        for csv_col, vdl_tag in columns_to_log.items():
            if csv_col in df.columns:
                writer.add_scalar(vdl_tag, row[csv_col], epoch)

print("转换完成！日志已保存在：", vdl_log_dir)