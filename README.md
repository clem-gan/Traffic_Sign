# Traffic_Sign

基于 **TT100K 交通标志数据集**、**YOLO26n** 和 **ECA 通道注意力**的检测实验记录。

我在这个项目里主要做了三件事：

1. 从 TT100K 中整理出标注较充分的 **TT100K-45** 子集，建立可复现的检测基线；
2. 在 YOLO26n 上实现 ECA / ECARes，并排查模型接线、预训练权重迁移和训练缓存问题；
3. 完成 E0–E5 实验，记录每种方案的结果、训练状态和适用范围。

> 本仓库主要保存训练脚本和实验记录。数据集、本地 `ultralytics/` 源码、预训练权重和新增训练输出不随仓库分发；早期提交中保留的历史产物仅用于记录。

---

## 1. 实验结果

统一使用 `TT100K-45`、YOLO26n、640 输入分辨率。除 E0 外，训练超参和数据划分保持一致。

| 实验 | 方案 | 初始化 | 参数量 | 实际轮数 | mAP50 | mAP50-95 | 状态 |
|---|---|---|---:|---:|---:|---:|---|
| E0 | TT100K 221 类基线 | COCO 预训练 | 2,708,646 | 192 | 0.1483 | 0.1015 | 验证集标注不完整，指标失真 |
| E1 | TT100K-45 基线 | COCO 预训练 | 2,521,350 | 234 | 0.8113 | **0.6030** | 可靠基线 |
| E2 | backbone ECA | 随机初始化 | 4,893,659 | 300 | 0.7971 | 0.5966 | 接线错误 + 初始化不对等，无效对比 |
| E3 | head ECA | 按层对齐迁移预训练 | 2,521,359 | 245 | 0.8122 | 0.5985 | 公平对比，无显著增益 |
| E4 | head ECARes | 按层对齐迁移预训练 | 2,521,359 | 247 | 0.8113 | 0.5969 | 公平对比，无显著增益 |
| E5 | backbone ECA | 按层对齐迁移预训练 | 2,521,359 | 300 | 0.8231 | **0.6099** | 训练跑满 300 轮，当前最佳 |
| E6 | backbone ECARes | 按层对齐迁移预训练 | 2,521,359 | — | — | — | 已实现，待训练 |

当前结论：

- E1 是本项目的可靠基线，最佳 `mAP50-95 = 0.6030`。
- **E5 是目前表现最好的方案**，`mAP50 = 0.8231`（+1.18%）、`mAP50-95 = 0.6099`（+0.0069），Recall 从 0.7297 提升到 0.7579。E5 训练跑满 300 轮未触发早停，最佳指标出现在第 293 轮。
- E5 的领先不完全依赖最后 10 轮关闭 Mosaic：在第 268 轮（关闭 Mosaic 前）就已达到 `mAP50-95 = 0.6097`，高于 E1 的峰值 `0.6030`。
- E3 相对 E1 的 `mAP50-95` 变化为 `-0.0045`，在当前验证集规模下属于随机波动范围。
- E4 使用零初始化残差门控，第 1 轮指标恢复到基线附近，但最终指标没有超过基线。
- E1、E3、E4、E5 的训练曲线均正常收敛，没有出现明显的验证损失失控。
- 对比 E3（Head 端）和 E5（Backbone 端）：同一个 ECA 模块放在 Backbone skip 输出后、融合前的效果优于放在 Head 融合后、Detect 前，表明通道校准在更早位置介入可以更好地影响后续多尺度融合。
- E2 不能作为有效对比：它同时存在模型接线错误和未加载预训练权重两个变量。

---

## 2. 项目结构

### 2.1 GitHub 仓库内容

```text
Traffic_Sign/
├── README.md
├── LICENSE
├── .gitignore
└── scripts/
    ├── convert_tt100k_45.py
    ├── split_tt100k_45.py
    ├── rebuild_dataset_cache.py
    ├── train_TT100K_baseline.py
    ├── train_tt100k_45_yolo26n.py
    ├── train_tt100k45_yolo26_eca.py
    ├── train_tt100k45_yolo26_eca_head.py
    ├── train_tt100k45_yolo26_eca_head_pretrained.py
    ├── train_tt100k45_e4_eca_head_res.py
    ├── train_tt100k45_e5_eca_skip.py
    ├── train_tt100k45_e6_eca_skip_res.py
    ├── check_model_wiring.py
    ├── compare_runs.py
    └── check_eca.py / test_eca.py / test_eca_yaml.py / test_forward.py / test_ultra.py
```

`.gitignore` 已排除以下内容的新增上传：

- `datasets/`：TT100K 与 TT100K-45 数据；
- `ultralytics/`：本地修改过的框架源码；
- `weights/`：预训练权重；
- `runs/`：训练输出；
- `vdl_logs/`、VisualDL 日志；
- `.codex/`、`__pycache__/`、Python 字节码。

> 如果你从 GitHub 克隆仓库，需要自行准备数据、预训练权重以及包含 ECA / ECARes 实现的 `ultralytics` 源码，否则训练脚本无法直接运行。

### 2.2 完整本地项目结构

下面是开发和训练时的完整目录。标注“上传”的会进入 GitHub 仓库；标注“本地”的主要用于数据处理、模型训练和实验记录，不随仓库分发。

```text
Traffic_Sign/
├── README.md                         # [上传] 项目说明与实验记录
├── LICENSE                          # [上传] MIT 许可证
├── .gitignore                       # [上传] 忽略规则
│
├── scripts/                         # [上传] 数据处理、训练、自检和对比脚本
│   ├── convert_tt100k_45.py
│   ├── split_tt100k_45.py
│   ├── rebuild_dataset_cache.py
│   ├── train_TT100K_baseline.py
│   ├── train_tt100k_45_yolo26n.py
│   ├── train_tt100k45_yolo26_eca.py
│   ├── train_tt100k45_yolo26_eca_head.py
│   ├── train_tt100k45_yolo26_eca_head_pretrained.py
│   ├── train_tt100k45_e4_eca_head_res.py
│   ├── train_tt100k45_e5_eca_skip.py
│   ├── train_tt100k45_e6_eca_skip_res.py
│   ├── check_model_wiring.py
│   ├── compare_runs.py
│   └── check_eca.py / test_eca.py / test_eca_yaml.py / test_forward.py / test_ultra.py
│
├── datasets/                        # [本地] TT100K 与 TT100K-45 数据集
│   ├── TT100K/
│   │   ├── data/                    #   原始标注和划分文件
│   │   ├── images/{train,val,test}/
│   │   ├── labels/{train,val,test}/
│   │   └── TT100K.yaml
│   └── TT100K-45/
│       ├── images/{train,val,test}/
│       ├── labels/{train,val,test}/
│       ├── val_ids.txt
│       └── TT100K-45.yaml
│
├── ultralytics/                     # [本地] 修改过的 ultralytics 源码
│   └── ultralytics/
│       ├── nn/modules/eca.py        #   ECA / ECARes 实现
│       ├── nn/tasks.py              #   模型解析注册
│       ├── data/dataset.py          #   缓存读取加固
│       └── cfg/models/26/           #   YOLO26 ECA 变体配置
│
├── weights/                         # [本地] 预训练权重
│   └── yolo26n.pt
│
├── runs/                            # [本地] 训练输出与实验结果
│   └── train/
│       ├── tt100k_baseline/         #   E0
│       ├── tt100k45_yolo26n_baseline/ # E1
│       ├── tt100k45_yolo26n_eca/    #   E2
│       ├── tt100k45_yolo26n_eca_head/ # E3
│       ├── tt100k45_yolo26n_eca_head_res/ # E4
│       ├── tt100k45_yolo26n_eca_skip/    # E5
│       ├── tt100k45_yolo26n_eca_skip_res/ # E6（待训练）
│       └── _compare/                #   多实验对比图
│
├── chineseTensor/                   # [本地] VisualDL 转换脚本和日志
├── vdl_logs/                        # [本地] VisualDL 日志
├── .codex/                          # [本地] 本地工具配置
└── .idea/                           # [本地] IDE 配置
```

每个训练目录通常包含 `args.yaml`、`results.csv`、`results.png`、混淆矩阵、PR/F1 曲线、训练和验证批次预览，以及 `weights/best.pt`、`weights/last.pt`。

---

## 3. 环境要求

开发环境：

| 项目 | 版本 |
|---|---|
| 操作系统 | Windows 10 / 11 |
| Python | 3.11 |
| PyTorch | 2.14.0 + cu126 |
| GPU | NVIDIA RTX 4060 Laptop，8 GB |
| ultralytics | 8.4.164，使用包含本项目改动的本地源码 |

激活环境：

```bash
conda activate sign
```

建议设置以下环境变量，避免配置目录权限和无界面绘图问题：

```powershell
$env:YOLO_CONFIG_DIR = Join-Path $env:TEMP "yolo_cfg"
$env:MPLBACKEND = "Agg"
$env:POLARS_SKIP_CPU_CHECK = "1"
```

`POLARS_SKIP_CPU_CHECK=1` 用于绕过当前环境中 polars 的 CPU 特性检测问题；如果本机没有该问题，可以省略。

训练前还需要准备：

```text
ultralytics/                 # 包含 ECA / ECARes 实现的本地源码
weights/yolo26n.pt           # COCO 预训练权重
datasets/TT100K-45/          # 准备好的 45 类数据集
runs/train/                  # 训练输出目录，可由脚本自动创建
```

---

## 4. 数据集

### 4.1 TT100K-45 的构建

TT100K 原始数据包含 221 类，但只有约 45 类具有较充足的训练实例；原始验证集中又有大量图片不含标注目标，会严重影响指标。因此我构建了 TT100K-45：

1. 使用 `scripts/convert_tt100k_45.py` 读取 `annotations.json`；
2. 只保留 45 个经典类别，将标注转换为 YOLO 归一化 `xywh` 格式；
3. 丢弃不包含任何 45 类目标的图片；
4. 使用 `scripts/split_tt100k_45.py` 从训练集划出 10% 作为验证集，固定 `seed=42`；
5. 保留官方 test 划分，用于后续独立评估。

最终规模：

| 划分 | 图片数 | 目标实例数 | 说明 |
|---|---:|---:|---|
| train | 5,495 | 13,887 | 全部包含至少一个 45 类目标 |
| val | 610 | 1,600 | 从原 train 划出，固定 seed |
| test | 3,071 | — | 含 45 类目标的官方 test 图片 |

### 4.2 类别

完整映射见数据配置 `TT100K-45.yaml`，按 TT100K 命名规则分为：

- 指示类：`i2 i4 i5 il100 il60 il80 io ip`
- 警告类：`w13 w32 w55 w57 w59 wo`
- 禁令类：`p10 p11 p12 p19 p23 p26 p27 p3 p5 p6 pg ph4 ph4.5 ph5 pl100 pl120 pl20 pl30 pl40 pl5 pl50 pl60 pl70 pl80 pm20 pm30 pm55 pn pne po pr40`

### 4.3 标签缓存

部分数据训练会改变标签缓存内容。完成冒烟测试后，需要重建全量缓存：

```bash
python scripts/rebuild_dataset_cache.py
```

否则正式训练可能只使用冒烟测试中的图片数量。

---

## 5. 模型方案

### 5.1 ECA

ECA 使用全局平均池化和一维卷积建模通道关系，再通过门控对特征加权。每个 ECA 层只有 3 个参数，额外开销很小。

```text
输入特征 → 全局平均池化 → Conv1d(k=3) → Sigmoid → 通道加权
```

### 5.2 ECARes

ECARes 在 ECA 的基础上使用残差门控，并将卷积核初始化为零：

```text
输出 = 输入 × (1 + tanh(conv(pool(输入))))
```

初始化时 `conv = 0`，因此输出严格等于输入，不会在训练开始前破坏预训练特征。

### 5.3 变体

| 变体 | 插入位置 | 门控形式 | 对应实验 |
|---|---|---|---|
| `eca_head` | head 融合后 | 乘性 Sigmoid | E3 |
| `eca_head_res` | head 融合后 | 残差 Tanh，零初始化 | E4 |
| `eca_skip` | backbone 融合前 | 乘性 Sigmoid | E5 |
| `eca_skip_res` | backbone 融合前 | 残差 Tanh，零初始化 | E6 |

### 5.4 接线自检

在 YAML 中插入层后，层索引会整体后移，必须同步更新 `Detect.from` 和 `Concat.from`。我增加了 `scripts/check_model_wiring.py`，用于检查：

- ECA / ECARes 数量和通道数；
- Detect 三路输入的形状；
- 是否存在无人使用的幽灵层；
- 模型前向是否正常。

示例：

```bash
python scripts/check_model_wiring.py \
  --model ultralytics/ultralytics/cfg/models/26/yolo26-eca-head.yaml \
  --expect-eca 3 \
  --expect-channels 64,128,256
```

### 5.5 预训练权重迁移

插入 ECA 后，层索引发生变化，直接按参数名加载只能覆盖部分层。项目使用 `difflib.SequenceMatcher` 对源模型和目标模型的层类型序列对齐，再按层迁移形状匹配的张量。

当前迁移结果：

- 按层对齐：迁移 `606 / 711` 个张量；
- 直接按参数名加载：只迁移 `348 / 711` 个张量；
- E3 / E4 / E5 / E6 相对基线均只增加 9 个参数。

### 5.6 神经网络修改思路（概览）

我的修改原则是：**尽量保留已经验证有效的预训练主干，用尽量小的改动解决明确问题**，而不是一开始就大幅重写网络。

1. **先找瓶颈，再决定改哪里**  
   先通过训练曲线、混淆矩阵和错误样本判断问题来自数据、分辨率、特征融合还是模型容量，再选择修改位置。

2. **优先考虑轻量注意力**  
   ECA 这类模块参数少、接入成本低，适合先验证“通道特征是否需要重新加权”，避免过早增加复杂结构。

3. **比较不同插入位置**  
   同一个模块放在 backbone、neck 或 head 附近，作用并不相同。我通过固定其他条件，分别观察位置变化带来的影响。

4. **保护预训练初始化**  
   新增模块不能随意破坏原有特征。ECARes 的恒等初始化就是为了让网络在训练开始时与基线保持一致，再逐步学习是否需要调整。

5. **保持单变量对比**  
   每次只改变一个关键因素，例如注意力位置或门控形式，数据、超参和训练流程尽量不变，这样结果才容易解释。

6. **后续更关注小目标和多尺度**  
   交通标志在图像中普遍较小，后续方向会优先考虑多尺度特征、小目标检测和特征融合，而不是单纯堆叠注意力模块。

---

## 6. 训练方法

### 6.1 统一超参

| 参数 | 值 | 参数 | 值 |
|---|---|---|---|
| epochs | 300 | patience | 50 |
| imgsz | 640 | batch | 8 |
| workers | 2 | optimizer | auto |
| seed | 0 | deterministic | True |
| hsv_h / hsv_s / hsv_v | 0.015 / 0.7 / 0.4 | degrees | 10.0 |
| translate | 0.1 | scale | 0.5 |
| shear | 2.0 | perspective | 0.0005 |
| fliplr | 0.0 | mosaic | 1.0 |

`fliplr=0.0` 是有意设置：交通标志具有方向语义，水平翻转可能引入错误监督。

### 6.2 标准流程

以下命令假设已经准备好本地 `ultralytics/`、预训练权重和数据集。

```bash
# 1. 模型接线自检
python scripts/check_model_wiring.py \
  --model ultralytics/ultralytics/cfg/models/26/yolo26-eca-head.yaml \
  --expect-eca 3 \
  --expect-channels 64,128,256

# 2. 冒烟测试
python scripts/train_tt100k45_yolo26_eca_head_pretrained.py \
  --epochs 1 --fraction 0.02 --name smoke_test

# 3. 重建全量标签缓存
python scripts/rebuild_dataset_cache.py

# 4. 正式训练 E3
python scripts/train_tt100k45_yolo26_eca_head_pretrained.py

# 5. 对比结果
python scripts/compare_runs.py \
  --runs tt100k45_yolo26n_baseline tt100k45_yolo26n_eca_head
```

E4–E6 使用独立入口：

```bash
python scripts/train_tt100k45_e4_eca_head_res.py
python scripts/train_tt100k45_e5_eca_skip.py
python scripts/train_tt100k45_e6_eca_skip_res.py
```

---

## 7. 脚本说明

| 脚本 | 用途 |
|---|---|
| `convert_tt100k_45.py` | 原始 TT100K 转换为 45 类 YOLO 格式 |
| `split_tt100k_45.py` | 按固定 seed 划分训练集和验证集 |
| `rebuild_dataset_cache.py` | 重建全量标签缓存 |
| `train_TT100K_baseline.py` | E0：221 类基线 |
| `train_tt100k_45_yolo26n.py` | E1：45 类基线 |
| `train_tt100k45_yolo26_eca.py` | E2：旧版 backbone ECA，已废弃 |
| `train_tt100k45_yolo26_eca_head.py` | head ECA 从零训练对照 |
| `train_tt100k45_yolo26_eca_head_pretrained.py` | E3 主脚本，也支持 `--model` 切换 E3–E6 |
| `train_tt100k45_e4_eca_head_res.py` | E4：head ECARes |
| `train_tt100k45_e5_eca_skip.py` | E5：backbone ECA |
| `train_tt100k45_e6_eca_skip_res.py` | E6：backbone ECARes |
| `check_model_wiring.py` | 模型接线、通道和幽灵层检查 |
| `compare_runs.py` | 汇总多个实验的指标并绘制对比曲线 |
| `check_eca.py`、`test_eca.py` 等 | 早期开发阶段的小型验证脚本 |

主训练脚本支持以下参数：

```bash
--model {eca_head,eca_head_res,eca_skip,eca_skip_res}
--dry-run
--epochs 1
--fraction 0.02
--name smoke_test
```

---

## 8. 实验记录

### E0：221 类基线

在完整 TT100K 上训练，最终 `mAP50-95 = 0.1015`。由于验证集中大量图片没有标注目标，这个结果不能反映真实检测能力，因此转向 45 类子集。

### E1：45 类基线

建立 TT100K-45 后训练 YOLO26n，234 轮早停，最佳：

- `mAP50 = 0.8113`
- `mAP50-95 = 0.6030`

这是后续所有改进实验的基准。

### E2：第一次 ECA 尝试

在 backbone 末端插入 ECA，但存在两个问题：

1. 插入层后没有同步更新跨层引用，Detect 接错层并产生幽灵层；
2. 模型从零训练，而基线使用 COCO 预训练权重。

因此 E2 的 `0.5966` 不能用于判断 ECA 是否有效。

### E3：head ECA 公平对比

修复接线，并在 head 的三个融合块后插入 ECA，同时按层对齐迁移预训练权重。

- 最佳 `mAP50-95 = 0.5985`，相对基线 `-0.0045`；
- 参数量只增加 9；
- 训练正常收敛，没有明显过拟合；
- 结论：当前设定下，head ECA 没有带来可分辨的提升。

### E4：head ECARes

将乘性门控改为零初始化残差门控：

- 第 1 轮 `mAP50-95 = 0.0765`，接近基线的 `0.0762`；
- 说明恒等初始化确实保住了预训练起点；
- 最佳 `mAP50-95 = 0.5969`，仍与基线接近；
- 结论：修复初始扰动没有转化为最终精度提升。

### E5：backbone ECA

将 ECA 从 Head 融合后移到 Backbone 的 P3、P4、P5 skip 输出后（融合前），在 Neck 多尺度融合之前做通道校准。训练跑满 300 轮（未触发 patience=50 早停），最佳指标出现在第 293 轮：

- 最佳 `mAP50 = 0.8231`，`mAP50-95 = 0.6099`；
- 相对基线 `mAP50 +1.18%`、`mAP50-95 +0.69%`、Recall 从 0.7297 提升到 0.7579；
- 在第 268 轮（关闭 Mosaic 前）已达到 `mAP50-95 = 0.6097`，说明领先并非依赖最后阶段的增强切换；
- 结论：在相同参数量和预训练起点下，Backbone 端通道校准优于 Head 端。这是目前唯一明确超越基线的方案。

---

## 9. 已知问题

### 9.1 缓存被部分数据训练覆盖

使用 `--fraction < 1` 训练后，需要运行：

```bash
python scripts/rebuild_dataset_cache.py
```

### 9.2 YAML 插层导致引用偏移

修改模型 YAML 后，必须运行 `check_model_wiring.py`，重点检查 `Detect.from` 和 `Concat.from`。

### 9.3 离线环境需要本地预训练权重

AMP 自检可能读取 `ultralytics/weights/yolo26n.pt`。离线环境中需要提前放置权重文件。

### 9.4 历史脚本路径问题

部分早期脚本使用写死的 Windows 路径。如果在新机器上复现 E0–E2，需要先修改脚本中的项目路径。

---

## 10. 后续计划

E3–E6 组成一个 2×2 对照：

| 位置 | 乘性门控 | 残差门控 |
|---|---|---|
| head 融合后 | E3：0.5985 | E4：0.5969 |
| backbone 融合前 | **E5：0.6099** | E6：待训练 |

E5 已确认 Backbone 端通道校准优于 Head 端（E5 vs E3），且是目前唯一超越基线的方案。

下一步先完成 E6 的单次训练，补齐 2×2 矩阵，回答"在 Backbone 端，残差门控是否比普通乘性门控更好"。之后在官方 test 集（3,071 张）上对 E1、E3、E4、E5、E6 做统一独立评估，再判断是否需要做多 seed 重复。当前阶段不主动启动长时间训练，结果会继续更新到本 README。

---

## 11. 许可证说明

本项目的原创脚本和文档采用 **MIT License**，完整条款见 [LICENSE](LICENSE)。

MIT 许可证允许他人自由使用、修改和分发本项目代码，但需要保留版权和许可声明。第三方内容仍遵循各自许可证：

- `ultralytics` 遵循其对应版本的 AGPL-3.0 许可证；
- TT100K 数据集遵循其官方使用条款，仅限非商业用途；
- 如果准备公开分发修改后的框架源码，请先确认相关许可证要求。
