# Traffic_Sign

基于 **TT100K 交通标志数据集**、**YOLO26n** 和 **ECA 通道注意力**的检测实验记录。

我在这个项目里主要做了三件事：

1. 从 TT100K 中整理出标注较充分的 **TT100K-45** 子集，建立可复现的检测基线；
2. 在 YOLO26n 上实现 ECA / ECARes，并排查模型接线、预训练权重迁移和训练缓存问题；
3. 完成 E0–E6（640）与 E6@1024 实验，记录每种方案的结果、训练状态和适用范围。

> 本仓库保存训练与评估脚本、修改后的 `ultralytics/` 源码、实验记录及 `runs/` 中的训练与测试集评估图表/指标。数据集、所有 `.pt` 权重文件（含预训练权重与训练产出的 `best.pt`/`last.pt`）以及本地实验记录博客不随仓库分发。

---

## 1. 实验结果

E0–E6 统一使用 `TT100K-45`、YOLO26n、`imgsz=640`（`batch=8`）；`E6@1024` 在 E6 基础上将输入提升至 `imgsz=1024`（`batch=4`，`nbs=64` 自动梯度累积），其余训练超参和数据划分保持一致。

### 1.1 验证集（val，610 张）结果

| 实验 | 方案 | 输入 | 参数量 | 实际轮数 | mAP50 | mAP50-95 | 状态 |
|---|---|---:|---:|---:|---:|---:|---|
| E0 | TT100K 221 类基线 | 640 | 2,708,646 | 192 | 0.1483 | 0.1015 | 验证集标注不完整，指标失真 |
| E1 | TT100K-45 基线 | 640 | 2,521,350 | 234 | 0.8113 | **0.6030** | 640 可靠基线 |
| E2 | backbone ECA（随机初始化） | 640 | 4,893,659 | 300 | 0.7971 | 0.5966 | 接线错误 + 初始化不对等，无效对比 |
| E3 | head ECA | 640 | 2,521,359 | 245 | 0.8122 | 0.5985 | 公平对比，无显著增益 |
| E4 | head ECARes | 640 | 2,521,359 | 247 | 0.8113 | 0.5969 | 公平对比，无显著增益 |
| E5 | backbone ECA | 640 | 2,521,359 | 300 | 0.8231 | 0.6099 | val 提升，但 test 泛化回落 |
| E6 | backbone ECARes | 640 | 2,521,359 | 300 | 0.8239 | **0.6133** | 640 下 val/test 均最佳 |
| **E6@1024** | **backbone ECARes** | **1024** | **2,521,359** | **293** | **0.9091** | **0.6966** | **243 轮见顶早停，大幅超越 640（待测 test）** |

### 1.2 官方测试集（test，3,071 张）统一评估

使用 `scripts/eval_test_set.py` 对 E1、E3、E4、E5、E6 的 `best.pt` 在 3,071 张独立 test 集上统一评测（`imgsz=640`）：

| 实验 | 方案 | Precision | Recall | F1 | mAP50 | 较 E1 | mAP75 | mAP50-95 | 较 E1 | 推理耗时 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E1 | TT100K-45 基线 | 0.8313 | 0.7408 | 0.7834 | 0.8117 | 基准 | 0.7211 | 0.6049 | 基准 | 2.50 ms |
| E3 | head ECA | 0.8202 | 0.7424 | 0.7793 | 0.8109 | -0.0008 | 0.7253 | 0.6058 | +0.0009 | 2.48 ms |
| E4 | head ECARes | 0.8159 | 0.7447 | 0.7787 | 0.8084 | -0.0033 | 0.7173 | 0.6019 | -0.0030 | 2.47 ms |
| E5 | backbone ECA | 0.8099 | 0.7469 | 0.7771 | 0.8030 | -0.0088 | 0.7216 | 0.5983 | -0.0066 | 2.53 ms |
| **E6** | **backbone ECARes** | **0.8409** | 0.7422 | **0.7885** | **0.8197** | **+0.0079** | **0.7323** | **0.6119** | **+0.0070** | 2.51 ms |

当前结论：

- **提高输入分辨率带来跨越式提升（`E6@1024` vs `E6@640`）**：将输入从 `640` 提升至 `1024` 后，val 上 `mAP50-95` 从 `0.6133` 跃升至 **`0.6966`**（**`+0.0833`**），`mAP50` 峰值从 `0.8239` 跃升至 **`0.9091`**（**`+8.52%`**），Recall 从 `0.7512` 大幅提升至 **`0.8696`**（**`+11.84%`**），F1 达到 **`0.8542`**。训练在第 243 轮见顶、第 293 轮触发 `patience=50` 正常早停（耗时 11.24 h），已充分收敛，直接验证了小目标空间分辨率是 640 设定下的核心瓶颈。
- **在 640 分辨率下，E6（backbone ECARes）是唯一在 val 和独立 test 上均稳定超越基线的方案**：仅增加 9 个参数、推理耗时基本不变（`2.51 ms` vs `2.50 ms`），在 test 集上取得 `mAP50-95 = 0.6119`（`+0.0070`）、`mAP50 = 0.8197`（`+0.0079`）、`mAP75 = 0.7323`（`+0.0112`）、`Precision = 0.8409`、`F1 = 0.7885`，且在 45 个类别中有 28 类优于 E1、30 类优于 E5。val→test 仅波动 `-0.0014`，泛化稳定。
- **E5（backbone ECA）在 test 集上出现明显泛化回落**：虽然 val 上达到 `0.6099`（`+0.0069`），但 test 上跌至 `0.5983`（低于基线 `-0.0066`，val→test 落差 `-0.0116`，仅 19/45 类优于 E1）。这印证了在 Backbone 端直接插入普通乘性 Sigmoid 门控会扰动预训练特征尺度，容易对 train/val 划分过拟合；而 E6 的零初始化残差门控保护了预训练起点，从而把上游通道校准的收益稳定泛化到了 test 集。
- **Head 端（E3、E4）在 val 和 test 上均无显著增益**：E3 在 test 上为 `0.6058`（`+0.0009`），E4 为 `0.6019`（`-0.0030`），与基线基本持平或略低。
- **综合 2×2 对照结论**：**“位置（Backbone 融合前）”和“恒等初始化残差门控（ECARes）”缺一不可**——位置决定了通道校准能否影响后续多尺度融合，残差恒等初始化决定了上游改动能否在不损伤预训练特征的前提下泛化。
- E1、E3、E4、E5、E6 的训练曲线均正常收敛，没有出现明显的验证损失失控；E5 与 E6 在 260–300 轮进入平台期，学习率衰减至 `0.0004`，均已基本收敛。
- E2 不能作为有效对比：它同时存在模型接线错误和未加载预训练权重两个变量。

---

## 2. 项目结构

### 2.1 GitHub 仓库内容

仓库内上传的所有目录与文件说明如下（`*.pt` 权重、数据集与本地博客不上传）：

```text
Traffic_Sign/
├── README.md                                       # 项目说明、实验结果与复现指南
├── LICENSE                                         # MIT 开源许可证（原创脚本与文档）
├── .gitignore                                      # Git 忽略规则（排除数据集、*.pt 权重、博客与缓存）
│
├── .codex/                                         # Codex 本地环境配置
│   └── environments/
│       └── environment.toml                        #   自动激活 conda sign 环境的配置
│
├── .idea/                                          # PyCharm / IDEA 工程配置
│   ├── .gitignore                                  #   IDE 内部忽略规则（排除 workspace.xml）
│   ├── Traffic_Sign.iml                            #   项目模块定义
│   ├── misc.xml                                    #   Python 解释器与项目杂项配置
│   ├── modules.xml                                 #   模块索引配置
│   ├── vcs.xml                                     #   Git 版本控制映射配置
│   └── inspectionProfiles/                         #   代码静态检查配置（Project_Default.xml 等）
│
├── scripts/                                        # 数据处理、训练、评估、自检与对比脚本
│   ├── convert_tt100k_45.py                        #   将原始 TT100K annotations.json 转为 45 类 YOLO 标注
│   ├── split_tt100k_45.py                          #   按 seed=42 从训练集划出 10% 作为 TT100K-45 验证集
│   ├── rebuild_dataset_cache.py                    #   冒烟测试后重建全量数据集标签 *.cache 文件
│   ├── train_TT100K_baseline.py                    #   E0：原始 TT100K 221 类基线训练脚本
│   ├── train_tt100k_45_yolo26n.py                  #   E1：TT100K-45 YOLO26n 基线训练脚本（640）
│   ├── train_tt100k45_yolo26_eca.py                #   E2：早期 backbone ECA 训练脚本（已废弃）
│   ├── train_tt100k45_yolo26_eca_head.py           #   head ECA 从零训练对照脚本
│   ├── train_tt100k45_yolo26_eca_head_pretrained.py #  E3 主脚本：按层对齐迁移预训练权重，支持 --model/--imgsz/--batch
│   ├── train_tt100k45_e4_eca_head_res.py           #   E4 薄启动脚本：head ECARes（640）
│   ├── train_tt100k45_e5_eca_skip.py               #   E5 薄启动脚本：backbone ECA（640）
│   ├── train_tt100k45_e6_eca_skip_res.py           #   E6 薄启动脚本：backbone ECARes（640）
│   ├── train_tt100k45_e1_1024.py                   #   E1@1024 薄启动脚本：YOLO26n 基线高分辨率对照
│   ├── train_tt100k45_e6_1024.py                   #   E6@1024 薄启动脚本：backbone ECARes 高分辨率对照
│   ├── eval_test_set.py                            #   在官方 test 集（3,071 张）上统一评估 E1/E3/E4/E5/E6
│   ├── check_model_wiring.py                       #   模型接线自检：检查 ECA 数量/通道、Detect 输入与幽灵层
│   ├── compare_runs.py                             #   汇总多实验 results.csv 指标并绘制对比曲线
│   ├── check_eca.py                                #   早期自检：打印 yolo26-eca 模型各层类名
│   ├── test_eca.py                                 #   早期自检：验证 yolo26-eca.yaml 加载与参数统计
│   ├── test_eca_yaml.py                            #   早期自检：验证原生 yolo26.yaml 加载与参数统计
│   ├── test_forward.py                             #   早期自检：验证 yolo26-eca 640×640 随机张量前向传播
│   └── test_ultra.py                               #   早期自检：确认导入的是本仓库内的 ultralytics 源码
│
├── ultralytics/                                    # 包含本项目改动的完整 Ultralytics 框架源码（AGPL-3.0）
│   ├── pyproject.toml / LICENSE / README.md        #   框架构建配置、许可证与官方说明
│   ├── docs/ / examples/ / tests/ / docker/        #   框架自带文档、示例、单元测试与容器配置
│   └── ultralytics/                                #   框架核心代码包（本项目主要改动如下）
│       ├── nn/modules/eca.py                       #     [新增] ECA 与零初始化残差门控 ECARes 模块实现
│       ├── nn/modules/__init__.py                  #     [修改] 导出 ECA / ECARes 模块
│       ├── nn/tasks.py                             #     [修改] 在 parse_model 中注册 ECA / ECARes 解析逻辑
│       ├── data/dataset.py                         #     [修改] 数据集标签缓存读取加固
│       └── cfg/models/26/                          #     YOLO26 模型结构配置目录
│           ├── yolo26-eca.yaml                     #       [新增] E2 早期 backbone ECA 配置（历史记录）
│           ├── yolo26-eca-head.yaml                #       [新增] E3 配置：head 融合后乘性 ECA
│           ├── yolo26-eca-head-res.yaml            #       [新增] E4 配置：head 融合后残差 ECARes
│           ├── yolo26-eca-skip.yaml                #       [新增] E5 配置：backbone skip 融合前乘性 ECA
│           └── yolo26-eca-skip-res.yaml            #       [新增] E6 配置：backbone skip 融合前残差 ECARes
│
└── runs/                                           # 实验输出图表与指标汇总（不含 *.pt 权重文件）
    ├── train/                                      #   各实验训练过程日志、指标与可视化图表
    │   ├── tt100k_baseline/                        #     E0：221 类基线训练产物
    │   ├── tt100k45_yolo26n_baseline/              #     E1：45 类基线训练产物
    │   ├── tt100k45_yolo26n_eca/                   #     E2：旧版 backbone ECA 训练产物
    │   ├── tt100k45_yolo26n_eca_head/              #     E3：head ECA 训练产物
    │   ├── tt100k45_yolo26n_eca_head_res/          #     E4：head ECARes 训练产物
    │   ├── tt100k45_yolo26n_eca_skip/              #     E5：backbone ECA 训练产物
    │   ├── tt100k45_yolo26n_eca_skip_res/          #     E6：backbone ECARes 训练产物（640）
    │   ├── tt100k45_yolo26n_eca_skip_res_1024/     #     E6@1024：backbone ECARes 高分辨率训练产物（1024）
    │   └── _compare/                               #     多实验对比汇总图（compare.png）
    └── eval_test/                                  #   官方 test 集（3,071 张）统一评估产物
        ├── summary.csv                             #     E1/E3/E4/E5/E6 汇总指标表（CSV）
        ├── summary.json                            #     E1/E3/E4/E5/E6 汇总指标表（JSON）
        ├── per_class_ap.csv                        #     45 个类别在各模型上的 test mAP50-95 对照表
        ├── E1_tt100k45_yolo26n_baseline/           #     E1 test 集混淆矩阵、PR/F1 曲线与预测预览
        ├── E3_tt100k45_yolo26n_eca_head/           #     E3 test 集混淆矩阵、PR/F1 曲线与预测预览
        ├── E4_tt100k45_yolo26n_eca_head_res/       #     E4 test 集混淆矩阵、PR/F1 曲线与预测预览
        ├── E5_tt100k45_yolo26n_eca_skip/           #     E5 test 集混淆矩阵、PR/F1 曲线与预测预览
        └── E6_tt100k45_yolo26n_eca_skip_res/       #     E6 test 集混淆矩阵、PR/F1 曲线与预测预览
```

每个 `runs/train/<实验名>/` 目录均保留了 `args.yaml`（完整训练超参）、`results.csv`（逐轮指标与损失）、`results.png`（训练曲线）、混淆矩阵、`BoxP/R/F1/PR_curve.png`、TensorBoard `events.out.tfevents.*` 以及训练/验证批次预览图；`weights/best.pt` 与 `weights/last.pt` 仅保留在本地，不随仓库上传。

### 2.2 仅保留在本地的内容（`.gitignore` 排除）

以下内容体量较大或属于个人记录，由 `.gitignore` 排除，不上传至 GitHub：

```text
Traffic_Sign/
├── datasets/                        # [本地] TT100K 原始数据与 TT100K-45 划分（含 images/、labels/、*.yaml）
├── weights/                         # [本地] COCO 预训练权重 yolo26n.pt（scripts/weights/、ultralytics/weights/ 同步排除）
├── runs/train/*/weights/            # [本地] 各实验训练产出的 best.pt 与 last.pt 权重文件
├── 实验记录博客.md                   # [本地] 个人长篇实验记录博客
└── __pycache__/ / *.egg-info/       # [本地] Python 字节码与包元数据缓存
```

> 从 GitHub 克隆本仓库后，只需自行准备 `datasets/TT100K-45/` 数据集和 COCO 预训练权重 `yolo26n.pt`，即可直接配合仓库内的 `ultralytics/` 源码与 `scripts/` 复现训练和评估。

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

训练前还需在本地自行准备：

```text
weights/yolo26n.pt           # COCO 预训练权重（同步放到 scripts/weights/ 或 ultralytics/weights/）
datasets/TT100K-45/          # 准备好的 45 类数据集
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
| `train_tt100k45_e6_eca_skip_res.py` | E6：backbone ECARes（640） |
| `train_tt100k45_e6_1024.py` | E6@1024：backbone ECARes 高分辨率对照（`imgsz=1024`） |
| `train_tt100k45_e1_1024.py` | E1@1024：YOLO26n 基线高分辨率对照（`imgsz=1024`） |
| `check_model_wiring.py` | 模型接线、通道和幽灵层检查 |
| `compare_runs.py` | 汇总多个实验的指标并绘制对比曲线 |
| `eval_test_set.py` | 在官方 test 集（3,071 张）上统一评估 E1/E3/E4/E5/E6 并输出汇总与分类别 AP |
| `check_eca.py`、`test_eca.py` 等 | 早期开发阶段的小型验证脚本 |

主训练脚本支持以下参数：

```bash
--model {eca_head,eca_head_res,eca_skip,eca_skip_res}
--dry-run
--epochs 1
--fraction 0.02
--imgsz 1024
--batch 4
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

- val 集最佳 `mAP50 = 0.8231`，`mAP50-95 = 0.6099`（较基线 `+0.0069`），260–300 轮进入平台期，已充分收敛；
- **独立 test 集（3,071 张）上回落至 `mAP50 = 0.8030`、`mAP50-95 = 0.5983`**（低于基线 `-0.0066`，val→test 落差 `-0.0116`，仅 19/45 类优于 E1）；
- 结论：普通乘性 Sigmoid 门控在 Backbone 端破坏了初始预训练特征尺度，虽然能在较小验证集上取得更高分，但泛化能力反而受损。

### E6：backbone ECARes

在 E5 的 Backbone P3、P4、P5 skip 位置将乘性 Sigmoid 门控替换为零初始化 Tanh 残差门控（ECARes），补齐 2×2 对照矩阵。训练跑满 300 轮（未触发 patience=50 早停），最佳指标出现在第 287 轮：

- val 集最佳 `mAP50-95 = 0.6133`（较基线 `+0.0103`），`mAP50` 峰值 `0.8239`（第 282 轮），最佳点出现在关闭 Mosaic 之前，最后 13 轮未再突破，已基本收敛；
- 第 1 轮 `mAP50-95 = 0.0702`，高于 E5 的 `0.0650` 且更接近基线的 `0.0762`，说明恒等初始化在 Backbone 端减轻了初始特征扰动；
- **独立 test 集（3,071 张）上保持最佳**：`mAP50-95 = 0.6119`（较基线 `+0.0070`，较 E5 `+0.0136`）、`mAP50 = 0.8197`（`+0.0079`）、`mAP75 = 0.7323`（`+0.0112`）、`Precision = 0.8409`、`F1 = 0.7885`，45 类中 28 类优于 E1、30 类优于 E5；
- 结论：E6 是 640 分辨率下唯一在 val 与 test 上均稳定超越基线的方案，说明 Backbone 端通道校准需要配合恒等初始化残差门控才能获得可靠泛化增益。

### E6@1024：backbone ECARes 高分辨率对照

在 E6 相同模型结构与预训练对齐迁移基础上，仅将输入分辨率从 `640` 提升至 `1024`（原图 `2048×2048` 整 1/2 缩放，适配 8 GB 显存设 `batch=4`，`nbs=64` 自动梯度累积）。总耗时 11.24 小时，第 243 轮见顶、第 293 轮触发 `patience=50` 早停：

- val 集最佳 `mAP50-95 = 0.6966`（较 E6@640 **`+0.0833`**，较 E1@640 **`+0.0936`**），对应 `mAP50 = 0.9086`（峰值 `0.9091` @ ep 204，较 E6@640 **`+8.52%`**）；
- Precision `0.8393`（后期稳定在 ~`0.845`）、Recall **`0.8696`**（较 E6@640 **`+11.84%`**）、F1 **`0.8542`**；
- 收敛速度与最终状态均显著改善：第 50 轮即达 `mAP50-95 = 0.6101`（接近 E6@640 满训峰值），200 轮后验证损失走平（`val/box_loss` 降至 `0.964`、`val/cls_loss` 降至 `0.494`），早停充分收敛；
- 结论：大幅涨点主要由 Recall 跃升驱动，验证了 TT100K-45 在 640 下大量 `<16 px` 极小目标被漏检的瓶颈分析。下一步需在官方 test 集（`imgsz=1024`）评估其独立泛化与推理耗时，并补齐 `E1@1024` 基线对照。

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

| 位置 | 乘性门控（val / test） | 残差门控（val / test） |
|---|---|---|
| head 融合后 | E3：0.5985 / 0.6058 | E4：0.5969 / 0.6019 |
| backbone 融合前 | E5：0.6099 / 0.5983 | **E6：0.6133 / 0.6119** |

E3–E6 的 2×2 对照与官方 test 集独立评估均已完成：**E6（backbone ECARes）是唯一在 val 与 test 上稳定超越基线的方案**（test `mAP50-95 = 0.6119`，较基线 `+0.0070`、较 E5 `+0.0136`）。

对 `TT100K-45` 验证集的尺度统计表明，原图分辨率为 `2048×2048`，在 `imgsz=640` 下目标长边中位数仅 `12.1 px`，`< 16 px` 的极小目标占比高达 **67.1%**（COCO-small 占 `95.4%`）；将输入提升至 `imgsz=1024`（原图整 1/2 缩放）后，长边中位数升至 `19.3 px`，`< 16 px` 占比可降至 **39.2%**。

高分辨率对照矩阵 `(E1 / E6) × (640 / 1024)` 当前进度（val / test `mAP50-95`）：

| 模型 | 640（val / test） | 1024（val / test） |
|---|---|---|
| E1（YOLO26n 基线） | 0.6030 / 0.6049 | 待训练 |
| **E6（Backbone ECARes）** | **0.6133 / 0.6119** | **0.6966 / 待评测** |

下一步计划：

1. **补齐 `E1 @ 1024`**（`python scripts/train_tt100k45_e1_1024.py`）：作为高分辨率基线，验证 `ECARes` 在 `imgsz=1024` 下是否依然稳定优于基线，避免混淆分辨率红利与结构改进；
2. **在官方 test 集（3,071 张）以 `imgsz=1024` 统一评估 `E1@1024` 与 `E6@1024`**，量化 1024 下的独立泛化精度、推理耗时（对比 640 的 `2.51 ms`）以及弱势类别改善幅度；
3. 视高分辨率对照结果，决定是否进一步引入小目标检测层（如 P2）/ 多尺度融合改进或多 seed 复现。

---

## 11. 许可证说明

本项目的原创脚本和文档采用 **MIT License**，完整条款见 [LICENSE](LICENSE)。

MIT 许可证允许他人自由使用、修改和分发本项目代码，但需要保留版权和许可声明。第三方内容仍遵循各自许可证：

- `ultralytics` 遵循其对应版本的 AGPL-3.0 许可证；
- TT100K 数据集遵循其官方使用条款，仅限非商业用途；
- 如果准备公开分发修改后的框架源码，请先确认相关许可证要求。
