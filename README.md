# Traffic_Sign

基于 **TT100K 交通标志数据集**、**YOLO26n** 和 **ECA 通道注意力**的检测实验记录。

我在这个项目里主要做了四件事：

1. 从 TT100K 中整理出标注较充分的 **TT100K-45** 子集，建立可复现的检测基线；
2. 在 YOLO26n 上实现 ECA / ECARes，并排查模型接线、预训练权重迁移和训练缓存问题；
3. 完成 E0–E6（640）与 E1@1024 / E6@1024 高分辨率对照实验，记录每种方案的结果、训练状态和适用范围；
4. 搭建了基于 FastAPI 与 HTML5 Canvas 的**单图交通标志可视化识别系统**（默认 `E6@1024`，支持 45 类中文语义与交规解析、小目标裁剪放大及模型/阈值交互切换）。

> 本仓库保存训练与评估脚本、Web 可视化系统源码（`web/` 与 `run_web.py`）、修改后的 `ultralytics/` 源码、实验记录及 `runs/` 中的训练与测试集评估图表/指标。数据集、所有 `.pt` 权重文件（含预训练权重与训练产出的 `best.pt`/`last.pt`）以及本地实验记录博客不随仓库分发。

---

## 1. 实验结果

E0–E6 统一使用 `TT100K-45`、YOLO26n、`imgsz=640`（`batch=8`）；`E1@1024` 与 `E6@1024` 在对应模型基础上将输入提升至 `imgsz=1024`（`batch=4`，`nbs=64` 自动梯度累积），其余训练超参和数据划分保持一致。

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
| E1@1024 | TT100K-45 基线 | 1024 | 2,521,350 | 227 | 0.9048 | 0.6937 | 177 轮见顶、227 轮早停，1024 基线 |
| **E6@1024** | **backbone ECARes** | **1024** | **2,521,359** | **293** | **0.9091** | **0.6966** | **243 轮见顶早停，val/test 全场最佳** |

### 1.2 官方测试集（test，3,071 张）统一评估

使用 `scripts/eval_test_set.py` 对 `640` 组（输出至 `runs/eval_test/`）与 `1024` 组（输出至 `runs/eval_test_1024/`）的 `best.pt` 在 3,071 张独立 test 集上统一评测（`较基线` 按同分辨率 `E1` 计算）：

| 实验 | 方案 | 输入 | Precision | Recall | F1 | mAP50 | 较基线 | mAP75 | mAP50-95 | 较基线 | 推理耗时 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E1 | TT100K-45 基线 | 640 | 0.8313 | 0.7408 | 0.7834 | 0.8117 | 基准 | 0.7211 | 0.6049 | 基准 | 2.50 ms |
| E3 | head ECA | 640 | 0.8202 | 0.7424 | 0.7793 | 0.8109 | -0.0008 | 0.7253 | 0.6058 | +0.0009 | 2.48 ms |
| E4 | head ECARes | 640 | 0.8159 | 0.7447 | 0.7787 | 0.8084 | -0.0033 | 0.7173 | 0.6019 | -0.0030 | 2.47 ms |
| E5 | backbone ECA | 640 | 0.8099 | 0.7469 | 0.7771 | 0.8030 | -0.0088 | 0.7216 | 0.5983 | -0.0066 | 2.53 ms |
| E6 | backbone ECARes | 640 | 0.8409 | 0.7422 | 0.7885 | 0.8197 | +0.0079 | 0.7323 | 0.6119 | +0.0070 | 2.51 ms |
| E1@1024 | TT100K-45 基线 | 1024 | 0.8805 | **0.8648** | 0.8726 | 0.9117 | 基准 | 0.8446 | 0.7014 | 基准 | 6.43 ms |
| **E6@1024** | **backbone ECARes** | **1024** | **0.8948** | 0.8588 | **0.8764** | **0.9155** | **+0.0038** | **0.8497** | **0.7054** | **+0.0040** | 6.53 ms |

当前结论：

- **高分辨率是决定性提升，且 `E6@1024` 在独立 test 上创造最佳成绩**：将输入从 `640` 提升至 `1024` 后，`E6@1024` 在 test 集上取得 **`mAP50-95 = 0.7054`**（较 `E1@1024` `0.7014` **`+0.0040`**，较 `E6@640` `0.6119` **`+0.0935`**，较 `E1@640` `0.6049` **`+0.1005`**）、**`mAP50 = 0.9155`**、**`mAP75 = 0.8497`**、**`Precision = 0.8948`**、**`F1 = 0.8764`**；相比 `E1@1024` 在 45 个类别中有 26 类胜出，相比 `E6@640` 在 45 个类别上 100% 全部提升。单图纯推理耗时 `6.53 ms`（约 153 FPS，端到端仍 >110 FPS on RTX 4060 Laptop）。
- **`E6` 在全部四组对照评测中稳定战胜基线 `E1`**：`640 val +0.0103`、`640 test +0.0070`、`1024 val +0.0029`、`1024 test +0.0040`，验证了仅增加 9 个参数的 Backbone 端 `ECARes` 在高低分辨率下均具备有效增益。
- **在 640 分辨率下，E6（backbone ECARes）是唯一在 val 和独立 test 上均稳定超越基线的方案**：仅增加 9 个参数、推理耗时基本不变（`2.51 ms` vs `2.50 ms`），在 test 集上取得 `mAP50-95 = 0.6119`（`+0.0070`）、`mAP50 = 0.8197`（`+0.0079`）、`mAP75 = 0.7323`（`+0.0112`）、`Precision = 0.8409`、`F1 = 0.7885`，且在 45 个类别中有 28 类优于 E1、30 类优于 E5。val→test 仅波动 `-0.0014`，泛化稳定。
- **E5（backbone ECA）在 test 集上出现明显泛化回落**：虽然 val 上达到 `0.6099`（`+0.0069`），但 test 上跌至 `0.5983`（低于基线 `-0.0066`，val→test 落差 `-0.0116`，仅 19/45 类优于 E1）。这印证了在 Backbone 端直接插入普通乘性 Sigmoid 门控会扰动预训练特征尺度，容易对 train/val 划分过拟合；而 E6 的零初始化残差门控保护了预训练起点，从而把上游通道校准的收益稳定泛化到了 test 集。
- **Head 端（E3、E4）在 val 和 test 上均无显著增益**：E3 在 test 上为 `0.6058`（`+0.0009`），E4 为 `0.6019`（`-0.0030`），与基线基本持平或略低。
- **综合 2×2 对照结论**：**“位置（Backbone 融合前）”和“恒等初始化残差门控（ECARes）”缺一不可**——位置决定了通道校准能否影响后续多尺度融合，残差恒等初始化决定了上游改动能否在不损伤预训练特征的前提下泛化。
- E1、E3、E4、E5、E6 的训练曲线均正常收敛，没有出现明显的验证损失失控；E5 与 E6 在 260–300 轮进入平台期，学习率衰减至 `0.0004`，均已基本收敛。
- E2 不能作为有效对比：它同时存在模型接线错误和未加载预训练权重两个变量。

---

## 2. Web 可视化识别系统

为了直观展示检测模型在真实复杂街景下的识别效果，项目基于 **FastAPI + 原生 HTML5 Canvas / ES6** 实现了单图交通标志可视化识别系统（运行于 `conda activate sign` 环境，无需额外安装依赖）。

### 2.1 系统运行实例

下图为系统加载测试街景 `9264.jpg`（`2048×2048`）并使用默认推荐模型 `Backbone ECARes (1024)`（`E6_1024`）执行检测的界面截图：系统在单张复杂道路场景中准确框出 **#1 禁止掉头（`p5`，禁令标志，82.1%，`39×38 px`）** 与 **#2 注意合流（`w59`，警告标志，55.5%，`30×27 px`，自动标记为“小目标”）**，并在右侧卡片展示局部裁剪放大图与对应交规驾驶提示（CUDA 推理耗时 `9.9 ms` / `101.3 FPS`）。

![Web 可视化识别系统运行实例](docs/images/web_demo_ui.png)

### 2.2 核心功能

- **多方式单图输入**：支持点击上传、拖拽上传、`Ctrl+V` 剪贴板粘贴（JPG / PNG / WebP / BMP），并可从本地 `datasets/TT100K-45/images/test/` 自动抽取 6 张多类别街景一键体验；
- **模型与参数交互切换**：支持在已训练的 7 组模型权重（`E6_1024`、`E1_1024`、`E6_640`、`E1_640`、`E5_640`、`E4_640`、`E3_640`）间切换，支持 `1024 / 640` 分辨率切换、`Conf` / `IoU` 滑动调节，以及针对近景紧裁切单标志的**“特写留白”**（四周自动填充 25% 边界并还原坐标）；
- **45 类中文交规解析与小目标放大**：内置 `TT100K-45` 完整 45 类中文名称、三大类配色徽章（指示蓝 / 警告琥珀 / 禁令红）与驾驶提示，自动对 `< 32 px` 目标标记“小目标”并生成外扩 20% 的局部放大缩略图；
- **画布双向联动与导出**：支持原图/标注切换、标签显隐切换、画布检测框与右侧结果卡片悬停/点击双向联动，以及带中文标注框的 PNG 图片导出；右上角可随时打开“支持类别表（45 类）”弹窗查阅完整目录。

### 2.3 启动方式与接口

在激活 `sign` 环境且本地已放置对应训练权重 `runs/train/*/weights/best.pt` 后，运行：

```powershell
conda activate sign
python run_web.py
```

启动后在浏览器访问 `http://127.0.0.1:8000`（可通过 `--host` / `--port` 自定义监听地址与端口）。

| 接口 | 方法 | 说明 |
|---|---|---|
| `/` | `GET` | 返回 Web 系统前端页面 |
| `/api/info` | `GET` | 查询可用模型列表、当前计算设备（CUDA / CPU）与 45 类目录 |
| `/api/samples` | `GET` | 返回本地测试集抽取的内置街景示例列表（无本地数据集时返回空数组） |
| `/api/detect` | `POST` | 接收 `image_base64` 或 `sample_name` 及推理参数，返回检测框、局部裁剪图、耗时与交规解析 |

---

## 3. 项目结构

### 3.1 GitHub 仓库内容

仓库内上传的所有目录与文件说明如下（`*.pt` 权重、数据集与本地博客不上传）：

```text
Traffic_Sign/
├── README.md                                       # 项目说明、实验结果、Web 系统与复现指南
├── LICENSE                                         # MIT 开源许可证（原创脚本与文档）
├── .gitignore                                      # Git 忽略规则（排除数据集、*.pt 权重、博客与缓存）
├── run_web.py                                      # Web 可视化系统启动入口（默认 127.0.0.1:8000）
│
├── docs/
│   └── images/
│       └── web_demo_ui.png                         # Web 可视化识别系统运行实例截图
│
├── web/                                            # 单图交通标志可视化识别 Web 系统
│   ├── __init__.py                                 #   包标记文件
│   ├── app.py                                      #   FastAPI 后端服务与静态资源托管
│   ├── detector.py                                 #   基于本地 ultralytics 的多模型单图推理引擎
│   ├── sign_catalog.py                             #   TT100K-45 全部 45 类中文名称与交规提示映射
│   └── static/                                     #   前端静态页面与交互逻辑
│       ├── index.html                              #     主页面与 45 类支持目录弹窗
│       ├── style.css                               #     浅色工程风格样式表
│       └── app.js                                  #     Canvas 绘制、框-卡双向联动与接口调用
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
    │   ├── tt100k45_yolo26n_baseline/              #     E1：45 类基线训练产物（640）
    │   ├── tt100k45_yolo26n_baseline_1024/         #     E1@1024：45 类基线高分辨率训练产物（1024）
    │   ├── tt100k45_yolo26n_eca/                   #     E2：旧版 backbone ECA 训练产物
    │   ├── tt100k45_yolo26n_eca_head/              #     E3：head ECA 训练产物
    │   ├── tt100k45_yolo26n_eca_head_res/          #     E4：head ECARes 训练产物
    │   ├── tt100k45_yolo26n_eca_skip/              #     E5：backbone ECA 训练产物
    │   ├── tt100k45_yolo26n_eca_skip_res/          #     E6：backbone ECARes 训练产物（640）
    │   ├── tt100k45_yolo26n_eca_skip_res_1024/     #     E6@1024：backbone ECARes 高分辨率训练产物（1024）
    │   └── _compare/                               #     多实验对比汇总图（compare.png）
    ├── eval_test/                                  #   640 组官方 test 集（3,071 张）统一评估产物
    │   ├── summary.csv                             #     E1/E3/E4/E5/E6 汇总指标表（CSV）
    │   ├── summary.json                            #     E1/E3/E4/E5/E6 汇总指标表（JSON）
    │   ├── per_class_ap.csv                        #     45 个类别在各模型上的 test mAP50-95 对照表
    │   ├── E1_tt100k45_yolo26n_baseline/           #     E1 test 集混淆矩阵、PR/F1 曲线与预测预览
    │   ├── E3_tt100k45_yolo26n_eca_head/           #     E3 test 集混淆矩阵、PR/F1 曲线与预测预览
    │   ├── E4_tt100k45_yolo26n_eca_head_res/       #     E4 test 集混淆矩阵、PR/F1 曲线与预测预览
    │   ├── E5_tt100k45_yolo26n_eca_skip/           #     E5 test 集混淆矩阵、PR/F1 曲线与预测预览
    │   └── E6_tt100k45_yolo26n_eca_skip_res/       #     E6 test 集混淆矩阵、PR/F1 曲线与预测预览
    └── eval_test_1024/                             #   1024 组官方 test 集（3,071 张）统一评估产物
        ├── summary.csv                             #     E1@1024 与 E6@1024 汇总指标表（CSV）
        ├── summary.json                            #     E1@1024 与 E6@1024 汇总指标表（JSON）
        ├── per_class_ap.csv                        #     45 个类别在 1024 下的 test mAP50-95 对照表
        ├── E1_1024_tt100k45_yolo26n_baseline_1024/ #     E1@1024 test 集混淆矩阵、PR/F1 曲线与预测预览
        └── E6_1024_tt100k45_yolo26n_eca_skip_res_1024/ # E6@1024 test 集混淆矩阵、PR/F1 曲线与预测预览
```

每个 `runs/train/<实验名>/` 目录均保留了 `args.yaml`（完整训练超参）、`results.csv`（逐轮指标与损失）、`results.png`（训练曲线）、混淆矩阵、`BoxP/R/F1/PR_curve.png`、TensorBoard `events.out.tfevents.*` 以及训练/验证批次预览图；`weights/best.pt` 与 `weights/last.pt` 仅保留在本地，不随仓库上传。

### 3.2 仅保留在本地的内容（`.gitignore` 排除）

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

## 4. 环境要求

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

## 5. 数据集

### 5.1 TT100K-45 的构建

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

### 5.2 类别

完整映射见数据配置 `TT100K-45.yaml`，按 TT100K 命名规则分为：

- 指示类：`i2 i4 i5 il100 il60 il80 io ip`
- 警告类：`w13 w32 w55 w57 w59 wo`
- 禁令类：`p10 p11 p12 p19 p23 p26 p27 p3 p5 p6 pg ph4 ph4.5 ph5 pl100 pl120 pl20 pl30 pl40 pl5 pl50 pl60 pl70 pl80 pm20 pm30 pm55 pn pne po pr40`

### 5.3 标签缓存

部分数据训练会改变标签缓存内容。完成冒烟测试后，需要重建全量缓存：

```bash
python scripts/rebuild_dataset_cache.py
```

否则正式训练可能只使用冒烟测试中的图片数量。

---

## 6. 模型方案

### 6.1 ECA

ECA 使用全局平均池化和一维卷积建模通道关系，再通过门控对特征加权。每个 ECA 层只有 3 个参数，额外开销很小。

```text
输入特征 → 全局平均池化 → Conv1d(k=3) → Sigmoid → 通道加权
```

### 6.2 ECARes

ECARes 在 ECA 的基础上使用残差门控，并将卷积核初始化为零：

```text
输出 = 输入 × (1 + tanh(conv(pool(输入))))
```

初始化时 `conv = 0`，因此输出严格等于输入，不会在训练开始前破坏预训练特征。

### 6.3 变体

| 变体 | 插入位置 | 门控形式 | 对应实验 |
|---|---|---|---|
| `eca_head` | head 融合后 | 乘性 Sigmoid | E3 |
| `eca_head_res` | head 融合后 | 残差 Tanh，零初始化 | E4 |
| `eca_skip` | backbone 融合前 | 乘性 Sigmoid | E5 |
| `eca_skip_res` | backbone 融合前 | 残差 Tanh，零初始化 | E6 |

### 6.4 接线自检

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

### 6.5 预训练权重迁移

插入 ECA 后，层索引发生变化，直接按参数名加载只能覆盖部分层。项目使用 `difflib.SequenceMatcher` 对源模型和目标模型的层类型序列对齐，再按层迁移形状匹配的张量。

当前迁移结果：

- 按层对齐：迁移 `606 / 711` 个张量；
- 直接按参数名加载：只迁移 `348 / 711` 个张量；
- E3 / E4 / E5 / E6 相对基线均只增加 9 个参数。

### 6.6 神经网络修改思路（概览）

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

## 7. 训练方法

### 7.1 统一超参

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

### 7.2 标准流程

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

## 8. 脚本说明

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

## 9. 实验记录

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

### E1@1024：YOLO26n 基线高分辨率对照

与 `E6@1024` 使用完全相同的 `imgsz=1024`、`batch=4` 与训练超参（仅去掉 Backbone 端的 3 个 ECARes 模块），用于剥离高分辨率红利与结构改进贡献。总耗时 8.76 小时，第 177 轮见顶、第 227 轮触发 `patience=50` 早停：

- val 集最佳 `mAP50-95 = 0.6937`（较 E1@640 **`+0.0907`**），对应 `mAP50 = 0.9036`（峰值 `0.9048` @ ep 164，较 E1@640 **`+9.35%`**）；
- **独立 test 集（3,071 张）**：`mAP50-95 = 0.7014`（较 E1@640 **`+0.0965`**）、`mAP50 = 0.9117`、`mAP75 = 0.8446`、`Precision = 0.8805`、`Recall = 0.8648`、`F1 = 0.8726`，单图推理 `6.43 ms`；
- 验证损失在 170 轮后完全走平（`val/box_loss` 稳定在 `0.970`、`val/cls_loss` 在 `0.503–0.505`），早停充分收敛。

### E6@1024：backbone ECARes 高分辨率对照

在 E6 相同模型结构与预训练对齐迁移基础上，仅将输入分辨率从 `640` 提升至 `1024`（原图 `2048×2048` 整 1/2 缩放，适配 8 GB 显存设 `batch=4`，`nbs=64` 自动梯度累积）。总耗时 11.24 小时，第 243 轮见顶、第 293 轮触发 `patience=50` 早停：

- val 集最佳 `mAP50-95 = 0.6966`（较 E6@640 **`+0.0833`**，较 `E1@1024` **`+0.0029`**），对应 `mAP50 = 0.9086`（峰值 `0.9091` @ ep 204，较 `E1@1024` **`+0.43%`**）；
- **独立 test 集（3,071 张）保持全场最佳**：`mAP50-95 = 0.7054`（较 `E1@1024` **`+0.0040`**，较 `E6@640` **`+0.0935`**）、`mAP50 = 0.9155`、`mAP75 = 0.8497`、`Precision = 0.8948`、`Recall = 0.8588`、`F1 = 0.8764`，单图推理 `6.53 ms`；
- 分类别统计显示，45 个类别中 `E6@1024` 有 26 类高于 `E1@1024`，且相对 `E6@640` 在 **45 个类别上 100% 全部提升**；
- 结论：高分辨率贡献了绝大部分精度跃升，同时仅 9 个参数的 Backbone `ECARes` 在 `1024` 的 val 与 test 上仍保持稳定正向增益，无过拟合且几乎不增加推理耗时。

---

## 10. 已知问题

### 10.1 缓存被部分数据训练覆盖

使用 `--fraction < 1` 训练后，需要运行：

```bash
python scripts/rebuild_dataset_cache.py
```

### 10.2 YAML 插层导致引用偏移

修改模型 YAML 后，必须运行 `check_model_wiring.py`，重点检查 `Detect.from` 和 `Concat.from`。

### 10.3 离线环境需要本地预训练权重

AMP 自检可能读取 `ultralytics/weights/yolo26n.pt`。离线环境中需要提前放置权重文件。

### 10.4 历史脚本路径问题

部分早期脚本使用写死的 Windows 路径。如果在新机器上复现 E0–E2，需要先修改脚本中的项目路径。

---

## 11. 后续计划

E3–E6 组成一个 2×2 对照：

| 位置 | 乘性门控（val / test） | 残差门控（val / test） |
|---|---|---|
| head 融合后 | E3：0.5985 / 0.6058 | E4：0.5969 / 0.6019 |
| backbone 融合前 | E5：0.6099 / 0.5983 | **E6：0.6133 / 0.6119** |

E3–E6 的 2×2 对照与官方 test 集独立评估均已完成：**E6（backbone ECARes）是唯一在 val 与 test 上稳定超越基线的方案**（test `mAP50-95 = 0.6119`，较基线 `+0.0070`、较 E5 `+0.0136`）。

对 `TT100K-45` 验证集的尺度统计表明，原图分辨率为 `2048×2048`，在 `imgsz=640` 下目标长边中位数仅 `12.1 px`，`< 16 px` 的极小目标占比高达 **67.1%**（COCO-small 占 `95.4%`）；将输入提升至 `imgsz=1024`（原图整 1/2 缩放）后，长边中位数升至 `19.3 px`，`< 16 px` 占比可降至 **39.2%**。

高分辨率对照矩阵 `(E1 / E6) × (640 / 1024)` 已全部完成（val / test `mAP50-95`）：

| 模型 | 640（val / test） | 1024（val / test） |
|---|---|---|
| E1（YOLO26n 基线） | 0.6030 / 0.6049 | 0.6937 / 0.7014 |
| **E6（Backbone ECARes）** | **0.6133 / 0.6119** | **0.6966 / 0.7054** |

本阶段核心工作已收尾归档。后续若继续深入，可围绕剩余瓶颈展开：

1. **长尾弱势类与杂类优化**：`runs/eval_test_1024/per_class_ap.csv` 显示，`1024` 下剩余最低类别主要集中于极少样本警告类（`wo` 0.475、`w32` 0.477、`w13` 0.548、`w55` 0.592）及“其他类”杂类（`ip` 0.523、`po` 0.621），后续可尝试 copy-paste 或类别均衡采样；
2. **结构与验证补充**：视部署算力预算引入 P2（stride=4）小目标检测层，或在多随机种子及含纯背景负样本的场景下进一步验证稳定性与误报率。

---

## 12. 许可证说明

本项目的原创脚本和文档采用 **MIT License**，完整条款见 [LICENSE](LICENSE)。

MIT 许可证允许他人自由使用、修改和分发本项目代码，但需要保留版权和许可声明。第三方内容仍遵循各自许可证：

- `ultralytics` 遵循其对应版本的 AGPL-3.0 许可证；
- TT100K 数据集遵循其官方使用条款，仅限非商业用途；
- 如果准备公开分发修改后的框架源码，请先确认相关许可证要求。
