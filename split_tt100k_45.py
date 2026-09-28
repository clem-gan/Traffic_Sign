from pathlib import Path
import random
import shutil


# ============================================================
# 1. 基本配置
# ============================================================

# TT100K-45 数据集根目录
DATASET_ROOT = Path(r"E:\Code\Python\Traffic_Sign\datasets\TT100K-45")

# 原始训练集
TRAIN_IMAGE_DIR = DATASET_ROOT / "images" / "train"
TRAIN_LABEL_DIR = DATASET_ROOT / "labels" / "train"

# 新建验证集
VAL_IMAGE_DIR = DATASET_ROOT / "images" / "val"
VAL_LABEL_DIR = DATASET_ROOT / "labels" / "val"

# 测试集
TEST_IMAGE_DIR = DATASET_ROOT / "images" / "test"
TEST_LABEL_DIR = DATASET_ROOT / "labels" / "test"

# YAML 文件
YAML_PATH = DATASET_ROOT / "TT100K-45.yaml"

# 验证集划分比例
VAL_RATIO = 0.10

# 固定随机种子，保证实验可复现
RANDOM_SEED = 42


# ============================================================
# 2. 支持的图片格式
# ============================================================

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}


# ============================================================
# 3. 获取图片文件
# ============================================================

def get_images(image_dir):
    """
    获取目录下所有图片。

    使用 suffix.lower() 避免 Windows 下
    .jpg 和 .JPG 被重复统计。
    """

    if not image_dir.exists():
        raise FileNotFoundError(
            f"图片目录不存在：{image_dir}"
        )

    images = []

    for p in image_dir.iterdir():
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
            images.append(p)

    # 排序，保证在相同随机种子下具有确定性
    images.sort(key=lambda x: x.name.lower())

    return images


# ============================================================
# 4. 检查图片和标签是否一一对应
# ============================================================

def check_pairs(image_dir, label_dir):
    """
    检查图片和 YOLO 标签是否一一对应。
    """

    images = get_images(image_dir)

    if not label_dir.exists():
        raise FileNotFoundError(
            f"标签目录不存在：{label_dir}"
        )

    labels = {
        p.stem: p
        for p in label_dir.iterdir()
        if p.is_file() and p.suffix.lower() == ".txt"
    }

    missing_labels = []
    for image in images:
        if image.stem not in labels:
            missing_labels.append(image.name)

    if missing_labels:
        print("\n[错误] 以下图片没有对应标签：")

        for name in missing_labels[:20]:
            print("  ", name)

        if len(missing_labels) > 20:
            print(
                f"  ……还有 {len(missing_labels) - 20} 个"
            )

        raise RuntimeError(
            f"发现 {len(missing_labels)} 张图片没有标签，"
            f"请检查数据集。"
        )

    print(
        f"[检查通过] {image_dir.name}: "
        f"{len(images)} 张图片，"
        f"{len(labels)} 个标签"
    )

    return images, labels


# ============================================================
# 5. 创建目录
# ============================================================

def create_directories():
    VAL_IMAGE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    VAL_LABEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


# ============================================================
# 6. 检查验证集目录是否已经存在数据
# ============================================================

def check_existing_val():

    existing_images = get_images(VAL_IMAGE_DIR)

    existing_labels = [
        p
        for p in VAL_LABEL_DIR.iterdir()
        if p.is_file() and p.suffix.lower() == ".txt"
    ]

    if existing_images or existing_labels:

        print("\n[警告]")
        print("验证集目录中已经存在数据：")

        print(
            f"  val 图片：{len(existing_images)}"
        )

        print(
            f"  val 标签：{len(existing_labels)}"
        )

        answer = input(
            "\n是否继续？"
            "\n如果继续，将不会自动删除已有文件。"
            "\n请输入 yes 继续："
        )

        if answer.lower() != "yes":
            print("操作已取消。")
            raise SystemExit


# ============================================================
# 7. 划分训练集和验证集
# ============================================================

def split_dataset():

    print("=" * 70)
    print("TT100K-45 数据集 Train / Val 划分")
    print("=" * 70)

    print(f"\n数据集：{DATASET_ROOT}")

    print(f"随机种子：{RANDOM_SEED}")

    print(f"验证集比例：{VAL_RATIO:.0%}")

    # --------------------------------------------------------
    # 检查目录
    # --------------------------------------------------------

    if not TRAIN_IMAGE_DIR.exists():
        raise FileNotFoundError(
            f"训练图片目录不存在：{TRAIN_IMAGE_DIR}"
        )

    if not TRAIN_LABEL_DIR.exists():
        raise FileNotFoundError(
            f"训练标签目录不存在：{TRAIN_LABEL_DIR}"
        )

    # --------------------------------------------------------
    # 创建 val 目录
    # --------------------------------------------------------

    create_directories()

    check_existing_val()

    # --------------------------------------------------------
    # 获取训练图片
    # --------------------------------------------------------

    images = get_images(TRAIN_IMAGE_DIR)

    print(
        f"\n原始训练集图片数量：{len(images)}"
    )

    if len(images) == 0:
        raise RuntimeError(
            "训练集为空，请检查数据集路径。"
        )

    # --------------------------------------------------------
    # 检查图片标签
    # --------------------------------------------------------

    _, labels = check_pairs(
        TRAIN_IMAGE_DIR,
        TRAIN_LABEL_DIR
    )

    # --------------------------------------------------------
    # 计算验证集数量
    # --------------------------------------------------------

    val_count = round(
        len(images) * VAL_RATIO
    )

    train_count = len(images) - val_count

    print("\n数据集划分：")

    print(
        f"  Train：{train_count} 张"
    )

    print(
        f"  Val  ：{val_count} 张"
    )

    print(
        f"  Test ：保持原始测试集不变"
    )

    # --------------------------------------------------------
    # 固定随机种子
    # --------------------------------------------------------

    random.seed(RANDOM_SEED)

    shuffled_images = images.copy()

    random.shuffle(shuffled_images)

    # --------------------------------------------------------
    # 选择验证集
    # --------------------------------------------------------

    val_images = shuffled_images[:val_count]

    # --------------------------------------------------------
    # 记录验证集 ID
    # --------------------------------------------------------

    val_ids = []

    # --------------------------------------------------------
    # 移动图片和标签
    # --------------------------------------------------------

    print("\n开始移动验证集文件……")

    moved_count = 0

    for image_path in val_images:

        image_name = image_path.name
        image_stem = image_path.stem

        # 对应 YOLO 标签
        label_path = labels[image_stem]

        # 目标路径
        val_image_path = (
            VAL_IMAGE_DIR / image_name
        )

        val_label_path = (
            VAL_LABEL_DIR / label_path.name
        )

        # 防止目标文件已经存在
        if val_image_path.exists():
            raise FileExistsError(
                f"验证集图片已经存在："
                f"{val_image_path}"
            )

        if val_label_path.exists():
            raise FileExistsError(
                f"验证集标签已经存在："
                f"{val_label_path}"
            )

        # 移动图片
        shutil.move(
            str(image_path),
            str(val_image_path)
        )

        # 移动标签
        shutil.move(
            str(label_path),
            str(val_label_path)
        )

        val_ids.append(image_stem)

        moved_count += 1

        # 显示进度
        if moved_count % 500 == 0:
            print(
                f"  已处理：{moved_count}/{val_count}"
            )

    # --------------------------------------------------------
    # 保存 val_ids.txt
    # --------------------------------------------------------

    val_ids.sort()

    val_ids_path = DATASET_ROOT / "val_ids.txt"

    with open(
        val_ids_path,
        "w",
        encoding="utf-8"
    ) as f:

        for image_id in val_ids:
            f.write(image_id + "\n")

    # --------------------------------------------------------
    # 最终检查
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("划分完成，开始最终检查")
    print("=" * 70)

    final_train_images = get_images(
        TRAIN_IMAGE_DIR
    )

    final_val_images = get_images(
        VAL_IMAGE_DIR
    )

    final_test_images = get_images(
        TEST_IMAGE_DIR
    )

    final_train_labels = [
        p
        for p in TRAIN_LABEL_DIR.iterdir()
        if p.is_file()
        and p.suffix.lower() == ".txt"
    ]

    final_val_labels = [
        p
        for p in VAL_LABEL_DIR.iterdir()
        if p.is_file()
        and p.suffix.lower() == ".txt"
    ]

    final_test_labels = [
        p
        for p in TEST_LABEL_DIR.iterdir()
        if p.is_file()
        and p.suffix.lower() == ".txt"
    ]

    print("\n最终数据集：")

    print(
        f"Train："
        f"{len(final_train_images)} images / "
        f"{len(final_train_labels)} labels"
    )

    print(
        f"Val  ："
        f"{len(final_val_images)} images / "
        f"{len(final_val_labels)} labels"
    )

    print(
        f"Test ："
        f"{len(final_test_images)} images / "
        f"{len(final_test_labels)} labels"
    )

    # --------------------------------------------------------
    # 数量检查
    # --------------------------------------------------------

    if len(final_train_images) != train_count:
        raise RuntimeError(
            "Train 图片数量异常！"
        )

    if len(final_val_images) != val_count:
        raise RuntimeError(
            "Val 图片数量异常！"
        )

    if len(final_test_images) != 3071:
        print(
            "\n[警告] Test 数量不是预期的 3071 张。"
            f"实际：{len(final_test_images)}"
        )

    if len(final_train_images) != len(final_train_labels):
        raise RuntimeError(
            "Train 图片和标签数量不一致！"
        )

    if len(final_val_images) != len(final_val_labels):
        raise RuntimeError(
            "Val 图片和标签数量不一致！"
        )

    if len(final_test_images) != len(final_test_labels):
        raise RuntimeError(
            "Test 图片和标签数量不一致！"
        )

    # --------------------------------------------------------
    # 检查图片标签 stem
    # --------------------------------------------------------

    def verify_pairs(image_dir, label_dir):

        image_stems = {
            p.stem
            for p in get_images(image_dir)
        }

        label_stems = {
            p.stem
            for p in label_dir.iterdir()
            if p.is_file()
            and p.suffix.lower() == ".txt"
        }

        if image_stems != label_stems:

            missing_labels = (
                image_stems - label_stems
            )

            missing_images = (
                label_stems - image_stems
            )

            print(
                f"\n[错误] {image_dir.name} 图片/标签不匹配"
            )

            if missing_labels:
                print(
                    "缺少标签：",
                    list(missing_labels)[:10]
                )

            if missing_images:
                print(
                    "缺少图片：",
                    list(missing_images)[:10]
                )

            raise RuntimeError(
                f"{image_dir.name} 图片和标签不匹配！"
            )

    verify_pairs(
        TRAIN_IMAGE_DIR,
        TRAIN_LABEL_DIR
    )

    verify_pairs(
        VAL_IMAGE_DIR,
        VAL_LABEL_DIR
    )

    verify_pairs(
        TEST_IMAGE_DIR,
        TEST_LABEL_DIR
    )

    # --------------------------------------------------------
    # 检查 Train / Val 是否有重复
    # --------------------------------------------------------

    train_stems = {
        p.stem
        for p in final_train_images
    }

    val_stems = {
        p.stem
        for p in final_val_images
    }

    overlap = train_stems & val_stems

    if overlap:

        print(
            "\n[错误] Train 和 Val 存在重复图片："
        )

        print(
            list(overlap)[:20]
        )

        raise RuntimeError(
            "Train / Val 数据泄漏！"
        )

    # --------------------------------------------------------
    # 更新 YAML
    # --------------------------------------------------------

    yaml_content = f"""path: {DATASET_ROOT.as_posix()}
train: images/train
val: images/val
test: images/test

nc: 45

names:
  0: i2
  1: i4
  2: i5
  3: il100
  4: il60
  5: il80
  6: io
  7: ip
  8: w13
  9: w32
  10: w55
  11: w57
  12: w59
  13: wo
  14: p10
  15: p11
  16: p12
  17: p19
  18: p23
  19: p26
  20: p27
  21: p3
  22: p5
  23: p6
  24: pg
  25: ph4
  26: ph4.5
  27: ph5
  28: pl100
  29: pl120
  30: pl20
  31: pl30
  32: pl40
  33: pl5
  34: pl50
  35: pl60
  36: pl70
  37: pl80
  38: pm20
  39: pm30
  40: pm55
  41: pn
  42: pne
  43: po
  44: pr40
"""

    with open(
        YAML_PATH,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(yaml_content)

    # --------------------------------------------------------
    # 最终结果
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("TT100K-45 数据集划分成功！")
    print("=" * 70)

    print("\n最终数量：")

    print(
        f"Train = {len(final_train_images)}"
    )

    print(
        f"Val   = {len(final_val_images)}"
    )

    print(
        f"Test  = {len(final_test_images)}"
    )

    print(
        f"Total = "
        f"{len(final_train_images) + len(final_val_images) + len(final_test_images)}"
    )

    print("\n文件：")

    print(
        f"YAML：{YAML_PATH}"
    )

    print(
        f"Val ID：{val_ids_path}"
    )

    print("\n随机种子：42")

    print("\nTrain / Val 无重复。")

    print("图片 / 标签全部匹配。")

    print("\n可以开始 YOLO26n 训练。")


# ============================================================
# 8. 主程序
# ============================================================

if __name__ == "__main__":
    split_dataset()