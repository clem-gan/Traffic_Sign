from pathlib import Path
import json
import shutil
import yaml
from PIL import Image


# ============================================================
# TT100K 原始数据 → TT100K-45 → YOLO格式
#
# 原始数据：
# E:\Code\Python\Traffic_Sign\datasets\TT100K\data
#
# 输出数据：
# F:\Traffic-Sign\datasets\TT100K-45
#
# ============================================================


# ============================================================
# 1. 路径配置
# ============================================================

# 原始 TT100K 数据
SRC_ROOT = Path(
    r"E:\Code\Python\Traffic_Sign\datasets\TT100K\data"
)

# 输出 TT100K-45
DST_ROOT = Path(
    r"E:\Code\Python\Traffic_Sign\datasets\TT100K-45"
)

# 原始标注
ANNOTATION_FILE = SRC_ROOT / "annotations.json"


# ============================================================
# 2. 45个经典 TT100K 类别
# ============================================================

KEEP_CLASSES = [

    # --------------------------------------------------------
    # Indicating
    # --------------------------------------------------------

    "i2",
    "i4",
    "i5",
    "il100",
    "il60",
    "il80",
    "io",
    "ip",

    # --------------------------------------------------------
    # Warning
    # --------------------------------------------------------

    "w13",
    "w32",
    "w55",
    "w57",
    "w59",
    "wo",

    # --------------------------------------------------------
    # Prohibited
    # --------------------------------------------------------

    "p10",
    "p11",
    "p12",
    "p19",
    "p23",
    "p26",
    "p27",
    "p3",
    "p5",
    "p6",
    "pg",
    "ph4",
    "ph4.5",
    "ph5",
    "pl100",
    "pl120",
    "pl20",
    "pl30",
    "pl40",
    "pl5",
    "pl50",
    "pl60",
    "pl70",
    "pl80",
    "pm20",
    "pm30",
    "pm55",
    "pn",
    "pne",
    "po",
    "pr40",

]


# ============================================================
# 3. 建立类别映射
#
# 例如：
#
# i2     → 0
# i4     → 1
# i5     → 2
# ...
# pr40   → 44
#
# ============================================================

CLASS_TO_ID = {
    class_name: class_id
    for class_id, class_name
    in enumerate(KEEP_CLASSES)
}


# ============================================================
# 4. 读取 annotations.json
# ============================================================

def load_annotations():

    print()
    print("=" * 70)
    print("读取 TT100K annotations.json")
    print("=" * 70)

    if not ANNOTATION_FILE.exists():

        raise FileNotFoundError(
            f"\n找不到 annotations.json：\n"
            f"{ANNOTATION_FILE}"
        )

    with open(
        ANNOTATION_FILE,
        "r",
        encoding="utf-8"
    ) as f:

        data = json.load(f)

    print("annotations.json 读取成功")

    print(
        "顶层字段：",
        list(data.keys())
    )

    if "imgs" not in data:

        raise ValueError(
            "\n错误：annotations.json 中没有找到 imgs"
        )

    print(
        f"图片标注数量：{len(data['imgs'])}"
    )

    return data


# ============================================================
# 5. 读取 train/test 的 ids.txt
# ============================================================

def load_ids(split):

    ids_file = (
        SRC_ROOT /
        split /
        "ids.txt"
    )

    print()
    print(
        f"读取 {split}/ids.txt ..."
    )

    if not ids_file.exists():

        raise FileNotFoundError(
            f"\n找不到：\n{ids_file}"
        )

    ids = []

    with open(
        ids_file,
        "r",
        encoding="utf-8"
    ) as f:

        for line in f:

            image_id = line.strip()

            if image_id:

                ids.append(image_id)

    print(
        f"{split} 图片数量：{len(ids)}"
    )

    return ids


# ============================================================
# 6. 查找原始图片
# ============================================================

def find_image(
    img_info,
    split,
    image_id
):
    """
    根据 annotations.json 中的 path
    或 image_id 查找原始图片
    """

    # ========================================================
    # 方法1
    #
    # 使用 annotations.json 中的 path
    # ========================================================

    image_path = img_info.get("path")

    if image_path:

        image_path = Path(
            image_path
        )

        # ----------------------------------------------------
        # 例如：
        #
        # data/train/xxx.jpg
        # ----------------------------------------------------

        candidate = (
            SRC_ROOT /
            image_path
        )

        if candidate.exists():

            return candidate

        # ----------------------------------------------------
        # 只使用文件名
        # ----------------------------------------------------

        candidate = (
            SRC_ROOT /
            split /
            image_path.name
        )

        if candidate.exists():

            return candidate

    # ========================================================
    # 方法2
    #
    # 根据 image_id 查找
    # ========================================================

    extensions = [
        "",
        ".jpg",
        ".jpeg",
        ".png",
        ".JPG",
        ".JPEG",
        ".PNG",
    ]

    image_id = str(image_id)

    for ext in extensions:

        candidate = (
            SRC_ROOT /
            split /
            f"{image_id}{ext}"
        )

        if candidate.exists():

            return candidate

    return None


# ============================================================
# 7. 获取原始 bbox
# ============================================================

def get_bbox(obj):

    bbox = obj.get("bbox")

    if bbox is None:

        return None

    # --------------------------------------------------------
    # TT100K 原始格式：
    #
    # {
    #     "xmin": xxx,
    #     "ymin": xxx,
    #     "xmax": xxx,
    #     "ymax": xxx
    # }
    # --------------------------------------------------------

    if isinstance(
        bbox,
        dict
    ):

        xmin = bbox.get("xmin")
        ymin = bbox.get("ymin")
        xmax = bbox.get("xmax")
        ymax = bbox.get("ymax")

        if (
            xmin is None
            or ymin is None
            or xmax is None
            or ymax is None
        ):

            return None

        return (
            float(xmin),
            float(ymin),
            float(xmax),
            float(ymax)
        )

    return None


# ============================================================
# 8. bbox 转 YOLO格式
# ============================================================

def bbox_to_yolo(
    xmin,
    ymin,
    xmax,
    ymax,
    image_width,
    image_height
):

    # --------------------------------------------------------
    # 防止 bbox 超出图片边界
    # --------------------------------------------------------

    xmin = max(
        0,
        min(
            xmin,
            image_width
        )
    )

    xmax = max(
        0,
        min(
            xmax,
            image_width
        )
    )

    ymin = max(
        0,
        min(
            ymin,
            image_height
        )
    )

    ymax = max(
        0,
        min(
            ymax,
            image_height
        )
    )

    # --------------------------------------------------------
    # bbox 宽高
    # --------------------------------------------------------

    box_width = (
        xmax - xmin
    )

    box_height = (
        ymax - ymin
    )

    if (
        box_width <= 0
        or box_height <= 0
    ):

        return None

    # --------------------------------------------------------
    # 中心点
    # --------------------------------------------------------

    x_center = (
        xmin + xmax
    ) / 2

    y_center = (
        ymin + ymax
    ) / 2

    # --------------------------------------------------------
    # YOLO归一化
    # --------------------------------------------------------

    x_center /= image_width
    y_center /= image_height

    box_width /= image_width
    box_height /= image_height

    return (
        x_center,
        y_center,
        box_width,
        box_height
    )


# ============================================================
# 9. 处理 train / test
# ============================================================

def process_split(
    split,
    ids,
    annotations
):

    print()
    print()
    print("=" * 70)
    print(f"开始处理：{split}")
    print("=" * 70)

    # --------------------------------------------------------
    # 输出目录
    # --------------------------------------------------------

    dst_images = (
        DST_ROOT /
        "images" /
        split
    )

    dst_labels = (
        DST_ROOT /
        "labels" /
        split
    )

    dst_images.mkdir(
        parents=True,
        exist_ok=True
    )

    dst_labels.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # 原始图片标注
    # --------------------------------------------------------

    imgs = annotations["imgs"]

    # --------------------------------------------------------
    # 统计
    # --------------------------------------------------------

    kept_images = 0

    kept_objects = 0

    skipped_no_target = 0

    skipped_no_image = 0

    skipped_bad_bbox = 0

    skipped_bad_image = 0

    # --------------------------------------------------------
    # 每个类别目标数量
    # --------------------------------------------------------

    class_counts = {
        class_name: 0
        for class_name
        in KEEP_CLASSES
    }

    # ========================================================
    # 遍历图片
    # ========================================================

    for index, image_id in enumerate(
        ids,
        1
    ):

        # ====================================================
        # 获取图片标注
        # ====================================================

        if image_id not in imgs:

            print(
                f"\n警告："
                f"annotations.json 找不到图片ID："
                f"{image_id}"
            )

            continue

        img_info = imgs[image_id]

        objects = img_info.get(
            "objects",
            []
        )

        # ====================================================
        # 查找原始图片
        # ====================================================

        image_path = find_image(
            img_info,
            split,
            image_id
        )

        if image_path is None:

            skipped_no_image += 1

            print(
                f"\n警告：找不到图片："
                f"{image_id}"
            )

            continue

        # ====================================================
        # 从原始图片读取尺寸
        #
        # 这是解决你之前“没有获取到尺寸”的关键
        # ====================================================

        try:

            with Image.open(
                image_path
            ) as img:

                image_width, image_height = (
                    img.size
                )

        except Exception as e:

            skipped_bad_image += 1

            print(
                f"\n警告：无法读取图片："
                f"{image_path}"
            )

            print(
                f"原因：{e}"
            )

            continue

        # ====================================================
        # 筛选45类目标
        # ====================================================

        yolo_lines = []

        for obj in objects:

            # ------------------------------------------------
            # 原始类别名称
            # ------------------------------------------------

            category = obj.get(
                "category"
            )

            # ------------------------------------------------
            # 不属于45类
            # ------------------------------------------------

            if category not in CLASS_TO_ID:

                continue

            # ------------------------------------------------
            # 获取 bbox
            # ------------------------------------------------

            bbox = get_bbox(obj)

            if bbox is None:

                skipped_bad_bbox += 1

                continue

            xmin, ymin, xmax, ymax = bbox

            # ------------------------------------------------
            # 转换为 YOLO bbox
            # ------------------------------------------------

            yolo_bbox = bbox_to_yolo(
                xmin,
                ymin,
                xmax,
                ymax,
                image_width,
                image_height
            )

            if yolo_bbox is None:

                skipped_bad_bbox += 1

                continue

            (
                x_center,
                y_center,
                box_width,
                box_height
            ) = yolo_bbox

            # ------------------------------------------------
            # 新类别ID
            # ------------------------------------------------

            class_id = CLASS_TO_ID[
                category
            ]

            # ------------------------------------------------
            # YOLO标签
            # ------------------------------------------------

            line = (
                f"{class_id} "
                f"{x_center:.6f} "
                f"{y_center:.6f} "
                f"{box_width:.6f} "
                f"{box_height:.6f}"
            )

            yolo_lines.append(
                line
            )

            # ------------------------------------------------
            # 统计
            # ------------------------------------------------

            class_counts[
                category
            ] += 1

            kept_objects += 1

        # ====================================================
        # 这张图片没有45类目标
        # ====================================================

        if not yolo_lines:

            skipped_no_target += 1

            continue

        # ====================================================
        # 复制图片
        # ====================================================

        dst_image = (
            dst_images /
            image_path.name
        )

        shutil.copy2(
            image_path,
            dst_image
        )

        # ====================================================
        # 保存YOLO标签
        # ====================================================

        dst_label = (
            dst_labels /
            f"{image_path.stem}.txt"
        )

        dst_label.write_text(
            "\n".join(
                yolo_lines
            ) + "\n",
            encoding="utf-8"
        )

        kept_images += 1

        # ====================================================
        # 显示进度
        # ====================================================

        if (
            index % 500 == 0
            or index == len(ids)
        ):

            print(
                f"进度："
                f"{index}/{len(ids)} | "
                f"保留图片：{kept_images} | "
                f"目标数量：{kept_objects}"
            )

    # ========================================================
    # 输出统计
    # ========================================================

    print()
    print("-" * 70)
    print(f"{split} 处理完成")
    print("-" * 70)

    print(
        f"原始图片数量：       {len(ids)}"
    )

    print(
        f"保留图片数量：       {kept_images}"
    )

    print(
        f"保留目标数量：       {kept_objects}"
    )

    print(
        f"无45类目标图片：     {skipped_no_target}"
    )

    print(
        f"找不到图片：         {skipped_no_image}"
    )

    print(
        f"无法读取图片：       {skipped_bad_image}"
    )

    print(
        f"非法bbox：           {skipped_bad_bbox}"
    )

    # ========================================================
    # 类别统计
    # ========================================================

    print()
    print("类别目标统计：")
    print("-" * 50)

    for class_name in KEEP_CLASSES:

        class_id = CLASS_TO_ID[
            class_name
        ]

        count = class_counts[
            class_name
        ]

        print(
            f"{class_id:2d}  "
            f"{class_name:<8}  "
            f"{count}"
        )

    return {
        "images": kept_images,
        "objects": kept_objects,
        "class_counts": class_counts,
        "skipped_no_target": skipped_no_target,
        "skipped_no_image": skipped_no_image,
        "skipped_bad_image": skipped_bad_image,
        "skipped_bad_bbox": skipped_bad_bbox
    }


# ============================================================
# 10. 创建 YAML
# ============================================================

def create_yaml():

    yaml_path = (
        DST_ROOT /
        "TT100K-45.yaml"
    )

    data = {

        "path": str(
            DST_ROOT
        ).replace(
            "\\",
            "/"
        ),

        "train": "images/train",

        # 暂时先使用 test
        # 后面我们再单独划分 val
        "val": "images/test",

        "test": "images/test",

        "names": {
            i: name
            for i, name
            in enumerate(
                KEEP_CLASSES
            )
        }
    }

    with open(
        yaml_path,
        "w",
        encoding="utf-8"
    ) as f:

        yaml.dump(
            data,
            f,
            allow_unicode=True,
            sort_keys=False
        )

    print()
    print("=" * 70)
    print("TT100K-45.yaml 创建成功")
    print("=" * 70)

    print(
        f"位置：{yaml_path}"
    )


# ============================================================
# 11. 检查生成的数据集
# ============================================================

def check_dataset():

    print()
    print("=" * 70)
    print("检查生成的数据集")
    print("=" * 70)

    total_images = 0
    total_labels = 0
    empty_labels = 0
    bad_labels = 0

    for split in [
        "train",
        "test"
    ]:

        image_dir = (
            DST_ROOT /
            "images" /
            split
        )

        label_dir = (
            DST_ROOT /
            "labels" /
            split
        )

        if not image_dir.exists():

            continue

        if not label_dir.exists():

            continue

        # ----------------------------------------------------
        # 图片
        # ----------------------------------------------------

        images = []

        for ext in [
            "*.jpg",
            "*.jpeg",
            "*.png",
            "*.JPG",
            "*.JPEG",
            "*.PNG"
        ]:

            images.extend(
                image_dir.glob(ext)
            )

        # ----------------------------------------------------
        # 标签
        # ----------------------------------------------------

        labels = list(
            label_dir.glob("*.txt")
        )

        print()
        print(
            f"{split}:"
        )

        print(
            f"  图片：{len(images)}"
        )

        print(
            f"  标签：{len(labels)}"
        )

        total_images += len(images)
        total_labels += len(labels)

        # ----------------------------------------------------
        # 检查标签
        # ----------------------------------------------------

        for label_file in labels:

            text = label_file.read_text(
                encoding="utf-8"
            ).strip()

            if not text:

                empty_labels += 1

                continue

            for line in text.splitlines():

                parts = line.split()

                if len(parts) != 5:

                    bad_labels += 1

                    continue

                try:

                    class_id = int(
                        parts[0]
                    )

                    values = [
                        float(x)
                        for x in parts[1:]
                    ]

                except Exception:

                    bad_labels += 1

                    continue

                # ------------------------------------------------
                # 类别ID必须是0~44
                # ------------------------------------------------

                if (
                    class_id < 0
                    or class_id >= len(
                        KEEP_CLASSES
                    )
                ):

                    bad_labels += 1

                # ------------------------------------------------
                # YOLO坐标必须0~1
                # ------------------------------------------------

                for value in values:

                    if (
                        value < 0
                        or value > 1
                    ):

                        bad_labels += 1

    # ========================================================
    # 总结
    # ========================================================

    print()
    print("-" * 70)

    print(
        f"总图片：{total_images}"
    )

    print(
        f"总标签：{total_labels}"
    )

    print(
        f"空标签：{empty_labels}"
    )

    print(
        f"错误标签：{bad_labels}"
    )

    print("-" * 70)

    if (
        empty_labels == 0
        and bad_labels == 0
    ):

        print(
            "✓ 数据集基本检查通过"
        )

    else:

        print(
            "⚠ 数据集存在需要检查的问题"
        )


# ============================================================
# 12. 主程序
# ============================================================

def main():

    print()
    print("=" * 70)
    print("TT100K 原始数据 → TT100K-45")
    print("=" * 70)

    print()
    print(
        f"原始数据：{SRC_ROOT}"
    )

    print(
        f"输出数据：{DST_ROOT}"
    )

    print(
        f"类别数量：{len(KEEP_CLASSES)}"
    )

    # ========================================================
    # 检查原始目录
    # ========================================================

    if not SRC_ROOT.exists():

        raise FileNotFoundError(
            f"\n找不到原始数据目录：\n"
            f"{SRC_ROOT}"
        )

    if not ANNOTATION_FILE.exists():

        raise FileNotFoundError(
            f"\n找不到：\n"
            f"{ANNOTATION_FILE}"
        )

    # ========================================================
    # 检查 train/test
    # ========================================================

    for split in [
        "train",
        "test"
    ]:

        split_dir = (
            SRC_ROOT /
            split
        )

        ids_file = (
            split_dir /
            "ids.txt"
        )

        if not split_dir.exists():

            raise FileNotFoundError(
                f"\n找不到目录：\n"
                f"{split_dir}"
            )

        if not ids_file.exists():

            raise FileNotFoundError(
                f"\n找不到：\n"
                f"{ids_file}"
            )

    # ========================================================
    # 防止覆盖
    # ========================================================

    if DST_ROOT.exists():

        print()
        print(
            "⚠️ 目标目录已经存在："
        )

        print(
            DST_ROOT
        )

        answer = input(
            "\n如果确定删除旧的TT100K-45，"
            "请输入 yes："
        )

        if answer.lower() != "yes":

            print(
                "\n已取消。"
            )

            return

        print(
            "\n正在删除旧数据..."
        )

        shutil.rmtree(
            DST_ROOT
        )

    # ========================================================
    # 创建输出目录
    # ========================================================

    DST_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )

    # ========================================================
    # 打印类别映射
    # ========================================================

    print()
    print("=" * 70)
    print("45个类别映射")
    print("=" * 70)

    for class_id, class_name in enumerate(
        KEEP_CLASSES
    ):

        print(
            f"{class_id:2d} -> {class_name}"
        )

    # ========================================================
    # 读取 annotations.json
    # ========================================================

    annotations = load_annotations()

    # ========================================================
    # 读取 train/test ids
    # ========================================================

    train_ids = load_ids(
        "train"
    )

    test_ids = load_ids(
        "test"
    )

    # ========================================================
    # 处理 train
    # ========================================================

    train_result = process_split(
        "train",
        train_ids,
        annotations
    )

    # ========================================================
    # 处理 test
    # ========================================================

    test_result = process_split(
        "test",
        test_ids,
        annotations
    )

    # ========================================================
    # 创建 YAML
    # ========================================================

    create_yaml()

    # ========================================================
    # 数据集检查
    # ========================================================

    check_dataset()

    # ========================================================
    # 最终统计
    # ========================================================

    print()
    print()
    print("=" * 70)
    print("全部转换完成")
    print("=" * 70)

    print()

    print(
        f"Train 图片："
        f"{train_result['images']}"
    )

    print(
        f"Train 目标："
        f"{train_result['objects']}"
    )

    print()

    print(
        f"Test 图片："
        f"{test_result['images']}"
    )

    print(
        f"Test 目标："
        f"{test_result['objects']}"
    )

    print()

    total_images = (
        train_result["images"]
        +
        test_result["images"]
    )

    total_objects = (
        train_result["objects"]
        +
        test_result["objects"]
    )

    print(
        f"总图片：{total_images}"
    )

    print(
        f"总目标：{total_objects}"
    )

    print()

    print(
        "输出目录："
    )

    print(
        DST_ROOT
    )

    print()

    print(
        "YAML："
    )

    print(
        DST_ROOT /
        "TT100K-45.yaml"
    )

    print()
    print("=" * 70)
    print("下一步：把上面的 Train/Test 图片数量发给我")
    print("=" * 70)


# ============================================================
# 程序入口
# ============================================================

if __name__ == "__main__":

    main()