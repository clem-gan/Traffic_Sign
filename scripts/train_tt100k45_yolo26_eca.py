import sys
sys.path.insert(
    0,
    r"E:\Code\Python\Traffic_Sign\ultralytics"
)

from multiprocessing import freeze_support
from ultralytics import YOLO

def main():
    model = YOLO(
        r"E:\Code\Python\Traffic_Sign\ultralytics\ultralytics\cfg\models\26\yolo26-eca.yaml"
    )

    results = model.train(
        data=r"E:\Code\Python\Traffic_Sign\datasets\TT100K-45\TT100K-45.yaml",

        # 基本训练参数
        epochs=300,
        imgsz=640,
        batch=8,
    #   batch=4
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

        # 保存
        project=r"E:\Code\Python\Traffic_Sign\runs\train",
        name="tt100k45_yolo26n_eca",

        # 训练控制
        patience=50,
        save=True,
        plots=True,
        verbose=True,
    )


if __name__ == "__main__":
    freeze_support()
    main()