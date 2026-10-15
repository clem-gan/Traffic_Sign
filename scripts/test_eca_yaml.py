import sys

sys.path.insert(
    0,
    r"E:\Code\Python\Traffic_Sign\ultralytics"
)

from ultralytics import YOLO


model = YOLO(
    r"E:\Code\Python\Traffic_Sign\ultralytics\ultralytics\cfg\models\26\yolo26.yaml"
)

model.info()

print("model load success")