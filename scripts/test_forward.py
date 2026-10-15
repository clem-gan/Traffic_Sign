import torch
import sys

sys.path.insert(
    0,
    r"E:\Code\Python\Traffic_Sign\ultralytics"
)

from ultralytics import YOLO


model = YOLO(
    r"E:\Code\Python\Traffic_Sign\ultralytics\ultralytics\cfg\models\26\yolo26-eca.yaml"
)


x = torch.randn(1,3,640,640)


with torch.no_grad():
    y = model.model(x)


print("forward success")