import torch

DEVICE = "cpu"
if torch.backends.mps.is_available():
  DEVICE = "mps"

MODEL = "yolo11n-pose.pt"

BASE_DATASET_NAME = "dataset1"
