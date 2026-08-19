from pathlib import Path
from ultralytics import YOLO

MODEL_PATH = (
  Path("runs") / "pose" / "runs" / "pose" / "fall_pose-4" / "weights" /
  "best.pt")

DATA_YAML = (Path("data") / "dataset1_keypoints" / "data.yaml")

DEVICE = "mps"


def evaluate():

  print("=" * 60)
  print("Evaluating YOLOv11-pose model")
  print("=" * 60)

  model = YOLO(MODEL_PATH)

  metrics = model.val(
    data=str(DATA_YAML),
    device=DEVICE,
    split="test",
    imgsz=640,
  )

  print("=" * 60)
  print("Evaluation complete")
  print("=" * 60)

  print(f"Box mAP50     : "
        f"{metrics.box.map50:.4f}")

  print(f"Box mAP50-95  : "
        f"{metrics.box.map:.4f}")

  print(f"Pose mAP50    : "
        f"{metrics.pose.map50:.4f}")

  print(f"Pose mAP50-95 : "
        f"{metrics.pose.map:.4f}")


if __name__ == "__main__":
  evaluate()
