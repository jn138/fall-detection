from pathlib import Path
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROJECT_DIR = PROJECT_ROOT / "runs" / "pose"
OUTPUT_DIR = "fall_pose"


class TrainingModel:

  def __init__(
    self,
    base_dataset_name,
    device,
    model,
    epochs,
    image_size,
    batch_size,
  ):
    self.dataset = PROJECT_ROOT / "data" / f"{base_dataset_name}_keypoints"
    self.data_yaml = (f"{self.dataset}/data.yaml")
    self.pose_model = YOLO(model)
    self.device = device

    self.epochs = epochs
    self.image_size = image_size
    self.batch_size = batch_size

  def train(self):
    print("=" * 60)
    print("Starting YOLOv11-pose training")
    print("=" * 60)
    print(f"Epochs  : {self.epochs}")
    print(f"Image   : {self.image_size}")
    print(f"Batch   : {self.batch_size}")
    print(f"Device  : {self.device}")

    results = self.pose_model.train(
      data=self.data_yaml,
      epochs=self.epochs,
      imgsz=self.image_size,
      batch=self.batch_size,
      device=self.device,
      save=True,  # Save checkpoints
      save_period=-1,  # Save the best model
      project=str(PROJECT_DIR),
      name=OUTPUT_DIR,
      seed=42,
      verbose=True,  # Display training progress
    )

    print("=" * 60)
    print("Training complete!")
    print("=" * 60)
    print("Best model should be located at:")
    print(f"{PROJECT_DIR}/{OUTPUT_DIR}/weights/best.pt")
    return results
