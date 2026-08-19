from pathlib import Path

import cv2
from ultralytics import YOLO

# ============================================================
# Configuration
# ============================================================

MODEL_PATH = (
  Path("runs") / "pose" / "runs" / "pose" / "fall_pose-4" / "weights" /
  "best.pt")

DATASET_NAME = "dataset1_keypoints"

IMAGE_DIR = (Path("data") / DATASET_NAME / "test" / "images")

OUTPUT_DIR = (Path("runs") / "pose" / "visualization")

DEVICE = "mps"

# Number of images to visualize.
# Set to None to process every image.
MAX_IMAGES = 30

CONFIDENCE = 0.25

# ============================================================
# Visualization
# ============================================================


def visualize():

  print("=" * 60)
  print("Visualizing YOLOv11-pose predictions")
  print("=" * 60)

  # --------------------------------------------------------
  # Check paths
  # --------------------------------------------------------

  if not MODEL_PATH.exists():

    print(f"ERROR: Model not found:\n"
          f"{MODEL_PATH}")

    return

  if not IMAGE_DIR.exists():

    print(f"ERROR: Image directory not found:\n"
          f"{IMAGE_DIR}")

    return

  # --------------------------------------------------------
  # Load model
  # --------------------------------------------------------

  print(f"Loading model:\n"
        f"{MODEL_PATH}")

  model = YOLO(str(MODEL_PATH))

  # --------------------------------------------------------
  # Create output directory
  # --------------------------------------------------------

  OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
  )

  # --------------------------------------------------------
  # Find images
  # --------------------------------------------------------

  image_paths = [
    path for path in IMAGE_DIR.iterdir() if path.suffix.lower() in {
      ".jpg",
      ".jpeg",
      ".png",
      ".bmp",
      ".webp",
    }
  ]

  image_paths.sort()

  if MAX_IMAGES is not None:

    image_paths = (image_paths[:MAX_IMAGES])

  print(f"Found {len(image_paths)} "
        f"images to visualize.")

  # --------------------------------------------------------
  # Process images
  # --------------------------------------------------------

  for index, image_path in enumerate(
      image_paths,
      start=1,
  ):

    print(f"[{index}/{len(image_paths)}] "
          f"{image_path.name}")

    results = model(
      str(image_path),
      device=DEVICE,
      conf=CONFIDENCE,
      verbose=False,
    )

    if not results:

      print("  No result.")

      continue

    result = results[0]

    # ----------------------------------------------------
    # Let Ultralytics draw:
    #
    # - bounding boxes
    # - keypoints
    # - skeleton
    # ----------------------------------------------------

    annotated_image = (result.plot())

    # ----------------------------------------------------
    # Save visualization
    # ----------------------------------------------------

    output_path = (OUTPUT_DIR / image_path.name)

    cv2.imwrite(
      str(output_path),
      annotated_image,
    )

  print("=" * 60)
  print("Visualization complete!")
  print("=" * 60)

  print(f"Results saved to:\n"
        f"{OUTPUT_DIR}")


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
  visualize()
