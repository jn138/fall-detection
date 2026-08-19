import cv2
import yaml
import shutil
from pathlib import Path
from ultralytics import YOLO

# ============================================================
# Shared configuration
# ============================================================

COCO_KEYPOINTS = [
  "nose",
  "left_eye",
  "right_eye",
  "left_ear",
  "right_ear",
  "left_shoulder",
  "right_shoulder",
  "left_elbow",
  "right_elbow",
  "left_wrist",
  "right_wrist",
  "left_hip",
  "right_hip",
  "left_knee",
  "right_knee",
  "left_ankle",
  "right_ankle",
]

# COCO left/right keypoint mapping used by YOLO
COCO_FLIP_IDX = [
  0,
  2,
  1,
  4,
  3,
  6,
  5,
  8,
  7,
  10,
  9,
  12,
  11,
  14,
  13,
  16,
  15,
]

NUM_KEYPOINTS = len(COCO_KEYPOINTS)

# Each keypoint contains: x, y, visibility
KEYPOINT_VALUES = 3

# YOLO pose label: class + bbox(4) + keypoints(17 × 3)
POSE_LABEL_VALUES = (1 + 4 + (NUM_KEYPOINTS * KEYPOINT_VALUES))

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# ============================================================
# Keypoint Dataset
# ============================================================


class KeypointDataset:

  def __init__(self, base_dataset_name, device="mps", model="yolo11n-pose.pt"):
    self.base_dataset_name = base_dataset_name
    self.input_dir = (Path("data") / base_dataset_name)
    self.output_dir = (Path("data") / f"{base_dataset_name}_keypoints")

    self.pose_model = YOLO(model)
    self.keypoint_conf_threshold = 0.3
    self.device = device

  def generate(self):
    splits = ["train", "valid", "test"]
    self.output_dir.mkdir(parents=True, exist_ok=True)
    self._create_data_yaml()

    for split in splits:
      input_images = (self.input_dir / split / "images")
      input_labels = (self.input_dir / split / "labels")
      output_images = (self.output_dir / split / "images")
      output_labels = (self.output_dir / split / "labels")

      if not input_images.exists():
        print(f"Skipping missing split: {split}")
        continue

      output_images.mkdir(parents=True, exist_ok=True)
      output_labels.mkdir(parents=True, exist_ok=True)

      for image_path in input_images.iterdir():
        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
          continue

        print(f"[{split}] {image_path.name}")
        shutil.copy2(image_path, output_images / image_path.name)
        original_label_path = (input_labels / f"{image_path.stem}.txt")
        output_label_path = (output_labels / f"{image_path.stem}.txt")

        self._process_image(image_path, original_label_path, output_label_path)

  def _process_image(self, image_path, original_label_path, output_label_path):
    image = cv2.imread(str(image_path))
    if image is None:
      print("  ERROR: Could not read image")
      return

    height, width = image.shape[:2]
    if not original_label_path.exists():
      print("  WARNING: Missing label")
      return

    original_labels = (self._read_labels(original_label_path))
    pose_labels = []

    for class_id, bbox in original_labels:
      x_center, y_center, box_width, box_height = bbox

      # Convert normalized YOLO coordinates to pixel coordinates.
      pixel_x_center = (x_center * width)
      pixel_y_center = (y_center * height)
      pixel_box_width = (box_width * width)
      pixel_box_height = (box_height * height)
      x1 = int(pixel_x_center - pixel_box_width / 2)
      y1 = int(pixel_y_center - pixel_box_height / 2)
      x2 = int(pixel_x_center + pixel_box_width / 2)
      y2 = int(pixel_y_center + pixel_box_height / 2)

      # Clamp bounding box to image
      x1 = max(0, x1)
      y1 = max(0, y1)
      x2 = min(width, x2)
      y2 = min(height, y2)
      if x2 <= x1 or y2 <= y1:
        print("  WARNING: Invalid bbox")
        continue

      # Crop person
      person_crop = image[y1:y2, x1:x2]
      if person_crop.size == 0:
        print("  WARNING: Empty crop")
        continue

      # Run YOLO pose estimation
      results = self.pose_model(
        person_crop,
        device=self.device,
        verbose=False,
      )
      if not results:
        print("  WARNING: No pose result")
        continue

      result = results[0]
      if (result.keypoints is None or len(result.keypoints) == 0):
        print("  WARNING: No keypoints detected")
        continue

      # Extract first detected person
      keypoints = (result.keypoints.xy[0].cpu().numpy())
      confidences = (result.keypoints.conf[0].cpu().numpy())

      # Build YOLO pose annotation
      values = [class_id, x_center, y_center, box_width, box_height]

      for (x, y), confidence in zip(keypoints, confidences):
        # Convert coordinates from crop coordinates back to original image coordinates.
        original_x = (x + x1)
        original_y = (y + y1)

        # Normalize coordinates for YOLO format.
        normalized_x = (original_x / width)
        normalized_y = (original_y / height)

        # Keypoint visibility
        if (confidence < self.keypoint_conf_threshold):
          visibility = 0
        else:
          visibility = 2

        values.extend([normalized_x, normalized_y, visibility])

      # Sanity check
      if len(values) != POSE_LABEL_VALUES:
        print(
          "  WARNING: Expected {POSE_LABEL_VALUES} values, got {len(values)}")
        continue

      pose_labels.append(values)

    # Write YOLO pose annotations
    with open(output_label_path, "w") as f:
      for label in pose_labels:
        f.write(" ".join(self._format_value(value) for value in label) + "\n")

  def _read_labels(self, label_path):
    labels = []
    with open(label_path, "r") as f:
      for line in f:
        values = (line.strip().split())
        if len(values) != 5:
          print(f"  WARNING: Invalid label: {label_path}")
          continue

        class_id = int(values[0])
        bbox = [
          float(values[1]),
          float(values[2]),
          float(values[3]),
          float(values[4]),
        ]

        labels.append((class_id, bbox))

    return labels

  def _create_data_yaml(self):
    original_yaml = (self.input_dir / "data.yaml")
    if not original_yaml.exists():
      print("WARNING: data.yaml not found")
      return

    with open(original_yaml, "r") as f:
      data = yaml.safe_load(f)

    # Dataset paths
    data["path"] = str(self.output_dir)
    data["train"] = ("train/images")
    data["val"] = ("valid/images")
    data["test"] = ("test/images")

    # Pose configuration
    data["kpt_shape"] = [
      NUM_KEYPOINTS,
      KEYPOINT_VALUES,
    ]
    data["flip_idx"] = (COCO_FLIP_IDX)
    output_yaml = (self.output_dir / "data.yaml")

    with open(output_yaml, "w") as f:
      yaml.safe_dump(data, f, sort_keys=False)

  @staticmethod
  def _format_value(value):
    if isinstance(value, int):
      return str(value)
    return f"{value:.6f}"


# ============================================================
# Live Keypoint Extractor
# ============================================================


class KeypointExtractor:

  def __init__(self, device="mps", model="yolo11n-pose.pt"):
    self.model = YOLO(model)
    self.device = device
    self.confidence_threshold = 0.5

  def extract(self, frame):
    """
    Extract 17 human keypoints
    from a single image/frame.

    Parameters
    ----------
    frame : numpy.ndarray
      OpenCV BGR image.

    Returns
    -------
    people : list
    Each detected person contains:

      {
        "bbox": [x1, y1, x2, y2],
        "keypoints": np.ndarray,
        "confidences": np.ndarray,
        "person_confidence": float
      }
    """

    results = self.model(frame, device=self.device, verbose=False)

    if not results:
      return []
    result = results[0]
    if (result.keypoints is None or len(result.keypoints) == 0):
      return []

    # --------------------------------------------------------
    # Extract keypoints
    #
    # Shape:
    # (number_of_people, 17, 2)
    # --------------------------------------------------------
    keypoints = (result.keypoints.xy.cpu().numpy())

    # --------------------------------------------------------
    # Extract keypoint confidence
    #
    # Shape:
    # (number_of_people, 17)
    # --------------------------------------------------------
    confidences = (result.keypoints.conf.cpu().numpy())

    # --------------------------------------------------------
    # Extract person bounding boxes
    #
    # Shape:
    # (number_of_people, 4)
    # --------------------------------------------------------
    boxes = (result.boxes.xyxy.cpu().numpy())

    # Person detection confidence
    person_confidences = (result.boxes.conf.cpu().numpy())
    people = []
    for i in range(len(keypoints)):
      person_confidence = float(person_confidences[i])
      if (person_confidence < self.confidence_threshold):
        continue

      people.append(
        {
          "bbox": boxes[i],
          "keypoints": keypoints[i],
          "confidences": confidences[i],
          "person_confidence": person_confidence,
        })

    return people
