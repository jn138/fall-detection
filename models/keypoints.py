import cv2
import yaml
import shutil
from pathlib import Path
from ultralytics import YOLO

# ============================================================
# Shared configuration
# ============================================================

# Each keypoint contains: x, y, visibility
KEYPOINT_VALUES = 3

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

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
