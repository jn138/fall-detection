import cv2
import time
import numpy as np
from models.keypoints import KeypointExtractor

PERSON_CONFIDENCE = 0.5  # Minimum person detection confidence


class FallDetector:

  def __init__(
    self,
    model_path,
    device,
    capture_interval,
    camera_index,
  ):
    self.capture_interval = (capture_interval)
    self.camera_index = (camera_index)
    self.device = device
    self.extractor = KeypointExtractor(
      model_path=model_path,
      device=device,
      confidence_threshold=PERSON_CONFIDENCE,
    )

  def run(self):
    print("=" * 60)
    print("Starting fall detection")
    print("=" * 60)
    print(f"Device     : {self.device}")
    print(f"Interval   : {self.capture_interval} seconds")
    print("Press 'q' to quit.")

    camera = cv2.VideoCapture(self.camera_index)
    if not camera.isOpened():
      print("ERROR: Could not open camera.")
      return

    last_capture_time = 0
    try:
      while True:
        success, frame = (camera.read())
        if not success:
          print("ERROR: Could not read camera frame.")
          break

        # Display live feed
        cv2.imshow("Fall Detection", frame)
        current_time = (time.time())

        # Check whether it is time to process another frame
        if (current_time - last_capture_time >= self.capture_interval):
          last_capture_time = (current_time)

          print()
          print("-" * 60)
          print("Processing frame...")

          # Extract keypoints
          people = (self.extractor.extract(frame))

          # Check if someone was detected
          if not people:
            print("No person detected.")
          else:
            print(f"Detected {len(people)} person(s).")

            # Process each detected person
            for person_index, person in enumerate(people):
              keypoints = (person["keypoints"])
              confidences = (person["confidences"])
              person_confidence = (person["person_confidence"])
              print(f"Person {person_index + 1}")
              print(f"Person confidence: {person_confidence}")
              print(f"Keypoints shape: {keypoints.shape}")
              print(f"Expected shape: (17, 2)")

              # ------------------------------------------------
              # This is where the future
              # fall classifier will go.
              # ------------------------------------------------

              prediction = (self.classify_fall(keypoints, confidences))
              print(f"Prediction: {prediction}")

          del frame

        key = (cv2.waitKey(1) & 0xFF)
        if key == ord("q"):
          break

    finally:
      camera.release()
      cv2.destroyAllWindows()
      print()
      print("Fall detection stopped.")

  def classify_fall(self, keypoints, confidences):
    """
    Placeholder for the future
    keypoint-based fall classifier.

    Currently returns UNKNOWN because
    the fall classifier has not been
    trained yet.
    """

    # TODO: Feed keypoints into the future temporal fall classifier.
    return "UNKNOWN"
