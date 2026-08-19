from config.base import BASE_DATASET_NAME, DEVICE, MODEL
from config.training import EPOCHS, IMAGE_SIZE, BATCH_SIZE
from config.detecting import MODEL_PATH, CAPTURE_INTERVAL, CAMERA_INDEX, PERSON_CONFIDENCE

from models.keypoints import KeypointDataset
from models.train import TrainingModel
from models.detect import FallDetector

# ============================================================
# Option 1: Convert raw image to keypoints
# ============================================================

option1_name = "Convert raw image to keypoints"


def option1():
  data = KeypointDataset(
    base_dataset_name=BASE_DATASET_NAME,
    device=DEVICE,
    model=MODEL,
  )
  data.generate()


# ============================================================
# Option 2: Train the model
# ============================================================

option2_name = "Train the model"


def option2():
  model = TrainingModel(
    base_dataset_name=BASE_DATASET_NAME,
    device=DEVICE,
    model=MODEL,
    epochs=EPOCHS,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
  )
  model.train()


# ============================================================
# Option 3: Open camera detector
# ============================================================
option3_name = "Open camera detector"


def option3():
  detector = FallDetector(
    model_path=MODEL_PATH,
    device=DEVICE,
    capture_interval=CAPTURE_INTERVAL,
    camera_index=CAMERA_INDEX,
  )
  detector.run()


def main():
  while True:
    print("\n===== Main Menu =====")
    print(f"1. {option1_name}")
    print(f"2. {option2_name}")
    print(f"3. {option3_name}")
    print("4. Option 4")
    print("/exit. Exit program")

    choice = input("Choose process: ")

    match choice:
      case "1":
        option1()

      case "2":
        option2()

      case "3":
        option3()

      case "4":
        print("option 4")

      case "/exit":
        print("Exiting program...")
        break

      case _:
        print("Invalid option. Please enter 1-4 or /exit.")


if __name__ == "__main__":
  main()
