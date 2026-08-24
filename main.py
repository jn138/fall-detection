from config.base import BASE_DATASET_NAME, DEVICE, MODEL
from config.training import EPOCHS, IMAGE_SIZE, BATCH_SIZE
from config.detecting import MODEL_PATH, CAPTURE_INTERVAL, CAMERA_INDEX, PERSON_CONFIDENCE

from models.train import TrainingModel
from models.detect import FallDetector

# ============================================================
# Option 1: Train the model
# ============================================================

option1_name = "Train the model"


def option1():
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
# Option 2: ...
# ============================================================

option2_name = ""


def option2():
  print("option 2")


def main():
  while True:
    print("\n===== Main Menu =====")
    print(f"1. {option1_name}")
    print(f"2. Option 2")
    print(f"3. Option 3")
    print(f"4. Option 4")
    print("/exit. Exit program")

    choice = input("Choose process: ")

    match choice:
      case "1":
        option1()

      case "2":
        option2()

      case "3":
        print("option 3")

      case "4":
        print("option 4")

      case "/exit":
        print("Exiting program...")
        break

      case _:
        print("Invalid option. Please enter 1-4 or /exit.")


if __name__ == "__main__":
  main()
