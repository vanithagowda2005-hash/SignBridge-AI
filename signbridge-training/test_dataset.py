
import os
import cv2
import mediapipe as mp

DATASET_ROOT = r"D:\ISL-Recognition\ISL-Dataset\Static gestures of Indian Sign Language (ISL) for English Alphabet, Hindi Vowels and Numerals\ISL Images"

COLLECTIONS = [
    ("1. Kids ISL images", "Kids ISL images in Full Sleeves"),
    ("1. Kids ISL images", "Kids ISL images in Half Sleeves"),
    ("2. Teenagers ISL Images", "Teenagers ISL images in Full Sleeves"),
    ("2. Teenagers ISL Images", "Teenagers ISL images in Half Sleeves"),
    ("3. Adults ISL Images", "Adults ISL images in Full Sleeves"),
    ("3. Adults ISL Images", "Adults ISL images in Half Sleeves"),
]

model_path = "hand_landmarker.task"

options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path=model_path
    ),
    running_mode=mp.tasks.vision.RunningMode.IMAGE,
    num_hands=2
)

with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:

    for parent, collection in COLLECTIONS:

        collection_path = os.path.join(
            DATASET_ROOT, parent, collection, "English Alphabet"
        )

        print(f"\n--- {collection} ---")

        total = 0
        detected = 0
        failed_images = []

        for letter in ["A", "B", "C", "D", "E1", "E2", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z"]:

            folder = os.path.join(collection_path, letter)

            if not os.path.isdir(folder):
                continue

            images = [
                f for f in os.listdir(folder)
                if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))
            ]

            if not images:
                continue

            # Test up to 3 images from each letter
            for filename in images[:3]:

                image_path = os.path.join(folder, filename)
                image = cv2.imread(image_path)

                if image is None:
                    continue

                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb
                )

                result = landmarker.detect(mp_image)

                total += 1

                if len(result.hand_landmarks) > 0:
                    detected += 1
                else:
                    failed_images.append(image_path)

        print(f"Images tested: {total}")
        print(f"Images with hands detected: {detected}")

        if total:
            print(f"Detection rate: {detected / total * 100:.2f}%")
            if failed_images:
                print("\nImages where hands were NOT detected:")

                for failed in failed_images:
                    print(failed)

print("\nALL SIX COLLECTIONS TESTED!")
