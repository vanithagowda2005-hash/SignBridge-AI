
import cv2
import mediapipe as mp
import pandas as pd
import os
import re
from pathlib import Path

# -----------------------------
# PROJECT PATHS
# -----------------------------

PROJECT_DIR = Path(__file__).resolve().parent

CSV_FILE = PROJECT_DIR / "full_landmarks.csv"
MODEL_FILE = PROJECT_DIR / "hand_landmarker.task"

DATASET_ROOT = Path(r"D:\ISL-Recognition\ISL-Dataset")

OUTPUT_DIR = PROJECT_DIR / "visual_validation"

# -----------------------------
# SETTINGS
# -----------------------------

SAMPLE_PER_COLLECTION = 3
CONFIDENCE = 0.1

# MediaPipe hand connections
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]

# -----------------------------
# CHECK FILES
# -----------------------------

if not CSV_FILE.exists():
    raise FileNotFoundError(f"CSV not found: {CSV_FILE}")

if not MODEL_FILE.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_FILE}")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# -----------------------------
# LOAD FAILED IMAGES
# -----------------------------

df = pd.read_csv(CSV_FILE)

failed = df[df["hands_detected"] == 0]

samples = []

for collection, group in failed.groupby("collection"):
    count = min(SAMPLE_PER_COLLECTION, len(group))

    selected = group.sample(
        n=count,
        random_state=42
    )

    samples.append(selected)

samples = pd.concat(samples).reset_index(drop=True)

print(f"Selected {len(samples)} failed images.")
print("Starting visual validation...")

# -----------------------------
# CREATE MEDIAPIPE LANDMARKER
# -----------------------------

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=str(MODEL_FILE)
    ),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=2,
    min_hand_detection_confidence=CONFIDENCE,
    min_hand_presence_confidence=CONFIDENCE
)

# -----------------------------
# PROCESS EACH IMAGE
# -----------------------------

detected_count = 0

with HandLandmarker.create_from_options(options) as landmarker:

    for index, sample in samples.iterrows():

        image_path = Path(str(sample["image_path"]))

        if not image_path.is_absolute():
            image_path = DATASET_ROOT / image_path

        if not image_path.exists():
            print(f"Image not found: {image_path}")
            continue

        original = cv2.imread(str(image_path))

        if original is None:
            print(f"Could not read: {image_path}")
            continue

        height, width = original.shape[:2]

        # Centre 65% crop
        crop_left = int(width * 0.175)
        crop_right = int(width * 0.825)

        cropped = original[:, crop_left:crop_right]

        rgb = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        result = landmarker.detect(mp_image)

        hand_count = len(result.hand_landmarks)

        if hand_count > 0:
            detected_count += 1

        # Draw crop boundaries on original image
        cv2.line(
            original,
            (crop_left, 0),
            (crop_left, height),
            (0, 255, 255),
            2
        )

        cv2.line(
            original,
            (crop_right, 0),
            (crop_right, height),
            (0, 255, 255),
            2
        )

        # Draw detected landmarks on original image
        for hand_landmarks in result.hand_landmarks:

            points = []

            for landmark in hand_landmarks:

                # Convert cropped coordinates back to original image
                original_x = (
                    crop_left + landmark.x * (crop_right - crop_left)
                )

                original_y = landmark.y * height

                px = int(original_x)
                py = int(original_y)

                points.append((px, py))

            # Draw connections
            for start, end in HAND_CONNECTIONS:

                cv2.line(
                    original,
                    points[start],
                    points[end],
                    (0, 255, 0),
                    2
                )

            # Draw landmark points
            for point in points:

                cv2.circle(
                    original,
                    point,
                    4,
                    (0, 0, 255),
                    -1
                )

        # Add image information
        cv2.putText(
            original,
            f"Label: {sample['label']} | Detected hands: {hand_count}",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 0, 0),
            2
        )

        # Create safe filename
        collection_name = re.sub(
            r"[^A-Za-z0-9_-]",
            "_",
            str(sample["collection"])
        )

        filename = (
            f"{index + 1}_{collection_name}_"
            f"{sample['label']}.jpg"
        )

        output_path = OUTPUT_DIR / filename

        cv2.imwrite(str(output_path), original)

        print(
            f"{index + 1}/{len(samples)} | "
            f"{sample['collection']} | "
            f"Label: {sample['label']} | "
            f"Hands detected: {hand_count}"
        )

# -----------------------------
# FINAL SUMMARY
# -----------------------------

print("\n===== VISUAL VALIDATION COMPLETE =====")
print(f"Images selected: {len(samples)}")
print(f"Images with detected hands: {detected_count}")
print(f"Images saved: {OUTPUT_DIR}")
