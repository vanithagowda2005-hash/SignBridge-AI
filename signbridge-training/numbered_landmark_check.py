
import cv2
import mediapipe as mp
import pandas as pd
import os

from pathlib import Path

# --------------------------------
# PROJECT PATHS
# --------------------------------

PROJECT_DIR = Path(__file__).resolve().parent

CSV_FILE = PROJECT_DIR / "full_landmarks.csv"
MODEL_FILE = PROJECT_DIR / "hand_landmarker.task"

OUTPUT_DIR = PROJECT_DIR / "enlarged_landmark_results"

DATASET_ROOT = Path(r"D:\ISL-Recognition\ISL-Dataset")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# --------------------------------
# SETTINGS
# --------------------------------

SAMPLE_PER_COLLECTION = 3
CONFIDENCE = 0.1
ZOOM_FACTOR = 5

# --------------------------------
# HAND CONNECTIONS
# --------------------------------

connections = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]

# --------------------------------
# LOAD FAILED IMAGES
# --------------------------------

df = pd.read_csv(CSV_FILE)

failed = df[df["hands_detected"] == 0]

samples = []

for collection, group in failed.groupby("collection"):

    selected = group.sample(
        n=min(SAMPLE_PER_COLLECTION, len(group)),
        random_state=42
    )

    samples.append(selected)

samples = pd.concat(samples).reset_index(drop=True)

print(f"Selected {len(samples)} images.")
print("Starting enlarged landmark validation...")

# --------------------------------
# MEDIAPIPE SETUP
# --------------------------------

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

# --------------------------------
# PROCESS IMAGES
# --------------------------------

with HandLandmarker.create_from_options(options) as landmarker:

    for index, sample in samples.iterrows():

        image_path = Path(str(sample["image_path"]))

        if not image_path.is_absolute():
            image_path = DATASET_ROOT / image_path

        image = cv2.imread(str(image_path))

        if image is None:
            print("Could not read:", image_path)
            continue

        height, width = image.shape[:2]

        # Centre 65% crop
        left = int(width * 0.175)
        right = int(width * 0.825)

        cropped = image[:, left:right]

        rgb = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        result = landmarker.detect(mp_image)

        print(
            f"\nImage {index + 1}: "
            f"{sample['label']} | "
            f"Hands: {len(result.hand_landmarks)}"
        )

        # Process each detected hand separately
        for hand_number, hand in enumerate(
            result.hand_landmarks, start=1
        ):

            points = []

            for landmark in hand:

                # Convert crop coordinates to original coordinates
                x = int(left + landmark.x * (right - left))
                y = int(landmark.y * height)

                points.append((x, y))

            # Find hand bounding box
            xs = [point[0] for point in points]
            ys = [point[1] for point in points]

            min_x = min(xs)
            max_x = max(xs)
            min_y = min(ys)
            max_y = max(ys)

            # Add padding around hand
            padding = 50

            crop_left = max(0, min_x - padding)
            crop_right = min(width, max_x + padding)

            crop_top = max(0, min_y - padding)
            crop_bottom = min(height, max_y + padding)

            hand_image = image[
                crop_top:crop_bottom,
                crop_left:crop_right
            ].copy()

            # Convert points to local crop coordinates
            local_points = []

            for x, y in points:
                local_x = x - crop_left
                local_y = y - crop_top
                local_points.append((local_x, local_y))

            # Draw connections
            for start, end in connections:
                cv2.line(
                    hand_image,
                    local_points[start],
                    local_points[end],
                    (0, 255, 0),
                    2
                )

            # Enlarge image first
            enlarged = cv2.resize(
                hand_image,
                None,
                fx=ZOOM_FACTOR,
                fy=ZOOM_FACTOR,
                interpolation=cv2.INTER_CUBIC
            )

            # Draw numbered landmarks after enlargement
            for landmark_id, point in enumerate(local_points):

                x = int(point[0] * ZOOM_FACTOR)
                y = int(point[1] * ZOOM_FACTOR)

                cv2.circle(
                    enlarged,
                    (x, y),
                    7,
                    (0, 0, 255),
                    -1
                )

                number = str(landmark_id)
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.65
                thickness = 2

                text_size, baseline = cv2.getTextSize(
                    number,
                    font,
                    font_scale,
                    thickness
                )

                text_x = x + 9
                text_y = y - 9

                cv2.rectangle(
                    enlarged,
                    (text_x - 3, text_y - text_size[1] - 3),
                    (text_x + text_size[0] + 3, text_y + baseline + 3),
                    (0, 0, 0),
                    -1
                )

                cv2.putText(
                    enlarged,
                    number,
                    (text_x, text_y),
                    font,
                    font_scale,
                    (0, 255, 255),
                    thickness,
                    cv2.LINE_AA
                )

            # Add heading
            heading = (
                f"Label: {sample['label']} | "
                f"Hand: {hand_number} | "
                "Landmarks: 21"
            )

            cv2.putText(
                enlarged,
                heading,
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 0, 0),
                2
            )


            
            # Save separate hand image
            filename = (
                f"image_{index + 1}_"
                f"{sample['label']}_"
                f"hand_{hand_number}.jpg"
            )

            output_path = OUTPUT_DIR / filename

            cv2.imwrite(str(output_path), enlarged)

            print(
                f"Saved: {filename}"
            )

print("\n===== ENLARGED VALIDATION COMPLETE =====")
print("Results folder:", OUTPUT_DIR)
