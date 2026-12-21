
import os
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp

INPUT_FILE = "full_landmarks.csv"
MODEL_FILE = "hand_landmarker.task"
OUTPUT_FILE = "failed_detection_diagnostic.csv"

# Load original extraction results
df = pd.read_csv(INPUT_FILE)

# Select the same 15 failed images
problem_collection = "Teenagers ISL images in Half Sleeves"

failed = df[
    (df["hands_detected"] == 0) &
    (df["collection"] == problem_collection)
]

samples = failed.sample(
    n=min(15, len(failed)),
    random_state=42
)

# Conditions to test
confidence_levels = [0.1, 0.2, 0.3]
resize_scales = [1.0, 1.5, 2.0]

results = []

for confidence in confidence_levels:

    print("\n================================")
    print("CONFIDENCE:", confidence)
    print("================================")

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=MODEL_FILE
        ),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=confidence,
        min_hand_presence_confidence=confidence
    )

    with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:

        for scale in resize_scales:

            detected_count = 0

            print(f"\nTesting image scale: {scale}x")

            for _, sample in samples.iterrows():

                image = cv2.imread(sample["image_path"])

                if image is None:
                    print("Could not read:", sample["image_path"])
                    continue

                if scale != 1.0:

                    height, width = image.shape[:2]

                    new_width = int(width * scale)
                    new_height = int(height * scale)

                    image = cv2.resize(
                        image,
                        (new_width, new_height),
                        interpolation=cv2.INTER_CUBIC
                    )

                rgb = cv2.cvtColor(
                    image,
                    cv2.COLOR_BGR2RGB
                )

                rgb = np.ascontiguousarray(rgb)

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb
                )

                result = landmarker.detect(mp_image)

                hands = len(result.hand_landmarks)

                if hands > 0:
                    detected_count += 1

                results.append({
                    "label": sample["label"],
                    "image_path": sample["image_path"],
                    "confidence": confidence,
                    "image_scale": scale,
                    "hands_detected": hands
                })

            print(
                f"Detected hands in {detected_count}/"
                f"{len(samples)} images"
            )

# Save diagnostic results separately
result_df = pd.DataFrame(results)

result_df.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\n===== FINAL DIAGNOSTIC SUMMARY =====")

summary = result_df.groupby(
    ["confidence", "image_scale"]
)["hands_detected"].apply(
    lambda values: (values > 0).sum()
)

print(summary)

print("\nDiagnostic completed!")
print("Results saved to:", OUTPUT_FILE)
