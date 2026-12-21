
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp

INPUT_FILE = "full_landmarks.csv"
MODEL_FILE = "hand_landmarker.task"
OUTPUT_FILE = "cropped_detection_results.csv"

df = pd.read_csv(INPUT_FILE)

problem_collection = "Teenagers ISL images in Half Sleeves"

failed = df[df["hands_detected"] == 0]

# Select 20 failed images from each collection
samples = (
    failed.groupby("collection", group_keys=False)
    .sample(n=20, random_state=42)
    .reset_index(drop=True)
)

print("Total test images:", len(samples))
print("\nImages selected per collection:")
print(samples["collection"].value_counts())

# Different crop strategies
def get_crops(image):

    height, width = image.shape[:2]

    return {
        "original": image,

        # Remove some background from both sides
        "center_80": image[
            0:height,
            int(width * 0.10):int(width * 0.90)
        ],

        # Focus more closely on the person's body
        "center_65": image[
            0:height,
            int(width * 0.175):int(width * 0.825)
        ],

        # Center crop, excluding a little of the lower image
        "upper_body": image[
            0:int(height * 0.85),
            int(width * 0.10):int(width * 0.90)
        ]
    }


results = []

for confidence in [0.1, 0.2]:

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

        for _, sample in samples.iterrows():

            image = cv2.imread(sample["image_path"])

            if image is None:
                continue

            crops = get_crops(image)

            for crop_name, crop in crops.items():

                rgb = cv2.cvtColor(
                    crop,
                    cv2.COLOR_BGR2RGB
                )

                rgb = np.ascontiguousarray(rgb)

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb
                )

                result = landmarker.detect(mp_image)

                hands = len(result.hand_landmarks)

                results.append({
                    "label": sample["label"],
                    "collection": sample["collection"],
                    "image_path": sample["image_path"],
                    "confidence": confidence,
                    "crop": crop_name,
                    "hands_detected": hands
                    
                })

                print(
                    f"{sample['label']} | "
                    f"{crop_name} | "
                    f"Hands: {hands}"
                )


result_df = pd.DataFrame(results)

result_df.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\n===== FINAL CROP SUMMARY =====")

summary = result_df.groupby(
    ["confidence", "crop"]
)["hands_detected"].apply(
    lambda values: (values > 0).sum()
)

print(summary)

print("\nResults saved to:", OUTPUT_FILE)
