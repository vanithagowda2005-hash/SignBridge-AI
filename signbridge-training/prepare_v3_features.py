
import numpy as np
import pandas as pd

INPUT_FILE = "v2_landmarks.csv"
OUTPUT_FILE = "v3_landmarks.csv"

df = pd.read_csv(INPUT_FILE)

print("Loaded V2 dataset:", df.shape)

# MediaPipe hand landmark connections
FINGERS = {
    "thumb": [1, 2, 3, 4],
    "index": [5, 6, 7, 8],
    "middle": [9, 10, 11, 12],
    "ring": [13, 14, 15, 16],
    "pinky": [17, 18, 19, 20],
}

WRIST = 0

def get_point(row, hand, landmark):
    return np.array([
        row[f"{hand}_x{landmark}"],
        row[f"{hand}_y{landmark}"],
        row[f"{hand}_z{landmark}"],
    ], dtype=float)


def distance(a, b):
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        return np.nan
    return float(np.linalg.norm(a - b))


def angle(a, b, c):
    if not all(np.all(np.isfinite(p)) for p in (a, b, c)):
        return np.nan

    ba = a - b
    bc = c - b

    denominator = np.linalg.norm(ba) * np.linalg.norm(bc)

    if denominator < 1e-8:
        return np.nan

    cosine = np.dot(ba, bc) / denominator
    cosine = np.clip(cosine, -1.0, 1.0)

    return float(np.degrees(np.arccos(cosine)))


feature_rows = []

print("Generating geometric features...")

for row in df.to_dict("records"):
    features = {}

    for hand in ["hand1", "hand2"]:

        # Skip absent hands
        present = row[f"{hand}_present"]

        if present != 1:
            continue

        points = {
            i: get_point(row, hand, i)
            for i in range(21)
        }

        # 1. Wrist-to-fingertip distances
        for finger, indices in FINGERS.items():
            tip = indices[-1]

            features[f"{hand}_{finger}_wrist_distance"] = distance(
                points[WRIST], points[tip]
            )

        # 2. Finger segment distances
        for finger, indices in FINGERS.items():
            for i in range(len(indices) - 1):
                a = indices[i]
                b = indices[i + 1]

                features[
                    f"{hand}_{finger}_segment_{i}"
                ] = distance(points[a], points[b])

        # 3. Finger joint angles
        for finger, indices in FINGERS.items():
            for i in range(1, len(indices) - 1):
                a = indices[i - 1]
                b = indices[i]
                c = indices[i + 1]

                features[
                    f"{hand}_{finger}_angle_{i}"
                ] = angle(points[a], points[b], points[c])

        # 4. Distances between fingertips
        fingertips = {
            finger: indices[-1]
            for finger, indices in FINGERS.items()
        }

        names = list(fingertips.keys())

        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                finger_a = names[i]
                finger_b = names[j]

                features[
                    f"{hand}_{finger_a}_{finger_b}_tip_distance"
                ] = distance(
                    points[fingertips[finger_a]],
                    points[fingertips[finger_b]]
                )

    feature_rows.append(features)

geometry_df = pd.DataFrame(feature_rows)

# Combine original V2 features with new geometric features
result = pd.concat(
    [
        df.reset_index(drop=True),
        geometry_df.reset_index(drop=True)
    ],
    axis=1
)

result.to_csv(OUTPUT_FILE, index=False)

print("\n===== V3 FEATURE GENERATION COMPLETE =====")
print("Original V2 shape:", df.shape)
print("New geometric features:", geometry_df.shape[1])
print("Final V3 shape:", result.shape)
print("Saved:", OUTPUT_FILE)
