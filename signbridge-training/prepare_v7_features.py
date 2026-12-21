
import numpy as np
import pandas as pd

INPUT_FILE = "clean_landmarks.csv"
OUTPUT_FILE = "v7_landmarks.csv"

print("Loading clean dataset...")
df = pd.read_csv(INPUT_FILE)

FINGERS = {
    "thumb": [1, 2, 3, 4],
    "index": [5, 6, 7, 8],
    "middle": [9, 10, 11, 12],
    "ring": [13, 14, 15, 16],
    "pinky": [17, 18, 19, 20],
}

output = pd.DataFrame({
    "label": df["label"],
    "collection": df["collection"],
    "image_path": df["image_path"],
})

EPSILON = 1e-8


def normalize_hand(row, hand):
    coords = np.array([
        [
            row[f"{hand}_{axis}{i}"]
            for axis in ["x", "y", "z"]
        ]
        for i in range(21)
    ], dtype=float)

    if row[f"{hand}_present"] != 1:
        return np.full((21, 3), np.nan)

    if not np.all(np.isfinite(coords[0])):
        return np.full((21, 3), np.nan)

    # Center at wrist.
    coords = coords - coords[0]

    # Palm scale.
    palm_vector = coords[9, :]

    scale = np.linalg.norm(palm_vector)

    if not np.isfinite(scale) or scale < EPSILON:
        return np.full((21, 3), np.nan)

    coords = coords / scale

    # First local axis: wrist to middle MCP.
    axis_y = coords[9]

    axis_y_norm = np.linalg.norm(axis_y)

    if axis_y_norm < EPSILON:
        return np.full((21, 3), np.nan)

    axis_y = axis_y / axis_y_norm

    # Use index MCP to define the palm's lateral direction.
    index_vector = coords[5]

    axis_x = index_vector - np.dot(index_vector, axis_y) * axis_y

    axis_x_norm = np.linalg.norm(axis_x)

    if axis_x_norm < EPSILON:
        return np.full((21, 3), np.nan)

    axis_x = axis_x / axis_x_norm

    # Third axis completes an orthonormal frame.
    axis_z = np.cross(axis_x, axis_y)

    axis_z_norm = np.linalg.norm(axis_z)

    if axis_z_norm < EPSILON:
        return np.full((21, 3), np.nan)

    axis_z = axis_z / axis_z_norm

    # Recalculate X for numerical orthogonality.
    axis_x = np.cross(axis_y, axis_z)
    axis_x = axis_x / np.linalg.norm(axis_x)

    # Project every landmark into the local coordinate frame.
    rotation = np.column_stack([
        axis_x,
        axis_y,
        axis_z
    ])

    normalized = coords @ rotation

    return normalized


print("Generating rotation-normalized landmarks...")

all_features = []

for row in df.to_dict("records"):

    features = {}

    for hand in ["hand1", "hand2"]:

        normalized = normalize_hand(row, hand)

        for i in range(21):
            for axis_index, axis in enumerate(["x", "y", "z"]):
                features[
                    f"{hand}_{axis}{i}"
                ] = normalized[i, axis_index]

        features[f"{hand}_present"] = row[f"{hand}_present"]

    all_features.append(features)

landmark_df = pd.DataFrame(all_features)

output = pd.concat(
    [
        output.reset_index(drop=True),
        landmark_df.reset_index(drop=True)
    ],
    axis=1
)

print("Generating geometric features...")

def distance(a, b):
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        return np.nan

    return float(np.linalg.norm(a - b))


def angle(a, b, c):
    if not all(np.all(np.isfinite(p)) for p in [a, b, c]):
        return np.nan

    ba = a - b
    bc = c - b

    denominator = np.linalg.norm(ba) * np.linalg.norm(bc)

    if denominator < EPSILON:
        return np.nan

    cosine = np.dot(ba, bc) / denominator
    cosine = np.clip(cosine, -1.0, 1.0)

    return float(np.degrees(np.arccos(cosine)))


geometry_rows = []

for row in output.to_dict("records"):

    features = {}

    for hand in ["hand1", "hand2"]:

        if row[f"{hand}_present"] != 1:
            continue

        points = {
            i: np.array([
                row[f"{hand}_x{i}"],
                row[f"{hand}_y{i}"],
                row[f"{hand}_z{i}"]
            ], dtype=float)
            for i in range(21)
        }

        for finger, indices in FINGERS.items():

            features[
                f"{hand}_{finger}_wrist_distance"
            ] = distance(points[0], points[indices[-1]])

            for j in range(len(indices) - 1):
                a, b = indices[j], indices[j + 1]

                features[
                    f"{hand}_{finger}_segment_{j}"
                ] = distance(points[a], points[b])

            for j in range(1, len(indices) - 1):
                a, b, c = indices[j - 1:j + 2]

                features[
                    f"{hand}_{finger}_angle_{j}"
                ] = angle(points[a], points[b], points[c])

        tips = [indices[-1] for indices in FINGERS.values()]
        names = list(FINGERS.keys())

        for i in range(len(tips)):
            for j in range(i + 1, len(tips)):
                features[
                    f"{hand}_{names[i]}_{names[j]}_tip_distance"
                ] = distance(points[tips[i]], points[tips[j]])

    geometry_rows.append(features)

geometry_df = pd.DataFrame(geometry_rows)

output = pd.concat(
    [
        output.reset_index(drop=True),
        geometry_df.reset_index(drop=True)
    ],
    axis=1
)

print("Calculating relative wrist positions...")

hand1_wrist = np.column_stack([
    df[f"hand1_{axis}0"].to_numpy()
    for axis in ["x", "y", "z"]
])

hand2_wrist = np.column_stack([
    df[f"hand2_{axis}0"].to_numpy()
    for axis in ["x", "y", "z"]
])

both_present = (
    (df["hand1_present"].to_numpy() == 1)
    & (df["hand2_present"].to_numpy() == 1)
)

scales = {}

for hand in ["hand1", "hand2"]:
    wrist = df[[f"{hand}_{axis}0" for axis in ["x", "y"]]].to_numpy()
    middle = df[[f"{hand}_{axis}9" for axis in ["x", "y"]]].to_numpy()

    scales[hand] = np.linalg.norm(middle - wrist, axis=1)

average_scale = (scales["hand1"] + scales["hand2"]) / 2

wrist_difference = hand2_wrist - hand1_wrist

for i, axis in enumerate(["x", "y", "z"]):
    output[f"hands_relative_{axis}"] = np.where(
        both_present & (average_scale > EPSILON),
        wrist_difference[:, i] / average_scale,
        np.nan
    )

print("\nSaving V7 dataset...")
output.to_csv(OUTPUT_FILE, index=False)

print("\n===== V7 FEATURE PREPARATION COMPLETE =====")
print("Rows:", len(output))
print("Columns:", len(output.columns))
print("Features:", len(output.columns) - 3)
print("Saved:", OUTPUT_FILE)
