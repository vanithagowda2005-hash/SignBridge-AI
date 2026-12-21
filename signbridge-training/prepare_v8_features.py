
import pandas as pd

V3_FILE = "v3_landmarks.csv"
V7_FILE = "v7_landmarks.csv"
OUTPUT_FILE = "v8_landmarks.csv"

print("Loading V3 dataset...")
v3 = pd.read_csv(V3_FILE)

print("Loading V7 dataset...")
v7 = pd.read_csv(V7_FILE)

# Check that both datasets contain the same images in the same order.
if len(v3) != len(v7):
    raise ValueError("V3 and V7 row counts do not match!")

if not v3["image_path"].equals(v7["image_path"]):
    raise ValueError("Image order differs between V3 and V7!")

if not v3["label"].equals(v7["label"]):
    raise ValueError("Labels differ between V3 and V7!")

metadata = ["label", "collection", "image_path"]

# Original landmark coordinates from V3.
coordinate_columns = [
    f"hand{hand}_{axis}{i}"
    for hand in [1, 2]
    for i in range(21)
    for axis in ["x", "y", "z"]
]

# Keep original coordinates and geometric features from V3.
v3_features = v3.drop(columns=metadata).copy()

# Rotation-normalized coordinates from V7.
v7_coordinates = v7[coordinate_columns].copy()

# Rename V7 coordinates so both representations are preserved.
v7_coordinates.columns = [
    f"rot_{column}" for column in v7_coordinates.columns
]

print("Combining original and rotation-normalized features...")

output = pd.concat(
    [
        v3[metadata].reset_index(drop=True),
        v3_features.reset_index(drop=True),
        v7_coordinates.reset_index(drop=True)
    ],
    axis=1
)

print("\nSaving V8 dataset...")
output.to_csv(OUTPUT_FILE, index=False)

print("\n===== V8 FEATURE PREPARATION COMPLETE =====")
print("Rows:", len(output))
print("Columns:", len(output.columns))
print("Features:", len(output.columns) - len(metadata))
print("Saved:", OUTPUT_FILE)
