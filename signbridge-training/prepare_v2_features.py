
import pandas as pd
import numpy as np

print("Loading clean dataset...")

df = pd.read_csv("clean_landmarks.csv")

# Keep only information needed for training and evaluation
output = pd.DataFrame()
output["label"] = df["label"]
output["collection"] = df["collection"]
output["image_path"] = df["image_path"]

# Store each hand's original scale for relative positioning
hand_scales = {}

for hand in ["hand1", "hand2"]:

    print(f"Normalizing {hand}...")

    coordinates = {}

    for axis in ["x", "y", "z"]:
        coordinates[axis] = np.column_stack([
            pd.to_numeric(df[f"{hand}_{axis}{i}"], errors="coerce")
            for i in range(21)
        ])

    coords = np.stack(
        [coordinates["x"], coordinates["y"], coordinates["z"]],
        axis=2
    )

    # Wrist is landmark 0
    wrist = coords[:, 0:1, :]

    # Middle finger MCP is landmark 9
    middle_mcp = coords[:, 9, :2]

    # Calculate palm scale using wrist-to-MCP distance
    scale = np.linalg.norm(
        middle_mcp - wrist[:, 0, :2],
        axis=1
    )

    valid = (
        (df[f"{hand}_present"].to_numpy() == 1)
        & np.isfinite(scale)
        & (scale > 1e-8)
    )

    hand_scales[hand] = np.where(valid, scale, np.nan)

    # Center coordinates around wrist
    relative = coords - wrist

    # Normalize by palm scale
    relative = relative / hand_scales[hand][:, None, None]

    relative[~valid] = np.nan

    # Store normalized coordinates
    for i in range(21):
        for axis_index, axis in enumerate(["x", "y", "z"]):
            output[f"{hand}_{axis}{i}"] = relative[:, i, axis_index]

    output[f"{hand}_present"] = df[f"{hand}_present"]

# Preserve relative position between both wrists
print("Calculating two-hand relative position...")

hand1_wrist = np.column_stack([
    df[f"hand1_{axis}0"] for axis in ["x", "y", "z"]
])

hand2_wrist = np.column_stack([
    df[f"hand2_{axis}0"] for axis in ["x", "y", "z"]
])

both_present = (
    (df["hand1_present"].to_numpy() == 1)
    & (df["hand2_present"].to_numpy() == 1)
)

average_scale = (
    hand_scales["hand1"] + hand_scales["hand2"]
) / 2

wrist_difference = hand2_wrist - hand1_wrist

for i, axis in enumerate(["x", "y", "z"]):

    values = wrist_difference[:, i] / average_scale

    output[f"hands_relative_{axis}"] = np.where(
        both_present,
        values,
        np.nan
    )

output.to_csv("v2_landmarks.csv", index=False)

print("\n===== V2 DATASET CREATED =====")
print("Rows:", len(output))
print("Columns:", len(output.columns))
print("Output: v2_landmarks.csv")
print("\nV2 feature preparation completed!")
