
import pandas as pd

df = pd.read_csv("pilot_landmarks.csv")

print("\n===== DATASET INFORMATION =====")
print("Rows:", len(df))
print("Columns:", len(df.columns))

print("\n===== ALPHABET DISTRIBUTION =====")
print(df["label"].value_counts().sort_index())

print("\n===== HAND DETECTION =====")
print(df["hands_detected"].value_counts().sort_index())

print("\n===== MISSING COORDINATES =====")

coordinate_columns = [
    col for col in df.columns
    if col.startswith(("hand1_", "hand2_"))
    and any(axis in col for axis in ["_x", "_y", "_z"])
]

print("Coordinate columns:", len(coordinate_columns))
print("Total missing coordinate values:",
      df[coordinate_columns].isna().sum().sum())

print("\n===== SAMPLE DATA =====")
print(df[[
    "label",
    "collection",
    "hands_detected",
    "hand1_present",
    "hand2_present"
]].to_string(index=False))
print("\n===== HANDEDNESS INFORMATION =====")

print(df[[
    "label",
    "hand1_handedness",
    "hand2_handedness"
]].to_string(index=False))

print("\nHand 1 distribution:")
print(df["hand1_handedness"].value_counts(dropna=False))

print("\nHand 2 distribution:")
print(df["hand2_handedness"].value_counts(dropna=False))

print("\nCSV inspection completed!")
