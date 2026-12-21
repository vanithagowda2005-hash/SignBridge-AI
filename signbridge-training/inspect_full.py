
import pandas as pd

FILE = "full_landmarks.csv"

df = pd.read_csv(FILE)

metadata_columns = [
    "label",
    "source_class",
    "collection",
    "image_path",
    "hands_detected",
    "hand1_present",
    "hand2_present",
    "hand1_handedness",
    "hand2_handedness"
]

coordinate_columns = [
    col for col in df.columns
    if col not in metadata_columns
]

print("\n===== FULL DATASET INFORMATION =====")
print("Rows:", len(df))
print("Columns:", len(df.columns))

print("\n===== ALPHABET DISTRIBUTION =====")
print(df["label"].value_counts().sort_index())

print("\n===== UNIQUE LABELS =====")
print("Number of labels:", df["label"].nunique())
print(sorted(df["label"].dropna().unique()))

print("\n===== HAND DETECTION =====")
print(df["hands_detected"].value_counts(dropna=False).sort_index())

print("\n===== MISSING VALUES =====")
print("Missing labels:", df["label"].isna().sum())
print("Missing image paths:", df["image_path"].isna().sum())
print(
    "Missing coordinate values:",
    df[coordinate_columns].isna().sum().sum()
)

print("\n===== DUPLICATE IMAGES =====")
print("Duplicate image paths:", df["image_path"].duplicated().sum())

print("\n===== COLLECTION DISTRIBUTION =====")
print(df["collection"].value_counts())

print("\n===== INSPECTION COMPLETE =====")
