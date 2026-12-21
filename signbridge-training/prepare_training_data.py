
import pandas as pd
from pathlib import Path

INPUT_FILE = "full_landmarks.csv"
OUTPUT_FILE = "clean_landmarks.csv"

print("Loading original dataset...")

df = pd.read_csv(INPUT_FILE)

print("Original rows:", len(df))

# Keep only images where at least one hand was detected
clean_df = df[df["hands_detected"] >= 1].copy()

# Keep the original missing landmark values.
# Hand-presence columns tell us which hand is missing.
clean_df.to_csv(OUTPUT_FILE, index=False)

print("\n===== CLEAN DATASET SUMMARY =====")
print("Original images:", len(df))
print("Images retained:", len(clean_df))
print("Images excluded:", len(df) - len(clean_df))
print("Alphabet classes:", clean_df["label"].nunique())

print("\nClass distribution:")
print(clean_df["label"].value_counts().sort_index())

print("\nSaved successfully to:", Path(OUTPUT_FILE).resolve())
