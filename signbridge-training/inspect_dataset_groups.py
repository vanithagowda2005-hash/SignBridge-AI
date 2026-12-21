
import pandas as pd
from pathlib import PureWindowsPath

df = pd.read_csv("clean_landmarks.csv")

print("===== DATASET GROUP INSPECTION =====")

for collection, group in df.groupby("collection"):

    print(f"\nCollection: {collection}")
    print("Images:", len(group))

    print("Example image paths:")

    for path in group["image_path"].head(5):
        p = PureWindowsPath(path)

        print("  Filename:", p.name)
        print("  Parent folder:", p.parent.name)
        print("  Grandparent folder:", p.parent.parent.name)
        print("  Full path:", path)

print("\n===== FILENAME PATTERN CHECK =====")

print("Unique filenames:", df["image_path"].apply(
    lambda p: PureWindowsPath(p).name
).nunique())

print("Unique image paths:", df["image_path"].nunique())

print("\nInspection completed!")
