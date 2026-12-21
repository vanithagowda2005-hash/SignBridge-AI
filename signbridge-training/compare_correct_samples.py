import pandas as pd
import joblib
from pathlib import Path
import shutil

df = pd.read_csv("clean_landmarks.csv")

test_collection = "Teenagers ISL images in Half Sleeves"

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

feature_columns = coordinate_columns + [
    "hand1_present",
    "hand2_present"
]

test_df = df[df["collection"] == test_collection].copy()

model = joblib.load("signbridge_collection_test_model.joblib")

X_test = test_df[feature_columns]
predictions = model.predict(X_test)

test_df["predicted_label"] = predictions

correct_df = test_df[
    test_df["label"] == test_df["predicted_label"]
]

output_folder = Path("correct_comparison_samples")

for letter in ["N", "M", "Q"]:

    selected = correct_df[
        correct_df["label"] == letter
    ].sample(
        n=6,
        random_state=42
    )

    folder = output_folder / letter
    folder.mkdir(parents=True, exist_ok=True)

    for i, (_, row) in enumerate(selected.iterrows(), 1):

        source = Path(row["image_path"])

        if source.is_file():
            shutil.copy2(
                source,
                folder / f"{letter}_{i}_{source.name}"
            )

    print(f"{letter}: {len(selected)} correct samples selected")

print("\nComparison images saved in:", output_folder)