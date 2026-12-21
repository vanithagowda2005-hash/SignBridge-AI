import pandas as pd
from pathlib import Path
import shutil

df = pd.read_csv("misclassified_predictions.csv")

pairs = [
    ("D", "C"),
    ("N", "M"),
    ("N", "Q"),
    ("J", "G"),
    ("X", "C")
]

output = Path("misclassified_random_samples")

for actual, predicted in pairs:

    selected = df[
        (df["label"] == actual) &
        (df["predicted_label"] == predicted)
    ]

    selected = selected.sample(
        n=min(8, len(selected)),
        random_state=42
    )

    folder = output / f"Actual_{actual}_Predicted_{predicted}"
    folder.mkdir(parents=True, exist_ok=True)

    for i, (_, row) in enumerate(selected.iterrows(), 1):
        source = Path(row["image_path"])

        if source.is_file():
            shutil.copy2(
                source,
                folder / f"{i}_{source.name}"
            )

    print(f"{actual} -> {predicted}: {len(selected)} selected")

print("\nRandom image samples ready!")