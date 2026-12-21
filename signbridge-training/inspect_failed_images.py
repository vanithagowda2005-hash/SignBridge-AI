
import pandas as pd

df = pd.read_csv("full_landmarks.csv")

failed = df[df["hands_detected"] == 0]

print("\n===== NO-HAND IMAGES BY COLLECTION =====")

print(
    failed.groupby("collection")
    .size()
    .sort_values(ascending=False)
)

print("\n===== NO-HAND IMAGES BY LETTER =====")

print(
    failed.groupby("label")
    .size()
    .sort_values(ascending=False)
)

print("\n===== SAMPLE FAILED IMAGES =====")

# Examine the collection with the most failures
problem_collection = "Teenagers ISL images in Half Sleeves"

samples = failed[
    failed["collection"] == problem_collection
].sample(
    n=min(15, len(failed[failed["collection"] == problem_collection])),
    random_state=42
)

for _, row in samples.iterrows():
    print(
        "\nLabel:", row["label"],
        "\nSource class:", row["source_class"],
        "\nImage:", row["image_path"]
    )

print("\n===== INSPECTION COMPLETE =====")
