
import pandas as pd
import numpy as np
import joblib

print("Loading dataset and V5 model...")

df = pd.read_csv("v3_landmarks.csv")
model = joblib.load("signbridge_v5_model.joblib")

metadata = ["label", "collection", "image_path"]
X = df.drop(columns=metadata)

test_collection = "Teenagers ISL images in Half Sleeves"
test_mask = df["collection"] == test_collection

test_df = df.loc[test_mask].copy()
X_test = X.loc[test_mask]

print("\nGenerating predictions and probabilities...")
predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)

classifier = model.named_steps["classifier"]
classes = classifier.classes_

n_index = list(classes).index("N")
m_index = list(classes).index("M")

test_df["prediction"] = predictions
test_df["confidence"] = probabilities.max(axis=1)
test_df["prob_N"] = probabilities[:, n_index]
test_df["prob_M"] = probabilities[:, m_index]

print("\n===== N/M PREDICTION CONFIDENCE =====")

for letter in ["N", "M"]:
    subset = test_df[test_df["label"] == letter]

    print(f"\nActual sign: {letter}")
    print("Total samples:", len(subset))
    print("Correct predictions:", (subset["prediction"] == letter).sum())
    print("Average confidence:", round(subset["confidence"].mean(), 4))
    print("Average probability of N:", round(subset["prob_N"].mean(), 4))
    print("Average probability of M:", round(subset["prob_M"].mean(), 4))

print("\n===== N PREDICTED AS M =====")

n_as_m = test_df[
    (test_df["label"] == "N") &
    (test_df["prediction"] == "M")
]

print("Samples:", len(n_as_m))
print("Average probability of M:", round(n_as_m["prob_M"].mean(), 4))
print("Average probability of N:", round(n_as_m["prob_N"].mean(), 4))

print("\n===== M PREDICTED AS N =====")

m_as_n = test_df[
    (test_df["label"] == "M") &
    (test_df["prediction"] == "N")
]

print("Samples:", len(m_as_n))
print("Average probability of N:", round(m_as_n["prob_N"].mean(), 4))
print("Average probability of M:", round(m_as_n["prob_M"].mean(), 4))

print("\n===== N/M DISTRIBUTION ACROSS COLLECTIONS =====")

nm_counts = (
    df[df["label"].isin(["N", "M"])]
    .groupby(["collection", "label"])
    .size()
    .unstack(fill_value=0)
)

print(nm_counts)

output_columns = [
    "label",
    "prediction",
    "confidence",
    "prob_N",
    "prob_M",
    "collection",
    "image_path"
]

test_df[
    test_df["label"].isin(["N", "M"])
][output_columns].to_csv(
    "v5_nm_diagnostics.csv",
    index=False
)

print("\nDetailed results saved: v5_nm_diagnostics.csv")
print("\nN/M DIAGNOSTIC COMPLETE!")
