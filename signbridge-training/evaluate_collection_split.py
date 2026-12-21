
import pandas as pd
import joblib
from pathlib import Path
import shutil
from sklearn.metrics import confusion_matrix

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

print("Loading clean dataset...")

df = pd.read_csv("clean_landmarks.csv")

# Keep metadata out of model inputs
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

# Entire collection reserved for testing
test_collection = "Teenagers ISL images in Half Sleeves"

train_df = df[df["collection"] != test_collection].copy()
test_df = df[df["collection"] == test_collection].copy()

print("\n===== COLLECTION SPLIT =====")
print("Training images:", len(train_df))
print("Testing images:", len(test_df))
print("Held-out collection:", test_collection)

# Check that every alphabet exists in both groups
print("\nClasses in training:", train_df["label"].nunique())
print("Classes in testing:", test_df["label"].nunique())

missing_classes = sorted(
    set(train_df["label"]) - set(test_df["label"])
)
missing_test_classes = sorted(
    set(test_df["label"]) - set(train_df["label"])
)

if missing_classes or missing_test_classes:
    raise ValueError(
        f"Class mismatch. Missing in test: {missing_classes}; "
        f"missing in training: {missing_test_classes}"
    )

X_train = train_df[feature_columns]
y_train = train_df["label"]

X_test = test_df[feature_columns]
y_test = test_df["label"]

# Build a fresh model
model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced_subsample"
    ))
])

print("\nTraining on five collections...")
model.fit(X_train, y_train)

print("Training completed!")

print("\nTesting on unseen collection...")
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\n===== COLLECTION TEST RESULTS =====")
print(f"Accuracy: {accuracy * 100:.2f}%")

print("\n===== CLASSIFICATION REPORT =====")
print(classification_report(
    y_test,
    predictions,
    zero_division=0
))
# Generate confusion matrix
labels = sorted(df["label"].unique())

cm = confusion_matrix(
    y_test,
    predictions,
    labels=labels
)

cm_df = pd.DataFrame(
    cm,
    index=labels,
    columns=labels
)

cm_df.to_csv("collection_confusion_matrix.csv")
# ==========================================
# SAVE MISCLASSIFIED PREDICTIONS
# ==========================================

print("\nAnalyzing incorrect predictions...")

# Add predictions to the original testing data
errors_df = test_df.copy()
errors_df["predicted_label"] = predictions

# Keep only incorrectly classified images
errors_df = errors_df[
    errors_df["label"] != errors_df["predicted_label"]
].copy()

# Save details of every incorrect prediction
errors_df.to_csv(
    "misclassified_predictions.csv",
    index=False
)

print("Total incorrect predictions:", len(errors_df))
print("Saved: misclassified_predictions.csv")


# ==========================================
# COPY SAMPLE IMAGES FOR VISUAL INSPECTION
# ==========================================

output_folder = Path("misclassified_samples")

# Focus on the five most frequent confusion pairs
confusion_pairs = [
    ("D", "C"),
    ("N", "M"),
    ("N", "Q"),
    ("J", "G"),
    ("X", "C")
]

images_per_pair = 8

copied_count = 0

for actual, predicted in confusion_pairs:

    pair_df = errors_df[
        (errors_df["label"] == actual) &
        (errors_df["predicted_label"] == predicted)
    ].head(images_per_pair)

    pair_folder = output_folder / f"Actual_{actual}_Predicted_{predicted}"
    pair_folder.mkdir(parents=True, exist_ok=True)

    for index, (_, row) in enumerate(pair_df.iterrows(), start=1):

        source_path = Path(row["image_path"])

        if source_path.is_file():

            destination_path = pair_folder / (
                f"{index}_{source_path.name}"
            )

            shutil.copy2(source_path, destination_path)
            copied_count += 1

    print(
        f"{actual} predicted as {predicted}: "
        f"{len(pair_df)} selected"
    )

print("\nMisclassified image samples copied:", copied_count)
print("Folder:", output_folder)

print("\nConfusion matrix saved!")
print("File: collection_confusion_matrix.csv")

joblib.dump(model, "signbridge_collection_test_model.joblib")

print("\nCollection evaluation completed!")
print("Saved: signbridge_collection_test_model.joblib")
