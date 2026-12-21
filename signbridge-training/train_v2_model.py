
import pandas as pd
import joblib

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

print("Loading V2 dataset...")

df = pd.read_csv("v2_landmarks.csv")

# Metadata must not enter the model
metadata_columns = [
    "label",
    "collection",
    "image_path"
]

feature_columns = [
    col for col in df.columns
    if col not in metadata_columns
]

# Same held-out collection as V1
test_collection = "Teenagers ISL images in Half Sleeves"

train_df = df[df["collection"] != test_collection].copy()
test_df = df[df["collection"] == test_collection].copy()

print("\n===== V2 COLLECTION SPLIT =====")
print("Training images:", len(train_df))
print("Testing images:", len(test_df))

X_train = train_df[feature_columns]
y_train = train_df["label"]

X_test = test_df[feature_columns]
y_test = test_df["label"]

model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced_subsample"
    ))
])

print("\nTraining V2 model...")
model.fit(X_train, y_train)

print("Training completed!")

print("\nEvaluating V2 model...")
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\n===== V2 RESULTS =====")
print(f"Accuracy: {accuracy * 100:.2f}%")

print("\n===== CLASSIFICATION REPORT =====")
print(classification_report(
    y_test,
    predictions,
    zero_division=0
))

labels = sorted(df["label"].unique())

cm = confusion_matrix(
    y_test,
    predictions,
    labels=labels
)

pd.DataFrame(
    cm,
    index=labels,
    columns=labels
).to_csv("v2_confusion_matrix.csv")

joblib.dump(model, "signbridge_v2_model.joblib")

print("\nV2 model saved!")
print("File: signbridge_v2_model.joblib")
print("Confusion matrix: v2_confusion_matrix.csv")
