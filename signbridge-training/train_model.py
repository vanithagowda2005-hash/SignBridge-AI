
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

print("Loading clean dataset...")

df = pd.read_csv("clean_landmarks.csv")

# Metadata columns must not be used as model features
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

# 126 landmark coordinates + 2 hand-presence indicators
feature_columns = coordinate_columns + [
    "hand1_present",
    "hand2_present"
]

X = df[feature_columns]
y = df["label"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# Build preprocessing and classification pipeline
model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced_subsample"
    ))
])

print("\nTraining Random Forest model...")
model.fit(X_train, y_train)

print("\nTraining completed!")

# Evaluate model
print("\nEvaluating model...")

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\n===== MODEL PERFORMANCE =====")
print(f"Accuracy: {accuracy * 100:.2f}%")

print("\n===== CLASSIFICATION REPORT =====")
print(classification_report(
    y_test,
    y_pred,
    zero_division=0
))

# Save confusion matrix
cm = confusion_matrix(
    y_test,
    y_pred,
    labels=sorted(y.unique())
)

cm_df = pd.DataFrame(
    cm,
    index=sorted(y.unique()),
    columns=sorted(y.unique())
)

cm_df.to_csv("confusion_matrix.csv")

# Save trained model
joblib.dump(model, "signbridge_random_forest.joblib")

print("\n===== SAVED FILES =====")
print("Model: signbridge_random_forest.joblib")
print("Confusion matrix: confusion_matrix.csv")

print("\nSIGNBRIDGE BASELINE TRAINING COMPLETED!")
