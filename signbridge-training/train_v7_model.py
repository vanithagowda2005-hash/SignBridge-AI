
import pandas as pd
import joblib

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    VotingClassifier
)
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

print("Loading V7 dataset...")

df = pd.read_csv("v7_landmarks.csv")
hand_df = pd.read_csv("clean_landmarks.csv")

# Add MediaPipe handedness information, as in V6.
hand_info = hand_df[
    ["image_path", "hand1_handedness", "hand2_handedness"]
].copy()

df = df.merge(
    hand_info,
    on="image_path",
    how="left",
    validate="one_to_one"
)

# Convert handedness into numerical features.
df["hand1_is_left"] = (
    df["hand1_handedness"] == "Left"
).astype(int)

df["hand1_is_right"] = (
    df["hand1_handedness"] == "Right"
).astype(int)

df["hand2_is_left"] = (
    df["hand2_handedness"] == "Left"
).astype(int)

df["hand2_is_right"] = (
    df["hand2_handedness"] == "Right"
).astype(int)

df.drop(
    columns=["hand1_handedness", "hand2_handedness"],
    inplace=True
)

# Separate features and labels.
metadata = ["label", "collection", "image_path"]

X = df.drop(columns=metadata)
y = df["label"]

# Keep exactly the same collection split as V6.
test_collection = "Teenagers ISL images in Half Sleeves"

train_mask = df["collection"] != test_collection
test_mask = df["collection"] == test_collection

X_train = X.loc[train_mask]
X_test = X.loc[test_mask]

y_train = y.loc[train_mask]
y_test = y.loc[test_mask]

print("\n===== V7 COLLECTION SPLIT =====")
print("Training images:", len(X_train))
print("Testing images:", len(X_test))
print("Features:", X_train.shape[1])
print("Classes:", y.nunique())

print("\nTraining V7 model...")

rf = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced_subsample"
)

et = ExtraTreesClassifier(
    n_estimators=400,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced",
    max_features="sqrt"
)

ensemble = VotingClassifier(
    estimators=[
        ("random_forest", rf),
        ("extra_trees", et)
    ],
    voting="soft",
    n_jobs=-1
)

model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", ensemble)
])

model.fit(X_train, y_train)

print("Training completed!")

print("\nEvaluating V7 model...")

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\n===== V7 RESULTS =====")
print(f"Accuracy: {accuracy * 100:.2f}%")

print("\n===== CLASSIFICATION REPORT =====")
print(
    classification_report(
        y_test,
        predictions,
        zero_division=0
    )
)

# Save confusion matrix.
labels = sorted(y.unique())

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

cm_df.to_csv("v7_confusion_matrix.csv")

# Save model separately. V6 remains untouched.
joblib.dump(model, "signbridge_v7_model.joblib")

print("\nV7 confusion matrix saved.")
print("V7 model saved: signbridge_v7_model.joblib")
print("\nV7 TRAINING COMPLETE!")
