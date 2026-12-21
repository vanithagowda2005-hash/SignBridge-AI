
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

DATASET_FILE = "v3_landmarks.csv"

print("Loading V3 dataset...")
df = pd.read_csv(DATASET_FILE)

metadata = ["label", "collection", "image_path"]

X = df.drop(columns=metadata)
y = df["label"]

test_collection = "Teenagers ISL images in Half Sleeves"

train_mask = df["collection"] != test_collection
test_mask = df["collection"] == test_collection

X_train = X[train_mask]
X_test = X[test_mask]
y_train = y[train_mask]
y_test = y[test_mask]

print("\n===== V4 COLLECTION SPLIT =====")
print("Training images:", len(X_train))
print("Testing images:", len(X_test))

print("\nTraining Extra Trees model...")

model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", ExtraTreesClassifier(
        n_estimators=400,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced",
        max_features="sqrt",
        min_samples_leaf=1
    ))
])

model.fit(X_train, y_train)

print("Training completed!")

print("\nEvaluating V4 model...")

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\n===== V4 RESULTS =====")
print(f"Accuracy: {accuracy * 100:.2f}%")

print("\n===== CLASSIFICATION REPORT =====")
print(classification_report(y_test, predictions, zero_division=0))

cm = confusion_matrix(
    y_test,
    predictions,
    labels=sorted(y.unique())
)

cm_df = pd.DataFrame(
    cm,
    index=sorted(y.unique()),
    columns=sorted(y.unique())
)

cm_df.to_csv("v4_confusion_matrix.csv")

joblib.dump(model, "signbridge_v4_model.joblib")

print("\nModel saved: signbridge_v4_model.joblib")
print("Confusion matrix saved: v4_confusion_matrix.csv")
print("\nV4 TRAINING COMPLETE!")
