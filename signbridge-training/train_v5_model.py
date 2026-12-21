
import pandas as pd
import joblib

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, VotingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

DATASET_FILE = "v3_landmarks.csv"
TEST_COLLECTION = "Teenagers ISL images in Half Sleeves"

print("Loading V3 dataset...")
df = pd.read_csv(DATASET_FILE)

metadata = ["label", "collection", "image_path"]

X = df.drop(columns=metadata)
y = df["label"]

train_mask = df["collection"] != TEST_COLLECTION
test_mask = df["collection"] == TEST_COLLECTION

X_train = X[train_mask]
X_test = X[test_mask]
y_train = y[train_mask]
y_test = y[test_mask]

print("\n===== V5 COLLECTION SPLIT =====")
print("Training images:", len(X_train))
print("Testing images:", len(X_test))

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

ensemble = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", VotingClassifier(
        estimators=[
            ("random_forest", rf),
            ("extra_trees", et)
        ],
        voting="soft",
        n_jobs=-1
    ))
])

print("\nTraining V5 ensemble...")
ensemble.fit(X_train, y_train)

print("Training completed!")

print("\nEvaluating V5 model...")
predictions = ensemble.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\n===== V5 RESULTS =====")
print(f"Accuracy: {accuracy * 100:.2f}%")

print("\n===== CLASSIFICATION REPORT =====")
print(classification_report(y_test, predictions, zero_division=0))

labels = sorted(y.unique())

cm = confusion_matrix(y_test, predictions, labels=labels)

pd.DataFrame(
    cm,
    index=labels,
    columns=labels
).to_csv("v5_confusion_matrix.csv")

joblib.dump(ensemble, "signbridge_v5_model.joblib")

print("\nModel saved: signbridge_v5_model.joblib")
print("Confusion matrix saved: v5_confusion_matrix.csv")
print("\nV5 TRAINING COMPLETE!")
