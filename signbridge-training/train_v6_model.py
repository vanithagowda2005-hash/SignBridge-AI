
import pandas as pd
import joblib

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, VotingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

print("Loading datasets...")

df = pd.read_csv("v3_landmarks.csv")
hand_df = pd.read_csv("clean_landmarks.csv")

# Match handedness metadata to V3 features using image paths.
hand_info = hand_df[
    ["image_path", "hand1_handedness", "hand2_handedness"]
].copy()

df = df.merge(
    hand_info,
    on="image_path",
    how="left",
    validate="one_to_one"
)

# Convert handedness into numerical indicators.
df["hand1_is_left"] = (df["hand1_handedness"] == "Left").astype(int)
df["hand1_is_right"] = (df["hand1_handedness"] == "Right").astype(int)
df["hand2_is_left"] = (df["hand2_handedness"] == "Left").astype(int)
df["hand2_is_right"] = (df["hand2_handedness"] == "Right").astype(int)

df.drop(
    columns=["hand1_handedness", "hand2_handedness"],
    inplace=True
)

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

print("\n===== V6 COLLECTION SPLIT =====")
print("Training images:", len(X_train))
print("Testing images:", len(X_test))
print("Features:", X_train.shape[1])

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

model = Pipeline([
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

print("\nTraining V6 ensemble...")
model.fit(X_train, y_train)

print("Training completed!")

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\n===== V6 RESULTS =====")
print(f"Accuracy: {accuracy * 100:.2f}%")

print("\n===== CLASSIFICATION REPORT =====")
print(classification_report(y_test, predictions, zero_division=0))

labels = sorted(y.unique())

cm = confusion_matrix(y_test, predictions, labels=labels)

pd.DataFrame(
    cm,
    index=labels,
    columns=labels
).to_csv("v6_confusion_matrix.csv")

joblib.dump(model, "signbridge_v6_model.joblib")

print("\nModel saved: signbridge_v6_model.joblib")
print("Confusion matrix saved: v6_confusion_matrix.csv")
print("\nV6 TRAINING COMPLETE!")
