
import pandas as pd

df = pd.read_csv("full_landmarks.csv")

print("\n===== HAND DETECTION BY LETTER =====")

detection_table = pd.crosstab(
    df["label"],
    df["hands_detected"]
)

detection_table.columns = [
    "No Hands",
    "One Hand",
    "Two Hands"
]

detection_table["Total"] = detection_table.sum(axis=1)

detection_table["Detection Rate (%)"] = (
    (detection_table["Total"] - detection_table["No Hands"])
    / detection_table["Total"] * 100
).round(2)

print(detection_table.to_string())

print("\n===== LOWEST DETECTION LETTERS =====")

print(
    detection_table.sort_values("Detection Rate (%)")
    [["No Hands", "Total", "Detection Rate (%)"]]
    .head(10)
)

print("\n===== DETECTION BY COLLECTION =====")

collection_table = pd.crosstab(
    df["collection"],
    df["hands_detected"]
)

collection_table.columns = [
    "No Hands",
    "One Hand",
    "Two Hands"
]

collection_table["Total"] = collection_table.sum(axis=1)

collection_table["Detection Rate (%)"] = (
    (collection_table["Total"] - collection_table["No Hands"])
    / collection_table["Total"] * 100
).round(2)

print(collection_table.to_string())

print("\n===== ANALYSIS COMPLETE =====")
