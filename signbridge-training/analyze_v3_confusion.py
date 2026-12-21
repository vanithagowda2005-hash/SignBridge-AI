
import pandas as pd
import numpy as np

FILE = "v3_confusion_matrix.csv"

cm = pd.read_csv(FILE, index_col=0)

# Convert to numeric values
cm = cm.apply(pd.to_numeric)

# Get the 20 most frequent incorrect predictions
errors = []

for actual in cm.index:
    for predicted in cm.columns:
        if actual != predicted:
            count = int(cm.loc[actual, predicted])

            if count > 0:
                errors.append({
                    "Actual": actual,
                    "Predicted": predicted,
                    "Wrong predictions": count
                })

errors_df = pd.DataFrame(errors)
errors_df = errors_df.sort_values(
    "Wrong predictions",
    ascending=False
)

print("\n===== TOP 20 V3 CONFUSIONS =====")
print(errors_df.head(20).to_string(index=False))

errors_df.head(20).to_csv(
    "v3_top_confusions.csv",
    index=False
)

# Calculate recall for every class
print("\n===== CLASS-WISE RECALL =====")

for label in cm.index:
    total = cm.loc[label].sum()

    if total > 0:
        recall = cm.loc[label, label] / total * 100
        print(f"{label}: {recall:.2f}%")

print("\nSaved: v3_top_confusions.csv")
