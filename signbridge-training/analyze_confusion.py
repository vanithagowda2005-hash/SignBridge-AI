import pandas as pd
import numpy as np

# Load the confusion matrix
cm_df = pd.read_csv(
    "collection_confusion_matrix.csv",
    index_col=0
)

cm = cm_df.to_numpy()

# Find the most common incorrect predictions
results = []

for i, actual_letter in enumerate(cm_df.index):
    for j, predicted_letter in enumerate(cm_df.columns):

        if i != j and cm[i, j] > 0:
            results.append({
                "Actual Letter": actual_letter,
                "Predicted As": predicted_letter,
                "Wrong Predictions": cm[i, j]
            })

# Sort from most frequent to least frequent
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Wrong Predictions",
    ascending=False
)

print("\n===== TOP 15 LETTER CONFUSIONS =====")
print(results_df.head(15).to_string(index=False))

# Show the most common incorrect prediction for each letter
print("\n===== MOST CONFUSED PREDICTION PER LETTER =====")

for i, letter in enumerate(cm_df.index):

    row = cm[i].copy()
    row[i] = 0

    predicted_index = np.argmax(row)

    print(
        f"{letter} is most often predicted as "
        f"{cm_df.columns[predicted_index]} "
        f"({row[predicted_index]} times)"
    )