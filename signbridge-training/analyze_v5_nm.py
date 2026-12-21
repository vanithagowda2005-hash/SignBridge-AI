
import pandas as pd

cm = pd.read_csv("v5_confusion_matrix.csv", index_col=0)

for letter in ["N", "M"]:
    print(f"\n===== TRUE {letter}: PREDICTIONS =====")

    row = cm.loc[letter].sort_values(ascending=False)

    for predicted, count in row.items():
        if count > 0:
            print(f"{letter} predicted as {predicted}: {count}")

print("\n===== N AND M CONFUSION =====")
print("N predicted as M:", cm.loc["N", "M"])
print("M predicted as N:", cm.loc["M", "N"])
