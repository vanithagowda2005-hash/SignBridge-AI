
import pandas as pd

df = pd.read_csv("clean_landmarks.csv")

nm = df[df["label"].isin(["N", "M"])].copy()

print("\n===== N/M HAND DETECTION =====")

print(
    pd.crosstab(
        [nm["collection"], nm["label"]],
        nm["hands_detected"]
    )
)

print("\n===== N/M HAND 1 HANDEDNESS =====")

print(
    pd.crosstab(
        [nm["collection"], nm["label"]],
        nm["hand1_handedness"],
        dropna=False
    )
)

print("\n===== N/M HAND 2 HANDEDNESS =====")

print(
    pd.crosstab(
        [nm["collection"], nm["label"]],
        nm["hand2_handedness"],
        dropna=False
    )
)

print("\n===== OVERALL HANDEDNESS =====")

print(
    pd.crosstab(
        nm["label"],
        nm["hand1_handedness"],
        dropna=False
    )
)

print("\nHANDEDNESS DIAGNOSTIC COMPLETE!")
