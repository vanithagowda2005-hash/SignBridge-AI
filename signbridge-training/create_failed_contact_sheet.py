
import pandas as pd
import cv2
import numpy as np

df = pd.read_csv("full_landmarks.csv")

problem_collection = "Teenagers ISL images in Half Sleeves"

failed = df[
    (df["hands_detected"] == 0) &
    (df["collection"] == problem_collection)
]

samples = failed.sample(
    n=min(15, len(failed)),
    random_state=42
)

# Contact sheet settings
cell_width = 300
cell_height = 240
columns = 3
rows = (len(samples) + columns - 1) // columns

sheet = np.full(
    (rows * cell_height, columns * cell_width, 3),
    255,
    dtype=np.uint8
)

for index, (_, row) in enumerate(samples.iterrows()):

    image_path = row["image_path"]
    image = cv2.imread(image_path)

    if image is None:
        print("Could not read:", image_path)
        continue

    image = cv2.resize(image, (280, 195))

    x = (index % columns) * cell_width + 10
    y = (index // columns) * cell_height + 10

    sheet[y:y+195, x:x+280] = image

    label = f"Letter: {row['label']}"

    cv2.putText(
        sheet,
        label,
        (x, y + 220),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 0),
        2
    )

    print(index + 1, label, image_path)

cv2.imwrite("failed_contact_sheet.jpg", sheet)

print("\nContact sheet created: failed_contact_sheet.jpg")
