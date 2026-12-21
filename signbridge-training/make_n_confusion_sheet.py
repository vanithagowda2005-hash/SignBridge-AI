from PIL import Image, ImageDraw
from pathlib import Path

folders = [
    Path("misclassified_random_samples/Actual_N_Predicted_M"),
    Path("misclassified_random_samples/Actual_N_Predicted_Q")
]

thumb_width = 300
thumb_height = 220
label_height = 35

sheet = Image.new(
    "RGB",
    (thumb_width * 4, (thumb_height + label_height) * 4),
    "white"
)

draw = ImageDraw.Draw(sheet)

for folder_index, folder in enumerate(folders):

    images = list(folder.glob("*.jpg"))

    for i, path in enumerate(images):

        image = Image.open(path).convert("RGB")
        image.thumbnail((thumb_width - 10, thumb_height - 10))

        x = (i % 4) * thumb_width
        y = (i // 4 + folder_index * 2) * (thumb_height + label_height)

        sheet.paste(image, (x, y))

        label = f"{folder.name} | {path.name}"
        draw.text(
            (x + 5, y + thumb_height),
            label,
            fill="black"
        )

sheet.save("N_confusion_contact_sheet.jpg")

print("Contact sheet created!")