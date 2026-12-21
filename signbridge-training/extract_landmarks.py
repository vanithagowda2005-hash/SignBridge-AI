
import os
import csv
import random
import cv2
import mediapipe as mp

DATASET_ROOT = r"D:\ISL-Recognition\ISL-Dataset\Static gestures of Indian Sign Language (ISL) for English Alphabet, Hindi Vowels and Numerals\ISL Images"

OUTPUT_FILE = "full_landmarks.csv"
SAMPLE_SIZE = None
random.seed(42)

COLLECTIONS = [
    ("1. Kids ISL images", "Kids ISL images in Full Sleeves"),
    ("1. Kids ISL images", "Kids ISL images in Half Sleeves"),
    ("2. Teenagers ISL Images", "Teenagers ISL images in Full Sleeves"),
    ("2. Teenagers ISL Images", "Teenagers ISL images in Half Sleeves"),
    ("3. Adults ISL Images", "Adults ISL images in Full Sleeves"),
    ("3. Adults ISL Images", "Adults ISL images in Half Sleeves"),
]

LETTERS = list("ABCD") + ["E1", "E2"] + list("FGHIJKLMNOPQRSTUVWXYZ")

# Collect image paths and their labels
all_images = []

for parent, collection in COLLECTIONS:
    alphabet_path = os.path.join(
        DATASET_ROOT, parent, collection, "English Alphabet"
    )

    for source_class in LETTERS:
        folder = os.path.join(alphabet_path, source_class)

        if not os.path.isdir(folder):
            continue

        for filename in os.listdir(folder):
            if filename.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                label = "E" if source_class in ("E1", "E2") else source_class

                all_images.append({
                    "path": os.path.join(folder, filename),
                    "label": label,
                    "source_class": source_class,
                    "collection": collection
                })

# Select a reproducible sample of 20 images
if SAMPLE_SIZE is not None and len(all_images) < SAMPLE_SIZE:
    raise ValueError("Not enough images found!")

if SAMPLE_SIZE is None:
    samples = all_images
else:
    samples = random.sample(all_images, SAMPLE_SIZE)

print("Total images found:", len(all_images))
print("Images selected:", len(samples))

# Check which images have already been processed
# Check previously completed images



# Prepare CSV columns
columns = [
    "label", "source_class", "collection", "image_path",
    "hands_detected", "hand1_present", "hand2_present",
    "hand1_handedness", "hand2_handedness"
]
# Validate existing CSV header before resuming


for hand in ("hand1", "hand2"):
    for landmark in range(21):
        for axis in ("x", "y", "z"):
            columns.append(f"{hand}_{axis}{landmark}")
# Validate existing CSV header before resuming
if os.path.exists(OUTPUT_FILE) and os.path.getsize(OUTPUT_FILE) > 0:
    with open(OUTPUT_FILE, "r", newline="", encoding="utf-8") as file:
        existing_header = next(csv.reader(file), [])

    if existing_header != columns:
        raise ValueError(
            "Existing CSV header does not match the current extraction format!"
        )
            # Check previously completed images
processed_paths = set()

if os.path.exists(OUTPUT_FILE) and os.path.getsize(OUTPUT_FILE) > 0:
    with open(OUTPUT_FILE, "r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for saved_row in reader:
            if (
                saved_row.get("image_path")
                and saved_row.get("hands_detected") in ("0", "1", "2")
                and len(saved_row) == len(columns)
                and all(
                    saved_row.get(column) is not None
                    for column in columns
                )
            ):
                    
                processed_paths.add(saved_row["image_path"])

        
samples = [
    sample for sample in samples
    if sample["path"] not in processed_paths
]

print("Already processed:", len(processed_paths))
print("Remaining images:", len(samples))

options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path="hand_landmarker.task"
    ),
    running_mode=mp.tasks.vision.RunningMode.IMAGE,
    num_hands=2,
    min_hand_detection_confidence=0.2,
    min_hand_presence_confidence=0.2
)

file_has_content = (
    os.path.exists(OUTPUT_FILE)
    and os.path.getsize(OUTPUT_FILE) > 0
)

output_file = open(OUTPUT_FILE, "a", newline="", encoding="utf-8")
writer = csv.DictWriter(output_file, fieldnames=columns)

if not file_has_content:
    writer.writeheader()
    output_file.flush()

rows = []

with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:

    for index, sample in enumerate(samples, start=1):

        image = cv2.imread(sample["path"])

        if image is None:
            print("Could not read:", sample["path"])
            continue

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        result = landmarker.detect(mp_image)

        row = {
            "label": sample["label"],
            "source_class": sample["source_class"],
            "collection": sample["collection"],
            "image_path": sample["path"],
            "hands_detected": len(result.hand_landmarks),
            "hand1_present": 0,
            "hand2_present": 0,
            "hand1_handedness": "",
            "hand2_handedness": ""
        }


        # Store up to two detected hands
        
# Store hands using handedness, not detection order
       

        # Store hands according to image position, not handedness

        detected_hands = []

        for hand_index, hand in enumerate(result.hand_landmarks[:2]):

            handedness_info = result.handedness[hand_index][0]

            detected_hands.append({
                "landmarks": hand,
                "handedness": handedness_info.category_name,
                "score": handedness_info.score,
                "wrist_x": hand[0].x
            })

        # Sort from left side of image to right side of image
        detected_hands.sort(key=lambda item: item["wrist_x"])

        for position, detected_hand in enumerate(detected_hands):

            if position == 0:
                hand_name = "hand1"
            else:
                hand_name = "hand2"

            row[f"{hand_name}_present"] = 1

            # Preserve MediaPipe's original handedness prediction
            row[f"{hand_name}_handedness"] = detected_hand["handedness"]

            print(
                f"{hand_name}: "
                f"{detected_hand['handedness']} "
                f"(confidence: {detected_hand['score']:.3f})"
            )

            # Save all 21 landmarks
            for landmark_index, point in enumerate(detected_hand["landmarks"]):

                row[f"{hand_name}_x{landmark_index}"] = point.x
                row[f"{hand_name}_y{landmark_index}"] = point.y
                row[f"{hand_name}_z{landmark_index}"] = point.z



            
        
        rows.append(row)
        if len(rows) >= 500:
            writer.writerows(rows)
            output_file.flush()
            os.fsync(output_file.fileno())
            rows.clear()
        

        if index % 100 == 0 or index == len(samples):
            print(
                f"Progress: {index}/{len(samples)} images processed"
            )

# Write the pilot CSV

# Save remaining rows
writer.writerows(rows)
output_file.flush()
os.fsync(output_file.fileno())
output_file.close()

print("\nFULL DATASET EXTRACTION COMPLETE!")
print("Output:", OUTPUT_FILE)
print("Columns per row:", len(columns))