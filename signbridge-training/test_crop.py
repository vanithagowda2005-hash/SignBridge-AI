
import cv2
import mediapipe as mp

IMAGE_PATH = r"D:\ISL-Recognition\ISL-Dataset\Static gestures of Indian Sign Language (ISL) for English Alphabet, Hindi Vowels and Numerals\ISL Images\3. Adults ISL Images\Adults ISL images in Full Sleeves\English Alphabet\F\F (100).jpg"

image = cv2.imread(IMAGE_PATH)

if image is None:
    print("Could not load image!")
    raise SystemExit

# Crop the central hand region
height, width = image.shape[:2]

crop = image[
    int(height * 0.35):int(height * 0.85),
    int(width * 0.25):int(width * 0.75)
]

# Enlarge the cropped region
crop = cv2.resize(
    crop,
    None,
    fx=2,
    fy=2,
    interpolation=cv2.INTER_CUBIC
)

rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path="hand_landmarker.task"
    ),
    running_mode=mp.tasks.vision.RunningMode.IMAGE,
    num_hands=2,
    min_hand_detection_confidence=0.1,
    min_hand_presence_confidence=0.1
)

with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    result = landmarker.detect(mp_image)

    print("\nCROPPED IMAGE TEST")
    print("----------------------")
    print("Hands detected:", len(result.hand_landmarks))

    for i, hand in enumerate(result.hand_landmarks):
        print(f"Hand {i + 1}: {len(hand)} landmarks")

    # Draw detected landmarks
    connections = mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS

    for hand in result.hand_landmarks:
        for connection in connections:
            start = hand[connection.start]
            end = hand[connection.end]

            x1 = int(start.x * crop.shape[1])
            y1 = int(start.y * crop.shape[0])
            x2 = int(end.x * crop.shape[1])
            y2 = int(end.y * crop.shape[0])

            cv2.line(crop, (x1, y1), (x2, y2), (0, 255, 0), 2)

        for point in hand:
            x = int(point.x * crop.shape[1])
            y = int(point.y * crop.shape[0])
            cv2.circle(crop, (x, y), 4, (0, 0, 255), -1)

    cv2.imwrite("crop_detection_result.jpg", crop)

    print("Saved crop_detection_result.jpg")

print("\nTest completed!")
