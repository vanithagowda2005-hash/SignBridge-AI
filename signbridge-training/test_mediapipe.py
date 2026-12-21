
import cv2
import mediapipe as mp

IMAGE_PATH = r"D:\ISL-Recognition\ISL-Dataset\Static gestures of Indian Sign Language (ISL) for English Alphabet, Hindi Vowels and Numerals\ISL Images\1. Kids ISL images\Kids ISL images in Full Sleeves\English Alphabet\K\K (1).jpg"
# Load image
image = cv2.imread(IMAGE_PATH)

if image is None:
    print("ERROR: Could not load image.")
    raise SystemExit

rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# MediaPipe setup
options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path="hand_landmarker.task"
    ),
    running_mode=mp.tasks.vision.RunningMode.IMAGE,
    num_hands=2
)

with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_image
    )

    result = landmarker.detect(mp_image)

    print("\nISL IMAGE TEST")
    print("----------------------")
    print("Image loaded successfully!")
    print("Hands detected:", len(result.hand_landmarks))

    # Draw landmarks
    connections = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (5, 9), (9, 10), (10, 11), (11, 12),
        (9, 13), (13, 14), (14, 15), (15, 16),
        (13, 17), (17, 18), (18, 19), (19, 20),
        (0, 17)
    ]

    annotated_image = image.copy()

    for i, hand in enumerate(result.hand_landmarks):
        print(f"Hand {i + 1}: {len(hand)} landmarks detected")

        points = []

        for landmark in hand:
            x = int(landmark.x * image.shape[1])
            y = int(landmark.y * image.shape[0])
            points.append((x, y))

        for start, end in connections:
            cv2.line(
                annotated_image,
                points[start],
                points[end],
                (0, 255, 0),
                2
            )

        for point in points:
            cv2.circle(
                annotated_image,
                point,
                5,
                (0, 0, 255),
                -1
            )

    cv2.imwrite("hand_detection_result.jpg", annotated_image)
    for i, handedness_list in enumerate(result.handedness):
        label = handedness_list[0].category_name
        score = handedness_list[0].score
        wrist_x = result.hand_landmarks[i][0].x

        print(
            f"Hand {i+1}: {label}, "
            f"Confidence: {score:.3f}, "
            f"Wrist X: {wrist_x:.3f}"
        )
    print("Annotated image saved successfully!")

print("\nTest completed!")
