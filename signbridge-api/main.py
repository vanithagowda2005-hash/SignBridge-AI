from pathlib import Path
from typing import Literal
import traceback


import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field


# ==========================================
# CHAT REQUEST MODEL
# ==========================================

class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    history: list[dict[str, str]] = Field(default_factory=list)



# ==========================================
# LOAD SIGNBRIDGE V6 MODEL
# ==========================================

MODEL_PATH = Path(
    r"D:\ISL-Recognition\signbridge-training\signbridge_v6_model.joblib"
)

print("Loading SignBridge AI V6 model...")

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"V6 model not found: {MODEL_PATH}")

model = joblib.load(MODEL_PATH)

if not hasattr(model, "feature_names_in_"):
    raise RuntimeError(
        "The loaded model does not contain feature_names_in_. "
        "Use the original SignBridge V6 model."
    )

FEATURE_NAMES = list(model.feature_names_in_)

print("V6 model loaded successfully.")
print("Expected features:", len(FEATURE_NAMES))
print("Classes:", list(model.classes_))


# ==========================================
# FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title="SignBridge AI API",
    description="Static Indian Sign Language alphabet recognition API",
    version="1.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==========================================
# REQUEST SCHEMAS
# ==========================================

class Point(BaseModel):
    x: float
    y: float
    z: float = 0.0


class Hand(BaseModel):
    landmarks: list[Point] = Field(min_length=21, max_length=21)
    handedness: Literal["Left", "Right"]


class PredictRequest(BaseModel):
    hands: list[Hand] = Field(min_length=1, max_length=2)


# ==========================================
# FEATURE ENGINEERING
# Keep these definitions consistent with V6 training.
# ==========================================

FINGERS = {
    "thumb": [1, 2, 3, 4],
    "index": [5, 6, 7, 8],
    "middle": [9, 10, 11, 12],
    "ring": [13, 14, 15, 16],
    "pinky": [17, 18, 19, 20],
}


def distance(a: np.ndarray, b: np.ndarray) -> float:
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        return np.nan
    return float(np.linalg.norm(a - b))


def angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    if not all(np.all(np.isfinite(point)) for point in (a, b, c)):
        return np.nan

    ba = a - b
    bc = c - b
    denominator = np.linalg.norm(ba) * np.linalg.norm(bc)

    if denominator < 1e-8:
        return np.nan

    cosine = np.dot(ba, bc) / denominator
    cosine = np.clip(cosine, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def prepare_features(request: PredictRequest) -> pd.DataFrame:
    if not request.hands:
        raise ValueError("No hands detected. Show one hand to the camera.")

    detected_hands = []

    for hand in request.hands:
        coords = np.asarray(
            [[point.x, point.y, point.z] for point in hand.landmarks],
            dtype=float,
        )

        if coords.shape != (21, 3) or not np.all(np.isfinite(coords)):
            raise ValueError("Invalid hand landmarks. Expected 21 valid points.")

        detected_hands.append({
            "coords": coords,
            "handedness": hand.handedness,
        })

    # Training convention: hand1 is leftmost and hand2 is rightmost.
    detected_hands.sort(key=lambda item: item["coords"][0, 0])

    # Initialize all model features as missing, then fill detected hands.
    features = {name: np.nan for name in FEATURE_NAMES}

    required_presence_features = [
        "hand1_present", "hand2_present",
        "hand1_is_left", "hand1_is_right",
        "hand2_is_left", "hand2_is_right",
    ]
    for name in required_presence_features:
        if name in features:
            features[name] = 0

    raw_wrists = {}
    hand_scales = {}

    for index, hand in enumerate(detected_hands):
        hand_name = f"hand{index + 1}"
        coords = hand["coords"]

        wrist = coords[0]
        scale = np.linalg.norm(coords[9, :2] - wrist[:2])

        if not np.isfinite(scale) or scale <= 1e-8:
            raise ValueError(f"Invalid palm scale for {hand_name}.")

        # V2 training normalization: wrist origin, palm scale from 0 to 9.
        normalized = (coords - wrist) / scale

        raw_wrists[hand_name] = wrist
        hand_scales[hand_name] = scale

        features[f"{hand_name}_present"] = 1

        # 21 landmarks x 3 axes = 63 values per hand.
        for landmark in range(21):
            for axis_index, axis_name in enumerate(("x", "y", "z")):
                feature_name = f"{hand_name}_{axis_name}{landmark}"
                if feature_name in features:
                    features[feature_name] = normalized[landmark, axis_index]

        # MediaPipe handedness indicators.
        left_name = f"{hand_name}_is_left"
        right_name = f"{hand_name}_is_right"
        if left_name in features:
            features[left_name] = int(hand["handedness"] == "Left")
        if right_name in features:
            features[right_name] = int(hand["handedness"] == "Right")

        points = {point_index: normalized[point_index] for point_index in range(21)}

        # Wrist-to-fingertip distances.
        for finger, indices in FINGERS.items():
            tip = indices[-1]
            feature_name = f"{hand_name}_{finger}_wrist_distance"
            if feature_name in features:
                features[feature_name] = distance(points[0], points[tip])

        # Finger segment distances.
        for finger, indices in FINGERS.items():
            for segment_index in range(len(indices) - 1):
                point_a = indices[segment_index]
                point_b = indices[segment_index + 1]
                feature_name = (
                    f"{hand_name}_{finger}_segment_{segment_index}"
                )
                if feature_name in features:
                    features[feature_name] = distance(
                        points[point_a], points[point_b]
                    )

        # Finger joint angles.
        for finger, indices in FINGERS.items():
            for joint_index in range(1, len(indices) - 1):
                point_a = indices[joint_index - 1]
                point_b = indices[joint_index]
                point_c = indices[joint_index + 1]
                feature_name = (
                    f"{hand_name}_{finger}_angle_{joint_index}"
                )
                if feature_name in features:
                    features[feature_name] = angle(
                        points[point_a], points[point_b], points[point_c]
                    )

        # Distances between every pair of fingertips.
        fingertips = {
            finger: indices[-1] for finger, indices in FINGERS.items()
        }
        finger_names = list(fingertips.keys())

        for i in range(len(finger_names)):
            for j in range(i + 1, len(finger_names)):
                finger_a = finger_names[i]
                finger_b = finger_names[j]
                feature_name = (
                    f"{hand_name}_{finger_a}_{finger_b}_tip_distance"
                )
                if feature_name in features:
                    features[feature_name] = distance(
                        points[fingertips[finger_a]],
                        points[fingertips[finger_b]],
                    )

    # Relative wrist position is used only when two hands are present.
    if len(detected_hands) == 2:
        average_scale = (
            hand_scales["hand1"] + hand_scales["hand2"]
        ) / 2.0
        wrist_difference = raw_wrists["hand2"] - raw_wrists["hand1"]

        for axis_index, axis_name in enumerate(("x", "y", "z")):
            feature_name = f"hands_relative_{axis_name}"
            if feature_name in features:
                features[feature_name] = (
                    wrist_difference[axis_index] / average_scale
                )

    # Preserve the exact feature order used to train V6.
    feature_frame = pd.DataFrame(
        [[features[name] for name in FEATURE_NAMES]],
        columns=FEATURE_NAMES,
    )

    return feature_frame


# ==========================================
# API ENDPOINTS
# ==========================================

@app.get("/")
def home():
    return {
        "message": "Welcome to SignBridge AI API",
        "status": "running",
        "model": "SignBridge V6",
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "model": "SignBridge V6",
        "features": len(FEATURE_NAMES),
        "classes": [str(label) for label in model.classes_],
    }


@app.post("/predict")
def predict(request: PredictRequest):
    try:
        features = prepare_features(request)

        print("\n===== LIVE FEATURE DEBUG =====")
        print("Hand 1 present:", features["hand1_present"].iloc[0])
        print("Hand 1 left:", features["hand1_is_left"].iloc[0])
        print("Hand 1 right:", features["hand1_is_right"].iloc[0])
        print("Feature count:", features.shape[1])

        prediction = model.predict(features)[0]
        probabilities = model.predict_proba(features)[0]

        confidence = float(np.max(probabilities))
        top_indices = np.argsort(probabilities)[-5:][::-1]

        top_predictions = [
            {
                "letter": str(model.classes_[i]),
                "confidence": round(float(probabilities[i]) * 100, 2),
            }
            for i in top_indices
        ]

        print("\n===== LIVE PREDICTION =====")
        print("Predicted:", prediction)
        print("Top 5:", top_predictions)

        # Send the top-five list to React as well as printing it in the terminal.
        return {
            "success": True,
            "predicted_letter": str(prediction),
            "confidence": round(confidence, 4),
            "top_predictions": top_predictions,
            "message": f"Recognized sign: {prediction}",
        }

    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error))

    except Exception as error:
        print("\n===== FULL PREDICTION ERROR =====")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(error))




# ==========================================
# SIGNBRIDGE AI - OFFLINE CHATBOT
# No API key or internet connection required
# ==========================================

def get_history_text(history: list[dict[str, str]]) -> list[tuple[str, str]]:
    """Safely read recent messages from common chat-history formats."""
    messages = []

    for item in history[-10:]:
        if not isinstance(item, dict):
            continue

        role = str(item.get("role") or item.get("sender") or "").lower()
        content = item.get("content") or item.get("message") or item.get("text") or ""

        if isinstance(content, str) and content.strip():
            messages.append((role, content.strip()))

    return messages


def detect_topic(text: str) -> str:
    """Identify a simple topic so follow-up questions have context."""
    if any(word in text for word in ["sign language", "indian sign", "isl", "deaf"]):
        return "isl"
    if any(word in text for word in ["camera", "recognition", "recognize", "recognise", "letter", "sign"]):
        return "recognition"
    if any(word in text for word in ["feature", "features", "what can you do", "help"]):
        return "features"
    if any(word in text for word in ["sad", "unhappy", "upset", "happy", "excited", "angry"]):
        return "feelings"
    if any(word in text for word in ["your name", "who are you", "what are you"]):
        return "identity"
    return ""


@app.post("/chat")
def chat(request: ChatRequest):
    message = request.message.strip()
    text = message.lower()
    history = get_history_text(request.history)

    previous_user_messages = [
        content for role, content in history
        if role in ("user", "human")
    ]
    previous_assistant_messages = [
        content for role, content in history
        if role in ("assistant", "bot")
    ]

    # Look for the most recent topic in the conversation.
    previous_topic = ""
    for previous_message in reversed(previous_user_messages):
        previous_topic = detect_topic(previous_message.lower())
        if previous_topic:
            break

    # Basic conversational responses.
    if any(phrase in text for phrase in [
        "good morning", "good afternoon", "good evening",
        "hello", "hi", "hey"
    ]):
        reply = (
            "Hello! Welcome back to SignBridge AI. "
            "You can chat with me or use the live camera to spell messages "
            "with static ISL alphabet signs."
        )

    elif any(phrase in text for phrase in [
        "thank you", "thanks", "thank u"
    ]):
        reply = (
            "You're very welcome! I'm glad I could help. "
            "What would you like to explore next?"
        )

    elif any(phrase in text for phrase in [
        "your name", "who are you", "what are you"
    ]):
        reply = (
            "I'm SignBridge AI, an offline communication assistant. "
            "I work alongside a machine-learning model that recognizes "
            "static Indian Sign Language alphabet hand signs."
        )

    elif any(phrase in text for phrase in [
        "how are you", "how r u"
    ]):
        reply = (
            "I'm doing well, thanks for asking! "
            "How are you doing today?"
        )

    elif any(phrase in text for phrase in [
        "what can you do", "features", "help", "how to use"
    ]):
        reply = (
            "SignBridge AI provides live static ISL alphabet recognition "
            "through your camera and an offline text chatbot. "
            "You can build a message using recognized letters, add spaces, "
            "and send it in the chat. This version does not require an API key."
        )

    elif any(phrase in text for phrase in [
        "sign language", "indian sign", "isl", "deaf community"
    ]):
        reply = (
            "Indian Sign Language (ISL) is used by the Deaf community in India. "
            "SignBridge AI currently recognizes static alphabet hand signs "
            "using its trained V6 model. Recognizing full dynamic signs and "
            "translating complete ISL grammar are future improvements."
        )

    elif any(phrase in text for phrase in [
        "camera", "recognition", "recognize", "recognise", "letters"
    ]):
        reply = (
            "The camera uses hand landmarks detected from the live video. "
            "Those landmarks are converted into features and sent to the "
            "SignBridge V6 model, which predicts an alphabet letter. "
            "Recognition quality can vary with hand position, lighting, "
            "camera angle and the similarity between signs."
        )

    elif any(word in text for word in ["sad", "unhappy", "upset", "lonely"]):
        reply = (
            "I'm sorry you're feeling this way. If you'd like, tell me "
            "a little more about what's happening. I'm here to listen."
        )

    elif any(word in text for word in ["happy", "excited", "wonderful"]):
        reply = (
            "That's lovely to hear! What happened today that made you feel "
            "this way?"
        )

    elif any(phrase in text for phrase in ["bye", "goodbye", "see you"]):
        reply = "Goodbye! It was nice chatting with you. Take care!"

    # Handle short follow-up messages using the recent conversation topic.
    elif any(phrase in text for phrase in [
        "tell me more", "explain more", "more about it",
        "why", "how so", "what about that", "continue"
    ]):
        if previous_topic == "isl":
            reply = (
                "ISL is a complete natural language used by Deaf people in "
                "India. Our current project focuses on recognizing static "
                "alphabet hand shapes; it does not yet translate full ISL "
                "sentences or grammar."
            )
        elif previous_topic == "recognition":
            reply = (
                "The recognition pipeline detects 21 hand landmarks, "
                "prepares the model features, and uses the V6 classifier "
                "to predict a letter. For better results, keep your hand "
                "clearly visible and hold the sign steadily."
            )
        elif previous_topic == "features":
            reply = (
                "The main features are live alphabet recognition, message "
                "building with spaces, sending recognized text, and an "
                "offline chatbot. The chatbot uses predefined logic rather "
                "than an online generative AI service."
            )
        elif previous_topic == "feelings":
            reply = (
                "You can share as much or as little as you feel comfortable "
                "sharing. What would help you most right now?"
            )
        elif previous_topic == "identity":
            reply = (
                "I'm SignBridge AI. I provide basic offline conversational "
                "responses and work with the ISL alphabet recognition system."
            )
        elif previous_user_messages:
            reply = (
                "I can use the recent messages in this chat for simple "
                "follow-ups, but my offline responses are limited. "
                "Could you tell me which part you'd like me to explain?"
            )
        else:
            reply = (
                "Sure! What would you like me to explain in more detail?"
            )

    elif text.endswith("?"):
        if previous_topic == "isl":
            reply = (
                "Are you asking about Indian Sign Language? I can explain "
                "its use and how this project recognizes static alphabet signs. "
                "This offline chatbot has a limited built-in knowledge base."
            )
        elif previous_topic == "recognition":
            reply = (
                "Are you asking about the live letter recognition? It uses "
                "hand landmarks and the trained V6 model. Results may vary "
                "depending on the sign and camera conditions."
            )
        else:
            reply = (
                "That's a good question. I'm currently running fully offline, "
                "so I can answer common questions using built-in responses "
                "and simple conversation context. I may not know the answer "
                "to questions outside that knowledge."
            )

    else:
        last_assistant_reply = (
            previous_assistant_messages[-1]
            if previous_assistant_messages else ""
        )
        if previous_user_messages:
            reply = (
                "I received your message: '" + message + "'. "
                "I can refer to recent messages for simple follow-ups, "
                "but my offline chatbot has a limited set of responses. "
                "Could you rephrase that or ask about ISL, sign recognition, "
                "or the features of SignBridge AI?"
            )
        else:
            reply = (
                "I received your message: '" + message + "'. "
                "I'm SignBridge AI's offline assistant. I can help with "
                "common greetings, basic conversations, ISL information, "
                "and questions about the project. I don't have the full "
                "capabilities of a generative AI model while offline."
            )

    return {
        "success": True,
        "reply": reply,
        "mode": "offline",
        "context_used": bool(history)
    }
