
import { useEffect, useRef, useState } from "react";

import {
  FilesetResolver,
  HandLandmarker,
} from "@mediapipe/tasks-vision";
import {
  Menu,
  Plus,
  MessageSquare,
  Languages,
  Hand,
  Settings,
  Camera,
  Mic,
  Paperclip,
  Send,
  Sparkles,
  PanelLeftClose,
  Video,
  X,
  Square,
} from "lucide-react";
import "./App.css";

function App() {
  const [message, setMessage] = useState("");
  const [selectedLetter, setSelectedLetter] = useState("A");
const [collectedSamples, setCollectedSamples] = useState(() => {
  const savedSamples = localStorage.getItem("signbridge_samples");

  return savedSamples ? JSON.parse(savedSamples) : [];
});
useEffect(() => {
  localStorage.setItem(
    "signbridge_samples",
    JSON.stringify(collectedSamples)
  );
}, [collectedSamples]);
  const [messages, setMessages] = useState([]);
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [cameraOpen, setCameraOpen] = useState(false);
  const [cameraStream, setCameraStream] = useState(null);
  const [cameraError, setCameraError] = useState("");

  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const latestLandmarksRef = useRef([]);
const [detectedHands, setDetectedHands] = useState(0);
const [modelStatus, setModelStatus] = useState("Loading MediaPipe...");
const [prediction, setPrediction] = useState(null);
const [topPredictions, setTopPredictions] = useState([]);
const [predictionError, setPredictionError] = useState("");
const [isPredicting, setIsPredicting] = useState(false);

  // Connect the camera stream to the video element
  useEffect(() => {
    if (videoRef.current && cameraStream) {
      videoRef.current.srcObject = cameraStream;
    }
  }, [cameraStream, cameraOpen]);

  // Stop camera when the component is removed
  // Stop camera when the component is removed
useEffect(() => {
  
  return () => {
    if (cameraStream) {
      cameraStream.getTracks().forEach((track) => track.stop());
    }
  };
}, [cameraStream]);

// MEDIAPIPE HAND LANDMARK DETECTION
useEffect(() => {
  if (!cameraStream || !cameraOpen) return;

  let handLandmarker;
  let animationId;
  let stopped = false;
  let lastVideoTime = -1;
  let lastLogTime = 0;

  const connections = [
    [0, 1], [1, 2], [2, 3], [3, 4],
    [0, 5], [5, 6], [6, 7], [7, 8],
    [5, 9], [9, 10], [10, 11], [11, 12],
    [9, 13], [13, 14], [14, 15], [15, 16],
    [13, 17], [17, 18], [18, 19], [19, 20],
    [0, 17],
  ];

  const initializeDetection = async () => {
    try {
      const vision = await FilesetResolver.forVisionTasks(
        "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
      );

      if (stopped) return;

      handLandmarker = await HandLandmarker.createFromOptions(vision, {
        
        baseOptions: {
          modelAssetPath:
            "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
          delegate: "CPU",
        },
        runningMode: "VIDEO",
        numHands: 2,
        minHandDetectionConfidence: 0.5,
        minHandPresenceConfidence: 0.5,
        minTrackingConfidence: 0.5,
      });
      setModelStatus("Hand detection model ready");

      if (stopped) {
        handLandmarker.close();
        return;
      }

      const detectFrame = () => {
        if (stopped) return;

        const video = videoRef.current;
        const canvas = canvasRef.current;

        if (
          !video ||
          !canvas ||
          video.readyState < 2 ||
          !handLandmarker
        ) {
          animationId = requestAnimationFrame(detectFrame);
          return;
        }

        const width = video.videoWidth;
        const height = video.videoHeight;

        if (!width || !height) {
          animationId = requestAnimationFrame(detectFrame);
          return;
        }

        canvas.width = width;
        canvas.height = height;

        const ctx = canvas.getContext("2d");

        // Clear previous frame's drawings
        ctx.clearRect(0, 0, width, height);

        if (video.currentTime !== lastVideoTime) {
          lastVideoTime = video.currentTime;

          const results = handLandmarker.detectForVideo(
            video,
            performance.now()
          );

          const hands = results.landmarks || [];
          const handedness = results.handedness || [];

latestLandmarksRef.current = hands.map((landmarks, index) => ({
  hand: handedness[index]?.[0]?.categoryName || "Unknown",

  landmarks: landmarks.map((point) => ({
    x: point.x,
    y: point.y,
    z: point.z,
  })),
}));
if (performance.now() - lastLogTime > 1000) {
  console.log("SIGNBRIDGE LANDMARK DATA:", latestLandmarksRef.current);
  lastLogTime = performance.now();
}
          setDetectedHands((previous) =>
            previous === hands.length ? previous : hands.length
          );

          // Draw each detected hand
          for (const landmarks of hands) {
            // Draw connections between landmarks
            ctx.lineWidth = Math.max(2, width / 500);
            ctx.strokeStyle = "#A78BFA";

            for (const [start, end] of connections) {
              const pointA = landmarks[start];
              const pointB = landmarks[end];

              ctx.beginPath();
              ctx.moveTo(
                pointA.x * width,
                pointA.y * height
              );
              ctx.lineTo(
                pointB.x * width,
                pointB.y * height
              );
              ctx.stroke();
            }

            // Draw all 21 landmark points
            for (const point of landmarks) {
              ctx.beginPath();
              ctx.arc(
                point.x * width,
                point.y * height,
                Math.max(3, width / 180),
                0,
                Math.PI * 2
              );
              ctx.fillStyle = "#22D3EE";
              ctx.fill();
            }
          }
        }

        animationId = requestAnimationFrame(detectFrame);
      };

      detectFrame();
    } catch (error) {
      setModelStatus("Model failed to load");
      console.error("MediaPipe initialization error:", error);
      setCameraError(
        "Could not load the hand detection model. Check your internet connection and try again."
      );
    }
  };

  initializeDetection();

  return () => {
    stopped = true;
    cancelAnimationFrame(animationId);

    if (handLandmarker) {
      handLandmarker.close();
    }

    setDetectedHands(0);

    const canvas = canvasRef.current;
    if (canvas) {
      const ctx = canvas.getContext("2d");
      ctx.clearRect(0, 0, canvas.width, canvas.height);
    }
  };
}, [cameraStream, cameraOpen]);


  // Request permission and start webcam
  const startCamera = async () => {
    setCameraError("");

    if (!navigator.mediaDevices?.getUserMedia) {
      setCameraError("Camera access is not supported. Try using Chrome or Edge.");
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: "user",
          width: { ideal: 1280 },
          height: { ideal: 720 },
        },
        audio: false,
      });

      setCameraStream(stream);
    } catch (error) {
      console.error("Camera error:", error);

      if (error.name === "NotAllowedError") {
        setCameraError("Camera permission was denied. Allow camera access in your browser settings.");
      } else if (error.name === "NotFoundError") {
        setCameraError("No webcam was detected on this device.");
      } else {
        setCameraError("Unable to access the camera. Please check your device and try again.");
      }
    }
  };

  const stopCamera = () => {
    if (cameraStream) {
      cameraStream.getTracks().forEach((track) => track.stop());
    }

    setCameraStream(null);
  };

  const closeCamera = () => {
    stopCamera();
    setCameraOpen(false);
    setCameraError("");
  };

  const openCameraWorkspace = () => {
    setCameraOpen(true);
    setCameraError("");
  };

  
const sendMessage = async () => {
  const userMessage = message.trim();

  if (!userMessage) return;

  // Display the user's message immediately
  setMessages((previous) => [
    ...previous,
    { text: userMessage, sender: "user" },
  ]);

  setMessage("");

  try {
    // Convert existing chat messages into API history
    const history = messages.map((item) => ({
      role: item.sender === "user" ? "user" : "assistant",
      content: item.text,
    }));

    const response = await fetch("http://127.0.0.1:8000/chat", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        message: userMessage,
        history: history,
      }),
    });

    const result = await response.json();

    if (!response.ok) {
      throw new Error(result.detail || "Chatbot request failed.");
    }

    if (!result.success) {
      throw new Error(result.message || "Could not generate a reply.");
    }

    // Display Gemini's response
    setMessages((previous) => [
      ...previous,
      { text: result.reply, sender: "assistant" },
    ]);

  } catch (error) {
    console.error("CHATBOT ERROR:", error);

    setMessages((previous) => [
      ...previous,
      {
        text: "Sorry, I couldn't connect to the chatbot. Please try again.",
        sender: "assistant",
      },
    ]);
  }
};

const recognizeSign = async () => {
  const hands = latestLandmarksRef.current;

  if (hands.length === 0) {
    setPredictionError("No hands detected. Show your hand to the camera.");
    return;
  }

  const invalidHand = hands.find(
    (item) => !["Left", "Right"].includes(item.hand)
  );

  if (invalidHand) {
    setPredictionError("Handedness is unknown. Please reposition your hand.");
    return;
  }

  setIsPredicting(true);
  setPredictionError("");
  setPrediction(null);
  setTopPredictions([]);

  try {
    const response = await fetch("http://127.0.0.1:8000/predict", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        hands: hands.map((item) => ({
          landmarks: item.landmarks,
          handedness: item.hand,
        })),
      }),
    });

    const result = await response.json();

    if (!response.ok) {
      throw new Error(
        typeof result.detail === "string"
          ? result.detail
          : JSON.stringify(result.detail || result)
      );
    }

    if (!result.success) {
      throw new Error(result.message || "Prediction failed.");
    }

    setPrediction({
      letter: result.predicted_letter,
      confidence: result.confidence,
    });
    setTopPredictions(
      Array.isArray(result.top_predictions) ? result.top_predictions : []
    );

  } catch (error) {
    console.error("SignBridge prediction error:", error);
    setPredictionError(error.message || "Could not connect to prediction API.");
  } finally {
    setIsPredicting(false);
  }
};


  const startNewChat = () => {
    setMessages([]);
    setMessage("");
  };


// CAPTURE ISL SIGN SAMPLE
const captureSignSample = () => {
  const hands = latestLandmarksRef.current;

  if (hands.length === 0) {
    alert("No hands detected! Show your hand to the camera.");
    return;
  }

  const newSample = {
    label: selectedLetter,
    capturedAt: new Date().toISOString(),
    hands: hands,
  };

  setCollectedSamples((previous) => [...previous, newSample]);

  alert(`Successfully captured sign ${selectedLetter}!`);
};


  return (
    <div className="app">
      <aside className={`sidebar ${sidebarOpen ? "" : "closed"}`}>
        <div className="sidebar-top">
          <div className="brand">
            <div className="brand-icon">
              <Hand size={23} />
            </div>
            <span>SignBridge <b>AI</b></span>
          </div>

          <button className="icon-button" onClick={() => setSidebarOpen(false)}>
            <PanelLeftClose size={19} />
          </button>
        </div>

        <button className="new-chat" onClick={startNewChat}>
          <Plus size={18} />
          New conversation
        </button>

        <div className="sidebar-label">WORKSPACE</div>

        <button className="nav-item active">
          <MessageSquare size={18} />
          AI Assistant
        </button>

        <button className="nav-item" onClick={openCameraWorkspace}>
          <Languages size={18} />
          Live Translation
        </button>

        <button className="nav-item" onClick={openCameraWorkspace}>
          <Video size={18} />
          Sign Conversations
        </button>

        <button className="nav-item">
          <Hand size={18} />
          ISL Learning
        </button>

        <div className="sidebar-bottom">
          <button className="nav-item">
            <Settings size={18} />
            Settings
          </button>

          <div className="profile">
            <div className="avatar">S</div>
            <div>
              <strong>SignBridge User</strong>
              <small>Personal workspace</small>
            </div>
          </div>
        </div>
      </aside>

      <main className="main">
        <header className="topbar">
          {!sidebarOpen && (
            <button className="icon-button" onClick={() => setSidebarOpen(true)}>
              <Menu size={20} />
            </button>
          )}

          <span>SignBridge AI</span>

          <div className="status">
            <span className="status-dot"></span>
            Prototype
          </div>
        </header>

        <section className="chat-area">
          {cameraOpen ? (
            <div className="camera-workspace">
              <div className="camera-heading">
                <div>
                  <p className="eyebrow">SIGNBRIDGE VISION</p>
                  <h2>Live Sign Recognition</h2>
                  <p className="camera-description">
                    Position yourself in front of the camera to prepare for ISL recognition.
                  </p>
                </div>

                <button className="icon-button" onClick={closeCamera} title="Close camera workspace">
                  <X size={21} />
                </button>
              </div>

              <div className="camera-frame">

{cameraStream ? (
  <>
    <video
      ref={videoRef}
      className="camera-video"
      autoPlay
      playsInline
      muted
      style={{ transform: "scaleX(-1)" }}
    />

    <canvas
      ref={canvasRef}
      className="landmark-canvas"
    />
  </>
) : (
  
                  <div className="camera-placeholder">
                    <div className="camera-placeholder-icon">
                      <Camera size={38} />
                    </div>
                    <h3>Camera is not running</h3>
                    <p>Start your webcam to begin a live session.</p>

                    <button className="camera-start-button" onClick={startCamera}>
                      <Camera size={18} />
                      Start Camera
                    </button>

                    {cameraError && (
                      <p className="camera-error">{cameraError}</p>
                    )}
                  </div>
                )}

                {cameraStream && (
                  <div className="camera-live-indicator">
                    <span></span>
                    LIVE
                  </div>
                )}
              </div>

              <div className="camera-controls">
                <div className="recognition-status">
                  <span className={cameraStream ? "status-dot live-dot" : "status-dot"}></span>
                  {cameraStream
  ? `Camera connected • ${detectedHands} hand(s) detected`
  : "Waiting for camera"}
                </div>

                {cameraStream && (
                  <button className="camera-stop-button" onClick={stopCamera}>
                    <Square size={15} />
                    Stop Camera
                  </button>
                )}
              </div>

              <div className="recognition-panel">
  <div>
    <Sparkles size={19} />
    <strong>MediaPipe Vision Engine</strong>
  </div>

  <p>Model status: {modelStatus}</p>

  <p>
    Hands detected: {detectedHands}
  </p>

<div className="sample-controls">
  <label htmlFor="letter-select">
    Select ISL Alphabet
  </label>

  <select
    id="letter-select"
    value={selectedLetter}
    onChange={(event) => setSelectedLetter(event.target.value)}
  >
    {Array.from({ length: 26 }, (_, i) =>
      String.fromCharCode(65 + i)
    ).map((letter) => (
      <option key={letter} value={letter}>
        {letter}
      </option>
    ))}
  </select>

  
<button type="button" onClick={captureSignSample}>
  Capture Sign {selectedLetter}
</button>

<button
  type="button"
  onClick={recognizeSign}
  disabled={isPredicting}
>
  {isPredicting ? "Recognizing..." : "Recognize Sign"}
</button>

{prediction && (
  <div className="prediction-result">
    <h3>Recognized Letter: {prediction.letter}</h3>
    <p>
      Model Confidence: {Math.round(prediction.confidence * 100)}%
    </p>

    {topPredictions.length > 0 && (
      <div className="top-predictions">
        <strong>Other possible matches</strong>
        {topPredictions.map((item) => (
          <div className="top-prediction-row" key={item.letter}>
            <span>{item.letter}</span>
            <span>{Number(item.confidence).toFixed(2)}%</span>
          </div>
        ))}
      </div>
    )}
  </div>
)}

{predictionError && (
  <p className="camera-error">{predictionError}</p>
)}

  <p>
    Total samples collected: {collectedSamples.length}
  </p>

  <p>
    Samples for {selectedLetter}:{" "}
    {collectedSamples.filter(
      (sample) => sample.label === selectedLetter
    ).length}
  </p>
</div>


  {cameraError && (
    <p className="camera-error">{cameraError}</p>
  )}
</div>
            </div>
          ) : messages.length === 0 ? (
            <div className="welcome">
              <div className="welcome-icon">
                <Hand size={34} />
              </div>

              <p className="eyebrow">COMMUNICATION WITHOUT BARRIERS</p>
              <h1>Every sign has a voice.</h1>
              <p className="welcome-description">
                Welcome to SignBridge AI. Communicate, translate and
                connect through Indian Sign Language.
              </p>

              <div className="feature-grid">
                <div className="feature-card" onClick={openCameraWorkspace}>
                  <div className="feature-icon purple">
                    <Camera size={21} />
                  </div>
                  <h3>Live Sign Translation</h3>
                  <p>Use your camera to begin an ISL translation session.</p>
                </div>

                <div className="feature-card">
                  <div className="feature-icon blue">
                    <Sparkles size={21} />
                  </div>
                  <h3>AI Assistant</h3>
                  <p>Chat naturally and get help from your AI assistant.</p>
                </div>

                <div className="feature-card">
                  <div className="feature-icon green">
                    <Hand size={21} />
                  </div>
                  <h3>Learn ISL</h3>
                  <p>Explore signs and improve your sign language skills.</p>
                </div>
              </div>
            </div>
          ) : (
            <div className="messages">
              {messages.map((item, index) => (
                <div className="message-row" key={index}>
                  <div className="message-avatar">
                    {item.sender === "user" ? "U" : "S"}
                  </div>
                  <div className="message-content">
                    <strong>You</strong>
                    <p>{item.text}</p>
                  </div>
                </div>
              ))}
            </div>
          )}
        </section>

        {!cameraOpen && (
          <footer className="composer-section">
            <div className="composer">
              <button className="composer-icon" title="Attachment">
                <Paperclip size={19} />
              </button>

              <input
                value={message}
                onChange={(event) => setMessage(event.target.value)}
                onKeyDown={(event) => {
                  if (event.key === "Enter") sendMessage();
                }}
                placeholder="Message SignBridge AI..."
              />

              <button className="composer-icon" title="Microphone">
                <Mic size={19} />
              </button>

              <button className="send-button" onClick={sendMessage}>
                <Send size={18} />
              </button>
            </div>

            <p className="disclaimer">
              SignBridge AI is a prototype for static ISL alphabet recognition.
              Full sign-language translation and AI conversation features are
              planned for future development.
            </p>
          </footer>
        )}
      </main>
    </div>
  );
}

export default App;
