
import { useEffect, useRef, useState } from "react";

import {
  FilesetResolver,
  HandLandmarker,
  FaceLandmarker,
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
  const [messages, setMessages] = useState([]);
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [cameraOpen, setCameraOpen] = useState(false);
  const [cameraStream, setCameraStream] = useState(null);
  const [cameraError, setCameraError] = useState("");

  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const latestLandmarksRef = useRef([]);
const [detectedHands, setDetectedHands] = useState(0);
const [faceDetected, setFaceDetected] = useState(false);
const [facialSignal, setFacialSignal] = useState("Waiting for face...");
const [modelStatus, setModelStatus] = useState("Loading MediaPipe...");
const [prediction, setPrediction] = useState(null);
const [topPredictions, setTopPredictions] = useState([]);
const [predictionError, setPredictionError] = useState("");
const [isPredicting, setIsPredicting] = useState(false);
const [liveSentence, setLiveSentence] = useState("");
const [autoStatus, setAutoStatus] = useState("Waiting for signs...");
const recognizeSignRef = useRef(null);
const sendMessageRef = useRef(null);
const predictionBusyRef = useRef(false);
const candidateLetterRef = useRef("");
const candidateCountRef = useRef(0);
const acceptedLetterRef = useRef("");
const lastHandSeenAtRef = useRef(0);
const gapInsertedRef = useRef(false);
const liveSentenceRef = useRef("");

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
  let faceLandmarker;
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
      try {
        faceLandmarker = await FaceLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath:
              "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
            delegate: "CPU",
          },
          runningMode: "VIDEO",
          numFaces: 1,
          outputFaceBlendshapes: true,
        });
        setModelStatus("Hand and face detection models ready");
      } catch (faceError) {
        console.warn("Face model unavailable; hand recognition will continue:", faceError);
        setFacialSignal("Face model unavailable");
        setModelStatus("Hand detection ready; face model unavailable");
      }

      if (stopped) {
        handLandmarker.close();
        if (faceLandmarker) faceLandmarker.close();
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

          // Facial blendshapes provide facial-movement signals, not definitive emotions.
          if (faceLandmarker) {
            const faceResults = faceLandmarker.detectForVideo(video, performance.now());
            const blendshapes = faceResults.faceBlendshapes?.[0]?.categories || [];
            setFaceDetected(blendshapes.length > 0);

            if (blendshapes.length > 0) {
              const scores = Object.fromEntries(
                blendshapes.map((item) => [item.categoryName, item.score])
              );
              const smile =
                ((scores.mouthSmileLeft || 0) + (scores.mouthSmileRight || 0)) / 2;
              const jawOpen = scores.jawOpen || 0;
              const browUp = scores.browInnerUp || 0;
              const browDown =
                ((scores.browDownLeft || 0) + (scores.browDownRight || 0)) / 2;

              let signal = "Neutral / no strong facial signal";
              if (smile > 0.55) signal = "Smile-like facial movement";
              else if (jawOpen > 0.55) signal = "Mouth open";
              else if (browUp > 0.5) signal = "Raised eyebrows";
              else if (browDown > 0.5) signal = "Lowered eyebrows";
              setFacialSignal(signal);
            } else {
              setFacialSignal("Face not detected");
            }
          }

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
    if (faceLandmarker) {
      faceLandmarker.close();
    }

    setDetectedHands(0);
    setFaceDetected(false);
    setFacialSignal("Waiting for face...");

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

  
const sendMessage = async (textOverride) => {
  const userMessage = (typeof textOverride === "string" ? textOverride : message).trim();
  if (!userMessage) return;

  setMessages((previous) => [
    ...previous,
    { text: userMessage, sender: "user" },
  ]);
  setMessage("");

  try {
    const history = messages.map((item) => ({
      role: item.sender === "user" ? "user" : "assistant",
      content: item.text,
    }));

    const response = await fetch("http://127.0.0.1:8000/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: userMessage, history }),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.detail || "Chatbot request failed.");
    if (!result.success) throw new Error(result.message || "Could not generate a reply.");

    setMessages((previous) => [
      ...previous,
      { text: result.reply, sender: "assistant" },
    ]);
  } catch (error) {
    console.error("CHATBOT ERROR:", error);
    setMessages((previous) => [
      ...previous,
      { text: "Sorry, I couldn't connect to the chatbot. Please try again.", sender: "assistant" },
    ]);
  }
};
sendMessageRef.current = sendMessage;

const recognizeSign = async () => {
  const hands = latestLandmarksRef.current;
  if (hands.length === 0 || predictionBusyRef.current) return;

  const invalidHand = hands.find((item) => !["Left", "Right"].includes(item.hand));
  if (invalidHand) return;

  predictionBusyRef.current = true;
  setIsPredicting(true);
  setPredictionError("");

  try {
    const response = await fetch("http://127.0.0.1:8000/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        hands: hands.map((item) => ({ landmarks: item.landmarks, handedness: item.hand })),
      }),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(typeof result.detail === "string" ? result.detail : JSON.stringify(result.detail || result));
    if (!result.success) throw new Error(result.message || "Prediction failed.");

    const letter = String(result.predicted_letter || "").toUpperCase();
    const confidence = Number(result.confidence || 0);
    setPrediction({ letter, confidence });
    setTopPredictions(Array.isArray(result.top_predictions) ? result.top_predictions : []);

    // Require a more stable prediction before accepting a letter.
    // This reduces accidental letters; it cannot guarantee perfect recognition.
    if (letter.length === 1 && confidence >= 0.25) {
      if (candidateLetterRef.current === letter) {
        candidateCountRef.current += 1;
      } else {
        candidateLetterRef.current = letter;
        candidateCountRef.current = 1;
      }

      // Accept a held sign once. To spell the same letter twice, briefly remove
      // your hand from the camera between the two signs.
      if (candidateCountRef.current >= 3 && acceptedLetterRef.current !== letter) {
        liveSentenceRef.current += letter;
        setLiveSentence(liveSentenceRef.current);
        acceptedLetterRef.current = letter;
        setAutoStatus(`Added ${letter} • keep signing`);
      }
    }
  } catch (error) {
    console.error("SignBridge prediction error:", error);
    setPredictionError(error.message || "Could not connect to prediction API.");
  } finally {
    predictionBusyRef.current = false;
    setIsPredicting(false);
  }
};
recognizeSignRef.current = recognizeSign;

// Automatically recognize signs while the camera is running. A pause with no
// hand visible ends the message and sends the accumulated letters to Gemini.
useEffect(() => {
  if (!cameraOpen || !cameraStream) return;

  setAutoStatus("Live recognition active — show ISL letters");
  const timer = setInterval(() => {
    const now = Date.now();
    const hands = latestLandmarksRef.current;

    if (hands.length > 0) {
      lastHandSeenAtRef.current = now;
      gapInsertedRef.current = false;
      if (recognizeSignRef.current) recognizeSignRef.current();
      return;
    }

    if (!lastHandSeenAtRef.current) return;
    const pauseDuration = now - lastHandSeenAtRef.current;

    // A short hand-off gap allows the same letter to be signed again.
    if (pauseDuration >= 500) {
      acceptedLetterRef.current = "";
      candidateLetterRef.current = "";
      candidateCountRef.current = 0;
    }

    // Do not guess word boundaries from pauses: a pause may occur between letters.
    // The user can insert a space explicitly with the Add space control.
  }, 850);

  return () => clearInterval(timer);
}, [cameraOpen, cameraStream]);


  const startNewChat = () => {
    setMessages([]);
    setMessage("");
    liveSentenceRef.current = "";
    setLiveSentence("");
    acceptedLetterRef.current = "";
    candidateLetterRef.current = "";
    candidateCountRef.current = 0;
    setAutoStatus("Waiting for signs...");
  };

  const addWordSpace = () => {
    if (!liveSentenceRef.current.trim()) return;
    if (!liveSentenceRef.current.endsWith(" ")) {
      liveSentenceRef.current += " ";
      setLiveSentence(liveSentenceRef.current);
      setAutoStatus("Word space added");
    }
    acceptedLetterRef.current = "";
    candidateLetterRef.current = "";
    candidateCountRef.current = 0;
  };

  const sendLiveSentence = () => {
    const completedMessage = liveSentenceRef.current.trim();
    if (!completedMessage) return;
    liveSentenceRef.current = "";
    setLiveSentence("");
    acceptedLetterRef.current = "";
    candidateLetterRef.current = "";
    candidateCountRef.current = 0;
    lastHandSeenAtRef.current = 0;
    setAutoStatus("Sentence sent to SignBridge AI");
    if (sendMessageRef.current) sendMessageRef.current(completedMessage);
  };

  const clearLiveSentence = () => {
    liveSentenceRef.current = "";
    setLiveSentence("");
    acceptedLetterRef.current = "";
    candidateLetterRef.current = "";
    candidateCountRef.current = 0;
    setAutoStatus("Sentence cleared");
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
          {messages.length === 0 ? (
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
                    <strong>
                      {item.sender === "user" ? "You" : "SignBridge AI"}
                    </strong>
                    <p style={{ whiteSpace: "pre-wrap" }}>{item.text}</p>
                  </div>
                </div>
              ))}
            </div>
          )}
        </section>

        {cameraOpen && (
          <section
            className="camera-floating-window"
            style={{
              position: "fixed",
              right: "24px",
              bottom: "92px",
              left: "auto",
              top: "auto",
              width: "min(330px, calc(100vw - 32px))",
              maxHeight: "calc(100vh - 120px)",
              overflowY: "auto",
              zIndex: 1000,
            }}
          >
            <div className="camera-floating-header">
              <div>
                <strong>Live ISL Camera</strong>
                <p className="eyebrow">SIGNBRIDGE VISION</p>
              </div>
              <button
                className="icon-button"
                onClick={closeCamera}
                title="Close camera"
              >
                <X size={18} />
              </button>
            </div>

            <div className="camera-floating-video">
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
                  <div className="camera-live-indicator">
                    <span></span>
                    LIVE
                  </div>
                </>
              ) : (
                <div className="camera-floating-placeholder">
                  <Camera size={28} />
                  <p>Camera is not running</p>
                  <button onClick={startCamera}>
                    Start Camera
                  </button>
                </div>
              )}
            </div>

            <div className="camera-floating-status">
              <span className={cameraStream ? "status-dot live-dot" : "status-dot"} />
              {cameraStream
                ? `${detectedHands} hand(s) detected`
                : "Waiting for camera"}
            </div>
            <div className="camera-floating-status">
              <span className={faceDetected ? "status-dot live-dot" : "status-dot"} />
              {facialSignal}
            </div>

            <div className="camera-floating-message">
              <strong>Live message</strong>
              <p>{liveSentence || "Show ISL signs to start..."}</p>
              <small>
                {isPredicting ? "Recognizing sign..." : autoStatus}
                {" • "}Use Add space between words and Send sentence when finished.
              </small>
            </div>

            {prediction && (
              <div className="camera-floating-prediction">
                <strong>Latest: {prediction.letter}</strong>
                <span>{Math.round(prediction.confidence * 100)}%</span>
              </div>
            )}

            {cameraError && (
              <p className="camera-error">{cameraError}</p>
            )}
            {predictionError && (
              <p className="camera-error">{predictionError}</p>
            )}

            <div className="camera-floating-actions">
              <button
                onClick={cameraStream ? stopCamera : startCamera}
              >
                {cameraStream ? "Stop camera" : "Start camera"}
              </button>
              <button onClick={addWordSpace} disabled={!liveSentence.trim()}>
                Add space
              </button>
              <button onClick={clearLiveSentence} disabled={!liveSentence.trim()}>
                Clear
              </button>
              <button onClick={sendLiveSentence} disabled={!liveSentence.trim()}>
                Send
              </button>
            </div>
          </section>
        )}

        <footer className="composer-section">
          <div className="composer">
            <button className="composer-icon" title="Attachment">
              <Paperclip size={19} />
            </button>

            <button
              className={`composer-icon ${cameraOpen ? "camera-active" : ""}`}
              title="Open live ISL camera"
              onClick={openCameraWorkspace}
            >
              <Camera size={19} />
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
            SignBridge AI recognizes static ISL alphabet signs, detects facial movement signals,
            and uses an AI chatbot to help compose messages and replies. Full dynamic ISL
            sentence translation is not currently supported.
          </p>
        </footer>

        
      </main>
    </div>
  );
}

export default App;

