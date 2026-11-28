
import cv2
import numpy as np
from pathlib import Path
from collections import deque


class EmotionDetector:

    EMOTIONS = [
        "Neutral",
        "Happy",
        "Surprise",
        "Sad",
        "Angry",
        "Disgust",
        "Fear",
        "Contempt"
    ]

    COLORS = {
        "Neutral": (180, 180, 180),
        "Happy": (0, 200, 0),
        "Surprise": (0, 200, 255),
        "Sad": (255, 120, 0),
        "Angry": (0, 0, 255),
        "Disgust": (150, 0, 150),
        "Fear": (255, 0, 180),
        "Contempt": (0, 140, 255),
        "Uncertain": (120, 120, 120)
    }

    def __init__(self, model_path="models/emotion-ferplus-8.onnx"):

        model_path = Path(model_path)

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {model_path}. "
                "Run: python download_model.py"
            )

        self.net = cv2.dnn.readNetFromONNX(str(model_path))

        cascade_path = (
            cv2.data.haarcascades
            + "haarcascade_frontalface_default.xml"
        )

        self.face_detector = cv2.CascadeClassifier(cascade_path)

        if self.face_detector.empty():
            raise RuntimeError(
                "Could not load OpenCV face detector."
            )

        # Store recent predictions
        self.emotion_history = {}

        # Number of frames used for smoothing
        self.history_size = 7

        # Minimum confidence threshold
        self.confidence_threshold = 0.30

    @staticmethod
    def softmax(scores):

        scores = np.asarray(
            scores,
            dtype=np.float32
        ).flatten()

        scores = scores - np.max(scores)

        exp_scores = np.exp(scores)

        return exp_scores / (np.sum(exp_scores) + 1e-8)

    def predict_face(self, face):

        gray = cv2.cvtColor(
            face,
            cv2.COLOR_BGR2GRAY
        )

        resized = cv2.resize(
            gray,
            (64, 64),
            interpolation=cv2.INTER_AREA
        )

        blob = cv2.dnn.blobFromImage(
            resized,
            scalefactor=1.0,
            size=(64, 64),
            mean=(0, 0, 0),
            swapRB=False,
            crop=False
        )

        self.net.setInput(blob)

        output = self.net.forward()

        probabilities = self.softmax(output)

        index = int(np.argmax(probabilities))

        return (
            self.EMOTIONS[index],
            float(probabilities[index]),
            probabilities
        )

    def analyze(self, image):

        if image is None or image.size == 0:
            raise ValueError("The input image is empty.")

        annotated = image.copy()

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        # Improve image contrast slightly for face detection
        gray = cv2.equalizeHist(gray)

        faces = self.face_detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(35, 35)
        )

        results = []

        # Clear history when no face is detected
        if len(faces) == 0:
            self.emotion_history.clear()

        for face_index, (x, y, w, h) in enumerate(faces):

            # Crop the detected face without extra background
            x1 = max(0, x)
            y1 = max(0, y)

            x2 = min(image.shape[1], x + w)
            y2 = min(image.shape[0], y + h)

            face = image[y1:y2, x1:x2]

            if face.size == 0:
                continue

            # Get current prediction
            emotion, confidence, probabilities = (
                self.predict_face(face)
            )

            # Create history for this face
            if face_index not in self.emotion_history:
                self.emotion_history[face_index] = deque(
                    maxlen=self.history_size
                )

            # Save probability distribution
            self.emotion_history[face_index].append(
                probabilities.copy()
            )

            # Average recent predictions
            smoothed_probabilities = np.mean(
                np.array(self.emotion_history[face_index]),
                axis=0
            )

            # Get most likely expression
            index = int(
                np.argmax(smoothed_probabilities)
            )

            confidence = float(
                smoothed_probabilities[index]
            )

            emotion = self.EMOTIONS[index]

            # Confidence filtering
            if confidence < self.confidence_threshold:
                emotion = "Uncertain"

            color = self.COLORS[emotion]

            # Draw face rectangle
            cv2.rectangle(
                annotated,
                (x, y),
                (x + w, y + h),
                color,
                2
            )

            # Expression label
            if emotion == "Uncertain":
                label = "Uncertain"
            else:
                label = (
                    f"{emotion}: {confidence * 100:.1f}%"
                )

            # Label background
            label_y = max(0, y - 30)

            cv2.rectangle(
                annotated,
                (x, label_y),
                (x + w, y),
                color,
                -1
            )

            # Display expression
            cv2.putText(
                annotated,
                label,
                (x + 5, max(20, y - 9)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
                cv2.LINE_AA
            )

            results.append({
                "emotion": emotion,
                "confidence": confidence,
                "probabilities": smoothed_probabilities,
                "box": (
                    int(x),
                    int(y),
                    int(w),
                    int(h)
                )
            })

        return annotated, results
