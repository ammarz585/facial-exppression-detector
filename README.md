
# LIVE FACE EXPRESSION DETECTION SYSTEM
### Digital Image Processing Project

A real-time facial expression recognition application developed using Python, OpenCV, Deep Learning (FER+ ONNX), and Streamlit.

The application accesses the webcam through a browser and continuously analyzes facial expressions, displaying detected faces, predicted expressions, and confidence scores.

---

## PROJECT DEVELOPED BY

1. Ammar Zeeshan (23-CP-90)
2. Hafiz Abdul Hadi (23-CP-78)

---

## 1. PROJECT OVERVIEW

The Live Face Expression Detection System is a computer vision application designed to recognize facial expression patterns in real time.

It uses OpenCV for face detection and a pretrained FER+ convolutional neural network for expression classification.

The application processes webcam frames continuously and displays the predicted expression directly on the video.

---

## 2. FEATURES

- Real-time webcam expression detection.
- Browser-based interface using Streamlit.
- Face detection using OpenCV Haar Cascade.
- Deep learning-based expression classification.
- Multiple face detection.
- Eight facial expression categories.
- Confidence percentage for predictions.
- Seven-frame temporal prediction smoothing.
- Uncertain prediction filtering.
- Live face bounding boxes and expression labels.
- Browser-based camera access.

### Supported Expressions

1. Neutral
2. Happy
3. Surprise
4. Sad
5. Angry
6. Disgust
7. Fear
8. Contempt

---

## 3. TECHNOLOGIES USED

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| OpenCV | Face detection and image processing |
| NumPy | Numerical operations |
| FER+ ONNX | Facial expression recognition |
| OpenCV DNN | Deep learning inference |
| Streamlit | Web application |
| Streamlit-WebRTC | Live webcam streaming |
| PyAV | Video frame processing |

---

## 4. PROJECT STRUCTURE

```text
Face_Expression_Detection/
│
├── app.py
├── emotion_detector.py
├── download_model.py
├── requirements.txt
├── README.md
├── PROJECT_REPORT.md
│
├── models/
│   └── emotion-ferplus-8.onnx
│
├── results/
│
└── assets/
```

---

## 5. INSTALLATION

### Requirements

- Windows 10 or Windows 11
- Python 3.11 or newer
- Google Chrome
- Working webcam
- Internet connection for initial model download

### Step 1: Open Project Directory

Open the project folder in Visual Studio Code.

Open its integrated terminal.

### Step 2: Install Dependencies

Execute:

```bash
python -m pip install -r requirements.txt
```

If the dependencies are not installed, use:

```bash
python -m pip install streamlit streamlit-webrtc av opencv-python numpy Pillow
```

### Step 3: Download the Pretrained Model

Execute:

```bash
python download_model.py
```

The FER+ ONNX model will be downloaded into the models directory.

This step is only required once.

---

## 6. HOW TO RUN THE PROJECT

Open the VS Code terminal inside the project directory.

Execute the following command:

```bash
python -m streamlit run app.py
```

After execution, Streamlit will provide a local URL.

Usually:

```text
http://localhost:8501
```

Open this address in Google Chrome.

### Starting Live Detection

1. Open the application in Chrome.
2. Click START in the webcam player.
3. Allow browser camera permission.
4. Position your face in front of the webcam.
5. Observe the live expression predictions.
6. Click STOP to end webcam processing.

---

## 7. WORKING PRINCIPLE

The application follows these processing stages:

1. Webcam Acquisition:
   Captures live video frames through the browser.

2. Image Preprocessing:
   Converts video frames into OpenCV-compatible images.

3. Face Detection:
   Detects faces using Haar Cascade.

4. Face Extraction:
   Extracts the detected facial region.

5. Image Resizing:
   Resizes each face image to 64 × 64 pixels.

6. Deep Learning Classification:
   Passes the face image to the pretrained FER+ CNN.

7. Probability Calculation:
   Applies softmax to obtain normalized model scores.

8. Temporal Smoothing:
   Averages predictions from the seven most recent frames.

9. Result Visualization:
   Displays the expression label, confidence score, and face bounding box.

---

## 8. TEMPORAL SMOOTHING

To reduce sudden changes in predictions, the system maintains a history of recent expression probabilities.

Instead of displaying the prediction from only one frame, it calculates the average probabilities from seven recent frames.

This helps reduce flickering and provides more stable expression predictions.

A confidence threshold is also used to display uncertain predictions when the highest averaged score is below 30%.

---

## 9. MODEL INFORMATION

Model: FER+ Emotion Recognition

Format: ONNX

Input dimensions: 64 × 64 grayscale face image

Output categories: 8 facial expressions

Inference engine: OpenCV DNN

The model is pretrained and is not trained from scratch in this project.

---

## 10. LIMITATIONS

- Prediction quality depends on lighting conditions.
- Face rotation and occlusion may affect detection.
- Similar facial expressions can be confused.
- Haar Cascade may fail to detect some faces.
- Temporal smoothing introduces a small prediction delay.
- Confidence scores are not guaranteed probabilities of actual emotions.

The application estimates visible facial expression patterns and cannot determine a person's actual emotional state with certainty.

---

## 11. CONCLUSION

The Live Face Expression Detection System demonstrates the integration of Digital Image Processing and Deep Learning in a real-time computer vision application.

By combining OpenCV face detection, FER+ expression classification, temporal smoothing, and Streamlit-WebRTC, the system provides an interactive browser-based facial expression recognition experience.

---

## 12. REFERENCES

1. Barsoum et al., Training Deep Networks for Facial Expression Recognition with Crowd-Sourced Label Distribution.
2. ONNX Model Zoo - FER+ Emotion Recognition.
3. OpenCV Official Documentation.
4. Streamlit Official Documentation.
5. Streamlit-WebRTC Documentation.

---

**Developed by:**

Ammar Zeeshan (23-CP-90)

Hafiz Abdul Hadi (23-CP-78)
