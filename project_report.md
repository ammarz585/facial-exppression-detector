
# FACE EXPRESSION DETECTION SYSTEM
## Real-Time Facial Expression Recognition Using Deep Learning

**Course:** Digital Image Processing

**Project Type:** Computer Vision and Deep Learning

**Programming Language:** Python

### PROJECT MEMBERS

| Name | Registration Number |
|---|---|
| Ammar Zeeshan | 23-CP-90 |
| Hafiz Abdul Hadi | 23-CP-78 |

---

# 1. ABSTRACT

Facial expression recognition is an important application of computer vision and artificial intelligence. This project presents a real-time facial expression detection system developed using Python, OpenCV, and a pretrained FER+ convolutional neural network.

The system captures live video through a webcam, detects human faces, and classifies facial expression patterns into eight categories: Neutral, Happy, Surprise, Sad, Angry, Disgust, Fear, and Contempt.

A browser-based interface is developed using Streamlit and Streamlit-WebRTC to provide continuous webcam processing. Temporal smoothing is incorporated to improve prediction stability by averaging expression probabilities across recent frames.

The proposed application demonstrates the practical integration of image processing, face detection, deep learning, and real-time video analysis.

---

# 2. INTRODUCTION

Facial expressions provide visual information about human facial movements and expression patterns.

Facial expression recognition uses computer vision and machine learning techniques to classify these patterns.

Traditional image processing techniques can identify facial regions, while deep learning models can extract complex visual features and classify expressions.

This project combines classical image processing with a pretrained convolutional neural network to develop a real-time facial expression recognition application.

The system operates through a webcam and displays predictions directly in a web browser.

---

# 3. PROJECT OBJECTIVES

The main objectives are:

1. Develop a real-time facial expression detection system.
2. Detect human faces using computer vision techniques.
3. Recognize multiple facial expression categories.
4. Integrate a pretrained CNN model for expression classification.
5. Display predictions and confidence scores in real time.
6. Improve prediction stability using temporal smoothing.
7. Develop an interactive browser-based application.

---

# 4. TOOLS AND TECHNOLOGIES

## 4.1 Python

Python is used as the primary programming language for implementing the complete system.

## 4.2 OpenCV

OpenCV is used for image processing, grayscale conversion, face detection, image resizing, and drawing bounding boxes.

## 4.3 NumPy

NumPy performs numerical operations and probability calculations.

## 4.4 FER+ ONNX Model

A pretrained convolutional neural network is used to classify facial expression patterns into eight categories.

## 4.5 Streamlit

Streamlit provides the browser-based graphical interface.

## 4.6 Streamlit-WebRTC

Streamlit-WebRTC provides continuous webcam streaming from the browser to the Python application.

## 4.7 PyAV

PyAV handles video frames during real-time processing.

---

# 5. SYSTEM ARCHITECTURE

The system consists of the following major components:

1. Video Acquisition Module
2. Image Preprocessing Module
3. Face Detection Module
4. Face Extraction Module
5. Expression Recognition Module
6. Temporal Smoothing Module
7. Result Visualization Module

### Processing Flow

```text
       Webcam Input
             |
             v
      Video Frame Capture
             |
             v
      Image Preprocessing
             |
             v
       Face Detection
             |
             v
       Face Extraction
             |
             v
        Image Resizing
          64 x 64
             |
             v
       FER+ CNN Model
             |
             v
       Softmax Probabilities
             |
             v
      Temporal Smoothing
             |
             v
      Expression Prediction
             |
             v
     Browser Video Display
```

---

# 6. METHODOLOGY

## 6.1 Video Acquisition

The application accesses the webcam through the browser.

Video frames are continuously captured and transferred to the Python backend for processing.

## 6.2 Image Preprocessing

Each frame is converted into an image format suitable for OpenCV processing.

The image is converted into grayscale for face detection.

Histogram equalization is applied to improve image contrast.

## 6.3 Face Detection

OpenCV Haar Cascade is used to detect facial regions.

The detected face coordinates are used to extract individual faces from the original frame.

## 6.4 Face Extraction

Each detected face is cropped from the original image.

The extracted facial region is converted into grayscale and resized to 64 × 64 pixels.

## 6.5 Facial Expression Classification

The extracted face is passed to the pretrained FER+ CNN model using OpenCV DNN.

The model produces eight output scores corresponding to the expression categories.

## 6.6 Softmax Probability Calculation

Softmax is applied to normalize the model outputs.

The mathematical expression is:

\[
P_i = \frac{e^{z_i}}{\sum_j e^{z_j}}
\]

Where:

- \(P_i\) represents the normalized score.
- \(z_i\) represents the model output for a class.
- The denominator represents the sum of exponentials of all class scores.

The expression with the highest normalized score is selected.

## 6.7 Temporal Smoothing

To reduce unstable predictions, the system stores recent probability distributions.

The average probability is calculated using:

\[
P_{avg} = \frac{1}{N}\sum_{k=1}^{N}P_k
\]

Where:

- \(N\) represents the number of stored frames.
- \(P_k\) represents the probability distribution of a previous frame.

In this project, the history window contains seven frames.

## 6.8 Confidence Filtering

A confidence threshold of 30% is used.

If the highest averaged prediction score is below the threshold, the system displays an uncertain result instead of presenting a definite expression label.

---

# 7. SUPPORTED EXPRESSIONS

The model recognizes the following eight expression categories:

| Expression | Description |
|---|---|
| Neutral | No strong expression pattern |
| Happy | Smile-related facial features |
| Surprise | Raised eyebrows and widened eyes |
| Sad | Sadness-related facial patterns |
| Angry | Anger-related facial patterns |
| Disgust | Disgust-related facial patterns |
| Fear | Fear-related facial patterns |
| Contempt | Contempt-related facial patterns |

---

# 8. GRAPHICAL USER INTERFACE

The application uses Streamlit to provide an interactive web interface.

The interface includes:

- Live webcam video.
- Start and stop camera controls.
- Facial bounding boxes.
- Predicted expression labels.
- Confidence percentages.
- Project information.
- Developer credits.

The application displays the project developers:

**Ammar Zeeshan (23-CP-90)**

**Hafiz Abdul Hadi (23-CP-78)**

---

# 9. IMPLEMENTATION

The project is divided into two main Python modules.

## 9.1 emotion_detector.py

This module performs:

- Loading the pretrained ONNX model.
- Loading the Haar Cascade face detector.
- Face detection.
- Face extraction.
- Image resizing.
- CNN inference.
- Softmax probability calculation.
- Temporal smoothing.
- Expression classification.
- Bounding box visualization.

## 9.2 app.py

This module handles:

- Streamlit web interface.
- Webcam access.
- Real-time video streaming.
- Frame processing.
- Application controls.
- Displaying the processed video.

---

# 10. RESULTS AND DISCUSSION

The developed system processes webcam video continuously and displays facial expression predictions.

The application supports multiple face detection and eight expression categories.

Temporal smoothing improves the stability of predictions by reducing sudden changes between consecutive frames.

The quality of classification depends on several factors, including lighting, facial orientation, image quality, occlusion, and the pretrained model's limitations.

### Actual Experimental Results

Insert screenshots captured from the running application:

**Figure 1:** Main application interface.

**Figure 2:** Live webcam with detected face.

**Figure 3:** Happy expression detection.

**Figure 4:** Sad expression detection.

**Figure 5:** Angry expression detection.

**Figure 6:** Multiple face detection.

---

# 11. LIMITATIONS

1. Haar Cascade may fail to detect faces at extreme angles.
2. The model can confuse visually similar expression categories.
3. Poor lighting may reduce recognition quality.
4. Facial occlusion can affect predictions.
5. Temporal smoothing introduces a small delay.
6. The model's confidence score does not guarantee classification correctness.

The system estimates visible expression patterns and does not establish a person's actual emotional state.

---

# 12. FUTURE ENHANCEMENTS

The project can be improved through:

1. Training a custom CNN using a larger facial expression dataset.
2. Implementing more advanced face detection algorithms.
3. Adding facial landmark detection.
4. Implementing face tracking across video frames.
5. Using temporal deep learning models for video-based expression recognition.
6. Improving recognition under different lighting conditions.
7. Adding expression history visualization.

---

# 13. CONCLUSION

The Face Expression Detection System successfully demonstrates the integration of Digital Image Processing and Deep Learning for real-time facial expression recognition.

The application combines OpenCV face detection, FER+ CNN classification, probability calculations, temporal smoothing, and a Streamlit-WebRTC interface.

The project provides practical experience in image acquisition, preprocessing, feature-based face detection, deep learning inference, and real-time video processing.

It also demonstrates how computer vision technologies can be integrated into an interactive browser-based application.

---

# 14. REFERENCES

1. Barsoum et al., "Training Deep Networks for Facial Expression Recognition with Crowd-Sourced Label Distribution."
2. ONNX Model Zoo, FER+ Emotion Recognition.
3. OpenCV Official Documentation.
4. Streamlit Official Documentation.
5. Streamlit-WebRTC Documentation.

---

## PROJECT DEVELOPED BY

**Ammar Zeeshan (23-CP-90)**

**Hafiz Abdul Hadi (23-CP-78)**
