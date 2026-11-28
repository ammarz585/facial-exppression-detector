
import streamlit as st
import cv2
import av

from streamlit_webrtc import webrtc_streamer, WebRtcMode
from emotion_detector import EmotionDetector


# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Live AI Expression Detector",
    page_icon="🎭",
    layout="wide"
)


# ---------------- LOAD AI MODEL ----------------

@st.cache_resource
def load_detector():
    return EmotionDetector()


# ---------------- VIDEO PROCESSING ----------------

def create_video_callback(detector):

    def process_frame(frame):

        # Convert browser video frame to OpenCV image
        image = frame.to_ndarray(format="bgr24")

        # Mirror the webcam for a natural experience
        image = cv2.flip(image, 1)

        # Reduce frame size for faster processing
        height, width = image.shape[:2]

        if width > 640:
            new_height = int(height * 640 / width)
            image = cv2.resize(
                image,
                (640, new_height),
                interpolation=cv2.INTER_AREA
            )

        # Detect faces and predict expressions
        annotated, results = detector.analyze(image)

        # Add live face counter
        face_count = len(results)

        cv2.rectangle(
            annotated,
            (10, 10),
            (245, 55),
            (25, 35, 55),
            -1
        )

        cv2.putText(
            annotated,
            f"FACES DETECTED: {face_count}",
            (20, 39),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        # Add live status when no face is detected
        if face_count == 0:
            cv2.putText(
                annotated,
                "No face detected",
                (20, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 165, 255),
                2
            )

        # Return processed video to Chrome
        return av.VideoFrame.from_ndarray(
            annotated,
            format="bgr24"
        )

    return process_frame


# ---------------- APPLICATION DESIGN ----------------

st.markdown(
    """
    <style>
    .main-title {
        text-align: center;
        font-size: 36px;
        font-weight: 800;
        color: #163A5F;
    }

    .subtitle {
        text-align: center;
        color: #64748b;
        font-size: 16px;
        margin-bottom: 20px;
    }

    .status {
        text-align: center;
        background-color: #eaf2f8;
        color: #163A5F;
        padding: 12px;
        border-radius: 10px;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.markdown(
    '<div class="main-title">LIVE AI FACIAL EXPRESSION DETECTOR</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Real-time facial expression recognition using Deep Learning</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="status">AI MODEL: FER+ ONNX | FACE DETECTION: OPENCV</div>',
    unsafe_allow_html=True
)

st.write("")

# ---------------- SIDEBAR ----------------

with st.sidebar:
    st.title("System Information")

    st.success("Pretrained AI model: FER+")

    st.write("**Detection features**")
    st.write("- Real-time webcam processing")
    st.write("- Multiple face detection")
    st.write("- Expression classification")
    st.write("- Confidence percentage")
    st.write("- Live bounding boxes")

    st.divider()

    st.write("**Recognized expressions**")
    st.write("- Neutral")
    st.write("- Happy")
    st.write("- Surprise")
    st.write("- Sad")
    st.write("- Angry")
    st.write("- Fear")
    

    st.divider()

    st.caption("Image Processing and analysis Project")


# ---------------- START LIVE DETECTION ----------------

st.subheader("Live Camera Detection")

st.write(
    "Click START, allow Chrome to access your webcam, "
    "and look towards the camera."
)

try:
    detector = load_detector()

    webrtc_streamer(
        key="live-expression-detection",
        video_frame_callback=create_video_callback(detector),
        media_stream_constraints={
            "video": {
                "width": {"ideal": 640},
                "height": {"ideal": 480},
                "frameRate": {"ideal": 20}
            },
            "audio": False
        }
    )

except Exception as error:
    st.error(f"Application error: {error}")

st.divider()

st.subheader("How to use")

st.markdown(
    """
    1. Press **START** in the webcam player.
    2. Allow camera permission in Chrome.
    3. Position your face in front of the camera.
    4. Watch the expression label and confidence update live.
    5. Press **STOP** when finished.
    """
)

st.caption(
    "Note: Predictions represent facial expression patterns, "
    "not a definitive measurement of a person's actual emotions."
)
st.markdown("""
<style>
.team-footer {
    text-align: center;
    padding: 15px;
    margin-top: 30px;
    border-top: 1px solid rgba(128, 128, 128, 0.3);
    color: #888888;
    font-size: 14px;
}
.team-footer strong {
    color: #4DA6FF;
    font-size: 15px;
}
</style>

<div class="team-footer">
    <div>Made by</div>
    <strong>Ammar Zeeshan (23-CP-90)</strong>
    <br>
    <strong>Hafiz Abdul Hadi (23-CP-78)</strong>
</div>
""", unsafe_allow_html=True)