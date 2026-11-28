
from pathlib import Path
from urllib.request import urlretrieve
import hashlib

MODEL_URL = (
    "https://huggingface.co/onnxmodelzoo/"
    "emotion-ferplus-8/resolve/main/emotion-ferplus-8.onnx"
)

MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "emotion-ferplus-8.onnx"

EXPECTED_SHA256 = (
    "a2a2ba6a335a3b29c21acb6272f962bd"
    "3d47f84952aaffa03b60986e04efa61c"
)

def download_model():
    MODEL_DIR.mkdir(exist_ok=True)

    if MODEL_PATH.exists():
        print("Model already exists.")
        return

    print("Downloading FER+ model (approximately 35 MB)...")

    urlretrieve(MODEL_URL, MODEL_PATH)

    sha256 = hashlib.sha256(
        MODEL_PATH.read_bytes()
    ).hexdigest()

    if sha256 != EXPECTED_SHA256:
        MODEL_PATH.unlink(missing_ok=True)
        raise ValueError("Model verification failed. Download again.")

    print("Model downloaded and verified successfully!")

if __name__ == "__main__":
    download_model()
