import math
import time
from pathlib import Path
from urllib.request import urlretrieve

from flask import Flask, Response, render_template
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

app = Flask(__name__)
app.config["TEMPLATES_AUTO_RELOAD"] = True

MODEL_URL = "https://storage.googleapis.com/mediapipe-assets/hand_landmarker.task"
MODEL_PATH = Path(__file__).resolve().parent / "models" / "hand_landmarker.task"


def ensure_model():
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not MODEL_PATH.exists():
        print("Downloading hand landmark model...")
        urlretrieve(MODEL_URL, MODEL_PATH)
    return str(MODEL_PATH)


def _angle_deg(a, b, c):
    abx = a.x - b.x
    aby = a.y - b.y
    cbx = c.x - b.x
    cby = c.y - b.y
    dot = abx * cbx + aby * cby
    denom = math.hypot(abx, aby) * math.hypot(cbx, cby)
    if denom == 0:
        return 180.0
    cos_val = max(-1.0, min(1.0, dot / denom))
    return math.degrees(math.acos(cos_val))


def count_fingers(landmarks, hand_label):
    tips = [4, 8, 12, 16, 20]
    pips = [3, 6, 10, 14, 18]
    mcps = [2, 5, 9, 13, 17]

    hand_size = math.hypot(
        landmarks[0].x - landmarks[9].x, landmarks[0].y - landmarks[9].y
    )
    y_margin = 0.15 * hand_size

    fingers = 0

    # Thumb: use joint angle to avoid counting when bent inward.
    thumb_angle = _angle_deg(landmarks[4], landmarks[3], landmarks[2])
    if hand_label == "Right":
        if landmarks[4].x > landmarks[3].x and thumb_angle > 160:
            fingers += 1
    else:
        if landmarks[4].x < landmarks[3].x and thumb_angle > 160:
            fingers += 1

    # Other fingers: tip above PIP with a margin to avoid half-bent counts.
    for i in range(1, 5):
        if landmarks[tips[i]].y < landmarks[pips[i]].y - y_margin:
            fingers += 1

    return fingers


def generate_frames():
    try:
        model_path = ensure_model()
    except Exception:
        error_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(
            error_frame,
            "Error: could not download model",
            (20, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
        _, buffer = cv2.imencode(".jpg", error_frame)
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
        )
        return

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        error_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(
            error_frame,
            "Error: Could not open webcam",
            (20, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
        _, buffer = cv2.imencode(".jpg", error_frame)
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
        )
        return

    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    landmarker = vision.HandLandmarker.create_from_options(options)
    last_time = time.monotonic()
    fps = 0.0

    try:
        while True:
            success, frame = cap.read()
            if not success:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect_for_video(mp_image, int(time.monotonic() * 1000))

            total_fingers = 0
            if result.hand_landmarks:
                for idx, landmarks in enumerate(result.hand_landmarks):
                    hand_label = "Right"
                    if result.handedness and idx < len(result.handedness):
                        hand_label = result.handedness[idx][0].category_name

                    total_fingers += count_fingers(landmarks, hand_label)

                    for landmark in landmarks:
                        x = int(landmark.x * frame.shape[1])
                        y = int(landmark.y * frame.shape[0])
                        cv2.circle(frame, (x, y), 4, (0, 255, 255), -1)

            now = time.monotonic()
            dt = now - last_time
            if dt > 0:
                fps = 1.0 / dt
            last_time = now

            cv2.putText(
                frame,
                f"Fingers: {total_fingers}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            ret, buffer = cv2.imencode(".jpg", frame)
            if not ret:
                continue

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
            )
    finally:
        landmarker.close()

    cap.release()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/camera")
def camera():
    return render_template("camera.html")


@app.route("/video_feed")
def video_feed():
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
