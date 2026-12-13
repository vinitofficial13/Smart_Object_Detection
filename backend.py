from __future__ import annotations

import logging
import os
import uuid
from pathlib import Path
from typing import Iterator

import cv2
from flask import Flask, Response, render_template, request, url_for
from werkzeug.utils import secure_filename
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "yolov8n.pt"
UPLOAD_FOLDER = BASE_DIR / "static" / "uploads"
RESULT_FOLDER = BASE_DIR / "static" / "results"

ALLOWED_IMAGE_EXTENSIONS = {"jpg", "jpeg", "png", "bmp", "gif", "tif", "tiff", "webp"}
MAX_UPLOAD_BYTES = 16 * 1024 * 1024

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)
app.config["RESULT_FOLDER"] = str(RESULT_FOLDER)
app.logger.setLevel(logging.INFO)

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
RESULT_FOLDER.mkdir(parents=True, exist_ok=True)


def load_model() -> YOLO:
    """Load the bundled YOLOv8 Nano model."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}. Keep yolov8n.pt beside backend.py."
        )
    return YOLO(str(MODEL_PATH))


model = load_model()


@app.errorhandler(413)
def request_entity_too_large(_error):
    return render_template(
        "image_detection.html",
        error="The uploaded file is too large. Maximum size is 16 MB.",
    ), 413


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/image")
def image_detection_page():
    return render_template("image_detection.html")


@app.route("/webcam")
def webcam_page():
    return render_template("webcam.html")


@app.route("/detect-image", methods=["POST"])
def detect_image():
    uploaded_file = request.files.get("file")

    if uploaded_file is None or not uploaded_file.filename:
        return render_template(
            "image_detection.html", error="Please choose an image to upload."
        ), 400

    safe_original_name = secure_filename(uploaded_file.filename)
    extension = Path(safe_original_name).suffix.lower().lstrip(".")
    if not safe_original_name or extension not in ALLOWED_IMAGE_EXTENSIONS:
        return render_template(
            "image_detection.html",
            error="Unsupported file type. Please upload a JPG, PNG, BMP, GIF, TIFF or WEBP image.",
        ), 400

    unique_name = f"{uuid.uuid4().hex}.{extension}"
    upload_path = UPLOAD_FOLDER / unique_name
    result_name = f"{Path(unique_name).stem}.jpg"
    result_path = RESULT_FOLDER / result_name

    try:
        uploaded_file.save(upload_path)
        image = cv2.imread(str(upload_path))
        if image is None:
            return render_template(
                "image_detection.html",
                error="The uploaded file could not be read as an image. Please try another file.",
            ), 400

        predictions = model(image, verbose=False)
        prediction = predictions[0]
        object_counts: dict[str, int] = {}

        if prediction.boxes is not None:
            for box in prediction.boxes:
                class_id = int(box.cls[0])
                label = str(model.names[class_id])
                object_counts[label] = object_counts.get(label, 0) + 1

                confidence = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    image,
                    f"{label} {confidence:.2f}",
                    (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                )

        if not cv2.imwrite(str(result_path), image):
            raise OSError("Could not save the processed image.")

        return render_template(
            "image_detection.html",
            image_path=url_for("static", filename=f"results/{result_name}"),
            object_counts=object_counts,
        )
    except Exception:
        app.logger.exception("Image detection failed")
        return render_template(
            "image_detection.html",
            error="Image detection failed. Check that the image is valid and try again.",
        ), 500
    finally:
        # Uploaded originals are temporary; only the processed result is shown.
        try:
            upload_path.unlink(missing_ok=True)
        except OSError:
            app.logger.warning("Could not remove temporary upload: %s", upload_path)


def _placeholder_frame(message: str) -> bytes:
    frame = 480 * __import__("numpy").ones((90, 640, 3), dtype="uint8") * 25
    cv2.putText(frame, message, (18, 52), cv2.FONT_HERSHEY_SIMPLEX,
                0.65, (255, 255, 255), 2, cv2.LINE_AA)
    ok, encoded = cv2.imencode(".jpg", frame)
    return encoded.tobytes() if ok else b""


def generate_frames() -> Iterator[bytes]:
    """Stream annotated webcam frames and always release the camera."""
    camera_index = int(os.environ.get("WEBCAM_INDEX", "0"))
    capture = cv2.VideoCapture(camera_index)

    try:
        if not capture.isOpened():
            frame_bytes = _placeholder_frame(
                "Webcam unavailable. Check camera connection and permissions."
            )
            if frame_bytes:
                yield (
                    b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                    + frame_bytes + b"\r\n"
                )
            return

        while True:
            success, frame = capture.read()
            if not success:
                break

            detections = model(frame, verbose=False)
            annotated_frame = detections[0].plot()
            ok, buffer = cv2.imencode(".jpg", annotated_frame)
            if not ok:
                continue

            yield (
                b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                + buffer.tobytes() + b"\r\n"
            )
    except GeneratorExit:
        # Browser disconnected; finally block below releases the camera.
        raise
    except Exception:
        app.logger.exception("Webcam detection stream failed")
    finally:
        capture.release()


@app.route("/video_feed")
def video_feed():
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-cache"},
    )


@app.errorhandler(500)
def internal_server_error(_error):
    return "An unexpected server error occurred. Check the application log.", 500


if __name__ == "__main__":
    # Debug mode is off by default. Set FLASK_DEBUG=1 only for local development.
    debug_enabled = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(host="127.0.0.1", port=8000, debug=debug_enabled, threaded=True)
