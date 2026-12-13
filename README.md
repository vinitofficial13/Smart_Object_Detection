# Smart Object Detection and Recognition System

A Flask web application that uses the YOLOv8 Nano model and OpenCV to detect objects in uploaded images and live webcam video.

## Features

- Upload an image and run object detection.
- Display bounding boxes and confidence scores.
- Count detected objects by class.
- Stream real-time webcam detection.
- Use the bundled `yolov8n.pt` model.

## Technologies

- Python
- Flask
- Ultralytics YOLOv8
- OpenCV
- NumPy
- HTML and CSS

## Project structure

```text
Smart-Object-Detection/
├── backend.py
├── yolov8n.pt
├── requirements.txt
├── README.md
├── .gitignore
├── templates/
│   ├── index.html
│   ├── image_detection.html
│   └── webcam.html
└── static/
    ├── style.css
    ├── uploads/
    └── results/
```

The `uploads` and `results` directories are created/kept for runtime use. Generated files inside them are excluded from Git.

## Requirements

- Python 3.9 or newer (use a Python version supported by the installed PyTorch/Ultralytics release).
- A working webcam for live detection.
- The included `yolov8n.pt` model file.

## Setup

### 1. Clone or download the repository

```bash
git clone YOUR_REPOSITORY_URL
cd Smart-Object-Detection
```

Or download the repository ZIP from GitHub and extract it.

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The first installation of Ultralytics may take some time because it installs PyTorch and other computer-vision dependencies.

### 4. Run the application

Make sure `yolov8n.pt` is in the same directory as `backend.py`, then run:

```bash
python backend.py
```

Open http://127.0.0.1:5000 in your browser.

## How to use

### Image detection

1. Select **Detect Objects in Image**.
2. Choose a supported image file (JPG, JPEG, PNG, BMP, GIF, TIFF or WEBP).
3. Submit the form.
4. View the annotated image and object counts.

The application limits image uploads to 16 MB.

### Webcam detection

1. Select **Live Webcam Detection**.
2. Allow camera access if prompted.
3. The application displays a stream with YOLO detections overlaid.

The webcam is accessed by the Python process on the computer running Flask. If the camera cannot be opened, check its connection, operating-system permissions and whether another application is using it.

To select a different camera device, set `WEBCAM_INDEX` before starting the app. For example, in PowerShell:

```powershell
$env:WEBCAM_INDEX="1"
python backend.py
```

## Configuration

- `FLASK_DEBUG=1` enables Flask debug mode for local development only. Debug mode is off by default.
- `WEBCAM_INDEX=0` selects the default webcam device.
- Maximum image upload size: 16 MB.

Do not expose Flask's development server directly to the public internet. Use a production WSGI server and appropriate deployment security settings for hosting.

## Notes and limitations

- The project uses the pretrained YOLOv8 Nano weights supplied as `yolov8n.pt`.
- Detection results depend on the model's pretrained classes and image quality.
- Webcam detection requires a camera accessible to the machine running the backend.
- Uploaded originals are removed after processing; generated result images remain in `static/results` until manually cleaned.
- The model file is included in this repository. Review the applicable Ultralytics/model terms before redistribution or commercial use.

## Screenshots

Add genuine screenshots of the running application here when available. No screenshots are included yet.

## Future improvements

- Add automated tests for upload validation and detection routes.
- Add a cleanup policy for old generated result images.
- Add configurable confidence thresholds.
- Add support for selecting among multiple cameras in the interface.

## Author

Created by **[Your Name]**. Replace this placeholder with your preferred name and profile links before publishing.
