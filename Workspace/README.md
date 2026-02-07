# Gesture Lens

Real-time hand tracking and finger counting using OpenCV and MediaPipe.

## Features
- Detect hands from laptop camera
- Track hand landmarks
- Count raised fingers and display the number on screen

## Requirements
- Python 3.9+
- A webcam

## Setup
1) Create and activate a virtual environment
- Windows PowerShell:
  ```powershell
  python -m venv .venv
  .\.venv\Scripts\Activate.ps1
  ```

2) Install dependencies
```powershell
pip install -r requirements.txt
```

## Run
```powershell
python src\main.py
```

## Web UI (local)
1) Install the new dependency
```powershell
pip install -r requirements.txt
```

2) Start the web app
```powershell
python src\web_app.py
```

3) Open in your browser
http://127.0.0.1:5000

## Notes
- The first run will download the MediaPipe hand landmark model automatically.

## Controls
- Press `q` to quit
