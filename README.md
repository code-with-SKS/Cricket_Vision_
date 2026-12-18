# Cricket Vision

Local cricket video analysis prototypes for batting and bowling movement. The app creates annotated videos with pose landmarks, a 2-D weight-transfer estimate, and a bowling run-up speed estimate. These are visual estimates from video, not force measurements, medical assessments, or official decisions.

## Windows setup

Open this folder in VS Code. In the terminal, create a virtual environment and install the dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts\check_setup.py
```

Start the local web app:

```powershell
.\.venv\Scripts\python.exe frontend\app.py
```

Open <http://127.0.0.1:5000> in a browser. Keep the terminal open while using the app; press `Ctrl+C` to stop it.

## Workflows

- **Batting:** side-on clip, pose tracking, and a smoothed front/back movement estimate.
- **Bowling:** side-on clip, pose tracking, movement estimate, and an approximate run-up speed overlay.

Clear side-on footage with the athlete's full body visible gives the best results. The movement graphic estimates body position in image space; it cannot measure actual foot pressure or force. Bowling speed is approximate without camera calibration and a known scale.

## Model weights and local files

Model weights, sample videos, generated output videos, datasets, and local settings are not part of the source setup. Download the YOLOv8 pose checkpoint into `models/` before using pose analysis:

```powershell
New-Item -ItemType Directory -Force models | Out-Null
Invoke-WebRequest -Uri "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n-pose.pt" -OutFile "models\yolov8n-pose.pt"
```

Roboflow features that use a hosted workflow require your own API key in the ignored local file `config_local.py`. Do not put API keys in a shared commit. `config_local.example.py` is a blank template.

## Project folders

```text
cricket_vision/   reusable detection, tracking, pose, and video code
frontend/         Flask app, HTML, CSS, and JavaScript
scripts/          analysis and demo scripts
models/           local model weights and notes
training/         training utilities and dataset notes
videos/           local input clips
output/           generated analysis videos
```
