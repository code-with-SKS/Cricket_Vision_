# Model weights

The source-only GitHub repository does not include model checkpoint files.
Batting and bowling weight-transfer workflows require the Ultralytics YOLOv8
pose checkpoint at `models/yolov8n-pose.pt`.

From the project root, download it with PowerShell:

```powershell
New-Item -ItemType Directory -Force models | Out-Null
Invoke-WebRequest `
  -Uri "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n-pose.pt" `
  -OutFile "models\yolov8n-pose.pt"
```

Older boundary, ball-detection and tracking scripts may need additional `.pt`
files listed in their command-line help or source defaults. Those weights and
the associated training datasets are not part of the current web app upload.
