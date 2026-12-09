"""Local Flask app with separate batting and bowling analysis scripts."""
from __future__ import annotations

import os
import re
import subprocess
import sys
import threading
import uuid
from pathlib import Path

from flask import Flask, abort, jsonify, request, send_from_directory
from werkzeug.utils import safe_join, secure_filename


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
UPLOADS = HERE / "uploads"
OUTDIR = ROOT / "output"
UPLOADS.mkdir(parents=True, exist_ok=True)
OUTDIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024 * 1024

_JOBS: dict[str, dict] = {}
_JOBS_LOCK = threading.Lock()
_VIDEO_CONVERT_LOCK = threading.Lock()
ALLOWED_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}


def update_job(job_id: str, **updates) -> None:
    with _JOBS_LOCK:
        if job_id in _JOBS:
            _JOBS[job_id].update(updates)


def make_browser_playable(video_path: Path) -> bool:
    """Transcode the OpenCV MP4 to broadly supported H.264 for inline preview."""
    temporary = video_path.with_name(f"{video_path.stem}_browser_tmp.mp4")
    try:
        import imageio_ffmpeg

        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        result = subprocess.run(
            [
                ffmpeg, "-y", "-i", str(video_path), "-map", "0:v:0", "-an",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "21",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temporary),
            ],
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace",
        )
        if result.returncode != 0 or not temporary.is_file() or temporary.stat().st_size == 0:
            return False
        os.replace(temporary, video_path)
        return True
    except Exception as exc:
        print(f"Could not prepare browser video preview: {exc}", flush=True)
        return False
    finally:
        temporary.unlink(missing_ok=True)


def has_h264_video(video_path: Path) -> bool:
    """Check the MP4 sample description without scanning its large media data."""
    try:
        file_size = video_path.stat().st_size
        with video_path.open("rb") as video_file:
            position = 0
            while position + 8 <= file_size:
                video_file.seek(position)
                header = video_file.read(8)
                if len(header) != 8:
                    return False
                box_size = int.from_bytes(header[:4], "big")
                box_type = header[4:8]
                header_size = 8
                if box_size == 1:
                    extended_size = video_file.read(8)
                    if len(extended_size) != 8:
                        return False
                    box_size = int.from_bytes(extended_size, "big")
                    header_size = 16
                elif box_size == 0:
                    box_size = file_size - position
                if box_size < header_size or position + box_size > file_size:
                    return False
                if box_type == b"moov":
                    if box_size > 64 * 1024 * 1024:
                        return False
                    moov = video_file.read(box_size - header_size)
                    return b"avc1" in moov or b"avc3" in moov
                position += box_size
    except OSError:
        return False
    return False


def run_weight_transfer(job_id: str, mode: str, source: Path, output_name: str,
                        handedness: str, bowling_arm: str,
                        athlete_name: str, slow_factor: int) -> None:
    if mode == "batting":
        role = "batter"
        front_foot = "left" if handedness == "right" else "right"
    else:
        role = "bowler"
        # For the usual bowling action, the front foot is opposite the bowling arm.
        front_foot = "right" if bowling_arm == "left" else "left"

    script_name = ("mark_batter_weight_transfer.py" if mode == "batting"
                   else "mark_bowler_weight_transfer.py")
    script = ROOT / "scripts" / script_name
    output = OUTDIR / output_name
    command = [
        sys.executable, "-u", str(script), str(source), "--role", role,
        "--output", str(output), "--slow-factor", str(slow_factor),
        "--front-foot", front_foot, "--athlete-name", athlete_name,
        "--estimate-profile", "bowling" if mode == "bowling" else "auto",
    ]
    update_job(job_id, active=True, stage="analysis", percent=0,
               message="Loading pose model…")
    log_tail: list[str] = []
    try:
        process = subprocess.Popen(
            command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            clean = line.strip()
            if clean:
                log_tail.append(clean)
                log_tail = log_tail[-12:]
            match = re.search(r"Processed\s+(\d+)/(\d+)", clean)
            if match:
                current, total = map(int, match.groups())
                update_job(
                    job_id,
                    current=current,
                    total=total,
                    percent=min(99, round(100 * current / max(1, total))),
                    message=f"Tracking frame {current} of {total}…",
                )

        return_code = process.wait()
        if return_code != 0:
            detail = "\n".join(log_tail[-5:]) or "Analysis process failed."
            update_job(job_id, active=False, stage="error", error=detail,
                       message="Analysis failed.")
            return
        update_job(job_id, stage="encoding", percent=99,
                   message="Preparing browser-playable video…")
        preview_ready = make_browser_playable(output)
        update_job(job_id, active=False, stage="done", percent=100,
                   message=("Analysis complete." if preview_ready else
                            "Analysis complete. Preview encoding failed; try downloading the video."),
                   video=f"/output/{output_name}")
    except Exception as exc:
        update_job(job_id, active=False, stage="error", error=str(exc),
                   message="Could not run the analysis.")
    finally:
        try:
            source.unlink(missing_ok=True)
        except OSError:
            pass


@app.route("/")
def index():
    return send_from_directory(HERE, "index.html")






@app.route("/style.css")
def stylesheet():
    return send_from_directory(HERE, "style.css", mimetype="text/css")

@app.route("/app.js")
def app_script():
    return send_from_directory(HERE, "app.js", mimetype="application/javascript")


@app.route("/favicon.ico")
def favicon():
    return "", 204


@app.route("/output/<path:name>")
def output_file(name: str):
    safe_path = safe_join(str(OUTDIR), name)
    if safe_path is None:
        abort(404)
    video_path = Path(safe_path)
    if not video_path.is_file():
        abort(404)
    if video_path.suffix.lower() == ".mp4":
        with _VIDEO_CONVERT_LOCK:
            if not has_h264_video(video_path):
                make_browser_playable(video_path)
    return send_from_directory(OUTDIR, name)


@app.errorhandler(413)
def too_large(_error):
    return jsonify({"error": "Video is too large for this local prototype."}), 413


@app.route("/pose-analyse", methods=["POST"])
def pose_analyse():
    mode = request.form.get("mode", "")
    if mode not in {"batting", "bowling"}:
        return jsonify({"error": "Choose batting or side-on bowling."}), 400

    uploaded = request.files.get("video")
    if uploaded is None or not uploaded.filename:
        return jsonify({"error": "Choose a video clip first."}), 400
    safe_name = secure_filename(uploaded.filename)
    extension = Path(safe_name).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        return jsonify({"error": "Use an MP4, MOV, AVI, MKV, or M4V video."}), 400

    handedness = request.form.get("handedness", "right")
    if handedness not in {"right", "left"}:
        handedness = "right"
    bowling_arm = request.form.get("bowling_arm", "left")
    if bowling_arm not in {"right", "left"}:
        bowling_arm = "left"
    slow_factor = request.form.get("slow_factor", "3")
    if slow_factor not in {"1", "2", "3", "4", "5"}:
        slow_factor = "3"
    athlete_name = request.form.get("athlete_name", "").strip()[:28]
    if not athlete_name:
        athlete_name = "Virat Kohli" if mode == "batting" else "Mitchell Starc"

    job_id = uuid.uuid4().hex[:12]
    source = UPLOADS / f"{job_id}_{safe_name}"
    output_name = f"{job_id}_{Path(safe_name).stem}_weight_transfer.mp4"
    uploaded.save(source)
    with _JOBS_LOCK:
        _JOBS[job_id] = {
            "active": True,
            "stage": "queued",
            "percent": 0,
            "current": 0,
            "total": 0,
            "message": "Queued for analysis.",
        }
    worker = threading.Thread(
        target=run_weight_transfer,
        args=(job_id, mode, source, output_name, handedness, bowling_arm,
              athlete_name, int(slow_factor)),
        daemon=True,
    )
    worker.start()
    return jsonify({"job_id": job_id}), 202


@app.route("/pose-progress/<job_id>")
def pose_progress(job_id: str):
    with _JOBS_LOCK:
        state = _JOBS.get(job_id)
        if state is None:
            return jsonify({"error": "Analysis job not found."}), 404
        snapshot = dict(state)
    response = jsonify(snapshot)
    response.headers["Cache-Control"] = "no-store"
    return response


if __name__ == "__main__":
    # Listen on the local network so a phone on the same Wi-Fi can open the app.
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)


