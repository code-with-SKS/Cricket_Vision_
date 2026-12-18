from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

import imageio_ffmpeg
import streamlit as st


ROOT = Path(__file__).resolve().parent
MODEL_URL = "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n-pose.pt"
VIDEO_TYPES = ["mp4", "mov", "avi", "mkv", "m4v"]


@st.cache_resource(show_spinner=False)
def ensure_pose_model() -> str:
    model_path = Path(tempfile.gettempdir()) / "cricket_vision_models" / "yolov8n-pose.pt"
    if model_path.is_file() and model_path.stat().st_size > 1_000_000:
        return str(model_path)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = model_path.with_suffix(".download")
    try:
        urllib.request.urlretrieve(MODEL_URL, partial_path)
        if partial_path.stat().st_size < 1_000_000:
            raise RuntimeError("The pose model download was incomplete.")
        partial_path.replace(model_path)
    finally:
        partial_path.unlink(missing_ok=True)
    return str(model_path)


def encode_browser_video(source: Path) -> Path:
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    converted = source.with_name(f"{source.stem}_browser.mp4")
    result = subprocess.run(
        [
            ffmpeg, "-y", "-i", str(source), "-map", "0:v:0", "-an",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(converted),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode or not converted.is_file() or converted.stat().st_size == 0:
        detail = result.stderr[-1200:] if result.stderr else "No encoder output was produced."
        raise RuntimeError(f"Could not prepare the video for browser playback. {detail}")
    return converted


def make_command(mode: str, source: Path, destination: Path, model: str,
                 athlete: str, slowdown: float, handedness: str,
                 bowling_arm: str) -> list[str]:
    if mode == "Batting":
        script = ROOT / "scripts" / "mark_batter_weight_transfer.py"
        front_foot = "left" if handedness == "Right-handed" else "right"
        profile = "auto"
        role = "batter"
    else:
        script = ROOT / "scripts" / "mark_bowler_weight_transfer.py"
        front_foot = "right" if bowling_arm == "Left-arm" else "left"
        profile = "bowling"
        role = "bowler"

    return [
        sys.executable, "-u", str(script), str(source),
        "--role", role,
        "--output", str(destination),
        "--slow-factor", str(slowdown),
        "--front-foot", front_foot,
        "--athlete-name", athlete.strip(),
        "--estimate-profile", profile,
        "--model", model,
    ]


def analyse(mode: str, uploaded, athlete: str, slowdown: float,
            handedness: str, bowling_arm: str) -> bytes:
    with tempfile.TemporaryDirectory(prefix="cricket_vision_") as temp_dir:
        work = Path(temp_dir)
        suffix = Path(uploaded.name).suffix.lower()
        source = work / f"input{suffix}"
        destination = work / "analysis.mp4"
        source.write_bytes(uploaded.getbuffer())
        model = ensure_pose_model()
        command = make_command(mode, source, destination, model, athlete,
                               slowdown, handedness, bowling_arm)
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(ROOT) + os.pathsep + environment.get("PYTHONPATH", "")

        process = subprocess.Popen(
            command,
            cwd=ROOT,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        progress = st.progress(0, text="Starting pose analysis…")
        log_box = st.empty()
        recent_lines: list[str] = []
        frame_pattern = re.compile(r"Processed\s+(\d+)/(\d+)")
        assert process.stdout is not None
        for line in process.stdout:
            line = line.strip()
            if not line:
                continue
            recent_lines.append(line)
            recent_lines = recent_lines[-8:]
            match = frame_pattern.search(line)
            if match:
                current, total = (int(value) for value in match.groups())
                percent = min(99, round(current * 100 / max(total, 1)))
                progress.progress(percent, text=f"Tracking frame {current} of {total}…")
            else:
                log_box.caption(line[-180:])

        return_code = process.wait()
        if return_code != 0:
            raise RuntimeError("Analysis failed:\n" + "\n".join(recent_lines[-5:]))
        if not destination.is_file() or destination.stat().st_size == 0:
            raise RuntimeError("Analysis ended without producing a video.")

        progress.progress(99, text="Preparing browser video…")
        browser_video = encode_browser_video(destination)
        result = browser_video.read_bytes()
        progress.progress(100, text="Analysis complete.")
        log_box.empty()
        return result


st.set_page_config(page_title="Cricket Vision", page_icon="🏏", layout="wide")
st.title("Cricket Vision")
st.caption("Batting and bowling movement analysis · video processing runs on this web app's server")

with st.form("analysis_form"):
    mode = st.radio("Choose analysis", ["Batting", "Bowling"], horizontal=True)
    uploaded_video = st.file_uploader("Upload a short clip", type=VIDEO_TYPES)
    athlete_name = st.text_input("Athlete name", placeholder="Optional")
    option_a, option_b = st.columns(2)
    with option_a:
        if mode == "Batting":
            handedness = st.selectbox("Batter handedness", ["Right-handed", "Left-handed"])
            bowling_arm = "Right-arm"
        else:
            bowling_arm = st.selectbox("Bowling arm", ["Right-arm", "Left-arm"])
            handedness = "Right-handed"
    with option_b:
        slowdown = st.slider("Slow-motion output", min_value=1.0, max_value=5.0,
                             value=3.0, step=0.5, format="%.1fx")
    submit = st.form_submit_button("Analyse clip", type="primary", use_container_width=True)

if submit:
    st.session_state.pop("analysis_video", None)
    if uploaded_video is None:
        st.error("Choose a video clip first.")
    elif not athlete_name.strip():
        athlete_name = Path(uploaded_video.name).stem.replace("_", " ").replace("-", " ").title()
    if uploaded_video is not None:
        try:
            with st.spinner("Loading the pose model and analysing the clip…"):
                st.session_state["analysis_video"] = analyse(
                    mode, uploaded_video, athlete_name, slowdown,
                    handedness, bowling_arm,
                )
        except Exception as exc:
            st.error(str(exc))

result_video = st.session_state.get("analysis_video")
if result_video:
    st.subheader("Analysis output")
    st.video(result_video)
    st.download_button(
        "Download analysed video",
        data=result_video,
        file_name="cricket_vision_analysis.mp4",
        mime="video/mp4",
        use_container_width=True,
    )

st.caption("Use a short, clear side-on clip with the full athlete visible. Estimates are 2-D video approximations, not measured force or calibrated speed.")
