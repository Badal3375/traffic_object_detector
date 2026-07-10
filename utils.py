"""
utils.py
--------
Small helper functions shared by the Streamlit frontend:
  - safe temp-file handling for uploaded videos
  - re-encoding output video to H.264 so it plays inline in browsers
    (OpenCV's mp4v codec often isn't browser-compatible)
  - turning a DetectionResult into pandas-friendly summary tables
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import uuid

import pandas as pd


def save_upload_to_temp(uploaded_file, suffix: str = ".mp4") -> str:
    """Persist a Streamlit UploadedFile to a temp path and return it."""
    tmp_dir = tempfile.gettempdir()
    filename = f"traffic_input_{uuid.uuid4().hex}{suffix}"
    path = os.path.join(tmp_dir, filename)
    with open(path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return path


def make_output_path(suffix: str = ".mp4") -> str:
    tmp_dir = tempfile.gettempdir()
    filename = f"traffic_output_{uuid.uuid4().hex}{suffix}"
    return os.path.join(tmp_dir, filename)


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def reencode_for_browser(input_path: str) -> str:
    """
    Re-encode a video to H.264/yuv420p with ffmpeg so Streamlit's <video>
    tag can play it inline. Falls back to the original file untouched if
    ffmpeg isn't installed on the host system.
    """
    if not ffmpeg_available():
        return input_path

    output_path = input_path.replace(".mp4", "_h264.mp4")
    cmd = [
        "ffmpeg",
        "-y",
        "-i", input_path,
        "-vcodec", "libx264",
        "-pix_fmt", "yuv420p",
        "-preset", "fast",
        "-loglevel", "error",
        output_path,
    ]
    try:
        subprocess.run(cmd, check=True)
        return output_path
    except subprocess.CalledProcessError:
        # If re-encoding fails for any reason, fall back to the original
        return input_path


def class_counts_to_dataframe(class_counts: dict) -> pd.DataFrame:
    """Turn {class_name: raw_detection_count} into a sorted DataFrame."""
    if not class_counts:
        return pd.DataFrame(columns=["Class", "Detections"])
    df = pd.DataFrame(
        sorted(class_counts.items(), key=lambda kv: kv[1], reverse=True),
        columns=["Class", "Detections"],
    )
    return df


def per_frame_log_to_dataframe(per_frame_log: list) -> pd.DataFrame:
    """Turn the list-of-dicts frame log into a clean, NaN-free DataFrame."""
    if not per_frame_log:
        return pd.DataFrame()
    df = pd.DataFrame(per_frame_log).fillna(0)
    # Keep frame/timestamp first, class columns after, all counts as ints
    fixed_cols = ["frame", "timestamp_sec"]
    class_cols = [c for c in df.columns if c not in fixed_cols]
    for c in class_cols:
        df[c] = df[c].astype(int)
    return df[fixed_cols + class_cols]


def cleanup_temp_files(*paths: str) -> None:
    for p in paths:
        try:
            if p and os.path.exists(p):
                os.remove(p)
        except OSError:
            pass
