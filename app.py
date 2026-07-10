"""
app.py
------
Streamlit frontend for the Traffic Object Detector.

Lets a user upload a traffic video, runs YOLOv8 detection over it via
detector.TrafficObjectDetector, and displays:
  - the annotated output video
  - summary detection counts (bar chart + table)
  - a per-frame detection timeline
  - a download button for the annotated video

Run with:
    streamlit run app.py
"""

import os
import time

import pandas as pd
import plotly.express as px
import streamlit as st

from detector import TrafficObjectDetector, TRAFFIC_CLASS_NAMES
from utils import (
    save_upload_to_temp,
    make_output_path,
    reencode_for_browser,
    class_counts_to_dataframe,
    per_frame_log_to_dataframe,
    cleanup_temp_files,
)

st.set_page_config(
    page_title="Traffic Object Detector",
    page_icon="🚦",
    layout="wide",
)

MODEL_OPTIONS = {
    "YOLOv8n (fastest, lower accuracy)": "yolov8n.pt",
    "YOLOv8s (balanced)": "yolov8s.pt",
    "YOLOv8m (slower, more accurate)": "yolov8m.pt",
}


# ----------------------------------------------------------------------
# Cache the loaded model so it isn't reloaded on every Streamlit rerun
# ----------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_detector(model_path: str, confidence: float, iou: float, selected_classes: tuple):
    return TrafficObjectDetector(
        model_path=model_path,
        confidence=confidence,
        iou=iou,
        classes_filter=set(selected_classes),
    )


def main():
    st.title("🚦 Traffic Object Detector")
    st.caption(
        "Upload a traffic video and detect vehicles, pedestrians, and traffic "
        "signals using a YOLOv8 deep learning model."
    )

    # ------------------------------------------------------------------
    # Sidebar: model & detection settings
    # ------------------------------------------------------------------
    with st.sidebar:
        st.header("⚙️ Detection Settings")

        model_label = st.selectbox("Model", list(MODEL_OPTIONS.keys()), index=0)
        model_path = MODEL_OPTIONS[model_label]

        confidence = st.slider("Confidence threshold", 0.05, 0.95, 0.35, 0.05)
        iou = st.slider("IoU (NMS) threshold", 0.10, 0.90, 0.45, 0.05)

        st.markdown("**Classes to detect**")
        selected_classes = st.multiselect(
            "Traffic-relevant classes",
            options=sorted(TRAFFIC_CLASS_NAMES),
            default=sorted(TRAFFIC_CLASS_NAMES),
        )

        st.markdown("---")
        st.markdown("**Performance**")
        frame_skip = st.slider(
            "Frame skip (higher = faster, less smooth)", 0, 5, 0, 1
        )
        limit_frames = st.checkbox("Limit to first N frames (quick preview)", value=False)
        max_frames = None
        if limit_frames:
            max_frames = st.number_input("N frames", min_value=10, max_value=2000, value=150, step=10)

        st.markdown("---")
        st.caption("Model runs locally via Ultralytics YOLOv8. First run per model size downloads weights automatically.")

    # ------------------------------------------------------------------
    # Main: video upload
    # ------------------------------------------------------------------
    uploaded_file = st.file_uploader(
        "Upload a traffic video", type=["mp4", "avi", "mov", "mkv"]
    )

    if uploaded_file is None:
        st.info("Upload a video file to get started (mp4, avi, mov, or mkv).")
        return

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Original video")
        st.video(uploaded_file)

    run_clicked = st.button("▶️ Run Detection", type="primary", use_container_width=True)

    if not run_clicked:
        return

    if not selected_classes:
        st.error("Select at least one class to detect in the sidebar.")
        return

    input_path = save_upload_to_temp(uploaded_file, suffix=os.path.splitext(uploaded_file.name)[1] or ".mp4")
    raw_output_path = make_output_path()

    with st.spinner(f"Loading {model_label}..."):
        detector = load_detector(model_path, confidence, iou, tuple(selected_classes))

    progress_bar = st.progress(0, text="Starting detection...")
    status_text = st.empty()
    start = time.time()

    def _on_progress(current, total):
        if total > 0:
            pct = min(current / total, 1.0)
            progress_bar.progress(
                pct, text=f"Processing frame {current}/{total}"
            )

    try:
        result = detector.process_video(
            input_path=input_path,
            output_path=raw_output_path,
            progress_callback=_on_progress,
            frame_skip=frame_skip,
            max_frames=int(max_frames) if max_frames else None,
        )
    except Exception as e:
        st.error(f"Detection failed: {e}")
        cleanup_temp_files(input_path, raw_output_path)
        return

    elapsed = round(time.time() - start, 1)
    progress_bar.progress(1.0, text="Done!")
    status_text.success(
        f"Processed {result.processed_frames} frames in {elapsed}s "
        f"({result.processing_time_sec}s pure inference time)."
    )

    playable_output_path = reencode_for_browser(raw_output_path)

    # ------------------------------------------------------------------
    # Results
    # ------------------------------------------------------------------
    with col_b:
        st.subheader("Annotated output")
        st.video(playable_output_path)
        with open(playable_output_path, "rb") as f:
            st.download_button(
                "⬇️ Download annotated video",
                data=f,
                file_name="traffic_detection_output.mp4",
                mime="video/mp4",
                use_container_width=True,
            )

    st.markdown("---")
    st.subheader("📊 Detection Summary")

    counts_df = class_counts_to_dataframe(result.class_counts)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total detections", int(counts_df["Detections"].sum()) if not counts_df.empty else 0)
    m2.metric("Distinct classes seen", counts_df.shape[0])
    m3.metric("Frames processed", result.processed_frames)
    m4.metric("Video duration", f"{result.duration_sec}s")

    left, right = st.columns([1, 1])
    with left:
        if not counts_df.empty:
            fig = px.bar(
                counts_df,
                x="Class",
                y="Detections",
                color="Class",
                title="Detections by class",
            )
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("No objects detected with the current settings.")
    with right:
        st.dataframe(counts_df, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.subheader("🕒 Per-frame detection timeline")
    frame_df = per_frame_log_to_dataframe(result.per_frame_log)
    if not frame_df.empty:
        class_cols = [c for c in frame_df.columns if c not in ("frame", "timestamp_sec")]
        fig2 = px.line(
            frame_df,
            x="timestamp_sec",
            y=class_cols,
            title="Objects detected per frame over time",
            labels={"timestamp_sec": "Time (s)", "value": "Count", "variable": "Class"},
        )
        st.plotly_chart(fig2, use_container_width=True)

        with st.expander("View raw per-frame data"):
            st.dataframe(frame_df, use_container_width=True, hide_index=True)
            csv = frame_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Download frame log as CSV",
                data=csv,
                file_name="traffic_detection_frame_log.csv",
                mime="text/csv",
            )
    else:
        st.info("No frame data to display.")


if __name__ == "__main__":
    main()
