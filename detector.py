"""
detector.py
-----------
Deep learning core for the Traffic Object Detector.

Wraps a YOLOv8 (Ultralytics) model to run object detection on traffic
video files, filters detections down to traffic-relevant classes
(vehicles, pedestrians, traffic lights, etc.), and produces:
  - an annotated output video
  - a frame-by-frame detection log (list of dicts)
  - aggregate counts per class

This module has no Streamlit dependency so it can be reused in any
frontend (CLI, API, notebook, etc.).
"""

from __future__ import annotations

import os
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable, Optional

import cv2
import numpy as np
from ultralytics import YOLO

# ----------------------------------------------------------------------
# Traffic-relevant subset of the 80 COCO classes that YOLOv8 (pretrained
# on COCO) already knows. Using COCO classes means the app works out of
# the box with no custom training required.
# ----------------------------------------------------------------------
TRAFFIC_CLASS_NAMES = {
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "bus",
    "train",
    "truck",
    "traffic light",
    "fire hydrant",
    "stop sign",
}

# Distinct BGR colors per class for annotation overlays
CLASS_COLORS = {
    "person": (0, 215, 255),
    "bicycle": (255, 191, 0),
    "car": (60, 180, 75),
    "motorcycle": (255, 0, 170),
    "bus": (0, 128, 255),
    "train": (128, 0, 128),
    "truck": (0, 0, 255),
    "traffic light": (0, 255, 255),
    "fire hydrant": (180, 105, 255),
    "stop sign": (30, 30, 220),
}
DEFAULT_COLOR = (200, 200, 200)


@dataclass
class DetectionResult:
    """Container for everything produced by a single video run."""

    output_video_path: str
    total_frames: int
    processed_frames: int
    fps: float
    duration_sec: float
    class_counts: dict = field(default_factory=dict)          # unique-track-free raw counts
    per_frame_log: list = field(default_factory=list)          # list of dict rows
    processing_time_sec: float = 0.0


class TrafficObjectDetector:
    """
    Thin, reusable wrapper around an Ultralytics YOLOv8 model, specialized
    for traffic scenes.

    Parameters
    ----------
    model_path : str
        Path to a YOLOv8 .pt weights file, or a model name such as
        "yolov8n.pt" which Ultralytics will auto-download on first use.
    confidence : float
        Minimum confidence threshold to keep a detection.
    iou : float
        IoU threshold used for non-max suppression.
    classes_filter : set[str] | None
        Restrict detections to this set of class names. Defaults to the
        traffic-relevant COCO subset defined in TRAFFIC_CLASS_NAMES.
    device : str
        "cpu", "cuda", or "cuda:0" etc. Ultralytics auto-detects if None.
    """

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        confidence: float = 0.35,
        iou: float = 0.45,
        classes_filter: Optional[set] = None,
        device: Optional[str] = None,
    ):
        self.model_path = model_path
        self.confidence = confidence
        self.iou = iou
        self.classes_filter = classes_filter or TRAFFIC_CLASS_NAMES
        self.device = device

        self.model = YOLO(self.model_path)
        if self.device:
            self.model.to(self.device)

        # Map COCO class ids -> names once, and precompute the id filter
        self.id_to_name = self.model.names  # dict[int, str]
        self.allowed_ids = {
            cid for cid, name in self.id_to_name.items() if name in self.classes_filter
        }

    # ------------------------------------------------------------------
    def process_video(
        self,
        input_path: str,
        output_path: str,
        progress_callback: Optional[Callable[[int, int], None]] = None,
        frame_skip: int = 0,
        max_frames: Optional[int] = None,
    ) -> DetectionResult:
        """
        Run detection over every (or every Nth) frame of a video file and
        write an annotated copy to `output_path`.

        Parameters
        ----------
        input_path : str
            Path to the source video (mp4, avi, mov, etc.)
        output_path : str
            Where the annotated .mp4 should be written.
        progress_callback : callable(current_frame, total_frames) -> None
            Optional hook, called after every processed frame — this is
            what lets the Streamlit frontend drive a live progress bar.
        frame_skip : int
            Process 1 out of every (frame_skip + 1) frames and reuse the
            last known boxes on skipped frames. Speeds up processing on
            long videos at a small cost to smoothness.
        max_frames : int | None
            Optional hard cap for how many frames to process (useful for
            quick previews on very long videos).

        Returns
        -------
        DetectionResult
        """
        if not os.path.exists(input_path):
            raise FileNotFoundError(f"Input video not found: {input_path}")

        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise IOError(f"Could not open video: {input_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if max_frames:
            total_frames = min(total_frames, max_frames)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        class_counts = defaultdict(int)
        per_frame_log = []
        last_boxes = []  # reused when frame_skip > 0

        start_time = time.time()
        frame_idx = 0

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if max_frames and frame_idx >= max_frames:
                break

            do_infer = frame_skip == 0 or (frame_idx % (frame_skip + 1) == 0)

            if do_infer:
                boxes_this_frame = self._infer_frame(frame)
                last_boxes = boxes_this_frame
            else:
                boxes_this_frame = last_boxes

            annotated = self._draw_boxes(frame, boxes_this_frame)
            writer.write(annotated)

            frame_counts = defaultdict(int)
            for b in boxes_this_frame:
                class_counts[b["class_name"]] += 1
                frame_counts[b["class_name"]] += 1

            per_frame_log.append(
                {
                    "frame": frame_idx,
                    "timestamp_sec": round(frame_idx / fps, 2),
                    **frame_counts,
                }
            )

            frame_idx += 1
            if progress_callback:
                progress_callback(frame_idx, total_frames)

        cap.release()
        writer.release()

        processing_time = time.time() - start_time

        return DetectionResult(
            output_video_path=output_path,
            total_frames=total_frames,
            processed_frames=frame_idx,
            fps=fps,
            duration_sec=round(total_frames / fps, 2) if fps else 0.0,
            class_counts=dict(class_counts),
            per_frame_log=per_frame_log,
            processing_time_sec=round(processing_time, 2),
        )

    # ------------------------------------------------------------------
    def _infer_frame(self, frame: np.ndarray) -> list[dict]:
        """Run YOLOv8 on a single BGR frame and return filtered boxes."""
        results = self.model.predict(
            frame,
            conf=self.confidence,
            iou=self.iou,
            classes=list(self.allowed_ids) if self.allowed_ids else None,
            verbose=False,
        )

        boxes_out = []
        if not results:
            return boxes_out

        r = results[0]
        if r.boxes is None:
            return boxes_out

        for box in r.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
            class_name = self.id_to_name.get(cls_id, str(cls_id))

            boxes_out.append(
                {
                    "class_id": cls_id,
                    "class_name": class_name,
                    "confidence": conf,
                    "bbox": (x1, y1, x2, y2),
                }
            )
        return boxes_out

    # ------------------------------------------------------------------
    @staticmethod
    def _draw_boxes(frame: np.ndarray, boxes: list[dict]) -> np.ndarray:
        """Draw bounding boxes + labels onto a copy of the frame."""
        annotated = frame.copy()
        for b in boxes:
            x1, y1, x2, y2 = [int(v) for v in b["bbox"]]
            color = CLASS_COLORS.get(b["class_name"], DEFAULT_COLOR)
            label = f'{b["class_name"]} {b["confidence"]:.2f}'

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            (tw, th), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
            )
            cv2.rectangle(
                annotated,
                (x1, max(0, y1 - th - baseline - 4)),
                (x1 + tw + 4, y1),
                color,
                -1,
            )
            cv2.putText(
                annotated,
                label,
                (x1 + 2, max(th, y1 - baseline - 2)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 0),
                1,
                cv2.LINE_AA,
            )
        return annotated
