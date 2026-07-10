# 🚦 Traffic Object Detector

A Streamlit app that detects traffic-relevant objects (cars, trucks, buses,
motorcycles, bicycles, pedestrians, traffic lights, stop signs) in uploaded
video files using a YOLOv8 deep learning model (Ultralytics).

## Project structure

```
traffic_object_detector/
├── app.py            # Streamlit frontend
├── detector.py        # YOLOv8 deep learning wrapper (framework-agnostic)
├── utils.py            # Video/file helpers used by the frontend
├── requirements.txt
└── README.md
```

`detector.py` has no Streamlit dependency, so `TrafficObjectDetector` can be
reused directly in a script, notebook, or API if you want it outside the
Streamlit UI.

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

YOLOv8 weights (e.g. `yolov8n.pt`) download automatically on first run via
Ultralytics — no manual download needed. First run will need internet access.

(Optional but recommended) Install ffmpeg so output videos re-encode to
H.264 and play inline in the browser:
- macOS: `brew install ffmpeg`
- Ubuntu/Debian: `sudo apt install ffmpeg`
- Windows: https://ffmpeg.org/download.html

## Run

```bash
streamlit run app.py
```

Then open the URL Streamlit prints (usually http://localhost:8501).

## Usage

1. Upload a traffic video (mp4, avi, mov, mkv).
2. In the sidebar, pick a model size, confidence/IoU thresholds, and which
   classes to detect.
3. Click **Run Detection**.
4. View the annotated video, class-count bar chart, and per-frame timeline.
   Download the annotated video or the frame-by-frame CSV log.

## Model options

| Model | Speed | Accuracy |
|---|---|---|
| yolov8n.pt | Fastest | Lowest |
| yolov8s.pt | Balanced | Balanced |
| yolov8m.pt | Slower | Highest |

These are pretrained on COCO, so no custom training is required — the app
just filters COCO's 80 classes down to the traffic-relevant subset defined
in `detector.TRAFFIC_CLASS_NAMES`.

## Notes

- Runs on CPU by default; if you have a CUDA GPU + the right PyTorch build,
  pass `device="cuda"` when constructing `TrafficObjectDetector` for much
  faster inference.
- Use the "Frame skip" and "Limit to first N frames" sidebar controls to
  speed up iteration on long videos.
