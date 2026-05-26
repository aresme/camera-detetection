# Object Detection

A modular Python object detection project built around YOLOv8.

## Features

- YOLOv8 inference with CPU/GPU support
- Image, video, webcam, and RTSP stream input
- Optional object tracking with BoT-SORT / ByteTrack
- Real-time rendering, FPS, inference timing, and HUD overlay
- CLI-driven workflow with configuration options
- Python API for custom integration

## Quick Start

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r object_detection/requirements.txt
cd object_detection
python main.py --source 0
```

### Example commands

```bash
python main.py --source video.mp4
python main.py --source 0 --model yolov8s --track
python main.py --source video.mp4 --save --output-dir ./results
python main.py --benchmark --iterations 200
python main.py --source photo.jpg --mode image
```

## Python API

```python
from detector import ObjectDetector, DetectionConfig, ModelType, Device

config = DetectionConfig(
    model_type=ModelType.YOLOV8S,
    device=Device.CUDA,
    confidence_threshold=0.3,
    enable_tracking=True,
)

detector = ObjectDetector(config)
annotated, detections = detector.detect_image("photo.jpg")
for det in detections:
    print(f"{det.class_name}: {det.confidence:.1%} at {det.bbox}")
```

## Project Structure

- `object_detection/main.py` — entry point and CLI
- `object_detection/detector/` — detection engine, tracker, visualizer, utilities
- `object_detection/requirements.txt` — Python dependencies
- `object_detection/yolov8n.pt` / `object_detection/yolov8s.pt` — model weights (not tracked in Git by default)

## Notes

- Model weights are large and may be excluded from GitHub pushes.
- Use `--source 0` for webcam input and `--source <video>` for video files.
- If using GPU, ensure the proper CUDA environment is installed.
