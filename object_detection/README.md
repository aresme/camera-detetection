🎯 Professional Object Detection System
A high-performance, production-ready object detection system built on YOLOv8 with support for images, video, webcam, RTSP streams, and object tracking.

Features
⚡ YOLOv8 inference with FP16 (half-precision) acceleration
🎥 Multi-source input: images, video files, webcam, RTSP streams
🔍 Object tracking via BoT-SORT or ByteTrack
🖥️ Real-time visualization with HUD overlay (FPS, inference time, object count)
💾 Video and frame export
📊 Built-in benchmarking with percentile statistics
🎛️ Full CLI with extensive configuration options
🧩 Clean, modular Python architecture
Quick Start
# Install dependenciespip install -r requirements.txt# Run on webcam (press 'q' to quit)python main.py --source 0# Run on a video filepython main.py --source video.mp4# Run with a larger model and trackingpython main.py --source video.mp4 --model yolov8s --track# Detect only persons and cars (COCO class 0=person, 2=car)python main.py --source 0 --classes 0,2# Save output videopython main.py --source video.mp4 --save --output-dir ./results# Run benchmarkpython main.py --benchmark --iterations 200# Single imagepython main.py --source photo.jpg --mode image
Python API
from detector import ObjectDetector, DetectionConfig, ModelType, Device

# Configure
config = DetectionConfig(
    model_type=ModelType.YOLOV8S,
    device=Device.CUDA,
    confidence_threshold=0.3,
    enable_tracking=True,
)

# Initialize
detector = ObjectDetector(config)

# Single image
annotated, detections = detector.detect_image("photo.jpg")
for det in detections:
    print(f"{det.class_name}: {det.confidence:.1%} at {det.bbox}")

# Video stream
for frame, detections in detector.detect_video("video.mp4"):
    for det in detections:
        if det.track_id is not None:
            print(f"Tracking ID {det.track_id}: {det.class_name}")
    # Custom processing per frame...

# Benchmark
stats = detector.benchmark(iterations=100)
print(f"Mean FPS: {stats['mean_fps']:.1f}")
Model Comparison
Model
Size (MB)
COCO mAP
Speed (T4)
YOLOv8n	6.3	37.3	~80 FPS
YOLOv8s	22.7	44.9	~50 FPS
YOLOv8m	52.0	50.2	~30 FPS
YOLOv8l	87.7	52.9	~20 FPS
YOLOv8x	136.7	53.9	~15 FPS
Architecture
text

detector/
├── config.py       → Dataclass-based configuration
├── core.py         → ObjectDetector engine (YOLOv8)
├── tracker.py      → BoT-SORT / ByteTrack wrapper
├── visualizer.py   → Detection rendering + HUD
├── utils.py        → COCO classes, FPS counter, helpers
└── __init__.py     → Public API exports
text 

---

## How to Run

```bash
# 1. Create virtual environment
python -m venv venv
source venv/bin/activate   # Linux/Mac
# venv\Scripts\activate    # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run on webcam
python main.py --source 0

# 4. Run on video with tracking + save
python main.py --source traffic.mp4 --model yolov8s --track --save
Aspect
Choice
Why
Model	Ultralytics YOLOv8	Fastest SOTA detector, clean Python API
Precision	FP16 by default	~2× speedup on GPU with minimal accuracy loss
Warmup	3 dummy iterations	Stabilizes GPU memory allocation & timing
FPS Counter	Exponential Moving Average	Smooth, responsive, no flickering
Tracking	BoT-SORT / ByteTrack via Ultralytics	Industry-proven, no extra deps
Architecture	Composition over inheritance	Visualizer, Tracker, FPSCounter are pluggable
CLI	argparse with full flag coverage	Production-friendly, scriptable



