#!/usr/bin/env python3
"""
Professional Object Detection System — CLI Entry Point.

Usage:
    # Webcam (default camera index 0)
    python main.py --source 0

    # Video file
    python main.py --source video.mp4

    # RTSP stream
    python main.py --source rtsp://admin:pass@192.168.1.100:554/stream

    # Single image
    python main.py --source photo.jpg --mode image

    # With tracking
    python main.py --source video.mp4 --track

    # With output saving
    python main.py --source video.mp4 --save --output-dir ./results

    # Benchmark mode
    python main.py --benchmark --iterations 200

    # Custom model and thresholds
    python main.py --source 0 --model yolov8s --conf 0.3 --iou 0.5

    # GPU selection
    python main.py --source 0 --device cuda
    python main.py --source 0 --device cpu
"""

import argparse
import sys
import json
from pathlib import Path

from detector import ObjectDetector, DetectionConfig, ModelType, Device


def parse_args():
    parser = argparse.ArgumentParser(
        description="Professional Object Detection System (YOLOv8)",
        formatter_class=argparse.RawTextHelpFormatter,
    )

    # Input
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Input source: camera index, video file path, or RTSP URL (default: 0)",
    )
    parser.add_argument(
        "--mode",
        choices=["video", "image"],
        default="video",
        help="Detection mode: 'video' for video/stream, 'image' for single image (default: video)",
    )

    # Model
    parser.add_argument(
        "--model",
        choices=[m.name.lower() for m in ModelType],
        default="yolov8n",
        help="YOLOv8 model variant (default: yolov8n)",
    )
    parser.add_argument(
        "--custom-model",
        type=str,
        default=None,
        help="Path to a custom trained YOLO model (overrides --model)",
    )
    parser.add_argument(
        "--device",
        choices=[d.value for d in Device],
        default="cuda",
        help="Compute device (default: cuda, falls back to cpu)",
    )
    parser.add_argument(
        "--no-half",
        action="store_true",
        help="Disable FP16 (half-precision) inference",
    )

    # Detection thresholds
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold (default: 0.25)")
    parser.add_argument("--iou", type=float, default=0.45, help="IoU threshold for NMS (default: 0.45)")
    parser.add_argument("--max-det", type=int, default=300, help="Maximum detections per frame (default: 300)")

    # Class filtering (COCO class IDs, comma-separated)
    parser.add_argument(
        "--classes",
        type=str,
        default=None,
        help="Comma-separated COCO class IDs to detect (e.g., '0,2,5' for person,car,bus)",
    )

    # Tracking
    parser.add_argument("--track", action="store_true", help="Enable object tracking")
    parser.add_argument(
        "--tracker",
        choices=["botsort.yaml", "bytetrack.yaml"],
        default="botsort.yaml",
        help="Tracker type (default: botsort.yaml)",
    )

    # Visualization
    parser.add_argument("--thickness", type=int, default=2, help="Bounding box line thickness (default: 2)")
    parser.add_argument("--no-conf-label", action="store_true", help="Hide confidence in labels")
    parser.add_argument("--no-class-label", action="store_true", help="Hide class name in labels")
    parser.add_argument("--no-fps", action="store_true", help="Hide FPS overlay")
    parser.add_argument("--no-display", action="store_true", help="Do not display window (headless mode)")

    # Output
    parser.add_argument("--save", action="store_true", help="Save output video")
    parser.add_argument("--save-frames", action="store_true", help="Save individual frames")
    parser.add_argument("--output-dir", type=str, default="./output", help="Output directory (default: ./output)")

    # Benchmark
    parser.add_argument("--benchmark", action="store_true", help="Run benchmark instead of detection")
    parser.add_argument("--iterations", type=int, default=100, help="Benchmark iterations (default: 100)")

    # Info
    parser.add_argument("--info", action="store_true", help="Print model info and exit")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose (DEBUG) logging")

    return parser.parse_args()


def build_config(args) -> DetectionConfig:
    """Construct a DetectionConfig from CLI arguments."""
    model_type = ModelType[args.model.upper()]
    device = Device(args.device)

    target_classes = None
    if args.classes:
        target_classes = [int(c.strip()) for c in args.classes.split(",")]

    return DetectionConfig(
        model_type=model_type,
        model_path=args.custom_model,
        device=device,
        confidence_threshold=args.conf,
        iou_threshold=args.iou,
        max_detections=args.max_det,
        half_precision=not args.no_half,
        target_classes=target_classes,
        enable_tracking=args.track,
        tracker_type=args.tracker,
        line_thickness=args.thickness,
        show_confidence=not args.no_conf_label,
        show_class=not args.no_class_label,
        show_fps=not args.no_fps,
        save_output=args.save,
        output_dir=args.output_dir,
        save_frames=args.save_frames,
    )


def main():
    args = parse_args()

    if args.verbose:
        import logging
        logging.getLogger("ObjectDetection").setLevel(logging.DEBUG)

    config = build_config(args)
    detector = ObjectDetector(config)

    # ── Info Mode ──
    if args.info:
        info = detector.model_info()
        print(json.dumps(info, indent=2))
        return

    # ── Benchmark Mode ──
    if args.benchmark:
        stats = detector.benchmark(iterations=args.iterations)
        print(json.dumps(stats, indent=2))
        return

    # ── Parse Source ──
    source = args.source
    try:
        source = int(source)  # Camera index
    except ValueError:
        pass  # It's a file path or URL

    # ── Image Mode ──
    if args.mode == "image":
        annotated, detections = detector.detect_image(source)
        print(f"\nDetected {len(detections)} objects:")
        for d in detections:
            track_str = f" [ID:{d.track_id}]" if d.track_id else ""
            print(f"  - {d.class_name}: {d.confidence:.1%}{track_str} at {d.bbox}")

        if not args.no_display:
            cv2.imshow("Detection Result", annotated)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

        if args.save:
            out_path = Path(args.output_dir)
            out_path.mkdir(parents=True, exist_ok=True)
            out_file = out_path / f"{Path(str(source)).stem}_detected.jpg"
            cv2.imwrite(str(out_file), annotated)
            print(f"Saved to: {out_file}")
        return

    # ── Video / Stream Mode ──
    print(f"\nStarting detection on source: {source}")
    print("Press 'q' to quit.\n")

    display = not args.no_display
    for annotated, detections in detector.detect_video(source, display=display):
        # You can add custom logic here for each frame
        pass

    print("Done.")


if __name__ == "__main__":
    main()