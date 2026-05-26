"""
Core object detection engine built on Ultralytics YOLOv8.
Optimized for speed with FP16 inference, warmup, and batch support.
"""

import time
import logging
from pathlib import Path
from typing import List, Optional, Union, Generator, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from .config import DetectionConfig, Device, ModelType
from .visualizer import Visualizer, Detection
from .tracker import ObjectTracker
from .utils import (
    FPSCounter,
    get_video_source,
    create_video_writer,
    setup_logging,
    timer,
)

logger = logging.getLogger("ObjectDetection")


class ObjectDetector:
    """
    Professional real-time object detection system.

    Features:
        - YOLOv8 inference with FP16 acceleration
        - Multi-source input (images, video, webcam, RTSP)
        - Built-in object tracking (BoT-SORT / ByteTrack)
        - Real-time visualization with HUD overlay
        - Video and frame export
        - Per-frame detection result access

    Usage:
        config = DetectionConfig(model_type=ModelType.YOLOV8N)
        detector = ObjectDetector(config)

        for frame, detections in detector.detect_video("camera.mp4"):
            # frame: annotated numpy array (BGR)
            # detections: List[Detection]
            cv2.imshow("Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    """

    def __init__(self, config: Optional[DetectionConfig] = None):
        self.config = config or DetectionConfig()
        setup_logging()

        # Resolve device
        self._resolve_device()

        # Load model
        self.model = self._load_model()

        # Initialize visualizer
        self.visualizer = Visualizer(
            line_thickness=self.config.line_thickness,
            show_confidence=self.config.show_confidence,
            show_class=self.config.show_class,
            show_tracking_id=self.config.show_tracking_id,
            show_fps=self.config.show_fps,
            show_frame_count=self.config.show_frame_count,
        )

        # Initialize tracker if enabled
        self.tracker = None
        if self.config.enable_tracking:
            self.tracker = ObjectTracker(self.config.tracker_type)

        # FPS counter
        self.fps_counter = FPSCounter()

        # Warmup
        self._warmup()

        logger.info(
            f"ObjectDetector initialized | Model: {self.config.model_type.value} | "
            f"Device: {self.config.device.value} | FP16: {self.config.half_precision}"
        )

    def _resolve_device(self):
        """Auto-select best available device if CUDA is requested but unavailable."""
        if self.config.device == Device.CUDA and not torch.cuda.is_available():
            logger.warning("CUDA requested but not available. Falling back to CPU.")
            self.config.device = Device.CPU
        elif self.config.device == Device.MPS and not torch.backends.mps.is_available():
            logger.warning("MPS requested but not available. Falling back to CPU.")
            self.config.device = Device.CPU

    def _load_model(self) -> YOLO:
        """Load the YOLO model from path or model type."""
        model_source = self.config.model_path or self.config.model_type.value
        logger.info(f"Loading model: {model_source}")
        model = YOLO(model_source)
        return model

    def _warmup(self):
        """Run warmup inference to stabilize GPU timings."""
        logger.info(f"Warming up model ({self.config.warmup_iterations} iterations)...")
        dummy = np.zeros((*self.config.input_size, 3), dtype=np.uint8)
        for i in range(self.config.warmup_iterations):
            self.model.predict(
                dummy,
                device=self.config.device.value,
                half=self.config.half_precision,
                verbose=False,
            )
        logger.info("Warmup complete.")

    # ─── Image Detection ─────────────────────────────────────────────────

    def detect_image(
        self,
        image: Union[str, np.ndarray, Path],
    ) -> Tuple[np.ndarray, List[Detection]]:
        """
        Detect objects in a single image.

        Args:
            image: File path or numpy array (BGR).

        Returns:
            Tuple of (annotated_image, list_of_detections).
        """
        if isinstance(image, (str, Path)):
            image = cv2.imread(str(image))
            if image is None:
                raise FileNotFoundError(f"Cannot read image: {image}")

        start = time.perf_counter()
        results = self.model.predict(
            image,
            conf=self.config.confidence_threshold,
            iou=self.config.iou_threshold,
            max_det=self.config.max_detections,
            agnostic_nms=self.config.agnostic_nms,
            device=self.config.device.value,
            half=self.config.half_precision,
            classes=self.config.target_classes,
            verbose=False,
        )
        inference_ms = (time.perf_counter() - start) * 1000

        detections = self._parse_results(results[0])
        annotated = self.visualizer.draw_detections(
            image, detections, inference_ms=inference_ms
        )

        logger.debug(f"Detected {len(detections)} objects in {inference_ms:.1f}ms")
        return annotated, detections

    def detect_images(
        self,
        images: List[Union[str, np.ndarray, Path]],
    ) -> List[Tuple[np.ndarray, List[Detection]]]:
        """
        Batch detection on multiple images for improved throughput.

        Args:
            images: List of file paths or numpy arrays.

        Returns:
            List of (annotated_image, detections) tuples.
        """
        loaded = []
        for img in images:
            if isinstance(img, (str, Path)):
                arr = cv2.imread(str(img))
                if arr is None:
                    raise FileNotFoundError(f"Cannot read image: {img}")
                loaded.append(arr)
            else:
                loaded.append(img)

        start = time.perf_counter()
        results = self.model.predict(
            loaded,
            conf=self.config.confidence_threshold,
            iou=self.config.iou_threshold,
            max_det=self.config.max_detections,
            device=self.config.device.value,
            half=self.config.half_precision,
            classes=self.config.target_classes,
            verbose=False,
            batch=len(loaded),
        )
        inference_ms = (time.perf_counter() - start) * 1000

        outputs = []
        for img, result in zip(loaded, results):
            dets = self._parse_results(result)
            annotated = self.visualizer.draw_detections(img, dets, inference_ms=inference_ms)
            outputs.append((annotated, dets))

        return outputs

    # ─── Video / Stream Detection ────────────────────────────────────────

    def detect_video(
        self,
        source: Union[str, int],
        display: bool = True,
        quit_key: str = "q",
    ) -> Generator[Tuple[np.ndarray, List[Detection]], None, None]:
        """
        Generator that yields (annotated_frame, detections) for each frame.

        Args:
            source: Video file path, camera index, or RTSP URL.
            display: Whether to show the window (requires GUI).
            quit_key: Key to stop the stream (only if display=True).

        Yields:
            Tuple of (annotated_frame_BGR, list_of_detections).
        """
        cap, meta = get_video_source(source)
        writer = None

        if self.config.save_output:
            output_path = Path(self.config.output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            filename = (
                f"output_{int(time.time())}.mp4"
                if isinstance(source, int)
                else output_path / f"{Path(source).stem}_detected.mp4"
            )
            writer = create_video_writer(
                str(filename),
                meta["fps"],
                meta["width"],
                meta["height"],
                self.config.output_format,
            )

        frame_idx = 0

        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                start = time.perf_counter()

                # Run detection (or tracking)
                if self.config.enable_tracking:
                    results = self.model.track(
                        frame,
                        conf=self.config.confidence_threshold,
                        iou=self.config.iou_threshold,
                        max_det=self.config.max_detections,
                        device=self.config.device.value,
                        half=self.config.half_precision,
                        classes=self.config.target_classes,
                        tracker=self.config.tracker_type,
                        persist=True,
                        verbose=False,
                    )
                    detections = ObjectTracker.parse_tracking_results(results[0])
                else:
                    results = self.model.predict(
                        frame,
                        conf=self.config.confidence_threshold,
                        iou=self.config.iou_threshold,
                        max_det=self.config.max_detections,
                        device=self.config.device.value,
                        half=self.config.half_precision,
                        classes=self.config.target_classes,
                        verbose=False,
                    )
                    detections = self._parse_results(results[0])

                inference_ms = (time.perf_counter() - start) * 1000
                fps = self.fps_counter.update()

                # Annotate frame
                annotated = self.visualizer.draw_detections(
                    frame,
                    detections,
                    fps=fps,
                    frame_count=frame_idx,
                    inference_ms=inference_ms,
                )

                # Save output
                if writer is not None:
                    writer.write(annotated)

                if self.config.save_frames:
                    frames_dir = Path(self.config.output_dir) / "frames"
                    frames_dir.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(frames_dir / f"frame_{frame_idx:06d}.jpg"), annotated)

                # Display
                if display:
                    cv2.imshow("Object Detection", annotated)
                    if cv2.waitKey(1) & 0xFF == ord(quit_key):
                        logger.info(f"Quit key '{quit_key}' pressed. Stopping.")
                        break

                frame_idx += 1
                yield annotated, detections

        except KeyboardInterrupt:
            logger.info("Interrupted by user.")
        finally:
            cap.release()
            if writer is not None:
                writer.release()
            if display:
                cv2.destroyAllWindows()
            logger.info(
                f"Video processing complete. {frame_idx} frames processed. "
                f"Average FPS: {self.fps_counter.fps:.1f}"
            )

    # ─── Result Parsing ──────────────────────────────────────────────────

    def _parse_results(self, result) -> List[Detection]:
        """Parse YOLO detection results into Detection objects."""
        detections = []

        if result.boxes is None or len(result.boxes) == 0:
            return detections

        boxes = result.boxes
        for i in range(len(boxes)):
            bbox = boxes.xyxy[i].cpu().numpy().flatten().tolist()
            confidence = float(boxes.conf[i].cpu().numpy())
            class_id = int(boxes.cls[i].cpu().numpy())

            detections.append(
                Detection(
                    bbox=bbox,
                    confidence=confidence,
                    class_id=class_id,
                )
            )

        return detections

    # ─── Model Info ──────────────────────────────────────────────────────

    def model_info(self) -> dict:
        """Return model metadata and configuration info."""
        info = {
            "model": self.config.model_type.value,
            "device": self.config.device.value,
            "half_precision": self.config.half_precision,
            "confidence_threshold": self.config.confidence_threshold,
            "iou_threshold": self.config.iou_threshold,
            "input_size": self.config.input_size,
            "tracking_enabled": self.config.enable_tracking,
            "target_classes": self.config.target_classes,
        }

        if self.config.device == Device.CUDA and torch.cuda.is_available():
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["gpu_memory_gb"] = torch.cuda.get_device_properties(0).total_mem / 1e9

        return info

    def benchmark(self, image: Union[str, np.ndarray] = None, iterations: int = 100) -> dict:
        """
        Run a benchmark on the current model and return performance stats.

        Args:
            image: Test image (uses a dummy if None).
            iterations: Number of inference iterations.

        Returns:
            Dictionary with mean, min, max, p50, p95, p99 latency in ms.
        """
        if image is None:
            image = np.random.randint(0, 255, (*self.config.input_size, 3), dtype=np.uint8)
        elif isinstance(image, (str, Path)):
            image = cv2.imread(str(image))

        latencies = []
        for _ in range(iterations):
            start = time.perf_counter()
            self.model.predict(
                image,
                conf=self.config.confidence_threshold,
                device=self.config.device.value,
                half=self.config.half_precision,
                verbose=False,
            )
            latencies.append((time.perf_counter() - start) * 1000)

        latencies.sort()
        stats = {
            "iterations": iterations,
            "mean_ms": np.mean(latencies),
            "min_ms": latencies[0],
            "max_ms": latencies[-1],
            "p50_ms": latencies[int(len(latencies) * 0.50)],
            "p95_ms": latencies[int(len(latencies) * 0.95)],
            "p99_ms": latencies[int(len(latencies) * 0.99)],
            "mean_fps": 1000.0 / np.mean(latencies),
        }

        logger.info(
            f"Benchmark ({iterations} iters): "
            f"mean={stats['mean_ms']:.1f}ms, "
            f"p95={stats['p95_ms']:.1f}ms, "
            f"FPS={stats['mean_fps']:.1f}"
        )
        return stats