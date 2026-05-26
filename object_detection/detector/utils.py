"""
Utility functions for the Object Detection System.
"""

import time
import logging
from typing import List, Dict, Tuple, Optional
from contextlib import contextmanager

import cv2
import numpy as np

logger = logging.getLogger("ObjectDetection")


# ─── COCO Class Names ───────────────────────────────────────────────────────

COCO_CLASSES: List[str] = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
    "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
    "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv",
    "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
    "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush",
]

# Distinct colors for visualization (BGR format)
COLORS: List[Tuple[int, int, int]] = [
    (255, 56, 56), (255, 157, 56), (255, 112, 56), (255, 56, 200),
    (56, 255, 56), (56, 255, 200), (56, 200, 255), (56, 56, 255),
    (200, 56, 255), (255, 200, 56), (200, 255, 56), (56, 255, 157),
    (157, 56, 255), (255, 56, 112), (112, 255, 56), (56, 112, 255),
    (255, 56, 157), (157, 255, 56), (56, 157, 255), (255, 112, 157),
]


def get_color(class_id: int) -> Tuple[int, int, int]:
    """Get a consistent color for a given class ID."""
    return COLORS[class_id % len(COLORS)]


def class_name(class_id: int) -> str:
    """Get the COCO class name for a given ID."""
    if 0 <= class_id < len(COCO_CLASSES):
        return COCO_CLASSES[class_id]
    return f"class_{class_id}"


# ─── Timing Utilities ───────────────────────────────────────────────────────

class FPSCounter:
    """Thread-safe FPS counter with exponential moving average."""

    def __init__(self, alpha: float = 0.9):
        self.alpha = alpha
        self._fps: float = 0.0
        self._last_time: float = time.perf_counter()
        self._frame_count: int = 0
        self._initialized: bool = False

    def update(self) -> float:
        """Call once per frame. Returns the current smoothed FPS."""
        now = time.perf_counter()
        dt = now - self._last_time
        self._last_time = now

        if dt > 0:
            instant_fps = 1.0 / dt
            if not self._initialized:
                self._fps = instant_fps
                self._initialized = True
            else:
                self._fps = self.alpha * self._fps + (1 - self.alpha) * instant_fps

        self._frame_count += 1
        return self._fps

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def frame_count(self) -> int:
        return self._frame_count

    def reset(self):
        self._fps = 0.0
        self._last_time = time.perf_counter()
        self._frame_count = 0
        self._initialized = False


@contextmanager
def timer(label: str):
    """Context manager to measure execution time of a code block."""
    start = time.perf_counter()
    yield
    elapsed = time.perf_counter() - start
    logger.debug(f"{label}: {elapsed * 1000:.2f} ms")


# ─── Image Utilities ────────────────────────────────────────────────────────

def letterbox(
    img: np.ndarray,
    new_shape: Tuple[int, int] = (640, 640),
    color: Tuple[int, int, int] = (114, 114, 114),
    auto: bool = True,
    stride: int = 32,
) -> Tuple[np.ndarray, Tuple[float, float], Tuple[int, int]]:
    """
    Resize and pad image while keeping aspect ratio (letterbox).
    Returns the padded image, scale ratio, and padding.
    """
    shape = img.shape[:2]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = (int(round(shape[1] * r)), int(round(shape[0] * r)))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]

    if auto:
        dw, dh = dw % stride, dh % stride

    dw /= 2
    dh /= 2

    if shape[::-1] != new_unpad:
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)

    return img, (r, r), (dw, dh)


def scale_boxes(
    boxes: np.ndarray,
    original_shape: Tuple[int, int],
    new_shape: Tuple[int, int],
) -> np.ndarray:
    """Scale bounding boxes from one image size to another."""
    gain = min(new_shape[0] / original_shape[0], new_shape[1] / original_shape[1])
    pad = (
        (new_shape[1] - original_shape[1] * gain) / 2,
        (new_shape[0] - original_shape[0] * gain) / 2,
    )
    boxes[:, [0, 2]] -= pad[0]
    boxes[:, [1, 3]] -= pad[1]
    boxes[:, :4] /= gain
    return boxes


# ─── Input/Output Utilities ─────────────────────────────────────────────────

def get_video_source(source) -> Tuple[cv2.VideoCapture, dict]:
    """
    Open a video source and return the capture object with metadata.
    Supports: camera index (int), video file path (str), RTSP stream (str).
    """
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video source: {source}")

    metadata = {
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": cap.get(cv2.CAP_PROP_FPS) or 30.0,
        "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    }

    # Set buffer size for real-time streams to reduce latency
    if isinstance(source, int) or (isinstance(source, str) and source.startswith("rtsp")):
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    return cap, metadata


def create_video_writer(
    output_path: str,
    fps: float,
    width: int,
    height: int,
    codec: str = "mp4v",
) -> cv2.VideoWriter:
    """Create a video writer with the specified parameters."""
    fourcc = cv2.VideoWriter_fourcc(*codec)
    return cv2.VideoWriter(output_path, fourcc, fps, (width, height))


def setup_logging(level: int = logging.INFO) -> None:
    """Configure logging for the detection system."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )