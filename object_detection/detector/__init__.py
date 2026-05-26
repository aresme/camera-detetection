"""
Object Detection System — Professional YOLOv8-based detector.
"""

from .core import ObjectDetector
from .config import DetectionConfig, ModelType, Device
from .visualizer import Detection, Visualizer
from .tracker import ObjectTracker
from .utils import COCO_CLASSES, FPSCounter

__version__ = "1.0.0"

__all__ = [
    "ObjectDetector",
    "DetectionConfig",
    "ModelType",
    "Device",
    "Detection",
    "Visualizer",
    "ObjectTracker",
    "COCO_CLASSES",
    "FPSCounter",
]