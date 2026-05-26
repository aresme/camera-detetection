"""
Configuration module for the Object Detection System.
Supports YAML-based and programmatic configuration.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple
from enum import Enum


class ModelType(Enum):
    """Supported YOLO model variants."""
    YOLOV8N = "yolov8n.pt"
    YOLOV8S = "yolov8s.pt"
    YOLOV8M = "yolov8m.pt"
    YOLOV8L = "yolov8l.pt"
    YOLOV8X = "yolov8x.pt"


class Device(Enum):
    """Supported compute devices."""
    CPU = "cpu"
    CUDA = "cuda"
    MPS = "mps"


@dataclass
class DetectionConfig:
    """Core detection configuration."""

    # Model settings
    model_type: ModelType = ModelType.YOLOV8N
    model_path: Optional[str] = None  # Override with custom model path
    device: Device = Device.CUDA

    # Detection thresholds
    confidence_threshold: float = 0.25
    iou_threshold: float = 0.45
    max_detections: int = 300
    agnostic_nms: bool = False

    # Input settings
    input_size: Tuple[int, int] = (640, 640)
    half_precision: bool = True  # FP16 inference

    # Class filtering (None = all classes, list = specific COCO class IDs)
    target_classes: Optional[List[int]] = None

    # Tracker settings
    enable_tracking: bool = False
    tracker_type: str = "botsort.yaml"  # or "bytetrack.yaml"

    # Performance settings
    warmup_iterations: int = 3
    batch_size: int = 1

    # Visualization
    line_thickness: int = 2
    show_confidence: bool = True
    show_class: bool = True
    show_tracking_id: bool = True
    show_fps: bool = True
    show_frame_count: bool = False

    # Output
    save_output: bool = False
    output_dir: str = "./output"
    output_format: str = "mp4v"  # fourcc codec
    save_frames: bool = False

    def __post_init__(self):
        if self.confidence_threshold < 0 or self.confidence_threshold > 1:
            raise ValueError("Confidence threshold must be between 0 and 1")
        if self.iou_threshold < 0 or self.iou_threshold > 1:
            raise ValueError("IoU threshold must be between 0 and 1")

    @classmethod
    def from_yaml(cls, path: str) -> "DetectionConfig":
        """Load configuration from a YAML file."""
        import yaml
        with open(path, "r") as f:
            data = yaml.safe_load(f)
        return cls(**data)

    def to_yaml(self, path: str) -> None:
        """Save configuration to a YAML file."""
        import yaml
        from dataclasses import asdict
        data = asdict(self)
        with open(path, "w") as f:
            yaml.dump(data, f, default_flow_style=False)