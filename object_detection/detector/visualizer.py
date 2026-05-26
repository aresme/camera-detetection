"""
Visualization module for rendering detection results on frames.
"""

import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .utils import get_color, class_name


@dataclass
class Detection:
    """Represents a single object detection result."""

    bbox: Tuple[float, float, float, float]  # x1, y1, x2, y2
    confidence: float
    class_id: int
    track_id: Optional[int] = None

    @property
    def class_name(self) -> str:
        return class_name(self.class_id)

    @property
    def center(self) -> Tuple[int, int]:
        x1, y1, x2, y2 = self.bbox
        return int((x1 + x2) / 2), int((y1 + y2) / 2)

    @property
    def width(self) -> float:
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> float:
        return self.bbox[3] - self.bbox[1]

    @property
    def area(self) -> float:
        return self.width * self.height


class Visualizer:
    """Renders detection results onto frames with professional styling."""

    def __init__(
        self,
        line_thickness: int = 2,
        show_confidence: bool = True,
        show_class: bool = True,
        show_tracking_id: bool = True,
        show_fps: bool = True,
        show_frame_count: bool = False,
        font_scale: Optional[float] = None,
    ):
        self.line_thickness = line_thickness
        self.show_confidence = show_confidence
        self.show_class = show_class
        self.show_tracking_id = show_tracking_id
        self.show_fps = show_fps
        self.show_frame_count = show_frame_count
        self.font_scale = font_scale

    def _auto_font_scale(self, img_shape: Tuple[int, int, int]) -> float:
        if self.font_scale is not None:
            return self.font_scale
        return max(0.4, min(img_shape[0], img_shape[1]) / 1200)

    def draw_detections(
        self,
        frame: np.ndarray,
        detections: List[Detection],
        fps: Optional[float] = None,
        frame_count: Optional[int] = None,
        inference_ms: Optional[float] = None,
    ) -> np.ndarray:
        annotated = frame.copy()
        font_scale = self._auto_font_scale(annotated.shape)

        for det in detections:
            annotated = self._draw_single_detection(annotated, det, font_scale)

        if self.show_fps and fps is not None:
            annotated = self._draw_fps(annotated, fps, font_scale)

        if self.show_frame_count and frame_count is not None:
            annotated = self._draw_frame_count(annotated, frame_count, font_scale)

        if inference_ms is not None:
            annotated = self._draw_inference_time(annotated, inference_ms, font_scale)

        annotated = self._draw_detection_count(annotated, detections, font_scale)

        return annotated

    def _draw_single_detection(
        self,
        frame: np.ndarray,
        det: Detection,
        font_scale: float,
    ) -> np.ndarray:
        x1, y1, x2, y2 = [int(v) for v in det.bbox]
        color = get_color(det.class_id)
        thickness = self.line_thickness

        # Filled bounding box with alpha blending
        overlay = frame.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, thickness=cv2.FILLED)
        alpha = 0.08
        frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)

        # Solid border
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness=thickness)

        # Build label
        label_parts = []
        if self.show_class:
            label_parts.append(det.class_name)
        if self.show_confidence:
            label_parts.append(f"{det.confidence:.0%}")
        if self.show_tracking_id and det.track_id is not None:
            label_parts.append(f"ID:{det.track_id}")

        label = " ".join(label_parts) if label_parts else ""

        if label:
            frame = self._draw_label(frame, label, x1, y1, color, font_scale)

        # Draw center point for tracked objects
        if det.track_id is not None:
            cx, cy = det.center
            cv2.circle(frame, (cx, cy), 4, color, -1)
            cv2.circle(frame, (cx, cy), 6, (255, 255, 255), 1)

        return frame

    def _draw_label(
        self,
        frame: np.ndarray,
        label: str,
        x: int,
        y: int,
        color: Tuple[int, int, int],
        font_scale: float,
    ) -> np.ndarray:
        font = cv2.FONT_HERSHEY_SIMPLEX
        thickness = max(1, int(font_scale * 2))
        (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, thickness)

        label_y = max(y - text_h - baseline - 4, 0)
        label_x = max(x, 0)

        cv2.rectangle(
            frame,
            (label_x, label_y),
            (label_x + text_w + 4, label_y + text_h + baseline + 4),
            color,
            cv2.FILLED,
        )
        cv2.putText(
            frame,
            label,
            (label_x + 2, label_y + text_h + 2),
            font,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )
        return frame

    def _draw_fps(self, frame: np.ndarray, fps: float, font_scale: float) -> np.ndarray:
        text = f"FPS: {fps:.1f}"
        if fps >= 25:
            color = (0, 255, 0)
        elif fps >= 15:
            color = (0, 255, 255)
        else:
            color = (0, 0, 255)
        return self._draw_hud_text(frame, text, 0, font_scale, color)

    def _draw_frame_count(self, frame: np.ndarray, count: int, font_scale: float) -> np.ndarray:
        text = f"Frame: {count}"
        return self._draw_hud_text(frame, text, 1, font_scale, (200, 200, 200))

    def _draw_inference_time(self, frame: np.ndarray, ms: float, font_scale: float) -> np.ndarray:
        text = f"Inference: {ms:.1f}ms"
        return self._draw_hud_text(frame, text, 2, font_scale, (200, 200, 200))

    def _draw_detection_count(
        self, frame: np.ndarray, detections: List[Detection], font_scale: float
    ) -> np.ndarray:
        text = f"Objects: {len(detections)}"
        return self._draw_hud_text(frame, text, 3, font_scale, (200, 200, 200))

    def _draw_hud_text(
        self,
        frame: np.ndarray,
        text: str,
        row: int,
        font_scale: float,
        color: Tuple[int, int, int],
    ) -> np.ndarray:
        font = cv2.FONT_HERSHEY_SIMPLEX
        thickness = max(1, int(font_scale * 1.5))
        margin = 8
        line_height = int(22 * font_scale / 0.5)

        x = margin
        y = margin + (row + 1) * line_height

        (text_w, text_h), _ = cv2.getTextSize(text, font, font_scale, thickness)
        cv2.rectangle(
            frame,
            (x - 2, y - text_h - 2),
            (x + text_w + 2, y + 4),
            (0, 0, 0),
            cv2.FILLED,
        )
        cv2.putText(frame, text, (x, y), font, font_scale, color, thickness, cv2.LINE_AA)
        return frame