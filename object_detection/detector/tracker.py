"""
Object tracking module supporting BoT-SORT and ByteTrack.
"""

from typing import List, Optional
from dataclasses import dataclass

from ultralytics.trackers import register_tracker
from ultralytics import YOLO

from .visualizer import Detection


class ObjectTracker:
    """
    Wraps YOLO's built-in tracking functionality.
    Supports BoT-SORT and ByteTrack trackers.
    """

    SUPPORTED_TRACKERS = {"botsort.yaml", "bytetrack.yaml"}

    def __init__(self, tracker_config: str = "botsort.yaml"):
        if tracker_config not in self.SUPPORTED_TRACKERS:
            raise ValueError(
                f"Unsupported tracker: {tracker_config}. "
                f"Choose from: {self.SUPPORTED_TRACKERS}"
            )
        self.tracker_config = tracker_config

    @staticmethod
    def parse_tracking_results(results) -> List[Detection]:
        """
        Parse YOLO tracking results into a list of Detection objects.
        """
        detections = []

        if results.boxes is None or len(results.boxes) == 0:
            return detections

        boxes = results.boxes
        for i in range(len(boxes)):
            bbox = boxes.xyxy[i].cpu().numpy().tolist()
            confidence = float(boxes.conf[i].cpu().numpy())
            class_id = int(boxes.cls[i].cpu().numpy())

            track_id = None
            if boxes.id is not None:
                track_id = int(boxes.id[i].cpu().numpy())

            detections.append(
                Detection(
                    bbox=bbox,
                    confidence=confidence,
                    class_id=class_id,
                    track_id=track_id,
                )
            )

        return detections