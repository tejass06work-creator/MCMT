import numpy as np
from ultralytics import YOLO


class PersonDetector:
    def __init__(self, model_path: str = "yolov8n.pt", conf_thresh: float = 0.5, iou_thresh: float = 0.45):
        """
        Wrapper around YOLOv8 running integrated ByteTrack for person detection and tracking.
        """
        self.model = YOLO(model_path)
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        # COCO class 0 is 'person'
        self.person_class_id = 0

    def track(self, frame: np.ndarray):
        """
        Runs detection and ByteTrack association on a single frame.

        Args:
            frame: BGR image from OpenCV.

        Returns:
            Ultralytics Results object.
        """
        results = self.model.track(
            source=frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=[self.person_class_id],
            conf=self.conf_thresh,
            iou=self.iou_thresh,
            verbose=False
        )
        return results[0]