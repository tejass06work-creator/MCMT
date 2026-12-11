import os
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from ultralytics import YOLO

VISION_ROOT = Path(__file__).resolve().parents[2]


def _resolve_model_path(model_path: str) -> str:
    candidate = Path(model_path)
    if candidate.is_file():
        return str(candidate)
    in_vision = VISION_ROOT / model_path
    if in_vision.is_file():
        return str(in_vision)
    # Allow ultralytics to auto-download into modules/vision/weights/ if relative
    if not candidate.is_absolute():
        target = VISION_ROOT / model_path
        target.parent.mkdir(parents=True, exist_ok=True)
        return str(target)
    return model_path


class PersonDetector:
    def __init__(
        self,
        model_path: str = "weights/yolov8n.pt",
        conf_thresh: float = 0.5,
        iou_thresh: float = 0.45,
        imgsz: int = 640,
        use_fp16: Optional[bool] = None,
    ):
        """
        Wrapper around YOLOv8 running integrated ByteTrack for person detection and tracking.
        """
        resolved_path = Path(_resolve_model_path(model_path)).resolve()
        # Ultralytics strips apostrophes in path strings; load relative to weights dir
        prev_cwd = os.getcwd()
        try:
            resolved_path.parent.mkdir(parents=True, exist_ok=True)
            os.chdir(resolved_path.parent)
            self.model = YOLO(resolved_path.name)
        finally:
            os.chdir(prev_cwd)
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        self.imgsz = imgsz
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.use_fp16 = (
            torch.cuda.is_available()
            if use_fp16 is None
            else (bool(use_fp16) and torch.cuda.is_available())
        )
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
        with torch.inference_mode():
            results = self.model.track(
                source=frame,
                persist=True,
                tracker="bytetrack.yaml",
                classes=[self.person_class_id],
                conf=self.conf_thresh,
                iou=self.iou_thresh,
                imgsz=self.imgsz,
                device=self.device,
                quantize="fp16" if self.use_fp16 else None,
                verbose=False,
            )
        return results[0]
