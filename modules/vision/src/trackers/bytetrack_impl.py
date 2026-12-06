from typing import List, Dict, Any
from ultralytics.engine.results import Results
import numpy as np


class ByteTrackTracker:
    def __init__(self):
        """
        Extracts and structures active local tracks from Ultralytics tracking results.
        """
        pass

    def parse_tracks(self, results: Results) -> List[Dict[str, Any]]:
        """
        Parses YOLO/ByteTrack results and extracts confirmed local track IDs and bboxes.

        Args:
            results: Ultralytics Results object from model.track(...)

        Returns:
            list of dicts containing track_id, bbox [x1, y1, x2, y2], and conf.
        """
        active_tracks: List[Dict[str, Any]] = []
        boxes = results.boxes

        # Check if boxes and track IDs exist in the current frame
        if boxes is None or boxes.id is None:
            return active_tracks

        # Convert to numpy arrays safely
        xyxy_raw = boxes.xyxy.cpu().numpy() if hasattr(boxes.xyxy, "cpu") else np.asarray(boxes.xyxy)
        ids_raw = boxes.id.cpu().numpy() if hasattr(boxes.id, "cpu") else np.asarray(boxes.id)
        confs_raw = boxes.conf.cpu().numpy() if hasattr(boxes.conf, "cpu") else np.asarray(boxes.conf)

        xyxy = xyxy_raw.astype(int)
        track_ids = ids_raw.astype(int)
        confs = confs_raw.astype(float)

        for bbox, track_id, conf in zip(xyxy, track_ids, confs):
            active_tracks.append({
                "track_id": int(track_id),
                "bbox": [int(coord) for coord in bbox],
                "conf": float(conf)
            })

        return active_tracks