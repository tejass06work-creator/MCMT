import argparse
import time
import cv2
import yaml

from src.detectors.yolo_infer import PersonDetector
from src.trackers.bytetrack_impl import ByteTrackTracker
from src.extractors.osnet_infer import OSNetExtractor
from src.networking.api_client import BackendClient


def load_config(config_path: str = "config/camera_config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def parse_args():
    parser = argparse.ArgumentParser(description="MCMT Edge Vision Pipeline")
    parser.add_argument(
        "--camera-id",
        type=str,
        default=None,
        help="Override camera_id (e.g., Cam_01_Entrance or Cam_02_Corridor)"
    )
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help="Override video source: webcam index (0, 1), RTSP URL, or path to .mp4 video"
    )
    parser.add_argument(
        "--backend-url",
        type=str,
        default=None,
        help="Override FastAPI backend endpoint URL"
    )
    parser.add_argument(
        "--no-gui",
        action="store_true",
        help="Run headless without OpenCV imshow window (useful when running 3+ cameras)"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config()

    cam_cfg = config.get("camera", {})
    model_cfg = config.get("models", {})
    backend_cfg = config.get("backend", {})

    # Apply CLI overrides if provided, otherwise fall back to camera_config.yaml
    camera_id = args.camera_id if args.camera_id is not None else cam_cfg.get("camera_id", "Cam_01_Classroom_Entrance")
    source = args.source if args.source is not None else cam_cfg.get("source", 0)
    update_url = args.backend_url if args.backend_url is not None else backend_cfg.get("update_url", "http://localhost:8000/api/v1/tracking/update")

    frame_skip = cam_cfg.get("frame_skip", 3)
    target_dims = tuple(cam_cfg.get("resize_dims", [640, 640]))
    reid_interval = model_cfg.get("reid_interval", 10)

    print(f"[*] Initializing Vision Pipeline for [{camera_id}]...")
    print(f"[*] Stream Source: {source} | Frame Skip: {frame_skip} | Re-ID Interval: {reid_interval}")

    detector = PersonDetector(
        model_path=model_cfg.get("yolo_weights", "yolov8n.pt"),
        conf_thresh=model_cfg.get("confidence_threshold", 0.5),
        iou_thresh=model_cfg.get("nms_threshold", 0.45)
    )
    tracker = ByteTrackTracker()
    extractor = OSNetExtractor(model_name=model_cfg.get("osnet_name", "osnet_x1_0"))
    client = BackendClient(endpoint_url=update_url)

    # Convert numeric string (e.g., "0" or "1") to integer for OpenCV webcam capture
    if isinstance(source, str) and source.isdigit():
        source = int(source)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[!] Error [{camera_id}]: Could not open video source: {source}")
        return

    track_reid_counter = {}
    track_embedding_cache = {}
    frame_count = 0

    print(f"[*] [{camera_id}] Pipeline running. Press 'q' in window (or Ctrl+C in terminal) to exit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print(f"[*] [{camera_id}] Stream ended or frame read failed.")
                break

            frame_count += 1
            if frame_count % frame_skip != 0:
                continue

            resized_frame = cv2.resize(frame, target_dims)
            timestamp = time.time()

            results = detector.track(resized_frame)
            active_tracks = tracker.parse_tracks(results)

            for target in active_tracks:
                track_id = target["track_id"]
                bbox = target["bbox"]

                last_seen_frame = track_reid_counter.get(track_id, -reid_interval)
                is_fresh_extraction = False

                if (frame_count - last_seen_frame) >= reid_interval or track_id not in track_embedding_cache:
                    fresh_vec = extractor.extract(resized_frame, bbox)
                    if fresh_vec is not None:
                        track_embedding_cache[track_id] = fresh_vec
                        track_reid_counter[track_id] = frame_count
                        is_fresh_extraction = True

                active_vector = track_embedding_cache.get(track_id)
                if active_vector is not None:
                    client.send_tracklet(
                        camera_id=camera_id,
                        local_track_id=track_id,
                        timestamp=timestamp,
                        bbox=bbox,
                        appearance_vector=active_vector
                    )

                if not args.no_gui:
                    x1, y1, x2, y2 = bbox
                    cv2.rectangle(resized_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    label = f"{camera_id} | ID: {track_id}"
                    if is_fresh_extraction:
                        label += " [256D]"
                    cv2.putText(resized_frame, label, (x1, max(20, y1 - 10)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            if not args.no_gui:
                cv2.imshow(f"MCMT - {camera_id}", resized_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

    except KeyboardInterrupt:
        print(f"\n[*] [{camera_id}] Interrupted by user.")
    finally:
        cap.release()
        if not args.no_gui:
            cv2.destroyAllWindows()
        client.close()
        print(f"[*] [{camera_id}] Vision Pipeline closed cleanly.")


if __name__ == "__main__":
    main()