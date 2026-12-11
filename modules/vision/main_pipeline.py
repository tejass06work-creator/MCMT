import argparse
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import cv2
import torch
import yaml
from dotenv import load_dotenv

VISION_ROOT = Path(__file__).resolve().parent
REPO_ROOT = VISION_ROOT.parents[1]

for _p in (str(REPO_ROOT), str(VISION_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

load_dotenv(REPO_ROOT / ".env")

from config.loader import get_api_base_url, resolve_camera_id
from src.detectors.yolo_infer import PersonDetector
from src.extractors.osnet_infer import OSNetExtractor
from src.networking.api_client import BackendClient
from src.trackers.bytetrack_impl import ByteTrackTracker


def load_config(config_path: Optional[str] = None) -> dict:
    if config_path:
        p = Path(config_path)
        if not p.is_file():
            p = VISION_ROOT / config_path
    else:
        p = VISION_ROOT / "config" / "camera_config.yaml"
    with p.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def parse_args():
    parser = argparse.ArgumentParser(description="MCMT Edge Vision Pipeline")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional path to camera_config.yaml",
    )
    parser.add_argument(
        "--camera-id",
        type=str,
        default=None,
        help="Override camera_id (aliases like Cam_01_Classroom_Entrance auto-resolve)",
    )
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help="Override video source: webcam index (0, 1), RTSP URL, or path to .mp4 video",
    )
    parser.add_argument(
        "--backend-url",
        type=str,
        default=None,
        help="Override FastAPI backend endpoint URL or base URL",
    )
    parser.add_argument(
        "--frame-skip",
        type=int,
        default=None,
        help="Process every Nth frame (default from camera_config.yaml)",
    )
    parser.add_argument(
        "--reid-interval",
        type=int,
        default=None,
        help="Extract fresh OSNet vector every N frames per track (default from camera_config.yaml)",
    )
    parser.add_argument(
        "--no-gui",
        "--headless",
        dest="headless",
        action="store_true",
        help="Run headless without OpenCV imshow window",
    )
    parser.add_argument(
        "--base-timestamp",
        type=float,
        default=None,
        help="Optional UTC Unix epoch start timestamp for synchronized offline video playback",
    )
    parser.add_argument(
        "--save-annotated",
        type=str,
        default=None,
        help="Optional path to write an annotated .mp4 playback copy (e.g. logs/cam1_vision.mp4)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)

    cam_cfg = config.get("camera", {})
    model_cfg = config.get("models", {})
    backend_cfg = config.get("backend", {})

    raw_camera_id = (
        args.camera_id
        if args.camera_id is not None
        else cam_cfg.get("camera_id", "Cam_01_Classroom")
    )
    camera_id = resolve_camera_id(raw_camera_id)

    source = args.source if args.source is not None else cam_cfg.get("source", 0)
    env_api_url = os.getenv("MCMT_API_URL") or os.getenv("API_BASE_URL")
    if args.backend_url is not None:
        update_url = args.backend_url
    elif env_api_url and env_api_url.strip():
        update_url = f"{get_api_base_url()}/api/v1/tracking/update"
    else:
        update_url = backend_cfg.get(
            "update_url", f"{get_api_base_url()}/api/v1/tracking/update"
        )

    headless = bool(args.headless or cam_cfg.get("headless", False))
    frame_skip = args.frame_skip if args.frame_skip is not None else cam_cfg.get("frame_skip", 3)
    target_dims = tuple(cam_cfg.get("resize_dims", [640, 640]))
    reid_interval = (
        args.reid_interval
        if args.reid_interval is not None
        else model_cfg.get("reid_interval", 10)
    )

    print(f"[*] Initializing Vision Pipeline for [{camera_id}] (raw={raw_camera_id})...")
    print(
        f"[*] Stream Source: {source} | Frame Skip: {frame_skip} | "
        f"Re-ID Interval: {reid_interval} | Headless: {headless}"
    )
    print(f"[*] Backend Target: {update_url} | CUDA Available: {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    detector = PersonDetector(
        model_path=model_cfg.get("yolo_weights", "weights/yolov8n.pt"),
        conf_thresh=model_cfg.get("confidence_threshold", 0.5),
        iou_thresh=model_cfg.get("nms_threshold", 0.45),
        imgsz=model_cfg.get("imgsz", 640),
        use_fp16=model_cfg.get("half", True),
    )
    tracker = ByteTrackTracker()
    extractor = OSNetExtractor(
        model_name=model_cfg.get("osnet_name", "osnet_x1_0"),
        proj_weights_path=(
            VISION_ROOT / model_cfg["osnet_proj_weights"]
            if model_cfg.get("osnet_proj_weights")
            else None
        ),
        use_fp16=model_cfg.get("half", True),
    )
    client = BackendClient(endpoint_url=update_url)

    # Convert numeric string (e.g., "0" or "1") to integer for OpenCV webcam capture
    if isinstance(source, str) and source.isdigit():
        source = int(source)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[!] Error [{camera_id}]: Could not open video source: {source}")
        client.close()
        return

    is_video_file = isinstance(source, str) and Path(source).is_file()
    video_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if video_fps <= 0.0:
        video_fps = 30.0

    writer = None
    if args.save_annotated:
        out_path = Path(args.save_annotated)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_fps = max(1.0, video_fps / max(1, frame_skip))
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, out_fps, target_dims)

    window_name = f"MCMT - {camera_id}"
    if not headless:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 960, 540)

    track_reid_counter = {}
    track_embedding_cache = {}
    frame_count = 0
    processed_count = 0
    t_proc_start = time.time()

    print(
        f"[*] [{camera_id}] Pipeline running (video_fps={video_fps:.2f}, "
        f"base_ts={args.base_timestamp}). Press 'q' in window (or Ctrl+C in terminal) to exit."
    )

    try:
        while True:
            if is_video_file and (frame_count + 1) % frame_skip != 0:
                if not cap.grab():
                    print(f"[*] [{camera_id}] Video stream ended.")
                    break
                frame_count += 1
                continue

            ret, frame = cap.read()
            if not ret or frame is None:
                print(f"[*] [{camera_id}] Stream ended or frame read failed.")
                break

            frame_idx = frame_count
            frame_count += 1
            if frame_count % frame_skip != 0:
                continue

            processed_count += 1
            resized_frame = cv2.resize(frame, target_dims)
            timestamp = (
                args.base_timestamp + (frame_idx / video_fps)
                if args.base_timestamp is not None
                else time.time()
            )

            results = detector.track(resized_frame)
            active_tracks = tracker.parse_tracks(results)

            for target in active_tracks:
                track_id = target["track_id"]
                bbox = target["bbox"]

                last_seen_frame = track_reid_counter.get(track_id, -reid_interval)
                is_fresh_extraction = False

                if (
                    frame_count - last_seen_frame
                ) >= reid_interval or track_id not in track_embedding_cache:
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
                        appearance_vector=active_vector,
                    )

                if not headless or writer is not None:
                    x1, y1, x2, y2 = bbox
                    cv2.rectangle(resized_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    label = f"{camera_id} | ID: {track_id}"
                    if is_fresh_extraction:
                        label += " [256D]"
                    cv2.putText(
                        resized_frame,
                        label,
                        (x1, max(20, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 0),
                        2,
                    )

            if not headless or writer is not None:
                elapsed = max(0.001, time.time() - t_proc_start)
                proc_fps = processed_count / elapsed
                ts_utc = datetime.fromtimestamp(timestamp, tz=timezone.utc).strftime("%H:%M:%S")
                banner = f"{camera_id} | Tracks: {len(active_tracks)} | Proc FPS: {proc_fps:.1f} | {ts_utc} UTC"
                cv2.rectangle(resized_frame, (0, 0), (target_dims[0], 28), (15, 23, 42), -1)
                cv2.putText(
                    resized_frame,
                    banner,
                    (8, 19),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    (56, 189, 248),
                    1,
                )
                if writer is not None:
                    writer.write(resized_frame)
                if not headless:
                    cv2.imshow(window_name, resized_frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

    except KeyboardInterrupt:
        print(f"\n[*] [{camera_id}] Interrupted by user.")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if not headless:
            cv2.destroyAllWindows()
        client.flush_and_close()
        if torch.cuda.is_available():
            peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
            print(f"[*] [{camera_id}] Peak CUDA VRAM allocated: {peak_mb:.2f} MB")
        print(f"[*] [{camera_id}] Vision Pipeline closed cleanly.")


if __name__ == "__main__":
    main()
