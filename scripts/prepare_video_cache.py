"""Build lightweight 720p cached .mp4 copies in logs/cache/ preserving exact duration."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2

REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CLIPS = [
    ("Cam_01_Classroom", "Cam_1_Classroom.MOV", 5),
    ("Cam_02_Corridor", "Cam_2_Corridor.MOV", 5),
    ("Cam_03_Elevator", "Cam_3_Elevator.MOV", 3),
]


def ensure_cached_videos(
    video_dir: Path,
    cache_dir: Path | None = None,
    target_size: tuple[int, int] = (1280, 720),
    force: bool = False,
) -> dict[str, dict]:
    cache_root = cache_dir or (REPO_ROOT / "logs" / "cache")
    cache_root.mkdir(parents=True, exist_ok=True)
    manifest_path = cache_root / "manifest.json"

    results: dict[str, dict] = {}
    for cam_id, filename, step in DEFAULT_CLIPS:
        src = video_dir / filename
        if not src.is_file():
            raise FileNotFoundError(f"Missing video file: {src}")

        dst = cache_root / f"{cam_id}.mp4"
        if dst.is_file() and not force:
            cap_check = cv2.VideoCapture(str(dst))
            ok = cap_check.isOpened()
            n_cached = int(cap_check.get(cv2.CAP_PROP_FRAME_COUNT))
            fps_cached = float(cap_check.get(cv2.CAP_PROP_FPS) or 0.0)
            cap_check.release()
            if ok and n_cached > 10 and fps_cached > 0.0:
                results[cam_id] = {
                    "source": str(src),
                    "cached_path": str(dst),
                    "duration_sec": n_cached / fps_cached,
                    "fps": fps_cached,
                    "frames": n_cached,
                    "reused": True,
                }
                continue

        cap = cv2.VideoCapture(str(src))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open {src}")
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if raw_fps <= 0.0:
            raw_fps = 30.0
        total_raw = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        out_fps = raw_fps / float(step)
        writer = cv2.VideoWriter(
            str(dst),
            cv2.VideoWriter_fourcc(*"mp4v"),
            out_fps,
            target_size,
        )

        t0 = time.time()
        idx = 0
        written = 0
        try:
            while True:
                if idx % step != 0:
                    if not cap.grab():
                        break
                    idx += 1
                    continue
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                resized = cv2.resize(frame, target_size)
                writer.write(resized)
                written += 1
                idx += 1
        finally:
            cap.release()
            writer.release()

        dur = written / out_fps if out_fps > 0 else (total_raw / raw_fps)
        print(
            f"[cache] Built {dst.name}: {written} frames @ {out_fps:.2f} fps "
            f"(dur={dur:.2f}s) in {time.time() - t0:.1f}s",
            flush=True,
        )
        results[cam_id] = {
            "source": str(src),
            "cached_path": str(dst),
            "duration_sec": dur,
            "fps": out_fps,
            "frames": written,
            "reused": False,
        }

    manifest_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    vdir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r"C:\projects\mcmt\data\video_tapes")
    info = ensure_cached_videos(vdir)
    print(json.dumps(info, indent=2))
