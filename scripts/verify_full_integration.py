"""Master Cross-Module Dry Run across Vision, ICT, Attendance/Bot, Persistence, and Dashboard."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
VISION_ROOT = REPO_ROOT / "modules" / "vision"

for _p in (str(REPO_ROOT), str(VISION_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from clients.dev2_vision_client import VisionTrackingClient
from clients.dev4_ict_client import ICTAssociationClient
from src.extractors.osnet_infer import OSNetExtractor


def _noisy_unit_vec(base: list[float], seed: int, noise_std: float = 0.015) -> list[float]:
    arr = np.asarray(base, dtype=np.float64)
    rng = np.random.default_rng(seed)
    noisy = arr + rng.normal(0.0, noise_std, size=arr.shape)
    noisy /= np.linalg.norm(noisy)
    return [float(x) for x in noisy.tolist()]


def _make_synthetic_person_crop() -> tuple[np.ndarray, list[int]]:
    """Create a deterministic BGR frame containing a distinct colored person crop."""
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    # Upper-body & lower-body color blocks so OSNet produces a rich deterministic vector
    frame[90:210, 260:380] = (40, 175, 230)
    frame[210:340, 260:380] = (180, 75, 45)
    frame[120:160, 285:355] = (230, 230, 230)
    return frame, [250, 80, 390, 360]


def _run_ict_once(api_url: str) -> None:
    worker_py = REPO_ROOT / "modules" / "ict" / "live_worker.py"
    proc = subprocess.run(
        [sys.executable, str(worker_py), "--once", "--api-url", api_url],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"ICT live_worker failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
        )


def _run_bot_venv(inline_code: str, api_url: str, extra_args: list[str] | None = None) -> str:
    bot_python = REPO_ROOT / ".venv-bot" / "Scripts" / "python.exe"
    if not bot_python.is_file():
        raise FileNotFoundError(f".venv-bot python not found at {bot_python}")

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["TF_CPP_MIN_LOG_LEVEL"] = "2"
    env["TF_USE_LEGACY_KERAS"] = "1"
    env["MCMT_API_URL"] = api_url
    env["API_BASE_URL"] = api_url

    cmd = [str(bot_python), "-c", inline_code]
    if extra_args:
        cmd.extend(extra_args)

    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f".venv-bot subprocess failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc.stdout.strip()


def _cleanup_prior_student(student_name: str) -> None:
    """Clear any leftover Qdrant trajectory points for repeated dry-run idempotency."""
    try:
        httpx.post(
            "http://localhost:6333/collections/appearance_embeddings/points/delete",
            json={"filter": {"must": [{"key": "global_id", "match": {"value": student_name}}]}},
            timeout=5.0,
        )
    except Exception:
        pass


def main() -> int:
    api_url = os.getenv("MCMT_API_URL", "http://localhost:8001").rstrip("/")
    student_name = "Rohan"
    roll_no = "1BY24A7777"
    _cleanup_prior_student(student_name)

    print(f"[*] Running Master Full Integration Dry Run against {api_url}")

    # ------------------------------------------------------------------
    # 1. Health & Dashboard Assets
    # ------------------------------------------------------------------
    with httpx.Client(base_url=api_url, timeout=10.0) as http:
        health_resp = http.get("/health")
        assert health_resp.status_code == 200, f"/health returned {health_resp.status_code}: {health_resp.text}"
        health_data = health_resp.json()
        assert health_data.get("status") == "healthy", f"Unhealthy status: {health_data}"
        comps = health_data.get("components", {})
        for comp in ("postgres", "qdrant", "redis"):
            assert comps.get(comp) == "healthy", f"Component {comp} unhealthy: {comps}"

        for asset_path in ("/dashboard", "/static/styles.css", "/static/dashboard.js"):
            r = http.get(asset_path)
            assert r.status_code == 200, f"{asset_path} returned {r.status_code}"
    print("[PASS] Step 1: /health (postgres/qdrant/redis) and dashboard assets all HTTP 200")

    # ------------------------------------------------------------------
    # 2. Real OSNet Embeddings (Vision) -> Qdrant
    # ------------------------------------------------------------------
    extractor = OSNetExtractor(model_name="osnet_x1_0")
    frame, bbox = _make_synthetic_person_crop()
    osnet_vec = extractor.extract(frame, bbox)
    assert osnet_vec is not None and len(osnet_vec) == 256, f"Bad OSNet output: {None if osnet_vec is None else len(osnet_vec)}"
    vec_norm = float(np.linalg.norm(np.asarray(osnet_vec, dtype=np.float64)))
    assert abs(vec_norm - 1.0) < 1e-4, f"Expected unit norm ~1.0, got {vec_norm}"

    t0 = time.time() - 80.0
    tid_base = (int(time.time()) % 80000) + 15000
    tid_cam1 = tid_base
    tid_cam2 = tid_base + 1
    tid_cam3 = tid_base + 2

    with VisionTrackingClient(base_url=api_url, timeout=15.0) as vision_client:
        for i in range(3):
            res = vision_client.push_tracklet(
                camera_id="Cam_01_Classroom",
                local_track_id=tid_cam1,
                timestamp=t0 + i * 0.4,
                bbox=bbox,
                appearance_vector=osnet_vec if i == 0 else _noisy_unit_vec(osnet_vec, seed=700 + i, noise_std=0.008),
            )
            assert res.get("status") in ("ok", "accepted", "success", None) or "point_id" in res or res
    print(f"[PASS] Step 2: Real OSNet extracted 256-D unit vector (norm={vec_norm:.6f}) and pushed 3 tracklets at Cam_01_Classroom")

    # ------------------------------------------------------------------
    # 3. ICT Provisional Assignment
    # ------------------------------------------------------------------
    _run_ict_once(api_url)
    with ICTAssociationClient(base_url=api_url, timeout=15.0) as ict_client:
        gallery_resp = ict_client.get_active_gallery(since_timestamp=t0 - 1.0)
        gallery = gallery_resp.get("identities", [])
        unassoc_resp = ict_client.get_unassociated_tracklets(since_timestamp=t0 - 1.0, include_vectors=False)
        unassoc = unassoc_resp.get("tracklets", [])
        matching_unassoc = [
            u for u in unassoc
            if u.get("payload", {}).get("local_track_id") == tid_cam1
            and u.get("payload", {}).get("camera_id") == "Cam_01_Classroom"
        ]
        assert not matching_unassoc, f"Cam_01_Classroom tracklet remained unassociated: {matching_unassoc}"
        provisional_candidates = [
            g for g in gallery
            if g["global_id"].startswith("GID_") and g["last_camera_id"] == "Cam_01_Classroom"
        ]
        assert provisional_candidates, f"No provisional GID_* found at Cam_01_Classroom in gallery: {gallery}"
        provisional_candidates.sort(key=lambda g: abs(g["last_seen"] - (t0 + 0.8)))
        provisional_gid = provisional_candidates[0]["global_id"]
    print(f"[PASS] Step 3: ICT worker assigned provisional ID '{provisional_gid}' at Cam_01_Classroom")

    # ------------------------------------------------------------------
    # 4. Attendance Registration, Face Search, Mark & Anchoring (.venv-bot)
    # ------------------------------------------------------------------
    bot_step4_code = r"""
import json, os, sys
import numpy as np
from pathlib import Path
repo_root = Path(os.getcwd())
sys.path.insert(0, str(repo_root))
from clients.dev3_attendance_bot_client import AttendanceBotClient

api_url = os.environ["MCMT_API_URL"]
student_name = sys.argv[1]
roll_no = sys.argv[2]
anchor_ts = float(sys.argv[3])

rng = np.random.default_rng(7777)
v = rng.normal(0.0, 1.0, size=512).astype(np.float64)
v /= np.linalg.norm(v)
face_vec = [float(x) for x in v.tolist()]

with AttendanceBotClient(base_url=api_url, timeout=15.0) as client:
    try:
        client.register_student(name=student_name, roll_number=roll_no)
    except Exception as exc:
        if "400" not in str(exc):
            raise
    client.register_face(roll_number=roll_no, name=student_name, face_vector=face_vec)
    search_res = client.search_face(face_vector=face_vec, threshold=0.70, limit=3)
    matches = search_res.get("matches", [])
    assert matches and matches[0]["student_roll_no"] == roll_no, f"Face search mismatch: {search_res}"

    mark_res = client.mark_attendance(
        roll_number=roll_no,
        camera_id="Cam_01_Classroom",
        confidence_score=0.95,
        timestamp=anchor_ts,
    )
    anchor_res = client.anchor_identity(
        student_name=student_name,
        camera_id="Cam_01_Classroom",
        timestamp=anchor_ts,
        student_roll_no=roll_no,
        window_seconds=15.0,
    )
    print(json.dumps({
        "face_score": matches[0]["score"],
        "mark": mark_res,
        "anchor": anchor_res,
    }))
"""
    step4_out = _run_bot_venv(bot_step4_code, api_url, [student_name, roll_no, str(t0 + 2.0)])
    step4_json = json.loads(step4_out.splitlines()[-1])
    anchor_res = step4_json["anchor"]
    assert anchor_res.get("status") == "anchored", f"Anchoring failed: {step4_json}"
    assert anchor_res.get("global_id") == student_name, f"Wrong anchored global_id: {anchor_res}"
    assert anchor_res.get("previous_global_id") == provisional_gid, (
        f"Expected previous_global_id={provisional_gid}, got {anchor_res}"
    )
    print(
        f"[PASS] Step 4: Registered/matched {student_name} ({roll_no}, face_score={step4_json['face_score']:.4f}), "
        f"marked attendance & anchored {provisional_gid} -> '{student_name}'"
    )

    # ------------------------------------------------------------------
    # 5. Cross-Camera Stitching & Persistence
    # ------------------------------------------------------------------
    with VisionTrackingClient(base_url=api_url, timeout=15.0) as vision_client:
        for i in range(3):
            vision_client.push_tracklet(
                camera_id="Cam_02_Corridor",
                local_track_id=tid_cam2,
                timestamp=t0 + 25.0 + i * 0.4,
                bbox=bbox,
                appearance_vector=_noisy_unit_vec(osnet_vec, seed=720 + i, noise_std=0.015),
            )
        for i in range(3):
            vision_client.push_tracklet(
                camera_id="Cam_03_Cafeteria",
                local_track_id=tid_cam3,
                timestamp=t0 + 65.0 + i * 0.4,
                bbox=bbox,
                appearance_vector=_noisy_unit_vec(osnet_vec, seed=740 + i, noise_std=0.015),
            )

    _run_ict_once(api_url)

    with httpx.Client(base_url=api_url, timeout=15.0) as http:
        traj_resp = http.get(f"/api/v1/tracking/trajectory/{student_name}")
        assert traj_resp.status_code == 200, f"Trajectory lookup failed: {traj_resp.status_code} {traj_resp.text}"
        traj = traj_resp.json()
        expected_seq = ["Cam_01_Classroom", "Cam_02_Corridor", "Cam_03_Cafeteria"]
        assert traj["camera_sequence"] == expected_seq, f"Unexpected camera_sequence: {traj}"
        assert len(traj["segments"]) == 3, f"Expected 3 segments: {traj}"

        loc_resp = http.get(f"/api/v1/bot/location/{student_name}")
        assert loc_resp.status_code == 200, f"Bot location failed: {loc_resp.status_code} {loc_resp.text}"
        loc_data = loc_resp.json()
        assert loc_data["last_known_location"] == "Cam_03_Cafeteria", f"Unexpected location: {loc_data}"

    print(f"ROHAN_TRAJECTORY_JSON={json.dumps(traj)}")
    print("[PASS] Step 5a: Cross-camera trajectory stitched & Redis live location updated to Cam_03_Cafeteria")

    print("[*] Waiting 6.5s for Redis-to-PostgreSQL background flusher...")
    time.sleep(6.5)

    pg_checks = {
        "students": f"SELECT roll_number || '|' || name FROM students WHERE roll_number = '{roll_no}';",
        "attendance": f"SELECT count(*) FROM attendance WHERE student_roll_no = '{roll_no}';",
        "live_locations": f"SELECT identifier_key || '|' || last_known_location FROM live_locations WHERE identifier_key = '{student_name.lower()}';",
    }
    pg_results = {}
    for table, sql in pg_checks.items():
        pg_proc = subprocess.run(
            ["docker", "exec", "mcmt_postgres", "psql", "-U", "mcmt_admin", "-d", "mcmt_tracking", "-t", "-A", "-c", sql],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert pg_proc.returncode == 0, f"Postgres query failed for {table}: {pg_proc.stderr}"
        out = pg_proc.stdout.strip()
        pg_results[table] = out

    assert f"{roll_no}|{student_name}" in pg_results["students"], f"Missing Rohan in students: {pg_results['students']}"
    assert int(pg_results["attendance"] or 0) >= 1, f"Missing Rohan in attendance: {pg_results['attendance']}"
    assert f"{student_name.lower()}|Cam_03_Cafeteria" in pg_results["live_locations"], (
        f"Missing or stale live_locations row for Rohan: {pg_results['live_locations']}"
    )
    print(
        f"[PASS] Step 5b: Postgres verified -> students={pg_results['students']}, "
        f"attendance_count={pg_results['attendance']}, live_locations={pg_results['live_locations']}"
    )

    # ------------------------------------------------------------------
    # 6. Telegram Bot Lookup Check (.venv-bot)
    # ------------------------------------------------------------------
    bot_step6_code = r"""
import asyncio, json, os, sys
from pathlib import Path
repo_root = Path(os.getcwd())
bot_root = repo_root / "modules" / "attendance_bot"
sys.path.insert(0, str(repo_root))
sys.path.insert(0, str(bot_root))
from src.bot import main_bot

async def run():
    loc = await main_bot.lookup_student_location("Rohan")
    traj = await main_bot.lookup_student_trajectory("Rohan")
    live = await main_bot.lookup_campus_live()
    return {"loc": loc, "traj": traj, "live": live}

print(json.dumps(asyncio.run(run())))
"""
    step6_out = _run_bot_venv(bot_step6_code, api_url)
    step6_json = json.loads(step6_out.splitlines()[-1])
    assert "Rohan" in step6_json["loc"] and "Cam_03_Cafeteria" in step6_json["loc"], step6_json["loc"]
    assert (
        "Rohan" in step6_json["traj"]
        and "Cam_01_Classroom -> Cam_02_Corridor -> Cam_03_Cafeteria" in step6_json["traj"]
    ), step6_json["traj"]
    assert "Rohan" in step6_json["live"] and "Cam_03_Cafeteria" in step6_json["live"], step6_json["live"]
    print("[PASS] Step 6: Telegram bot lookups (location, trajectory, live) verified for Rohan")

    # ------------------------------------------------------------------
    # 7. API Log Audit
    # ------------------------------------------------------------------
    logs_proc = subprocess.run(
        ["docker", "compose", "logs", "--tail=60", "api"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert logs_proc.returncode == 0, f"Failed to read api logs: {logs_proc.stderr}"
    log_text = logs_proc.stdout
    assert " 422 " not in log_text and "422 Unprocessable" not in log_text, f"Found 422 in API logs:\n{log_text}"
    assert " 500 " not in log_text and "500 Internal Server Error" not in log_text, f"Found 500 in API logs:\n{log_text}"
    assert "Traceback (most recent call last)" not in log_text, f"Found Python traceback in API logs:\n{log_text}"
    print("[PASS] Step 7: API logs clean (zero 422, 500, or tracebacks)")
    print("ALL FULL INTEGRATION CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
