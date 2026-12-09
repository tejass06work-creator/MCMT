"""Automated Phase 4 End-to-End Verification: Attendance, Anchoring & NLP Bot."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

REPO_ROOT = Path(__file__).resolve().parents[1]
BOT_ROOT = REPO_ROOT / "modules" / "attendance_bot"

for _p in (str(REPO_ROOT), str(BOT_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from clients.dev2_vision_client import VisionTrackingClient
from clients.dev3_attendance_bot_client import AttendanceBotClient
from clients.dev4_ict_client import ICTAssociationClient
from src.bot import main_bot
from src.bot.nlp_parser import parse_query
from src.face_reid.register_students import BackendEmbeddingSync
from src.logic.attendance_manager import AttendanceBackendClient, AttendanceManager


def _unit_vec(dim: int, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    vec = rng.normal(0.0, 1.0, size=dim).astype(np.float64)
    vec /= np.linalg.norm(vec)
    return [float(x) for x in vec.tolist()]


def _noisy_vec(base: list[float], seed: int, noise_std: float = 0.02) -> list[float]:
    arr = np.asarray(base, dtype=np.float64)
    rng = np.random.default_rng(seed)
    noisy = arr + rng.normal(0.0, noise_std, size=arr.shape)
    noisy /= np.linalg.norm(noisy)
    return [float(x) for x in noisy.tolist()]


def _run_ict_once(api_url: str) -> None:
    vision_py = REPO_ROOT / ".venv-vision" / "Scripts" / "python.exe"
    worker_py = REPO_ROOT / "modules" / "ict" / "live_worker.py"
    proc = subprocess.run(
        [str(vision_py), str(worker_py), "--once", "--api-url", api_url],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"ICT live_worker failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
        )


async def run_bot_checks(student_name: str) -> dict[str, str]:
    loc_reply = await main_bot.lookup_student_location(student_name)
    traj_reply = await main_bot.lookup_student_trajectory(student_name)
    unknown_reply = await main_bot.lookup_student_location("UnknownStudentXYZ")
    return {
        "location_reply": loc_reply,
        "trajectory_reply": traj_reply,
        "unknown_reply": unknown_reply,
    }


def main() -> int:
    api_url = os.getenv("MCMT_API_URL", "http://localhost:8001").rstrip("/")
    os.environ["MCMT_API_URL"] = api_url
    os.environ["API_BASE_URL"] = api_url

    student_name = "Meera"
    roll_no = "1BY24A8888"

    face_vec = _unit_vec(512, seed=4401)
    # Distinct 256-D appearance vector (odd indices zeroed so orthogonal to Scenario B vec_c & half-vecs)
    rng_app = np.random.default_rng(5502)
    app_arr = np.zeros(256, dtype=np.float64)
    app_arr[1::2] = rng_app.normal(0.0, 1.0, size=128)
    app_arr /= np.linalg.norm(app_arr)
    app_vec = [float(x) for x in app_arr.tolist()]

    print(f"[*] Running Phase 4 Verification against {api_url}")

    with (
        AttendanceBotClient(base_url=api_url, timeout=15.0) as bot_client,
        VisionTrackingClient(base_url=api_url, timeout=15.0) as vision_client,
        ICTAssociationClient(base_url=api_url, timeout=15.0) as ict_client,
    ):
        # ------------------------------------------------------------------
        # Scenario A: Face Registration, Search, Attendance Mark & Cooldown
        # ------------------------------------------------------------------
        before_logs = bot_client.get_attendance_logs(roll_number=roll_no, limit=500)

        sync = BackendEmbeddingSync(base_url=api_url, roll_map={student_name: roll_no})
        sync.sync_embeddings({student_name: [face_vec]})

        face_query = _noisy_vec(face_vec, seed=4402, noise_std=0.02)
        search_res = bot_client.search_face(face_vector=face_query, threshold=0.75, limit=3)
        matches = search_res.get("matches", [])
        assert matches, f"Expected face match for {student_name}, got {search_res}"
        assert matches[0]["student_name"] == student_name
        assert matches[0]["student_roll_no"] == roll_no
        print(
            f"[PASS] Scenario A1: Registered {student_name} ({roll_no}) & matched 512-D face "
            f"(score={matches[0]['score']:.4f})"
        )

        backend_cli = AttendanceBackendClient(
            base_url=api_url,
            roll_map={student_name: roll_no},
            anchor_on_mark=False,
        )
        mgr = AttendanceManager(
            sheets_service=None,
            backend_client=backend_cli,
            cache_ttl=300.0,
        )

        t_mark = datetime.now(timezone.utc)
        first_ok = mgr.mark_attendance(
            student_name=student_name,
            confidence=0.95,
            camera_id="classroom_entrance",
            timestamp=t_mark,
        )
        second_ok = mgr.mark_attendance(
            student_name=student_name,
            confidence=0.96,
            camera_id="classroom_entrance",
            timestamp=t_mark,
        )
        assert first_ok is True, "First attendance mark should succeed"
        assert second_ok is False, "Immediate second mark should be blocked by cooldown"

        after_logs = bot_client.get_attendance_logs(roll_number=roll_no, limit=500)
        assert len(after_logs) == len(before_logs) + 1, (
            f"Expected +1 attendance log, got {len(before_logs)} -> {len(after_logs)}"
        )
        assert after_logs[0]["camera_id"] == "Cam_01_Classroom", f"Unexpected log: {after_logs[0]}"
        print(
            f"[PASS] Scenario A2: Canonical attendance logged at Cam_01_Classroom & cooldown blocked duplicate"
        )

        # ------------------------------------------------------------------
        # Scenario B: Classroom Identity Anchoring -> Cross-Camera Trajectory
        # ------------------------------------------------------------------
        # Drain any prior unassociated tracklets first
        _run_ict_once(api_url)

        t0 = time.time() + 10.0
        run_tag = int(t0) % 100000
        cam1_tid = run_tag + 701
        cam2_tid = run_tag + 702
        cam3_tid = run_tag + 703

        # 1) Push Cam_01_Classroom tracklet (3 frames)
        for f in range(3):
            vision_client.push_tracklet(
                camera_id="Cam_01_Classroom",
                local_track_id=cam1_tid,
                timestamp=t0 + f * 0.4,
                bbox=[110, 140, 240, 480],
                appearance_vector=_noisy_vec(app_vec, 7010 + f, noise_std=0.02),
            )

        # 2) Run ICT once -> assigns provisional GID_*
        _run_ict_once(api_url)
        search_provisional = ict_client.search_similar_tracklets(
            appearance_vector=app_vec,
            min_timestamp=t0 - 1.0,
            limit=3,
        )
        prov_matches = search_provisional.get("matches", [])
        assert prov_matches, f"Expected provisional tracklet in Qdrant: {search_provisional}"
        prov_gid = prov_matches[0]["payload"].get("global_id")
        assert prov_gid and str(prov_gid).startswith("GID_"), (
            f"Expected provisional GID_*, got {prov_gid}"
        )
        print(f"[PASS] Scenario B1: ICT assigned provisional ID '{prov_gid}' at Cam_01_Classroom")

        # 3) Anchor provisional GID_* to student_name="Meera"
        anchor_res = bot_client.anchor_identity(
            student_name=student_name,
            student_roll_no=roll_no,
            camera_id="Cam_01_Classroom",
            timestamp=t0 + 2.0,
            window_seconds=15.0,
        )
        assert anchor_res.get("status") == "anchored", f"Anchor failed: {anchor_res}"
        assert anchor_res.get("previous_global_id") == prov_gid
        assert anchor_res.get("global_id") == student_name
        assert anchor_res.get("updated_points", 0) >= 3
        print(f"[PASS] Scenario B2: Anchored {prov_gid} -> '{student_name}' ({anchor_res['updated_points']} pts)")

        # 4) Push Cam_02_Corridor & Cam_03_Cafeteria and run ICT once
        for cam, tid, t_off, seed_base in [
            ("Cam_02_Corridor", cam2_tid, 25.0, 7020),
            ("Cam_03_Cafeteria", cam3_tid, 65.0, 7030),
        ]:
            for f in range(3):
                vision_client.push_tracklet(
                    camera_id=cam,
                    local_track_id=tid,
                    timestamp=t0 + t_off + f * 0.4,
                    bbox=[150, 150, 290, 490],
                    appearance_vector=_noisy_vec(app_vec, seed_base + f, noise_std=0.02),
                )
        _run_ict_once(api_url)

        traj = bot_client.get_trajectory(student_name)
        expected_seq = ["Cam_01_Classroom", "Cam_02_Corridor", "Cam_03_Cafeteria"]
        assert traj["camera_sequence"] == expected_seq, f"Unexpected trajectory: {traj}"
        loc = bot_client.get_student_location(student_name)
        assert loc["last_known_location"] == "Cam_03_Cafeteria", f"Unexpected location: {loc}"
        print(f"[PASS] Scenario B3: Named trajectory {expected_seq} & Redis location '{loc['last_known_location']}'")
        print(f"MEERA_TRAJECTORY_JSON={json.dumps(traj)}")

        # ------------------------------------------------------------------
        # Scenario C: Telegram Bot Handler & NLP Parser (Offline / Token-Free)
        # ------------------------------------------------------------------
        p_loc = parse_query("Where is Meera?")
        p_traj = parse_query("Trajectory of Meera")
        p_live = parse_query("Who is on campus?")
        assert p_loc.intent == "locate_person" and p_loc.student_name == "Meera"
        assert p_traj.intent == "trajectory" and p_traj.student_name == "Meera"
        assert p_live.intent == "campus_presence"

        bot_outputs = asyncio.run(run_bot_checks(student_name))
        assert "Cam_03_Cafeteria" in bot_outputs["location_reply"]
        assert "Cam_01_Classroom -> Cam_02_Corridor -> Cam_03_Cafeteria" in bot_outputs["trajectory_reply"]
        assert "No location information" in bot_outputs["unknown_reply"]
        print("[PASS] Scenario C: Telegram bot lookup & formatting passed (location, trajectory, 404)")
        print("BOT_LOCATION_OUTPUT:\n" + bot_outputs["location_reply"])
        print("BOT_TRAJECTORY_OUTPUT:\n" + bot_outputs["trajectory_reply"])
        print("BOT_404_OUTPUT:\n" + bot_outputs["unknown_reply"])

    print("\nALL PHASE 4 VERIFICATION SCENARIOS PASSED (A, B, C).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
