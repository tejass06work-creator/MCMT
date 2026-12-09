"""Automated Phase 3 End-to-End Verification for Live ICT Worker."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from clients.dev2_vision_client import VisionTrackingClient
from clients.dev3_attendance_bot_client import AttendanceBotClient
from clients.dev4_ict_client import ICTAssociationClient


def _unit_vec_from_seed(seed: int, half: int) -> np.ndarray:
    """Create orthogonal-subspace 256-D unit vector (half=0 uses dims 0..127, half=1 uses 128..255)."""
    rng = np.random.default_rng(seed)
    vec = np.zeros(256, dtype=np.float64)
    start = half * 128
    vec[start : start + 128] = rng.normal(loc=0.0, scale=1.0, size=128)
    vec /= np.linalg.norm(vec)
    return vec


def _noisy_copy(base: np.ndarray, seed: int, noise_std: float = 0.03) -> List[float]:
    rng = np.random.default_rng(seed)
    noisy = base + rng.normal(loc=0.0, scale=noise_std, size=base.shape)
    noisy /= np.linalg.norm(noisy)
    return [float(x) for x in noisy.tolist()]


def _run_ict_once(api_url: str) -> None:
    worker_path = REPO_ROOT / "modules" / "ict" / "live_worker.py"
    proc = subprocess.run(
        [sys.executable, str(worker_path), "--once", "--api-url", api_url],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"live_worker.py --once failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
        )


def _find_gid_for_vector(ict: ICTAssociationClient, vec: List[float], min_ts: float) -> str:
    res = ict.search_similar_tracklets(appearance_vector=vec, min_timestamp=min_ts, limit=5)
    matches = res.get("matches", [])
    assert matches, f"No search matches returned: {res}"
    gid = matches[0]["payload"].get("global_id")
    assert gid, f"Top match had no global_id: {matches[0]}"
    return str(gid)


def main() -> int:
    api_url = os.getenv("MCMT_API_URL", "http://localhost:8001").rstrip("/")
    base_ts = time.time()

    vec_a = _unit_vec_from_seed(1001, half=0)
    vec_b = _unit_vec_from_seed(2002, half=1)
    # 3rd orthogonal vector across alternating indices for Scenario B
    vec_c = np.zeros(256, dtype=np.float64)
    rng_c = np.random.default_rng(3003)
    vec_c[::2] = rng_c.normal(0.0, 1.0, size=128)
    vec_c /= np.linalg.norm(vec_c)

    print(f"[*] Running Phase 3 ICT Verification against {api_url}")

    with (
        VisionTrackingClient(base_url=api_url, timeout=15.0) as vision,
        ICTAssociationClient(base_url=api_url, timeout=15.0) as ict,
        AttendanceBotClient(base_url=api_url, timeout=15.0) as bot,
    ):
        # Drain any pre-existing unassociated tracklets (e.g. Phase 2 bus.jpg) first
        _run_ict_once(api_url)

        # ------------------------------------------------------------------
        # Scenario A: Multi-Person Cross-Camera Walk (Positive Test)
        # ------------------------------------------------------------------
        run_tag = int(base_ts) % 100000
        a_tracks = [
            ("Cam_01_Classroom", run_tag + 101, base_ts + 1.0, [100, 120, 220, 420], 11),
            ("Cam_02_Corridor", run_tag + 102, base_ts + 26.0, [140, 130, 260, 430], 12),
            ("Cam_03_Cafeteria", run_tag + 103, base_ts + 66.0, [180, 140, 300, 440], 13),
        ]
        b_tracks = [
            ("Cam_01_Classroom", run_tag + 201, base_ts + 1.2, [310, 120, 430, 420], 21),
            ("Cam_02_Corridor", run_tag + 202, base_ts + 26.3, [350, 130, 470, 430], 22),
            ("Cam_03_Cafeteria", run_tag + 203, base_ts + 66.4, [390, 140, 510, 440], 23),
        ]

        for cam, tid, t_start, bbox, seed in a_tracks:
            for f in range(3):
                vision.push_tracklet(
                    camera_id=cam,
                    local_track_id=tid,
                    timestamp=t_start + f * 0.4,
                    bbox=bbox,
                    appearance_vector=_noisy_copy(vec_a, seed * 10 + f),
                )

        for cam, tid, t_start, bbox, seed in b_tracks:
            for f in range(3):
                vision.push_tracklet(
                    camera_id=cam,
                    local_track_id=tid,
                    timestamp=t_start + f * 0.4,
                    bbox=bbox,
                    appearance_vector=_noisy_copy(vec_b, seed * 10 + f),
                )

        _run_ict_once(api_url)

        gid_a = _find_gid_for_vector(ict, vec_a.tolist(), min_ts=base_ts)
        gid_b = _find_gid_for_vector(ict, vec_b.tolist(), min_ts=base_ts)
        assert gid_a != gid_b, f"ID swap/collapse detected: gid_a == gid_b == {gid_a}"

        traj_a = ict.get_trajectory(gid_a)
        traj_b = ict.get_trajectory(gid_b)
        expected_seq = ["Cam_01_Classroom", "Cam_02_Corridor", "Cam_03_Cafeteria"]
        assert traj_a["camera_sequence"] == expected_seq, f"Scenario A Person A sequence mismatch: {traj_a}"
        assert traj_b["camera_sequence"] == expected_seq, f"Scenario A Person B sequence mismatch: {traj_b}"
        assert traj_a["total_observations"] == 9, f"Expected 9 obs for Person A, got {traj_a}"
        assert traj_b["total_observations"] == 9, f"Expected 9 obs for Person B, got {traj_b}"

        loc_a = bot.get_student_location(gid_a)
        loc_b = bot.get_student_location(gid_b)
        assert loc_a["last_known_location"] == "Cam_03_Cafeteria", f"Unexpected loc_a: {loc_a}"
        assert loc_b["last_known_location"] == "Cam_03_Cafeteria", f"Unexpected loc_b: {loc_b}"

        print(f"[PASS] Scenario A: Person A ({gid_a}) & Person B ({gid_b}) tracked across {expected_seq}")
        print(f"TRAJ_A_JSON={json.dumps(traj_a)}")
        print(f"TRAJ_B_JSON={json.dumps(traj_b)}")

        # ------------------------------------------------------------------
        # Scenario B: Impossible Spatio-Temporal Transition (Negative Gate)
        # ------------------------------------------------------------------
        t_c0 = base_ts + 200.0
        for f in range(3):
            vision.push_tracklet(
                camera_id="Cam_01_Classroom",
                local_track_id=run_tag + 301,
                timestamp=t_c0 + f * 0.2,
                bbox=[50, 100, 160, 400],
                appearance_vector=_noisy_copy(vec_c, 310 + f),
            )
        _run_ict_once(api_url)
        gid_c = _find_gid_for_vector(ict, vec_c.tolist(), min_ts=t_c0)

        # Push identical appearance vector at Cam_03_Cafeteria only dt = 2.0s after Cam_01_Classroom
        t_c_impossible = t_c0 + 2.0
        for f in range(3):
            vision.push_tracklet(
                camera_id="Cam_03_Cafeteria",
                local_track_id=run_tag + 302,
                timestamp=t_c_impossible + f * 0.2,
                bbox=[200, 110, 310, 410],
                appearance_vector=_noisy_copy(vec_c, 320 + f),
            )
        _run_ict_once(api_url)

        traj_c = ict.get_trajectory(gid_c)
        assert traj_c["camera_sequence"] == ["Cam_01_Classroom"], (
            f"Scenario B FAILED: impossible 2s jump merged into {gid_c}: {traj_c}"
        )
        assert traj_c["total_observations"] == 3, f"Expected 3 obs on {gid_c}, got {traj_c}"

        # Confirm Cam_03_Cafeteria tracklet received its own distinct GID_*
        search_c2 = ict.search_similar_tracklets(
            appearance_vector=vec_c.tolist(),
            min_timestamp=t_c_impossible - 0.1,
            limit=5,
        )
        impostor_gids = {
            m["payload"]["global_id"]
            for m in search_c2.get("matches", [])
            if m["payload"].get("camera_id") == "Cam_03_Cafeteria"
        }
        assert impostor_gids and gid_c not in impostor_gids, (
            f"Expected separate GID for impossible jump, got {impostor_gids} vs {gid_c}"
        )
        print(
            f"[PASS] Scenario B: Rejected impossible Cam_01->Cam_03 dt=2s jump "
            f"(orig={gid_c}, separate={sorted(impostor_gids)})"
        )

        # ------------------------------------------------------------------
        # Scenario C: Unassociated Drained & Live Bot State Check
        # ------------------------------------------------------------------
        unassoc = ict.get_unassociated_tracklets(limit=100, include_vectors=False)
        assert unassoc["count"] == 0, f"Expected 0 unassociated tracklets, got {unassoc['count']}"

        live = bot.get_all_live_locations()
        live_names = {item["student_name"] for item in live.get("locations", [])}
        assert gid_a in live_names and gid_b in live_names, f"Missing {gid_a}/{gid_b} in /bot/live: {live_names}"
        print(f"[PASS] Scenario C: Unassociated drained (count=0), /bot/live active_count={live['active_count']}")

    print("\nALL PHASE 3 VERIFICATION SCENARIOS PASSED (A, B, C).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
