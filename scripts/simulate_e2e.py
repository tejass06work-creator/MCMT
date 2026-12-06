import math
import os
import sys
import time
from pathlib import Path

import httpx

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from clients import AttendanceBotClient, ICTAssociationClient, VisionTrackingClient


def make_normalized_vector(dim: int, seed_offset: float = 1.0) -> list[float]:
    raw = [math.sin((i + 1) * 0.13 + seed_offset) + 1.5 for i in range(dim)]
    norm = math.sqrt(sum(v * v for v in raw))
    return [round(v / norm, 6) for v in raw]


def main() -> int:
    base_url = os.getenv("BASE_URL", "http://localhost:8001").rstrip("/")
    student_name = "Arjun"
    roll_number = "1BY24A9999"

    face_vec = make_normalized_vector(512, seed_offset=0.5)
    appearance_vec = make_normalized_vector(256, seed_offset=2.1)

    t0 = time.time()

    with (
        AttendanceBotClient(base_url=base_url) as bot_client,
        VisionTrackingClient(base_url=base_url) as vision_client,
        ICTAssociationClient(base_url=base_url) as ict_client,
    ):
        # 1. Register student (ignore 400 if already registered) & enroll 512-D face
        try:
            bot_client.register_student(name=student_name, roll_number=roll_number)
            print(f"[PASS] Step 1a: Registered student {student_name} ({roll_number})")
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 400:
                print(f"[PASS] Step 1a: Student {student_name} ({roll_number}) already registered (400 ignored)")
            else:
                raise

        face_reg = bot_client.register_face(
            roll_number=roll_number,
            name=student_name,
            face_vector=face_vec,
        )
        assert face_reg.get("status") == "registered", f"Unexpected face register response: {face_reg}"
        print(f"[PASS] Step 1b: Enrolled 512-D face embedding (point_id={face_reg['point_id']})")

        # 2. Search face and mark attendance at Cam_01_Classroom
        face_search = bot_client.search_face(face_vector=face_vec, threshold=0.75, limit=3)
        matches = face_search.get("matches", [])
        assert len(matches) >= 1, f"Expected face match, got: {face_search}"
        assert matches[0]["student_roll_no"] == roll_number, f"Top match mismatch: {matches[0]}"
        print(f"[PASS] Step 2a: Face search matched {matches[0]['student_name']} (score={matches[0]['score']:.4f})")

        mark_resp = bot_client.mark_attendance(
            roll_number=roll_number,
            camera_id="Cam_01_Classroom",
            confidence_score=0.96,
            timestamp=t0,
        )
        assert mark_resp.get("status") == "success", f"Unexpected mark response: {mark_resp}"
        print("[PASS] Step 2b: Marked attendance at Cam_01_Classroom")

        # 3. Simulate walking across 3 non-overlapping cameras (2 frames per camera)
        camera_hops = [
            ("Cam_01_Classroom", 101, [100, 140, 260, 520], t0 + 10.0),
            ("Cam_02_Corridor", 202, [150, 160, 310, 540], t0 + 25.0),
            ("Cam_03_Cafeteria", 303, [210, 180, 380, 560], t0 + 40.0),
        ]
        for cam_id, local_id, bbox, hop_start in camera_hops:
            for frame_idx in range(2):
                ts = hop_start + frame_idx * 2.0
                res = vision_client.push_tracklet(
                    camera_id=cam_id,
                    local_track_id=local_id,
                    timestamp=ts,
                    bbox=bbox,
                    appearance_vector=appearance_vec,
                )
                assert res.get("status") == "ingested", f"Failed ingest on {cam_id}: {res}"
        print("[PASS] Step 3: Pushed 6 tracklet observations across 3 cameras (2 frames each)")

        # 4. Fetch unassociated, run vector search, and merge all 3 tracks to global_id="Arjun"
        unassociated = ict_client.get_unassociated_tracklets(since_timestamp=t0, limit=100)
        assert unassociated.get("count", 0) >= 6, f"Expected >=6 unassociated tracklets, got {unassociated}"
        print(f"[PASS] Step 4a: Fetched {unassociated['count']} unassociated tracklets")

        similar = ict_client.search_similar_tracklets(
            appearance_vector=appearance_vec,
            min_timestamp=t0,
            limit=5,
        )
        assert len(similar.get("matches", [])) >= 1, f"Expected similarity matches, got {similar}"
        print(f"[PASS] Step 4b: Appearance vector search returned {len(similar['matches'])} matches")

        for idx, (cam_id, local_id, _, _) in enumerate(camera_hops):
            merge_res = ict_client.merge_identity(
                local_track_id=local_id,
                camera_id=cam_id,
                global_id=student_name,
                confidence_score=0.93,
                transition_time_seconds=idx * 15,
            )
            assert merge_res.get("status") == "merged", f"Merge failed for {cam_id}/{local_id}: {merge_res}"
        print(f"[PASS] Step 4c: Merged tracks 101, 202, 303 into global_id='{student_name}'")

        # 5. Verify live location points to Cam_03_Cafeteria
        loc = bot_client.get_student_location(student_name)
        assert loc.get("last_known_location") == "Cam_03_Cafeteria", f"Unexpected location: {loc}"
        print(f"[PASS] Step 5: Live location confirmed as '{loc['last_known_location']}'")

        # 6. Verify reconstructed global trajectory
        traj = ict_client.get_trajectory(student_name)
        expected_seq = ["Cam_01_Classroom", "Cam_02_Corridor", "Cam_03_Cafeteria"]
        assert traj.get("camera_sequence") == expected_seq, f"Unexpected camera_sequence: {traj}"
        assert len(traj.get("segments", [])) == 3, f"Expected 3 segments, got: {traj}"
        assert traj.get("total_observations") == 6, f"Expected 6 observations, got: {traj}"
        print(f"[PASS] Step 6: Reconstructed trajectory {traj['camera_sequence']} (3 segments, 6 observations)")

        # 7. Verify attendance logs exist
        logs = bot_client.get_attendance_logs(roll_number=roll_number)
        assert len(logs) >= 1, f"Expected >=1 attendance log for {roll_number}, got: {logs}"
        print(f"[PASS] Step 7: Verified {len(logs)} attendance log(s) for {roll_number}")

    print("\nALL END-TO-END SIMULATION CHECKS PASSED (7/7).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
