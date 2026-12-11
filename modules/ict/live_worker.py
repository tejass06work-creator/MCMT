"""Live Inter-Camera Tracking (ICT) association worker backed by Qdrant & Redis."""

from __future__ import annotations

import argparse
import logging
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import httpx
import numpy as np
from dotenv import load_dotenv

ICT_ROOT = Path(__file__).resolve().parent
REPO_ROOT = ICT_ROOT.parents[1]

for _p in (str(REPO_ROOT), str(ICT_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

load_dotenv(REPO_ROOT / ".env")

from clients.dev4_ict_client import ICTAssociationClient
from config.loader import get_api_base_url, load_topology_config, resolve_camera_id
from src.association.global_matcher import GlobalIdAllocator, match_tracklets
from src.association.score_matrix import ActiveIdentity, LocalTracklet, compute_cost_matrix
from src.association.topology_graph import CampusTopology, load_unified_topology

logger = logging.getLogger("ict.live_worker")


@dataclass
class AggregatedTracklet:
    tracklet_id: str
    camera_id: str
    local_track_id: int
    start_time: float
    end_time: float
    observation_count: int
    embedding: np.ndarray


@dataclass
class GalleryState:
    global_id: str
    camera_id: str
    last_seen_seconds: float
    observation_count: int
    embedding: np.ndarray


def _l2_normalize(vec: np.ndarray) -> Optional[np.ndarray]:
    arr = np.asarray(vec, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0 or not np.isfinite(arr).all():
        return None
    norm = float(np.linalg.norm(arr))
    if norm <= 0.0:
        return None
    return arr / norm


def aggregate_unassociated_points(
    raw_tracklets: List[dict],
    *,
    min_observations: int = 1,
) -> List[AggregatedTracklet]:
    """Group raw Qdrant points by (canonical_camera_id, local_track_id) sorted by start_time."""
    grouped: Dict[Tuple[str, int], dict] = {}

    for item in raw_tracklets:
        payload = item.get("payload") or {}
        raw_cam = payload.get("camera_id")
        raw_tid = payload.get("local_track_id")
        vec = item.get("vector")
        ts = payload.get("timestamp")

        if raw_cam is None or raw_tid is None or vec is None or ts is None:
            continue

        cam_id = resolve_camera_id(str(raw_cam))
        local_id = int(raw_tid)
        ts_val = float(ts)
        norm_vec = _l2_normalize(np.asarray(vec, dtype=np.float64))
        if norm_vec is None:
            continue

        key = (cam_id, local_id)
        bucket = grouped.get(key)
        if bucket is None:
            bucket = {
                "camera_id": cam_id,
                "local_track_id": local_id,
                "start_time": ts_val,
                "end_time": ts_val,
                "count": 0,
                "vec_sum": np.zeros_like(norm_vec, dtype=np.float64),
            }
            grouped[key] = bucket

        bucket["count"] += 1
        bucket["start_time"] = min(bucket["start_time"], ts_val)
        bucket["end_time"] = max(bucket["end_time"], ts_val)
        bucket["vec_sum"] += norm_vec

    aggregated: List[AggregatedTracklet] = []
    for bucket in grouped.values():
        if bucket["count"] < min_observations:
            continue
        mean_vec = _l2_normalize(bucket["vec_sum"])
        if mean_vec is None:
            continue
        cam_id = bucket["camera_id"]
        local_id = bucket["local_track_id"]
        aggregated.append(
            AggregatedTracklet(
                tracklet_id=f"{cam_id}:{local_id}",
                camera_id=cam_id,
                local_track_id=local_id,
                start_time=bucket["start_time"],
                end_time=bucket["end_time"],
                observation_count=bucket["count"],
                embedding=mean_vec,
            )
        )

    aggregated.sort(key=lambda t: (t.start_time, t.camera_id, t.local_track_id))
    return aggregated


def build_chronological_waves(
    tracklets: List[AggregatedTracklet],
    *,
    wave_window_seconds: float = 2.0,
) -> List[List[AggregatedTracklet]]:
    """Split sorted tracklets into chronological waves sharing camera & time window."""
    waves: List[List[AggregatedTracklet]] = []
    current_wave: List[AggregatedTracklet] = []
    wave_start = 0.0
    wave_cam = ""

    for t in tracklets:
        if (
            current_wave
            and t.camera_id == wave_cam
            and (t.start_time - wave_start) <= wave_window_seconds
        ):
            current_wave.append(t)
        else:
            if current_wave:
                waves.append(current_wave)
            current_wave = [t]
            wave_start = t.start_time
            wave_cam = t.camera_id

    if current_wave:
        waves.append(current_wave)
    return waves


def load_gallery_state(raw_gallery: dict) -> Dict[str, GalleryState]:
    """Convert GET /api/v1/tracking/gallery payload into in-memory GalleryState map."""
    state: Dict[str, GalleryState] = {}
    for entry in raw_gallery.get("identities", []):
        gid = entry.get("global_id")
        cam_raw = entry.get("last_camera_id")
        last_seen = entry.get("last_seen")
        vec = entry.get("centroid_vector")
        obs_count = int(entry.get("observation_count", 1))

        if not gid or not cam_raw or last_seen is None or not vec:
            continue
        norm_vec = _l2_normalize(np.asarray(vec, dtype=np.float64))
        if norm_vec is None:
            continue

        state[str(gid)] = GalleryState(
            global_id=str(gid),
            camera_id=resolve_camera_id(str(cam_raw)),
            last_seen_seconds=float(last_seen),
            observation_count=max(1, obs_count),
            embedding=norm_vec,
        )
    return state


def run_association_cycle(
    client: ICTAssociationClient,
    topology: CampusTopology,
    *,
    min_observations: int = 1,
    similarity_threshold: float = 0.75,
    cost_threshold: float = 0.45,
) -> dict:
    """Execute one poll -> score -> Hungarian match -> merge cycle."""
    unassoc_resp = client.get_unassociated_tracklets(
        since_timestamp=0.0,
        limit=500,
        include_vectors=True,
    )
    raw_points = unassoc_resp.get("tracklets", [])
    aggregated = aggregate_unassociated_points(
        raw_points,
        min_observations=min_observations,
    )

    if not aggregated:
        logger.info("Cycle complete: 0 unassociated tracklets ready.")
        return {"unassociated_groups": 0, "matched": 0, "minted": 0}

    gallery_resp = client.get_active_gallery(since_timestamp=0.0)
    gallery = load_gallery_state(gallery_resp)
    allocator = GlobalIdAllocator(existing_ids=list(gallery.keys()), prefix="GID_")

    waves = build_chronological_waves(aggregated)
    matched_count = 0
    minted_count = 0

    for wave in waves:
        min_wave_start = min(t.start_time for t in wave)
        track_by_id = {t.tracklet_id: t for t in wave}

        # Only compare against gallery identities observed on or before this wave
        feasible_gallery = [
            g for g in gallery.values() if g.last_seen_seconds <= min_wave_start
        ]

        active_identities = [
            ActiveIdentity(
                global_id=g.global_id,
                camera_id=g.camera_id,
                last_seen_seconds=g.last_seen_seconds,
                embedding=g.embedding,
            )
            for g in feasible_gallery
        ]
        local_tracklets = [
            LocalTracklet(
                tracklet_id=t.tracklet_id,
                camera_id=t.camera_id,
                first_seen_seconds=t.start_time,
                embedding=t.embedding,
            )
            for t in wave
        ]

        costs = compute_cost_matrix(active_identities, local_tracklets, topology)

        # Gate by minimum cosine similarity so unrelated people cannot match on timing alone
        cosine_matrix = np.zeros_like(costs, dtype=np.float64)
        for i, g in enumerate(feasible_gallery):
            for j, t in enumerate(wave):
                cos_sim = float(np.clip(np.dot(g.embedding, t.embedding), -1.0, 1.0))
                cosine_matrix[i, j] = cos_sim
                if math.isfinite(costs[i, j]) and cos_sim < similarity_threshold:
                    logger.debug(
                        "Rejected visual mismatch: %s (%s) -> %s | cos=%.3f < %.3f",
                        g.global_id,
                        g.camera_id,
                        t.tracklet_id,
                        cos_sim,
                        similarity_threshold,
                    )
                    costs[i, j] = math.inf
                elif not math.isfinite(costs[i, j]):
                    logger.debug(
                        "Rejected infeasible transition: %s (%s @ %.1f) -> %s (@ %.1f)",
                        g.global_id,
                        g.camera_id,
                        g.last_seen_seconds,
                        t.tracklet_id,
                        t.start_time,
                    )

        global_ids = [g.global_id for g in feasible_gallery]
        tracklet_ids = [t.tracklet_id for t in wave]
        result = match_tracklets(
            costs,
            global_ids,
            tracklet_ids,
            unmatched_cost=cost_threshold,
            max_match_cost=cost_threshold,
            id_allocator=allocator,
        )

        gid_to_idx = {gid: idx for idx, gid in enumerate(global_ids)}
        tid_to_idx = {tid: idx for idx, tid in enumerate(tracklet_ids)}

        for tid, assigned_gid in result.assignments.items():
            track_meta = track_by_id[tid]
            is_existing_match = tid in result.match_costs

            if is_existing_match:
                prev = gallery[assigned_gid]
                i = gid_to_idx[assigned_gid]
                j = tid_to_idx[tid]
                cos_sim = float(np.clip(cosine_matrix[i, j], 0.0, 1.0))
                dt_sec = int(round(max(0.0, track_meta.start_time - prev.last_seen_seconds)))

                client.merge_identity(
                    local_track_id=track_meta.local_track_id,
                    camera_id=track_meta.camera_id,
                    global_id=assigned_gid,
                    confidence_score=round(cos_sim, 4),
                    transition_time_seconds=dt_sec,
                )

                # Update in-memory gallery centroid & last-seen for downstream waves
                total_obs = prev.observation_count + track_meta.observation_count
                blended = (
                    prev.embedding * prev.observation_count
                    + track_meta.embedding * track_meta.observation_count
                )
                updated_vec = _l2_normalize(blended)
                gallery[assigned_gid] = GalleryState(
                    global_id=assigned_gid,
                    camera_id=track_meta.camera_id,
                    last_seen_seconds=max(prev.last_seen_seconds, track_meta.end_time),
                    observation_count=total_obs,
                    embedding=updated_vec if updated_vec is not None else track_meta.embedding,
                )
                matched_count += 1
                logger.info(
                    "MERGED %s -> %s | cos=%.4f | dt=%ds | cost=%.4f",
                    tid,
                    assigned_gid,
                    cos_sim,
                    dt_sec,
                    result.match_costs[tid],
                )
            else:
                client.merge_identity(
                    local_track_id=track_meta.local_track_id,
                    camera_id=track_meta.camera_id,
                    global_id=assigned_gid,
                    confidence_score=1.0,
                    transition_time_seconds=0,
                )
                gallery[assigned_gid] = GalleryState(
                    global_id=assigned_gid,
                    camera_id=track_meta.camera_id,
                    last_seen_seconds=track_meta.end_time,
                    observation_count=track_meta.observation_count,
                    embedding=track_meta.embedding,
                )
                minted_count += 1
                logger.info(
                    "NEW_ID %s -> %s (obs=%d)",
                    tid,
                    assigned_gid,
                    track_meta.observation_count,
                )

    summary = {
        "unassociated_groups": len(aggregated),
        "matched": matched_count,
        "minted": minted_count,
    }
    logger.info(
        "Cycle complete: groups=%d matched=%d minted=%d",
        summary["unassociated_groups"],
        summary["matched"],
        summary["minted"],
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MCMT Live ICT Association Worker")
    parser.add_argument(
        "--interval",
        type=float,
        default=2.0,
        help="Polling interval in seconds (default: 2.0)",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run a single association cycle and exit",
    )
    parser.add_argument(
        "--min-observations",
        type=int,
        default=1,
        help="Minimum frame observations required before processing a tracklet (default: 1)",
    )
    parser.add_argument(
        "--cost-threshold",
        type=float,
        default=0.55,
        help="Maximum combined Hungarian match cost (default: 0.55)",
    )
    parser.add_argument(
        "--similarity-threshold",
        type=float,
        default=None,
        help="Minimum cosine similarity gate (defaults to config/topology.json)",
    )
    parser.add_argument(
        "--api-url",
        type=str,
        default=None,
        help="Backend base URL (defaults to MCMT_API_URL / http://localhost:8001)",
    )
    return parser.parse_args()


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args()

    cfg = load_topology_config()
    appearance_cfg = cfg.get("vectors", {}).get("appearance", {})
    sim_threshold = (
        args.similarity_threshold
        if args.similarity_threshold is not None
        else float(appearance_cfg.get("similarity_threshold", 0.75))
    )
    api_url = args.api_url.rstrip("/") if args.api_url else get_api_base_url()
    topology = load_unified_topology()

    logger.info(
        "Starting Live ICT Worker | api=%s | sim_thresh=%.2f | cost_thresh=%.2f | interval=%.1fs",
        api_url,
        sim_threshold,
        args.cost_threshold,
        args.interval,
    )

    with ICTAssociationClient(base_url=api_url, timeout=15.0) as client:
        if args.once:
            run_association_cycle(
                client,
                topology,
                min_observations=args.min_observations,
                similarity_threshold=sim_threshold,
                cost_threshold=args.cost_threshold,
            )
            return 0

        try:
            while True:
                try:
                    run_association_cycle(
                        client,
                        topology,
                        min_observations=args.min_observations,
                        similarity_threshold=sim_threshold,
                        cost_threshold=args.cost_threshold,
                    )
                except (httpx.RequestError, httpx.HTTPStatusError) as exc:
                    logger.warning("Transient API error during ICT cycle: %s", exc)
                except Exception:
                    logger.exception("Unexpected error during ICT cycle")
                time.sleep(max(0.2, args.interval))
        except KeyboardInterrupt:
            logger.info("ICT worker stopped by user.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
