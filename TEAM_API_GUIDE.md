# MCMT Backend — Team API Integration Guide

## Service URLs & Infrastructure

| Service | URL / Port | Purpose |
| :--- | :--- | :--- |
| **Live Monitoring Dashboard** | `http://localhost:8001/dashboard` | Offline-capable UI for live tracking, topology, bot & attendance |
| **FastAPI Base URL** | `http://localhost:8001` | Core MCMT REST API |
| **Swagger / OpenAPI UI** | `http://localhost:8001/docs` | Interactive API docs & testing |
| **Qdrant Dashboard** | `http://localhost:6333/dashboard` | Vector DB collections (`appearance_embeddings`, `face_embeddings`) |
| **Health Check** | `GET http://localhost:8001/health` | Live status of PostgreSQL, Qdrant, and Redis |
| **PostgreSQL** | `localhost:5433` (`mcmt_tracking`) | Persistent tables: `students`, `attendance`, `live_locations` |
| **Redis** | `localhost:6380` | Real-time `live_location:<identifier>` cache (24h TTL, flushed to Postgres every 5s) |

> **Error Response Format**: All 4xx/5xx errors return structured JSON: `{"status": "error", "detail": "..."}`.

---

## Dev 2 — Kavya (Edge Camera Ingestion)

### 1. Ingest Local Tracklet Embedding
`POST /api/v1/tracking/update`

Pushes a 256-D OSNet appearance embedding and bounding box for a camera-local tracklet into Qdrant (`appearance_embeddings`) with `global_id: null`.

**Request Body:**
```json
{
  "camera_id": "Cam_02_Corridor",
  "local_track_id": 42,
  "timestamp": 1726712345.67,
  "bbox": [120, 180, 320, 580],
  "appearance_vector": [0.05, 0.1, "... (256 floats total)"]
}
```

**Response (`200 OK`):**
```json
{
  "status": "ingested",
  "point_id": "58ed7a21-5bf2-4ffa-840c-1c15edb279db"
}
```

---

## Dev 3 — Vinuthna (Face Recognition Attendance & Telegram NLP Bot)

### 1. Register Student Profile
`POST /api/v1/attendance/register`

Seeds a student in PostgreSQL (`students` table) before attendance tracking begins.

**Request Body:**
```json
{
  "name": "Tejas",
  "roll_number": "1BY24A1175"
}
```

**Response (`200 OK`):**
```json
{
  "status": "success",
  "message": "Tejas added to database."
}
```

---

### 2. Enroll 512-D FaceNet Embedding
`POST /api/v1/attendance/face/register`

Stores a 512-D FaceNet vector in Qdrant (`face_embeddings`) linked to the student's roll number and name.

**Request Body:**
```json
{
  "student_roll_no": "1BY24A1175",
  "student_name": "Tejas",
  "face_vector": [0.01, -0.02, "... (512 floats total)"]
}
```

**Response (`200 OK`):**
```json
{
  "status": "registered",
  "point_id": "a1b2c3d4-0000-4000-8000-000000000001",
  "student_roll_no": "1BY24A1175",
  "student_name": "Tejas"
}
```

---

### 3. Search Enrolled Faces
`POST /api/v1/attendance/face/search`

Queries `face_embeddings` for top cosine-similarity matches above `threshold`.

**Request Body:**
```json
{
  "face_vector": [0.01, -0.02, "... (512 floats total)"],
  "threshold": 0.75,
  "limit": 3
}
```

**Response (`200 OK`):**
```json
{
  "matches": [
    {
      "point_id": "a1b2c3d4-0000-4000-8000-000000000001",
      "student_roll_no": "1BY24A1175",
      "student_name": "Tejas",
      "score": 0.9999999
    }
  ]
}
```

---

### 4. Mark Attendance & Update Live Location
`POST /api/v1/attendance/mark`

Logs a verified attendance record in PostgreSQL (`attendance`) and updates the student's live location in Redis (which is automatically synced to PostgreSQL `live_locations`).

**Request Body:**
```json
{
  "student_roll_no": "1BY24A1175",
  "camera_id": "Cam_01_Classroom",
  "confidence_score": 0.95,
  "timestamp": 1796533636.2
}
```

**Response (`200 OK`):**
```json
{
  "status": "success",
  "message": "Attendance verified for Tejas at Cam_01_Classroom"
}
```

---

### 5. Query Attendance Logs
`GET /api/v1/attendance/logs?roll_number=1BY24A1175&camera_id=Cam_01_Classroom&limit=50`

Returns attendance history joined with student names, ordered newest first. All query parameters are optional.

**Response (`200 OK`):**
```json
[
  {
    "student_name": "Tejas",
    "roll_number": "1BY24A1175",
    "camera_id": "Cam_01_Classroom",
    "confidence_score": 0.95,
    "timestamp": "2026-12-06T05:07:16.200000+00:00"
  }
]
```

---

### 6. List Registered Students
`GET /api/v1/attendance/students`

Returns all registered students from PostgreSQL ordered alphabetically by `name`.

**Response (`200 OK`):**
```json
[
  {
    "roll_number": "1BY24A9999",
    "name": "Arjun"
  },
  {
    "roll_number": "1BY24A1175",
    "name": "Tejas"
  }
]
```

---

### 7. Query Student Last Known Location (Bot Lookup with DB Fallback)
`GET /api/v1/bot/location/{student_name}`

Checks Redis first; if expired or missing, falls back to PostgreSQL `live_locations` and re-warms Redis. Returns `404` if not found in either store.

**Response (`200 OK`):**
```json
{
  "student_name": "Tejas",
  "last_known_location": "Cam_02_Corridor",
  "timestamp": "2026-12-06T05:07:22.960509+00:00",
  "status": "Found"
}
```

---

### 8. List All Active Live Locations
`GET /api/v1/bot/live`

Returns all active tracked identities currently cached in Redis.

**Response (`200 OK`):**
```json
{
  "active_count": 1,
  "locations": [
    {
      "student_name": "Tejas",
      "roll_number": "1BY24A1175",
      "last_known_location": "Cam_02_Corridor",
      "timestamp": "2026-12-06T05:07:22.960509+00:00"
    }
  ]
}
```

---

## Dev 4 — Abhishek (Cross-Camera Re-ID & Global Merging)

### 1. Fetch Unassociated Tracklets
`GET /api/v1/tracking/unassociated?since_timestamp=0.0&limit=100&include_vectors=false`

Returns recent tracklets from Qdrant whose `global_id` is still `null`. Pass `include_vectors=true` to include each point's 256-D `"vector"` array.

**Response (`200 OK`, with `include_vectors=true`):**
```json
{
  "count": 1,
  "tracklets": [
    {
      "point_id": "58ed7a21-5bf2-4ffa-840c-1c15edb279db",
      "vector": [0.05, 0.1, "... (256 floats)"],
      "payload": {
        "camera_id": "Cam_02_Corridor",
        "local_track_id": 42,
        "timestamp": 1726712345.67,
        "bbox": [120, 180, 320, 580],
        "global_id": null
      }
    }
  ]
}
```

---

### 2. Fetch Active Global Gallery
`GET /api/v1/tracking/gallery?since_timestamp=0.0`

Aggregates all associated Qdrant `appearance_embeddings` points by `global_id`, returning each identity's last camera, first/last seen timestamps, observation count, and L2-normalized 256-D centroid vector.

**Response (`200 OK`):**
```json
{
  "count": 1,
  "identities": [
    {
      "global_id": "GID_000005",
      "last_camera_id": "Cam_03_Cafeteria",
      "first_seen": 1796803866.12,
      "last_seen": 1796803931.92,
      "observation_count": 9,
      "centroid_vector": [0.05, -0.02, "... (256 L2-normalized floats)"]
    }
  ]
}
```

---

### 3. Search Similar Tracklets
`POST /api/v1/tracking/search`

Searches Qdrant (`appearance_embeddings`) for the top-K visually similar tracklets, optionally filtered by `min_timestamp`.

**Request Body:**
```json
{
  "appearance_vector": [0.05, 0.1, "... (256 floats total)"],
  "min_timestamp": 1726712000.0,
  "limit": 5
}
```

**Response (`200 OK`):**
```json
{
  "matches": [
    {
      "point_id": "58ed7a21-5bf2-4ffa-840c-1c15edb279db",
      "score": 0.9999999,
      "payload": {
        "camera_id": "Cam_02_Corridor",
        "local_track_id": 42,
        "timestamp": 1726712345.67,
        "bbox": [120, 180, 320, 580],
        "global_id": null
      }
    }
  ]
}
```

---

### 4. Merge Local Tracklet to Global Identity
`POST /api/v1/tracking/merge`

Assigns a confirmed `global_id` to matching Qdrant tracklet points and updates Redis live location (which is flushed to PostgreSQL `live_locations` every 5 seconds).

**Request Body:**
```json
{
  "local_track_id": 42,
  "camera_id": "Cam_02_Corridor",
  "global_id": "Tejas",
  "confidence_score": 0.92,
  "transition_time_seconds": 35
}
```

**Response (`200 OK`):**
```json
{
  "status": "merged",
  "camera_id": "Cam_02_Corridor",
  "local_track_id": 42,
  "global_id": "Tejas"
}
```

---

### 5. Reconstruct Global Cross-Camera Trajectory
`GET /api/v1/tracking/trajectory/{global_id}`

Fetches all Qdrant observations tagged with `global_id`, sorts them chronologically, and groups consecutive observations per `(camera_id, local_track_id)` into segments. Returns `404` if no observations exist.

**Response (`200 OK`):**
```json
{
  "global_id": "Arjun",
  "camera_sequence": [
    "Cam_01_Classroom",
    "Cam_02_Corridor",
    "Cam_03_Cafeteria"
  ],
  "total_observations": 6,
  "segments": [
    {
      "camera_id": "Cam_01_Classroom",
      "local_track_id": 101,
      "entry_time": 1726712300.0,
      "exit_time": 1726712302.0,
      "observation_count": 2
    }
  ]
}
```

---

### 6. Anchor Provisional / Unassociated Tracklet to Named Student
`POST /api/v1/tracking/anchor`

Bridges classroom face recognition with anonymous ICT tracks by finding the closest unassociated or provisional `GID_*` tracklet at `camera_id` within `timestamp ± window_seconds`, relabeling all its Qdrant points across cameras to `student_name`, and promoting its Redis `live_location`.

**Request Body:**
```json
{
  "student_name": "Meera",
  "student_roll_no": "1BY24A8888",
  "camera_id": "Cam_01_Classroom",
  "timestamp": 1796805000.0,
  "window_seconds": 15.0
}
```

**Response (`200 OK`):**
```json
{
  "status": "anchored",
  "global_id": "Meera",
  "previous_global_id": "GID_000009",
  "updated_points": 3
}
```

---

## Dashboard Demo Trigger

### Trigger 3-Camera Live Simulation
`POST /api/v1/demo/simulate`

Accepts an optional JSON body (`{"student_name": "Arjun", "roll_number": "1BY24A9999"}`). Starts an async 5-second background simulation walking the student from `Cam_01_Classroom` -> `Cam_02_Corridor` -> `Cam_03_Cafeteria`.

**Response (`200 OK`):**
```json
{
  "status": "simulation_started",
  "student_name": "Arjun"
}
```
