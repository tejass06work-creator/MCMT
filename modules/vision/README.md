MCMT Vision & Tracking Pipeline (vision_pipeline/)

Module Owner: Kavya (Computer Vision & Tracking Engineer)

System: Multi-Camera Multi-Target (MCMT) Tracking & Re-Identification System

This standalone edge module acts as the visual ingestion layer of the MCMT system. It ingests multi-camera video/RTSP feeds, detects people, maintains continuous single-camera tracklets via ByteTrack, extracts 256-dimensional OSNet appearance embeddings, and streams validated payloads asynchronously to the FastAPI backend.

1. Directory Architecture

vision_pipeline/
├── config/
│   └── camera_config.yaml        # Default camera ID, video source, thresholds, and backend URL
├── weights/
│   ├── yolov8n.onnx              # Exported YOLOv8 detection model (Opset 17, dynamic batch)
│   └── osnet_x1_0_256d.onnx      # Exported OSNet + 256-D orthogonal projection + L2 norm
├── src/
│   ├── detectors/
│   │   └── yolo_infer.py         # YOLOv8 person-only detection & ByteTrack execution
│   ├── trackers/
│   │   └── bytetrack_impl.py     # Parses confirmed local_track_id and bounding boxes
│   ├── extractors/
│   │   └── osnet_infer.py        # Crops detections (256x128) and extracts 256-D Re-ID vectors
│   └── networking/
│       └── api_client.py         # Thread-pooled async HTTP client for Tejas's FastAPI backend
├── main_pipeline.py              # Main multi-camera orchestration loop with CLI flags
├── export_models_onnx.py         # Exports YOLOv8 and OSNet-256D to ONNX for TensorRT
├── mock_backend.py               # Standalone FastAPI mock server for local integration testing
├── test_contract.py              # Pydantic schema validation check against TrackletPayload
└── requirements.txt              # UTF-8 pinned dependencies


2. Environment Setup (Windows PowerShell)

Navigate to the module directory:

cd vision_pipeline


Create and activate the virtual environment:

python -m venv venv
.\venv\Scripts\Activate.ps1


Install dependencies:

pip install -r requirements.txt


3. Running the Vision Pipeline

Single Camera (Using config/camera_config.yaml defaults)

python main_pipeline.py


Multi-Camera Execution (CLI Overrides)

Launch independent camera workers simultaneously across separate terminals using --camera-id and --source:

Camera 1 (Live Webcam):

python main_pipeline.py --camera-id Cam_01_Entrance --source 0


Camera 2 (Video File or RTSP Stream):

python main_pipeline.py --camera-id Cam_02_Corridor --source "test_video_mcmt.mp4"


Headless Mode (No OpenCV GUI window, recommended for 3+ feeds):

python main_pipeline.py --camera-id Cam_03_Cafeteria --source "rtsp://..." --no-gui


(Press q in any active OpenCV window or Ctrl+C in the terminal to exit cleanly.)

4. Team Integration Contracts

A. Backend Data Contract (POST /api/v1/tracking/update)

Every active tracklet is cached per local_track_id and dispatched asynchronously matching Tejas's Pydantic TrackletPayload schema:

{
  "camera_id": "Cam_01_Entrance",
  "local_track_id": 1,
  "timestamp": 1726712345.67,
  "bbox": [120, 80, 280, 410],
  "appearance_vector": [0.015, -0.042, "... 256 L2-normalized floats ..."]
}


To verify payload delivery locally without running the full Docker stack:

# Terminal 1
python mock_backend.py

# Terminal 2
python main_pipeline.py --camera-id Cam_01_Entrance --source 0


B. TensorRT / Hardware Optimization Handoff

To regenerate the .onnx artifacts for Abhishek's TensorRT engine builder (build_engine.py):

python export_models_onnx.py


weights/yolov8n.onnx — Input: [batch, 3, 640, 640]

weights/osnet_x1_0_256d.onnx — Input: [batch, 3, 256, 128], Output: [batch, 256] (includes deterministic 512 -> 256 projection and L2 normalization).