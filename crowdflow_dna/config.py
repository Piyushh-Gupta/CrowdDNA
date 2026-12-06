"""
CrowdFlow DNA — Inference Pipeline Configuration

Architectural Note:
This configuration module governs the inference pipeline, which operates in
2D image space (pixels). Constants like PROXIMITY_RADIUS are in pixel units
because the pipeline lacks camera calibration.

This is intentionally separate from `configs/default.yaml`, which governs
the training simulation space where coordinates are physical (metres).
Do not collapse this boundary.
"""

# Video Ingestion
MAX_FILE_SIZE_MB = 200
MAX_DURATION_SECONDS = 300
FRAME_SAMPLE_RATE = 3  # Process every 3rd frame (e.g., 8.33 FPS at 25 FPS)

# Detection & Tracking
DETECTOR_MODEL_PATH = "yolov8s.pt"
DETECTOR_FALLBACK_MODEL_PATH = "yolov8n.pt"
DETECTOR_IMGSZ = 1600
DETECTOR_CPU_IMGSZ = 1280
CONFIDENCE_THRESHOLD = 0.12
NMS_IOU_THRESHOLD = 0.65
DETECTOR_MAX_DET = 1000
IOU_THRESHOLD = 0.45
TRACKER_TYPE = "botsort"
TRACKER_HIGH_THRESH = 0.16
TRACKER_LOW_THRESH = 0.10
TRACKER_NEW_THRESH = 0.14
TRACKER_BUFFER = 45
TRACKER_MATCH_THRESH = 0.88
TRACKER_FUSE_SCORE = False

# Graph Construction
PROXIMITY_RADIUS = 50.0  # Pixels (distance threshold for edges)
GRID_ROWS = 10
GRID_COLS = 10

# Performance & Scalability Settings
PERFORMANCE_MAX_BATCH_SIZE = 32
PERFORMANCE_BATCH_TIMEOUT_MS = 50
PERFORMANCE_CACHE_MAX_SIZE = 1000
PERFORMANCE_CACHE_TTL_SECONDS = 300
PERFORMANCE_MAX_THREADS = 10
PERFORMANCE_MAX_PROCESSES = 4
PERFORMANCE_PROFILER_SAMPLING_RATE = 1.0

# Operations & Reliability Settings
OPERATIONS_SLO_LATENCY_MS = 200
OPERATIONS_MAINTENANCE_TIMEOUT_SEC = 300
OPERATIONS_DRAIN_TIMEOUT_SEC = 60
OPERATIONS_ALERT_THROTTLING_WINDOW_SEC = 300
OPERATIONS_INCIDENT_ESCALATION_SEC = 900
OPERATIONS_RETRY_INTERVAL_SEC = 5
OPERATIONS_DIAGNOSTIC_SAMPLING = 0.1
OPERATIONS_REPORT_LIMIT = 100

# Security & Compliance Settings
SECURITY_MIN_CERTIFICATION_SCORE = 95
SECURITY_ALLOWED_LICENSES = ("MIT", "Apache-2.0", "BSD-3-Clause", "Python-2.0")
SECURITY_MAX_DEPENDENCY_CVSS = 7.0
SECURITY_ALLOWED_TLS_VERSIONS = ("TLSv1.2", "TLSv1.3")
SECURITY_SECRET_SCAN_ENABLED = True
SECURITY_SCAN_CACHE_TTL = 3600
SECURITY_ALLOWED_CSP_POLICIES = ("default-src 'self'",)
SECURITY_REQUIRED_HEADERS = ("Strict-Transport-Security", "X-Content-Type-Options", "X-Frame-Options")
SECURITY_MAX_FINDINGS_PER_REPORT = 1000