import json
from pathlib import Path
import sys
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from crowdflow_dna.detection.detector import Yolov8Detector
from crowdflow_dna.tracking.tracker import TwoStageByteTracker
from crowdflow_dna.measurement.counter import compute_gated_hybrid_count
from scripts.benchmark_perception import load_pets09_ground_truth
from scripts.evaluate_m4_3_counting import compute_metrics

cache_path = Path("data/experiments/m5/pets09_s2l1_holdout_dets_cache.json")
cache_path.parent.mkdir(parents=True, exist_ok=True)

p_imgs = sorted(list(Path("data/raw/pets2009/S2_L1_View_001").glob("*.jpg")), key=lambda p: int(p.stem.split("_")[-1]))[400:]
gt_all = load_pets09_ground_truth(Path("data/raw/pets2009/gt/gt.txt"))
gt_by_f = {}
for g in gt_all:
    if not g.ignore and g.frame_index >= 401:
        gt_by_f[g.frame_index] = gt_by_f.get(g.frame_index, 0) + 1

if not cache_path.exists():
    print("Running detector to populate cache...")
    det = Yolov8Detector("yolov8n.pt")
    batch_size = 32
    cached = {}
    for i in range(0, len(p_imgs), batch_size):
        chunk = p_imgs[i : i + batch_size]
        imgs = [cv2.imread(str(p)) for p in chunk]
        results = det._model(imgs, verbose=False, device=det.device, imgsz=1280, conf=0.15)
        for p, res in zip(chunk, results):
            f_idx = int(p.stem.split("_")[-1])
            dets = []
            if res.boxes is not None and len(res.boxes) > 0:
                for (x1, y1, x2, y2), c, cid in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy(), res.boxes.cls.cpu().numpy()):
                    if int(cid) == 0:
                        dets.append([float(x1), float(y1), float(x2), float(y2), float(c), 0])
            cached[str(f_idx)] = dets
    with open(cache_path, "w") as f:
        json.dump(cached, f)
    print(f"Saved {len(cached)} frames to {cache_path}")
else:
    print(f"Loading cached detections from {cache_path}...")
    with open(cache_path, "r") as f:
        cached = json.load(f)

# Evaluate different tracker configurations
print("\n--- TRACKER CONFIGURATION SWEEP ---")
for grace in [0, 1, 2]:
    tracker = TwoStageByteTracker(
        track_high_thresh=0.30,
        track_low_thresh=0.10,
        new_track_thresh=0.30,
        track_buffer=30,
        match_thresh=0.80,
        frame_rate=7,
        occlusion_grace_frames=grace,
        frame_bounds=(768, 576),
    )
    gt_list, trk_list, hyb_list = [], [], []
    for f_idx_int in sorted(int(k) for k in cached.keys()):
        dets = [tuple(d) for d in cached[str(f_idx_int)] if d[4] >= 0.20]
        tracks = tracker.update(dets)
        
        tot_area = sum(max(0.0, d[2] - d[0]) * max(0.0, d[3] - d[1]) for d in dets)
        coverage = tot_area / (768.0 * 576.0)
        hyb_c, _ = compute_gated_hybrid_count(dets, tracks, bbox_coverage_proxy=coverage, coverage_gate=0.10)
        
        g_c = gt_by_f.get(f_idx_int, 0)
        gt_list.append(g_c)
        trk_list.append(len(tracks))
        hyb_list.append(hyb_c)
    
    trk_m = compute_metrics(gt_list, trk_list)
    hyb_m = compute_metrics(gt_list, hyb_list)
    print(f"Grace={grace}: Track MAE={trk_m['mae']:.3f}, Bias={trk_m['signed_bias']:+.3f} | Hyb MAE={hyb_m['mae']:.3f}, Bias={hyb_m['signed_bias']:+.3f}")
