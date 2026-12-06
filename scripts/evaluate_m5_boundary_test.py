import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cv2
from crowdflow_dna.detection.detector import Yolov8Detector
from crowdflow_dna.tracking.tracker import TwoStageByteTracker
from crowdflow_dna.measurement.counter import compute_gated_hybrid_count
from scripts.benchmark_perception import load_pets09_ground_truth
from scripts.evaluate_m4_3_counting import compute_metrics

det = Yolov8Detector("yolov8n.pt")
p_imgs = sorted(list(Path("data/raw/pets2009/S2_L1_View_001").glob("*.jpg")), key=lambda p: int(p.stem.split("_")[-1]))[400:]
gt_all = load_pets09_ground_truth(Path("data/raw/pets2009/gt/gt.txt"))
gt_by_f = {}
for g in gt_all:
    if not g.ignore and g.frame_index >= 401:
        gt_by_f[g.frame_index] = gt_by_f.get(g.frame_index, 0) + 1

tracker = TwoStageByteTracker(0.30, 0.10, 0.30, 30, 0.80, frame_rate=7, occlusion_grace_frames=2, frame_bounds=(768, 576))

gt_list, trk_list, hyb_list = [], [], []
for p in p_imgs:
    f_idx = int(p.stem.split("_")[-1])
    img = cv2.imread(str(p))
    res = det._model([img], verbose=False, device=det.device, imgsz=1280, conf=0.20)[0]
    dets = []
    if res.boxes is not None and len(res.boxes) > 0:
        for (x1, y1, x2, y2), c, cid in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy(), res.boxes.cls.cpu().numpy()):
            if int(cid) == 0 and float(c) >= 0.20:
                dets.append((float(x1), float(y1), float(x2), float(y2), float(c), 0))
    tracks = tracker.update(dets)
    frame_area = 768.0 * 576.0
    tot_area = sum(max(0.0, d[2] - d[0]) * max(0.0, d[3] - d[1]) for d in dets)
    coverage = tot_area / frame_area
    hyb_c, _ = compute_gated_hybrid_count(dets, tracks, bbox_coverage_proxy=coverage, coverage_gate=0.10)
    g_c = gt_by_f.get(f_idx, 0)
    gt_list.append(g_c)
    trk_list.append(len(tracks))
    hyb_list.append(hyb_c)

print("TRACK METRICS:", compute_metrics(gt_list, trk_list))
print("HYBRID METRICS:", compute_metrics(gt_list, hyb_list))
