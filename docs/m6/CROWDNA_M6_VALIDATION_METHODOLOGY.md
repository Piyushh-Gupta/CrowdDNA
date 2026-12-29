# CrowdDNA M6 — Scientific Validation Methodology

**Orchestrator:** [`crowdflow_dna/benchmark/scientific_validation.py`](file:///c:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/benchmark/scientific_validation.py)  
**CLI Entrypoint:** [`crowdflow_dna/benchmark/scientific_cli.py`](file:///c:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/benchmark/scientific_cli.py)  
**Scenario Suite:** [`crowdflow_dna/benchmark/scenarios.py`](file:///c:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/benchmark/scenarios.py)  
**Tracked Manifest:** [`crowdflow_dna/benchmark/manifests/m6_validation_summary.json`](file:///c:/Users/piyus/Downloads/CrowdDNA-M4/crowdflow_dna/benchmark/manifests/m6_validation_summary.json)

---

## 1. Frozen M5 Perception Baseline

All M6 evaluations preserve frozen M5 detection, tracking, and counting parameters:
- `yolov8s.pt`, GPU `imgsz = 1600`, CPU `imgsz = 1280`, `conf = 0.12`, `nms_iou = 0.65`, `max_det = 1000`.
- `botsort` (`high = 0.16`, `low = 0.10`, `new = 0.14`, `track_buffer = 45`, `match = 0.88`, `fuse_score = False`, `gmc = none`).
- `FRAME_SAMPLE_RATE = 3`, CSRNet `(1280, 720)`, `sha256_prefix = 85930bb58574fed1`.

---

## 2. Anti-Leakage Partitioning & Non-Circular Labeling

1. **Disjoint Sequence & Physics Splits:**
   - **Controlled Physics Scenarios (`14` types):** Distinct seeds **and** split-specific physical scale/speed/noise/wave-period perturbations (`SPLIT_PHYSICS`) across `dev` `(101, 102)`, `val` `(201, 202)`, and `held_out` `(301, 302, 303)`.
   - **Real-World Video Sequences:** `dev` (`MOT20-01`), `val` (`MOT20-02`, `PETS2009 S2.L2`), `held_out` (`MOT20-03`, `MOT20-05`, `Mall Dataset`), `calibration_ref` (`PETS2009 S2.L1 View_001`).
2. **Independent Physical Labels & Boundary Non-Teleportation:**
   - Every scenario label (`ControlledEventLabel`) is derived purely from physical trajectory phases (inflow ramps, waiting stops, packing zones, crossing geometry, or multi-factor stalls).
   - Boundary wrap-arounds assign new track IDs (`_wrap_toroidal_with_new_ids`) rather than teleporting IDs `-1160 px` across FOV edges.

---

## 3. Complete 14-Scenario Suite (Positive & Challenging Negative Controls)

- Negative/Control scenarios: `free_flow`, `dense_orderly_transit` (high union occupancy positive, negative for slowdown/bottleneck/congestion), `detector_dropout_fluctuations`, `short_pause_and_jitter`, `bidirectional_laminar` (negative control for `IND_DIVERGENCE` & `IND_COMBINED_CONGESTION`), `crossing_flows`.
- Positive phenomenon scenarios: `increasing_inflow` (`IND_ACCUMULATION`), `sustained_stationary` (`IND_MOVEMENT_REDUCTION` positive / `IND_BOTTLENECK` negative), `disruptive_counterflow` (`IND_COUNTER_FLOW`), `chaotic_multidirectional_mix` (`IND_DIVERGENCE`), `localized_bottleneck` (`IND_OCCUPANCY`, `IND_MOVEMENT_REDUCTION`, `IND_BOTTLENECK`), `stop_and_go_waves` (`IND_FLOW_INSTABILITY`), `multi_factor_congestion_onset` (`IND_COMBINED_CONGESTION` structural mechanics + occupancy/slowdown/counterflow), `radial_expansion_contraction`.

---

## 4. Statistical Uncertainty, Sampling-Rate & Graduated Evidence Reporting

- **Autocorrelation Handling:** Circular block bootstrap `95%` F1 confidence intervals (`f1_block_bootstrap_95ci`, `n_boot = 200`, `block_size = 6`), plus **both** `false_alarm_episodes_per_min` and `false_alarm_frames_per_min`.
- **Sampling-Rate Invariance:** Held-out evaluation compares `sample_rate = 3` (`3.33 Hz`) vs `1` (`10 Hz`) with time-constant EMA velocity smoothing (`tau = 0.25s`, selected on `dev + val` before touching `held_out`).
- **Graduated Indicator Classification:** Assigns `REFERENCE_MEASUREMENT_EVALUATED`, `CONTROLLED_SCENARIO_VERIFIED`, or `UNVALIDATED_EXPERIMENTAL_HEURISTIC` individually per indicator rather than blanket labeling.
