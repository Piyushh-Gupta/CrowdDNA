# CrowdDNA — Strategic Future Roadmap: Post-M3.1 Evolution

**Document ID:** `M3-DOC-016`  
**Classification:** Strategic Engineering & Scientific Roadmap  
**Target Horizon:** Milestones M3.2 through M3.5  
**Worktree:** `C:\Users\piyus\Downloads\CrowdDNA-M3`  
**Branch:** `feat/m3-real-world-intelligence`  
**Date:** 2026-11-15  
**Related Documents:**
- [`M3_FINAL_ACCEPTANCE_REPORT.md`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/docs/m3/M3_FINAL_ACCEPTANCE_REPORT.md)
- [`M3_1_PILOT_EXECUTION_PLAN.md`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/docs/m3/M3_1_PILOT_EXECUTION_PLAN.md)
- [`M3_MODEL_SELECTION_REPORT.md`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/docs/m3/M3_MODEL_SELECTION_REPORT.md)

---

## 1. Executive Summary

Milestone M3 established the mathematical, geometric, and architectural baseline of CrowdDNA, culminating in the Stage Gate M3.1 human-annotated pilot benchmark.

This roadmap articulates the strategic progression from Milestone M3.2 through Milestone M3.5, defining how CrowdDNA advances from single-camera macroscopic heuristic distillation to an enterprise-grade, multi-camera, spatiotemporal crowd intelligence platform.

---

## 2. Milestone Architecture Roadmap (M3.2 – M3.5)

```
[M3.1: Ground-Truth Pilot] ──► 1,000 Human-Annotated Video Windows (8 Cameras)
            │
            ▼
[M3.2: Real-World Model Retraining & Transfer Evaluation]
  - Retrain HistGBDT & Causal TCN on empirical human ground truth
  - Camera-disjoint cross-validation & domain shift measurement
  - Isotonic probability calibration on real CCTV feeds
            │
            ▼
[M3.3: Advanced Crowd Interaction & Microscopic GNN Modeling]
  - Graph Attention Networks (GATv2) over pedestrian spatial graphs
  - Micro-turbulence, interpersonal pressure & shockwave propagation
  - Hybrid macro-micro dual-stream fusion
            │
            ▼
[M3.4: Multi-Camera Campus & Facility Intelligence]
  - Cross-camera pedestrian re-identification (ReID)
  - Topological facility transit graphs (corridors, concourses, exits)
  - Multi-view homography stitching & unified 3D coordinate space
            │
            ▼
[M3.5: Enterprise Production Hardening & Edge Appliance Deployment]
  - OAuth2/JWT enterprise IAM & API gateway rate limiting
  - Distributed Kubernetes deployment & Prometheus/Grafana observability
  - Turnkey edge RTSP appliance packaging (NVIDIA Jetson / Intel OpenVINO)
```

---

## 3. Detailed Milestone Specifications

### 3.1 Milestone M3.2 — Real-World Model Retraining & Cross-Dataset Validation
- **Objective:** Eliminate reliance on synthetic simulation data by training Tier 2 and Tier 3 models directly on the M3.1 human-annotated benchmark dataset.
- **Key Deliverables:**
  - Retrain `HistGradientBoostingClassifier`, `RandomForestClassifier`, and `TemporalTCNCrowdClassifier` on 1,000 real CCTV windows.
  - Implement Isotonic Regression and Temperature Scaling to calibrate probabilities against human consensus.
  - Evaluate out-of-domain generalization: Train on MOT20/PETS cameras, evaluate zero-shot transfer onto New York Grand Central concourse.
  - Publish peer-reviewed empirical benchmark comparing human rater reliability against automated vision models.

### 3.2 Milestone M3.3 — Advanced Crowd Interaction & Dual-Stream GNN Modeling
- **Objective:** Bridge macroscopic bulk flow dynamics with microscopic pedestrian-level force interactions.
- **Key Deliverables:**
  - Deploy Spatiotemporal Graph Attention Networks (GATv2) operating over dynamic Delaunay triangulation graphs.
  - Extract microscopic interaction features: interpersonal distance compression, anisotropic personal space intrusion, and directional divergence.
  - Develop a Dual-Stream Fusion Architecture: Macroscopic stream captures global density and momentum; Microscopic GNN captures localized bottleneck turbulence.
  - Real-time shockwave tracking: Detect backward-propagating stop-and-go waves prior to physical gridlock.

### 3.3 Milestone M3.4 — Operational Multi-Camera Intelligence
- **Objective:** Expand from single isolated camera viewports to campus-wide and transit-hub facility monitoring.
- **Key Deliverables:**
  - Multi-Camera Homography Stitching: Merge overlapping camera frustums into a continuous metric ground coordinate plane.
  - Facility Topological Graph: Model stations, stadiums, and terminals as directed flow networks connecting transit nodes.
  - Chokepoint & Ingress Balancing: Compute transit times and bottleneck buildup between sequential security and turnstile checkpoints.
  - Cross-Camera Re-Identification (ReID): Lightweight re-identification for tracking bulk group trajectories without individual biometric tracking.

### 3.4 Milestone M3.5 — Enterprise Deployment Hardening & Turnkey Edge Appliance
- **Objective:** Transition CrowdDNA into an enterprise-ready, hardened operational deployment package.
- **Key Deliverables:**
  - Enterprise Security & IAM: Implement OAuth2/OIDC authentication with role-based access control (RBAC).
  - API Gateway & Ingress: Deploy Envoy/Kong rate-limiting to protect inference workers from denial-of-service surges.
  - Observability & Telemetry: Prometheus metrics exporter for inference latency, GPU utilization, and camera FPS drops; Grafana dashboards for operations centers.
  - Turnkey Edge Appliance: Docker Compose and Kubernetes Helm charts optimized for NVIDIA Jetson Orin and Intel OpenVINO edge servers.

---

## 4. Hardware, Infrastructure & Performance Targets

| Milestone | Target Environment | Processing Hardware | Frame Rate / Latency | Memory Footprint |
| :--- | :--- | :--- | :---: | :---: |
| **M3.1 / M3.2** | Staging / Cloud API | x86-64 CPU (8-core) | 10–15 fps / $< 5\text{ ms}$ | $< 2\text{ GB}$ RAM |
| **M3.3** | GPU Workstation | NVIDIA RTX 4090 / A10G | 30 fps / $< 10\text{ ms}$ | $< 8\text{ GB}$ VRAM |
| **M3.4** | Multi-Stream Server | Dual NVIDIA L4 / A100 | $8\times 30\text{ fps}$ concurrent | $< 24\text{ GB}$ VRAM |
| **M3.5** | Edge Appliance | Jetson AGX Orin (64GB) | $4\times 30\text{ fps}$ RTSP | $< 16\text{ GB}$ Unified |

---

## 5. Strategic Timeline & Governance Gates

```
Q1 2027: Milestone M3.1 (Human Annotation Pilot & Benchmark Release)
├── Fleiss' Kappa >= 0.65 verification
└── Public benchmark dataset release

Q2 2027: Milestone M3.2 (Empirical Retraining & Transfer Validation)
├── Model retraining on empirical ground truth
└── Out-of-distribution camera transfer evaluation

Q3 2027: Milestone M3.3 (Dual-Stream GNN Microscopic Modeling)
├── GATv2 graph integration
└── Shockwave detection engine

Q4 2027: Milestone M3.4 & M3.5 (Multi-Camera & Enterprise Appliance)
├── Facility topological routing
└── Turnkey edge appliance packaging
```
