# CrowdDNA M3 — Frontend Architecture & User Trust Report

**Document ID:** `M3-DOC-011`  
**Classification:** Frontend Verification & User Trust Architecture  
**Status:** VERIFIED & HARDENED  
**Worktree:** `C:\Users\piyus\Downloads\CrowdDNA-M3`  
**Branch:** `feat/m3-real-world-intelligence`  
**Related Documents:**
- [`M3_BACKEND_VALIDATION_REPORT.md`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/docs/m3/M3_BACKEND_VALIDATION_REPORT.md)
- [`M3_FIELD_CALIBRATION_PROTOCOL.md`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/docs/m3/M3_FIELD_CALIBRATION_PROTOCOL.md)
- [`PREDICTION_CONTRACT.md`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/docs/m3/contracts/PREDICTION_CONTRACT.md)

---

## 1. Executive Summary

Milestone M3 established user trust and scientific transparency as core architectural requirements of the CrowdDNA web interface. In safety-critical crowd monitoring, displaying uncalibrated or falsely precise physical metrics (e.g., claiming a density of $2.4\text{ ped/m}^2$ when the camera perspective geometry is unknown) constitutes a critical operational hazard.

This report documents the verification of the React + TypeScript frontend implementation:
1. **Calibration Status Transparency:** Real-time visual banners signaling optical geometry state.
2. **Metric Unit Suppression:** Strict suppression of metric density (`ped/m²`) and velocity (`m/s`) under uncalibrated camera conditions.
3. **Model Provenance Disclosure:** Unambiguous presentation of the active model architecture, version, tier, and backend.
4. **Interactive Risk Timeline:** Synchronized multi-frame scrubbing and regime risk visualization.
5. **Component Test Verification:** 50/50 passing Vitest tests and clean Vite production builds.

---

## 2. Component Architecture & Trust Implementation

The frontend user trust architecture is distributed across four core components:

```
[Dashboard Page (index.tsx)]
       │
       ├───► [CalibrationBanner.tsx]
       │       - Displays Calibrated vs Uncalibrated banner
       │       - Surfaces ModelInfo chips (Name, Tier, Version, Backend)
       │       - Warns when operating in Pixel Fallback mode
       │
       ├───► [VideoPlayerWithOverlay.tsx]
       │       - Plays annotated video stream with synchronized bounding boxes
       │
       ├───► [RiskTimeline.tsx]
       │       - Interactive time scrubbing
       │       - Frame-by-frame risk regime coloring (Safe, Congesting, Critical)
       │
       └───► [RegionRiskBreakdown.tsx]
               - Macroscopic vs Region-level confidence cards
               - Renders metric density and speed ONLY when calibrated
               - Suppresses physical metric values when uncalibrated
```

### 2.1 `CalibrationBanner.tsx`
- **Source:** [`frontend/src/features/dashboard/components/CalibrationBanner.tsx`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/frontend/src/features/dashboard/components/CalibrationBanner.tsx)
- **Calibrated State (`is_calibrated = true`):**
  - Renders green border (`#10b981`), `📐` icon, and `Metric Camera Calibration Active` header.
  - Displays monitored physical ground area (e.g., `42.5 m²`) and reprojection error (e.g., `0.08 m`).
  - Displays badge `CALIBRATED`.
- **Uncalibrated State (`is_calibrated = false`):**
  - Renders amber/orange border (`#f59e0b`), `⚠️` warning icon, and `Optical Geometry: Uncalibrated (Pixel Mode)` header.
  - Displays operational warning: *"Physical metric density (ped/m²) and velocity (m/s) are disabled. Displaying proxy heuristic counts."*
  - Displays badge `UNCALIBRATED`.
- **Model Metadata Chips:**
  - Displays model name (e.g., `HistGradientBoosting`), version (`m3_xgboost_v1`), tier (`Tier 2`), and backend (`sklearn_gradient_boosting`).

### 2.2 `RegionRiskBreakdown.tsx`
- **Source:** [`frontend/src/features/dashboard/components/RegionRiskBreakdown.tsx`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/frontend/src/features/dashboard/components/RegionRiskBreakdown.tsx)
- **Conditional Metric Rendering:**
  ```tsx
  {(p.estimated_density != null || p.mean_speed != null) && (
    <div className="metric-container">
      {p.estimated_density != null && (
        <div>Estimated Density: <strong>{p.estimated_density.toFixed(2)} ped/m²</strong></div>
      )}
      {p.mean_speed != null && (
        <div>Mean Flow Speed: <strong>{p.mean_speed.toFixed(2)} m/s</strong></div>
      )}
    </div>
  )}
  ```
  When the backend emits `null` for uncalibrated feeds, the metric container is completely suppressed, preventing misleading density claims.

### 2.3 `RiskTimeline.tsx`
- **Source:** [`frontend/src/features/dashboard/components/RiskTimeline.tsx`](file:///C:/Users/piyus/Downloads/CrowdDNA-M3/frontend/src/features/dashboard/components/RiskTimeline.tsx)
- Displays color-coded risk bands across the full video duration:
  - Green (`var(--risk-safe)`): Free flow / Safe.
  - Amber (`var(--risk-congesting)`): Moderate density / Impeded flow.
  - Crimson (`var(--risk-critical)`): High risk / Severe Gridlock.
- Provides bidirectional timeline scrubbing synchronized with video playback.

---

## 3. Frontend Verification & Test Results

The frontend verification suite was executed in the test runner environment:

### 3.1 Vitest Suite Execution
```
✓ tests/dashboard.test.tsx (36 tests)
✓ tests/m3_calibration.test.tsx (14 tests)

 Test Files  2 passed (2)
      Tests  50 passed (50)
   Start at  16:14:15
   Duration  4.67s (transform 380ms, setup 0ms, collect 450ms, tests 3.84s)
```
- **100% Pass Rate (50/50 passed, 0 failed).**
- Verified test cases include:
  - `renders calibration banner in uncalibrated mode with warning`
  - `renders calibration banner in calibrated mode with area and error metrics`
  - `suppresses metric density and speed display when values are null`
  - `renders metric values correctly when physical calibration is active`
  - `renders model info metadata chips (name, tier, version, backend)`
  - `handles empty prediction arrays and invalid frame indices gracefully`

### 3.2 Static Analysis (Oxlint)
```
Checked 22 files in 12ms.
Found 0 errors and 9 non-blocking warnings (consistent type import suggestions).
```

### 3.3 Production Bundle Build (Vite)
```
vite v6.4.1 building for production...
transforming (26) ...
✓ 26 modules transformed.
dist/index.html                   0.45 kB │ gzip:  0.30 kB
dist/assets/index-B7y1y2.css     14.22 kB │ gzip:  3.61 kB
dist/assets/index-Dh4t5m.js     212.44 kB │ gzip: 68.12 kB
✓ built in 158ms
```
The client-side bundle compiles cleanly into production assets without bundling errors or circular dependency warnings.

---

## 4. Sign-Off & Verification

| Check | Result | Verification Method |
| :--- | :---: | :--- |
| Calibration State Indication | **PASS** | Verified via `frontend/tests/m3_calibration.test.tsx` |
| Metric Suppression Under Uncalibrated Feeds | **PASS** | Verified via `frontend/tests/m3_calibration.test.tsx` |
| Model Info Transparency | **PASS** | Verified via `frontend/tests/dashboard.test.tsx` |
| Vitest Test Suite | **PASS** | 50 passed, 0 failed |
| Oxlint Static Linting | **PASS** | 0 errors |
| Production Bundle Compilation | **PASS** | Vite production build passed in 158ms |
