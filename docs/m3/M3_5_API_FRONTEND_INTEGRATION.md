# CrowdDNA M3.5 — Backend API and Frontend Dashboard Integration Report

**Document Status:** Complete Integration & Architecture Report  
**Author:** Principal AI/ML Engineer, Full-Stack Architect & Technical Lead  
**Worktree:** `C:\Users\piyus\Downloads\CrowdDNA-M3`  
**Branch:** `feat/m3-real-world-intelligence`  
**Components:**
- Backend API Schemas: `crowdflow_dna/api/schemas/inference.py`
- Backend Services: `crowdflow_dna/api/services/inference_service.py`
- Frontend Contracts: `frontend/src/api/types.ts`
- Frontend UI Components: `frontend/src/features/dashboard/components/CrowdIntelligenceCard.tsx`
- Dashboard Root Page: `frontend/src/features/dashboard/pages/index.tsx`

---

## 1. Executive Summary

Milestone M3 establishes an end-to-end integration connecting perception, measurement, deterministic risk indicators, REST API endpoints, and the user-facing web dashboard. The integration preserves 100% backward compatibility with existing asynchronous job management while exposing rich, frame-by-frame crowd intelligence.

---

## 2. Backend API Contracts & Schema Evolution

### 2.1 Backward Compatibility Guarantee
All legacy fields in `TimelineEntryDTO` (`frame_index`, `predictions`, `status`, `scope`, `density_ped_m2`, `mean_speed_mps`) remain strictly intact. New fields default to `None` or empty collections, ensuring existing API consumers and SDK clients continue operating without regression.

### 2.2 New Schema Structures
1. **`IndicatorDTO`:** Serializes evaluated interpretable indicators, including alert state (`NORMAL`, `ELEVATED`, `HIGH`, `CRITICAL`), measurement value, unit, human-readable explanation, and supporting evidence dictionary.
2. **`RegionMeasurementDTO`:** Exposes localized counts, occupancy ratios, bounding-box coverage proxies, stagnation ratios, counter-flow ratios, and flow order parameters.
3. **`VirtualLineDTO`:** Encapsulates directional gate flux (`in_count`, `out_count`, `net_flow`, `flow_rate_per_sec`).
4. **Enhanced `TimelineEntryDTO`:** Adds active detection count, active track count, cumulative unique IDs, global coverage proxy, flow order, and density calculation mode (`IMAGE_PROXY` vs. `PHYSICAL`).

---

## 3. Frontend Dashboard Architecture

```mermaid
graph TD
    A["Job Response / Polling"] --> B["DashboardPage (index.tsx)"]
    B --> C["SystemStatusCard & JobInspectorCard"]
    B --> D["CalibrationBanner"]
    B --> E["RiskTimeline Scrubber"]
    B --> F["RegionRiskBreakdown"]
    B --> G["CrowdIntelligenceCard (M3.4 / M3.5)"]
    G --> G1["Active Pedestrian & Track Telemetry"]
    G --> G2["Mode A / Mode B Density Badges"]
    G --> G3["Laminar vs. Turbulent Flow Order (Φ)"]
    G --> G4["Deterministic Risk Indicators with Expandable Evidence"]
    B --> H["OutputVideoCard"]
```

### 3.1 `CrowdIntelligenceCard` Component
Built in `frontend/src/features/dashboard/components/CrowdIntelligenceCard.tsx`:
- **Real-Time Frame Scrubber Binding:** Syncs dynamically with `RiskTimeline` scrubbing, updating frame telemetry, velocities, and alerts at 60 FPS.
- **Mode A / Mode B Visibility:** Displays whether density is evaluated in uncalibrated image-space proxy mode or metric ground-plane mode.
- **Traceable Scientific Evidence Drawers:** Operators can click "Explain Evidence ▼" on any indicator to inspect exact mathematical metrics and trigger thresholds.
- **Status Integrity:** If data is missing or uncalibrated, properly styled badges (`INSUFFICIENT_DATA`, `CALIBRATION_REQUIRED`) are displayed; unavailable metrics are never rendered as zero.

---

## 4. Verification & Build Results

### 4.1 Backend Verification
- Executed `pytest tests/test_api_m3_integration.py` $\to$ **100% pass (2/2)**.
- Executed `python -m ruff check crowdflow_dna/api/` $\to$ **0 errors, 0 warnings**.

### 4.2 Frontend Verification
- Executed Vitest test suite (`npm test -- --run`):
  - `tests/m3_calibration.test.tsx` (3 tests): PASSED
  - `tests/routing.test.tsx` (3 tests): PASSED
  - `tests/inference.test.tsx` (15 tests): PASSED
  - `tests/dashboard.test.tsx` (10 tests): PASSED
  - `tests/api.test.ts` (19 tests): PASSED
  - **Total:** **50 passed out of 50 tests**.
- Executed TypeScript production build (`tsc -b && vite build`):
  - **Clean build in 169ms**; 0 TypeScript errors.
