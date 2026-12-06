"""Backend API and schema integration tests for M3.4 and M3.5.

Verifies serialization of pedestrian counting, region measurements,
indicators, and virtual lines through the Inference API DTOs.
"""

from __future__ import annotations

from crowdflow_dna.api.schemas.inference import (
    IndicatorDTO,
    InferenceResultDTO,
    RegionMeasurementDTO,
    TimelineEntryDTO,
    VirtualLineDTO,
)


def test_timeline_entry_m3_fields_serialization():
    indicator = IndicatorDTO(
        indicator_id="IND_OCCUPANCY",
        name="High Local Occupancy",
        state="HIGH",
        value=0.62,
        unit="ratio",
        region_id="lobby",
        timestamp_s=2.5,
        window_duration_s=3.0,
        explanation="Region 'lobby' bbox coverage proxy is 0.62.",
        confidence=0.92,
        evidence={"coverage": 0.62, "active_peds": 34},
    )

    reg = RegionMeasurementDTO(
        region_id="lobby",
        region_name="Main Lobby",
        pedestrian_count=34,
        occupancy_ratio=0.75,
        bbox_coverage_proxy=0.62,
        stagnant_ratio=0.20,
        counterflow_ratio=0.10,
        flow_order_param=0.88,
        mean_speed_px_s=18.5,
        status="VALID",
    )

    entry = TimelineEntryDTO(
        frame_index=25,
        predictions=[],
        pedestrian_count=45,
        active_tracks=42,
        unique_identities=58,
        bbox_coverage_proxy=0.38,
        flow_order_param=0.85,
        stagnant_ratio=0.15,
        counterflow_ratio=0.08,
        density_mode="IMAGE_PROXY",
        region_measurements=[reg],
        indicators=[indicator],
    )

    d = entry.model_dump()
    assert d["frame_index"] == 25
    assert d["pedestrian_count"] == 45
    assert d["active_tracks"] == 42
    assert d["density_mode"] == "IMAGE_PROXY"
    assert len(d["indicators"]) == 1
    assert d["indicators"][0]["state"] == "HIGH"
    assert d["indicators"][0]["evidence"]["active_peds"] == 34


def test_inference_result_m3_fields():
    line = VirtualLineDTO(
        line_id="gate_north",
        line_name="North Turnstiles",
        in_count=120,
        out_count=45,
        net_flow=75,
        flow_rate_per_sec=2.5,
    )

    result = InferenceResultDTO(
        timeline=[],
        virtual_lines=[line],
        measurement_summary={
            "mean_pedestrian_count": 28.5,
            "peak_pedestrian_count": 52,
            "total_unique_identities": 140,
            "dominant_flow_state": "Laminar",
        },
    )

    d = result.model_dump()
    assert len(d["virtual_lines"]) == 1
    assert d["virtual_lines"][0]["net_flow"] == 75
    assert d["measurement_summary"]["peak_pedestrian_count"] == 52
