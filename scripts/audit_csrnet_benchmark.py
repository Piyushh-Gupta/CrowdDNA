"""Audit and reproduction script for CSRNet density estimation benchmark."""

from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent.parent

def main():
    json_path = ROOT / "data" / "experiments" / "diagnostics" / "density_model_comparison_full.json"
    if not json_path.exists():
        print(f"Error: {json_path} does not exist")
        return

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    print("================================================================================")
    print("AUDIT: DENSITY MODEL COMPARISON BENCHMARK ARTIFACT")
    print("================================================================================")
    print(f"Timestamp: {data.get('timestamp')}")
    print(f"Experiment ID: {data.get('experiment_id')}")
    print(f"Models: {list(data.get('models_evaluated', {}).keys())}")
    print()

    for sc_id, sc_data in data["scenes"].items():
        print(f"--- Scene: {sc_id} ---")
        print(f"Frame count: {sc_data['frame_count']} | Mean GT count: {sc_data['mean_gt_count']}")
        pA = sc_data["pipeline_A_yolo1280_track"]["counting"]["overall"]
        pB = sc_data["pipeline_B_yolo1920_track"]["counting"]["overall"]
        pC = sc_data["pipeline_C_standalone_csrnet"]["counting"]["overall"]
        pD = sc_data["pipeline_D_density_assisted_hybrid"]["counting"]["overall"]

        print(f"  Pipeline A (YOLO 1280px):  MAE={pA['mae']:<6.3f} | MAPE={pA['mape_pct']:<5.2f}% | Bias={pA['signed_bias']:<7.3f} | RMSE={pA['rmse']:<6.3f} | TempStd={pA['temporal_diff_std_pred']:.3f}")
        print(f"  Pipeline B (YOLO 1920px):  MAE={pB['mae']:<6.3f} | MAPE={pB['mape_pct']:<5.2f}% | Bias={pB['signed_bias']:<7.3f} | RMSE={pB['rmse']:<6.3f} | TempStd={pB['temporal_diff_std_pred']:.3f}")
        print(f"  Pipeline C (CSRNet):       MAE={pC['mae']:<6.3f} | MAPE={pC['mape_pct']:<5.2f}% | Bias={pC['signed_bias']:<7.3f} | RMSE={pC['rmse']:<6.3f} | TempStd={pC['temporal_diff_std_pred']:.3f}")
        print(f"  Pipeline D (Gated Hybrid): MAE={pD['mae']:<6.3f} | MAPE={pD['mape_pct']:<5.2f}% | Bias={pD['signed_bias']:<7.3f} | RMSE={pD['rmse']:<6.3f} | TempStd={pD['temporal_diff_std_pred']:.3f}")

        # Check tracking metrics
        mota_a = sc_data["pipeline_A_yolo1280_track"].get("mota")
        mota_b = sc_data["pipeline_B_yolo1920_track"].get("mota")
        idsw_a = sc_data["pipeline_A_yolo1280_track"].get("id_switches")
        idsw_b = sc_data["pipeline_B_yolo1920_track"].get("id_switches")
        print(f"  Tracking: MOTA A={mota_a:.4f}, MOTA B={mota_b:.4f} | ID Switches A={idsw_a}, ID Switches B={idsw_b}")
        print()

if __name__ == "__main__":
    main()
