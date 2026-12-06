import json

with open('data/experiments/diagnostics/hybrid_gate_sensitivity_analysis.json') as f:
    d = json.load(f)

print('=== BOUNDARY RECORDS (coverage=0.074, density=35.0) ===')
print('Track | Leg W | Leg Count | Smo W | Smo Count')
for b in d['boundary_behavior']:
    print(f"{b['track_count']:5d} | {b['legacy_weight']:5.2f} | {b['legacy_count']:9d} | {b['smooth_weight']:5.2f} | {b['smooth_count']:9d}")

print('\n=== HELD-OUT MOT20-02 EVAL SPLIT (1751-2000, 250f) ===')
mot_eval = d['held_out_evaluation']['mot20_02_eval_split']
for m_name in ['yolo_track', 'csrnet_standalone', 'legacy_hybrid', 'smooth_hybrid']:
    m = mot_eval[m_name]
    s = mot_eval['stability'][m_name]
    print(f"{m_name:<18}: MAE={m['mae']:.3f}, MAPE={m['mape_pct']:.2f}%, Bias={m['signed_bias']:+.3f} | MAD={s['mad']:.3f}, MaxJump={s['max_jump']}, StdDiff={s['std_diff']:.3f}")

print('\n=== HELD-OUT MOT20-02 (1-500, 500f, Mean GT ~ 33.92) ===')
with open('data/experiments/diagnostics/density_generalization_mot20_02_1_500.json') as f:
    d_gen = json.load(f)
for k, m in d_gen['metrics'].items():
    s = d_gen['temporal_stability'][k]
    print(f"{k:<18}: MAE={m['mae']:.3f}, MAPE={m['mape_pct']:.2f}%, Bias={m['signed_bias']:+.3f}, RMSE={m['rmse']:.3f} | MAD={s['mad']:.3f}, MaxJump={s['max_jump']}, StdDiff={s['std_diff']:.3f}")

