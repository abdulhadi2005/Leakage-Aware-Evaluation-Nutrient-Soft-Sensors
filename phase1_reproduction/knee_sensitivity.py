"""Sensitivity of the Kneedle optimum to the highest sampling frequency tested.

Re-runs the knee search on the saved RMSE-vs-frequency curves (no retraining),
truncating each curve so that its finest interval is 15 min, 30 min, 1 h, 2 h or 4 h.

    python knee_sensitivity.py      # after run_all.py
Writes results/knee_range_sensitivity.csv
"""
import pandas as pd

from src import config as C
from src.sampling import find_knee

rows = []
for case in C.CASES:
    cid = C.case_id(case)
    curve = pd.read_csv(C.RESULTS_DIR / cid / "sampling_frequency.csv")
    for finest in [15, 30, 60, 120, 240]:
        if finest < case["base_min"]:
            continue
        sub = curve[curve.interval_min >= finest].reset_index(drop=True)
        k = find_knee(sub)
        rows.append({"case_id": cid, "finest_interval_min": finest,
                     "n_points": len(sub), "osf_h": k["osf_interval_h"] if k else None})
out = pd.DataFrame(rows)
out.to_csv(C.RESULTS_DIR / "knee_range_sensitivity.csv", index=False)
print(out.pivot(index="finest_interval_min", columns="case_id", values="osf_h"))
