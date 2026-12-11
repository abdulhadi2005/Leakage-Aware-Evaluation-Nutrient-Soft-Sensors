"""For smoke tests only. Writes fake station files to data/processed/ so the pipeline
can be exercised without the real USGS data. Never report results from these files.

    python tests/make_synthetic.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C  # noqa: E402

rng = np.random.default_rng(0)
idx = pd.date_range("2016-11-01", "2021-09-01", freq="15min")
doy = idx.dayofyear.to_numpy() / 365.25
hod = (idx.hour.to_numpy() + idx.minute.to_numpy() / 60) / 24
n = len(idx)
C.PROC_DIR.mkdir(parents=True, exist_ok=True)


def ar1(scale, phi=0.999):
    e = rng.normal(0, scale, n)
    x = np.empty(n)
    x[0] = 0
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    return x


for st in ["kahl", "erlabrunn"]:
    temp = 14 - 8 * np.cos(2 * np.pi * (doy - 0.05)) + 1.0 * np.sin(2 * np.pi * hod) + ar1(0.05)
    do = 14 - 0.3 * temp + 1.5 * np.sin(2 * np.pi * hod) + ar1(0.03)
    flow = np.exp(4.8 + 0.4 * np.cos(2 * np.pi * doy) + ar1(0.01))
    ec = 700 - 0.4 * flow + ar1(1.0)
    ph = 8 + 0.1 * np.sin(2 * np.pi * hod) + 0.05 * (temp - 14) / 8 + ar1(0.002)
    no3 = 3.7 + 0.8 * np.cos(2 * np.pi * doy) + 0.002 * (ec - 640) - 0.02 * (temp - 14) \
        + ar1(0.004) + rng.normal(0, 0.03, n)
    opo4 = 0.1 + 0.03 * np.sin(2 * np.pi * doy) + 0.002 * (temp - 14) + ar1(0.0005) \
        + rng.normal(0, 0.005, n)
    nh4 = np.clip(0.03 + 0.015 * np.cos(2 * np.pi * doy) - 0.001 * (do - 10) + ar1(0.0003)
                  + rng.normal(0, 0.004, n), 0.005, None)
    df = pd.DataFrame({"DO": do, "Temp": temp, "EC": ec, "pH": ph, "Flow": flow,
                       "NO3_N": no3, "OPO4_P": opo4, "NH4_N": nh4}, index=idx)
    for c in df.columns:  # gaps of random length + spikes
        for _ in range(60):
            s = rng.integers(0, n - 300)
            df.iloc[s:s + rng.integers(1, 200), df.columns.get_loc(c)] = np.nan
        spikes = rng.choice(n, 300, replace=False)
        df.iloc[spikes, df.columns.get_loc(c)] *= 3
    if st == "erlabrunn":
        df["NH4_N"] = np.nan
    df.index.name = "timestamp"
    df.round(4).to_csv(C.PROC_DIR / f"{st}_15min.csv")
    print("wrote", st, df.shape)
