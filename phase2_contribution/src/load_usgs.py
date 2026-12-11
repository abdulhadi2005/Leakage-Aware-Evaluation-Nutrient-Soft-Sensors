"""Convert the raw USGS NWIS instantaneous-value (RDB) files into the 15-min
station tables used by the pipeline:  data/processed/<station>_15min.csv

    python -m src.load_usgs

Raw files are obtained from USGS Water Services (see README):
  https://waterservices.usgs.gov/nwis/iv/?format=rdb&sites=<site>
      &parameterCd=99133,51289,00300,00010,00095,00400,00060
      &startDT=<start>&endDT=<end>&siteStatus=all
"""
import io

import numpy as np
import pandas as pd

from . import config as C

# USGS parameter code -> pipeline column name
PARAM_MAP = {
    "00300": "DO",       # dissolved oxygen, mg/L
    "00010": "Temp",     # water temperature, degC
    "00095": "EC",       # specific conductance at 25 degC, uS/cm
    "00400": "pH",       # pH, standard units
    "00060": "Flow",     # discharge, ft3/s (converted to m3/s below)
    "99133": "NO3_N",    # nitrate + nitrite, in situ, mg/L as N
    "51289": "OPO4_P",   # orthophosphate, in situ, mg/L as P
}
CFS_TO_CMS = 0.0283168466
TZ_OFFSET_H = {"EST": -5, "EDT": -4, "CST": -6, "CDT": -5, "UTC": 0}


def read_rdb(path):
    lines = [l for l in open(path, encoding="utf-8") if not l.startswith("#")]
    df = pd.read_csv(io.StringIO("".join([lines[0]] + lines[2:])), sep="\t", dtype=str)
    # timestamps -> UTC (removes the duplicated hour at the end of daylight-saving time)
    local = pd.to_datetime(df["datetime"], format="%Y-%m-%d %H:%M")
    off = df["tz_cd"].map(TZ_OFFSET_H)
    if off.isna().any():
        raise ValueError(f"unknown time zones: {df.loc[off.isna(), 'tz_cd'].unique()}")
    ts = local - pd.to_timedelta(off, unit="h")
    out = pd.DataFrame(index=pd.DatetimeIndex(ts, name="timestamp"))
    for col in df.columns:
        code = col.split("_")[-1]
        if code in PARAM_MAP and not col.endswith("_cd"):
            # non-numeric entries (Eqp, Ice, Dis, Ssn, ...) become NaN
            out[PARAM_MAP[code]] = pd.to_numeric(df[col], errors="coerce").to_numpy()
    if "Flow" in out:
        out["Flow"] *= CFS_TO_CMS
    out = out[~out.index.duplicated(keep="first")].sort_index()
    # put on a regular 15-min grid so that gaps are explicit NaN rows
    grid = pd.date_range(out.index.min().floor("15min"), out.index.max(), freq="15min",
                         name="timestamp")
    out = out.reindex(grid)
    for c in ["DO", "Temp", "EC", "pH", "Flow", "NO3_N", "OPO4_P", "NH4_N"]:
        if c not in out:
            out[c] = np.nan
    return out[["DO", "Temp", "EC", "pH", "Flow", "NO3_N", "OPO4_P", "NH4_N"]]


def main():
    C.PROC_DIR.mkdir(parents=True, exist_ok=True)
    for station, info in C.STATIONS.items():
        path = C.RAW_DIR / info["raw_file"]
        df = read_rdb(path)
        df.to_csv(C.PROC_DIR / f"{station}_15min.csv", float_format="%.5g")
        cov = df.notna().mean().round(3).to_dict()
        print(f"{station}: {len(df)} rows {df.index.min()} -> {df.index.max()}; "
              f"non-missing fraction {cov}")


if __name__ == "__main__":
    main()
