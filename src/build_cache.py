#!/usr/bin/env python3
"""
Step 2: Build standardized ERA5 0.25° (57x49) & ASOS 62-station aligned cache
from the extracted GloSea6 + ERA5 + ASOS62 archive.

Handles:
- Variable ensemble sizes (28/56/70 week, 42/84 mon, 3/7 hcst, anomaly dates)
- 24-yr (1993-2016) vs 30-yr (1993-2022) HCST alignment (keeps 1993-2016 core for fair 230-init benchmark)
- ERA5 latitude flip (45->31 to 31->45 ascending to match GloSea6)
- Unit standardization: t15m/t2m -> degC, prcp (*86400) & ERA5 tp (*24000) -> mm/day
- Fast precomputed bilinear interpolation from GloSea6 (26x14) to ERA5 0.25° (57x49)
"""

import os
import glob
import time
import json
import numpy as np
import pandas as pd
import xarray as xr

EX = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "glosea6", "extracted")
CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data_cache")
os.makedirs(CACHE_DIR, exist_ok=True)


def load_era5_daily():
    """Load all 406 monthly ERA5 files into contiguous float32 arrays (time, 57, 49) with ascending lat."""
    t0 = time.time()
    out = {}
    for var, folder, scale_fn in [
        ("t2m", "t2m", lambda a: a - 273.15),
        ("tp", "tp", lambda a: a * 24000.0),
    ]:
        files = sorted(glob.glob(os.path.join(EX, f"ERA5_KOREA_199301-202610/{folder}/*.nc")))
        arrs, times = [], []
        lat, lon = None, None
        for fp in files:
            ds = xr.open_dataset(fp)
            if lat is None:
                lat = ds["latitude"].values
                lon = ds["longitude"].values
            v = ds[var].values.astype(np.float32)
            # Flip latitude if descending (45 -> 31) so it is ascending (31 -> 45)
            if lat[0] > lat[-1]:
                v = v[:, ::-1, :]
            arrs.append(scale_fn(v))
            times.append(pd.to_datetime(ds["valid_time"].values))
            ds.close()
        if lat[0] > lat[-1]:
            lat = lat[::-1].copy()
        data = np.concatenate(arrs, axis=0)
        dates = pd.DatetimeIndex(np.concatenate(times))
        # Deduplicate & sort by date
        order = np.argsort(dates.values)
        dates = dates[order]
        data = data[order]
        _, uniq_idx = np.unique(dates.values, return_index=True)
        dates = dates[uniq_idx]
        data = data[uniq_idx]
        date_to_idx = {int(d.strftime("%Y%m%d")): i for i, d in enumerate(dates)}
        out[var] = {"data": data, "dates": dates, "date_to_idx": date_to_idx, "lat": lat, "lon": lon}
        print(f"[ERA5] Loaded {var}: shape={data.shape}, lat={lat[0]}..{lat[-1]}, lon={lon[0]}..{lon[-1]} ({time.time()-t0:.1f}s)")
    return out


def build_bilinear_weights(src_lat, src_lon, dst_lat, dst_lon):
    """Precompute bilinear interpolation matrix W (N_dst, N_src) for ascending 1D lat/lon."""
    n_slat, n_slon = len(src_lat), len(src_lon)
    n_dlat, n_dlon = len(dst_lat), len(dst_lon)

    def _axis_weights(src, dst):
        dst_c = np.clip(dst, src[0], src[-1])
        idx1 = np.searchsorted(src, dst_c, side="right")
        idx1 = np.clip(idx1, 1, len(src) - 1)
        idx0 = idx1 - 1
        w1 = (dst_c - src[idx0]) / (src[idx1] - src[idx0])
        w0 = 1.0 - w1
        return idx0, idx1, w0, w1

    iy0, iy1, wy0, wy1 = _axis_weights(src_lat, dst_lat)
    ix0, ix1, wx0, wx1 = _axis_weights(src_lon, dst_lon)

    W = np.zeros((n_dlat * n_dlon, n_slat * n_slon), dtype=np.float32)
    for r in range(n_dlat):
        for c in range(n_dlon):
            row = r * n_dlon + c
            W[row, iy0[r] * n_slon + ix0[c]] += wy0[r] * wx0[c]
            W[row, iy0[r] * n_slon + ix1[c]] += wy0[r] * wx1[c]
            W[row, iy1[r] * n_slon + ix0[c]] += wy1[r] * wx0[c]
            W[row, iy1[r] * n_slon + ix1[c]] += wy1[r] * wx1[c]
    return W


def load_asos62_daily():
    df = pd.read_csv(os.path.join(EX, "asos_kma62_daily.csv"))
    df["date_int"] = df["date"].astype(int)
    # Pivot to (date, 62 stns)
    stns = sorted(df["stn"].unique())
    piv_t = df.pivot(index="date_int", columns="stn", values="tmean_c").reindex(columns=stns)
    piv_p = df.pivot(index="date_int", columns="stn", values="prcp_mm").reindex(columns=stns)
    coords = pd.read_csv(os.path.join(EX, "asos_kma62_stations.csv"))
    return {"tmean": piv_t, "prcp": piv_p, "stns": stns, "coords": coords}


def range_mean_era5(era5_entry, start_int, end_int):
    dmap = era5_entry["date_to_idx"]
    if start_int not in dmap or end_int not in dmap:
        return None
    i0, i1 = dmap[start_int], dmap[end_int]
    return era5_entry["data"][i0 : i1 + 1].mean(axis=0)  # (57, 49)


def range_mean_asos(piv, start_int, end_int):
    sub = piv.loc[start_int:end_int]
    if len(sub) == 0:
        return np.full(piv.shape[1], np.nan, dtype=np.float32)
    return np.nanmean(sub.values, axis=0).astype(np.float32)


def process_target(pairs_df, era5, asos, var_g6, var_era5, scale, lead):
    """
    Build aligned NPZ cache for one (variable, scale, lead) across all 230 target_inits:
    - fcst_mean, fcst_std, fcst_q10, fcst_q25, fcst_q50, fcst_q75, fcst_q90: (N_init, 57, 49)
    - fcst_n_mem: (N_init,)
    - obs_era5: (N_init, 57, 49)
    - obs_era5_lag1: (N_init, 57, 49)  # Strictly causal lagged obs (valid before target_init)
    - hcst_mean_24: (N_init, 24, 57, 49)  # 1993-2016 hindcast ensemble mean per year
    - hcst_std_24:  (N_init, 24, 57, 49)  # 1993-2016 hindcast ensemble std per year
    - hcst_obs_24:  (N_init, 24, 57, 49)  # matching ERA5 obs for those 24 hindcast years
    - fcst_cdf_obs_q: (N_init, 6, 57, 49) # empirical FCST CDF at ERA5 [P10, P20, P33, P67, P80, P90]
    - fcst_cdf_mod_q: (N_init, 6, 57, 49) # empirical FCST CDF at HCST [P10, P20, P33, P67, P80, P90]
    - obs_asos62: (N_init, 62)
    """
    t0 = time.time()
    sub = pairs_df[
        (pairs_df["model_variable"] == var_g6)
        & (pairs_df["scale"] == scale)
        & (pairs_df["lead"] == lead)
    ].copy()

    fc_df = sub[sub["kind"] == "FCST"].sort_values("target_init").reset_index(drop=True)
    hc_df = sub[sub["kind"] == "HCST"].copy()

    # Get GloSea6 lat/lon from first FCST file
    first_nc = os.path.join(EX, "glosea6_nc", fc_df.loc[0, "model_path"])
    ds0 = xr.open_dataset(first_nc)
    g6_lat = ds0["lat_0"].values
    g6_lon = ds0["lon_0"].values
    g6_vname = list(ds0.data_vars)[0]
    ds0.close()

    e5 = era5[var_era5]
    W = build_bilinear_weights(g6_lat, g6_lon, e5["lat"], e5["lon"])  # (2793, 364)
    ny, nx = len(e5["lat"]), len(e5["lon"])

    n_init = len(fc_df)
    inits = fc_df["target_init"].values.astype(int)
    valid_starts = fc_df["valid_start"].values.astype(int)
    valid_ends = fc_df["valid_end"].values.astype(int)

    fcst_mean = np.full((n_init, ny, nx), np.nan, dtype=np.float32)
    fcst_std = np.full((n_init, ny, nx), np.nan, dtype=np.float32)
    fcst_q = np.full((n_init, 5, ny, nx), np.nan, dtype=np.float32)  # q10,25,50,75,90
    fcst_n_mem = np.zeros(n_init, dtype=np.int16)
    obs_era5 = np.full((n_init, ny, nx), np.nan, dtype=np.float32)
    obs_era5_lag = np.full((n_init, ny, nx), np.nan, dtype=np.float32)
    hcst_mean_24 = np.full((n_init, 24, ny, nx), np.nan, dtype=np.float32)
    hcst_std_24 = np.full((n_init, 24, ny, nx), np.nan, dtype=np.float32)
    hcst_obs_24 = np.full((n_init, 24, ny, nx), np.nan, dtype=np.float32)
    hcst_n_mem = np.zeros(n_init, dtype=np.int16)
    fcst_cdf_obs_q = np.full((n_init, 6, ny, nx), np.nan, dtype=np.float32)
    fcst_cdf_mod_q = np.full((n_init, 6, ny, nx), np.nan, dtype=np.float32)
    hcst_cdf_obs_q = np.full((n_init, 24, 6, ny, nx), np.nan, dtype=np.float32)
    obs_asos62 = np.full((n_init, 62), np.nan, dtype=np.float32)

    qs_eval = np.array([0.10, 0.20, 1.0 / 3.0, 2.0 / 3.0, 0.80, 0.90], dtype=np.float32)
    piv_asos = asos["tmean"] if var_g6 == "t15m" else asos["prcp"]
    conv_fn = (lambda a: a - 273.15) if var_g6 == "t15m" else (lambda a: np.maximum(a * 86400.0, 0.0))

    # Group HCST by target_init
    hc_groups = {k: g for k, g in hc_df.groupby("target_init")}

    for i, row in fc_df.iterrows():
        t_init = int(row["target_init"])
        vs, ve = int(row["valid_start"]), int(row["valid_end"])
        tidx = int(row["time_index_0based"])

        # 1. Target ERA5 obs
        o_e5 = range_mean_era5(e5, vs, ve)
        if o_e5 is not None:
            obs_era5[i] = o_e5
        obs_asos62[i] = range_mean_asos(piv_asos, vs, ve)

        # Strictly causal lagged ERA5 obs: 14 days (week) or 30 days (mon) ending 1 day before target_init
        init_dt = pd.to_datetime(str(t_init), format="%Y%m%d")
        lag_end = int((init_dt - pd.Timedelta(days=1)).strftime("%Y%m%d"))
        lag_days = 14 if scale == "week" else 30
        lag_start = int((init_dt - pd.Timedelta(days=lag_days)).strftime("%Y%m%d"))
        o_lag = range_mean_era5(e5, lag_start, lag_end)
        if o_lag is not None:
            obs_era5_lag[i] = o_lag

        # 2. Load FCST NC and interpolate all members onto ERA5 0.25° grid
        fc_path = os.path.join(EX, "glosea6_nc", row["model_path"])
        ds_fc = xr.open_dataset(fc_path)
        arr_fc = conv_fn(ds_fc[g6_vname].values[:, tidx, :, :].astype(np.float32))  # (M, 26, 14)
        ds_fc.close()
        M = arr_fc.shape[0]
        fcst_n_mem[i] = M
        fc_interp = (arr_fc.reshape(M, -1) @ W.T).reshape(M, ny, nx)  # (M, 57, 49)

        fcst_mean[i] = fc_interp.mean(axis=0)
        fcst_std[i] = fc_interp.std(axis=0, ddof=1) if M > 1 else 0.0
        fcst_q[i] = np.quantile(fc_interp, [0.10, 0.25, 0.50, 0.75, 0.90], axis=0)

        # 3. Load 24-yr (1993-2016) HCST files for this target_init
        g_hc = hc_groups.get(t_init)
        if g_hc is None:
            continue
        hc_all_mems = []
        hc_yrs_list = []
        for _, hrow in g_hc.iterrows():
            h_vs, h_ve = int(hrow["valid_start"]), int(hrow["valid_end"])
            # Extract hindcast year from valid_start or filename (aligned to 1993-2016 init years)
            # Determine init year from model_path (e.g., _19930301_ or _1993...)
            base_fn = os.path.basename(hrow["model_path"])
            # Look for 8-digit date in filename
            import re
            m_yr = re.findall(r"(19\d{2}|20\d{2})\d{4}", base_fn)
            h_init_yr = int(m_yr[0]) if m_yr else (h_vs // 10000)
            if h_init_yr < 1993 or h_init_yr > 2016:
                continue
            y_idx = h_init_yr - 1993
            ho = range_mean_era5(e5, h_vs, h_ve)
            if ho is not None:
                hcst_obs_24[i, y_idx] = ho
            hp = os.path.join(EX, "glosea6_nc", hrow["model_path"])
            ds_h = xr.open_dataset(hp)
            h_tidx = int(hrow["time_index_0based"])
            arr_h = conv_fn(ds_h[g6_vname].values[:, h_tidx, :, :].astype(np.float32))  # (Mh, 26, 14)
            ds_h.close()
            Mh = arr_h.shape[0]
            hcst_n_mem[i] = Mh
            h_interp = (arr_h.reshape(Mh, -1) @ W.T).reshape(Mh, ny, nx)
            hcst_mean_24[i, y_idx] = h_interp.mean(axis=0)
            hcst_std_24[i, y_idx] = h_interp.std(axis=0, ddof=1) if Mh > 1 else 0.0
            hc_all_mems.append(h_interp)
            hc_yrs_list.append((y_idx, h_interp))

        # Compute empirical CDFs at ERA5 climatological quantiles & HCST model quantiles
        if len(hc_all_mems) >= 20:
            obs_thr = np.nanquantile(hcst_obs_24[i], qs_eval, axis=0)  # (6, 57, 49)
            mod_pool = np.concatenate(hc_all_mems, axis=0)  # (24*Mh, 57, 49)
            mod_thr = np.nanquantile(mod_pool, qs_eval, axis=0)  # (6, 57, 49)
            for k in range(6):
                fcst_cdf_obs_q[i, k] = (fc_interp <= obs_thr[k]).mean(axis=0)
                fcst_cdf_mod_q[i, k] = (fc_interp <= mod_thr[k]).mean(axis=0)
            for y_idx, h_interp in hc_yrs_list:
                for k in range(6):
                    hcst_cdf_obs_q[i, y_idx, k] = (h_interp <= obs_thr[k]).mean(axis=0)

    out_path = os.path.join(CACHE_DIR, f"cache_{var_g6}_{scale}_L{lead}.npz")
    np.savez_compressed(
        out_path,
        inits=inits,
        valid_starts=valid_starts,
        valid_ends=valid_ends,
        lat=e5["lat"],
        lon=e5["lon"],
        fcst_mean=fcst_mean,
        fcst_std=fcst_std,
        fcst_q=fcst_q,
        fcst_n_mem=fcst_n_mem,
        hcst_n_mem=hcst_n_mem,
        obs_era5=obs_era5,
        obs_era5_lag=obs_era5_lag,
        hcst_mean_24=hcst_mean_24,
        hcst_std_24=hcst_std_24,
        hcst_obs_24=hcst_obs_24,
        fcst_cdf_obs_q=fcst_cdf_obs_q,
        fcst_cdf_mod_q=fcst_cdf_mod_q,
        hcst_cdf_obs_q=hcst_cdf_obs_q,
        obs_asos62=obs_asos62,
        qs_eval=qs_eval,
    )
    print(
        f"[CACHE OK] {var_g6} {scale} L{lead}: {n_init} inits, valid obs={np.isfinite(obs_era5[:,0,0]).sum()}/{n_init}, "
        f"size={os.path.getsize(out_path)/1e6:.1f} MB ({time.time()-t0:.1f}s)"
    )


def main():
    pairs = pd.read_csv(os.path.join(EX, "model_obs_pairs.csv"))
    era5 = load_era5_daily()
    asos = load_asos62_daily()

    targets = [
        # 3-month seasonal outlook (M01, M02, M03)
        ("t15m", "t2m", "mon", 1),
        ("t15m", "t2m", "mon", 2),
        ("t15m", "t2m", "mon", 3),
        ("prcp", "tp", "mon", 1),
        ("prcp", "tp", "mon", 2),
        ("prcp", "tp", "mon", 3),
        # 1-month subseasonal outlook (W03..W06 = outlook_lead 1..4)
        ("t15m", "t2m", "week", 3),
        ("t15m", "t2m", "week", 4),
        ("t15m", "t2m", "week", 5),
        ("t15m", "t2m", "week", 6),
        ("prcp", "tp", "week", 3),
        ("prcp", "tp", "week", 4),
        ("prcp", "tp", "week", 5),
        ("prcp", "tp", "week", 6),
    ]
    for args in targets:
        process_target(pairs, era5, asos, *args)
    print("\nALL 14 TARGET CACHES BUILT SUCCESSFULLY.")


if __name__ == "__main__":
    main()
