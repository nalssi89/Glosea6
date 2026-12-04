#!/usr/bin/env python3
"""
Upgrade the 14 ERA5 0.25° caches to include ALL 30 HCST years (1993-2022)
with zero dropped years or ensemble members for the 12 post-2026-05-11 inits.
Earlier inits (2022-03-07..2026-05-04) keep their full 24 years (1993-2016)
and NaN-pad indices 24..29 so downstream code uses np.nanmean/valid mask cleanly.
"""
import os
import re
import glob
import time
import numpy as np
import pandas as pd
import xarray as xr

EX = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "glosea6", "extracted")
CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data_cache")

from build_cache import load_era5_daily, build_bilinear_weights, range_mean_era5


def main():
    t0 = time.time()
    pairs = pd.read_csv(os.path.join(EX, "model_obs_pairs.csv"))
    era5 = load_era5_daily()

    targets = [
        ("t15m", "t2m", "mon", 1), ("t15m", "t2m", "mon", 2), ("t15m", "t2m", "mon", 3),
        ("prcp", "tp", "mon", 1), ("prcp", "tp", "mon", 2), ("prcp", "tp", "mon", 3),
        ("t15m", "t2m", "week", 3), ("t15m", "t2m", "week", 4),
        ("t15m", "t2m", "week", 5), ("t15m", "t2m", "week", 6),
        ("prcp", "tp", "week", 3), ("prcp", "tp", "week", 4),
        ("prcp", "tp", "week", 5), ("prcp", "tp", "week", 6),
    ]

    for var_g6, var_era5, scale, lead in targets:
        cpath = os.path.join(CACHE_DIR, f"cache_{var_g6}_{scale}_L{lead}.npz")
        data = dict(np.load(cpath))
        if data["hcst_mean_24"].shape[1] == 30:
            print(f"[SKIP] {os.path.basename(cpath)} already 30-yr.")
            continue

        n_init, _, ny, nx = data["hcst_mean_24"].shape
        hc_m30 = np.full((n_init, 30, ny, nx), np.nan, dtype=np.float32)
        hc_s30 = np.full((n_init, 30, ny, nx), np.nan, dtype=np.float32)
        hc_o30 = np.full((n_init, 30, ny, nx), np.nan, dtype=np.float32)
        hc_c30 = np.full((n_init, 30, 6, ny, nx), np.nan, dtype=np.float32)

        hc_m30[:, :24] = data["hcst_mean_24"]
        hc_s30[:, :24] = data["hcst_std_24"]
        hc_o30[:, :24] = data["hcst_obs_24"]
        hc_c30[:, :24] = data["hcst_cdf_obs_q"]

        sub = pairs[
            (pairs["model_variable"] == var_g6)
            & (pairs["scale"] == scale)
            & (pairs["lead"] == lead)
            & (pairs["kind"] == "HCST")
        ]
        # Only process inits >= 20260511 (the 12 inits with 30-yr HCST 1993-2022)
        inits = data["inits"]
        init_to_i = {int(v): idx for idx, v in enumerate(inits)}
        sub_30 = sub[sub["target_init"] >= 20260511]

        e5 = era5[var_era5]
        first_nc = os.path.join(EX, "glosea6_nc", sub_30.iloc[0]["model_path"])
        ds0 = xr.open_dataset(first_nc)
        g6_lat, g6_lon, g6_vname = ds0["lat_0"].values, ds0["lon_0"].values, list(ds0.data_vars)[0]
        ds0.close()
        W = build_bilinear_weights(g6_lat, g6_lon, e5["lat"], e5["lon"])
        conv_fn = (lambda a: a - 273.15) if var_g6 == "t15m" else (lambda a: np.maximum(a * 86400.0, 0.0))
        qs_eval = data["qs_eval"]

        updated_inits = 0
        for t_init, g in sub_30.groupby("target_init"):
            i = init_to_i[int(t_init)]
            extra_mems = []
            for _, hrow in g.iterrows():
                base_fn = os.path.basename(hrow["model_path"])
                m_yr = re.findall(r"(19\d{2}|20\d{2})\d{4}", base_fn)
                h_init_yr = int(m_yr[0]) if m_yr else (int(hrow["valid_start"]) // 10000)
                if h_init_yr < 2017 or h_init_yr > 2022:
                    continue
                y_idx = h_init_yr - 1993
                ho = range_mean_era5(e5, int(hrow["valid_start"]), int(hrow["valid_end"]))
                if ho is not None:
                    hc_o30[i, y_idx] = ho
                hp = os.path.join(EX, "glosea6_nc", hrow["model_path"])
                ds_h = xr.open_dataset(hp)
                arr_h = conv_fn(ds_h[g6_vname].values[:, int(hrow["time_index_0based"]), :, :].astype(np.float32))
                ds_h.close()
                Mh = arr_h.shape[0]
                h_interp = (arr_h.reshape(Mh, -1) @ W.T).reshape(Mh, ny, nx)
                hc_m30[i, y_idx] = h_interp.mean(axis=0)
                hc_s30[i, y_idx] = h_interp.std(axis=0, ddof=1) if Mh > 1 else 0.0
                extra_mems.append((y_idx, h_interp))
            if extra_mems:
                obs_thr = np.nanquantile(hc_o30[i], qs_eval, axis=0)
                for y_idx, h_interp in extra_mems:
                    for k in range(6):
                        hc_c30[i, y_idx, k] = (h_interp <= obs_thr[k]).mean(axis=0)
                updated_inits += 1

        data["hcst_mean_24"] = hc_m30
        data["hcst_std_24"] = hc_s30
        data["hcst_obs_24"] = hc_o30
        data["hcst_cdf_obs_q"] = hc_c30
        np.savez_compressed(cpath, **data)
        print(f"[30YR OK] {os.path.basename(cpath)}: updated {updated_inits} inits to full 30-yr (1993-2022)")

    print(f"\nALL 14 CACHES UPGRADED TO 30-YR HCST IN {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
