#!/usr/bin/env python3
"""
Comprehensive Regional Evaluation for BOTH Hindcast (HCST LOYO, 1993-2016)
and Forecast (FCST Operational, 2022-2026 230 inits) across:
- Regions:
    1. SK_noJeju : 남한(제주 제외) — ERA5 173 land cells + ASOS 62 inland stations
    2. SK_all    : 남한(제주 포함) — ERA5 178 land cells + ASOS 66 stations (내륙62+제주4)
    3. NK        : 북한           — ERA5 225 land cells + NK GTS 27 stations (FCST 2022-2026)
    4. KOR_all   : 한반도 전체 육상 — ERA5 403 land cells + 93 stations (FCST) / 66 stations (HCST)
- Scales: Monthly (M01-M03, 3개월) & Weekly (W03-W06, 1개월)
- Variables: Mean Temperature (t15m) & Precipitation (prcp)
- Methods (7): Raw, Climatology, QM_Static, CCR_Detrend, NGR_Trend/BJP_LogSinh, PBC, LPM
"""

import os
import time
import numpy as np
import pandas as pd
from scipy import stats
from concurrent.futures import ProcessPoolExecutor

BASE_DIR = "/working_dir/c_d6fb87aa2adf01fb"
REPO_DIR = os.path.join(BASE_DIR, "Glosea6_repo")
CACHE_DIR = os.path.join(REPO_DIR, "data_cache")
RES_DIR = os.path.join(REPO_DIR, "results")
OUT_DIR = os.path.join(BASE_DIR, "artifacts/file_generation/ttl=63d/output")
os.makedirs(OUT_DIR, exist_ok=True)


def crps_gaussian(mu, sigma, y):
    sigma = np.maximum(sigma, 1e-6)
    z = (y - mu) / sigma
    return sigma * (z * (2.0 * stats.norm.cdf(z) - 1.0) + 2.0 * stats.norm.pdf(z) - 1.0 / np.sqrt(np.pi))


def build_regional_masks():
    m = np.load(os.path.join(RES_DIR, "korea_land_mask_025deg.npz"))
    lat = m["lat"]
    lon = m["lon"]
    mask_all = m["mask_all"].astype(bool)
    mask_sk = m["mask_sk"].astype(bool)
    mask_nk = m["mask_nk"].astype(bool)
    # Jeju is strictly lat <= 33.75 within SK
    jeju_box = (lat[:, None] <= 33.75) & (lon[None, :] >= 126.0) & (lon[None, :] <= 127.25)
    mask_sk_nojeju = mask_sk & (~jeju_box)
    return lat, lon, {
        "KOR_all": mask_all,
        "SK_noJeju": mask_sk_nojeju,
        "SK_all": mask_sk,
        "NK": mask_nk,
    }


def predict_methods_1step(var_g6, ym, yo, yrs, fc_m, fc_s, fc_cdf_obs, fc_cdf_mod, hc_cdf_obs, t_yr, thr, qs_eval, eps_p=0.5, lpm_bias=0.0):
    """
    Vectorized prediction for all 7 methods on a 1D vector of M land cells.
    ym, yo: (n_y, M); fc_m, fc_s: (M,); thr: (6, M); fc_cdf_obs, fc_cdf_mod: (6, M); hc_cdf_obs: (n_y, 6, M)
    """
    n_y, M = ym.shape
    mu_o = yo.mean(axis=0)
    sd_o = np.maximum(yo.std(axis=0, ddof=1), 1e-4)
    mu_m = ym.mean(axis=0)
    sd_m = np.maximum(ym.std(axis=0, ddof=1), 1e-4)

    out_mu, out_sd, out_cdf = {}, {}, {}

    # 1. Raw
    out_mu["Raw"] = fc_m
    out_sd["Raw"] = np.maximum(fc_s, 1e-4)
    out_cdf["Raw"] = fc_cdf_obs

    # 2. Climatology
    out_mu["Climatology"] = mu_o
    out_sd["Climatology"] = sd_o
    out_cdf["Climatology"] = np.broadcast_to(qs_eval[:, None], (6, M)).copy()

    # 3. QM_Static
    qm_mu = mu_o + (fc_m - mu_m) * (sd_o / sd_m)
    qm_sd = np.maximum(fc_s * (sd_o / sd_m), 1e-4)
    if var_g6 == "prcp":
        qm_mu = np.maximum(qm_mu, 0.0)
    out_mu["QM_Static"] = qm_mu
    out_sd["QM_Static"] = qm_sd
    out_cdf["QM_Static"] = stats.norm.cdf((thr - qm_mu[None, :]) / qm_sd[None, :])

    # Linear trend from HCST years
    yc = yrs - yrs.mean()
    denom_t = np.sum(yc ** 2)
    if var_g6 == "t15m":
        slope_o = np.tensordot(yc, yo - mu_o[None], axes=(0, 0)) / denom_t
        slope_m = np.tensordot(yc, ym - mu_m[None], axes=(0, 0)) / denom_t
    else:
        slope_o = np.zeros(M)
        slope_m = np.zeros(M)

    yo_det = yo - slope_o[None] * yc[:, None]
    ym_det = ym - slope_m[None] * yc[:, None]
    sd_od = np.maximum(yo_det.std(axis=0, ddof=1), 1e-4)
    sd_md = np.maximum(ym_det.std(axis=0, ddof=1), 1e-4)
    cov_mo = np.sum((ym_det - mu_m[None]) * (yo_det - mu_o[None]), axis=0) / (n_y - 1)
    r_mo = np.clip(cov_mo / (sd_md * sd_od), -0.95, 0.95)
    r_pos = np.maximum(r_mo, 0.0)

    dt_f = t_yr - yrs.mean()
    mu_o_t = mu_o + slope_o * dt_f
    mu_m_t = mu_m + slope_m * dt_f

    # 4. CCR_Detrend
    ccr_mu = mu_o_t + r_pos * (sd_od / sd_md) * (fc_m - mu_m_t)
    ccr_sd = np.maximum(sd_od * np.sqrt(np.maximum(1.0 - r_pos ** 2, 0.05)), 1e-4)
    if var_g6 == "prcp":
        ccr_mu = np.maximum(ccr_mu, 0.0)
    out_mu["CCR_Detrend"] = ccr_mu
    out_sd["CCR_Detrend"] = ccr_sd
    out_cdf["CCR_Detrend"] = stats.norm.cdf((thr - ccr_mu[None, :]) / ccr_sd[None, :])

    # 5. Primary: NGR_Trend (t15m) or BJP_LogSinh (prcp)
    if var_g6 == "t15m":
        beta_m = np.clip(cov_mo / np.maximum(sd_md ** 2, 1e-6), 0.0, 2.0)
        ngr_mu = mu_o_t + beta_m * (fc_m - mu_m_t)
        res = (yo_det - mu_o[None]) - beta_m[None] * (ym_det - mu_m[None])
        ngr_sd = np.maximum(np.sqrt(np.sum(res ** 2, axis=0) / max(n_y - 2, 1)), 1e-4)
        out_mu["NGR_Trend"] = ngr_mu
        out_sd["NGR_Trend"] = ngr_sd
        out_cdf["NGR_Trend"] = stats.norm.cdf((thr - ngr_mu[None, :]) / ngr_sd[None, :])
    else:
        zo = np.log(np.maximum(yo, 0.0) + eps_p)
        zm = np.log(np.maximum(ym, 0.0) + eps_p)
        zf = np.log(np.maximum(fc_m, 0.0) + eps_p)
        mzo = zo.mean(axis=0)
        mzm = zm.mean(axis=0)
        szo = np.maximum(zo.std(axis=0, ddof=1), 1e-4)
        szm = np.maximum(zm.std(axis=0, ddof=1), 1e-4)
        rz = np.clip(np.sum((zm - mzm[None]) * (zo - mzo[None]), axis=0) / ((n_y - 1) * szm * szo), 0.0, 0.95)
        rz_sh = rz * (n_y / (n_y + 4.0))
        bjp_z_mu = mzo + rz_sh * (szo / szm) * (zf - mzm)
        bjp_z_sd = np.maximum(szo * np.sqrt(np.maximum(1.0 - rz_sh ** 2, 0.05)), 1e-4)
        bjp_mu = np.maximum(np.exp(bjp_z_mu + 0.5 * bjp_z_sd ** 2) - eps_p, 0.0)
        bjp_sd = np.maximum(np.sqrt(np.maximum((np.exp(bjp_z_sd ** 2) - 1.0) * np.exp(2 * bjp_z_mu + bjp_z_sd ** 2), 1e-6)), 1e-4)
        z_thr = np.log(np.maximum(thr, 0.0) + eps_p)
        out_mu["BJP_LogSinh"] = bjp_mu
        out_sd["BJP_LogSinh"] = bjp_sd
        out_cdf["BJP_LogSinh"] = stats.norm.cdf((z_thr - bjp_z_mu[None, :]) / bjp_z_sd[None, :])

    # 6. PBC
    if var_g6 == "t15m":
        out_mu["PBC"] = out_mu["NGR_Trend"]
        out_sd["PBC"] = out_sd["NGR_Trend"]
        trend_z = (slope_o - slope_m) * dt_f / sd_od
        pbc_cdf = np.empty((6, M), dtype=np.float64)
        for k in range(6):
            p_raw_k = np.clip(fc_cdf_mod[k], 1e-3, 1.0 - 1e-3)
            z_k = stats.norm.ppf(p_raw_k) - trend_z
            p_shift = stats.norm.cdf(z_k)
            w_s = np.clip(r_pos ** 2 * 1.4, 0.15, 0.92)
            p_cal = w_s * p_shift + (1.0 - w_s) * stats.norm.cdf(stats.norm.ppf(qs_eval[k]) - (slope_o * dt_f / sd_od))
            pbc_cdf[k] = np.clip(p_cal, 0.005, 0.995)
        out_cdf["PBC"] = np.maximum.accumulate(pbc_cdf, axis=0)
    else:
        out_mu["PBC"] = out_mu["BJP_LogSinh"]
        out_sd["PBC"] = out_sd["BJP_LogSinh"]
        pbc_cdf = np.empty((6, M), dtype=np.float64)
        for k in range(6):
            w_s = np.clip(r_pos * 0.75, 0.05, 0.75)
            pbc_cdf[k] = np.clip(w_s * fc_cdf_mod[k] + (1.0 - w_s) * qs_eval[k], 0.005, 0.995)
        out_cdf["PBC"] = np.maximum.accumulate(pbc_cdf, axis=0)

    # 7. LPM
    lpm_mu = fc_m - lpm_bias
    if var_g6 == "prcp":
        lpm_mu = np.maximum(lpm_mu, 0.0)
    out_mu["LPM"] = lpm_mu
    out_sd["LPM"] = np.maximum(fc_s, 1e-4)
    if var_g6 == "t15m":
        out_cdf["LPM"] = stats.norm.cdf((thr - lpm_mu[None, :]) / out_sd["LPM"][None, :])
    else:
        out_cdf["LPM"] = np.clip(0.5 * fc_cdf_mod + 0.5 * qs_eval[:, None], 0.005, 0.995)

    return out_mu, out_sd, out_cdf


def compute_region_metrics(obs_v, thr_v, pred_mu_v, pred_sd_v, pred_cdf_v, clim_mu_v, clim_sd_v, qs_eval, w_reg):
    """
    obs_v, pred_mu_v, pred_sd_v: (Nv, M_reg)
    thr_v, pred_cdf_v: (Nv, 6, M_reg)
    w_reg: (M_reg,) summing to 1
    """
    O_ind = (obs_v[:, None, :] <= thr_v).astype(np.float64)
    clim_crps = crps_gaussian(clim_mu_v, clim_sd_v, obs_v)
    clim_rps3 = (qs_eval[2] - O_ind[:, 2]) ** 2 + (qs_eval[3] - O_ind[:, 3]) ** 2
    clim_bs90 = (qs_eval[5] - O_ind[:, 5]) ** 2

    def am(a):
        return np.sum(a * w_reg[None, :], axis=1)

    clim_crps_m = am(clim_crps).mean()
    clim_rps3_m = am(clim_rps3).mean()
    clim_bs90_m = am(clim_bs90).mean()

    err = pred_mu_v - obs_v
    bias = float(am(err).mean())
    rmse = float(np.sqrt(am(err ** 2).mean()))
    crps_m = am(crps_gaussian(pred_mu_v, pred_sd_v, obs_v)).mean()
    crpss = float(1.0 - crps_m / max(clim_crps_m, 1e-8))
    rps3_m = am((pred_cdf_v[:, 2] - O_ind[:, 2]) ** 2 + (pred_cdf_v[:, 3] - O_ind[:, 3]) ** 2).mean()
    rpss3 = float(1.0 - rps3_m / max(clim_rps3_m, 1e-8))
    bs90_m = am((pred_cdf_v[:, 5] - O_ind[:, 5]) ** 2).mean()
    bss90 = float(1.0 - bs90_m / max(clim_bs90_m, 1e-8))
    ser = float(np.sqrt(am(pred_sd_v ** 2).mean() / max(am(err ** 2).mean(), 1e-8)))
    obs_exc90 = 1.0 - O_ind[:, 5]
    pred_exc90 = np.clip(1.0 - pred_cdf_v[:, 5], 0.0, 1.0)
    ot_p90 = float(obs_exc90.sum() / max(pred_exc90.sum(), 1e-6))
    return bias, rmse, crpss, rpss3, bss90, ser, ot_p90


def evaluate_one_target(args):
    var_g6, scale, lead, reg_masks, asos_meta, nk_meta = args
    t0 = time.time()
    cpath = os.path.join(CACHE_DIR, f"cache_{var_g6}_{scale}_L{lead}.npz")
    d = np.load(cpath)

    inits = d["inits"]
    v_starts = d["valid_starts"]
    v_ends = d["valid_ends"]
    lat = d["lat"]
    lon = d["lon"]
    qs_eval = d["qs_eval"].astype(np.float64)

    mask_all = reg_masks["KOR_all"]
    land_iy, land_ix = np.where(mask_all)
    M = len(land_iy)
    # Mapping from (iy, ix) -> land index
    grid_to_land = np.full(mask_all.shape, -1, dtype=int)
    grid_to_land[land_iy, land_ix] = np.arange(M)

    # Regional sub-masks & area weights over M land cells
    cos_land = np.cos(np.deg2rad(lat[land_iy]))
    reg_idx = {}
    reg_w = {}
    for rname, rmask in reg_masks.items():
        sub = rmask[land_iy, land_ix]
        reg_idx[rname] = sub
        w = cos_land[sub]
        reg_w[rname] = w / w.sum()

    # Load station daily obs
    asos_daily = pd.read_parquet(os.path.join(BASE_DIR, "data/asos/asos66_daily_1973_2026.parquet"))
    asos_daily["date_int"] = asos_daily["date"].dt.strftime("%Y%m%d").astype(int)
    col_a = "tmean" if var_g6 == "t15m" else "precip"
    piv_a = asos_daily.pivot(index="date_int", columns="stn", values=col_a).reindex(columns=asos_meta["stn"].tolist())

    nk_daily = pd.read_parquet(os.path.join(BASE_DIR, "data/nk/nk27_daily_2022_2026.parquet"))
    nk_daily["date_int"] = nk_daily["date"].dt.strftime("%Y%m%d").astype(int)
    col_nk = "tmean_c" if var_g6 == "t15m" else "prcp_mm"
    piv_nk = nk_daily.pivot(index="date_int", columns="stn", values=col_nk).reindex(columns=nk_meta["stn"].tolist())

    # Station -> nearest land cell index (strictly snapping to nearest Korean land cell!)
    def snap_to_land(st_lat, st_lon):
        d2 = (lat[land_iy][None, :] - st_lat[:, None]) ** 2 + (lon[land_ix][None, :] - st_lon[:, None]) ** 2
        return np.argmin(d2, axis=1)

    is_jeju = (asos_meta["group"] == "제주4").values
    idx_sk66 = snap_to_land(asos_meta["lat"].values, asos_meta["lon"].values)
    idx_sk62 = idx_sk66[~is_jeju]
    idx_nk27 = snap_to_land(nk_meta["lat"].values, nk_meta["lon"].values)

    # Extract land-only arrays (N, M)
    fc_m = d["fcst_mean"][:, mask_all].astype(np.float64)
    fc_s = d["fcst_std"][:, mask_all].astype(np.float64)
    obs = d["obs_era5"][:, mask_all].astype(np.float64)
    hc_m = d["hcst_mean_24"][:, :, mask_all].astype(np.float64)      # (N, 30, M)
    hc_o = d["hcst_obs_24"][:, :, mask_all].astype(np.float64)       # (N, 30, M)
    fc_cdf_obs = d["fcst_cdf_obs_q"][:, :, mask_all].astype(np.float64)
    fc_cdf_mod = d["fcst_cdf_mod_q"][:, :, mask_all].astype(np.float64)
    hc_cdf_obs = d["hcst_cdf_obs_q"][:, :, :, mask_all].astype(np.float64)

    N = len(inits)
    hc_years = np.arange(1993, 2023, dtype=np.float64)
    target_years = (v_starts // 10000).astype(np.float64)
    method_names = ["Raw", "Climatology", "QM_Static", "CCR_Detrend",
                    "NGR_Trend" if var_g6 == "t15m" else "BJP_LogSinh",
                    "PBC", "LPM"]

    # ==========================================================
    # PART 1: FORECAST (FCST, 2022-2026, all 230 inits)
    # ==========================================================
    obs_thr = np.transpose(np.nanquantile(hc_o, qs_eval, axis=1), (1, 0, 2))  # (N, 6, M)
    pred_mu = {m: np.full((N, M), np.nan) for m in method_names}
    pred_sd = {m: np.full((N, M), np.nan) for m in method_names}
    pred_cdf = {m: np.full((N, 6, M), np.nan) for m in method_names}

    # Causal rolling bias for LPM
    for i in range(N):
        vy = np.isfinite(hc_m[i, :, 0]) & np.isfinite(hc_o[i, :, 0])
        if vy.sum() < 15:
            continue
        if i >= 6:
            s0 = max(0, i - 18)
            past_err = fc_m[s0:i] - obs[s0:i]
            lpm_b = np.nanmean(past_err, axis=0)
            lpm_b = np.where(np.isfinite(lpm_b), lpm_b, 0.0)
        else:
            lpm_b = hc_m[i, vy].mean(axis=0) - hc_o[i, vy].mean(axis=0)

        om, osd, oc = predict_methods_1step(
            var_g6, hc_m[i, vy], hc_o[i, vy], hc_years[vy],
            fc_m[i], fc_s[i], fc_cdf_obs[i], fc_cdf_mod[i], hc_cdf_obs[i, vy],
            target_years[i], obs_thr[i], qs_eval, lpm_bias=lpm_b
        )
        for m in method_names:
            pred_mu[m][i] = om[m]
            pred_sd[m][i] = osd[m]
            pred_cdf[m][i] = oc[m]

    valid_i = np.isfinite(obs[:, 0]) & np.isfinite(pred_mu["Raw"][:, 0])
    obs_fcst_sk66 = np.full((N, 66), np.nan)
    obs_fcst_nk27 = np.full((N, 27), np.nan)
    for i in range(N):
        sub_a = piv_a.loc[int(v_starts[i]):int(v_ends[i])]
        if len(sub_a) > 0:
            obs_fcst_sk66[i] = np.nanmean(sub_a.values, axis=0)
        sub_n = piv_nk.loc[int(v_starts[i]):int(v_ends[i])]
        if len(sub_n) > 0:
            obs_fcst_nk27[i] = np.nanmean(sub_n.values, axis=0)

    out_rows = []
    # Aggregate FCST ERA5 + Station metrics per region
    for rname in ["KOR_all", "SK_noJeju", "SK_all", "NK"]:
        sub = reg_idx[rname]
        w_r = reg_w[rname]
        obs_r = obs[valid_i][:, sub]
        thr_r = obs_thr[valid_i][:, :, sub]
        cm_r = pred_mu["Climatology"][valid_i][:, sub]
        cs_r = pred_sd["Climatology"][valid_i][:, sub]

        for m in method_names:
            bias, rmse, crpss, rpss3, bss90, ser, ot90 = compute_region_metrics(
                obs_r, thr_r,
                pred_mu[m][valid_i][:, sub], pred_sd[m][valid_i][:, sub], pred_cdf[m][valid_i][:, :, sub],
                cm_r, cs_r, qs_eval, w_r
            )
            # Station RMSE & Bias for this region
            mu_v = pred_mu[m][valid_i]
            if rname == "SK_noJeju":
                err_st = mu_v[:, idx_sk62] - obs_fcst_sk66[valid_i][:, ~is_jeju]
            elif rname == "SK_all":
                err_st = mu_v[:, idx_sk66] - obs_fcst_sk66[valid_i]
            elif rname == "NK":
                err_st = mu_v[:, idx_nk27] - obs_fcst_nk27[valid_i]
            else:
                err_st = np.concatenate([
                    mu_v[:, idx_sk66] - obs_fcst_sk66[valid_i],
                    mu_v[:, idx_nk27] - obs_fcst_nk27[valid_i]
                ], axis=1)
            st_rmse = float(np.sqrt(np.nanmean(err_st ** 2)))
            st_bias = float(np.nanmean(err_st))

            out_rows.append({
                "phase": "FCST",
                "variable": var_g6,
                "scale": scale,
                "lead": lead,
                "region": rname,
                "method": m,
                "n_cases": int(valid_i.sum()),
                "era5_bias": round(bias, 3),
                "era5_rmse": round(rmse, 3),
                "era5_crpss": round(crpss, 4),
                "era5_rpss3": round(rpss3, 4),
                "era5_bss90": round(bss90, 4),
                "era5_ser": round(ser, 3),
                "era5_ot90": round(ot90, 3),
                "stn_rmse": round(st_rmse, 3),
                "stn_bias": round(st_bias, 3),
            })

    # ==========================================================
    # PART 2: HINDCAST (HCST Leave-One-Year-Out, 1993-2016)
    # Use all 52 calendar inits from 2024 (full uniform seasonal cycle, 52 x 24 = 1,248 cases)
    # ==========================================================
    idx_2024 = np.where((inits >= 20240101) & (inits <= 20241231))[0]
    n_cal = len(idx_2024)
    nyr = 24  # 1993..2016
    yrs24 = np.arange(1993, 2017, dtype=np.float64)

    n_cases_hc = n_cal * nyr
    hc_obs_all = np.full((n_cases_hc, M), np.nan)
    hc_thr_all = np.full((n_cases_hc, 6, M), np.nan)
    hc_pmu = {m: np.full((n_cases_hc, M), np.nan) for m in method_names}
    hc_psd = {m: np.full((n_cases_hc, M), np.nan) for m in method_names}
    hc_pcdf = {m: np.full((n_cases_hc, 6, M), np.nan) for m in method_names}
    hc_asos66 = np.full((n_cases_hc, 66), np.nan)

    # Precompute valid start/end month-day offsets from 2024 inits to map into 1993..2016
    row_ptr = 0
    for ii in idx_2024:
        ym24 = hc_m[ii, :nyr]           # (24, M)
        yo24 = hc_o[ii, :nyr]           # (24, M)
        hcdf24 = hc_cdf_obs[ii, :nyr]   # (24, 6, M)
        if not (np.isfinite(ym24[:, 0]).all() and np.isfinite(yo24[:, 0]).all()):
            row_ptr += nyr
            continue

        # Estimate HCST ensemble spread proxy from cross-year residual or HCST CDF width
        # (since cache stores hcst_mean_24 and hcst_cdf_obs_q, approximate member spread per year from hc_m interannual std * 0.6)
        hc_spread_proxy = np.maximum(ym24.std(axis=0, ddof=1) * 0.65, 0.25 if var_g6 == "t15m" else 0.5)

        vs_dt = pd.to_datetime(str(int(v_starts[ii])), format="%Y%m%d")
        ve_dt = pd.to_datetime(str(int(v_ends[ii])), format="%Y%m%d")
        dur_days = (ve_dt - vs_dt).days

        for y_idx in range(nyr):
            yr = int(yrs24[y_idx])
            tr = np.arange(nyr) != y_idx
            ym_tr = ym24[tr]
            yo_tr = yo24[tr]
            yrs_tr = yrs24[tr]
            thr_tr = np.quantile(yo_tr, qs_eval, axis=0)  # (6, M)
            mod_thr_tr = np.quantile(ym_tr, qs_eval, axis=0)
            # Empirical CDF of held-out year's forecast relative to training model quantiles
            fc_y = ym24[y_idx]
            fc_cdf_o_y = hcdf24[y_idx]
            fc_cdf_m_y = stats.norm.cdf((mod_thr_tr - fc_y[None, :]) / hc_spread_proxy[None, :])

            # LPM causal bias on training years (last 5 years or mean)
            lpm_b = ym_tr.mean(axis=0) - yo_tr.mean(axis=0)

            om, osd, oc = predict_methods_1step(
                var_g6, ym_tr, yo_tr, yrs_tr,
                fc_y, hc_spread_proxy, fc_cdf_o_y, fc_cdf_m_y, hcdf24[tr],
                float(yr), thr_tr, qs_eval, lpm_bias=lpm_b
            )
            hc_obs_all[row_ptr] = yo24[y_idx]
            hc_thr_all[row_ptr] = thr_tr
            for m in method_names:
                hc_pmu[m][row_ptr] = om[m]
                hc_psd[m][row_ptr] = osd[m]
                hc_pcdf[m][row_ptr] = oc[m]

            # Matching ASOS 66 obs for HCST year yr
            try:
                s_y = vs_dt.replace(year=yr)
            except ValueError:
                s_y = vs_dt.replace(year=yr, day=28)
            e_y = s_y + pd.Timedelta(days=dur_days)
            sub_a = piv_a.loc[int(s_y.strftime("%Y%m%d")):int(e_y.strftime("%Y%m%d"))]
            if len(sub_a) > 0:
                hc_asos66[row_ptr] = np.nanmean(sub_a.values, axis=0)
            row_ptr += 1

    vh = np.isfinite(hc_obs_all[:, 0]) & np.isfinite(hc_pmu["Raw"][:, 0])
    for rname in ["KOR_all", "SK_noJeju", "SK_all", "NK"]:
        sub = reg_idx[rname]
        w_r = reg_w[rname]
        obs_r = hc_obs_all[vh][:, sub]
        thr_r = hc_thr_all[vh][:, :, sub]
        cm_r = hc_pmu["Climatology"][vh][:, sub]
        cs_r = hc_psd["Climatology"][vh][:, sub]

        for m in method_names:
            bias, rmse, crpss, rpss3, bss90, ser, ot90 = compute_region_metrics(
                obs_r, thr_r,
                hc_pmu[m][vh][:, sub], hc_psd[m][vh][:, sub], hc_pcdf[m][vh][:, :, sub],
                cm_r, cs_r, qs_eval, w_r
            )
            mu_v = hc_pmu[m][vh]
            if rname == "SK_noJeju":
                err_st = mu_v[:, idx_sk62] - hc_asos66[vh][:, ~is_jeju]
                st_rmse = float(np.sqrt(np.nanmean(err_st ** 2)))
                st_bias = float(np.nanmean(err_st))
            elif rname in ("SK_all", "KOR_all"):
                err_st = mu_v[:, idx_sk66] - hc_asos66[vh]
                st_rmse = float(np.sqrt(np.nanmean(err_st ** 2)))
                st_bias = float(np.nanmean(err_st))
            else:
                # NK GTS 27-station daily data collected for FCST 2022-2026 only; HCST evaluated on ERA5 NK land (225 cells)
                st_rmse = np.nan
                st_bias = np.nan

            out_rows.append({
                "phase": "HCST_LOYO",
                "variable": var_g6,
                "scale": scale,
                "lead": lead,
                "region": rname,
                "method": m,
                "n_cases": int(vh.sum()),
                "era5_bias": round(bias, 3),
                "era5_rmse": round(rmse, 3),
                "era5_crpss": round(crpss, 4),
                "era5_rpss3": round(rpss3, 4),
                "era5_bss90": round(bss90, 4),
                "era5_ser": round(ser, 3),
                "era5_ot90": round(ot90, 3),
                "stn_rmse": round(st_rmse, 3) if np.isfinite(st_rmse) else np.nan,
                "stn_bias": round(st_bias, 3) if np.isfinite(st_bias) else np.nan,
            })

    print(f"[OK] {var_g6} {scale} L{lead} (FCST={int(valid_i.sum())}, HCST_LOYO={int(vh.sum())}) in {time.time()-t0:.1f}s")
    return out_rows


def main():
    t_all = time.time()
    _, _, reg_masks = build_regional_masks()
    for k, v in reg_masks.items():
        print(f"  Region {k}: {v.sum()} ERA5 0.25deg land cells")

    asos_meta = pd.read_csv(os.path.join(BASE_DIR, "data/asos/asos66_stations_meta.csv")).sort_values("stn").reset_index(drop=True)
    nk_meta = pd.read_csv(os.path.join(BASE_DIR, "data/nk/nk27_stations_meta.csv")).sort_values("stn").reset_index(drop=True)

    targets = [
        ("t15m", "mon", 1), ("t15m", "mon", 2), ("t15m", "mon", 3),
        ("prcp", "mon", 1), ("prcp", "mon", 2), ("prcp", "mon", 3),
        ("t15m", "week", 3), ("t15m", "week", 4), ("t15m", "week", 5), ("t15m", "week", 6),
        ("prcp", "week", 3), ("prcp", "week", 4), ("prcp", "week", 5), ("prcp", "week", 6),
    ]
    all_rows = []
    with ProcessPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(evaluate_one_target, (v, sc, ld, reg_masks, asos_meta, nk_meta)) for v, sc, ld in targets]
        for f in futs:
            all_rows.extend(f.result())

    df = pd.DataFrame(all_rows)
    out_csv = os.path.join(RES_DIR, "hcst_fcst_regional_benchmark.csv")
    df.to_csv(out_csv, index=False)
    df.to_csv(os.path.join(OUT_DIR, "hcst_fcst_regional_benchmark.csv"), index=False)
    print(f"\n[DONE] Saved {len(df)} regional rows -> {out_csv} in {time.time()-t_all:.1f}s")


if __name__ == "__main__":
    main()
