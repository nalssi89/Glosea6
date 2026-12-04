#!/usr/bin/env python3
"""
Step A:
1. Fetch official North Korea 27 GTS station metadata (stn_inf.php?inf=NKO)
   and 2022-03-07 ~ 2026-10-31 daily observations (09:00 & 21:00 KST from nko_sfctm.php).
2. Build exact Korean Peninsula Land Mask (South Korea + Jeju + North Korea)
   on the ERA5 0.25deg grid (57 x 49, lat 31..45, lon 122..134).
"""

import os
import time
import json
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from shapely.geometry import shape, Point, box
from shapely.ops import unary_union
from shapely.prepared import prep

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NK_DIR = os.path.join(BASE_DIR, "data/nk")
GEO_DIR = os.path.join(BASE_DIR, "data/geo")
RES_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(NK_DIR, exist_ok=True)
os.makedirs(RES_DIR, exist_ok=True)

KMA_KEY = os.environ["KMA_KEY"]
HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
}


def make_session():
    s = requests.Session()
    retry = Retry(total=3, backoff_factor=0.4, status_forcelist=[429, 500, 502, 503, 504])
    adapter = HTTPAdapter(pool_connections=32, pool_maxsize=32, max_retries=retry)
    s.mount("https://", adapter)
    s.headers.update(HEADERS)
    return s


def build_korea_land_mask():
    """Rasterize accurate South Korea (incl. Jeju) + North Korea polygons onto ERA5 0.25deg grid."""
    with open(os.path.join(GEO_DIR, "southkorea_maps.geojson"), "r", encoding="utf-8") as f:
        sk_gj = json.load(f)
    with open(os.path.join(GEO_DIR, "northkorea_adm0.geojson"), "r", encoding="utf-8") as f:
        nk_gj = json.load(f)

    sk_geom = unary_union([shape(feat["geometry"]).buffer(0) for feat in sk_gj["features"]])
    nk_geom = unary_union([shape(feat["geometry"]).buffer(0) for feat in nk_gj["features"]])
    kor_geom = unary_union([sk_geom, nk_geom])

    sk_prep = prep(sk_geom)
    nk_prep = prep(nk_geom)
    kor_prep = prep(kor_geom)

    lat = np.round(np.arange(31.0, 45.01, 0.25), 2)  # 57
    lon = np.round(np.arange(122.0, 134.01, 0.25), 2)  # 49

    mask_sk = np.zeros((len(lat), len(lon)), dtype=bool)
    mask_nk = np.zeros((len(lat), len(lon)), dtype=bool)
    mask_all = np.zeros((len(lat), len(lon)), dtype=bool)

    # A 0.25deg cell is Korean land if its center is inside OR >= 25% of the 0.25deg cell intersects Korea land
    # (ensures Jeju, coastal strips, and Ulleungdo/islands are accurately represented without ocean bleed)
    half = 0.125
    cell_area = (2 * half) ** 2
    for iy, la in enumerate(lat):
        for ix, lo in enumerate(lon):
            pt = Point(lo, la)
            if kor_prep.contains(pt):
                mask_all[iy, ix] = True
                if sk_prep.contains(pt):
                    mask_sk[iy, ix] = True
                elif nk_prep.contains(pt):
                    mask_nk[iy, ix] = True
                else:
                    # Boundary cell between SK and NK
                    mask_sk[iy, ix] = True
            else:
                cell = box(lo - half, la - half, lo + half, la + half)
                if kor_prep.intersects(cell):
                    inter_all = kor_geom.intersection(cell).area / cell_area
                    if inter_all >= 0.25:
                        mask_all[iy, ix] = True
                        sk_a = sk_geom.intersection(cell).area if sk_prep.intersects(cell) else 0.0
                        nk_a = nk_geom.intersection(cell).area if nk_prep.intersects(cell) else 0.0
                        if sk_a >= nk_a:
                            mask_sk[iy, ix] = True
                        else:
                            mask_nk[iy, ix] = True

    # Ensure Jeju cells (around 33.25-33.50N, 126.25-127.00E) are checked
    jeju_count = int(mask_sk[(lat >= 33.0) & (lat <= 33.75), :][:, (lon >= 126.0) & (lon <= 127.25)].sum())
    print(f"[LAND MASK] Total Korea land cells = {mask_all.sum()} / {mask_all.size} "
          f"(SK+Jeju = {mask_sk.sum()}, NK = {mask_nk.sum()}, Jeju cells = {jeju_count})")

    out_path = os.path.join(RES_DIR, "korea_land_mask_025deg.npz")
    np.savez_compressed(
        out_path,
        lat=lat,
        lon=lon,
        mask_all=mask_all,
        mask_sk=mask_sk,
        mask_nk=mask_nk,
    )
    print(f"[LAND MASK] Saved -> {out_path}")
    return mask_all, mask_sk, mask_nk


def fetch_nk27_metadata(session):
    url = f"https://apihub.kma.go.kr/api/typ01/url/stn_inf.php?inf=NKO&stn=&tm=20240715&help=0&authKey={KMA_KEY}"
    r = session.get(url, timeout=20)
    r.raise_for_status()
    rows = []
    for line in r.text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        if len(parts) < 11:
            continue
        sid = int(parts[0])
        stn = 47000 + sid if sid < 1000 else sid
        lon = float(parts[1])
        lat = float(parts[2])
        ht = float(parts[4])
        name_ko = parts[9]
        name_en = parts[10]
        rows.append({"stn": stn, "name": name_ko, "name_en": name_en, "group": "북한27", "lat": lat, "lon": lon, "ht": ht})
    df = pd.DataFrame(rows).sort_values("stn").reset_index(drop=True)
    out = os.path.join(NK_DIR, "nk27_stations_meta.csv")
    df.to_csv(out, index=False)
    print(f"[NK META] Saved {len(df)} North Korea stations -> {out}")
    return df


def fetch_one_timestamp(session, ts_str):
    url = f"https://apihub.kma.go.kr/api/typ01/url/nko_sfctm.php?tm={ts_str}&stn=0&help=0&authKey={KMA_KEY}"
    try:
        r = session.get(url, timeout=15)
        if r.status_code != 200:
            return []
        out = []
        for line in r.text.splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            if len(parts) < 6:
                continue
            tm = parts[0]
            try:
                stn = int(parts[1])
                ta = float(parts[2])
                ta_min = float(parts[3])
                ta_max = float(parts[4])
                rn = float(parts[5])
            except ValueError:
                continue
            out.append((tm, stn, ta, ta_min, ta_max, rn))
        return out
    except Exception:
        return []


def fetch_nk27_daily(session, start_date="2022-03-07", end_date="2026-10-31"):
    out_pq = os.path.join(NK_DIR, "nk27_daily_2022_2026.parquet")
    if os.path.exists(out_pq):
        df = pd.read_parquet(out_pq)
        print(f"[NK DAILY] Loaded cached {len(df)} rows from {out_pq}")
        return df

    d0 = datetime.strptime(start_date, "%Y-%m-%d")
    d1 = datetime.strptime(end_date, "%Y-%m-%d")
    timestamps = []
    cur = d0
    while cur <= d1:
        ds = cur.strftime("%Y%m%d")
        timestamps.append(ds + "0900")
        timestamps.append(ds + "2100")
        cur += timedelta(days=1)

    print(f"[NK DAILY] Fetching {len(timestamps)} timestamps (09:00 & 21:00 KST, {start_date}..{end_date})...")
    t0 = time.time()
    all_rows = []
    done = 0
    with ThreadPoolExecutor(max_workers=20) as ex:
        futs = [ex.submit(fetch_one_timestamp, session, ts) for ts in timestamps]
        for fut in as_completed(futs):
            res = fut.result()
            if res:
                all_rows.extend(res)
            done += 1
            if done % 600 == 0 or done == len(timestamps):
                print(f"  progress: {done}/{len(timestamps)} ({time.time()-t0:.1f}s), raw rows={len(all_rows)}")

    raw = pd.DataFrame(all_rows, columns=["tm", "stn", "ta", "ta_min", "ta_max", "rn"])
    raw["date"] = raw["tm"].str.slice(0, 8)
    raw["hh"] = raw["tm"].str.slice(8, 10)

    # Clean sentinel missing values (-99.0 for temp, -9.0 for no-precip/missing)
    raw["ta"] = raw["ta"].where(raw["ta"] > -60.0, np.nan)
    raw["ta_min"] = raw["ta_min"].where(raw["ta_min"] > -60.0, np.nan)
    raw["ta_max"] = raw["ta_max"].where(raw["ta_max"] > -60.0, np.nan)
    # In nko_sfctm.php, RN = -9.0 when dry/unreported, >= 0.0 when rain measured
    raw["rn_clean"] = np.where(raw["rn"] >= 0.0, raw["rn"], 0.0)
    raw["rn_valid"] = raw["ta"].notna()  # station reported at this synoptic time

    # Pivot 09 and 21 per (date, stn)
    g09 = raw[raw["hh"] == "09"].groupby(["date", "stn"], as_index=False).agg(
        ta_09=("ta", "first"), ta_min=("ta_min", "first"), rn_09=("rn_clean", "first"), rep_09=("rn_valid", "first")
    )
    g21 = raw[raw["hh"] == "21"].groupby(["date", "stn"], as_index=False).agg(
        ta_21=("ta", "first"), ta_max=("ta_max", "first"), rn_21=("rn_clean", "first"), rep_21=("rn_valid", "first")
    )
    daily = pd.merge(g09, g21, on=["date", "stn"], how="outer")

    # Daily mean temp: prefer (ta_min + ta_max)/2 when both exist, else mean(ta_09, ta_21)
    t_mm = 0.5 * (daily["ta_min"] + daily["ta_max"])
    t_921 = daily[["ta_09", "ta_21"]].mean(axis=1)
    daily["tmean_c"] = np.where(t_mm.notna(), t_mm, t_921)

    # Daily precip (mm): sum of 12h accumulations (09 + 21) if at least one synoptic report exists
    has_rep = daily["rep_09"].fillna(False) | daily["rep_21"].fillna(False)
    daily["prcp_mm"] = np.where(has_rep, daily["rn_09"].fillna(0.0) + daily["rn_21"].fillna(0.0), np.nan)

    daily["date"] = pd.to_datetime(daily["date"], format="%Y%m%d")
    daily = daily[["date", "stn", "tmean_c", "prcp_mm", "ta_min", "ta_max"]].sort_values(["date", "stn"]).reset_index(drop=True)
    daily.to_parquet(out_pq, index=False)
    print(f"[NK DAILY] Saved {len(daily)} station-days ({daily['stn'].nunique()} stations) -> {out_pq}")
    print(f"  temp valid: {daily['tmean_c'].notna().mean()*100:.1f}%, prcp valid: {daily['prcp_mm'].notna().mean()*100:.1f}%, "
          f"mean T={daily['tmean_c'].mean():.2f}C, mean P={daily['prcp_mm'].mean():.2f}mm/d")
    return daily


def main():
    build_korea_land_mask()
    sess = make_session()
    fetch_nk27_metadata(sess)
    fetch_nk27_daily(sess)


if __name__ == "__main__":
    main()
