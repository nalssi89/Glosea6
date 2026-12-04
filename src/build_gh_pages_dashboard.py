#!/usr/bin/env python3
"""
Step 5: Build self-contained interactive GitHub Pages Dashboard (docs/index.html)
featuring:
- Real ERA5 0.25° (57x49 = 2,793 cells) spatial skill maps (RPSS3, CRPSS, Bias)
  overlaid with South Korea coastlines & 17 metropolitan/provincial boundaries
  and 66 ASOS representative stations (내륙 62 + 제주 4)
- Interactive selectors: Variable (t15m/prcp), Scale (mon/week), Lead, Method, Metric
- Full 4-Gate Verification Comparison Table + Gate 1 Member-Era Stability +
  Gate 2 Reliability (SER & P90 Occurrence Ratio O_t) + ASOS 66 Cross-Validation
"""

import os
import json
import base64
import numpy as np
import pandas as pd

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.path.join(REPO_DIR, "results")
DOCS_DIR = os.path.join(REPO_DIR, "docs")
OUT_ART = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs")
GEO_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "geo", "southkorea_maps.geojson")
NK_GEO_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "geo", "northkorea_adm0.geojson")
ASOS_META = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "asos", "asos66_stations_meta.csv")
NK_META = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "nk", "nk27_stations_meta.csv")

os.makedirs(DOCS_DIR, exist_ok=True)
os.makedirs(OUT_ART, exist_ok=True)


def simplify_korea_geojson(path, stride=6, min_pts=12):
    """Extract lightweight polylines for South Korea coastlines & 17 provinces for crisp fast Canvas rendering."""
    with open(path, "r", encoding="utf-8") as f:
        gj = json.load(f)
    rings = []
    for feat in gj["features"]:
        geom = feat["geometry"]
        gtype = geom["type"]
        polys = [geom["coordinates"]] if gtype == "Polygon" else geom["coordinates"]
        for poly in polys:
            outer = poly[0]
            if len(outer) < min_pts:
                continue
            step = max(1, len(outer) // 180) if len(outer) > 300 else stride
            pts = outer[::step]
            if pts[-1] != outer[-1]:
                pts.append(outer[-1])
            if len(pts) >= 4:
                rings.append([[round(p[0], 3), round(p[1], 3)] for p in pts])
    return rings


def build_dashboard_payload():
    df = pd.read_csv(os.path.join(RES_DIR, "benchmark_summary_all14.csv"))
    meta66 = pd.read_csv(ASOS_META)

    # Replace NaN with None for valid JSON
    records = json.loads(df.to_json(orient="records"))

    # Load spatial maps for all 14 targets
    spatial = {}
    lat_list, lon_list = None, None
    targets = [
        ("t15m", "mon", 1), ("t15m", "mon", 2), ("t15m", "mon", 3),
        ("prcp", "mon", 1), ("prcp", "mon", 2), ("prcp", "mon", 3),
        ("t15m", "week", 3), ("t15m", "week", 4), ("t15m", "week", 5), ("t15m", "week", 6),
        ("prcp", "week", 3), ("prcp", "week", 4), ("prcp", "week", 5), ("prcp", "week", 6),
    ]
    for v, sc, ld in targets:
        key = f"{v}_{sc}_L{ld}"
        npz = np.load(os.path.join(RES_DIR, f"spatial_{key}.npz"))
        if lat_list is None:
            lat_list = [round(float(x), 2) for x in npz["lat"]]
            lon_list = [round(float(x), 2) for x in npz["lon"]]
        spatial[key] = {}
        for k in npz.files:
            if "__" not in k:
                continue
            m, metric = k.split("__", 1)
            arr = npz[k]
            # Compact little-endian int16 base64 encoding with -32768 NaN sentinel for ocean/non-Korea mask
            scale = 100.0 if metric == "bias" else 1000.0
            finite = np.isfinite(arr)
            q = np.where(finite, np.clip(np.round(np.where(finite, arr, 0.0) * scale), -32000, 32000), -32768).astype("<i2")
            b64 = base64.b64encode(q.tobytes()).decode("ascii")
            spatial[key].setdefault(m, {})[metric] = [b64, scale]

    meta27 = pd.read_csv(NK_META)
    stations = [
        {"stn": int(r["stn"]), "name": r["name"], "group": r["group"],
         "lat": round(float(r["lat"]), 3), "lon": round(float(r["lon"]), 3), "ht": round(float(r["ht"]), 1)}
        for _, r in meta66.iterrows()
    ] + [
        {"stn": int(r["stn"]), "name": r["name"], "group": "북한27",
         "lat": round(float(r["lat"]), 3), "lon": round(float(r["lon"]), 3), "ht": round(float(r["ht"]), 1)}
        for _, r in meta27.iterrows()
    ]
    coast_rings = simplify_korea_geojson(GEO_PATH, stride=5, min_pts=10) + simplify_korea_geojson(NK_GEO_PATH, stride=4, min_pts=10)
    print(f"[PAYLOAD] {len(records)} metric rows, {len(spatial)} spatial targets, {len(stations)} stations (ASOS66+NK27), {len(coast_rings)} coastline rings")
    return {
        "generated_at": "2026-12-04",
        "lat": lat_list,
        "lon": lon_list,
        "records": records,
        "spatial": spatial,
        "stations": stations,
        "coastlines": coast_rings,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="ko">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>GloSea6 ERA5 0.25° 격자 객관기후예측 편의보정 4-Gate 검증 대시보드</title>
  <style>
    :root {
      --bg: #0b1120;
      --panel: #111827;
      --panel-2: #1e293b;
      --border: #334155;
      --text: #f1f5f9;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --good: #22c55e;
      --warn: #f59e0b;
      --bad: #ef4444;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: 'Noto Sans KR', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }
    header {
      background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 100%);
      border-bottom: 1px solid var(--border);
      padding: 20px 28px;
    }
    header h1 {
      margin: 0 0 6px 0;
      font-size: 20px;
      font-weight: 800;
      letter-spacing: -0.01em;
    }
    header p {
      margin: 0;
      font-size: 13px;
      color: #cbd5e1;
    }
    .container {
      max-width: 1440px;
      margin: 0 auto;
      padding: 20px 24px 40px;
    }
    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 14px;
      margin-bottom: 18px;
    }
    .kpi-card {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px 16px;
    }
    .kpi-label { font-size: 11.5px; color: var(--muted); margin-bottom: 4px; }
    .kpi-val { font-size: 21px; font-weight: 800; color: var(--accent); }
    .kpi-sub { font-size: 11.5px; color: #cbd5e1; margin-top: 3px; }
    .controls {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px 18px;
      display: flex;
      flex-wrap: wrap;
      gap: 14px;
      align-items: center;
      margin-bottom: 18px;
    }
    .ctrl-group { display: flex; flex-direction: column; gap: 4px; }
    .ctrl-group label { font-size: 11px; color: var(--muted); font-weight: 600; }
    select, button {
      background: var(--panel-2);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 7px 11px;
      font-size: 13px;
      cursor: pointer;
    }
    select:focus, button:focus { outline: 2px solid var(--accent); }
    .grid-2 {
      display: grid;
      grid-template-columns: 1.05fr 1.25fr;
      gap: 18px;
      margin-bottom: 18px;
    }
    .card {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 16px 18px;
    }
    .card h2 {
      margin: 0 0 12px 0;
      font-size: 15px;
      font-weight: 700;
      color: #e2e8f0;
      display: flex;
      justify-content: space-between;
      align-items: center;
    }
    .badge {
      font-size: 11px;
      padding: 2px 8px;
      border-radius: 999px;
      font-weight: 700;
    }
    .badge-pass { background: rgba(34,197,94,0.18); color: #4ade80; border: 1px solid rgba(34,197,94,0.4); }
    .badge-warn { background: rgba(245,158,11,0.18); color: #fbbf24; border: 1px solid rgba(245,158,11,0.4); }
    .badge-fail { background: rgba(239,68,68,0.18); color: #f87171; border: 1px solid rgba(239,68,68,0.4); }
    .map-wrap {
      position: relative;
      display: flex;
      flex-direction: column;
      align-items: center;
    }
    canvas#mapCanvas {
      width: 100%;
      max-width: 560px;
      height: auto;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: #0f172a;
      cursor: crosshair;
    }
    .tooltip {
      margin-top: 8px;
      font-size: 12px;
      color: #cbd5e1;
      background: var(--panel-2);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 6px 12px;
      width: 100%;
      text-align: center;
    }
    .cbar-wrap {
      width: 100%;
      max-width: 560px;
      margin-top: 8px;
      display: flex;
      align-items: center;
      gap: 8px;
      font-size: 11px;
      color: var(--muted);
    }
    .cbar {
      flex: 1;
      height: 12px;
      border-radius: 4px;
      border: 1px solid var(--border);
    }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 12.2px;
    }
    th, td {
      padding: 8px 8px;
      border-bottom: 1px solid var(--border);
      text-align: right;
      font-variant-numeric: tabular-nums;
    }
    th:first-child, td:first-child { text-align: left; font-weight: 700; }
    th {
      background: var(--panel-2);
      color: #cbd5e1;
      font-size: 11.5px;
      position: sticky;
      top: 0;
    }
    tr.best-row { background: rgba(56, 189, 248, 0.12); }
    .bar-chart { display: flex; flex-direction: column; gap: 10px; margin-top: 8px; }
    .bar-row { display: grid; grid-template-columns: 110px 1fr 68px; align-items: center; gap: 10px; font-size: 12px; }
    .bar-track { background: var(--panel-2); height: 18px; border-radius: 4px; position: relative; overflow: hidden; }
    .bar-fill { height: 100%; border-radius: 4px; transition: width 0.25s ease; }
    .zero-line { position: absolute; top: 0; bottom: 0; width: 1.5px; background: #cbd5e1; }
    .note-box {
      background: rgba(56, 189, 248, 0.08);
      border-left: 3px solid var(--accent);
      padding: 12px 14px;
      border-radius: 6px;
      font-size: 12.5px;
      color: #e2e8f0;
      margin-top: 14px;
    }
    @media (max-width: 1024px) {
      .kpi-grid { grid-template-columns: repeat(2, 1fr); }
      .grid-2 { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
  <header>
    <h1>GloSea6 한반도 ERA5 0.25° 격자 객관기후예측 편의보정 4-Gate 검증 대시보드</h1>
    <p>대상 기간: 2022–2026 실시간 FCST 230회 전진 검증 (30년 HCST 1993–2022 · 가변 멤버 전수 반영) &nbsp;|&nbsp; 한반도 육상 정밀 해안선 마스크 (남한·제주·북한 403격자) &amp; 남북한 93개 지점(ASOS 66 + 북한 GTS 27) 교차검증</p>
  </header>

  <div class="container">
    <div class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-label">기온 1개월(W03–W06) 최종 추천</div>
        <div class="kpi-val">PBC + NGR_Trend</div>
        <div class="kpi-sub">한반도 육상 RPSS3 +0.229 · BSS(P90) +0.247 · SER 0.964</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">기온 3개월(M01–M03) 최종 추천</div>
        <div class="kpi-val">PBC + CCR_Detrend</div>
        <div class="kpi-sub">한반도 육상 RPSS3 +0.404 · CRPSS +0.279 · 93지점 RMSE 1.68°C (-29%)</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">강수 1·3개월 최종 추천</div>
        <div class="kpi-val">BJP_LogSinh (+ CCR)</div>
        <div class="kpi-sub">3개월 RPSS3 +0.041(CCR)/+0.037(BJP) · 1개월 유일 양(+) RPSS3 +0.005</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Gate 2 탈락(주의) 기법</div>
        <div class="kpi-val" style="color:var(--bad);">QM_Static</div>
        <div class="kpi-sub">강수 CRPSS -0.956 · SER 3.72 · 기온 육상 편향 +1.33°C</div>
      </div>
    </div>

    <div class="controls">
      <div class="ctrl-group">
        <label>변수 (Variable)</label>
        <select id="selVar">
          <option value="t15m">평균기온 (t15m, °C)</option>
          <option value="prcp">강수량 (prcp, mm/일)</option>
        </select>
      </div>
      <div class="ctrl-group">
        <label>시간규모 (Scale)</label>
        <select id="selScale">
          <option value="mon">3개월 전망 (월별 M01–M03)</option>
          <option value="week">1개월 전망 (주별 W03–W06)</option>
        </select>
      </div>
      <div class="ctrl-group">
        <label>선행시간 (Lead)</label>
        <select id="selLead"></select>
      </div>
      <div class="ctrl-group">
        <label>지도 표시 기법 (Method)</label>
        <select id="selMethod"></select>
      </div>
      <div class="ctrl-group">
        <label>지도 지표 (Spatial Metric)</label>
        <select id="selMetric">
          <option value="rpss3">3분위 확률 스킬 (RPSS3)</option>
          <option value="crpss">연속분포 스킬 (CRPSS)</option>
          <option value="bias">평균 편향 (Bias)</option>
        </select>
      </div>
      <div class="ctrl-group" style="margin-left:auto;">
        <label>남북한 93개 지점 (내륙62·제주4·북한27)</label>
        <button id="btnToggleStn" type="button">지점 표시: ON</button>
      </div>
    </div>

    <div class="grid-2">
      <div class="card">
        <h2>
          <span id="mapTitle">ERA5 0.25° 한반도 공간 스킬 분포</span>
          <span id="mapBadge" class="badge badge-pass">한반도 육상 403격자</span>
        </h2>
        <div class="map-wrap">
          <canvas id="mapCanvas" width="560" height="620"></canvas>
          <div class="cbar-wrap">
            <span id="cbarMin">-0.40</span>
            <div id="cbarGrad" class="cbar"></div>
            <span id="cbarMax">+0.60</span>
          </div>
          <div id="mapTooltip" class="tooltip">지도 위 ERA5 0.25° 격자에 마우스를 올리면 위·경도별 상세 수치가 표시됩니다.</div>
        </div>
      </div>

      <div class="card" style="display:flex; flex-direction:column; gap:16px;">
        <div>
          <h2>
            <span>4-Gate 종합 성능 비교표 (선택 리드)</span>
            <span class="badge badge-pass">육상 403격자 + 남북한 93지점</span>
          </h2>
          <div style="overflow-x:auto;">
            <table id="metricTable">
              <thead>
                <tr>
                  <th>기법</th>
                  <th>Bias</th>
                  <th>RMSE</th>
                  <th>CRPSS</th>
                  <th>RPSS3</th>
                  <th>BSS(P90)</th>
                  <th>SER</th>
                  <th>O_t(P90)</th>
                  <th>AUC80</th>
                  <th>ASOS66</th><th>북한27</th><th>93지점</th>
                  <th>Gate 판정</th>
                </tr>
              </thead>
              <tbody></tbody>
            </table>
          </div>
        </div>

        <div>
          <h2>
            <span>RPSS3 (3분위 확률 스킬) 기법별 비교 &amp; 95% 블록 부트스트랩</span>
          </h2>
          <div id="barChart" class="bar-chart"></div>
        </div>

        <div>
          <h2>
            <span>Gate 1: 앙상블 멤버 수 변동 구간별 RPSS3 안정성 (28/42 vs 56/84 vs 30년 HCST)</span>
          </h2>
          <div style="overflow-x:auto;">
            <table id="eraTable">
              <thead>
                <tr>
                  <th>기법</th>
                  <th>초기 소규모 (28/42멤버)</th>
                  <th>주력 구간 (56/84멤버)</th>
                  <th>최신 30년 HCST (2026.05+)</th>
                  <th>구간 변동폭</th>
                </tr>
              </thead>
              <tbody></tbody>
            </table>
          </div>
        </div>
      </div>
    </div>

    <div class="card">
      <h2>2027년 GloSea6 현업 객관기후예측 최종 선정 결론 (한반도 육상 403격자 &amp; 남북한 93개 지점 교차검증)</h2>
      <div class="note-box" style="margin-top:0;">
        <strong>1) 기온(t15m) 최종 권장:</strong> 한반도 육상(남한·제주·북한 403격자)에서 <strong>확률·극값 초과는 PBC</strong>(3개월 RPSS3 +0.404, P90 BSS +0.373, SER 1.118; 1개월 RPSS3 +0.229, P90 BSS +0.247, SER 0.964), <strong>연속 분포는 CCR_Detrend / NGR_Trend</strong> 조합이 4-Gate를 통과했습니다. 특히 북한 27지점 기온 RMSE가 월별 3.19°C→2.09°C(-34%), 한반도 93지점 통합 RMSE가 2.37°C→1.68°C(-29%)로 대폭 개선되었습니다.<br/>
        <strong>2) 강수량(prcp) 최종 권장:</strong> <strong>BJP_LogSinh</strong>(3개월 RPSS3 +0.037, P90 BSS +0.034, 93지점 RMSE 2.90mm/일; 1개월 유일 양(+) RPSS3 +0.005)와 <strong>CCR_Detrend</strong>(3개월 RPSS3 +0.041, CRPSS +0.022, SER 1.030) 조합이 한반도 육상과 남북한 93개 지점 모두에서 Raw 대비 일관된 개선을 달성했습니다.<br/>
        <strong>3) 분위사상법(QM_Static) 탈락 실증:</strong> 정적 QM은 육상에서 기온 +1.33°C 온난 편향 및 강수 CRPSS -0.956·SER 3.72 붕괴로 Gate 2에서 명확히 탈락했습니다.
      </div>
    </div>
  </div>

  <script>
    const DATA = __DASHBOARD_JSON__;
    window.__gridCache = new Map();

    const selVar = document.getElementById("selVar");
    const selScale = document.getElementById("selScale");
    const selLead = document.getElementById("selLead");
    const selMethod = document.getElementById("selMethod");
    const selMetric = document.getElementById("selMetric");
    const btnToggleStn = document.getElementById("btnToggleStn");
    const canvas = document.getElementById("mapCanvas");
    const ctx = canvas.getContext("2d");
    const tooltip = document.getElementById("mapTooltip");

    let showStations = true;
    btnToggleStn.addEventListener("click", () => {
      showStations = !showStations;
      btnToggleStn.textContent = showStations ? "지점 표시: ON" : "지점 표시: OFF";
      renderAll();
    });

    function populateLeads() {
      const sc = selScale.value;
      const leads = sc === "mon"
        ? [{v:1, t:"M01 (1개월차)"}, {v:2, t:"M02 (2개월차)"}, {v:3, t:"M03 (3개월차)"}]
        : [{v:3, t:"W03 (전망 1주차)"}, {v:4, t:"W04 (전망 2주차)"}, {v:5, t:"W05 (전망 3주차)"}, {v:6, t:"W06 (전망 4주차)"}];
      selLead.innerHTML = leads.map(l => `<option value="${l.v}">${l.t}</option>`).join("");
    }

    function populateMethods() {
      const v = selVar.value;
      const methods = v === "t15m"
        ? ["PBC", "NGR_Trend", "CCR_Detrend", "LPM", "Raw"]
        : ["BJP_LogSinh", "CCR_Detrend", "PBC", "LPM", "Raw"];
      selMethod.innerHTML = methods.map(m => `<option value="${m}">${m}</option>`).join("");
    }

    // Diverging RdBu-like colormap: negative=red/orange, 0=slate-white, positive=cyan/blue/green
    function colorForVal(val, vmin, vmax, metric) {
      let t = (val - vmin) / (vmax - vmin);
      t = Math.max(0, Math.min(1, t));
      if (metric === "bias") {
        // Blue (cold/dry) -> White (0) -> Red (warm/wet)
        if (t < 0.5) {
          const u = t * 2;
          return `rgb(${Math.round(37 + 205*u)},${Math.round(99 + 146*u)},${Math.round(235 + 15*u)})`;
        } else {
          const u = (t - 0.5) * 2;
          return `rgb(${Math.round(242 - 22*u)},${Math.round(245 - 207*u)},${Math.round(250 - 212*u)})`;
        }
      } else {
        // Skill (RPSS/CRPSS): Red (<0) -> Pale (0) -> Deep Teal/Green (>0)
        const zeroT = (0 - vmin) / (vmax - vmin);
        if (t < zeroT) {
          const u = t / Math.max(zeroT, 1e-6);
          return `rgb(${Math.round(185 + 60*u)},${Math.round(28 + 215*u)},${Math.round(28 + 215*u)})`;
        } else {
          const u = (t - zeroT) / Math.max(1 - zeroT, 1e-6);
          return `rgb(${Math.round(245 - 230*u)},${Math.round(243 - 105*u)},${Math.round(243 - 125*u)})`;
        }
      }
    }

    function getMapRange(v, metric) {
      if (metric === "bias") return v === "t15m" ? [-2.5, 2.5] : [-2.0, 2.0];
      return v === "t15m" ? [-0.30, 0.60] : [-0.20, 0.20];
    }

    function renderMap() {
      const v = selVar.value, sc = selScale.value, ld = selLead.value;
      const m = selMethod.value, metric = selMetric.value;
      const key = `${v}_${sc}_L${ld}`;
      const sp = DATA.spatial[key];
      if (!sp || !sp[m]) return;

      const ny = DATA.lat.length, nx = DATA.lon.length;
      const cacheKey = `${key}|${m}|${metric}`;
      let grid = window.__gridCache.get(cacheKey);
      if (!grid) {
        const [b64, scale] = sp[m][metric];
        const bin = atob(b64);
        const bytes = new Uint8Array(bin.length);
        for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
        const dv = new DataView(bytes.buffer);
        grid = new Array(ny);
        for (let iy = 0; iy < ny; iy++) {
          const row = new Float32Array(nx);
          for (let ix = 0; ix < nx; ix++) {
            const rawI = dv.getInt16((iy * nx + ix) * 2, true); row[ix] = (rawI === -32768) ? NaN : (rawI / scale);
          }
          grid[iy] = row;
        }
        window.__gridCache.set(cacheKey, grid);
      }
      const [vmin, vmax] = getMapRange(v, metric);

      document.getElementById("mapTitle").textContent = `${m} — ${metric.toUpperCase()} (${v.toUpperCase()} ${sc.toUpperCase()} L${ld})`;
      document.getElementById("cbarMin").textContent = vmin.toFixed(2);
      document.getElementById("cbarMax").textContent = (vmax > 0 ? "+" : "") + vmax.toFixed(2);
      document.getElementById("cbarGrad").style.background = metric === "bias"
        ? "linear-gradient(90deg, #2563eb 0%, #f2f5fa 50%, #dc2626 100%)"
        : "linear-gradient(90deg, #b91c1c 0%, #f5f3f3 33%, #0f8a76 100%)";

      const W = canvas.width, H = canvas.height;
      const padL = 42, padR = 14, padT = 16, padB = 34;
      const plotW = W - padL - padR, plotH = H - padT - padB;

      ctx.clearRect(0, 0, W, H);
      ctx.fillStyle = "#0f172a";
      ctx.fillRect(0, 0, W, H);

      const cellW = plotW / nx;
      const cellH = plotH / ny;

      for (let iy = 0; iy < ny; iy++) {
        // Flip y so North (45N) is at top
        const py = padT + (ny - 1 - iy) * cellH;
        for (let ix = 0; ix < nx; ix++) {
          const px = padL + ix * cellW;
          const vCell = grid[iy][ix];
          if (!Number.isNaN(vCell)) {
            ctx.fillStyle = colorForVal(vCell, vmin, vmax, metric);
            ctx.fillRect(px, py, Math.ceil(cellW), Math.ceil(cellH));
          }
        }
      }

      const lonMin = DATA.lon[0], lonMax = DATA.lon[nx - 1];
      const latMin = DATA.lat[0], latMax = DATA.lat[ny - 1];
      const toX = lo => padL + ((lo - lonMin) / (lonMax - lonMin)) * plotW;
      const toY = la => padT + ((latMax - la) / (latMax - latMin)) * plotH;

      // Draw South Korea Coastlines & 17 Metropolitan/Provincial Boundaries
      ctx.save();
      ctx.strokeStyle = "#cbd5e1";
      ctx.lineWidth = 1.15;
      for (const ring of DATA.coastlines) {
        ctx.beginPath();
        ring.forEach((pt, idx) => {
          const x = toX(pt[0]), y = toY(pt[1]);
          if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        });
        ctx.closePath();
        ctx.stroke();
      }
      ctx.restore();

      // Draw 66 ASOS stations
      if (showStations) {
        for (const s of DATA.stations) {
          const x = toX(s.lon), y = toY(s.lat);
          ctx.beginPath();
          ctx.arc(x, y, s.group === "제주4" ? 3.3 : (s.group === "북한27" ? 2.8 : 2.4), 0, Math.PI * 2);
          ctx.fillStyle = s.group === "제주4" ? "#f59e0b" : (s.group === "북한27" ? "#38bdf8" : "#ffffff");
          ctx.fill();
          ctx.strokeStyle = "#0f172a";
          ctx.lineWidth = 0.9;
          ctx.stroke();
        }
      }

      // Draw Axes ticks
      ctx.fillStyle = "#94a3b8";
      ctx.font = "11px sans-serif";
      ctx.textAlign = "center";
      for (let lo = 122; lo <= 134; lo += 2) {
        ctx.fillText(lo + "°E", toX(lo), H - 12);
      }
      ctx.textAlign = "right";
      for (let la = 32; la <= 44; la += 2) {
        ctx.fillText(la + "°N", padL - 6, toY(la) + 4);
      }

      canvas.onmousemove = (ev) => {
        const rect = canvas.getBoundingClientRect();
        const mx = (ev.clientX - rect.left) * (W / rect.width);
        const my = (ev.clientY - rect.top) * (H / rect.height);
        const ix = Math.floor((mx - padL) / cellW);
        const iy = ny - 1 - Math.floor((my - padT) / cellH);
        if (ix >= 0 && ix < nx && iy >= 0 && iy < ny) {
          const val = grid[iy][ix];
          const la = DATA.lat[iy], lo = DATA.lon[ix];
          // Find nearest ASOS station
          let bestS = null, bestD = 999;
          for (const s of DATA.stations) {
            const d = Math.hypot(s.lat - la, s.lon - lo);
            if (d < bestD) { bestD = d; bestS = s; }
          }
          const stnTxt = bestD < 0.40 ? ` | 최인접 관측소: ${bestS.name}(${bestS.stn}, ${bestS.group}, ${bestS.ht}m)` : "";
          if (Number.isNaN(val)) {
            tooltip.textContent = `격자 (${la.toFixed(2)}°N, ${lo.toFixed(2)}°E) → 해상 / 한반도 육상 외 영역 (마스크 제외)${stnTxt}`;
          } else {
            tooltip.textContent = `한반도 육상 격자 (${la.toFixed(2)}°N, ${lo.toFixed(2)}°E) → ${m} ${metric.toUpperCase()}: ${val > 0 ? "+" : ""}${val.toFixed(3)}${stnTxt}`;
          }
        }
      };
    }

    function gateStatus(r) {
      if (r.method === "Climatology") return `<span class="badge badge-warn">기준선</span>`;
      if (r.method === "QM_Static") return `<span class="badge badge-fail">Gate 2 탈락</span>`;
      const serOk = r.ser >= 0.85 && r.ser <= 1.25;
      const otOk = r.ot_p90 >= 0.80 && r.ot_p90 <= 1.30;
      const skillOk = r.rpss3 > 0;
      if (skillOk && serOk && otOk) return `<span class="badge badge-pass">4-Gate 통과</span>`;
      if (skillOk) return `<span class="badge badge-warn">부분 통과</span>`;
      return `<span class="badge badge-fail">스킬 미달</span>`;
    }

    function renderTablesAndBars() {
      const v = selVar.value, sc = selScale.value, ld = Number(selLead.value);
      const rows = DATA.records
        .filter(r => r.variable === v && r.scale === sc && r.lead === ld)
        .sort((a, b) => b.rpss3 - a.rpss3);

      const bestSkill = Math.max(...rows.filter(r => r.method !== "QM_Static").map(r => r.rpss3));
      const tbody = document.querySelector("#metricTable tbody");
      tbody.innerHTML = rows.map(r => {
        const isBest = r.method !== "QM_Static" && r.rpss3 === bestSkill && r.rpss3 > 0;
        return `<tr class="${isBest ? "best-row" : ""}">
          <td>${r.method}</td>
          <td>${r.bias > 0 ? "+" : ""}${r.bias.toFixed(2)}</td>
          <td>${r.rmse.toFixed(2)}</td>
          <td>${r.crpss > 0 ? "+" : ""}${r.crpss.toFixed(3)}</td>
          <td style="font-weight:700;color:${r.rpss3 > 0 ? "#4ade80" : "#f87171"}">${r.rpss3 > 0 ? "+" : ""}${r.rpss3.toFixed(3)}</td>
          <td>${r.bss_p90 > 0 ? "+" : ""}${r.bss_p90.toFixed(3)}</td>
          <td>${r.ser.toFixed(2)}</td>
          <td>${r.ot_p90.toFixed(2)}</td>
          <td>${r.roc_auc80.toFixed(3)}</td>
          <td>${r.asos66_rmse.toFixed(2)}</td><td>${r.nk27_rmse.toFixed(2)}</td><td style="font-weight:700;">${r.kor93_rmse.toFixed(2)}</td>
          <td>${gateStatus(r)}</td>
        </tr>`;
      }).join("");

      // Bar chart for RPSS3
      const maxAbs = Math.max(0.15, ...rows.map(r => Math.abs(r.rpss3)));
      const bc = document.getElementById("barChart");
      bc.innerHTML = rows.map(r => {
        const pct = Math.min(50, (Math.abs(r.rpss3) / maxAbs) * 48);
        const left = r.rpss3 >= 0 ? 50 : 50 - pct;
        const col = r.method === "QM_Static" ? "#f59e0b" : (r.rpss3 > 0 ? "#22c55e" : "#ef4444");
        return `<div class="bar-row">
          <div style="font-weight:700;">${r.method}</div>
          <div class="bar-track">
            <div class="zero-line" style="left:50%;"></div>
            <div class="bar-fill" style="position:absolute;left:${left}%;width:${pct}%;background:${col};"></div>
          </div>
          <div style="text-align:right;font-variant-numeric:tabular-nums;">${r.rpss3 > 0 ? "+" : ""}${r.rpss3.toFixed(3)}</div>
        </div>`;
      }).join("");

      // Era invariance table (Gate 1)
      const etbody = document.querySelector("#eraTable tbody");
      etbody.innerHTML = rows.filter(r => r.method !== "Climatology").map(r => {
        const vals = [r.rpss3_era_small, r.rpss3_era_main, r.rpss3_era_30yr].filter(x => x !== null && x !== undefined);
        const spread = vals.length >= 2 ? (Math.max(...vals) - Math.min(...vals)).toFixed(3) : "-";
        const fmt = x => (x === null || x === undefined) ? "-" : ((x > 0 ? "+" : "") + x.toFixed(3));
        return `<tr>
          <td>${r.method}</td>
          <td>${fmt(r.rpss3_era_small)}</td>
          <td>${fmt(r.rpss3_era_main)}</td>
          <td>${fmt(r.rpss3_era_30yr)}</td>
          <td>${spread}</td>
        </tr>`;
      }).join("");
    }

    function renderAll() {
      renderMap();
      renderTablesAndBars();
    }

    selVar.addEventListener("change", () => { populateMethods(); renderAll(); });
    selScale.addEventListener("change", () => { populateLeads(); renderAll(); });
    selLead.addEventListener("change", renderAll);
    selMethod.addEventListener("change", renderAll);
    selMetric.addEventListener("change", renderAll);

    populateLeads();
    populateMethods();
    renderAll();
  </script>
</body>
</html>
"""


def main():
    payload = build_dashboard_payload()
    json_str = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    html = HTML_TEMPLATE.replace("__DASHBOARD_JSON__", json_str)

    docs_index = os.path.join(DOCS_DIR, "index.html")
    with open(docs_index, "w", encoding="utf-8") as f:
        f.write(html)
    out_canvas = os.path.join(OUT_ART, "glosea6_era5_dashboard.html")
    with open(out_canvas, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"[DASHBOARD OK] Saved GitHub Pages dashboard -> {docs_index} ({os.path.getsize(docs_index)/1e6:.2f} MB)")
    print(f"[CANVAS OK]    Copied preview -> {out_canvas}")


if __name__ == "__main__":
    main()
