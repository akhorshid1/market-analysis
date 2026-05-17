#!/usr/bin/env python3
"""
TradingView Lightweight Charts + Chart.js dashboard.
Five views matching sentiment_plots.py:
  1. Price & Sentiment  — LWC candlestick + sentiment bg + vol
  2. Lag Correlation    — Chart.js grouped bar
  3. Return by Sentiment — custom canvas box plot
  4. Rolling Correlation — LWC dual-axis
  5. Polymarket          — LWC baseline (if pm_* columns exist)
"""
import json
import os
import re
import tempfile
import urllib.request
import webbrowser

import numpy as np
import pandas as pd

_CDN = {
    "lwc":    "https://unpkg.com/lightweight-charts@4.1.3/dist/lightweight-charts.standalone.production.js",
    "chartjs": "https://cdn.jsdelivr.net/npm/chart.js@4.4.4/dist/chart.umd.min.js",
}

def _fetch_js(url: str) -> str:
    with urllib.request.urlopen(url, timeout=30) as r:
        return r.read().decode("utf-8")

# ── Config ────────────────────────────────────────────────────────────────────
ticker = "BNO"

# ── Load (mirrors sentiment_plots.py exactly) ─────────────────────────────────
df = pd.read_csv(f"data/analyzed/{ticker}.csv")
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)
df["llm_sentiment"] = df["llm_sentiment"].replace({"bearish, bullish": "mixed"})

df_all = df.copy()
df = df[df["close"].notna()].copy().reset_index(drop=True)
df["return"] = df["close"].pct_change()
df["next_return"] = df["return"].shift(-1)

sent_map = {"bullish": 1, "mixed": 0, "neutral": 0, "bearish": -1}
df["sent_num"] = df["llm_sentiment"].map(sent_map)
df_all["sent_num"] = df_all["llm_sentiment"].map(sent_map)


pm_up_cols = sorted(c for c in df_all.columns if re.match(r"^pm_up_\d", c))
pm_dn_cols = sorted(c for c in df_all.columns if re.match(r"^pm_dn_\d", c))
if not pm_up_cols:
    pm_up_cols = sorted(c for c in df_all.columns if re.match(r"^pm_up\d", c))
    pm_dn_cols = sorted(c for c in df_all.columns if re.match(r"^pm_dn\d", c))
has_pm = bool(pm_up_cols)

# ── Helpers ───────────────────────────────────────────────────────────────────
def fmt(d): return str(d)[:10]
def safe(v): return None if isinstance(v, float) and (np.isnan(v) or np.isinf(v)) else v

SENT_BG = {
    "bullish": "rgba(63,185,80,0.18)",
    "bearish": "rgba(248,81,73,0.18)",
    "mixed":   "rgba(210,153,34,0.15)",
    "neutral": "rgba(139,148,158,0.12)",
}
SENT_SOLID = {
    "bullish": "#3fb950",
    "bearish": "#f85149",
    "mixed":   "#d29922",
    "neutral": "#8b949e",
}

# ── Payload ───────────────────────────────────────────────────────────────────
# View 1
candles = [
    {"time": fmt(r.date), "open": safe(r.open), "high": safe(r.high),
     "low": safe(r.low), "close": safe(r.close)}
    for r in df.itertuples() if pd.notna(r.open)
]

sent_bg, sent_strip, summaries = [], [], {}
for r in df_all.itertuples():
    raw = getattr(r, "llm_sentiment", None)
    s = raw.strip() if isinstance(raw, str) else ""
    t = fmt(r.date)
    sent_bg.append({"time": t, "value": 1e9,
                    "color": SENT_BG.get(s, "rgba(139,148,158,0.1)")})
    if s:
        sent_strip.append({"time": t, "value": 1,
                           "color": SENT_SOLID.get(s, "#8b949e")})
    sm = getattr(r, "llm_summary", None)
    if sm and (not isinstance(sm, float) or not np.isnan(sm)):
        summaries[t] = {"s": s, "txt": str(sm)}

vol_data = [
    {"time": fmt(r.date), "value": int(r.message_volume)}
    for r in df_all.itertuples()
    if pd.notna(getattr(r, "message_volume", None)) and getattr(r, "message_volume", 0) > 0
]

# View 2 — lag correlation
lag_corr = []
for lag in range(-7, 8):
    lag_corr.append({
        "lag":  f"{lag:+d}",
        "vol":  safe(df["message_volume"].shift(lag).corr(df["return"])),
        "llm":  safe(df["sent_num"].shift(lag).corr(df["return"])),
        "zero": lag == 0,
    })

# View 3 — return by sentiment (raw values; JS computes box stats)
plot_df = df[df["next_return"].notna()]
ret_by_sent = {
    s: [safe(v) for v in (plot_df[plot_df["llm_sentiment"] == s]["next_return"] * 100).tolist()]
    for s in ["bullish", "mixed", "neutral", "bearish"]
}

# View 4 — Polymarket (price line also used for PM overlay)
price_line = [
    {"time": fmt(r.date), "value": safe(r.close)}
    for r in df.itertuples() if pd.notna(r.close)
]

# View 5 — Polymarket
pm_up, pm_dn = [], []
if has_pm:
    up_m = df_all[pm_up_cols].mean(axis=1)
    dn_m = df_all[pm_dn_cols].mean(axis=1) if pm_dn_cols else pd.Series(float("nan"), index=df_all.index)
    for i, r in enumerate(df_all.itertuples()):
        t = fmt(r.date)
        u, d = safe(float(up_m.iloc[i])), safe(float(dn_m.iloc[i]))
        if u is not None: pm_up.append({"time": t, "value": round(u, 4)})
        if d is not None: pm_dn.append({"time": t, "value": round(-d, 4)})

# Volume data (only shown when PM view is active)
_volume_path = f"data/polymarket_volume/{ticker}.csv"
has_volume = has_pm and os.path.exists(_volume_path)
vol_up, vol_dn = [], []
if has_volume:
    dw = pd.read_csv(_volume_path, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    dw_merged = df_all[["date"]].merge(dw, on="date", how="left").fillna(0)
    for r in dw_merged.itertuples():
        t = fmt(r.date)
        u = safe(float(r.net_flow_up))
        d = safe(float(r.net_flow_dn))
        if u is not None: vol_up.append({"time": t, "value": round(u, 2)})
        if d is not None: vol_dn.append({"time": t, "value": round(-d, 2)})

PAYLOAD = json.dumps({
    "ticker": ticker,
    "candles": candles, "sent_bg": sent_bg, "sent_strip": sent_strip,
    "vol": vol_data, "summaries": summaries,
    "lag_corr": lag_corr,
    "ret_by_sent": ret_by_sent,
    "price_line": price_line,
    "has_pm": has_pm, "pm_up": pm_up, "pm_dn": pm_dn,
    "has_volume": has_volume, "vol_up": vol_up, "vol_dn": vol_dn,
})

# ── HTML ──────────────────────────────────────────────────────────────────────
PM_TAB  = '<button class="tab" onclick="show(\'pm\',this)">Polymarket</button>' if has_pm else ""
_pm_whale_row = """
    <div class="lbl">Net Flow (USDC)</div>
    <div id="ch-vol" class="lvchart" style="flex:1"></div>""" if has_volume else ""
PM_VIEW = f"""
  <div class="view" id="view-pm">
    <div id="ch-pm-overlay" class="lvchart" style="flex:1"></div>{_pm_whale_row}
  </div>""" if has_pm else ""

PM_JS = """
  const cpm = mkLV('ch-pm-overlay');

  // Price on right axis
  cpm.addLineSeries({
    color:'#58a6ff', lineWidth:1.5, priceScaleId:'right',
    lastValueVisible:false, priceLineVisible:false, title:'Price ($)',
  }).setData(D.price_line);

  // Implied probability on left axis (-1 to 1)
  cpm.applyOptions({ leftPriceScale:{ visible:true, borderColor:'#21262d' } });
  cpm.priceScale('left').applyOptions({ scaleMargins:{ top:0.05, bottom:0.05 } });

  if (D.pm_up.length)
    cpm.addBaselineSeries({
      priceScaleId:'left',
      baseValue:{type:'price',price:0},
      topLineColor:'rgba(63,185,80,0.9)', topFillColor1:'rgba(63,185,80,0.3)',
      topFillColor2:'rgba(63,185,80,0.04)',
      bottomLineColor:'transparent', bottomFillColor1:'transparent', bottomFillColor2:'transparent',
      lastValueVisible:false, priceLineVisible:false, title:'PM Up',
    }).setData(D.pm_up);

  if (D.pm_dn.length)
    cpm.addBaselineSeries({
      priceScaleId:'left',
      baseValue:{type:'price',price:0},
      topLineColor:'transparent', topFillColor1:'transparent', topFillColor2:'transparent',
      bottomLineColor:'rgba(248,81,73,0.9)', bottomFillColor1:'rgba(248,81,73,0.04)',
      bottomFillColor2:'rgba(248,81,73,0.3)',
      lastValueVisible:false, priceLineVisible:false, title:'PM Down',
    }).setData(D.pm_dn);

  cpm.timeScale().fitContent();

  if (D.has_volume) {
    const cVol = mkLV('ch-vol');

    if (D.vol_up.length)
      cVol.addHistogramSeries({
        color: 'rgba(63,185,80,0.7)',
        lastValueVisible: false, priceLineVisible: false, title: 'Net Flow UP',
      }).setData(D.vol_up);

    if (D.vol_dn.length)
      cVol.addHistogramSeries({
        color: 'rgba(248,81,73,0.7)',
        lastValueVisible: false, priceLineVisible: false, title: 'Net Flow DN',
      }).setData(D.vol_dn);

    syncLV([cpm, cVol]);
    cVol.timeScale().fitContent();
  }
""" if has_pm else "/* no polymarket data */"

HTML = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>__TICKER__ — Dashboard</title>
<script>__LWC_JS__</script>
<script>__CHARTJS_JS__</script>
<style>
* { box-sizing: border-box; margin: 0; padding: 0; }
body {
  background: #0d1117; color: #e6edf3;
  font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
  display: flex; flex-direction: column; height: 100vh; overflow: hidden;
}
#hdr {
  padding: 11px 20px; border-bottom: 1px solid #21262d;
  display: flex; align-items: center; gap: 12px; flex-shrink: 0;
}
#sym { font-size: 19px; font-weight: 700; letter-spacing: .05em; color: #f0f6fc; margin-right: 4px; }
.tab {
  background: none; border: 1px solid #30363d; color: #8b949e;
  padding: 4px 13px; border-radius: 6px; cursor: pointer; font-size: 12px; transition: all .15s;
}
.tab:hover { border-color: #58a6ff; color: #58a6ff; }
.tab.on    { background: #1f6feb22; border-color: #58a6ff; color: #58a6ff; }
#wrap { flex: 1; padding: 10px 20px; display: flex; flex-direction: column; overflow: hidden; }
.view { display: none; flex-direction: column; height: 100%; gap: 0; }
.view.on { display: flex; }
.lbl {
  font-size: 10px; color: #484f58; text-transform: uppercase;
  letter-spacing: .08em; padding: 3px 1px; flex-shrink: 0;
}
.lvchart { min-height: 0; overflow: hidden; }
.cjswrap { flex: 1; position: relative; min-height: 0; }
/* tooltip */
#tip {
  position: fixed; top: 52px; right: 18px; width: 272px;
  background: #161b22; border: 1px solid #30363d; border-radius: 8px;
  padding: 10px 13px; font-size: 12px; line-height: 1.55;
  display: none; z-index: 99; box-shadow: 0 8px 24px rgba(0,0,0,.6); pointer-events: none;
}
#tip-d { font-size: 10px; color: #484f58; margin-bottom: 3px; }
#tip-s { font-weight: 600; font-size: 13px; margin-bottom: 5px; }
#tip-t { color: #c9d1d9; }
.sb{color:#3fb950} .sr{color:#f85149} .sm{color:#d29922} .sn{color:#8b949e}
</style>
</head>
<body>
<div id="hdr">
  <span id="sym">__TICKER__</span>
  <button class="tab on"  onclick="show('price',this)">Price &amp; Sentiment</button>
  <button class="tab"     onclick="show('lag',this)">Lag Correlation</button>
  <button class="tab"     onclick="show('box',this)">Return by Sentiment</button>
  __PM_TAB__
</div>
<div id="tip">
  <div id="tip-d"></div><div id="tip-s"></div><div id="tip-t"></div>
</div>
<div id="wrap">

  <!-- VIEW 1: Price & Sentiment -->
  <div class="view on" id="view-price">
    <div id="ch-price" class="lvchart" style="flex:1"></div>
    <div class="lbl">Message Volume</div>
    <div id="ch-vol"   class="lvchart" style="height:72px;flex-shrink:0"></div>
  </div>

  <!-- VIEW 2: Lag Correlation -->
  <div class="view" id="view-lag">
    <div class="cjswrap"><canvas id="cv-lag"></canvas></div>
  </div>

  <!-- VIEW 3: Return by Sentiment -->
  <div class="view" id="view-box">
    <canvas id="cv-box" style="flex:1;width:100%"></canvas>
  </div>

  <!-- VIEW 4: Polymarket -->
  __PM_VIEW__

</div>
<script>
const D = __DATA__;

// ── shared LWC options ────────────────────────────────────────────────────────
const LV_BASE = {
  layout:    { background: { color: '#0d1117' }, textColor: '#8b949e' },
  grid:      { vertLines: { color: '#161b22' }, horzLines: { color: '#161b22' } },
  crosshair: { mode: LightweightCharts.CrosshairMode.Normal },
  rightPriceScale: { borderColor: '#21262d' },
  timeScale: { borderColor: '#21262d', timeVisible: false },
};

// h = explicit px height for fixed-size strips; omit for flex/auto-sized charts
function mkLV(id, h) {
  const el = document.getElementById(id);
  const opts = h ? { ...LV_BASE, height: h } : { ...LV_BASE, autoSize: true };
  return LightweightCharts.createChart(el, opts);
}

function syncLV(charts) {
  charts.forEach((c, i) =>
    c.timeScale().subscribeVisibleLogicalRangeChange(r => {
      if (!r) return;
      charts.forEach((o, j) => { if (i !== j) o.timeScale().setVisibleLogicalRange(r); });
    })
  );
}

const cjsCharts = {};
let _pmReady = false;
function initPM() {
  if (_pmReady) return;
  _pmReady = true;
  __PM_JS__
}

function show(name, btn) {
  document.querySelectorAll('.view').forEach(v => v.classList.remove('on'));
  document.querySelectorAll('.tab').forEach(b => b.classList.remove('on'));
  document.getElementById('view-' + name).classList.add('on');
  btn.classList.add('on');
  if (name === 'pm') initPM();
  if (cjsCharts[name]) cjsCharts[name].resize();
}

// ── VIEW 1: Price & Sentiment ─────────────────────────────────────────────────
const cPrice = mkLV('ch-price');

// Sentiment background: rendered first so it's behind candlestick.
// Uses a separate invisible price scale so its 1e9 values don't affect the candle axis.
const sentBgSeries = cPrice.addHistogramSeries({
  priceScaleId: 'sent_bg', lastValueVisible: false, priceLineVisible: false,
});
sentBgSeries.setData(D.sent_bg);
cPrice.priceScale('sent_bg').applyOptions({ scaleMargins: { top: 0, bottom: 0 }, visible: false });

cPrice.addCandlestickSeries({
  upColor: '#3fb950', downColor: '#f85149',
  borderUpColor: '#3fb950', borderDownColor: '#f85149',
  wickUpColor: '#3fb950', wickDownColor: '#f85149',
}).setData(D.candles);

const cVol = mkLV('ch-vol', 72);
cVol.addHistogramSeries({
  color: '#3266adaa', priceFormat: { type: 'volume' },
  lastValueVisible: false, priceLineVisible: false,
}).setData(D.vol);

syncLV([cPrice, cVol]);
cPrice.timeScale().fitContent();

// Tooltip
const tip = document.getElementById('tip');
const SC = { bullish: 'sb', bearish: 'sr', mixed: 'sm', neutral: 'sn' };
cPrice.subscribeCrosshairMove(p => {
  if (!p.time) { tip.style.display = 'none'; return; }
  const t = typeof p.time === 'string' ? p.time : new Date(p.time * 1000).toISOString().slice(0, 10);
  const info = D.summaries[t];
  if (!info) { tip.style.display = 'none'; return; }
  document.getElementById('tip-d').textContent = t;
  document.getElementById('tip-s').className = SC[info.s] || 'sn';
  document.getElementById('tip-s').textContent = (info.s || 'neutral').replace(/^\w/, c => c.toUpperCase());
  document.getElementById('tip-t').textContent = info.txt;
  tip.style.display = 'block';
});

// ── VIEW 2: Lag Correlation ───────────────────────────────────────────────────
Chart.defaults.color = '#8b949e';
const lagCtx = document.getElementById('cv-lag');
cjsCharts['lag'] = new Chart(lagCtx, {
  type: 'bar',
  data: {
    labels: D.lag_corr.map(r => r.lag),
    datasets: [
      {
        label: 'Message volume × return',
        data: D.lag_corr.map(r => r.vol),
        backgroundColor: D.lag_corr.map(r => r.zero ? 'rgba(192,138,42,0.85)' : 'rgba(192,138,42,0.3)'),
        borderWidth: 0,
      },
      {
        label: 'LLM sentiment × return',
        data: D.lag_corr.map(r => r.llm),
        backgroundColor: D.lag_corr.map(r => r.zero ? 'rgba(50,102,173,0.85)' : 'rgba(50,102,173,0.3)'),
        borderWidth: 0,
      },
    ],
  },
  options: {
    maintainAspectRatio: false,
    animation: false,
    plugins: {
      legend: { labels: { color: '#8b949e', boxWidth: 12, font: { size: 12 } } },
    },
    scales: {
      x: {
        ticks: { color: '#8b949e' },
        grid:  { color: '#21262d' },
        border:{ color: '#30363d' },
        title: { display: true, text: 'Lag (days)', color: '#6e7681' },
      },
      y: {
        ticks: { color: '#8b949e' },
        grid:  { color: '#21262d' },
        border:{ color: '#30363d' },
        title: { display: true, text: 'Pearson correlation', color: '#6e7681' },
      },
    },
  },
});

// ── VIEW 3: Return by Sentiment — custom canvas box plot ──────────────────────
(function () {
  const canvas = document.getElementById('cv-box');
  const CATS   = ['bullish', 'mixed', 'neutral', 'bearish'];
  const LABELS = ['Bullish', 'Mixed', 'Neutral', 'Bearish'];
  const COLORS = { bullish: '#3fb950', mixed: '#d29922', neutral: '#8b949e', bearish: '#f85149' };

  function quantile(sorted, p) {
    const idx = (sorted.length - 1) * p;
    const lo  = Math.floor(idx), hi = Math.ceil(idx);
    return sorted[lo] + (sorted[hi] - sorted[lo]) * (idx - lo);
  }

  function boxStats(arr) {
    if (!arr.length) return null;
    const sorted = [...arr].filter(v => v != null).sort((a, b) => a - b);
    if (!sorted.length) return null;
    const q1 = quantile(sorted, 0.25);
    const med = quantile(sorted, 0.50);
    const q3  = quantile(sorted, 0.75);
    const iqr = q3 - q1;
    const fence_lo = q1 - 1.5 * iqr, fence_hi = q3 + 1.5 * iqr;
    const wlo  = sorted.find(v => v >= fence_lo) ?? sorted[0];
    const whi  = [...sorted].reverse().find(v => v <= fence_hi) ?? sorted[sorted.length - 1];
    const outs = sorted.filter(v => v < fence_lo || v > fence_hi);
    return { q1, med, q3, wlo, whi, outs, n: sorted.length };
  }

  function draw() {
    const W = canvas.width  = canvas.parentElement.clientWidth;
    const H = canvas.height = canvas.parentElement.clientHeight;
    const ctx = canvas.getContext('2d');
    ctx.fillStyle = '#0d1117';
    ctx.fillRect(0, 0, W, H);

    const stats = CATS.map(c => ({ cat: c, stat: boxStats(D.ret_by_sent[c]) }));
    const allVals = stats.flatMap(({ stat }) =>
      stat ? [stat.wlo, stat.whi, ...stat.outs] : []
    );
    if (!allVals.length) return;

    const PAD = { top: 30, bottom: 50, left: 55, right: 20 };
    const plotW = W - PAD.left - PAD.right;
    const plotH = H - PAD.top  - PAD.bottom;

    const dMin = Math.min(...allVals) * 1.08;
    const dMax = Math.max(...allVals) * 1.08;
    const toY = v => PAD.top + plotH * (1 - (v - dMin) / (dMax - dMin));

    // Grid + zero line
    ctx.strokeStyle = '#21262d'; ctx.lineWidth = 1;
    const nTicks = 6;
    ctx.textAlign = 'right'; ctx.font = '11px system-ui'; ctx.fillStyle = '#6e7681';
    for (let i = 0; i <= nTicks; i++) {
      const v = dMin + (dMax - dMin) * i / nTicks;
      const y = toY(v);
      ctx.beginPath(); ctx.moveTo(PAD.left, y); ctx.lineTo(W - PAD.right, y); ctx.stroke();
      ctx.fillText(v.toFixed(1) + '%', PAD.left - 5, y + 4);
    }
    // Zero line
    if (dMin < 0 && dMax > 0) {
      const y0 = toY(0);
      ctx.strokeStyle = '#484f58'; ctx.lineWidth = 1.2;
      ctx.beginPath(); ctx.moveTo(PAD.left, y0); ctx.lineTo(W - PAD.right, y0); ctx.stroke();
    }

    // y-axis label
    ctx.save();
    ctx.translate(14, PAD.top + plotH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = 'center'; ctx.fillStyle = '#6e7681'; ctx.font = '11px system-ui';
    ctx.fillText('Next-Day Return (%)', 0, 0);
    ctx.restore();

    // Boxes
    const slotW = plotW / CATS.length;
    const boxW  = slotW * 0.38;

    CATS.forEach((cat, i) => {
      const { stat } = stats[i];
      const cx = PAD.left + slotW * i + slotW / 2;
      const col = COLORS[cat];

      // x-label
      ctx.textAlign = 'center'; ctx.font = '12px system-ui';
      ctx.fillStyle = col;
      ctx.fillText(LABELS[i], cx, H - PAD.bottom + 18);
      if (stat) ctx.fillStyle = '#484f58', ctx.font = '10px system-ui',
        ctx.fillText(`n=${stat.n}`, cx, H - PAD.bottom + 32);

      if (!stat) return;

      const yQ1  = toY(stat.q1);
      const yMed = toY(stat.med);
      const yQ3  = toY(stat.q3);
      const yWlo = toY(stat.wlo);
      const yWhi = toY(stat.whi);

      // Whisker lines
      ctx.strokeStyle = col; ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(cx, yWhi); ctx.lineTo(cx, yQ3);
      ctx.moveTo(cx, yQ1);  ctx.lineTo(cx, yWlo);
      // Whisker caps
      ctx.moveTo(cx - boxW * 0.3, yWhi); ctx.lineTo(cx + boxW * 0.3, yWhi);
      ctx.moveTo(cx - boxW * 0.3, yWlo); ctx.lineTo(cx + boxW * 0.3, yWlo);
      ctx.stroke();

      // IQR box fill
      ctx.fillStyle = col.replace(')', ', 0.25)').replace('rgb(', 'rgba(').replace('#', '');
      // simpler: just use rgba from hex
      ctx.fillStyle = col + '40';  // hex alpha 40 ≈ 25%
      ctx.fillRect(cx - boxW / 2, yQ3, boxW, yQ1 - yQ3);
      ctx.strokeStyle = col; ctx.lineWidth = 1.5;
      ctx.strokeRect(cx - boxW / 2, yQ3, boxW, yQ1 - yQ3);

      // Median line
      ctx.strokeStyle = col; ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.moveTo(cx - boxW / 2, yMed); ctx.lineTo(cx + boxW / 2, yMed);
      ctx.stroke();

      // Outliers
      ctx.fillStyle = col;
      stat.outs.forEach(v => {
        const y = toY(v);
        ctx.beginPath(); ctx.arc(cx, y, 2.5, 0, Math.PI * 2); ctx.fill();
      });
    });
  }

  // Draw now and on any resize
  requestAnimationFrame(draw);
  new ResizeObserver(draw).observe(canvas.parentElement);
  // Make show() trigger a redraw when this view becomes visible
  cjsCharts['box'] = { resize: draw };
})();


</script>
</body>
</html>"""

print("Fetching JS libraries...", end=" ", flush=True)
_lwc_js     = _fetch_js(_CDN["lwc"])
_chartjs_js = _fetch_js(_CDN["chartjs"])
print("done")

html = (
    HTML
    .replace("__TICKER__",   ticker)
    .replace("__DATA__",     PAYLOAD)
    .replace("__PM_TAB__",   PM_TAB)
    .replace("__PM_VIEW__",  PM_VIEW)
    .replace("__PM_JS__",    PM_JS)
    .replace("__LWC_JS__",   _lwc_js)
    .replace("__CHARTJS_JS__", _chartjs_js)
)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", "-o", default=None,
                        help="Save HTML to this path (still opens in browser)")
    parser.add_argument("--serve", "-s", action="store_true",
                        help="Serve over HTTP so other devices on the same WiFi can open it")
    parser.add_argument("--port", type=int, default=8765,
                        help="Port for --serve (default: 8765)")
    args = parser.parse_args()

    if args.serve:
        import http.server
        import pathlib
        import socket

        out = args.output or f"{ticker}_dashboard.html"
        pathlib.Path(out).write_text(html, encoding="utf-8")
        fname = pathlib.Path(out).name
        serve_dir = str(pathlib.Path(out).resolve().parent)

        # Find the local LAN IP so the user can type it on their phone
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect(("8.8.8.8", 80))
            local_ip = s.getsockname()[0]
        finally:
            s.close()

        url = f"http://{local_ip}:{args.port}/{fname}"
        print(f"Serving on {url}  (Ctrl-C to stop)")
        webbrowser.open(url)

        handler = http.server.SimpleHTTPRequestHandler
        httpd = http.server.HTTPServer(("", args.port), handler)
        httpd.allow_reuse_address = True
        import os; os.chdir(serve_dir)
        httpd.serve_forever()

    else:
        if args.output:
            import pathlib
            pathlib.Path(args.output).write_text(html, encoding="utf-8")
            path = str(pathlib.Path(args.output).resolve())
            print(f"Saved: {path}")
        else:
            tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".html", delete=False, encoding="utf-8")
            tmp.write(html)
            tmp.close()
            path = tmp.name

        webbrowser.open(f"file://{path}")
