import os
import re

import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# --- 1. Load & clean ---
ticker = "NVDA"
df = pd.read_csv(f"data/analyzed/{ticker}.csv")
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)
df["llm_sentiment"] = df["llm_sentiment"].replace({"bearish, bullish": "mixed"})

# df_all: every row in the analyzed CSV, including non-trading days
# (close is NaN on weekends/holidays — those get sentiment bars but no candlestick)
df_all = df.copy()

# df: trading days only (real OHLCV observed) — candlestick, returns, correlations
df = df[df["close"].notna()].copy().reset_index(drop=True)
df["return"] = df["close"].pct_change()
df["next_return"] = df["return"].shift(-1)


def wrap_text(text, width=80):
    if pd.isna(text):
        return ""
    words = str(text).split()
    lines, current, length = [], [], 0
    for word in words:
        if length + len(word) + 1 > width and current:
            lines.append(" ".join(current))
            current, length = [word], len(word)
        else:
            current.append(word)
            length += len(word) + 1
    if current:
        lines.append(" ".join(current))
    return "<br>".join(lines)


df["llm_summary_wrapped"] = df["llm_summary"].apply(wrap_text)
df_all["llm_summary_wrapped"] = df_all["llm_summary"].apply(wrap_text)

sent_map = {"bullish": 1, "mixed": 0, "neutral": 0, "bearish": -1}
df["sent_num"] = df["llm_sentiment"].map(sent_map)
df_all["sent_num"] = df_all["llm_sentiment"].map(sent_map)

df["roll_corr"] = [
    df["message_volume"].iloc[max(0, i - 59): i + 1]
    .corr(df["return"].iloc[max(0, i - 59): i + 1])
    if i >= 10 else np.nan
    for i in range(len(df))
]

# --- Polymarket columns (support both pm_up_NNNN and pm_up1 formats) ---
pm_up_cols = sorted(c for c in df.columns if re.match(r'^pm_up_\d', c))   # new: pm_up_4600
pm_dn_cols = sorted(c for c in df.columns if re.match(r'^pm_dn_\d', c))
if not pm_up_cols:
    pm_up_cols = sorted(c for c in df.columns if re.match(r'^pm_up\d', c))  # old: pm_up1
    pm_dn_cols = sorted(c for c in df.columns if re.match(r'^pm_dn\d', c))

has_pm = bool(pm_up_cols)
if has_pm:
    if "pm_upside_mean" in df.columns:
        # Use pre-computed aggregate signals stored by --add-polymarket
        df["pm_mean_up"]     = df["pm_upside_mean"]
        df["pm_mean_dn"]     = df["pm_downside_mean"]
        df_all["pm_mean_up"] = df_all["pm_upside_mean"]
        df_all["pm_mean_dn"] = df_all["pm_downside_mean"]
        # pm_divergence and net_ip_signal are already columns in df
    else:
        # Fallback for CSVs that predate --add-polymarket derived columns
        df["pm_mean_up"]     = df[pm_up_cols].mean(axis=1)
        df["pm_mean_dn"]     = df[pm_dn_cols].mean(axis=1) if pm_dn_cols else np.nan
        df_all["pm_mean_up"] = df_all[pm_up_cols].mean(axis=1)
        df_all["pm_mean_dn"] = df_all[pm_dn_cols].mean(axis=1) if pm_dn_cols else np.nan
        df["pm_divergence"]  = df["pm_mean_up"] - df["pm_mean_dn"]
        df["net_ip_signal"]  = (
            df[pm_up_cols].diff().mean(axis=1) - df[pm_dn_cols].diff().mean(axis=1)
        )

# --- Polymarket hourly data (higher resolution for PM panel) ---
_pm_raw_path = f"data/polymarket/{ticker}.csv"
df_pm_hourly = pd.DataFrame()
if has_pm and os.path.exists(_pm_raw_path):
    _pm_raw = pd.read_csv(_pm_raw_path, parse_dates=["timestamp"])
    _pm_raw["timestamp"] = pd.to_datetime(_pm_raw["timestamp"], utc=True).dt.tz_localize(None)

    def _pm_direction(q):
        return "dn" if ("dip" in str(q).lower() or "(low)" in str(q).lower()) else "up"

    _pm_raw["direction"] = _pm_raw["question"].apply(_pm_direction)
    _pm_hourly = (
        _pm_raw.groupby(["timestamp", "direction"])["price"]
        .mean()
        .unstack("direction")
        .rename(columns={"up": "pm_mean_up", "dn": "pm_mean_dn"})
        .reset_index()
        .rename(columns={"timestamp": "date"})
    )
    df_pm_hourly = _pm_hourly.sort_values("date").reset_index(drop=True)

# --- Polymarket volume data ---
_volume_path = f"data/polymarket_volume/{ticker}.csv"
has_volume = os.path.exists(_volume_path)
if has_volume:
    df_volume = pd.read_csv(_volume_path, parse_dates=["date"])
    df_volume = df_volume.sort_values("date").reset_index(drop=True)
else:
    df_volume = pd.DataFrame()

SENT_COLORS = {
    "bullish": "rgba(40,160,70,0.55)",
    "bearish": "rgba(200,50,50,0.55)",
    "mixed": "rgba(180,130,30,0.55)",
    "neutral": "rgba(120,120,120,0.45)",
}

SENT_SOLID = {
    "bullish": "rgba(40,160,70,0.85)",
    "bearish": "rgba(200,50,50,0.85)",
    "mixed": "rgba(180,130,30,0.85)",
    "neutral": "rgba(120,120,120,0.75)",
}


def create_unified_dashboard(df, df_all, df_volume, has_volume):
    show_volume_panel = has_pm and has_volume

    # Equal 50/50 split between PM and whale panels, with spacing between.
    VSPACING  = 0.06
    RH_MAIN   = 0.50
    RH_VOL  = 0.50
    avail     = 1.0 - VSPACING
    VOL_DOM = [0,                           RH_VOL * avail]         # [0,    0.47]
    MAIN_DOM  = [RH_VOL * avail + VSPACING, 1.0]                      # [0.53, 1.0]

    if show_volume_panel:
        fig = make_subplots(
            rows=2, cols=1,
            specs=[[{"secondary_y": True}], [{"secondary_y": True}]],
            shared_xaxes=True,
            row_heights=[RH_MAIN, RH_VOL],
            vertical_spacing=VSPACING,
        )
    else:
        fig = make_subplots(specs=[[{"secondary_y": True}]])

    trace_counts = []

    # VIEW 1: Candlestick + Sentiment background + Message Volume
    _y_lo = df["low"].min() * 0.97
    _y_hi = df["high"].max() * 1.03
    fig.add_trace(go.Bar(
        x=df_all["date"],
        y=[_y_hi - _y_lo] * len(df_all),
        base=_y_lo,
        marker_color=[SENT_COLORS.get(s, "rgba(120,120,120,0.2)") for s in df_all["llm_sentiment"]],
        name="Sentiment", text=df_all["llm_sentiment"], showlegend=False,
        customdata=df_all["llm_summary_wrapped"],
        hovertemplate="%{x|%Y-%m-%d}: %{customdata}<extra></extra>"
    ), secondary_y=False)

    fig.add_trace(go.Candlestick(
        x=df["date"],
        open=df["open"], high=df["high"], low=df["low"], close=df["close"],
        name="Price",
        increasing_line_color="#2ca05a", decreasing_line_color="#d63030",
    ), secondary_y=False)

    fig.add_trace(go.Scatter(
        x=df["date"], y=df["close"], name="Close",
        line=dict(color="black", width=1.2)
    ), secondary_y=False)

    fig.add_trace(go.Scatter(
        x=df_all["date"], y=df_all["message_volume"], name="Message volume",
        line=dict(color="#3266ad", width=1.5, dash="dash")
    ), secondary_y=True)
    trace_counts.append(4)

    # VIEW 2: Lag Correlation
    def compute_lag_corr(df, max_lag=7):
        rows = []
        for lag in range(-max_lag, max_lag + 1):
            rows.append({
                "lag": f"{lag:+d}",
                "vol": df["message_volume"].shift(lag).corr(df["return"]),
                "llm": df["sent_num"].shift(lag).corr(df["return"]),
                "is_zero": lag == 0
            })
        return pd.DataFrame(rows)

    lc = compute_lag_corr(df)
    fig.add_trace(go.Bar(
        x=lc["lag"], y=lc["vol"], name="Message volume × return",
        marker_color=["rgba(192,138,42,0.85)" if z else "rgba(192,138,42,0.3)" for z in lc["is_zero"]]
    ), secondary_y=False)

    fig.add_trace(go.Bar(
        x=lc["lag"], y=lc["llm"], name="LLM sentiment × return",
        marker_color=["rgba(50,102,173,0.85)" if z else "rgba(50,102,173,0.3)" for z in lc["is_zero"]]
    ), secondary_y=False)
    trace_counts.append(2)

    # VIEW 3: Next-day return distribution by LLM sentiment
    plot_df = df[df["next_return"].notna()].copy()
    for sentiment in ["bullish", "mixed", "neutral", "bearish"]:
        sub = plot_df[plot_df["llm_sentiment"] == sentiment]
        fig.add_trace(go.Box(
            y=sub["next_return"] * 100,
            name=sentiment.capitalize(),
            marker_color=SENT_SOLID[sentiment],
            boxpoints="outliers",
            line_width=1.5,
        ), secondary_y=False)
    trace_counts.append(4)

    # VIEW 4: Rolling Correlation
    fig.add_trace(go.Scatter(
        x=df["date"], y=df["close"], name="Close ($)",
        line=dict(color="#C08A2A", width=1.5)
    ), secondary_y=False)
    fig.add_trace(
        go.Scatter(x=df["date"], y=df["roll_corr"], name="60d Rolling Corr",
                   line=dict(color="#9966cc", width=2)),
        secondary_y=True)
    trace_counts.append(2)

    # VIEW 5: Polymarket (row 1) + Volume panel (row 2)
    if has_pm:
        fig.add_trace(go.Scatter(
            x=df["date"], y=df["close"],
            name="Close",
            line=dict(color="black", width=1.5),
        ), secondary_y=False)

        # Use hourly resolution if available, fall back to daily
        _pm_src = df_pm_hourly if not df_pm_hourly.empty else df_all
        _pm_hover_fmt = "%{x|%Y-%m-%d %H:%M}" if not df_pm_hourly.empty else "%{x|%Y-%m-%d}"

        fig.add_trace(go.Scatter(
            x=_pm_src["date"], y=_pm_src["pm_mean_up"],
            name="PM Upside (mean)",
            fill="tozeroy",
            line=dict(color="rgba(40,160,70,1)", width=1.0),
            fillcolor="rgba(40,160,70,0.20)",
            hovertemplate=_pm_hover_fmt + "  Upside: %{y:.3f}<extra></extra>",
        ), secondary_y=True)

        fig.add_trace(go.Scatter(
            x=_pm_src["date"], y=-_pm_src["pm_mean_dn"],
            name="PM Downside (mean)",
            fill="tozeroy",
            line=dict(color="rgba(200,50,50,1)", width=1.0),
            fillcolor="rgba(200,50,50,0.20)",
            customdata=_pm_src["pm_mean_dn"],
            hovertemplate=_pm_hover_fmt + "  Downside: %{customdata:.3f}<extra></extra>",
        ), secondary_y=True)

        # UP-DOWN divergence — positive = net bullish bias, negative = net bearish bias
        fig.add_trace(go.Scatter(
            x=df["date"], y=df["pm_divergence"],
            name="PM Divergence (UP−DN)",
            line=dict(color="rgba(130,60,180,0.9)", width=2.0, dash="dash"),
            hovertemplate="%{x|%Y-%m-%d}  Divergence: %{y:.3f}<extra></extra>",
        ), secondary_y=True)

        # IP delta — day-over-day momentum in net directional probability
        fig.add_trace(go.Bar(
            x=df["date"], y=df["net_ip_signal"],
            name="Net IP Signal (Δ)",
            marker_color=[
                "rgba(130,60,180,0.55)" if v >= 0 else "rgba(180,60,130,0.55)"
                for v in df["net_ip_signal"].fillna(0)
            ],
            hovertemplate="%{x|%Y-%m-%d}  Net IP Δ: %{y:.4f}<extra></extra>",
        ), secondary_y=True)

        pm_trace_count = 5

        # Volume panel (row 2) — only added when both PM and volume data exist
        vol_trace_count = 0
        if show_volume_panel:
            dw = df_all[["date"]].merge(df_volume, on="date", how="left")

            fig.add_trace(go.Bar(
                x=dw["date"], y=dw["net_flow_up"],
                name="Net Flow UP",
                marker_color="rgba(40,160,70,0.65)",
                hovertemplate="%{x|%Y-%m-%d}  Net flow UP: $%{y:,.0f}<extra></extra>",
            ), row=2, col=1, secondary_y=False)

            fig.add_trace(go.Bar(
                x=dw["date"], y=-dw["net_flow_dn"],
                name="Net Flow DN",
                marker_color="rgba(200,50,50,0.65)",
                customdata=dw["net_flow_dn"],
                hovertemplate="%{x|%Y-%m-%d}  Net flow DN: $%{customdata:,.0f}<extra></extra>",
            ), row=2, col=1, secondary_y=False)

            fig.add_trace(go.Scatter(
                x=dw["date"], y=dw["trade_count_up"],
                name="Trade Count UP",
                line=dict(color="rgba(40,160,70,1)", width=1.5, dash="dot"),
                hovertemplate="%{x|%Y-%m-%d}  Trades UP: %{y}<extra></extra>",
            ), row=2, col=1, secondary_y=True)

            fig.add_trace(go.Scatter(
                x=dw["date"], y=dw["trade_count_dn"],
                name="Trade Count DN",
                line=dict(color="rgba(200,50,50,1)", width=1.5, dash="dot"),
                hovertemplate="%{x|%Y-%m-%d}  Trades DN: %{y}<extra></extra>",
            ), row=2, col=1, secondary_y=True)

            vol_trace_count = 4

            fig.update_layout(
                yaxis3=dict(title="Net Flow (USDC)", autorange=True),
                yaxis4=dict(title="Trade Count", autorange=True),
            )

        trace_counts.append(pm_trace_count + vol_trace_count)

    # --- Visibility & button config ---
    total_traces = sum(trace_counts)

    # (label, x_title, y_title, y2_title, is_date_view, y2_autorange, y2_range, xaxis_type)
    btn_cfg = [
        ("Price & Sentiment",  "Date",       "Price ($)",           "Message Volume",   True,  True,  None,    "date"),
        ("Lag Correlation",    "Lag (days)", "Correlation",         "",                 False, True,  None,    "category"),
        ("Return by Sentiment","Sentiment",  "Next-Day Return (%)","",                 False, True,  None,    "category"),
        ("Rolling Correlation","Date",       "Close Price ($)",     "60d Rolling Corr", True,  True,  None,    "date"),
    ]
    if has_pm:
        btn_cfg.append(
            ("Polymarket", "Date", "Price ($)", "Implied Probability", False, False, [-1, 1], "date")
        )

    buttons = []
    curr_idx = 0
    for i, (label, x_ttl, y_ttl, y2_ttl, is_date, y2_auto, y2_rng, x_type) in enumerate(btn_cfg):
        count = trace_counts[i]
        vis = [False] * total_traces
        for j in range(curr_idx, curr_idx + count):
            vis[j] = True

        relayout = {
            "title":              f"{ticker} — {label}",
            "xaxis.title.text":   x_ttl,
            "xaxis.type":         x_type,
            "yaxis.title.text":   y_ttl,
            "yaxis2.title.text":  y2_ttl,
            "yaxis2.autorange":   y2_auto,
            "xaxis.rangeslider.visible": is_date,
        }
        if y2_rng is not None:
            relayout["yaxis2.range"] = y2_rng
            relayout["yaxis2.autorange"] = False

        # When volume panel exists, expand/collapse it depending on the view
        if show_volume_panel:
            is_pm_view = label == "Polymarket"
            if is_pm_view:
                relayout.update({
                    "yaxis.domain":    MAIN_DOM,
                    "yaxis2.domain":   MAIN_DOM,
                    "yaxis3.domain":   VOL_DOM,
                    "yaxis3.visible":  True,
                    "yaxis3.autorange": True,
                    "yaxis4.domain":   VOL_DOM,
                    "yaxis4.visible":  True,
                    "yaxis4.autorange": True,
                })
            else:
                relayout.update({
                    "yaxis.domain":   [0, 1],
                    "yaxis2.domain":  [0, 1],
                    "yaxis3.domain":  [0, 0.001],
                    "yaxis3.visible": False,
                    "yaxis4.domain":  [0, 0.001],
                    "yaxis4.visible": False,
                })

        buttons.append(dict(label=label, method="update", args=[{"visible": vis}, relayout]))
        curr_idx += count

    for i in range(total_traces):
        fig.data[i].visible = (i < trace_counts[0])

    # Collapse volume panel on initial load (Price & Sentiment is the first view)
    initial_layout = dict(
        updatemenus=[dict(
            type="buttons",
            direction="right",
            active=0,
            x=0.5, y=1.15,
            xanchor="center",
            buttons=buttons,
        )],
        plot_bgcolor="white",
        height=900,
        hoverlabel=dict(align="left", font_size=12, namelength=-1),
        title=f"{ticker} — Price & Sentiment",
        xaxis_title="Date",
        yaxis_title="Price ($)",
        yaxis2_title="Message Volume",
    )
    if show_volume_panel:
        initial_layout.update({
            "yaxis":  dict(domain=[0, 1]),
            "yaxis2": dict(domain=[0, 1]),
            "yaxis3": dict(domain=[0, 0.001], visible=False),
            "yaxis4": dict(domain=[0, 0.001], visible=False),
        })

    fig.update_layout(**initial_layout)
    fig.update_xaxes(showgrid=True, gridcolor="#eee")
    fig.update_yaxes(showgrid=True, gridcolor="#eee", zeroline=True,
                     zerolinecolor="#aaa", zerolinewidth=1)

    return fig


if __name__ == "__main__":
    dashboard = create_unified_dashboard(df, df_all, df_volume, has_volume)

    dashboard.show()
