import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# --- 1. Load & clean ---
ticker = "NVDA"
df = pd.read_csv(f"data/{ticker}_analyzed.csv")
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)
df["llm_sentiment"] = df["llm_sentiment"].replace({"bearish, bullish": "mixed"})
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

sent_map = {"bullish": 1, "mixed": 0, "neutral": 0, "bearish": -1}
df["sent_num"] = df["llm_sentiment"].map(sent_map)

df["roll_corr"] = [
    df["message_volume"].iloc[max(0, i - 59): i + 1]
    .corr(df["return"].iloc[max(0, i - 59): i + 1])
    if i >= 10 else np.nan
    for i in range(len(df))
]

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


# --- 2. Combined Plotting Function ---
def create_unified_dashboard(df):
    fig = make_subplots(specs=[[{"secondary_y": True}]])

    trace_counts = []

    # VIEW 1: Candlestick + Sentiment background + Message Volume
    # Traces: 0 (sentiment bars), 1 (candlestick), 2 (message volume)
    fig.add_trace(go.Bar(
        x=df["date"], y=[df["high"].max() * 1.05] * len(df),
        marker_color=[SENT_COLORS[s] for s in df["llm_sentiment"]],
        name="Sentiment", text=df["llm_sentiment"], showlegend=False,
        customdata=df["llm_summary_wrapped"],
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
        x=df["date"], y=df["message_volume"], name="Message volume",
        line=dict(color="#3266ad", width=1.5, dash="dash")
    ), secondary_y=True)
    trace_counts.append(4)

    # VIEW 2: Lag Correlation
    # Traces: 3 (message volume bars), 4 (LLM bars)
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

    # VIEW 3: Next-day return distribution by LLM sentiment (box plots)
    # Traces: 5, 6, 7, 8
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
    # Traces: 9 (price), 10 (rolling corr)
    fig.add_trace(go.Scatter(
        x=df["date"], y=df["close"], name="Close ($)",
        line=dict(color="#C08A2A", width=1.5)
    ), secondary_y=False)
    fig.add_trace(
        go.Scatter(x=df["date"], y=df["roll_corr"], name="60d Rolling Corr",
                   line=dict(color="#9966cc", width=2)),
        secondary_y=True)
    trace_counts.append(2)

    # --- Visibility Logic ---
    total_traces = sum(trace_counts)
    buttons = []
    labels = ["Price & Sentiment", "Lag Correlation", "Return by Sentiment", "Rolling Correlation"]
    x_titles = ["Date", "Lag (days)", "Sentiment", "Date"]
    y_titles = ["Price ($)", "Correlation", "Next-Day Return (%)", "Close Price ($)"]

    curr_idx = 0
    for i, count in enumerate(trace_counts):
        visibility = [False] * total_traces
        for j in range(curr_idx, curr_idx + count):
            visibility[j] = True
        buttons.append(dict(
            label=labels[i],
            method="update",
            args=[{"visible": visibility},
                  {"title": f"{ticker} Analysis: {labels[i]}",
                   "xaxis.title.text": x_titles[i],
                   "yaxis.title.text": y_titles[i]}]
        ))
        curr_idx += count

    # Initialize: show only first view
    for i in range(total_traces):
        fig.data[i].visible = (i < trace_counts[0])

    fig.update_layout(
        updatemenus=[dict(
            type="buttons",
            direction="right",
            active=0,
            x=0.5,
            y=1.15,
            xanchor="center",
            buttons=buttons
        )],
        plot_bgcolor="white",
        height=700,
        hoverlabel=dict(align="left", font_size=12, namelength=-1),
        title=f"{ticker} Analysis: Price & Sentiment",
        xaxis_title="Date",
        yaxis_title="Price ($)",
    )

    fig.update_xaxes(showgrid=True, gridcolor="#eee")
    fig.update_yaxes(showgrid=True, gridcolor="#eee")

    return fig


if __name__ == "__main__":
    dashboard = create_unified_dashboard(df)
    dashboard.show()
