"""
Fetches trade activity for Polymarket markets tied to a ticker.

Reads market metadata from data/polymarket/{TICKER}.csv (must already exist).
Saves daily aggregates to data/polymarket_volume/{TICKER}.csv with columns:

  date,
  buy_vol_up,  sell_vol_up,  net_flow_up,  trade_count_up,
  buy_vol_dn,  sell_vol_dn,  net_flow_dn,  trade_count_dn

Note: the Data API offset hard-cap is 10,000. Both active and closed/resolved
markets are queryable. BUY and SELL are queried separately to double coverage.

Endpoints used (all public, no auth required):
  GET data-api.polymarket.com/trades   — market-wide trade history
  GET gamma-api.polymarket.com/markets — resolves market slug → conditionId

Usage:
  python datafetcher_polymarket_volume.py --ticker GLD
  python datafetcher_polymarket_volume.py --ticker GLD --no-save
"""

import os
import re
import time
import argparse
import requests
import pandas as pd
from calendar import month_abbr

GAMMA_API  = "https://gamma-api.polymarket.com"
DATA_API   = "https://data-api.polymarket.com"
_MONTH_MAP = {m.lower(): i for i, m in enumerate(month_abbr) if m}

ZERO_ROW = {
    "buy_vol_up":     0.0,
    "sell_vol_up":    0.0,
    "net_flow_up":    0.0,
    "trade_count_up": 0,
    "buy_vol_dn":     0.0,
    "sell_vol_dn":    0.0,
    "net_flow_dn":    0.0,
    "trade_count_dn": 0,
}


def _event_month(event_slug: str) -> pd.Timestamp | None:
    """Parse year-month from slugs like 'what-price-will-xauusd-hit-in-may-2026'."""
    m = re.search(r"-in-([a-z]+)-(\d{4})$", str(event_slug).lower())
    if not m:
        return None
    month_num = _MONTH_MAP.get(m.group(1)[:3])
    if not month_num:
        return None
    return pd.Timestamp(year=int(m.group(2)), month=month_num, day=1)


def _direction(question: str) -> str:
    q = str(question).lower()
    return "dn" if ("dip" in q or "(low)" in q) else "up"


def get_condition_id(market_slug: str, retries: int = 3) -> str | None:
    """Resolve a market slug to its CLOB conditionId via Gamma API."""
    for attempt in range(retries):
        try:
            resp = requests.get(
                f"{GAMMA_API}/markets",
                params={"slug": market_slug},
                timeout=15,
            )
            resp.raise_for_status()
            for m in resp.json():
                if str(m.get("slug", "")).strip().lower() == market_slug.strip().lower():
                    return m.get("conditionId")
            return None
        except Exception as e:
            if attempt < retries - 1:
                time.sleep(1.5 ** attempt)
            else:
                print(f"    conditionId lookup failed for {market_slug}: {e}")
                return None


def _fetch_trades_one_side(
    condition_id: str,
    side: str,
    page_limit: int = 500,
    max_offset: int = 10_000,
    request_delay: float = 0.25,
) -> list[dict]:
    """Paginate /trades for one side (BUY or SELL)."""
    trades: list[dict] = []
    offset = 0
    while offset <= max_offset:
        try:
            resp = requests.get(
                f"{DATA_API}/trades",
                params={
                    "market":    condition_id,
                    "takerOnly": "false",
                    "side":      side,
                    "limit":     page_limit,
                    "offset":    offset,
                },
                timeout=20,
            )
            resp.raise_for_status()
            page = resp.json()
        except Exception as e:
            print(f"    trades fetch error ({condition_id[:14]}... {side}): {e}")
            break

        if not page:
            break

        trades.extend(page)

        if len(page) < page_limit:
            break

        offset += page_limit
        time.sleep(request_delay)

    return trades


def fetch_market_trades(
    condition_id: str,
    page_limit: int = 500,
    max_offset: int = 10_000,
    request_delay: float = 0.25,
) -> list[dict]:
    """
    Pull all trades for a market from GET /trades.

    Queries BUY and SELL sides separately, giving up to 2 * max_offset trades
    of coverage. Works for both active and closed/resolved markets.
    """
    buys  = _fetch_trades_one_side(condition_id, "BUY",  page_limit, max_offset, request_delay)
    sells = _fetch_trades_one_side(condition_id, "SELL", page_limit, max_offset, request_delay)
    return buys + sells


def _usdc_amount(trade: dict) -> float:
    size  = float(trade.get("size",  0) or 0)
    price = float(trade.get("price", 0) or 0)
    return size * price


def _parse_timestamp(trade: dict) -> pd.Timestamp | None:
    raw = trade.get("timestamp")
    if raw is None:
        return None
    try:
        return pd.to_datetime(int(raw), unit="s", utc=True)
    except (ValueError, TypeError):
        pass
    try:
        return pd.to_datetime(raw, utc=True)
    except Exception:
        return None


def aggregate_daily(trades: list[dict], direction: str) -> pd.DataFrame:
    """Aggregate all trades for one market into per-day totals."""
    if not trades:
        return pd.DataFrame()

    rows = []
    for t in trades:
        dt = _parse_timestamp(t)
        if dt is None:
            continue
        side = str(t.get("side", "")).upper()
        if side not in ("BUY", "SELL"):
            continue
        rows.append({
            "date":   dt.normalize().tz_localize(None),
            "side":   side,
            "amount": _usdc_amount(t),
        })

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    d  = direction
    result_rows = []

    for date, grp in df.groupby("date"):
        buy  = grp["side"] == "BUY"
        sell = grp["side"] == "SELL"
        result_rows.append({
            "date":              date,
            f"buy_vol_{d}":      grp[buy]["amount"].sum(),
            f"sell_vol_{d}":     grp[sell]["amount"].sum(),
            f"trade_count_{d}":  len(grp),
        })

    agg = pd.DataFrame(result_rows)
    agg[f"net_flow_{d}"] = agg[f"buy_vol_{d}"] - agg[f"sell_vol_{d}"]
    return agg


def fetch_activity(
    ticker: str,
    pm_dir: str = "data/polymarket",
    out_dir: str = "data/polymarket_volume",
    save: bool = True,
) -> pd.DataFrame:
    pm_path = os.path.join(pm_dir, f"{ticker.upper()}.csv")
    if not os.path.exists(pm_path):
        raise FileNotFoundError(
            f"{pm_path} not found — run datafetcher_polymarket.py --ticker {ticker} first"
        )

    pm = pd.read_csv(pm_path, parse_dates=["timestamp"])
    pm["direction"] = pm["question"].apply(_direction)
    markets = (
        pm.drop_duplicates("market_slug")[["market_slug", "event_slug", "direction", "question"]]
        .reset_index(drop=True)
    )

    print(
        f"{ticker.upper()}: fetching {len(markets)} markets "
        f"({(markets['direction']=='up').sum()} UP, "
        f"{(markets['direction']=='dn').sum()} DN)"
    )

    out_path = os.path.join(out_dir, f"{ticker.upper()}.csv")
    existing_df: pd.DataFrame = pd.DataFrame()
    if os.path.exists(out_path):
        existing_df = pd.read_csv(out_path, parse_dates=["date"])
        existing_df["date"] = pd.to_datetime(existing_df["date"]).dt.normalize()
        print(f"Existing output: {len(existing_df)} days")

    up_frames: list[pd.DataFrame] = []
    dn_frames: list[pd.DataFrame] = []

    for _, row in markets.iterrows():
        slug      = row["market_slug"]
        direction = row["direction"]
        print(f"  [{direction.upper()}] {slug}")

        condition_id = get_condition_id(slug)
        if not condition_id:
            print(f"    skipped — conditionId not found")
            continue

        trades = fetch_market_trades(condition_id)
        print(f"    {len(trades)} trades fetched")

        agg = aggregate_daily(trades, direction)
        if agg.empty:
            continue

        (up_frames if direction == "up" else dn_frames).append(agg)
        time.sleep(0.1)

    def _combine(frames: list[pd.DataFrame]) -> pd.DataFrame:
        if not frames:
            return pd.DataFrame(columns=["date"])
        combined = pd.concat(frames, ignore_index=True)
        num_cols = [c for c in combined.columns if c != "date"]
        return combined.groupby("date")[num_cols].sum().reset_index()

    up_daily = _combine(up_frames)
    dn_daily = _combine(dn_frames)

    if up_daily.empty and dn_daily.empty:
        print("No trade data found.")
        return pd.DataFrame()

    if up_daily.empty:
        daily = dn_daily
    elif dn_daily.empty:
        daily = up_daily
    else:
        daily = pd.merge(up_daily, dn_daily, on="date", how="outer")

    daily.sort_values("date", inplace=True)
    daily.reset_index(drop=True, inplace=True)

    for col, default in ZERO_ROW.items():
        if col not in daily.columns:
            daily[col] = default
    daily = daily[["date"] + list(ZERO_ROW.keys())]

    if not existing_df.empty:
        # Fresh fetch takes precedence; existing rows fill in dates not returned
        # by the API (e.g. markets that failed to fetch this run).
        combined = pd.concat([existing_df, daily], ignore_index=True)
        combined = combined.drop_duplicates(subset=["date"], keep="last")
        daily = combined.sort_values("date").reset_index(drop=True)

    if save:
        os.makedirs(out_dir, exist_ok=True)
        daily.to_csv(out_path, index=False)
        print(f"Saved {len(daily)} days → {out_path}")

    return daily


# Keep old name as alias for backward compatibility with analyze_pipeline.py
fetch_volume_activity = fetch_activity


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Fetch Polymarket daily trade flow for a ticker"
    )
    parser.add_argument("--ticker", required=True,
                        help="Ticker symbol, e.g. GLD, NVDA, SPY")
    parser.add_argument("--pm-dir", default="data/polymarket",
                        help="Directory with data/polymarket/{TICKER}.csv")
    parser.add_argument("--out-dir", default="data/polymarket_volume",
                        help="Output directory (default: data/polymarket_volume)")
    parser.add_argument("--no-save", action="store_true",
                        help="Dry run — skip writing CSV")
    args = parser.parse_args()

    df = fetch_activity(
        ticker=args.ticker,
        pm_dir=args.pm_dir,
        out_dir=args.out_dir,
        save=not args.no_save,
    )

    if not df.empty:
        print(df.tail(10).to_string(index=False))
