#!/usr/bin/env python3
"""
End-to-end pipeline: StockTwits + OHLCV → LLM sentiment → merged CSV.

Crash-safe: every row is appended to the output CSV immediately after
processing. On restart, already-present dates are skipped automatically —
the output file is its own checkpoint.

Usage:
    python analyze_pipeline.py --symbol GLD
    python analyze_pipeline.py --symbol AAPL --trading-hours-only --context-tokens 8192
    python analyze_pipeline.py --symbol GLD --force   # reprocess everything
"""
import argparse
import os

import pandas as pd
from tqdm import tqdm

from preprocessing import Forecaster
from sentiment_llm import SentimentAnalyzer


def run_pipeline(
    symbol: str,
    output_path: str,
    trading_hours_only: bool = False,
    base_url: str = "http://localhost:1234/v1",
    model: str = "local-model",
    context_tokens: int = 4096,
    chars_per_token: float = 3.0,
    force: bool = False,
):
    # ── Step 1: Preprocess ────────────────────────────────────────────────────
    print(f"[1/2] Preprocessing StockTwits + OHLCV for {symbol}...")
    forecaster = Forecaster(symbol)
    df = forecaster.generate_newest_dataframe(trading_hours_only=trading_hours_only)
    print(f"      {len(df)} days  ({df.index.min().date()} → {df.index.max().date()})")

    ts_first, ts_last = df.index.min(), df.index.max()
    df = df[df.index > ts_first]  # oldest day always skipped (likely incomplete backfill)
    print(f"      Skipping oldest day: {ts_first.date()}")

    # ── Step 2: Compare stocktwits dates against existing output ─────────────
    if force and os.path.exists(output_path):
        os.remove(output_path)
        print("      --force: removed existing output.")

    already_done: set = set()
    if os.path.exists(output_path):
        existing = pd.read_csv(output_path, index_col=0, parse_dates=True)

        # Newest day is always re-analyzed — intraday messages may still be arriving.
        if ts_last in existing.index:
            existing = existing[existing.index != ts_last]
            existing.sort_index().to_csv(output_path)
            print(f"      Queued newest day ({ts_last.date()}) for re-analysis.")

        already_done = set(existing.index)

        new_dates = df.index.difference(existing.index)
        if new_dates.empty:
            print("      All days already processed.")
            return existing

        ex_min, ex_max = existing.index.min(), existing.index.max()
        newer  = new_dates[new_dates > ex_max]
        older  = new_dates[new_dates < ex_min]
        within = new_dates[(new_dates >= ex_min) & (new_dates <= ex_max)]

        parts = []
        if len(newer):
            parts.append(f"{len(newer)} newer (after {ex_max.date()})")
        if len(older):
            parts.append(f"{len(older)} older (before {ex_min.date()})")
        if len(within):
            parts.append(f"{len(within)} gap-filling")
        print(f"      Found {len(new_dates)} new dates to process: {', '.join(parts)}")
        print(f"      {len(already_done)} days already done.")
    else:
        print(f"      No existing output — processing all {len(df)} days.")

    # ── Step 3: LLM analysis, appending each row directly to output ───────────
    print(f"[2/2] Running LLM sentiment analysis...")

    pending = df[~df.index.isin(already_done)].sort_index(ascending=False)

    if pending.empty:
        print("      All days already processed.")
        return pd.read_csv(output_path, index_col=0, parse_dates=True)

    analyzer = SentimentAnalyzer(
        base_url=base_url,
        model=model,
        context_tokens=context_tokens,
        chars_per_token=chars_per_token,
    )

    output_exists = os.path.exists(output_path)
    pbar = tqdm(pending.iterrows(), total=len(pending), desc="Analyzing days")
    try:
        for date, row in pbar:
            date_str = str(date)[:10]
            pbar.set_description(f"Analyzing {date_str}")

            analysis = analyzer.analyze_text(str(row["text"]))
            sentiment = analysis.get("sentiment") or "n/a"
            summary = analysis.get("summary") or ""
            tqdm.write(f"  {date_str}  [{sentiment}]  {summary}")

            record = row.to_frame().T.drop(columns=["text"], errors="ignore").copy()
            record["llm_sentiment"] = sentiment if sentiment != "n/a" else None
            record["llm_summary"] = analysis.get("summary")
            record["llm_themes"] = str(analysis.get("themes", []))
            record["llm_notable_mentions"] = str(analysis.get("notable_mentions", []))
            record.index.name = "date"

            record.to_csv(output_path, mode="a", header=not output_exists)
            output_exists = True
    except KeyboardInterrupt:
        tqdm.write("\nInterrupted — sorting output before exit...")
    finally:
        if os.path.exists(output_path):
            _tmp = pd.read_csv(output_path, index_col=0, parse_dates=True)
            _tmp.sort_index().to_csv(output_path)

    result = pd.read_csv(output_path, index_col=0, parse_dates=True)

    n_llm = result["llm_sentiment"].notna().sum()
    print(f"\nDone — {len(result)} rows ({n_llm} with LLM sentiment) saved to {output_path}")
    return result


def add_earnings_features(symbol: str, output_path: str):
    """Retroactively insert days_to_earnings, eps_estimate, eps_surprise_prev after close_lag."""
    if not os.path.exists(output_path):
        print(f"File not found: {output_path}")
        return

    existing = pd.read_csv(output_path, index_col=0, parse_dates=True)

    earnings_cols = ['days_to_earnings', 'eps_estimate', 'eps_surprise_prev']
    if all(c in existing.columns for c in earnings_cols):
        print(f"Earnings features already present in {output_path} — nothing to do.")
        return

    from ticker_import import get_earnings_features as _get
    features = _get(symbol, existing.index)
    features.index = pd.to_datetime(features.index)

    for col in earnings_cols:
        existing.pop(col) if col in existing.columns else None
    existing = existing.join(features)

    cols = list(existing.columns)
    for c in earnings_cols:
        cols.remove(c)
    insert_at = cols.index('close_lag') + 1 if 'close_lag' in cols else len(cols)
    for i, c in enumerate(earnings_cols):
        cols.insert(insert_at + i, c)
    existing = existing[cols]

    existing.to_csv(output_path)
    window_rows = existing['days_to_earnings'].notna().sum()
    print(f"Added earnings features to {output_path} ({window_rows} rows in earnings windows).")


def add_message_volume(symbol: str, output_path: str, trading_hours_only: bool = False):
    """Retroactively insert message_volume (messages per day) after bull_ratio in an existing analyzed CSV."""
    if not os.path.exists(output_path):
        print(f"File not found: {output_path}")
        return

    existing = pd.read_csv(output_path, index_col=0, parse_dates=True)

    if 'message_volume' in existing.columns:
        print(f"message_volume already present in {output_path} — nothing to do.")
        return

    forecaster = Forecaster(symbol)
    df_tweets = forecaster.clean_tweet_table(trading_hours_only=trading_hours_only)
    volume = df_tweets.groupby('date').size().rename('message_volume')
    volume.index = pd.to_datetime(volume.index)

    existing = existing.join(volume, how='left')

    cols = list(existing.columns)
    if 'bull_ratio' in cols:
        cols.remove('message_volume')
        cols.insert(cols.index('bull_ratio') + 1, 'message_volume')
        existing = existing[cols]

    existing.to_csv(output_path)
    filled = existing['message_volume'].notna().sum()
    print(f"Added message_volume to {output_path} ({filled}/{len(existing)} rows filled).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="StockTwits + OHLCV → LLM sentiment → merged CSV"
    )
    parser.add_argument("--symbol", type=str, required=True,
                        help="Ticker symbol (e.g. GLD, AAPL)")
    parser.add_argument("--output", type=str, default=None,
                        help="Output CSV path (default: data/{symbol}_analyzed.csv)")
    parser.add_argument("--trading-hours-only", action="store_true",
                        help="Filter tweets to NYSE trading hours (9:30–16:00 ET)")
    parser.add_argument("--force", action="store_true",
                        help="Delete existing output and reprocess from scratch")
    parser.add_argument("--add-volume", action="store_true",
                        help="Retroactively add message_volume column to existing analyzed CSV (no LLM calls)")
    parser.add_argument("--add-earnings", action="store_true",
                        help="Retroactively add days_to_earnings, eps_estimate, eps_surprise_prev to existing analyzed CSV")
    parser.add_argument("--base-url", type=str, default="http://localhost:1234/v1")
    parser.add_argument("--model", type=str, default="local-model")
    parser.add_argument("--context-tokens", type=int, default=4096)
    parser.add_argument("--chars-per-token", type=float, default=3.0,
                        help="Chars-per-token estimate for chunking (lower = more conservative)")
    args = parser.parse_args()

    os.makedirs("data", exist_ok=True)
    symbol = args.symbol.upper()
    output_path = args.output or f"data/{symbol}_analyzed.csv"

    if args.add_volume:
        add_message_volume(symbol, output_path, trading_hours_only=args.trading_hours_only)
    elif args.add_earnings:
        add_earnings_features(symbol, output_path)
    else:
        run_pipeline(
            symbol=symbol,
            output_path=output_path,
            trading_hours_only=args.trading_hours_only,
            base_url=args.base_url,
            model=args.model,
            context_tokens=args.context_tokens,
            chars_per_token=args.chars_per_token,
            force=args.force,
        )
