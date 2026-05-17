import os
import requests
import pandas as pd
import json
from tqdm import tqdm

class DataFetcher():
    def __init__(self,
                 path='data/polymarket/'):
        self.path = path

    @staticmethod
    def _safe_json_loads(value):
        if value is None:
            return []
        if isinstance(value, list):
            return value
        if isinstance(value, str):
            try:
                return json.loads(value)
            except json.JSONDecodeError:
                return []
        return []

    @staticmethod
    def _to_unix_ts(dt_str):
        if not dt_str:
            return None
        dt = pd.to_datetime(dt_str, utc=True)
        return int(dt.timestamp())

    @staticmethod
    def _winning_outcome_from_snapshot(outcomes, prices, closed):
        """After resolution, Gamma aligns outcomePrices with outcomes; winner is typically 1.0, others 0.0."""
        if not closed or not outcomes or not prices or len(outcomes) != len(prices):
            return None
        best_i = max(range(len(prices)), key=lambda i: prices[i])
        if prices[best_i] >= 0.99:
            return outcomes[best_i]
        return None

    def _fetch_token_history(
        self,
        token_id,
        start_ts=None,
        end_ts=None,
        fidelity=60,
        lookback_days_if_missing_start=10,
        max_window_days=10,
    ):
        # CLOB API rejects very long time ranges; query in chunks and combine.
        now_ts = int(pd.Timestamp.now(tz="UTC").timestamp())
        if end_ts is None:
            end_ts = now_ts

        if start_ts is None:
            start_ts = int((pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=lookback_days_if_missing_start)).timestamp())

        start_ts = int(start_ts)
        end_ts = int(end_ts)
        if end_ts <= start_ts:
            return pd.DataFrame(columns=["timestamp", "price"])

        window_sec = int(pd.Timedelta(days=max_window_days).total_seconds())
        url = "https://clob.polymarket.com/prices-history"

        all_rows = []
        cursor = start_ts

        while cursor < end_ts:
            chunk_end = min(cursor + window_sec, end_ts)
            params = {
                "market": token_id,
                "startTs": int(cursor),
                "endTs": int(chunk_end),
                "fidelity": fidelity,
            }

            response = requests.get(url, params=params, timeout=30)
            if response.status_code == 400:
                # CLOB rejects queries for closed/expired markets; stop chunking
                break
            response.raise_for_status()

            payload = response.json()
            history = payload.get("history", [])
            if history:
                all_rows.extend(history)

            # Advance by one second to avoid overlap duplicates.
            cursor = chunk_end + 1

        if not all_rows:
            return pd.DataFrame(columns=["timestamp", "price"])

        df_hist = pd.DataFrame(all_rows)
        df_hist["timestamp"] = pd.to_datetime(df_hist["t"], unit="s", utc=True)
        df_hist["price"] = pd.to_numeric(df_hist["p"], errors="coerce")

        # Deduplicate timestamps that might appear at chunk boundaries.
        df_hist = df_hist[["timestamp", "price"]].dropna(subset=["price"]).drop_duplicates(subset=["timestamp"])
        return df_hist.sort_values("timestamp").reset_index(drop=True)

    def _fetch_event_markets_from_slug(self, event_slug, limit=300):
        # Strict: exact event slug -> GET /events/{id} -> markets[]
        normalized = event_slug.strip().lower()

        events_url = "https://gamma-api.polymarket.com/events"
        events_resp = requests.get(events_url, params={"slug": event_slug, "limit": 50}, timeout=30)
        events_resp.raise_for_status()
        events = events_resp.json()

        exact_events = [e for e in events if str(e.get("slug", "")).strip().lower() == normalized]
        if not exact_events:
            candidates = [e.get("slug") for e in events[:10]]
            raise ValueError(
                "Exact event slug not found. "
                f"Requested: '{event_slug}'. Closest API candidates: {candidates}"
            )

        event = exact_events[0]
        event_id = event.get("id")
        if not event_id:
            raise ValueError(f"Event found but missing id for slug: {event_slug}")

        event_detail = requests.get(f"https://gamma-api.polymarket.com/events/{event_id}", timeout=30)
        event_detail.raise_for_status()
        event_full = event_detail.json()

        markets = event_full.get("markets", []) or []
        if limit is not None:
            markets = markets[: int(limit)]

        return event_full, markets

    def fetch_event_timeseries(
        self,
        event_slug,
        resample_rule="1h",
        fidelity=60,
        max_window_days=10,
        show_progress=True,
        outcomes_only="Yes",
        start_ts_override=None,
    ):
        """
        Returns:
          - ts_df: long-form timeseries (by default only the "Yes" outcome token per market)
          - resolution_df: one row per market with resolution metadata
          - event_meta: event dictionary

        outcomes_only: if set (e.g. "Yes"), only fetch that outcome's token. Pass None for all outcomes.
        start_ts_override: if set, overrides the per-market createdAt timestamp (used for incremental updates).
        """
        event_meta, markets = self._fetch_event_markets_from_slug(event_slug)

        ts_frames = []
        resolution_rows = []

        market_iter = tqdm(markets, desc="Markets", leave=False) if show_progress else markets

        for m in market_iter:
            market_id = m.get("id")
            market_slug = m.get("slug")
            question = m.get("question")

            outcomes = self._safe_json_loads(m.get("outcomes"))
            outcome_prices = [float(x) for x in self._safe_json_loads(m.get("outcomePrices")) if x is not None]
            token_ids = self._safe_json_loads(m.get("clobTokenIds"))

            created_ts = start_ts_override or self._to_unix_ts(m.get("createdAt") or m.get("startDate"))

            # Resolution dataframe row
            closed_time = pd.to_datetime(m.get("closedTime"), utc=True, errors="coerce")
            updated_at = pd.to_datetime(m.get("updatedAt"), utc=True, errors="coerce")
            is_resolved = bool(m.get("closed") or m.get("resolvedBy") or m.get("closedTime"))
            resolved_timestamp = closed_time if pd.notna(closed_time) else (updated_at if is_resolved else pd.NaT)

            closed_flag = bool(m.get("closed"))
            winning_outcome = self._winning_outcome_from_snapshot(outcomes, outcome_prices, closed_flag)

            resolution_rows.append(
                {
                    "event_slug": event_meta.get("slug", event_slug),
                    "event_id": event_meta.get("id"),
                    "market_id": market_id,
                    "market_slug": market_slug,
                    "question": question,
                    "active": bool(m.get("active")),
                    "closed": closed_flag,
                    "resolved": is_resolved,
                    "resolved_by": m.get("resolvedBy"),
                    "resolved_timestamp": resolved_timestamp,
                    "closed_time": closed_time,
                    "end_date": pd.to_datetime(m.get("endDate"), utc=True, errors="coerce"),
                    "created_at": pd.to_datetime(m.get("createdAt"), utc=True, errors="coerce"),
                    "updated_at": updated_at,
                    "outcomes": outcomes,
                    "outcome_prices_snapshot": outcome_prices,
                    "winning_outcome": winning_outcome,
                }
            )

            token_pairs = []
            for idx, token_id in enumerate(token_ids):
                if token_id is None:
                    continue
                outcome_name = outcomes[idx] if idx < len(outcomes) else f"outcome_{idx}"
                if outcomes_only is not None:
                    if str(outcome_name).strip().lower() != str(outcomes_only).strip().lower():
                        continue
                token_pairs.append((idx, outcome_name, token_id))

            token_iter = token_pairs
            if show_progress and token_pairs:
                token_iter = tqdm(
                    token_pairs,
                    desc=f"{outcomes_only if outcomes_only else 'All'} token ({market_slug})",
                    leave=False,
                )

            for idx, outcome_name, token_id in token_iter:
                token_history = self._fetch_token_history(
                    token_id=token_id,
                    start_ts=created_ts,
                    end_ts=int(pd.Timestamp.now(tz="UTC").timestamp()),
                    fidelity=fidelity,
                    max_window_days=max_window_days,
                )

                if token_history.empty:
                    continue

                # Uniform resampling to make model features easier later
                token_history = token_history.set_index("timestamp").resample(resample_rule).mean().dropna().reset_index()

                token_history["event_slug"] = event_meta.get("slug", event_slug)
                token_history["event_id"] = event_meta.get("id")
                token_history["market_id"] = market_id
                token_history["market_slug"] = market_slug
                token_history["question"] = question
                token_history["outcome_index"] = idx
                token_history["outcome"] = outcome_name
                token_history["token_id"] = str(token_id)

                ts_frames.append(token_history)

        ts_df = (
            pd.concat(ts_frames, ignore_index=True)
            if ts_frames
            else pd.DataFrame(
                columns=[
                    "timestamp",
                    "price",
                    "event_slug",
                    "event_id",
                    "market_id",
                    "market_slug",
                    "question",
                    "outcome_index",
                    "outcome",
                    "token_id",
                ]
            )
        )

        resolution_df = pd.DataFrame(resolution_rows)
        return ts_df, resolution_df, event_meta

    # Maps user-facing ticker symbols to Polymarket's commodity slugs.
    # Stocks use their lowercase ticker directly.
    TICKER_MAP = {
        "GLD":  "xauusd",
        "SLV":  "xagusd",
        "XLE":  "wti",
        "BNO":  "wti",
    }

    # Commodities only have data from April 2026; stocks go back to November 2025.
    TICKER_START = {
        "xauusd": pd.Timestamp("2026-04-01"),
        "xagusd": pd.Timestamp("2026-04-01"),
        "wti":    pd.Timestamp("2026-04-01"),
    }

    def fetch_ticker_history(
        self,
        ticker: str,
        save: bool = True,
        **kwargs,
    ) -> pd.DataFrame:
        """
        Fetches and concatenates timeseries for all monthly
        what-price-will-{ticker}-hit-in-{month}-{year} events.

        Ticker mapping: GLD→xauusd, SLV→xagusd, XLE→wti; stocks use lowercase ticker.
        Commodities start April 2026; stocks start November 2025.

        Incremental: if data/polymarket_{ticker}.csv already exists, closed months
        that are fully present are skipped; the current open month is re-fetched from
        the latest saved timestamp so only new rows are pulled.
        """
        mapped = self.TICKER_MAP.get(ticker.upper(), ticker.lower())
        start = self.TICKER_START.get(mapped, pd.Timestamp("2025-11-01"))
        current_month = pd.Timestamp.now().replace(day=1)
        months = pd.date_range(start, current_month, freq="MS")

        out_path = os.path.join(self.path, f"{ticker.upper()}.csv")

        # Load existing data and build a per-event_slug latest-timestamp index
        existing_df = pd.DataFrame()
        latest_ts_by_slug: dict = {}
        closed_slugs: set = set()
        if os.path.exists(out_path):
            existing_df = pd.read_csv(out_path, parse_dates=["timestamp"])
            if not existing_df.empty and "event_slug" in existing_df.columns:
                existing_df["timestamp"] = pd.to_datetime(existing_df["timestamp"], utc=True)
                latest_ts_by_slug = (
                    existing_df.groupby("event_slug")["timestamp"].max()
                    .apply(lambda t: int(t.timestamp()))
                    .to_dict()
                )
                # A month slug that ended before the current month is considered closed
                for month_start in months[:-1]:  # all months except the current one
                    slug = f"what-price-will-{mapped}-hit-in-{month_start.strftime('%B').lower()}-{month_start.year}"
                    if slug in latest_ts_by_slug:
                        closed_slugs.add(slug)

        new_frames = []
        for month_start in months:
            slug = f"what-price-will-{mapped}-hit-in-{month_start.strftime('%B').lower()}-{month_start.year}"

            if slug in closed_slugs:
                print(f"Skipping {slug} (closed, already saved)")
                continue

            start_ts_override = latest_ts_by_slug.get(slug)
            if start_ts_override:
                print(f"Updating {slug} from {pd.Timestamp(start_ts_override, unit='s', tz='UTC').date()} ...")
            else:
                print(f"Fetching {slug} ...")

            try:
                ts_df, _, _ = self.fetch_event_timeseries(
                    slug, start_ts_override=start_ts_override, **kwargs
                )
                if ts_df is not None and not ts_df.empty:
                    new_frames.append(ts_df)
                    print(f"  → {len(ts_df)} new rows")
                else:
                    print(f"  → no data, skipping")
            except Exception as e:
                print(f"  → skipped ({e})")

        if not new_frames and existing_df.empty:
            print(f"No data found for {ticker.upper()}")
            return pd.DataFrame()

        # Merge new rows with existing, deduplicate on (timestamp, token_id)
        frames_to_merge = ([existing_df] if not existing_df.empty else []) + new_frames
        combined = pd.concat(frames_to_merge, ignore_index=True)
        combined.drop_duplicates(subset=["timestamp", "token_id"], inplace=True)
        combined.sort_values("timestamp", inplace=True)
        combined.reset_index(drop=True, inplace=True)

        if save:
            os.makedirs(self.path, exist_ok=True)
            combined.to_csv(out_path, index=False)
            n_new = sum(len(f) for f in new_frames)
            print(f"Saved {len(combined)} rows to {out_path} (+{n_new} new)")

        return combined


if __name__ == "__main__":
    import argparse

    _script_dir = os.path.dirname(os.path.abspath(__file__))
    _default_output = os.path.join(_script_dir, "data", "polymarket")

    parser = argparse.ArgumentParser(description="Fetch Polymarket monthly timeseries for a ticker")
    parser.add_argument("--ticker", type=str, required=True,
                        help="Ticker symbol — stocks: NVDA, AAPL, TSLA, MSFT, META, AMZN, GOOGL, NFLX, PLTR; "
                             "commodities: GLD (gold), SLV (silver), XLE (WTI oil)")
    parser.add_argument("--resample", type=str, default="1h",
                        help="Resample rule for timeseries (default: 1h)")
    parser.add_argument("--fidelity", type=int, default=60,
                        help="CLOB price history fidelity in minutes (default: 60)")
    parser.add_argument("--output-dir", type=str, default=_default_output,
                        help="Directory to save CSV output (default: <project>/data/)")
    parser.add_argument("--no-save", action="store_true",
                        help="Skip saving the CSV output")
    args = parser.parse_args()

    fetcher = DataFetcher(path=args.output_dir)
    fetcher.fetch_ticker_history(
        ticker=args.ticker,
        save=not args.no_save,
        resample_rule=args.resample,
        fidelity=args.fidelity,
    )
