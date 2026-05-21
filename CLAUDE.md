# market-analysis

A financial data collection and ML pipeline that pulls social sentiment (StockTwits) and stock OHLCV data (yfinance) for downstream modelling.

## Architecture

```
[Fetch]
  datafetcher_stocktwits.py    # StockTwits tweets + sentiment → data/stocktwits/{symbol}.csv
  datafetcher_polymarket.py        # Polymarket monthly price-hit timeseries → data/polymarket/{symbol}.csv
  datafetcher_polymarket_volume.py # Polymarket trade volume & flow → data/polymarket_volume/{symbol}.csv
  ticker_import.py                 # yfinance OHLCV → DataFrame

[Preprocess]
  preprocessing.py             # Joins tweets + OHLCV, aggregates daily → data/preprocessed_{symbol}.csv
  sentiment_llm.py             # LLM-based daily sentiment analysis via LM Studio → data/*_llm.csv

[Pipeline]
  analyze_pipeline.py          # End-to-end: preprocess + LLM sentiment → data/analyzed/{symbol}.csv
                               # --add-polymarket appends pm_up_{strike} / pm_dn_{strike} columns
                               # --update runs full incremental refresh (StockTwits → LLM → Polymarket)

[Visualization]
  sentiment_plots.py           # Interactive Plotly dashboard: price/sentiment/Polymarket views
  sentiment_plots_tv.py        # TradingView Lightweight Charts dashboard (same 5 views, saves to HTML)

[Model]
  transformer_models.py        # iTransformer and CNN model architectures
  dataloader.py                # FridayForecastDataset: weekly return prediction windows
  train.py                     # Training script → models/experiment_N/
  forecaster.py                # FastAPI inference server (iTransformer)

[Evaluation]
  notebooks/evaluate.ipynb     # Loads trained model, runs inference, plots actual vs predicted
  notebooks/EDA.ipynb          # Exploratory data analysis
  notebooks/polymarket.ipynb   # Polymarket data exploration
```

## Data Layout

```
data/
  stocktwits/{SYMBOL}.csv          # raw StockTwits messages
  polymarket/{SYMBOL}.csv          # Polymarket timeseries (hourly)
  polymarket_volume/{SYMBOL}.csv   # Polymarket daily trade flow aggregates
  analyzed/{SYMBOL}.csv            # merged output: OHLCV + sentiment + LLM + pm_* columns
```

## Data Sources

### Polymarket (`datafetcher_polymarket.py`)
Fetches monthly "what-price-will-{ticker}-hit-in-{month}-{year}" event timeseries from the Polymarket CLOB and Gamma APIs.

**Ticker mapping:** `GLD→xauusd`, `SLV→xagusd`, `XLE→wti`, `BNO→wti`; stock tickers use lowercase directly (e.g. `NVDA→nvda`). Commodities have data from April 2026; stocks from November 2025.

**Market types:** "reach" / "(HIGH)" questions → UP markets; "dip to" / "(LOW)" questions → DOWN markets.

**`fetch_ticker_history(ticker)`** — iterates over all monthly slugs from the start date to the current month, concatenates timeseries into one DataFrame, and saves to `data/polymarket/{ticker}.csv`. Incremental: skips past months already saved; only re-fetches the current open month from its latest saved timestamp. Deduplicates on `(timestamp, token_id)`.

**CLOB API constraint:** max 10-day window per request — queries are chunked automatically. 400 responses (expired markets) are silently skipped.

**`outcome` column is always "Yes"** — this is the Yes token being tracked (P(event occurs)), not a resolved outcome. Price = implied probability that the strike is hit.

Output: `data/polymarket/{ticker}.csv` with columns `timestamp, price, event_slug, market_slug, question, outcome, token_id, ...`

```bash
python datafetcher_polymarket.py --ticker GLD          # fetch/update GLD (xauusd)
python datafetcher_polymarket.py --ticker NVDA         # fetch/update NVDA
python datafetcher_polymarket.py --ticker GLD --no-save  # dry run
```

### Polymarket Volume (`datafetcher_polymarket_volume.py`)
Reads `data/polymarket/{ticker}.csv` (must already exist) and pulls trade-level data from the Polymarket Data API, aggregating to daily flow metrics across all trade sizes.

**Pipeline:**
1. For each unique market slug in the polymarket CSV, resolves its `conditionId` via Gamma API
2. Fetches all trades from `data-api.polymarket.com/trades?market={conditionId}&takerOnly=false` with offset pagination (API hard-cap: 10,000 per side). BUY and SELL sides are queried separately, doubling effective coverage to up to 20,000 trades per market. Works for both active and closed/resolved markets.
3. Aggregates per day into buy volume, sell volume, net flow, and trade count — separately for UP and DN markets (same UP/DOWN classification as `analyze_pipeline.py`)

**Output:** `data/polymarket_volume/{ticker}.csv` with columns:
- `buy_vol_up/dn`, `sell_vol_up/dn`, `net_flow_up/dn`, `trade_count_up/dn`

Positive `net_flow_up` = net-buying upside bets (bullish). Positive `net_flow_dn` = net-buying downside bets (bearish).

Incremental: existing dates in the output are preserved; fresh-fetched data takes precedence, and existing rows fill in any dates not returned by the current run.

```bash
python datafetcher_polymarket_volume.py --ticker GLD
python datafetcher_polymarket_volume.py --ticker NVDA
python datafetcher_polymarket_volume.py --ticker GLD --no-save   # dry run
```

### StockTwits (`datafetcher_stocktwits.py`)
Fetches tweets and sentiment labels for a given ticker from `api.stocktwits.com/api/2/streams/symbol/{symbol}.json`.

**Rate-limit workaround:** Uses `cloudscraper` with browser-mimicking headers (Firefox UA, full Accept/* stack) to bypass Cloudflare bot detection. Also supports rotating multiple access tokens via the `access_token` list.

Two fetch modes controlled by `--method`:
- `new` — fetches forward from the most recent saved message (incremental update). New rows are buffered in memory, sorted, deduplicated, then prepended to the existing CSV — the existing rows are never re-sorted.
- `old` — fetches backward through history from the oldest saved message, streaming rows directly to disk.

Output: `data/stocktwits/{symbol}.csv` with columns `symbol, message, sentiment, datetime, user, message_id`. The `data/` folder is created automatically if missing. The script is resumable — it reads the anchor `message_id` from the CSV and picks up where it left off. If the CSV exists but has no data rows, it restarts from scratch.

```bash
python datafetcher_stocktwits.py --symbol AAPL --method old   # first run / backfill
python datafetcher_stocktwits.py --symbol AAPL --method new   # incremental update
```

### yfinance (`ticker_import.py`)
Fetches daily OHLCV data via `yfinance` (no API key required) and computes derived features:
- `previous_return` = `diff / close`
- `volatility` = `(high - low) / close`

`get_ticker(ticker, period="max")` returns a DataFrame with columns `date, open, high, low, close, volume, date_str, previous_return, volatility`.

`get_earnings_features(ticker, dates)` returns a DataFrame indexed by date with three columns:
- `days_to_earnings` — business-day countdown to next earnings (0 = earnings day, 1–5 = week before), NaN outside the window
- `eps_estimate` — consensus EPS estimate for the upcoming earnings, populated within the window
- `eps_surprise_prev` — EPS surprise % from the most recent past earnings, always populated once one exists

Returns all-NaN columns for ETFs or tickers with no earnings data. Requires `lxml` (`pip install lxml`).

## Preprocessing (`preprocessing.py`)
`Forecaster` class joins StockTwits data with yfinance price data into a single daily feature table.

Pipeline: `clean_tweet_table` → `process_daily_data` → merged DataFrame indexed by date.

- **`clean_tweet_table(trading_hours_only=False)`** — reads `data/stocktwits/{ticker}.csv`, deduplicates, strips URLs via vectorised `.str.replace()`. With `trading_hours_only=True`, further filters to NYSE trading days and 9:30–16:00 ET only.
- **`process_daily_data`** — aggregates per day: concatenates all messages into one text blob, counts Bullish/Bearish sentiment, computes `bull_ratio` and `message_volume` (total message count). Builds a **full calendar date spine** (`pd.date_range` from first to last tweet date, daily frequency) and left-joins tweets then OHLCV onto it — so every calendar day appears in the output, not just days with tweets. Raw OHLCV stays NaN on non-trading days (weekends/holidays); only `previous_return`, `volatility`, and `close_lag` are forward-filled. Also joins `get_earnings_features` output (earnings window flags).

Output columns: OHLCV fields + `text`, `bullish`, `bearish`, `bull_ratio`, `message_volume`, `close_lag`, `days_to_earnings`, `eps_estimate`, `eps_surprise_prev`. Index is the date.

```bash
python preprocessing.py --symbol AAPL                            # aggregate all hours
python preprocessing.py --symbol AAPL --trading-hours-only       # NYSE hours only
python preprocessing.py --symbol AAPL --output data/aapl.csv    # custom output path
```

## LLM Sentiment Analysis (`sentiment_llm.py`)
`SentimentAnalyzer` class sends each day's aggregated tweet text to a local LLM running in LM Studio (OpenAI-compatible API at `http://localhost:1234/v1`).

**Chunking:** If a day's text exceeds the token budget, it is split into word-boundary chunks, each chunk is summarised independently, and the partial summaries are synthesised into a final consolidated output. If the synthesis input is itself too long, synthesis recurses until it fits. Chunk size is derived from `--context-tokens` and `--chars-per-token`. The pipeline defaults (32768 / 4.0) are tuned for LM Studio with a 32K context model; lower `--chars-per-token` if the model is hitting context limits.

**Timeout & retry:** Each LLM call has a configurable timeout (default 120 s). On `APITimeoutError`, the prompt is halved and `chars_per_token` shrunk by 40% before retrying once. On `BadRequestError` (context overflow), the actual token count is extracted from the error message to recalibrate `chars_per_token` precisely. `max_tokens` is always set to `response_reserve_tokens` to prevent runaway generation.

**JSON parsing** is multi-layer: direct `json.loads` → smart-quote normalisation → regex extraction of `{...}` from surrounding prose → `ast.literal_eval` for Python-style dicts → field-level regex fallback. This handles models that wrap JSON in prose or use non-standard quoting.

Output columns per day: `llm_sentiment`, `llm_summary`, `llm_themes`, `llm_notable_mentions`.

```bash
python sentiment_llm.py --input data/preprocessed_AAPL.csv
python sentiment_llm.py --input data/preprocessed_AAPL.csv \
    --model "mistral-7b-instruct" \
    --context-tokens 8192 \
    --chars-per-token 2.0 \
    --output data/AAPL_llm.csv
```

Key flags: `--base-url` (default `http://127.0.0.1:1234/v1`), `--model` (match the name shown in LM Studio), `--context-tokens` (default 4096 when used standalone), `--chars-per-token` (default 2.5 standalone; lower = more conservative chunking), `--timeout` (default none — pass e.g. `120` for local models).

Progress is printed live — each row logs `date  [sentiment]  summary` as it completes.

## End-to-End Pipeline (`analyze_pipeline.py`)
Runs preprocessing and LLM sentiment analysis in one shot, writing results directly to a single output CSV.

**Crash-safe:** every processed row is appended to the output CSV immediately. On restart, already-present dates are skipped — the output file is its own checkpoint. On interrupt or crash, the output is automatically sorted by date before exit. Use `--force` to wipe and reprocess from scratch.

**Boundary handling:** the oldest date is always skipped (likely an incomplete backfill). The newest date is always re-analyzed on every run — it is removed from the existing output first so that any new messages that arrived since the last run are reflected in the counts and LLM summary.

**Processing order:** newest dates are processed first so the most recent data is available quickly on incremental runs.

**Date diffing:** on each run, compares dates in `data/stocktwits/{symbol}.csv` against the existing output and reports new dates as newer, older, or gap-filling. The final output is always sorted by date.

**Lazy LLM init:** `SentimentAnalyzer` is only instantiated on the first day that has tweet text. Days with no text get null LLM columns and are written immediately without touching the LLM.

Output: `data/analyzed/{symbol}.csv` — all OHLCV + sentiment columns plus `message_volume`, `days_to_earnings`, `eps_estimate`, `eps_surprise_prev`, `llm_sentiment`, `llm_summary`, `llm_themes`, `llm_notable_mentions`. The raw `text` column is excluded.

Default `--context-tokens 32768 --chars-per-token 4.0` — tuned for a 32K LM Studio model. Adjust if using a smaller context window.

```bash
python analyze_pipeline.py --symbol GLD
python analyze_pipeline.py --symbol GLD --trading-hours-only
python analyze_pipeline.py --symbol GLD --force          # reprocess everything
python analyze_pipeline.py --symbol GLD --add-volume     # backfill message_volume into existing CSV
python analyze_pipeline.py --symbol GLD --add-earnings   # backfill earnings features into existing CSV
python analyze_pipeline.py --symbol GLD --add-polymarket # backfill Polymarket features into existing CSV
python analyze_pipeline.py --symbol GLD --fill-gaps      # add missing calendar days (OHLCV only, no LLM)
python analyze_pipeline.py --symbol GLD --update         # full incremental refresh (see below)
```

**`fill_date_gaps` (`--fill-gaps`)** — finds calendar dates in the StockTwits date range that are absent from the analyzed CSV and inserts them with OHLCV-only data (no LLM columns). Raw OHLCV stays NaN on non-trading days; only `previous_return`, `volatility`, and `close_lag` are forward-filled. Use this to retroactively patch existing CSVs after switching to the full-date-spine preprocessing.

**`add_polymarket_features`** reads `data/polymarket/{symbol}.csv` and appends per-strike columns plus four derived aggregate signals to the analyzed CSV:
- `pm_up_{strike}` — daily-averaged implied probability for UP (reach/HIGH) markets at that strike
- `pm_dn_{strike}` — daily-averaged implied probability for DOWN (dip/LOW) markets at that strike
- `pm_upside_mean` — mean IP across all active UP strikes on each day
- `pm_downside_mean` — mean IP across all active DOWN strikes on each day
- `pm_divergence` — `pm_upside_mean − pm_downside_mean`; positive = net bullish bias
- `net_ip_signal` — per-strike IP delta: `Δpm_up_*.mean − Δpm_dn_*.mean`; captures day-over-day momentum. Uses per-strike diffs so expiring/entering strikes don't contaminate the aggregate.

Strike values come from the dollar amount in each market's question title (e.g. `pm_up_3000`, `pm_dn_2800`). All existing `pm_*` columns and `net_ip_signal` are dropped and rebuilt from scratch on every run.

**`update_all` (`--update`)** — full incremental refresh in five steps:
1. Fetch new StockTwits messages (`method="new"`)
2. Run LLM sentiment analysis on new dates only
3. Fetch Polymarket timeseries (incremental — skips closed months already saved)
4. Rebuild all `pm_up_*` / `pm_dn_*` columns in the analyzed CSV
5. Fetch Polymarket trade volume data (`datafetcher_polymarket_volume.py`)

## Visualization

Two dashboards share the same data model. Both read `data/analyzed/{ticker}.csv` as the primary source; the Polymarket panel also loads `data/polymarket/{ticker}.csv` directly for hourly implied-probability resolution.

**Data split:** `df_all` = every calendar day (for sentiment bars, volume, Polymarket); `df` = trading days only where `close` is not NaN (for candlestick, returns, correlations). Sentiment bars appear on weekends and holidays too.

**Views (Plotly has 5; TradingView has 4):**
1. **Price & Sentiment** — candlestick + full-height sentiment background (green/red/amber/grey per day including non-trading days) + message volume. Hover shows the LLM summary.
2. **Lag Correlation** — Pearson correlation between message volume / LLM sentiment and returns at lags −7 to +7 days.
3. **Return by Sentiment** — next-day return distribution (box plots) grouped by LLM sentiment label.
4. **Polymarket** *(shown only when `pm_*` columns exist)* — upper panel: mean upside/downside implied probability at hourly resolution (loaded from `data/polymarket/{ticker}.csv` when available, falling back to daily), overlaid on the close price line (dual y-axis). Also shows **PM Divergence (UP−DN)** as a dashed line and **Net IP Signal (Δ)** as bars on the same secondary axis — both computed on trading-day closes from the analyzed CSV. Lower panel *(shown when `data/polymarket_volume/{ticker}.csv` exists)*: `net_flow_up/dn` bars and `trade_count_up/dn` lines (secondary y-axis).
5. **Rolling Correlation** — Plotly only; not present in the TradingView dashboard.

Configure the ticker by setting `ticker = "XLE"` (or any symbol) at the top of either file.

### `sentiment_plots.py` (Plotly)
Button-driven single-page Plotly figure. Opens in the default browser.

### `sentiment_plots_tv.py` (TradingView Lightweight Charts)
Generates a fully self-contained HTML file — both JS libraries (LWC v4.1.3, Chart.js v4.4.4) are fetched from CDN at generation time and inlined into the file. No internet connection required to view or share.

- Views are tab-switched; all charts use `autoSize: true` for proper flex-layout sizing.
- PM chart is lazily initialised on first tab click (avoids `height: 0` when container is hidden).
- The Polymarket view is a single dual-axis LWC chart: price on the right scale, implied probability on the left scale (−1 to 1).
- The box plot is a hand-rolled canvas drawing (no external dependency).

```bash
python sentiment_plots_tv.py                      # open in browser (temp file)
python sentiment_plots_tv.py -o dashboard.html    # save to file and open
python sentiment_plots_tv.py --serve              # serve over HTTP for mobile/other devices
python sentiment_plots_tv.py --serve --port 9000  # custom port (default 8765)
```

`--serve` saves the HTML, starts a local HTTP server, prints the LAN URL (e.g. `http://192.168.1.x:8765/SPY_dashboard.html`), and opens the browser. Both devices must be on the same WiFi. Ctrl-C to stop.

## ML Model

### Architectures (`transformer_models.py`)
- **`iTransformerModel`** — inverted transformer: treats each variate (feature) as a token over the full sequence, capturing cross-variate relationships. Encoder-only; mean-pools variate embeddings and passes through a linear head to output a scalar weekly return prediction `[B, 1]`.
- **`CNNModel`** — two Conv1d layers with global average pooling, outputs a scalar `[B, 1]`.

### Dataset (`dataloader.py`)
**`FridayForecastDataset`** — one sample per week:
- **X** = `window` rows ending before the week starts. Feature layout per timestep:
  `[scaled_numerics | ohlcv_mask (5) | pm_mask (8) | pca_emb (32) | ohe]`
- **y** = weekly return: `mean(close over trading days in week) / last_close_before_window − 1`
- **label** = Friday date string (end of week), returned as third element from `__getitem__`
- ISO week grouping ensures X never leaks within-week data
- Scaler, `mlb_themes`, `mlb_mentions`, `pca` all fitted on training rows only — pass from train split to val/test for consistent encoding
- `min_freq` (default 5) prunes OHE vocabulary to categories appearing ≥ N times in training data, ignoring unseen val/test categories
- **`cutoff_date`** (optional) — when provided, overrides ratio-based splitting: train = all Fridays before cutoff, val = Fridays on/after cutoff. Used by walk-forward evaluation to build per-fold datasets.
- **OHLCV validity mask** — 5 binary columns (`open, high, low, close, volume`): 1 = observed trading day, 0 = imputed zero (non-trading day). Exposed as `self.n_ohlcv_mask` (always 5).
- **Polymarket validity mask** — 8 binary columns (`pm_up1..pm_up4, pm_dn1..pm_dn4`): 1 = Polymarket probability observed for that day, 0 = NaN/missing. Missing pm columns (tickers without Polymarket data) are all-zero in both values and mask. Exposed as `self.n_pm_mask` (always 8). Uses `df.reindex(columns=PM_COLS)` — independent of the named `pm_up_{strike}` columns in the analyzed CSV.
- **SBERT embeddings** — `llm_summary` encoded with `paraphrase-MiniLM-L3-v2` (384-dim), then compressed to 32 dims via PCA fitted on training rows only. PCA weights saved as `pca.joblib` in the model dir.
- `self.train_df` exposes the raw (unscaled) daily DataFrame for inspection
- `self.y_raw` — weekly return Series (decimal), indexed by Friday date. Series name: `weekly_return`.
- `self.y_raw_price` — weekly mean close Series (original price scale), indexed by Friday date. Series name: `weekly_mean_close`.
- `self.last_closes` — last valid close before each window (the return denominator), indexed by Friday date.
- `self.y_raw_std` — weekly high-low range (`max(high) - min(low)`) across trading days in the week, original price scale. Series name: `weekly_high_low_range`.
- `StandardScaler` used for numerical features (replaces the old MinMaxScaler).

### Training (`train.py`)
```bash
python train.py --symbols GLD
python train.py --symbols GLD --window 21 --epochs 50 --batch_size 64 --model_type itransformer
python train.py --symbols GLD AAPL NVDA     # multi-ticker training
python train.py --symbols GLD --model_type cnn --lr 0.0001 --min_freq 10
python train.py --symbols GLD --walk-forward                        # walk-forward evaluation
python train.py --symbols GLD --walk-forward --wf-start-date 2026-01-01 --epochs 20
```

Key flags: `--symbols` (one or more tickers), `--window` (default 21 ≈ 1 month), `--train_val_ratio` (default 0.9), `--test_ratio` (default 0.1), `--model_type` (`itransformer`/`cnn`), `--min_freq` (default 5), `--batch_size` (default 32), `--epochs` (default 10).

`llm_sentiment` is encoded numerically as `sent_num` (`bullish=1, mixed=0.5, neutral=0, bearish=-1`) and included in `FEATURES`.

`FEATURES` = `open, high, low, close, volume, previous_return, volatility, bullish, bearish, bull_ratio, message_volume, close_lag, sent_num, pm_upside_mean, pm_downside_mean, pm_divergence, net_ip_signal`.

Each run saves to `models/experiment_N/`: weights `.pth`, `scaler.joblib` (single-ticker) or `scalers.joblib` (multi-ticker), `mlb_themes.joblib`, `mlb_mentions.joblib`, `pca.joblib`, configs `.json`, arguments `.json`, loss plot `.png`. For multi-ticker runs, `tickers.json` lists the training tickers. The exact CLI command is printed at the start of each run for reproducibility.

**Walk-forward evaluation (`--walk-forward`)** — single-ticker only. For each Friday on or after `--wf-start-date` (default `2026-03-01`), trains a fresh model on all data up to that Friday, then does a single forward pass on the following week to record a prediction. No per-epoch validation — the model trains straight through, then evaluates once at the end of each fold. Outputs:
- `walk_forward_results.csv` — columns: `week_start, date, pred_return, actual_return, hl_range, last_close`
- `walk_forward_plot.png` — actual return (black line + HL band) vs predicted return (red scatter), with aggregate MAE / direction accuracy / correlation in the title

### Evaluation (`evaluate.ipynb`)
Loads a saved experiment, runs **MC Dropout** probabilistic inference on train and val splits, prints MAE/RMSE/correlation/direction-accuracy, and plots results with Friday dates on the x-axis. Set `MODEL_DIR` and `SYMBOL` at the top of the notebook.

**Inference:** `run_inference(ds, model, n_mc=N_MC)` keeps `model.train()` active to enable dropout, runs `n_mc` forward passes, and returns:
- `pred_mean` — mean predicted weekly return (decimal) across MC samples
- `pred_std` — MC Dropout std (model uncertainty) in return space
- `dates` — Friday dates as a DatetimeIndex

**Metrics:** MAE and RMSE in percentage points, Pearson correlation, and direction accuracy (% of weeks where sign of prediction matches sign of actual return).

**Plot:** each subplot shows four layers:
- Black line — actual weekly return (`y_raw * 100`)
- Black shaded band — actual intra-week HL range as % of reference close (`y_raw_std / last_closes * 100`), centred on the return
- Red scatter — predicted return (%)
- Red shaded band — predicted ±1σ MC Dropout uncertainty
- Zero-line at y=0

Loads `scaler.joblib`, `mlb_themes.joblib`, `mlb_mentions.joblib`, `pca.joblib` from the experiment directory. Uses `SENT_MAP` and `FEATURES` imported directly from `train.py`.

## Environment
No API keys required for OHLCV data (yfinance). `.env` file is no longer needed unless other Alpha Vantage integrations are in use.

## Dependencies
See `requirements.txt`. Key packages: `cloudscraper`, `requests`, `yfinance`, `lxml`, `pandas`, `pandas-market-calendars`, `numpy`, `torch`, `sentence-transformers>=2.7.0`, `scikit-learn`, `openai`, `tqdm`, `matplotlib`, `fastapi`, `uvicorn`, `plotly`.

Virtual environment: `.venv/` (Python 3.14)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```