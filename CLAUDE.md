# market-analysis

A financial data collection and ML pipeline that pulls social sentiment (StockTwits) and stock OHLCV data (yfinance) for downstream modelling.

## Architecture

```
[Fetch]
  datafetcher_stocktwits.py    # StockTwits tweets + sentiment → data/stocktwits_{symbol}.csv
  datafetcher_polymarket.py    # Polymarket monthly price-hit timeseries → data/polymarket_{symbol}.csv
  ticker_import.py             # yfinance OHLCV → DataFrame

[Preprocess]
  preprocessing.py             # Joins tweets + OHLCV, aggregates daily → data/preprocessed_{symbol}.csv
  sentiment_llm.py             # LLM-based daily sentiment analysis via LM Studio → data/*_llm.csv

[Pipeline]
  analyze_pipeline.py          # End-to-end: preprocess + LLM sentiment → data/{symbol}_analyzed.csv
                               # --add-polymarket appends pm_up_{strike} / pm_dn_{strike} columns
                               # --update runs full incremental refresh (StockTwits → LLM → Polymarket)

[Visualization]
  sentiment_plots.py           # Interactive Plotly dashboard: price/sentiment/Polymarket views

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

## Data Sources

### Polymarket (`datafetcher_polymarket.py`)
Fetches monthly "what-price-will-{ticker}-hit-in-{month}-{year}" event timeseries from the Polymarket CLOB and Gamma APIs.

**Ticker mapping:** `GLD→xauusd`, `SLV→xagusd`, `XLE→wti`, `BNO→wti`; stock tickers use lowercase directly (e.g. `NVDA→nvda`). Commodities have data from April 2026; stocks from November 2025.

**Market types:** "reach" / "(HIGH)" questions → UP markets; "dip to" / "(LOW)" questions → DOWN markets.

**`fetch_ticker_history(ticker)`** — iterates over all monthly slugs from the start date to the current month, concatenates timeseries into one DataFrame, and saves to `data/polymarket_{ticker}.csv`. Incremental: skips past months already saved; only re-fetches the current open month from its latest saved timestamp. Deduplicates on `(timestamp, token_id)`.

**CLOB API constraint:** max 10-day window per request — queries are chunked automatically. 400 responses (expired markets) are silently skipped.

**`outcome` column is always "Yes"** — this is the Yes token being tracked (P(event occurs)), not a resolved outcome. Price = implied probability that the strike is hit.

Output: `data/polymarket_{ticker}.csv` with columns `timestamp, price, event_slug, market_slug, question, outcome, token_id, ...`

```bash
python datafetcher_polymarket.py --ticker GLD          # fetch/update GLD (xauusd)
python datafetcher_polymarket.py --ticker NVDA         # fetch/update NVDA
python datafetcher_polymarket.py --ticker GLD --no-save  # dry run
```

### StockTwits (`datafetcher_stocktwits.py`)
Fetches tweets and sentiment labels for a given ticker from `api.stocktwits.com/api/2/streams/symbol/{symbol}.json`.

**Rate-limit workaround:** Uses `cloudscraper` with browser-mimicking headers (Firefox UA, full Accept/* stack) to bypass Cloudflare bot detection. Also supports rotating multiple access tokens via the `access_token` list.

Two fetch modes controlled by `--method`:
- `new` — fetches forward from the most recent saved message (incremental update). New rows are buffered in memory, sorted, deduplicated, then prepended to the existing CSV — the existing rows are never re-sorted.
- `old` — fetches backward through history from the oldest saved message, streaming rows directly to disk.

Output: `data/stocktwits_{symbol}.csv` with columns `symbol, message, sentiment, datetime, user, message_id`. The `data/` folder is created automatically if missing. The script is resumable — it reads the anchor `message_id` from the CSV and picks up where it left off. If the CSV exists but has no data rows, it restarts from scratch.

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

- **`clean_tweet_table(trading_hours_only=False)`** — reads `data/stocktwits_{ticker}.csv`, deduplicates, strips URLs via vectorised `.str.replace()`. With `trading_hours_only=True`, further filters to NYSE trading days and 9:30–16:00 ET only.
- **`process_daily_data`** — aggregates per day: concatenates all messages into one text blob, counts Bullish/Bearish sentiment, computes `bull_ratio` and `message_volume` (total message count), then left-joins with OHLCV data from yfinance. Forward-fills OHLCV columns for non-trading days. Also joins `get_earnings_features` output (earnings window flags).

Output columns: OHLCV fields + `text`, `bullish`, `bearish`, `bull_ratio`, `message_volume`, `close_lag`, `days_to_earnings`, `eps_estimate`, `eps_surprise_prev`. Index is the date.

```bash
python preprocessing.py --symbol AAPL                            # aggregate all hours
python preprocessing.py --symbol AAPL --trading-hours-only       # NYSE hours only
python preprocessing.py --symbol AAPL --output data/aapl.csv    # custom output path
```

## LLM Sentiment Analysis (`sentiment_llm.py`)
`SentimentAnalyzer` class sends each day's aggregated tweet text to a local LLM running in LM Studio (OpenAI-compatible API at `http://localhost:1234/v1`).

**Chunking:** If a day's text exceeds the token budget, it is split into word-boundary chunks, each chunk is summarised independently, and the partial summaries are synthesised into a final consolidated output. If the synthesis input is itself too long, synthesis recurses until it fits. Chunk size is derived from `--context-tokens` and `--chars-per-token` (default 3.0 — conservative for financial text with tickers and symbols).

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

Key flags: `--base-url` (default `http://127.0.0.1:1234/v1`), `--model` (match the name shown in LM Studio), `--context-tokens` (default 4096), `--chars-per-token` (default 3.0; lower = more conservative chunking).

Progress is printed live — each row logs `date  [sentiment]  summary` as it completes.

## End-to-End Pipeline (`analyze_pipeline.py`)
Runs preprocessing and LLM sentiment analysis in one shot, writing results directly to a single output CSV.

**Crash-safe:** every processed row is appended to the output CSV immediately. On restart, already-present dates are skipped — the output file is its own checkpoint. On interrupt or crash, the output is automatically sorted by date before exit. Use `--force` to wipe and reprocess from scratch.

**Boundary handling:** the oldest date is always skipped (likely an incomplete backfill). The newest date is always re-analyzed on every run — it is removed from the existing output first so that any new messages that arrived since the last run are reflected in the counts and LLM summary.

**Processing order:** newest dates are processed first so the most recent data is available quickly on incremental runs.

**Date diffing:** on each run, compares dates in `stocktwits_{symbol}.csv` against the existing output and reports new dates as newer, older, or gap-filling. The final output is always sorted by date.

Output: `data/{symbol}_analyzed.csv` — all OHLCV + sentiment columns plus `message_volume`, `days_to_earnings`, `eps_estimate`, `eps_surprise_prev`, `llm_sentiment`, `llm_summary`, `llm_themes`, `llm_notable_mentions`. The raw `text` column is excluded.

```bash
python analyze_pipeline.py --symbol GLD
python analyze_pipeline.py --symbol GLD --trading-hours-only --context-tokens 8192
python analyze_pipeline.py --symbol GLD --force          # reprocess everything
python analyze_pipeline.py --symbol GLD --add-volume     # backfill message_volume into existing CSV
python analyze_pipeline.py --symbol GLD --add-earnings   # backfill earnings features into existing CSV
python analyze_pipeline.py --symbol GLD --add-polymarket # backfill Polymarket features into existing CSV
python analyze_pipeline.py --symbol GLD --update         # full incremental refresh (see below)
```

**`add_polymarket_features`** reads `data/polymarket_{symbol}.csv` and appends one column per strike to the analyzed CSV:
- `pm_up_{strike}` — daily-averaged implied probability for UP (reach/HIGH) markets at that strike
- `pm_dn_{strike}` — daily-averaged implied probability for DOWN (dip/LOW) markets at that strike

Strike values come from the dollar amount in each market's question title (e.g. `pm_up_3000`, `pm_dn_2800`). All existing `pm_*` columns are dropped and rebuilt from scratch on every run.

**`update_all` (`--update`)** — full incremental refresh in four steps:
1. Fetch new StockTwits messages (`method="new"`)
2. Run LLM sentiment analysis on new dates only
3. Fetch Polymarket timeseries (incremental — skips closed months already saved)
4. Rebuild all `pm_up_*` / `pm_dn_*` columns in the analyzed CSV

## Visualization (`sentiment_plots.py`)
Interactive Plotly dashboard with five views switchable via buttons. Load by running the script directly.

**Views:**
1. **Price & Sentiment** — candlestick + daily sentiment background bars (green/red/amber/grey) + message volume on secondary y-axis. Hover shows the LLM summary for each day.
2. **Lag Correlation** — bar chart of Pearson correlation between message volume / LLM sentiment and returns at lags −7 to +7 days.
3. **Return by Sentiment** — box plots of next-day returns grouped by LLM sentiment label.
4. **Rolling Correlation** — 60-day rolling correlation between message volume and return, overlaid on close price.
5. **Polymarket** *(shown only when pm_* columns exist)* — green filled area for mean upside implied probability, red filled area (mirrored below zero) for mean downside implied probability, on a secondary y-axis scaled [−1, 1].

Configure the ticker by setting `ticker = "GLD"` (or any symbol) at the top of the file.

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
```

Key flags: `--symbols` (one or more tickers), `--window` (default 21 ≈ 1 month), `--train_val_ratio` (default 0.9), `--test_ratio` (default 0.1), `--model_type` (`itransformer`/`cnn`), `--min_freq` (default 5), `--batch_size` (default 32), `--epochs` (default 10).

`llm_sentiment` is encoded numerically as `sent_num` (`bullish=1, mixed=0.5, neutral=0, bearish=-1`) and included in `FEATURES`.

`FEATURES` = `open, high, low, close, volume, previous_return, volatility, bullish, bearish, bull_ratio, message_volume, close_lag, sent_num`. Polymarket columns are not in `FEATURES`; they appear only in the validity mask.

Each run saves to `models/experiment_N/`: weights `.pth`, `scaler.joblib` (single-ticker) or `scalers.joblib` (multi-ticker), `mlb_themes.joblib`, `mlb_mentions.joblib`, `pca.joblib`, configs `.json`, arguments `.json`, loss plot `.png`. For multi-ticker runs, `tickers.json` lists the training tickers. The exact CLI command is printed at the start of each run for reproducibility.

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