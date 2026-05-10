# market-analysis

A financial data collection and ML pipeline that pulls social sentiment (StockTwits) and stock OHLCV data (yfinance) for downstream modelling.

## Architecture

```
[Fetch]
  datafetcher_stocktwits.py    # StockTwits tweets + sentiment → data/stocktwits_{symbol}.csv
  ticker_import.py             # yfinance OHLCV → DataFrame

[Preprocess]
  preprocessing.py             # Joins tweets + OHLCV, aggregates daily → data/preprocessed_{symbol}.csv
  sentiment_llm.py             # LLM-based daily sentiment analysis via LM Studio → data/*_llm.csv

[Pipeline]
  analyze_pipeline.py          # End-to-end: preprocess + LLM sentiment → data/{symbol}_analyzed.csv

[Model]
  transformer_models.py        # iTransformer and CNN model architectures
  dataloader.py                # FridayForecastDataset: weekly avg close prediction windows
  train.py                     # Training script → models/experiment_N/
  forecaster.py                # FastAPI inference server (iTransformer)

[Evaluation]
  evaluate.ipynb               # Loads trained model, runs inference, plots actual vs predicted
  EDA.ipynb                    # Exploratory data analysis
```

## Data Sources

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
```

## ML Model

### Architectures (`transformer_models.py`)
- **`iTransformerModel`** — inverted transformer: treats each variate (feature) as a token over the full sequence, capturing cross-variate relationships. Encoder-only with `pred_len=1` output.
- **`CNNModel`** — two Conv1d layers with global average pooling, outputs a scalar.

### Dataset (`dataloader.py`)
**`FridayForecastDataset`** — one sample per week:
- **X** = `window` rows ending before the week starts: numerical features + OHLCV validity mask + SBERT embeddings (`llm_summary` encoded with `paraphrase-MiniLM-L3-v2`, 384-dim) + one-hot encoded `llm_themes` and `llm_notable_mentions`. Shape `(window, n_features + 5 + 384 + n_themes + n_mentions)`. Feature layout per timestep: `[scaled_numerics | ohlcv_mask (5) | sbert_emb (384) | ohe]`.
- **y** = mean scaled `close` across trading days only in that week
- **label** = Friday date string (end of week), returned as third element from `__getitem__`
- ISO week grouping ensures X never leaks within-week data
- Scaler, `mlb_themes`, `mlb_mentions` all fitted on training rows only — pass from train split to val/test for consistent encoding
- `min_freq` (default 5) prunes OHE vocabulary to categories appearing ≥ N times in training data, ignoring unseen val/test categories
- **OHLCV validity mask** — 5 binary columns (`open, high, low, close, volume`) appended after the scaled numerics: 1 = observed trading day, 0 = imputed zero (non-trading day). Allows the model to distinguish real price observations from filled gaps. Exposed as `self.n_ohlcv_mask` (always 5).
- `self.train_df` exposes the raw (unscaled) daily DataFrame for inspection
- `self.y_raw` — weekly mean close Series (original price scale), indexed by Friday date
- `self.y_raw_std` — weekly high-low range (`max(high) - min(low)`) across trading days in the week, original price scale. Series name: `weekly_high_low_range`.
- `inverse_transform_close(scaled_vals)` — inverse-scales a mean prediction (shift + scale)
- `inverse_scale_close(scaled_std)` — inverse-scales a std/spread (scale only, no shift)

### Training (`train.py`)
```bash
python train.py --symbol GLD
python train.py --symbol GLD --window 21 --epochs 50 --batch_size 64 --model_type itransformer
python train.py --symbol GLD --model_type cnn --lr 0.0001 --min_freq 10
```

Key flags: `--window` (default 21 ≈ 1 month), `--train_val_ratio` (default 0.9), `--model_type` (`itransformer`/`cnn`), `--min_freq` (default 5), `--batch_size` (default 32), `--epochs` (default 10).

`llm_sentiment` is encoded numerically as `sent_num` (`bullish=1, mixed=0.5, neutral=0, bearish=-1`) and included in `FEATURES`.

Each run saves to `models/experiment_N/`: weights `.pth`, `scaler.joblib`, `mlb_themes.joblib`, `mlb_mentions.joblib`, configs `.json`, arguments `.json`, loss plot `.png`. The exact CLI command is printed at the start of each run for reproducibility.

### Evaluation (`evaluate.ipynb`)
Loads a saved experiment, runs **MC Dropout** probabilistic inference on train and val splits, prints MAE/RMSE, and plots results with Friday dates on the x-axis. Set `MODEL_DIR` and `SYMBOL` at the top of the notebook.

**Inference:** `run_inference(ds, model, n_mc=100)` keeps `model.train()` active to enable dropout, runs `n_mc` forward passes, and returns:
- `pred_mean` — mean prediction in original price scale
- `pred_std` — MC Dropout std (model uncertainty) in original price scale
- `dates` — Friday dates as a DatetimeIndex

**Plot:** each subplot shows four layers:
- Black line — actual weekly mean close (`y_raw`)
- Black shaded band — actual intra-week high-low range (`y_raw_std`), centred on the mean close
- Red scatter — predicted mean
- Red shaded band — predicted ±1σ MC Dropout uncertainty

Loads `scaler.joblib`, `mlb_themes.joblib`, `mlb_mentions.joblib` from the experiment directory. Falls back to re-fitting MLBs from data if the files don't exist (older experiments). Uses `SENT_MAP` and `FEATURES` imported directly from `train.py`.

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
