import ast
from collections import Counter, defaultdict
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, MultiLabelBinarizer
from torch.utils.data import Dataset


PM_COLS = [f'pm_up{i}' for i in range(1, 5)] + [f'pm_dn{i}' for i in range(1, 5)]


def _filter_by_freq(lists: list, train_end: int, min_freq: int) -> list:
    """Drop labels that appear fewer than min_freq times in the train portion."""
    counts = Counter(label for row in lists[:train_end] for label in row)
    valid = {label for label, cnt in counts.items() if cnt >= min_freq}
    return [[label for label in row if label in valid] for row in lists]


def _parse_list_col(series: pd.Series) -> list:
    """Parse a column of stringified Python lists into a list of lists."""
    result = []
    for val in series:
        if pd.isna(val) or str(val).strip() in ('', '[]'):
            result.append([])
            continue
        try:
            parsed = ast.literal_eval(str(val))
            result.append([str(x).strip() for x in parsed] if isinstance(parsed, list) else [])
        except Exception:
            result.append([])
    return result


class FridayForecastDataset(Dataset):
    """
    One sample per week: X = `window` rows ending before the week starts,
    y = mean scaled close across all available days in that week (Mon–Fri).

    Pass `embeddings`, `scaler`, `mlb_themes`, `mlb_mentions` from the train
    split to val/test to ensure consistent scaling and vocabulary.
    Unknown categories in val/test are silently ignored by MultiLabelBinarizer.
    """
    def __init__(self, df: pd.DataFrame, features: List[str], window: int = 21,
                 split: str = 'train', train_val_ratio: float = 0.97,
                 test_ratio: float = 0.1, model_name: str = 'paraphrase-MiniLM-L3-v2',
                 embeddings: np.ndarray = None, scaler: StandardScaler = None,
                 mlb_themes: MultiLabelBinarizer = None,
                 mlb_mentions: MultiLabelBinarizer = None,
                 min_freq: int = 5,
                 pca: PCA = None,
                 n_pca_components: int = 32,
                 cutoff_date: Optional[pd.Timestamp] = None):
        assert isinstance(df.index, pd.DatetimeIndex)
        assert 'close' in features
        assert split in ('train', 'val', 'test')

        self.features_list = features
        self.close_idx = features.index('close')

        # ISO week → row indices mapping
        iso = df.index.isocalendar()
        week_to_idxs: dict = defaultdict(list)
        for i, (yr, wk) in enumerate(zip(iso.year.to_numpy(), iso.week.to_numpy())):
            week_to_idxs[(int(yr), int(wk))].append(i)

        dow = df.index.to_series().dt.dayofweek.to_numpy()
        all_friday_idxs = [i for i, d in enumerate(dow) if d == 4]

        if cutoff_date is not None:
            cutoff_ts = pd.Timestamp(cutoff_date)
            train_end = int(df.index.searchsorted(cutoff_ts))
            target_idxs = (
                [i for i in all_friday_idxs if df.index[i] < cutoff_ts]
                if split == 'train'
                else [i for i in all_friday_idxs if df.index[i] >= cutoff_ts]
            )
        else:
            n_total     = len(all_friday_idxs)
            n_test      = int(n_total * test_ratio)
            n_train_val = n_total - n_test
            n_train     = int(n_train_val * train_val_ratio)

            target_idxs = {
                'train': all_friday_idxs[:n_train],
                'val':   all_friday_idxs[n_train:n_train_val],
                'test':  all_friday_idxs[n_train_val:],
            }[split]

            # train_end is the row cutoff for fitting scalers/MLBs
            train_end = all_friday_idxs[n_train - 1] + 1 if n_train > 0 else 1

        # ── Numerical features ────────────────────────────────────────────────
        close_valid = df['close'].notna().to_numpy()
        feature_vals = df.reindex(columns=features).fillna(0.0).values.astype(np.float32)

        # ── OHLCV validity mask (1 = observed, 0 = imputed zero) ─────────────
        _ohlcv_cols = [c for c in ['open', 'high', 'low', 'close', 'volume'] if c in df.columns]
        ohlcv_mask = df[_ohlcv_cols].notna().values.astype(np.float32)
        self.n_ohlcv_mask = ohlcv_mask.shape[1]

        # ── Polymarket validity mask (1 = observed, 0 = missing/imputed) ─────
        pm_mask = df.reindex(columns=PM_COLS).notna().values.astype(np.float32)
        self.n_pm_mask = pm_mask.shape[1]  # always 8

        if scaler is not None:
            self.scaler = scaler
        else:
            self.scaler = StandardScaler()
            self.scaler.fit(feature_vals[:train_end])
        scaled = self.scaler.transform(feature_vals)

        # ── SBERT embeddings ─────────────────────────────────────────────────
        if embeddings is None:
            sbert = SentenceTransformer(model_name)
            print(f"Generating SBERT embeddings for {len(df)} rows...")
            embeddings = sbert.encode(
                df['llm_summary'].fillna('').tolist(),
                show_progress_bar=True, convert_to_tensor=False
            ).astype(np.float32)

        # ── PCA compression of SBERT embeddings (384 → n_pca_components) ────
        if pca is not None:
            self.pca = pca
        else:
            self.pca = PCA(n_components=n_pca_components)
            self.pca.fit(embeddings[:train_end])
        embeddings = self.pca.transform(embeddings).astype(np.float32)

        # ── Categorical OHE: llm_themes + llm_notable_mentions ───────────────
        themes_list   = _parse_list_col(df['llm_themes'])
        mentions_list = _parse_list_col(df['llm_notable_mentions'])

        if mlb_themes is None and min_freq > 1:
            themes_list   = _filter_by_freq(themes_list,   train_end, min_freq)
            mentions_list = _filter_by_freq(mentions_list, train_end, min_freq)

        if mlb_themes is not None:
            self.mlb_themes = mlb_themes
        else:
            self.mlb_themes = MultiLabelBinarizer()
            self.mlb_themes.fit(themes_list[:train_end])

        if mlb_mentions is not None:
            self.mlb_mentions = mlb_mentions
        else:
            self.mlb_mentions = MultiLabelBinarizer()
            self.mlb_mentions.fit(mentions_list[:train_end])

        themes_ohe   = self.mlb_themes.transform(themes_list).astype(np.float32)
        mentions_ohe = self.mlb_mentions.transform(mentions_list).astype(np.float32)
        ohe = np.hstack([themes_ohe, mentions_ohe])

        print(f"  OHE dims — themes: {themes_ohe.shape[1]}, "
              f"mentions: {mentions_ohe.shape[1]}, "
              f"ohlcv_mask: {ohlcv_mask.shape[1]}, "
              f"pm_mask: {pm_mask.shape[1]}")

        # ── Build samples ─────────────────────────────────────────────────────
        high_vals = df['high'].fillna(0.0).values.astype(np.float32)
        low_vals  = df['low'].fillna(0.0).values.astype(np.float32)

        xs, ys, ys_raw, ys_raw_price, ys_raw_std, last_closes, dates = [], [], [], [], [], [], []
        first_win_start = None
        last_fri_row = None
        for fri_idx in target_idxs:
            fri_date = df.index[fri_idx]
            iso_fri = fri_date.isocalendar()
            week_idxs = week_to_idxs[(int(iso_fri.year), int(iso_fri.week))]
            mon_idx = week_idxs[0]

            if mon_idx < window:
                continue

            trading_idxs = [i for i in week_idxs if close_valid[i]]
            if not trading_idxs:
                continue

            # Last valid close before the window (denominator for weekly return)
            ref_close = 0.0
            for ref_i in range(mon_idx - 1, max(mon_idx - window - 5, -1), -1):
                v = feature_vals[ref_i, self.close_idx]
                if v > 0:
                    ref_close = v
                    break
            if ref_close <= 0:
                continue

            raw_closes = feature_vals[trading_idxs, self.close_idx]
            weekly_return = float(raw_closes.mean() / ref_close - 1)

            x_num     = scaled[mon_idx - window: mon_idx]
            x_mask    = ohlcv_mask[mon_idx - window: mon_idx]
            x_pm_mask = pm_mask[mon_idx - window: mon_idx]
            x_emb     = embeddings[mon_idx - window: mon_idx]
            x_ohe     = ohe[mon_idx - window: mon_idx]
            xs.append(np.hstack([x_num, x_mask, x_pm_mask, x_emb, x_ohe]))

            ys.append(weekly_return)
            ys_raw.append(weekly_return)
            ys_raw_price.append(float(raw_closes.mean()))
            last_closes.append(ref_close)
            ys_raw_std.append(float(high_vals[trading_idxs].max() - low_vals[trading_idxs].min()))
            dates.append(fri_date)

            if first_win_start is None:
                first_win_start = mon_idx - window
            last_fri_row = fri_idx

        self.x = np.array(xs, dtype=np.float32)
        self.y = np.array(ys, dtype=np.float32)
        self.dates = dates
        self.n_variates = self.x.shape[2] if len(xs) > 0 else 0

        self.train_df = (
            df.iloc[first_win_start: last_fri_row + 1].copy()
            if first_win_start is not None else df.iloc[0:0].copy()
        )
        self.y_raw = pd.Series(
            ys_raw, index=pd.DatetimeIndex(dates), name='weekly_return'
        )
        self.y_raw_price = pd.Series(
            ys_raw_price, index=pd.DatetimeIndex(dates), name='weekly_mean_close'
        )
        self.last_closes = pd.Series(
            last_closes, index=pd.DatetimeIndex(dates), name='last_close_before_week'
        )
        self.y_raw_std = pd.Series(
            ys_raw_std, index=pd.DatetimeIndex(dates), name='weekly_high_low_range'
        )

        if dates:
            print(f"  [{split}] {len(dates)} weeks  "
                  f"({dates[0].date()} → {dates[-1].date()})")

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return torch.tensor(self.x[idx]), torch.tensor(self.y[idx]), str(self.dates[idx].date())

    def inverse_transform_close(self, scaled_vals: np.ndarray) -> np.ndarray:
        dummy = np.zeros((len(scaled_vals), len(self.features_list)), dtype=np.float32)
        dummy[:, self.close_idx] = scaled_vals
        return self.scaler.inverse_transform(dummy)[:, self.close_idx]

    def inverse_scale_close(self, scaled_std: np.ndarray) -> np.ndarray:
        """Scale-only inverse for std/spread values (no shift, just multiply by range)."""
        return (self.inverse_transform_close(scaled_std)
                - self.inverse_transform_close(np.zeros_like(scaled_std)))


class MultiTickerFridayForecastDataset(Dataset):
    """
    Multi-ticker weekly forecast dataset. Each ticker is split into train/val/test
    independently. A ticker one-hot feature is appended to every timestep so the
    model can distinguish tickers.

    Per-ticker StandardScalers are fitted on each ticker's own training rows.
    MLBs for themes/mentions are fitted on all tickers' training rows combined.

    For split='test', set test_ticker to restrict output to a single ticker.
    Pass scalers, mlb_themes, mlb_mentions from the train split to val/test.
    """

    def __init__(
        self,
        ticker_dfs: Dict[str, pd.DataFrame],
        features: List[str],
        window: int = 21,
        split: str = 'train',
        train_val_ratio: float = 0.9,
        test_ratio: float = 0.1,
        model_name: str = 'paraphrase-MiniLM-L3-v2',
        ticker_embeddings: Optional[Dict[str, np.ndarray]] = None,
        scalers: Optional[Dict[str, StandardScaler]] = None,
        mlb_themes: Optional[MultiLabelBinarizer] = None,
        mlb_mentions: Optional[MultiLabelBinarizer] = None,
        min_freq: int = 5,
        test_ticker: Optional[str] = None,
        pca: Optional[PCA] = None,
        n_pca_components: int = 32,
    ):
        assert split in ('train', 'val', 'test')
        assert 'close' in features

        self.features_list = features
        self.close_idx = features.index('close')
        self.tickers = sorted(ticker_dfs.keys())
        self.n_tickers = len(self.tickers)
        self.ticker_to_idx = {t: i for i, t in enumerate(self.tickers)}

        # ── Per-ticker week splits ────────────────────────────────────────────
        ticker_meta: dict = {}
        for ticker, df in ticker_dfs.items():
            assert isinstance(df.index, pd.DatetimeIndex), \
                f"{ticker}: DataFrame index must be a DatetimeIndex"

            iso = df.index.isocalendar()
            week_to_idxs: dict = defaultdict(list)
            for i, (yr, wk) in enumerate(zip(iso.year.to_numpy(), iso.week.to_numpy())):
                week_to_idxs[(int(yr), int(wk))].append(i)

            dow = df.index.to_series().dt.dayofweek.to_numpy()
            all_fri = [i for i, d in enumerate(dow) if d == 4]

            n_total     = len(all_fri)
            n_test      = int(n_total * test_ratio)
            n_train_val = n_total - n_test
            n_train     = int(n_train_val * train_val_ratio)

            train_end = all_fri[n_train - 1] + 1 if n_train > 0 else 1

            ticker_meta[ticker] = {
                'week_to_idxs': week_to_idxs,
                'train_end':    train_end,
                'target_idxs':  {
                    'train': all_fri[:n_train],
                    'val':   all_fri[n_train:n_train_val],
                    'test':  all_fri[n_train_val:],
                }[split],
            }

        # ── SBERT embeddings (one array per ticker) ───────────────────────────
        if ticker_embeddings is None:
            sbert = SentenceTransformer(model_name)
            ticker_embeddings = {}
            for ticker, df in ticker_dfs.items():
                print(f'Generating SBERT embeddings for {ticker} ({len(df)} rows)...')
                ticker_embeddings[ticker] = sbert.encode(
                    df['llm_summary'].fillna('').tolist(),
                    show_progress_bar=True, convert_to_tensor=False,
                ).astype(np.float32)
        # ── PCA compression of SBERT embeddings (384 → n_pca_components) ────
        if pca is not None:
            self.pca = pca
        else:
            train_embs = np.vstack([
                ticker_embeddings[t][:ticker_meta[t]['train_end']]
                for t in self.tickers
            ])
            self.pca = PCA(n_components=n_pca_components)
            self.pca.fit(train_embs)
        ticker_embeddings = {
            t: self.pca.transform(emb).astype(np.float32)
            for t, emb in ticker_embeddings.items()
        }
        self.ticker_embeddings = ticker_embeddings

        # ── Per-ticker StandardScalers ──────────────────────────────────────────
        if scalers is not None:
            self.scalers = scalers
        else:
            self.scalers = {}
            for ticker, df in ticker_dfs.items():
                train_end = ticker_meta[ticker]['train_end']
                feat_vals = df.reindex(columns=features).fillna(0.0).values.astype(np.float32)
                sc = StandardScaler()
                sc.fit(feat_vals[:train_end])
                self.scalers[ticker] = sc

        # ── OHE: collect raw lists per ticker for transform ───────────────────
        ticker_themes_lists:   Dict[str, list] = {}
        ticker_mentions_lists: Dict[str, list] = {}
        for ticker, df in ticker_dfs.items():
            ticker_themes_lists[ticker]   = _parse_list_col(df['llm_themes'])
            ticker_mentions_lists[ticker] = _parse_list_col(df['llm_notable_mentions'])

        if mlb_themes is not None:
            self.mlb_themes   = mlb_themes
            self.mlb_mentions = mlb_mentions
        else:
            # Combine all training rows across tickers to fit shared MLBs
            all_train_themes:   list = []
            all_train_mentions: list = []
            for ticker in self.tickers:
                train_end = ticker_meta[ticker]['train_end']
                all_train_themes.extend(ticker_themes_lists[ticker][:train_end])
                all_train_mentions.extend(ticker_mentions_lists[ticker][:train_end])

            if min_freq > 1:
                valid_t = {l for l, c in Counter(
                    label for row in all_train_themes for label in row
                ).items() if c >= min_freq}
                valid_m = {l for l, c in Counter(
                    label for row in all_train_mentions for label in row
                ).items() if c >= min_freq}
                all_train_themes   = [[l for l in row if l in valid_t] for row in all_train_themes]
                all_train_mentions = [[l for l in row if l in valid_m] for row in all_train_mentions]
                for ticker in self.tickers:
                    ticker_themes_lists[ticker]   = [[l for l in row if l in valid_t]
                                                     for row in ticker_themes_lists[ticker]]
                    ticker_mentions_lists[ticker] = [[l for l in row if l in valid_m]
                                                     for row in ticker_mentions_lists[ticker]]

            self.mlb_themes = MultiLabelBinarizer()
            self.mlb_themes.fit(all_train_themes)
            self.mlb_mentions = MultiLabelBinarizer()
            self.mlb_mentions.fit(all_train_mentions)

        # ── Build samples ─────────────────────────────────────────────────────
        _ohlcv_cols = [c for c in ['open', 'high', 'low', 'close', 'volume']
                       if c in next(iter(ticker_dfs.values())).columns]
        self.n_ohlcv_mask = len(_ohlcv_cols)
        self.n_pm_mask = len(PM_COLS)  # always 8

        xs, ys, ys_raw, ys_raw_price, ys_raw_std, last_closes, dates, ticker_labels = [], [], [], [], [], [], [], []

        for ticker, df in ticker_dfs.items():
            if test_ticker is not None and ticker != test_ticker:
                continue

            meta         = ticker_meta[ticker]
            week_to_idxs = meta['week_to_idxs']
            target_idxs  = meta['target_idxs']

            feat_vals   = df.reindex(columns=features).fillna(0.0).values.astype(np.float32)
            scaled      = self.scalers[ticker].transform(feat_vals)
            close_valid = df['close'].notna().to_numpy()
            ohlcv_mask  = df[_ohlcv_cols].notna().values.astype(np.float32)
            pm_mask     = df.reindex(columns=PM_COLS).notna().values.astype(np.float32)
            embeddings  = ticker_embeddings[ticker]
            high_vals   = df['high'].fillna(0.0).values.astype(np.float32)
            low_vals    = df['low'].fillna(0.0).values.astype(np.float32)

            themes_ohe   = self.mlb_themes.transform(ticker_themes_lists[ticker]).astype(np.float32)
            mentions_ohe = self.mlb_mentions.transform(ticker_mentions_lists[ticker]).astype(np.float32)
            ohe = np.hstack([themes_ohe, mentions_ohe])

            # Ticker one-hot broadcast over the window dimension
            ticker_ohe      = np.zeros(self.n_tickers, dtype=np.float32)
            ticker_ohe[self.ticker_to_idx[ticker]] = 1.0
            ticker_ohe_block = np.tile(ticker_ohe, (window, 1))  # (window, n_tickers)

            ticker_sample_count = 0
            ticker_dates = []
            for fri_idx in target_idxs:
                fri_date  = df.index[fri_idx]
                iso_fri   = fri_date.isocalendar()
                week_idxs = week_to_idxs[(int(iso_fri.year), int(iso_fri.week))]
                mon_idx   = week_idxs[0]

                if mon_idx < window:
                    continue

                trading_idxs = [i for i in week_idxs if close_valid[i]]
                if not trading_idxs:
                    continue

                ref_close = 0.0
                for ref_i in range(mon_idx - 1, max(mon_idx - window - 5, -1), -1):
                    v = feat_vals[ref_i, self.close_idx]
                    if v > 0:
                        ref_close = v
                        break
                if ref_close <= 0:
                    continue

                raw_closes = feat_vals[trading_idxs, self.close_idx]
                weekly_return = float(raw_closes.mean() / ref_close - 1)

                x_num     = scaled[mon_idx - window: mon_idx]
                x_mask    = ohlcv_mask[mon_idx - window: mon_idx]
                x_pm_mask = pm_mask[mon_idx - window: mon_idx]
                x_emb     = embeddings[mon_idx - window: mon_idx]
                x_ohe     = ohe[mon_idx - window: mon_idx]
                xs.append(np.hstack([x_num, x_mask, x_pm_mask, x_emb, x_ohe, ticker_ohe_block]))

                ys.append(weekly_return)
                ys_raw.append(weekly_return)
                ys_raw_price.append(float(raw_closes.mean()))
                last_closes.append(ref_close)
                ys_raw_std.append(float(high_vals[trading_idxs].max() - low_vals[trading_idxs].min()))
                dates.append(fri_date)
                ticker_labels.append(ticker)
                ticker_dates.append(fri_date)
                ticker_sample_count += 1

            if ticker_dates:
                print(f"  [{split}] {ticker}: {ticker_sample_count} weeks  "
                      f"({ticker_dates[0].date()} → {ticker_dates[-1].date()})")

        self.x             = np.array(xs, dtype=np.float32)
        self.y             = np.array(ys, dtype=np.float32)
        self.dates         = dates
        self.ticker_labels = ticker_labels
        self.n_variates    = self.x.shape[2] if len(xs) > 0 else 0

        self.y_raw = pd.Series(
            ys_raw, index=pd.DatetimeIndex(dates), name='weekly_return'
        )
        self.y_raw_price = pd.Series(
            ys_raw_price, index=pd.DatetimeIndex(dates), name='weekly_mean_close'
        )
        self.last_closes = pd.Series(
            last_closes, index=pd.DatetimeIndex(dates), name='last_close_before_week'
        )
        self.y_raw_std = pd.Series(
            ys_raw_std, index=pd.DatetimeIndex(dates), name='weekly_high_low_range'
        )

        # Expose the active ticker's scaler for backward-compat with evaluate.ipynb
        active = test_ticker if test_ticker else (self.tickers[0] if self.tickers else None)
        self.scaler = self.scalers.get(active) if active else None

        if dates:
            unique_tickers = sorted(set(ticker_labels))
            print(f"  [{split}] Total: {len(dates)} weeks across "
                  f"{len(unique_tickers)} ticker(s): {unique_tickers}")

        ohe_dims = (
            self.mlb_themes.classes_.shape[0],
            self.mlb_mentions.classes_.shape[0],
            self.n_ohlcv_mask,
        )
        print(f"  OHE dims — themes: {ohe_dims[0]}, "
              f"mentions: {ohe_dims[1]}, "
              f"ohlcv_mask: {ohe_dims[2]}, "
              f"pm_mask: {self.n_pm_mask}, "
              f"ticker_ohe: {self.n_tickers}")

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.x[idx]),
            torch.tensor(self.y[idx]),
            str(self.dates[idx].date()),
        )

    def inverse_transform_close(
        self, scaled_vals: np.ndarray, ticker: Optional[str] = None
    ) -> np.ndarray:
        """Inverse-transform close predictions using the specified ticker's scaler."""
        if ticker is None:
            if len(self.scalers) == 1:
                ticker = next(iter(self.scalers))
            else:
                raise ValueError(
                    "Pass ticker= when calling inverse_transform_close on a multi-ticker dataset"
                )
        sc = self.scalers[ticker]
        dummy = np.zeros((len(scaled_vals), len(self.features_list)), dtype=np.float32)
        dummy[:, self.close_idx] = scaled_vals
        return sc.inverse_transform(dummy)[:, self.close_idx]

    def inverse_scale_close(
        self, scaled_std: np.ndarray, ticker: Optional[str] = None
    ) -> np.ndarray:
        """Scale-only inverse for std/spread values (no shift)."""
        return (self.inverse_transform_close(scaled_std, ticker)
                - self.inverse_transform_close(np.zeros_like(scaled_std), ticker))
