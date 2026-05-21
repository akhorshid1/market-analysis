import argparse
import json
import os

import joblib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from copy import deepcopy
from sentence_transformers import SentenceTransformer
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataloader import FridayForecastDataset, MultiTickerFridayForecastDataset
from transformer_models import iTransformerModel, CNNModel

FEATURES = [
    'open', 'high', 'low', 'close', 'volume',
    'previous_return', 'volatility',
    'bullish', 'bearish', 'bull_ratio', 'message_volume', 'close_lag',
    'sent_num',
    'pm_upside_mean', 'pm_downside_mean', 'pm_divergence', 'net_ip_signal'
]

SENT_MAP = {'bullish': 1, 'mixed': 0.5, 'neutral': 0, 'bearish': -1}


def parse_args():
    parser = argparse.ArgumentParser(description='Train weekly average close price forecaster')
    parser.add_argument('--symbols', type=str, nargs='+', required=True,
                        help='One or more ticker symbols — loads data/{symbol}_analyzed.csv for each')
    parser.add_argument('--test_symbol', type=str, default=None,
                        help='Symbol to evaluate on during test (default: first symbol). '
                             'Only used when building a test-split dataset.')
    parser.add_argument('--config', type=str, default=None,
                        help='Optional JSON config file (overrides CLI defaults)')
    parser.add_argument('--model_type', type=str, default='itransformer',
                        choices=['itransformer', 'cnn'])
    parser.add_argument('--window', type=int, default=21,
                        help='Lookback window in trading days (default: 21 ≈ 1 month)')
    parser.add_argument('--train_val_ratio', type=float, default=0.9,
                        help='Fraction of non-test weeks used for training (default: 0.9)')
    parser.add_argument('--test_ratio', type=float, default=0.1,
                        help='Fraction of weeks held out as test set (default: 0.1)')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--min_freq', type=int, default=5,
                        help='Minimum train occurrences for a theme/mention to be included in OHE')
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--lr', type=float, default=0.0001)
    parser.add_argument('--device', type=str,
                        default='cuda' if torch.cuda.is_available() else
                                'mps' if torch.mps.is_available() else 'cpu')
    parser.add_argument('--model_dir', type=str, default='models')
    parser.add_argument('--walk-forward', action='store_true',
                        help='Walk-forward evaluation: train up to each week, validate on next week')
    parser.add_argument('--wf-start-date', type=str, default='2026-03-01',
                        help='First validation date for walk-forward (default: 2026-03-01)')

    args = parser.parse_args()
    if args.config:
        with open(args.config) as f:
            for k, v in json.load(f).items():
                if k in vars(args):
                    setattr(args, k, v)
    return args


def find_next_experiment_dir(base_dir):
    os.makedirs(base_dir, exist_ok=True)
    i = 0
    while True:
        path = os.path.join(base_dir, f'experiment_{i}')
        if not os.path.exists(path):
            os.makedirs(path)
            return path
        i += 1


def setup_model(dataset, args):
    if args.model_type == 'itransformer':
        configs = {
            'seq_len':    args.window,
            'pred_len':   1,
            'dropout':    args.dropout,
            'use_norm':   True,
            'd_model':    64,
            'n_heads':    8,
            'factor':     1,
            'd_ff':       2048,
            'activation': 'relu',
            'e_layers':   2,
        }
        model = iTransformerModel(configs)
    else:
        configs = {
            'input_size':  dataset.n_variates,
            'output_size': 1,
            'dropout':     args.dropout,
            'num_filters': 64,
            'kernel_size': 3,
        }
        model = CNNModel(configs)

    with open(os.path.join(args.model_dir, f'{args.model_type}_configs.json'), 'w') as f:
        json.dump(configs, f, indent=4)

    return model.to(args.device)


def _predict(model, batch_x):
    return model(batch_x).squeeze(1)


def train_model(model, train_loader, args, val_loader=None):
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    train_losses, val_losses = [], []
    best_val_loss = float('inf')
    best_state = None

    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0.0
        for batch_x, batch_y, _ in tqdm(train_loader, desc=f'Epoch {epoch+1}/{args.epochs} [train]'):
            batch_x, batch_y = batch_x.to(args.device), batch_y.to(args.device)
            pred = _predict(model, batch_x)
            loss = criterion(pred, batch_y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        epoch_loss /= len(train_loader)
        train_losses.append(epoch_loss)

        if val_loader is not None:
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for batch_x, batch_y, _ in tqdm(val_loader, desc=f'Epoch {epoch+1}/{args.epochs} [val]'):
                    batch_x, batch_y = batch_x.to(args.device), batch_y.to(args.device)
                    val_loss += criterion(_predict(model, batch_x), batch_y).item()
            val_loss /= len(val_loader)
            val_losses.append(val_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = deepcopy(model.state_dict())

            print(f'Epoch {epoch+1:>3}  train={epoch_loss:.5f}  val={val_loss:.5f}')
        else:
            best_state = model.state_dict()
            print(f'Epoch {epoch+1:>3}  train={epoch_loss:.5f}')

    return best_state, train_losses, val_losses


def run_walk_forward(df, embeddings, args):
    wf_start = pd.Timestamp(args.wf_start_date)
    val_fridays = [d for d in df.index if d.dayofweek == 4 and d >= wf_start]

    if not val_fridays:
        print(f'No Fridays found on or after {args.wf_start_date}')
        return

    print(f'Walk-forward: {len(val_fridays)} folds '
          f'({val_fridays[0].date()} → {val_fridays[-1].date()})')

    results = []
    for fold_idx, fri in enumerate(val_fridays):
        print(f'\n--- Fold {fold_idx + 1}/{len(val_fridays)}: val week ending {fri.date()} ---')

        mask = df.index <= fri
        df_slice = df[mask]
        emb_slice = embeddings[mask]

        train_ds = FridayForecastDataset(
            df_slice, FEATURES, window=args.window, split='train',
            cutoff_date=fri, embeddings=emb_slice, min_freq=args.min_freq,
        )
        if len(train_ds) == 0:
            print('  Skipping — no training samples')
            continue

        val_ds = FridayForecastDataset(
            df_slice, FEATURES, window=args.window, split='val',
            cutoff_date=fri, embeddings=emb_slice,
            scaler=train_ds.scaler, mlb_themes=train_ds.mlb_themes,
            mlb_mentions=train_ds.mlb_mentions, pca=train_ds.pca,
        )
        if len(val_ds) == 0:
            print('  Skipping — no val sample')
            continue

        model = setup_model(train_ds, args)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
        best_state, _, _ = train_model(model, train_loader, args)
        model.load_state_dict(best_state)
        model.eval()

        with torch.no_grad():
            x, y_true, date_str = val_ds[0]
            pred = model(x.unsqueeze(0).to(args.device)).squeeze().item()

        actual = y_true.item()
        week_start = (fri - pd.Timedelta(days=4)).date()
        direction_ok = (pred > 0) == (actual > 0)
        print(f'  {week_start} → {date_str}  pred={pred * 100:+.2f}%  actual={actual * 100:+.2f}%  '
              f'{"correct" if direction_ok else "wrong"}')
        results.append({
            'week_start':    str(week_start),
            'date':          date_str,
            'pred_return':   pred,
            'actual_return': actual,
            'hl_range':      float(val_ds.y_raw_std.values[0]),
            'last_close':    float(val_ds.last_closes.values[0]),
        })

    if not results:
        print('No results produced.')
        return

    results_df = pd.DataFrame(results)
    out_path = os.path.join(args.model_dir, 'walk_forward_results.csv')
    results_df.to_csv(out_path, index=False)

    preds   = results_df['pred_return'].values
    actuals = results_df['actual_return'].values
    mae     = np.mean(np.abs(preds - actuals)) * 100
    dir_acc = np.mean(np.sign(preds) == np.sign(actuals)) * 100
    corr    = np.corrcoef(preds, actuals)[0, 1] if len(preds) > 1 else float('nan')

    print(f'\n=== Walk-forward results ({len(results)} folds) ===')
    print(f'  MAE:                {mae:.4f}%')
    print(f'  Direction accuracy: {dir_acc:.1f}%')
    print(f'  Correlation:        {corr:.4f}')
    print(f'  Results saved to {out_path}')

    # ── Plot ──────────────────────────────────────────────────────────────────
    dates      = pd.to_datetime(results_df['date'])
    preds_pct  = preds * 100
    actual_pct = actuals * 100
    hl_pct     = results_df['hl_range'].values / results_df['last_close'].values * 100

    MAX_TICKS = 12
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.axhline(0, color='gray', linewidth=0.8, linestyle='--', alpha=0.5)
    ax.plot(dates, actual_pct, color='black', linewidth=1.5, label='actual return', zorder=4)
    ax.fill_between(dates,
                    actual_pct - hl_pct / 2,
                    actual_pct + hl_pct / 2,
                    color='black', alpha=0.12, label='actual ±½ HL range')
    ax.scatter(dates, preds_pct, color='red', s=20, label='predicted return', alpha=0.8, zorder=5)

    step = max(1, len(dates) // MAX_TICKS)
    ax.set_xticks(dates[::step])
    ax.set_xticklabels([d.strftime('%Y-%m-%d') for d in dates[::step]], rotation=45, ha='right')
    ax.set_title(f'Walk-forward — {args.symbols[0]}  '
                 f'(MAE={mae:.2f}%  dir={dir_acc:.0f}%  corr={corr:.3f})')
    ax.set_xlabel('date')
    ax.set_ylabel('weekly return (%)')
    ax.legend(fontsize=9)
    plt.tight_layout()

    plot_path = os.path.join(args.model_dir, 'walk_forward_plot.png')
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f'  Plot saved to {plot_path}')


def main(args):
    args.symbols = [s.upper() for s in args.symbols]
    if args.test_symbol:
        args.test_symbol = args.test_symbol.upper()
        assert args.test_symbol in args.symbols, \
            f"--test_symbol {args.test_symbol} must be in --symbols {args.symbols}"

    args.model_dir = find_next_experiment_dir(args.model_dir)
    with open(os.path.join(args.model_dir, 'arguments.json'), 'w') as f:
        json.dump(vars(args), f, indent=4)

    cmd = " ".join(
        f"--{k} {' '.join(v) if isinstance(v, list) else v}"
        for k, v in vars(args).items()
        if k not in ("config", "model_dir") and v is not None
    )
    print(f"python train.py {cmd}")
    print(f'Device: {args.device}')

    # ── Load all ticker DataFrames ────────────────────────────────────────────
    ticker_dfs = {}
    for symbol in args.symbols:
        data_path = f'data/analyzed/{symbol}.csv'
        df = pd.read_csv(data_path, index_col=0, parse_dates=True)
        df['sent_num'] = df['llm_sentiment'].map(SENT_MAP).fillna(0)
        ticker_dfs[symbol] = df
        print(f'Loaded {len(df)} rows from {data_path}')

    # ── Compute SBERT embeddings once per ticker ──────────────────────────────
    sbert = SentenceTransformer('paraphrase-MiniLM-L3-v2')
    ticker_embeddings = {}
    for symbol, df in ticker_dfs.items():
        print(f'Generating SBERT embeddings for {symbol} ({len(df)} rows)...')
        ticker_embeddings[symbol] = sbert.encode(
            df['llm_summary'].fillna('').tolist(),
            show_progress_bar=True, convert_to_tensor=False,
        ).astype(np.float32)

    # ── Walk-forward mode ─────────────────────────────────────────────────────
    if args.walk_forward:
        if len(args.symbols) != 1:
            raise ValueError('--walk-forward only supports a single symbol')
        symbol = args.symbols[0]
        run_walk_forward(ticker_dfs[symbol], ticker_embeddings[symbol], args)
        return

    # ── Build datasets ────────────────────────────────────────────────────────
    shared = dict(
        features=FEATURES, window=args.window,
        train_val_ratio=args.train_val_ratio, test_ratio=args.test_ratio,
        ticker_embeddings=ticker_embeddings, min_freq=args.min_freq,
    )

    if len(args.symbols) == 1:
        symbol = args.symbols[0]
        df = ticker_dfs[symbol]
        embeddings = ticker_embeddings[symbol]
        train_dataset = FridayForecastDataset(
            df, FEATURES, window=args.window, split='train',
            train_val_ratio=args.train_val_ratio, test_ratio=args.test_ratio,
            embeddings=embeddings, min_freq=args.min_freq,
        )
        val_dataset = FridayForecastDataset(
            df, FEATURES, window=args.window, split='val',
            train_val_ratio=args.train_val_ratio, test_ratio=args.test_ratio,
            embeddings=embeddings, scaler=train_dataset.scaler,
            mlb_themes=train_dataset.mlb_themes,
            mlb_mentions=train_dataset.mlb_mentions,
            pca=train_dataset.pca,
        )
        joblib.dump(train_dataset.scaler,
                    os.path.join(args.model_dir, 'scaler.joblib'))
        joblib.dump(train_dataset.pca,
                    os.path.join(args.model_dir, 'pca.joblib'))
    else:
        train_dataset = MultiTickerFridayForecastDataset(
            ticker_dfs, split='train', **shared,
        )
        val_dataset = MultiTickerFridayForecastDataset(
            ticker_dfs, split='val',
            scalers=train_dataset.scalers,
            mlb_themes=train_dataset.mlb_themes,
            mlb_mentions=train_dataset.mlb_mentions,
            pca=train_dataset.pca,
            **shared,
        )
        joblib.dump(train_dataset.scalers,
                    os.path.join(args.model_dir, 'scalers.joblib'))
        joblib.dump(train_dataset.pca,
                    os.path.join(args.model_dir, 'pca.joblib'))
        with open(os.path.join(args.model_dir, 'tickers.json'), 'w') as f:
            json.dump(train_dataset.tickers, f)

    print(f'Train: {len(train_dataset)} Fridays | Val: {len(val_dataset)} Fridays')
    joblib.dump(train_dataset.mlb_themes,   os.path.join(args.model_dir, 'mlb_themes.joblib'))
    joblib.dump(train_dataset.mlb_mentions, os.path.join(args.model_dir, 'mlb_mentions.joblib'))

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader   = DataLoader(val_dataset,   batch_size=args.batch_size, shuffle=False)

    model = setup_model(train_dataset, args)
    best_state, train_losses, val_losses = train_model(model, train_loader, args, val_loader=val_loader)

    weights_path = os.path.join(args.model_dir, f'{args.model_type}_weights.pth')
    torch.save(best_state, weights_path)
    print(f'Best model saved to {weights_path}')

    plt.plot(train_losses, color='black', linewidth=1, label='train')
    plt.plot(val_losses,   color='red',   linewidth=1, label='val')
    plt.title(f'{args.model_type} — Friday Close Forecast Loss ({", ".join(args.symbols)})')
    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss')
    plt.legend()
    plt.savefig(os.path.join(args.model_dir, f'{args.model_type}_loss.png'))
    plt.close()


if __name__ == '__main__':
    args = parse_args()
    print('Configuration:')
    for k, v in vars(args).items():
        print(f'  {k}: {v}')
    main(args)
