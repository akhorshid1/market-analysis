#!/usr/bin/env python3
import numpy as np
import pandas as pd
import yfinance as yf


def get_ticker(ticker, period="max"):
    df = yf.download(ticker, period=period, auto_adjust=True, progress=False)

    if df.empty:
        return pd.DataFrame()

    df.columns = df.columns.get_level_values(0)
    df = df.rename(columns={"Open": "open", "High": "high", "Low": "low",
                             "Close": "close", "Volume": "volume"})
    df = df[["open", "high", "low", "close", "volume"]].copy()
    df.index = pd.to_datetime(df.index)
    df.index.name = "date"

    df["date_str"] = df.index.strftime("%Y-%m-%d")
    df["volume"] = df["volume"].astype(int)
    df["previous_return"] = df["close"].diff(1) / df["close"].shift(1)
    df["volatility"] = (df["high"] - df["low"]) / df["close"]

    df = df.reset_index()
    return df


def get_earnings_features(ticker, dates):
    """
    For each date return three earnings-related features:
    - days_to_earnings:  business days until next earnings (0 = earnings day, 1-5 = week before), NaN outside window
    - eps_estimate:      EPS estimate for the upcoming earnings, populated within the window
    - eps_surprise_prev: EPS surprise % from the most recent past earnings (always populated once one exists)

    Returns a DataFrame indexed by the normalised input dates.
    ETFs and tickers with no earnings data return all-NaN columns.
    """
    dates_idx = pd.to_datetime(dates).normalize()
    empty = pd.DataFrame(
        {'days_to_earnings': np.nan, 'eps_estimate': np.nan, 'eps_surprise_prev': np.nan},
        index=dates_idx,
    )

    try:
        earnings = yf.Ticker(ticker).earnings_dates
    except Exception:
        return empty

    if earnings is None or earnings.empty:
        return empty

    earnings = earnings.copy()
    earnings.index = pd.to_datetime(earnings.index).tz_localize(None).normalize()
    earnings = earnings[~earnings.index.duplicated(keep='first')].sort_index()

    result = empty.copy()

    # days_to_earnings + eps_estimate: 5-bday window ending on (and including) each earnings date
    for e_date, e_row in earnings.iterrows():
        window = pd.bdate_range(end=e_date, periods=6)  # earnings day + 5 bdays before it
        for d in window:
            d = d.normalize()
            if d not in result.index:
                continue
            # business days strictly between d and e_date  (0 on earnings day itself)
            days_away = len(pd.bdate_range(d + pd.Timedelta(days=1), e_date))
            result.loc[d, 'days_to_earnings'] = days_away
            result.loc[d, 'eps_estimate'] = e_row.get('EPS Estimate', np.nan)

    # eps_surprise_prev: most recent past earnings with a known surprise
    past = earnings[earnings['Surprise(%)'].notna()].sort_index()
    for date in dates_idx:
        prior = past[past.index < date]
        if not prior.empty:
            result.loc[date, 'eps_surprise_prev'] = prior.iloc[-1]['Surprise(%)']

    return result


if __name__ == "__main__":
    df_ticker = get_ticker("BNO")
    print(df_ticker.tail())
