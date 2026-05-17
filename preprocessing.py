#!/usr/bin/env python3
import argparse

import pandas as pd
import pandas_market_calendars as mcal

from ticker_import import get_earnings_features, get_ticker


class Forecaster:
    def __init__(self, ticker):
        self.ticker = ticker
        self.data_location = f'data/stocktwits/{self.ticker}.csv'

    def clean_tweet_table(self, trading_hours_only=False):
        df = pd.read_csv(self.data_location)
        df['date'] = pd.to_datetime(df['datetime'])
        df = df.drop_duplicates().reset_index(drop=True)
        df['message'] = df['message'].fillna('').str.replace(r"http\S+", "", regex=True)
        df.drop(columns=['datetime'], inplace=True)

        if trading_hours_only:
            nyse = mcal.get_calendar('NYSE')
            start, end = df['date'].dt.date.min(), df['date'].dt.date.max()
            schedule = nyse.schedule(start_date=start, end_date=end)
            trading_days = mcal.date_range(schedule, frequency='1D')
            trading_day_dates = {d.date() for d in trading_days}
            df = df[df['date'].dt.date.isin(trading_day_dates)]

            df['date'] = df['date'].dt.tz_convert('America/New_York')
            df = df[
                ((df['date'].dt.hour == 9) & (df['date'].dt.minute >= 30)) |
                ((df['date'].dt.hour > 9) & (df['date'].dt.hour < 16))
            ]

        df['date'] = df['date'].dt.date
        return df.reset_index(drop=True)

    def process_daily_data(self, df):
        text_agg = df.groupby('date')['message'].apply(' '.join)
        message_volume = df.groupby('date').size().rename('message_volume')

        sentiment_counts = (
            df.groupby('date')['sentiment']
            .value_counts()
            .unstack(fill_value=0)
        )
        bullish = sentiment_counts.get('Bullish', pd.Series(0, index=sentiment_counts.index))
        bearish = sentiment_counts.get('Bearish', pd.Series(0, index=sentiment_counts.index))

        df_daily = pd.DataFrame({'text': text_agg, 'bullish': bullish, 'bearish': bearish}).reset_index()
        df_daily['bull_ratio'] = df_daily['bullish'] / (df_daily['bullish'] + df_daily['bearish'])
        df_daily = df_daily.join(message_volume, on='date')
        df_daily = df_daily[['date', 'text', 'bullish', 'bearish', 'bull_ratio', 'message_volume']]

        df_ticker = get_ticker(self.ticker)
        df_ticker['date'] = pd.to_datetime(df_ticker['date']).dt.date
        df_ticker.drop(columns=['date_str'], errors='ignore', inplace=True)
        df_ticker = df_ticker.sort_values(by='date')

        # Expand to every calendar day in range, not just days with tweets
        date_min = df_daily['date'].min()
        date_max = df_daily['date'].max()
        date_spine = pd.DataFrame({'date': pd.date_range(date_min, date_max, freq='D').date})
        df_merged = pd.merge(date_spine, df_daily, how='left', on='date')
        df_merged = pd.merge(df_merged, df_ticker, how='left', on='date')
        df_merged = df_merged.sort_values(by='date').reset_index(drop=True)

        # For non-trading days (weekends/holidays), carry forward the last known values
        df_merged['close_lag'] = df_merged['close'].ffill().shift(1)
        df_merged['previous_return'] = df_merged['previous_return'].ffill()
        df_merged['volatility'] = df_merged['volatility'].ffill()

        df_merged.index = pd.to_datetime(df_merged['date'])
        df_merged.drop(columns=['date'], inplace=True)

        earnings = get_earnings_features(self.ticker, df_merged.index)
        df_merged = df_merged.join(earnings)

        return df_merged

    def generate_newest_dataframe(self, trading_hours_only=False):
        df = self.clean_tweet_table(trading_hours_only=trading_hours_only)
        return self.process_daily_data(df)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Aggregate StockTwits and price data by day for a ticker')
    parser.add_argument('--symbol', type=str, required=True, help='Ticker symbol to process')
    parser.add_argument('--trading-hours-only', action='store_true',
                        help='Filter to NYSE trading hours (9:30–16:00 ET) before aggregating')
    parser.add_argument('--output', type=str, default=None,
                        help='Output CSV path (default: data/preprocessed_{symbol}.csv)')
    args = parser.parse_args()

    forecaster = Forecaster(args.symbol)
    df = forecaster.generate_newest_dataframe(trading_hours_only=args.trading_hours_only)

    output_path = args.output or f'data/analyzed/{args.symbol}_preprocessed.csv'
    df.to_csv(output_path)
    print(f"Saved {len(df)} rows to {output_path}")
