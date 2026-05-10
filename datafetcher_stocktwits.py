#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Mar  5 13:34:12 2021

EXTRACT DATA FROM STOCKTWITS API
WORKAROUND RATE LIMITS USING PROXY
CHANGED WORKAROUND METHOD TO USING MULTIPLE ACCESS KEYS
CUMULATIVE IF YOU DON'T DELETE THE .csv FILE

@author: ahmed
"""

import csv
import json
import os
import time

import argparse
import requests
import pandas as pd
import numpy as np
import cloudscraper


def get_ticker_tweets(symbol, method="new"):
    FIELDS = ['symbol', 'message', 'sentiment', 'datetime', 'user', 'message_id']
    FOLDER = 'data/'
    os.makedirs(FOLDER, exist_ok=True)
    FILE_NAME = FOLDER + 'stocktwits_' + symbol + '.csv'
    token = 0
    access_token = ['']

    if method not in ["new", "old"]:
        raise ValueError("Method must be either 'new' or 'old'")

    file = open(FILE_NAME, 'a', newline='', encoding='utf-8')

    # DETERMINE WHERE TO START IF RESUMING SCRIPT
    data = None
    last_message_id = None
    if os.stat(FILE_NAME).st_size == 0:
        csvfile = csv.DictWriter(file, FIELDS)
        csvfile.writeheader()
    else:
        file = open(FILE_NAME, 'r', newline='', encoding='utf-8')
        csvfile = csv.DictReader((line.replace('\0', '') for line in file))
        rows = list(csvfile)
        if rows:
            data = rows[1] if method == "new" and len(rows) > 1 else rows[0] if method == "new" else rows[-1]
            last_message_id = data['message_id']
            print(f"Resuming from message_id={last_message_id} (method={method})")
        else:
            print("CSV exists but has no data rows — starting fresh")
        file.close()
        file = open(FILE_NAME, 'a', newline='', encoding='utf-8')
        csvfile = csv.DictWriter(file, FIELDS)

    # req_proxy = RequestProxy()

    stocktwit_url = "https://api.stocktwits.com/api/2/streams/symbol/" + symbol + ".json?"
    headers = {
        'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
        'Accept-Encoding': 'gzip, deflate, br, zstd',
        'Accept-Language': 'en-CA,en-US;q=0.7,en;q=0.3',
        'Alt-Used': 'api.stocktwits.com',
        'Connection': 'keep-alive',
        'Host': 'api.stocktwits.com',
        'If-None-Match': 'W/"556c6375623c08be6d73d3c95056e38d"',
        'Priority': 'u=0, i',
        'Referer': 'http://localhost:8888/',
        'Sec-Fetch-Dest': 'document',
        'Sec-Fetch-Mode': 'navigate',
        'Sec-Fetch-Site': 'cross-site',
        'Sec-Fetch-User': '?1',
        'TE': 'trailers',
        'Upgrade-Insecure-Requests': '1',
        'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10.15; rv:144.0) Gecko/20100101 Firefox/144.0'
    }
    scraper = cloudscraper.create_scraper(
        delay=10,  # Add a delay to appear more human-like
        browser=headers  # Pass your specific headers
    )

    if last_message_id is not None:
        #         stocktwit_url += "max=" + str(last_message_id)
        if method == "new":
            stocktwit_url += "min=" + str(last_message_id) + "?"
        else:
            stocktwit_url += "max=" + str(last_message_id) + "?"

    stocktwit_url += "access_token=" + access_token[token]

    api_hits = 0
    while_loop_must_break = False
    # Buffer new rows in memory for "new" mode to avoid sorting the full file on disk
    new_rows_buffer = [] if method == "new" else None

    def _parse_message(message):
        temp = message['entities']['sentiment']
        return {
            'symbol': symbol,
            'message': message['body'],
            'sentiment': temp['basic'] if temp and temp['basic'] else None,
            'datetime': message['created_at'],
            'user': message['user']['id'],
            'message_id': message['id'],
        }

    try:
        while True:
            try:
                response = scraper.get(stocktwit_url)
            except Exception:
                response = None

            if response is not None:

                if response.status_code == 429:
                    wait = int(response.headers['X-RateLimit-Reset']) - int(time.time())
                    print("###############")
                    print(f"REQUEST IP RATE LIMITED FOR {wait} seconds !!!")

                if not response.status_code == 200:
                    if method == "new":
                        stocktwit_url = "https://api.stocktwits.com/api/2/streams/symbol/" + symbol + ".json?" + "min=" + str(
                            last_message_id) + "?" + access_token[token]
                    else:
                        stocktwit_url = "https://api.stocktwits.com/api/2/streams/symbol/" + symbol + ".json?" + "max=" + str(
                            last_message_id) + "?" + access_token[token]
                    continue

                time.sleep(np.random.randint(1, 5))
                api_hits += 1
                response = json.loads(response.text)
                last_message_id = response['cursor']['max']

                for message in response['messages']:
                    if method == "new" and data is not None:
                        if data['datetime'] >= message['created_at']:
                            while_loop_must_break = True
                            break

                    obj = _parse_message(message)
                    if method == "new":
                        new_rows_buffer.append(obj)
                    else:
                        csvfile.writerow(obj)
                        file.flush()

                if while_loop_must_break:
                    break

                print("API HITS TILL NOW = {}".format(api_hits))

                if not response['messages']:
                    break

            stocktwit_url = "https://api.stocktwits.com/api/2/streams/symbol/" + symbol + ".json?" + "max=" + str(
                last_message_id) + "?" + access_token[token]
            token = (token + 1) % (len(access_token))

    finally:
        print("Saving CSV file")
        file.close()
        if method == "new" and new_rows_buffer:
            # Sort and deduplicate only the new batch in memory, then prepend to the existing file
            new_df = pd.DataFrame(new_rows_buffer, columns=FIELDS)
            new_df = new_df.sort_values(by='datetime', ascending=False).drop_duplicates(subset=['message_id'])
            existing_df = pd.read_csv(FILE_NAME) if os.stat(FILE_NAME).st_size > 0 else pd.DataFrame(columns=FIELDS)
            new_df = new_df[~new_df['message_id'].isin(existing_df['message_id'])]
            pd.concat([new_df, existing_df], ignore_index=True).to_csv(FILE_NAME, index=False)
            print(f"Prepended {len(new_df)} new rows")

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='Extract StockTwits data for a given ticker symbol')
    parser.add_argument('--symbol', type=str, help='Ticker symbol to extract data for')
    parser.add_argument('--method', type=str, default='new', choices=['new', 'old'],
                        help='Method to use for extraction (new or old)')

    args = parser.parse_args()

    get_ticker_tweets(args.symbol, method=args.method)
