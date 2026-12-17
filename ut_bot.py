import os
from datetime import timedelta

import numpy as np
import pandas as pd
import requests
import yfinance as yf

TOKEN = os.environ['TG_TOKEN']
CHAT_ID = os.environ['TG_CHAT_ID']

SYMBOL = 'EURUSD=X'
INTERVAL = '15m'
BAR_MINUTES = 15
KEY = 1.0           # Key Value
ATR_PERIOD = 10     # ATR Period
LOOKBACK_BARS = 4   # scan the last 4 closed candles (about 1 hour)
STATE_FILE = 'state.txt'
TZ = 'Asia/Tehran'


def send(text):
    requests.post(
        f'https://api.telegram.org/bot{TOKEN}/sendMessage',
        data={'chat_id': CHAT_ID, 'text': text},
        timeout=20,
    )


def ut_bot(df):
    high, low, close = df['High'], df['Low'], df['Close']
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    atr = tr.ewm(alpha=1 / ATR_PERIOD, adjust=False).mean()
    n_loss = KEY * atr

    src = close.values
    loss = n_loss.values
    stop = np.zeros(len(src))
    for i in range(1, len(src)):
        p = stop[i - 1]
        if src[i] > p and src[i - 1] > p:
            stop[i] = max(p, src[i] - loss[i])
        elif src[i] < p and src[i - 1] < p:
            stop[i] = min(p, src[i] + loss[i])
        elif src[i] > p:
            stop[i] = src[i] - loss[i]
        else:
            stop[i] = src[i] + loss[i]

    df = df.copy()
    df['stop'] = stop
    s = df['stop']
    c = df['Close']
    df['buy'] = (c > s) & (c.shift(1) <= s.shift(1))
    df['sell'] = (c < s) & (c.shift(1) >= s.shift(1))
    return df


def read_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE) as f:
            txt = f.read().strip()
        if txt:
            return pd.Timestamp(txt)
    return None


def write_state(ts):
    with open(STATE_FILE, 'w') as f:
        f.write(ts.isoformat())


def main():
    df = yf.download(SYMBOL, interval=INTERVAL, period='5d', progress=False)
    if df.empty:
        return
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    if df.index.tz is None:
        df.index = df.index.tz_localize('UTC')
    now = pd.Timestamp.now(tz='UTC')
    df = df[df.index + pd.Timedelta(minutes=BAR_MINUTES) <= now]  # closed candles only
    df = ut_bot(df)

    last_bar = df.index[-1]
    last_seen = read_state()

    window = df.iloc[-LOOKBACK_BARS:]
    if last_seen is None:
        # first run: only look at the latest candle
        window = window.iloc[-1:]
    else:
        window = window[window.index > last_seen]

    signals = window[window['buy'] | window['sell']]

    for ts, row in signals.iterrows():
        if ts.tzinfo is None:
            ts = ts.tz_localize('UTC')
        is_buy = bool(row['buy'])
        icon = '🟢' if is_buy else '🔴'
        side = 'BUY' if is_buy else 'SELL'
        price = round(float(row['Close']), 5)
        close_time = (ts + timedelta(minutes=BAR_MINUTES)).tz_convert(TZ)
        send(
            f'{icon} {side} EURUSD (M15)\n'
            f'Price: {price}\n'
            f'Candle close: {close_time.strftime("%H:%M")}'
        )

    write_state(last_bar)


if __name__ == '__main__':
    main()
