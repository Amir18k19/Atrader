import os
import requests
import numpy as np
import pandas as pd
import yfinance as yf

TOKEN = os.environ['TG_TOKEN']
CHAT_ID = os.environ['TG_CHAT_ID']

SYMBOL = 'EURUSD=X'
INTERVAL = '15m'
KEY = 1.0        # Key Value
ATR_PERIOD = 10  # ATR Period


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


def main():
    df = yf.download(SYMBOL, interval=INTERVAL, period='5d', progress=False)
    if df.empty:
        return
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    if df.index.tz is None:
        df.index = df.index.tz_localize('UTC')
    now = pd.Timestamp.now(tz='UTC')
    df = df[df.index + pd.Timedelta(minutes=BAR_MINUTES) <= now]
    df = ut_bot(df)
    last = df.iloc[-1]
    price = round(float(last['Close']), 5)

    if last['buy']:
        send(f'🟢 BUY EURUSD (M15)\nPrice: {price}')
    elif last['sell']:
        send(f'🔴 SELL EURUSD (M15)\nPrice: {price}')


if __name__ == '__main__':
    main()
