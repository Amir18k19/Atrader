import io
import json
import os

import numpy as np
import pandas as pd
import requests
import yfinance as yf

TOKEN = os.environ['TG_TOKEN']
CHAT_ID = os.environ['TG_CHAT_ID']

# ---------------- settings ----------------
SYMBOL = 'EURUSD=X'
NAME = 'EURUSD'
PIP = 0.0001            # EURUSD/GBPUSD: 0.0001 | JPY pairs: 0.01 | gold: 0.1
KEY = 1.0               # UT Bot key value
ATR_PERIOD = 10         # UT Bot ATR period
LOOKBACK_BARS = 16      # scan up to the last 16 closed 15m candles (4 hours)
ENTRY_MAX_AGE_MIN = 45  # do not send entries older than this
MIN_SCORE = 1           # 1 = send every M15 signal | 2 = at least one of H1/H4 agrees | 3 = all agree
STATE_FILE = 'state.txt'
TZ = 'Asia/Tehran'

# --- support / resistance ---
SR_ATR_PERIOD = 14      # ATR period (1h candles) used for distances
PIVOT_K = 3             # a pivot = highest/lowest of 3 candles each side
W_H1 = 1                # weight of a 1h pivot
W_H4 = 2                # weight of a 4h pivot
CLUSTER_ATR = 0.5       # pivots closer than 0.5 x ATR form one level

# --- stop loss ---
MIN_STRENGTH_SL = 3     # level strength needed to hide the stop behind it
MIN_SL_ATR = 0.7        # level must be at least 0.7 x ATR away from entry
MAX_SL_ATR = 3.0        # ... and at most 3 x ATR away
SL_BUFFER_ATR = 0.25    # stop sits 0.25 x ATR beyond the level
FALLBACK_SL_ATR = 1.5   # no strong level found: stop = 1.5 x ATR

# --- targets ---
NUM_TARGETS = 3
MIN_STRENGTH_TP = 2     # level strength needed to be used as a target
MIN_TP_ATR = 1.0        # a target must be at least 1 x ATR away
MAX_TP_ATR = 6.0        # ... and at most 6 x ATR away (farther levels are ignored)
TP_BUFFER_ATR = 0.1     # target is placed 0.1 x ATR before the level
MOVE_SL_TO_BE = True    # after target 1: move the stop to the entry price

CHART_BARS = 96         # candles shown on the chart (24 hours of M15)

# --- 4h candles: TradingView style for forex, anchored to 17:00 New York time ---
H4_TZ = 'America/New_York'
H4_ANCHOR_HOUR = 17     # 4h candles open at 17:00, 21:00, 01:00, 05:00, 09:00, 13:00 (NY)
DIGITS = ['۱', '۲', '۳', '۴', '۵']


# ---------------- telegram ----------------
def send(text):
    requests.post(
        f'https://api.telegram.org/bot{TOKEN}/sendMessage',
        data={'chat_id': CHAT_ID, 'text': text},
        timeout=20,
    )


def send_photo(photo, caption):
    requests.post(
        f'https://api.telegram.org/bot{TOKEN}/sendPhoto',
        data={'chat_id': CHAT_ID, 'caption': caption},
        files={'photo': ('chart.png', photo, 'image/png')},
        timeout=60,
    )


# ---------------- indicators ----------------
def wilder_atr(df, n):
    high, low, close = df['High'], df['Low'], df['Close']
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def ut_bot(df):
    n_loss = KEY * wilder_atr(df, ATR_PERIOD)
    src = df['Close'].values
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
    df['trend'] = np.where(c > s, 1, -1)
    return df


# ---------------- data ----------------
def clean(df):
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.dropna(subset=['Open', 'High', 'Low', 'Close'])
    if df.index.tz is None:
        df.index = df.index.tz_localize('UTC')
    else:
        df.index = df.index.tz_convert('UTC')
    return df


def closed_only(df, minutes):
    now = pd.Timestamp.now(tz='UTC')
    return df[df.index + pd.Timedelta(minutes=minutes) <= now]


def make_4h(d1h):
    """Build 4h candles from 1h candles, aligned like TradingView forex (17:00 New York)."""
    data_end = d1h.index[-1] + pd.Timedelta(hours=1)
    local = d1h.index.tz_convert(H4_TZ).tz_localize(None)
    anchor = pd.Timedelta(hours=H4_ANCHOR_HOUR % 4)
    bins = (local - anchor).floor('4h') + anchor
    agg = d1h.groupby(bins).agg(
        {'Open': 'first', 'High': 'max', 'Low': 'min', 'Close': 'last'}
    ).dropna()
    start = pd.DatetimeIndex(agg.index).tz_localize(
        H4_TZ, ambiguous='NaT', nonexistent='shift_forward'
    ).tz_convert('UTC')
    agg.index = start
    agg = agg[~agg.index.isna()].sort_index()
    return agg[agg.index + pd.Timedelta(hours=4) <= data_end]  # complete candles only


def load_data():
    d15 = yf.download(SYMBOL, interval='15m', period='5d', progress=False)
    d1h = yf.download(SYMBOL, interval='1h', period='60d', progress=False)
    if d15.empty or d1h.empty:
        return None
    d15 = closed_only(clean(d15), 15)
    d1h = closed_only(clean(d1h), 60)
    if len(d15) < 30 or len(d1h) < 60:
        return None

    d4h = make_4h(d1h)
    if len(d4h) < 20:
        return None
    return d15, d1h, d4h


def end_series(series, minutes):
    s = series.copy()
    s.index = s.index + pd.Timedelta(minutes=minutes)  # index = candle close time
    return s


# ---------------- support / resistance ----------------
def pivots(df, k, weight):
    h, l = df['High'], df['Low']
    hmax = h.rolling(2 * k + 1, center=True).max()
    lmin = l.rolling(2 * k + 1, center=True).min()
    pts = [(float(p), weight) for p in h[h == hmax].values]
    pts += [(float(p), weight) for p in l[l == lmin].values]
    return pts


def cluster_levels(points, tol):
    if not points:
        return []
    points = sorted(points)
    clusters, cur = [], [points[0]]
    for p in points[1:]:
        if p[0] - cur[0][0] <= tol:
            cur.append(p)
        else:
            clusters.append(cur)
            cur = [p]
    clusters.append(cur)
    levels = []
    for c in clusters:
        w = sum(x[1] for x in c)
        price = sum(x[0] * x[1] for x in c) / w
        levels.append((price, w))
    return levels


def build_levels(d1h, d4h, atr):
    pts = pivots(d1h, PIVOT_K, W_H1) + pivots(d4h, PIVOT_K, W_H4)
    return cluster_levels(pts, CLUSTER_ATR * atr)


def plan_trade(d, entry, atr, levels):
    """Stop behind a strong level, targets at the next levels in the trade direction."""
    cands = []
    for price, strength in levels:
        dist = (entry - price) * d  # > 0: level is on the protective side
        if strength >= MIN_STRENGTH_SL and MIN_SL_ATR * atr <= dist <= MAX_SL_ATR * atr:
            cands.append((dist, price, strength))
    if cands:
        _, lvl, strength = min(cands)
        sl = lvl - d * SL_BUFFER_ATR * atr
        sl_info = {'kind': 'level', 'price': lvl, 'strength': strength}
    else:
        sl = entry - d * FALLBACK_SL_ATR * atr
        sl_info = {'kind': 'atr'}
    sl_dist = abs(entry - sl)

    tcands = []
    for price, strength in levels:
        dist = (price - entry) * d
        if strength >= MIN_STRENGTH_TP and MIN_TP_ATR * atr <= dist <= MAX_TP_ATR * atr:
            tcands.append((dist, price, strength))
    tcands.sort()
    tps = []
    for _, lvl, strength in tcands[:NUM_TARGETS]:
        tps.append({
            'price': lvl - d * TP_BUFFER_ATR * atr,
            'kind': 'level', 'level': lvl, 'strength': strength,
        })
    base = tps[-1]['price'] if tps else entry
    while len(tps) < NUM_TARGETS:
        base = base + d * sl_dist
        tps.append({'price': base, 'kind': 'atr'})
    return sl, sl_info, tps


# ---------------- state ----------------
def load_state():
    default = {'last_bar': None, 'trade': None}
    if not os.path.exists(STATE_FILE):
        return default
    with open(STATE_FILE) as f:
        txt = f.read().strip()
    if not txt:
        return default
    try:
        data = json.loads(txt)
        if isinstance(data, dict):
            return {'last_bar': data.get('last_bar'), 'trade': data.get('trade')}
    except ValueError:
        pass
    return {'last_bar': txt, 'trade': None}  # old format: just a timestamp


def save_state(last_bar, trade):
    with open(STATE_FILE, 'w') as f:
        json.dump({'last_bar': last_bar.isoformat(), 'trade': trade}, f)


# ---------------- messages ----------------
def px(x):
    return f'{x:.5f}'


def hhmm(ts):
    return ts.tz_convert(TZ).strftime('%H:%M')


def side_name(d):
    return 'خرید' if d == 1 else 'فروش'


def mark(ok):
    return '✅' if ok else '❌'


def dir_word(x):
    return 'صعودی' if x == 1 else ('نزولی' if x == -1 else 'نامشخص')


def conf_lines(d, conf):
    pct = round(conf['score'] / 3 * 100)
    lines = [
        f'📶 اعتبار سیگنال: {pct}٪',
        f'M15 ✅ {dir_word(d)}',
        f'H1 {mark(conf["h1"])} {dir_word(conf["h1_dir"])}',
        f'H4 {mark(conf["h4"])} {dir_word(conf["h4_dir"])}',
    ]
    if conf['score'] == 1:
        lines.append('⚠️ خلاف جهت H1 و H4')
    return lines


def entry_text(d, entry, sl, sl_info, tps, end, conf):
    icon = '🟢' if d == 1 else '🔴'
    sl_dist = abs(entry - sl)
    lines = [f'{icon} سیگنال {side_name(d)} {NAME}', f'قیمت ورود: {px(entry)}']

    if sl_info['kind'] == 'level':
        where = 'زیر حمایت' if d == 1 else 'بالای مقاومت'
        lines.append(
            f'🛑 حد ضرر: {px(sl)} ({sl_dist / PIP:.1f} پیپ) — '
            f'{where} {px(sl_info["price"])} (قدرت {sl_info["strength"]})'
        )
    else:
        lines.append(
            f'🛑 حد ضرر: {px(sl)} ({sl_dist / PIP:.1f} پیپ) — '
            f'بر اساس ATR، سطح قوی مناسب پیدا نشد'
        )

    for i, tp in enumerate(tps):
        dist = abs(tp['price'] - entry)
        rr = dist / sl_dist if sl_dist else 0
        if tp['kind'] == 'level':
            word = 'مقاومت' if d == 1 else 'حمایت'
            src = f'قبل از {word} {px(tp["level"])}'
        else:
            src = 'بر اساس ATR'
        lines.append(
            f'🎯 تارگت {DIGITS[i]}: {px(tp["price"])} '
            f'({dist / PIP:.1f} پیپ، R {rr:.1f}) — {src}'
        )

    first_rr = abs(tps[0]['price'] - entry) / sl_dist if sl_dist else 0
    if first_rr < 1:
        lines.append('⚠️ نسبت ریسک به ریوارد تارگت ۱ کمتر از ۱ است')
    lines += conf_lines(d, conf)
    lines.append(f'ساعت بسته‌شدن کندل: {hhmm(end)}')
    return '\n'.join(lines)


def make_chart(d15, upto, levels, d, entry, sl, tps, pct):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle

        df = d15[d15.index <= upto].iloc[-CHART_BARS:]
        n = len(df)
        fig, ax = plt.subplots(figsize=(9, 5.4), dpi=110)
        for i, (_, row) in enumerate(df.iterrows()):
            o, h, l, c = row['Open'], row['High'], row['Low'], row['Close']
            col = '#16a34a' if c >= o else '#dc2626'
            ax.plot([i, i], [l, h], color=col, linewidth=0.8)
            ax.add_patch(Rectangle((i - 0.32, min(o, c)), 0.64,
                                   max(abs(c - o), 1e-6), color=col))
        ax.plot(range(n), df['stop'].values, color='#2563eb',
                linewidth=1.0, alpha=0.7)

        prices = [entry, sl] + [t['price'] for t in tps]
        ymin = min(float(df['Low'].min()), min(prices))
        ymax = max(float(df['High'].max()), max(prices))
        pad = (ymax - ymin) * 0.06
        ymin, ymax = ymin - pad, ymax + pad

        gap = (ymax - ymin) * 0.035
        for price, strength in levels:
            if ymin <= price <= ymax:
                ax.axhline(price, color='#6b7280', linewidth=0.8 + 0.25 * strength,
                           linestyle=':', alpha=0.8)
                if all(abs(price - q) > gap for q in prices):
                    ax.text(n + 0.5, price, f'S/R {price:.5f} ({strength})',
                            fontsize=7, color='#374151', va='center',
                bbox=dict(facecolor='white', edgecolor='none', pad=1.0, alpha=0.85))

        ax.axhline(entry, color='#1d4ed8', linewidth=1.3)
        ax.text(n + 0.5, entry, f'ENTRY {entry:.5f}', fontsize=8,
                color='#1d4ed8', va='center',
                bbox=dict(facecolor='white', edgecolor='none', pad=1.0, alpha=0.85), fontweight='bold')
        ax.axhline(sl, color='#dc2626', linewidth=1.3, linestyle='--')
        ax.text(n + 0.5, sl, f'SL {sl:.5f}', fontsize=8,
                color='#dc2626', va='center',
                bbox=dict(facecolor='white', edgecolor='none', pad=1.0, alpha=0.85), fontweight='bold')
        for i, tp in enumerate(tps, 1):
            ax.axhline(tp['price'], color='#16a34a', linewidth=1.3, linestyle='--')
            ax.text(n + 0.5, tp['price'], f'TP{i} {tp["price"]:.5f}', fontsize=8,
                    color='#16a34a', va='center',
                bbox=dict(facecolor='white', edgecolor='none', pad=1.0, alpha=0.85), fontweight='bold')

        step = 12
        ticks = list(range(0, n, step))
        ax.set_xticks(ticks)
        ax.set_xticklabels(
            [df.index[t].tz_convert(TZ).strftime('%H:%M') for t in ticks], fontsize=7
        )
        ax.set_xlim(-1, n + 16)
        ax.set_ylim(ymin, ymax)
        ax.tick_params(axis='y', labelsize=7)
        ax.grid(alpha=0.15)
        side = 'BUY' if d == 1 else 'SELL'
        ax.set_title(f'{NAME}  M15  -  {side}  -  score {pct}%', fontsize=10)
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format='png')
        plt.close(fig)
        return buf.getvalue()
    except Exception as e:  # chart is optional: never block the signal
        print('chart failed:', e)
        return None


def result_text(trade, total):
    d = trade['dir']
    icon = '✅' if total >= 0 else '❌'
    word = 'سود' if total >= 0 else 'ضرر'
    marks = ' '.join(
        f'{DIGITS[i]}{"✅" if h else "❌"}' for i, h in enumerate(trade['hit'])
    )
    text = (
        f'📊 نتیجه‌ی معامله‌ی {side_name(d)} {NAME}\n'
        f'{icon} مجموع {word}: {abs(total):.1f} پیپ\n'
        f'تارگت‌ها: {marks}\n'
        f'ورود: {px(trade["entry"])}'
    )
    if 'score' in trade:
        pct = round(trade['score'] / 3 * 100)
        text += (
            f'\nاعتبار ورود: {pct}٪ '
            f'(M15 ✅ H1 {mark(trade["h1"])} H4 {mark(trade["h4"])})'
        )
    return text


def finish_trade(trade, price, title, when):
    """Close the remaining part of the trade, send the closing notice and the pip result."""
    d = trade['dir']
    w = 1 / len(trade['tps'])
    remaining = sum(w for h in trade['hit'] if not h)
    total = trade['realized'] + remaining * (price - trade['entry']) / PIP * d
    if title:
        send(
            f'{title}\n'
            f'معامله‌ی {side_name(d)} {NAME} بسته شد\n'
            f'قیمت خروج: {px(price)}\n'
            f'ساعت: {hhmm(when)}'
        )
    send(result_text(trade, total))


def manage_bar(trade, row, end):
    """Check stop and targets on one closed 15m candle. Returns the trade or None if closed."""
    d = trade['dir']
    sl_hit = row['Low'] <= trade['sl'] if d == 1 else row['High'] >= trade['sl']
    if sl_hit:  # if stop and target are touched in the same candle, stop wins
        title = ('🛡 حد ضرر در نقطه ورود فعال شد'
                 if trade['sl'] == trade['entry'] else '🛑 حد ضرر فعال شد')
        finish_trade(trade, trade['sl'], title, end)
        return None

    w = 1 / len(trade['tps'])
    for i, tp in enumerate(trade['tps']):
        if trade['hit'][i]:
            continue
        reached = row['High'] >= tp if d == 1 else row['Low'] <= tp
        if not reached:
            break
        trade['hit'][i] = True
        pips = (tp - trade['entry']) / PIP * d
        trade['realized'] += w * pips
        text = (f'🎯 تارگت {DIGITS[i]} فعال شد ({px(tp)})\n'
                f'{pips:+.1f} پیپ، {w * 100:.0f}% از حجم بسته شد')
        if i == 0 and MOVE_SL_TO_BE:
            trade['sl'] = trade['entry']
            text += '\nحد ضرر به نقطه ورود منتقل شد'
        send(text)

    if all(trade['hit']):
        finish_trade(trade, trade['tps'][-1], None, end)
        return None
    return trade


def open_trade(d, entry, sl, sl_info, tps, end, d15, ts, levels, conf):
    text = entry_text(d, entry, sl, sl_info, tps, end, conf)
    photo = make_chart(d15, ts, levels, d, entry, sl, tps,
                       round(conf['score'] / 3 * 100))
    if photo:
        send_photo(photo, text)
    else:
        send(text)
    return {
        'dir': d,
        'entry': entry,
        'sl': sl,
        'tps': [t['price'] for t in tps],
        'hit': [False] * len(tps),
        'realized': 0.0,
        'time': end.isoformat(),
        'score': conf['score'],
        'h1': conf['h1'],
        'h4': conf['h4'],
    }


# ---------------- main ----------------
def main():
    data = load_data()
    if data is None:
        return
    d15, d1h, d4h = data

    atr1 = end_series(wilder_atr(d1h, SR_ATR_PERIOD), 60)
    d15 = ut_bot(d15)
    trend1 = end_series(ut_bot(d1h)['trend'], 60)
    trend4 = end_series(ut_bot(d4h)['trend'], 240)
    levels = build_levels(d1h, d4h, float(atr1.iloc[-1]))

    state = load_state()
    trade = state['trade']
    if trade and 'tps' not in trade:  # trade saved by an older version
        trade = None
    last_bar = pd.Timestamp(state['last_bar']) if state['last_bar'] else None

    if last_bar is None:
        new = d15.iloc[-1:]  # first run: only the latest candle
    else:
        new = d15[d15.index > last_bar].iloc[-LOOKBACK_BARS:]

    now = pd.Timestamp.now(tz='UTC')

    for ts, row in new.iterrows():
        end = ts + pd.Timedelta(minutes=15)

        # 1) stop loss / targets of the open trade
        if trade and ts >= pd.Timestamp(trade['time']):
            trade = manage_bar(trade, row, end)

        # 2) new 15m signal
        d = 1 if row['buy'] else (-1 if row['sell'] else 0)
        if d == 0:
            continue

        # opposite signal = emergency exit
        if trade and d == -trade['dir']:
            finish_trade(
                trade, float(row['Close']),
                '⚠️ خروج اضطراری (سیگنال مخالف M15)', end,
            )
            trade = None

        # entry: every M15 signal is sent, with a score from the H1 / H4 agreement
        if trade is None:
            if now - end > pd.Timedelta(minutes=ENTRY_MAX_AGE_MIN):
                continue
            t1 = trend1.asof(end)
            t4 = trend4.asof(end)
            atr = atr1.asof(end)
            if pd.isna(atr):
                continue
            ok1 = bool(t1 == d)
            ok4 = bool(t4 == d)
            score = 1 + int(ok1) + int(ok4)
            if score < MIN_SCORE:
                continue
            conf = {'score': score, 'h1': ok1, 'h4': ok4, 'h1_dir': t1, 'h4_dir': t4}
            entry = float(row['Close'])
            sl, sl_info, tps = plan_trade(d, entry, float(atr), levels)
            trade = open_trade(d, entry, sl, sl_info, tps, end, d15, ts, levels, conf)

    save_state(d15.index[-1], trade)


if __name__ == '__main__':
    main()
