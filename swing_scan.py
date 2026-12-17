#!/usr/bin/env python3
"""Swing Trading scanner for Rutzstock — "Big-move swing" (Option A).

Strategy (measured in ~/workspace/screener_backtest/swing_target_study.md,
2 years, 218 F&O symbols): after market close, signal when
  close > 20 EMA  AND  prior-5-session return <= -5%  AND  ATR(14) >= 4% of price.
Rank by ATR% descending, max 3 new picks/day, never re-pick a stock whose
pick is still open. Entry next session's open, target +20%, stoploss -5%
(intraday low breach exits at SL; gap below SL exits at open; same-day
ambiguity resolved SL-first, matching the backtest), time exit at close of
the 7th session. Closed returns include the backtest's 0.1% round-trip cost
allowance so the live scoreboard is comparable to the quoted backtest stats
(53.9% positive, +2.44% avg/trade, 11.7% hit +20%, ~5-6 picks/month).

Runs weekday evenings (~16:45 IST) from .github/workflows/swing.yml and
maintains docs/swing.json. Idempotent: open picks are recomputed
deterministically from candle data each run, and new signals are only taken
when a new completed session exists since the last run, so re-running the
same evening changes nothing.

Daily candles only, fresh yfinance (adjusted prices, as in the study).
Yahoo's most recent daily bar often arrives with NaN OHLC hours after the
close (observed 17 Dec 2026: still NaN at midnight), so missing/incomplete
recent daily bars are synthesized from 5-minute candles (open = 09:15 open,
high/low = intraday extremes, close = last 5m close) — otherwise signals
would run a day stale.
"""
import json
import os
import sys
import time
from datetime import datetime, time as dtime

import numpy as np
import pandas as pd
import yfinance as yf
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")
HERE = os.path.dirname(os.path.abspath(__file__))
SYMBOLS_FILE = os.path.join(HERE, "fo_symbols.txt")
SWING_JSON = os.path.join(HERE, "docs", "swing.json")

TARGET_PCT = 20.0
SL_PCT = 5.0
HOLD_SESSIONS = 7
MAX_NEW_PER_DAY = 3
COST_PCT = 0.1  # round-trip cost allowance, as in the backtest


# ------------------------------------------------------------------ data
def _split(df, chunk):
    """Split a group_by='ticker' download into {ticker: frame}."""
    out = {}
    if df is None or not len(df):
        return out
    if isinstance(df.columns, pd.MultiIndex):
        for t in chunk:
            try:
                sub = df[t]
            except KeyError:
                continue
            if len(sub):
                out[t] = sub
    elif len(chunk) == 1:
        out[chunk[0]] = df
    return out


def download(tickers, interval, period, batch=40):
    data = {}
    for i in range(0, len(tickers), batch):
        chunk = tickers[i:i + batch]
        try:
            df = yf.download(chunk, period=period, interval=interval,
                             group_by="ticker", auto_adjust=True,
                             threads=True, progress=False)
            data.update(_split(df, chunk))
        except Exception as e:
            print("batch error", interval, i, e, flush=True)
        time.sleep(1)
    return data


def norm_daily(df):
    d = df.copy()
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)
    idx = pd.DatetimeIndex(d.index)
    if idx.tz is not None:
        idx = idx.tz_convert("Asia/Kolkata").tz_localize(None)
    d.index = idx.normalize()
    d = d[["Open", "High", "Low", "Close"]].dropna()
    return d[~d.index.duplicated(keep="last")].sort_index()


def synth_daily_bars(m5, today, now_ist):
    """Daily OHLC bars built from 5m candles for completed sessions.
    Only full sessions count (>=60 candles, 09:15 start, ends >=15:20)."""
    d = m5.copy()
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)
    idx = pd.DatetimeIndex(d.index)
    if idx.tz is None:
        idx = idx.tz_localize("Asia/Kolkata")
    else:
        idx = idx.tz_convert("Asia/Kolkata")
    d.index = idx
    d = d[["Open", "High", "Low", "Close"]].dropna()
    bars = {}
    for day, g in d.groupby(d.index.normalize()):
        day = day.tz_localize(None)  # match tz-naive daily index
        if day.date() == today and now_ist.time() < dtime(15, 45):
            continue  # today's session not finished yet
        times = g.index.strftime("%H:%M")
        if len(g) < 60 or times[0] > "09:20" or times[-1] < "15:20":
            continue
        bars[day] = {"Open": float(g["Open"].iloc[0]),
                     "High": float(g["High"].max()),
                     "Low": float(g["Low"].min()),
                     "Close": float(g["Close"].iloc[-1])}
    return bars


def merge_synth(daily, bars):
    """Append synthesized bars for sessions missing from the daily frame."""
    missing = {d: b for d, b in bars.items() if d not in daily.index}
    if not missing:
        return daily
    extra = pd.DataFrame.from_dict(missing, orient="index")
    extra.index = pd.DatetimeIndex(extra.index)
    out = pd.concat([daily, extra]).sort_index()
    return out[~out.index.duplicated(keep="first")]


def completed_sessions(df, today, now_ist):
    """Drop today's candle unless the market has closed and data settled
    (after 15:45 IST), so a manual intraday run can't signal on a partial
    candle or mark exits on unfinished prices."""
    if len(df) and df.index[-1].date() == today and now_ist.time() < dtime(15, 45):
        return df.iloc[:-1]
    return df


# ------------------------------------------------------------------ indicators
def atr_pct(df, period=14):
    prev_close = df["Close"].shift(1)
    tr = pd.concat(
        [df["High"] - df["Low"],
         (df["High"] - prev_close).abs(),
         (df["Low"] - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    return atr / df["Close"] * 100


def signal_row(df):
    """Signal features on the last row of df, or None if not a signal.
    Definitions identical to swing_target_study.py."""
    if len(df) < 30:
        return None
    close = df["Close"]
    ema20 = close.ewm(span=20, adjust=False).mean()
    ret5 = (close / close.shift(5) - 1) * 100
    atrp = atr_pct(df)
    c = float(close.iloc[-1])
    e = float(ema20.iloc[-1])
    r5 = float(ret5.iloc[-1])
    ap = float(atrp.iloc[-1])
    if not all(np.isfinite([c, e, r5, ap])):
        return None
    if c > e and r5 <= -5.0 and ap >= 4.0:
        return {"signal_close": round(c, 2), "atr_pct": round(ap, 2),
                "ret5_pct": round(r5, 2)}
    return None


# ------------------------------------------------------------------ pick lifecycle
def refresh_pick(pick, df):
    """Recompute a pick's state from candles after its signal date.
    Returns (pick, closed_bool). Deterministic => idempotent."""
    sig = pd.Timestamp(pick["signal_date"])
    after = df[df.index > sig]
    if not len(after):
        pick.update(entry_date=None, entry=None, target=None, sl=None,
                    sessions_held=0, last_close=pick["signal_close"],
                    return_pct=None)
        return pick, False

    entry = float(after["Open"].iloc[0])
    target = entry * (1 + TARGET_PCT / 100)
    sl = entry * (1 - SL_PCT / 100)
    pick.update(entry_date=str(after.index[0].date()),
                entry=round(entry, 2), target=round(target, 2),
                sl=round(sl, 2))

    window = after.iloc[:HOLD_SESSIONS]
    for j in range(len(window)):
        o = float(window["Open"].iloc[j])
        hi = float(window["High"].iloc[j])
        lo = float(window["Low"].iloc[j])
        exit_price = outcome = None
        if o <= sl:
            exit_price, outcome = o, "SL"
        elif o >= target:
            exit_price, outcome = o, "TARGET"
        elif lo <= sl:  # conservative: SL before target, as in backtest
            exit_price, outcome = sl, "SL"
        elif hi >= target:
            exit_price, outcome = target, "TARGET"
        elif j == HOLD_SESSIONS - 1:
            exit_price, outcome = float(window["Close"].iloc[j]), "TIME"
        if outcome:
            pick.update(exit_date=str(window.index[j].date()),
                        exit=round(exit_price, 2), outcome=outcome,
                        sessions_held=j + 1,
                        last_close=round(float(window["Close"].iloc[j]), 2),
                        return_pct=round((exit_price / entry - 1) * 100
                                         - COST_PCT, 2))
            return pick, True

    last_close = float(window["Close"].iloc[-1])
    pick.update(sessions_held=len(window), last_close=round(last_close, 2),
                return_pct=round((last_close / entry - 1) * 100, 2))
    pick.pop("exit_date", None)
    pick.pop("exit", None)
    pick.pop("outcome", None)
    return pick, False


def scoreboard(closed):
    total = len(closed)
    if not total:
        return {"total": 0, "positive": 0, "positive_pct": None,
                "avg_return_pct": None, "target_hits": 0, "sl_hits": 0,
                "time_exits": 0}
    rets = [p["return_pct"] for p in closed]
    positive = sum(1 for r in rets if r > 0)
    return {
        "total": total,
        "positive": positive,
        "positive_pct": round(positive / total * 100, 1),
        "avg_return_pct": round(sum(rets) / total, 2),
        "target_hits": sum(1 for p in closed if p["outcome"] == "TARGET"),
        "sl_hits": sum(1 for p in closed if p["outcome"] == "SL"),
        "time_exits": sum(1 for p in closed if p["outcome"] == "TIME"),
    }


def load_state():
    if os.path.exists(SWING_JSON):
        with open(SWING_JSON) as f:
            return json.load(f)
    return {"updated_at": None, "last_signal_date": None,
            "open": [], "closed": [], "scoreboard": scoreboard([])}


# ------------------------------------------------------------------ main
def main():
    now_ist = datetime.now(IST)
    today = now_ist.date()
    symbols = [s.strip() for s in open(SYMBOLS_FILE) if s.strip()]
    tickers = [s + ".NS" for s in symbols]
    print("Universe:", len(symbols), "symbols", flush=True)

    raw_daily = download(tickers, "1d", "1y")
    raw_5m = download(tickers, "5m", "10d")
    data = {}
    for sym, t in zip(symbols, tickers):
        if t not in raw_daily:
            continue
        df = norm_daily(raw_daily[t])
        if t in raw_5m:
            df = merge_synth(df, synth_daily_bars(raw_5m[t], today, now_ist))
        df = completed_sessions(df, today, now_ist)
        if len(df) >= 30:
            data[sym] = df
    print("Data ready:", len(data), "symbols", flush=True)
    if len(data) < 100:
        print("Too little data downloaded - aborting without changes.")
        return 1

    # Latest completed session = most recent date present for >=100 symbols.
    from collections import Counter
    last_dates = Counter(df.index[-1] for df in data.values())
    latest = max(d for d, n in last_dates.items() if n >= 100)
    latest_ds = str(latest.date())
    print("Latest completed session:", latest_ds, flush=True)

    state = load_state()

    # 1) Refresh open picks (fill entries, mark, close finished ones).
    still_open = []
    for pick in state.get("open", []):
        df = data.get(pick["symbol"])
        if df is None:
            still_open.append(pick)  # no data this run: leave untouched
            continue
        pick, closed = refresh_pick(pick, df)
        if closed:
            if not any(c["symbol"] == pick["symbol"]
                       and c["signal_date"] == pick["signal_date"]
                       for c in state["closed"]):
                state["closed"].append(pick)
            print("Closed:", pick["symbol"], pick["outcome"],
                  pick["return_pct"], "%", flush=True)
        else:
            still_open.append(pick)
    state["open"] = still_open

    # 2) New signals, only when a new completed session exists.
    if state.get("last_signal_date") != latest_ds and \
            (state.get("last_signal_date") is None
             or latest_ds > state["last_signal_date"]):
        open_syms = {p["symbol"] for p in state["open"]}
        candidates = []
        for sym, df in data.items():
            if sym in open_syms or df.index[-1] != latest:
                continue
            sig = signal_row(df)
            if sig:
                candidates.append((sym, sig))
        candidates.sort(key=lambda x: -x[1]["atr_pct"])
        for sym, sig in candidates[:MAX_NEW_PER_DAY]:
            state["open"].append({
                "symbol": sym, "signal_date": latest_ds,
                "signal_close": sig["signal_close"],
                "atr_pct": sig["atr_pct"], "ret5_pct": sig["ret5_pct"],
                "entry_date": None, "entry": None, "target": None,
                "sl": None, "sessions_held": 0,
                "last_close": sig["signal_close"], "return_pct": None,
            })
            print("New pick:", sym, "close", sig["signal_close"],
                  "ATR%", sig["atr_pct"], "ret5%", sig["ret5_pct"],
                  flush=True)
        state["last_signal_date"] = latest_ds
    else:
        print("No new session since last run - signals skipped.",
              flush=True)

    state["scoreboard"] = scoreboard(state["closed"])
    state["updated_at"] = now_ist.isoformat(timespec="seconds")

    # Write only if something other than the timestamp changed, so a
    # same-evening re-run produces no commit.
    old = load_state()
    def strip(s):
        return {k: v for k, v in s.items() if k != "updated_at"}
    if strip(old) == strip(state) and os.path.exists(SWING_JSON):
        print("No changes - swing.json left as is.")
        return 0
    with open(SWING_JSON, "w") as f:
        json.dump(state, f, indent=1)
    print("Saved", SWING_JSON, "| open:", len(state["open"]),
          "| closed:", len(state["closed"]),
          "| scoreboard:", state["scoreboard"], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
