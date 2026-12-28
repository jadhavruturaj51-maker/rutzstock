#!/usr/bin/env python3
"""
F&O 9:50 Scanner - independent version (runs on GitHub Actions, free).

Three scanners shown on the website, evaluated every trading day at 9:50
IST on all NSE F&O stocks:

  Scanner A "RJ Scanner"     - RJ's original 12 criteria, unchanged.
  Scanner C "One-Direction"  - Scanner B's final picks, filtered by two
                               clean-trend gates (no replacement picks):
                               efficiency ratio of the 09:15-09:45 morning
                               move >= 0.5, and the signed move by 9:50
                               within 0.8%-2.0%.
  Scanner D "Strict"         - the strict one-direction winners criteria:
                               each stock judged in its OWN direction
                               (sign of 9:50 price vs previous close,
                               Nifty ignored), 7/7 morning candles on the
                               EMA20 side with no wick cross, directional
                               15m RSI >= 60, EMA10 beyond EMA20 with both
                               EMAs sloping in direction, previous-day
                               high/low broken in the morning, first 5m and
                               15m candle bodies and the gap all in
                               direction, EMA20 distance >= 3.0%, morning
                               volume >= 3.0x, move by 9:50 >= 3.0%.

Scanner B "Muse Scanner" (V2-Quality rules + RSI extreme exclusion) is
still computed internally - Scanner C is derived from its picks - but it
is no longer shown on the website (removed 2026-11-28 on RJ's instruction);
its data stays in results.json until the live A-vs-B chat comparison ends
(2026-12-04).

Data source: Yahoo Finance (free) via yfinance - the same source the
backtests were validated on. Criterion 11 (no event today) cannot be
Criterion 10 (OI buildup) is checked on LIVE runs only, from
Moneycontrol's live OI change for the near-month future (finalist
stocks only). Criterion 11 (no event today) is checked on LIVE runs
from 2026-11-19, via Moneycontrol board-meeting pages plus Yahoo's
calendar (earnings and ex-dividend dates); split/bonus ex-dates and
just-declared interim dividends can still be missed. Anything that
cannot be fetched stays unchecked. PASSED is shown as x/12 - the
maximum is 12/12 when both live checks pass, 11/12 with OI only,
otherwise 10/12, as in the backtests.

Definitions (identical to the validated backtest code):
  - "9:50 price" = close of the 09:45 five-minute candle.
  - Volume window = candles 09:20-09:45 vs same window, prev 10 trading days.
  - VWAP from candles 09:15-09:45 (typical price x volume).
  - Opening range = first 15 minutes (candles 09:15, 09:20, 09:25).
  - EMA10/EMA20 and RSI(14) Wilder on 15m candles, value of the candle
    labelled 09:30 (the last completed 15m candle before 9:50).
  - Market side: Nifty 9:50 price vs previous close -> LONG or SHORT.
  - Sector strength = mean move of the sector's F&O stocks at 9:50.

Usage:
  python scanner.py                      live run for today (waits for the
                                         09:45 candle; exits quietly on
                                         market holidays)
  python scanner.py --date 2026-11-13    evaluate a past trading day
  python scanner.py --date 2026-11-13 --backfill
                                         same, but record it in
                                         docs/results.json as a backtest day
  python scanner.py --date 2026-11-13 --dry-run
                                         print only, write nothing
"""
import argparse, csv, io, json, os, re, sys, time
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import yfinance as yf

IST = ZoneInfo("Asia/Kolkata")
HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "docs", "results.json")
SYMBOLS_FILE = os.path.join(HERE, "fo_symbols.txt")
SECTORS_FILE = os.path.join(HERE, "sectors.json")
MC_CODES_FILE = os.path.join(HERE, "mc_codes.json")

WIN = {"09:20", "09:25", "09:30", "09:35", "09:40", "09:45"}   # volume window
EARLY = {"09:15", "09:20", "09:25", "09:30", "09:35", "09:40", "09:45"}
ORNG = {"09:15", "09:20", "09:25"}                              # opening range


# ---------------------------------------------------------------- OI (live)
_MC_CODES = None
_MC_SESSION = None


def _mc_codes():
    global _MC_CODES
    if _MC_CODES is None:
        try:
            _MC_CODES = json.load(open(MC_CODES_FILE))
        except Exception:
            _MC_CODES = {}
    return _MC_CODES


def _mc_session():
    global _MC_SESSION
    if _MC_SESSION is None:
        _MC_SESSION = requests.Session()
        _MC_SESSION.headers.update({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"})
    return _MC_SESSION


_MONTHS = {"Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4, "May": 5, "Jun": 6,
           "Jul": 7, "Aug": 8, "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12}


def fetch_event_today(symbol, ds):
    """Is there a same-day event (criterion 11) for this symbol on ds
    (YYYY-MM-DD)? Sources: Moneycontrol's per-stock Board Meetings page
    (results / fund raising / dividend meetings) and Yahoo's calendar
    (earnings date, ex-dividend date). Returns True (event), False
    (sources checked, no event) or None (nothing could be fetched).
    Known gap: ex-dates for splits/bonus and just-declared interim
    dividends can be missing or stale in these free sources."""
    target = ds
    found = False
    checked = False
    info = _mc_codes().get(symbol)
    if info:
        S = _mc_session()
        for slug in info.get("slugs", []):
            url = ("https://www.moneycontrol.com/company-facts/%s/board-meetings/%s/"
                   % (slug, info["code"]))
            try:
                r = S.get(url, timeout=20)
                if r.status_code != 200:
                    continue
                text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", r.text))
                i = text.find("Meeting Date")
                if i < 0:
                    continue
                block = text[i:i + 4000]
                for dnum, mon, yr in re.findall(r"(\d{1,2}) ([A-Za-z]{3}), (\d{4})", block):
                    if _MONTHS.get(mon) is None:
                        continue
                    dstr = "%04d-%02d-%02d" % (int(yr), _MONTHS[mon], int(dnum))
                    checked = True
                    if dstr == target:
                        found = True
                break
            except Exception:
                continue
    try:
        cal = yf.Ticker(symbol + ".NS").calendar
        if cal:
            checked = True
            for key in ("Earnings Date", "Ex-Dividend Date"):
                v = cal.get(key)
                vals = v if isinstance(v, (list, tuple)) else [v]
                for x in vals:
                    if x is not None and str(x)[:10] == target:
                        found = True
    except Exception:
        pass
    if found:
        return True
    return False if checked else None


def fetch_oi_chg_pct(symbol):
    """Live OI change % of the symbol's near-month future, from
    Moneycontrol (free, no login). Positive = OI buildup today.
    Returns None when the value cannot be fetched or parsed."""
    info = _mc_codes().get(symbol)
    if not info:
        return None
    _MC_SESSION_USED = _mc_session()
    for slug in info.get("slugs", []):
        url = ("https://www.moneycontrol.com/india/fnoquote/%s/%s"
               % (slug, info["code"]))
        for _try in range(2):
            try:
                r = _MC_SESSION_USED.get(url, timeout=20)
                if r.status_code != 200:
                    break
                text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", r.text))
                m = re.search(r"Open Int\. Chg % (-?[\d.]+)", text)
                if m:
                    return float(m.group(1))
                break
            except Exception:
                time.sleep(1)
    return None


# ---------------------------------------------------------------- universe
def load_universe():
    """F&O symbol list: fresh from NSE when reachable, else the bundled copy."""
    syms = []
    try:
        r = requests.get("https://nsearchives.nseindia.com/content/fo/fo_mktlots.csv",
                         headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
        rows = list(csv.reader(io.StringIO(r.text)))
        skip = {"NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "NIFTYFPI",
                "NIFTYNXT50", "Symbol"}
        for row in rows:
            if len(row) < 2:
                continue
            s = row[1].strip()
            if s and s not in skip and s not in syms and row[0].strip().upper() != "UNDERLYING":
                syms.append(s)
        syms = [s for s in syms if any(ch.isalpha() for ch in s)]
    except Exception as e:
        print("NSE list fetch failed, using bundled list:", e, flush=True)
    if len(syms) < 100:
        syms = [l.strip() for l in open(SYMBOLS_FILE) if l.strip()]
    return syms


def load_sectors():
    if os.path.exists(SECTORS_FILE):
        return json.load(open(SECTORS_FILE))
    return {}


# ---------------------------------------------------------------- download
def _split(df, tickers):
    out = {}
    if df is None or len(df) == 0:
        return out
    for t in tickers:
        try:
            sub = df[t] if isinstance(df.columns, pd.MultiIndex) else df
            sub = sub.dropna(how="all")
            if len(sub):
                out[t] = sub
        except Exception:
            pass
    return out


def download_all(tickers, interval, period, batch=40):
    data = {}
    for i in range(0, len(tickers), batch):
        chunk = tickers[i:i + batch]
        try:
            df = yf.download(chunk, period=period, interval=interval,
                             group_by="ticker", auto_adjust=False,
                             threads=True, progress=False)
            data.update(_split(df, chunk))
        except Exception as e:
            print("batch error", interval, i, e, flush=True)
        time.sleep(1)
    return data


def _flat(df):
    """Single-ticker yfinance frames can carry (field, ticker) columns."""
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = df.columns.get_level_values(0)
    return df


def norm_daily(df):
    d = _flat(df).copy()
    idx = pd.DatetimeIndex(d.index)
    if idx.tz is not None:
        idx = idx.tz_convert("Asia/Kolkata").tz_localize(None)
    d.index = idx.normalize()
    return d


def norm_intra(df):
    d = _flat(df).copy()
    idx = pd.DatetimeIndex(d.index)
    if idx.tz is None:
        idx = idx.tz_localize("Asia/Kolkata")
    else:
        idx = idx.tz_convert("Asia/Kolkata")
    d.index = idx
    return d


# ---------------------------------------------------------------- per-symbol stats
def day_stats(intr_day):
    """Stats for one symbol on one date from its 5m frame of that day."""
    m = intr_day.index.strftime("%H:%M")
    c945 = intr_day[m == "09:45"]
    if not len(c945):
        return None
    early = intr_day[np.isin(m, list(EARLY))]
    tp = (early["High"] + early["Low"] + early["Close"]) / 3
    vsum = float(early["Volume"].sum())
    vwap = float((tp * early["Volume"]).sum() / vsum) if vsum > 0 else float(tp.mean())
    orng = intr_day[np.isin(m, list(ORNG))]
    # Kaufman efficiency ratio of the morning move: |C - O| / sum |changes|
    # over [open of the 09:15 candle, closes of the 09:15..09:45 candles].
    c915 = intr_day[m == "09:15"]
    er = None
    if len(c915) and len(early):
        pts = [float(c915["Open"].iloc[0])] + [float(x) for x in early["Close"]]
        path = sum(abs(pts[i + 1] - pts[i]) for i in range(len(pts) - 1))
        if path > 0:
            er = abs(pts[-1] - pts[0]) / path
    return {
        "p950": float(c945["Close"].iloc[0]),
        "open": float(intr_day["Open"].iloc[0]),
        "vol_win": float(intr_day[np.isin(m, list(WIN))]["Volume"].sum()),
        "vwap": vwap,
        "orh": float(orng["High"].max()), "orl": float(orng["Low"].min()),
        "er": er,
    }


def ema15(intr):
    """15m candles with EMA10/EMA20 and Wilder RSI(14), continuous series."""
    agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    r = intr.resample("15min").agg(agg).dropna(subset=["Close"])
    if not len(r):
        return None
    r["EMA10"] = r["Close"].ewm(span=10, adjust=False).mean()
    r["EMA20"] = r["Close"].ewm(span=20, adjust=False).mean()
    delta = r["Close"].diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    avg_loss = loss.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    r["RSI"] = 100 - 100 / (1 + rs)
    r.loc[avg_loss == 0, "RSI"] = 100.0
    return r


def ema_rsi_at(intr, ds):
    """EMA10/EMA20 and Wilder RSI(14) on 15m candles, at the 09:30 candle."""
    r = ema15(intr)
    if r is None:
        return None, None, None
    etime = pd.Timestamp(f"{ds} 09:30:00", tz="Asia/Kolkata")
    if etime not in r.index:
        return None, None, None
    row = r.loc[etime]
    rsi = float(row["RSI"]) if pd.notna(row["RSI"]) else None
    return float(row["EMA10"]), float(row["EMA20"]), rsi


# ---------------------------------------------------------------- Scanner D
D_FAIL_NAMES = {"candles": "candles on EMA20 side", "wick": "wick cross",
                "rsi": "RSI 60+", "ema_order": "EMA order",
                "ema_slope": "EMA slope", "broke_pdh": "previous day high",
                "broke_pdl": "previous day low", "body15": "15m body",
                "body5": "5m body", "gap": "gap", "ema20_dist": "EMA20 distance 3%",
                "vol": "volume 3x", "move": "move 3%"}


# ---------------------------------------------------------------- OG Scanner (13 criteria — exact Tab scan.py)
OG_FAIL_NAMES = {
    "1_market_side": "market direction",
    "2_volume_2x": "volume 2x (10d & 15d)",
    "3_breakout_PWH": "PWH breakout (15m close)",
    "3_breakdown_PWL": "PWL breakdown (15m close)",
    "4_breakout_PDH": "PDH breakout (15m close)",
    "4_breakdown_PDL": "PDL breakdown (15m close)",
    "5_15m_ema_10_20": "15m EMA 10/20",
    "6_sector_strength": "sector top 5",
    "A_vwap": "VWAP",
    "B_opening_range": "opening range",
    "D_gap_under_3": "gap under 3%",
    "H_move_under_2_5": "move under 2.5%",
    "E_oi_buildup": "OI buildup",
    "F_no_event_today": "event today",
    "G_risk_reward_2": "risk:reward 1:2",
}


def _og_tick(x):
    return round(round(float(x) / 0.05) * 0.05, 2)


def _og_market_direction(nifty_d, nifty_5, ds, date, prev, base, vix_d=None):
    """5-signal market mood (-5..+5) matching Tab scan.py exactly."""
    nday = nifty_5[nifty_5.index.strftime("%Y-%m-%d") == ds]
    nc = nday[nday.index.strftime("%H:%M") == "09:45"]
    if not len(nc) or prev not in nifty_d.index:
        return "SIDEWAYS", 0, None
    n_last = float(nc["Close"].iloc[0])
    n_prev = float(nifty_d.loc[prev, "Close"])
    n_open = float(nday["Open"].iloc[0])
    n_pct = (n_last / n_prev - 1) * 100
    n_vs_open = (n_last / n_open - 1) * 100

    # 15m Nifty EMA10/EMA20 at completed 09:30 bar (09:30..09:45)
    n15_vote = 0
    nr = ema15(nifty_5)
    if nr is not None:
        et = pd.Timestamp(f"{ds} 09:30:00", tz="Asia/Kolkata")
        if et in nr.index:
            nrow = nr.loc[et]
            nlc, ne10, ne20 = float(nrow["Close"]), float(nrow["EMA10"]), float(nrow["EMA20"])
            if nlc > ne10 > ne20:
                n15_vote = 1
            elif nlc < ne10 < ne20:
                n15_vote = -1

    adv = sum(1 for b in base.values() if (b["st"]["p950"] / b["prev_close"] - 1) * 100 > 0)
    dec = sum(1 for b in base.values() if (b["st"]["p950"] / b["prev_close"] - 1) * 100 < 0)
    adr = adv / max(dec, 1)

    vix_vote = 0
    if vix_d is not None and len(vix_d):
        vp = vix_d[vix_d.index < date]
        if len(vp) and date in vix_d.index:
            vl = float(vix_d.loc[date, "Close"])
            vprev = float(vp["Close"].iloc[-1])
            if vprev > 0:
                vpct = (vl / vprev - 1) * 100
                vix_vote = 1 if vpct < -2.0 else (-1 if vpct > 2.0 else 0)

    score = (
        (1 if n_pct > 0.15 else (-1 if n_pct < -0.15 else 0))
        + n15_vote
        + (1 if n_vs_open > 0.10 else (-1 if n_vs_open < -0.10 else 0))
        + (1 if adr >= 1.5 else (-1 if adr <= 0.67 else 0))
        + vix_vote
    )
    direction = "BULLISH" if score >= 2 else ("BEARISH" if score <= -2 else "SIDEWAYS")
    og_side = "LONG" if direction == "BULLISH" else ("SHORT" if direction == "BEARISH" else None)
    return direction, score, og_side


def strict_features(intr, ds, prev_close, prev_high, prev_low, entry, vol_ratio):
    """The 12 strict one-direction checks for one symbol on one date,
    evaluated in the stock's OWN direction (sign of 9:50 price vs previous
    close; Nifty ignored). Ported exactly from
    ~/workspace/screener_backtest/strict_live_run_2026-11-27.py. Returns a
    dict of check values + match, or None when the symbol must be skipped
    (zero move vs previous close, or incomplete morning bars)."""
    move_vs_pc = (entry / prev_close - 1) * 100
    if move_vs_pc == 0 or np.isnan(move_vs_pc):
        return None
    s = 1 if move_vs_pc > 0 else -1
    day5 = intr[intr.index.strftime("%Y-%m-%d") == ds].sort_index()
    morn5 = day5[day5.index.strftime("%H:%M").isin(
        ["09:15", "09:20", "09:25", "09:30", "09:35", "09:40", "09:45"])]
    if len(morn5) != 7:
        return None
    r15 = ema15(intr)
    if r15 is None:
        return None
    t930 = pd.Timestamp(f"{ds} 09:30:00", tz="Asia/Kolkata")
    t915 = pd.Timestamp(f"{ds} 09:15:00", tz="Asia/Kolkata")
    if t930 not in r15.index or t915 not in r15.index:
        return None
    e10_last = float(r15.loc[t930, "EMA10"])
    e20_last = float(r15.loc[t930, "EMA20"])
    e10_prev2 = float(r15.loc[t915, "EMA10"])
    e20_prev2 = float(r15.loc[t915, "EMA20"])
    rsi = r15.loc[t930, "RSI"]
    rsi = float(rsi) if pd.notna(rsi) else None
    # running 15m EMA20 ("step"): for each 5m bar, the EMA20 of the last
    # completed 15m bin before that bar's bin (positional, like the live
    # script's prevpos = max(binpos - 1, 0)).
    steps = []
    for t in morn5.index:
        pos = r15.index.get_loc(t.floor("15min"))
        if isinstance(pos, slice):
            pos = pos.start
        prevpos = max(int(pos) - 1, 0)
        steps.append(float(r15["EMA20"].iloc[prevpos]))
    mO = morn5["Open"].to_numpy(float)
    mH = morn5["High"].to_numpy(float)
    mL = morn5["Low"].to_numpy(float)
    mC = morn5["Close"].to_numpy(float)
    mStep = np.array(steps)
    open0 = float(mO[0])
    candles = int(sum(1 for k in range(7)
                      if (s == 1 and mC[k] >= mStep[k]) or (s == -1 and mC[k] <= mStep[k])))
    wicks = int(sum(1 for k in range(7)
                    if (s == 1 and mL[k] < mStep[k]) or (s == -1 and mH[k] > mStep[k])))
    checks = {
        "candles": candles == 7,
        "wick": wicks == 0,
        "rsi": (rsi is not None and ((rsi >= 60) if s == 1 else (rsi <= 40))),
        "ema_order": (e10_last > e20_last) if s == 1 else (e10_last < e20_last),
        "ema_slope": ((e10_last > e10_prev2) and (e20_last > e20_prev2)) if s == 1
                     else ((e10_last < e10_prev2) and (e20_last < e20_prev2)),
        "broke_pdh": bool(mH.max() > prev_high) if s == 1 else bool(mL.min() < prev_low),
        "body15": (mC[2] / open0 - 1) * 100 * s > 0,
        "body5": (mC[0] / mO[0] - 1) * 100 * s > 0,
        "gap": (open0 / prev_close - 1) * 100 * s > 0,
        "ema20_dist": (entry / e20_last - 1) * 100 * s >= 3.0,
        "vol": vol_ratio >= 3.0,
        "move": move_vs_pc * s >= 3.0,
    }
    failed = []
    for key, ok in checks.items():
        if not ok:
            if key == "broke_pdh":
                failed.append(D_FAIL_NAMES["broke_pdh"] if s == 1 else D_FAIL_NAMES["broke_pdl"])
            else:
                failed.append(D_FAIL_NAMES[key])
    return {"side": "LONG" if s == 1 else "SHORT", "s": s,
            "candles_on_side": candles, "wick_crosses": wicks,
            "rsi": rsi, "ema20_dist": round(float((entry / e20_last - 1) * 100 * s), 3),
            "vol_ratio": round(float(vol_ratio), 3),
            "move_pc": round(float(move_vs_pc * s), 3),
            "checks": checks, "failed": failed,
            "passed": sum(1 for v in checks.values() if v),
            "match": all(checks.values())}


# ---------------------------------------------------------------- evaluation
def evaluate(date, daily, m5, nifty_d, nifty_5, sectors, syms, live_oi=False,
             live_events=False, vix_d=None):
    """Run all three scanners for one trading date. Returns a day dict or
    None when the date is not a trading day / data is missing."""
    ds = date.strftime("%Y-%m-%d")
    ref = daily.get("RELIANCE.NS")
    if ref is None:
        return None
    tdays = sorted(ref.index)
    prev_list = [x for x in tdays if x < date]
    if len(prev_list) < 10:
        return None
    prev = prev_list[-1]
    prev10 = prev_list[-10:]

    # Nifty direction at 9:50
    nday = nifty_5[nifty_5.index.strftime("%Y-%m-%d") == ds]
    nc = nday[nday.index.strftime("%H:%M") == "09:45"]
    if not len(nc):
        return None
    if prev in nifty_d.index:
        nprev_close = float(nifty_d.loc[prev, "Close"])
    else:
        # Yahoo sometimes drops a day from ^NSEI daily (2026-12-15 was
        # missing, which silently skipped the whole 2026-12-16 scan) -
        # fall back to the previous day's last 5m close.
        pday = nifty_5[nifty_5.index.strftime("%Y-%m-%d")
                       == prev.strftime("%Y-%m-%d")]
        if not len(pday):
            return None
        nprev_close = float(pday["Close"].iloc[-1])
    n950 = float(nc["Close"].iloc[0])
    nmove = (n950 / nprev_close - 1) * 100
    side = "LONG" if nmove > 0 else "SHORT"
    sgn = 1 if side == "LONG" else -1
    long_side = sgn > 0

    monday = date - pd.Timedelta(days=date.weekday())
    pw_start = monday - pd.Timedelta(days=7)
    pw_end = monday - pd.Timedelta(days=3)

    # first pass: prices, so sector means can be computed
    base = {}
    for sym in syms:
        t = sym + ".NS"
        if t not in daily or t not in m5:
            continue
        d = daily[t]
        past = d[d.index < date]
        if not len(past):
            continue
        prev_row_date = past.index[-1]
        intr = m5[t]
        iday = intr[intr.index.strftime("%Y-%m-%d") == ds]
        if not len(iday):
            continue
        st = day_stats(iday)
        if st is None:
            continue
        base[sym] = {"d": d, "past": past, "prev_row_date": prev_row_date,
                     "intr": intr, "st": st}
    if len(base) < 50:
        return None

    moves = {}
    for sym, b in base.items():
        prev_close = float(b["past"].loc[b["prev_row_date"], "Close"])
        b["prev_close"] = prev_close
        moves[sym] = (b["st"]["p950"] / prev_close - 1) * 100
    sec_moves = {}
    for sym, mv in moves.items():
        sec_moves.setdefault(sectors.get(sym, "Unknown"), []).append(mv)
    sec_mean = {k: float(np.mean(v)) for k, v in sec_moves.items()}
    ranked_desc = sorted(sec_mean.items(), key=lambda x: -x[1])
    top5 = {k for k, _ in ranked_desc[:5]}
    bottom5 = {k for k, _ in ranked_desc[-5:]}

    # Advance/Decline + sector % for display (RJ, 2026-12-25): 09:45 close
    # vs previous close across the F&O universe. Corporate-action artefacts
    # (|move| > 25%, e.g. split/bonus ex-date) are excluded from these
    # display stats only; scanner criteria above are unchanged.
    disp = {sym: mv for sym, mv in moves.items() if abs(mv) <= 25}
    breadth = {
        "advance": sum(1 for mv in disp.values() if mv > 0),
        "decline": sum(1 for mv in disp.values() if mv < 0),
        "flat": sum(1 for mv in disp.values() if mv == 0),
        "evaluated": len(disp),
    }
    # Per-stock 9:50 stats for the sector heatmap (RJ, 2026-12-28):
    # price, % move vs previous close, morning turnover 09:15-09:45
    # (typical price x volume, Rs crore) as the tile-size weight.
    stock_stats = {}
    for sym, mv in disp.items():
        intr = base[sym]["intr"]
        iday = intr[intr.index.strftime("%Y-%m-%d") == ds]
        early = iday[np.isin(iday.index.strftime("%H:%M"), list(EARLY))]
        tp = (early["High"] + early["Low"] + early["Close"]) / 3
        stock_stats[sym] = {
            "price": round(float(base[sym]["st"]["p950"]), 2),
            "pct": round(float(mv), 2),
            "turnover": round(float((tp * early["Volume"]).sum()) / 1e7, 2),
        }

    rows = []
    for sym, b in base.items():
        d, past, st = b["d"], b["past"], b["st"]
        p950, prev_close = st["p950"], b["prev_close"]
        prev_row = past.loc[b["prev_row_date"]]
        # volume ratio vs prev 10 trading days (same window)
        vols_prev = []
        for p in prev10:
            pds = p.strftime("%Y-%m-%d")
            pd_day = b["intr"][b["intr"].index.strftime("%Y-%m-%d") == pds]
            if len(pd_day):
                pst = day_stats(pd_day)
                if pst is not None:
                    vols_prev.append(pst["vol_win"])
        vol_ratio = (st["vol_win"] / float(np.mean(vols_prev))
                     if len(vols_prev) >= 5 and np.mean(vols_prev) > 0 else 0.0)
        # previous week high/low
        pw = past[(past.index >= pw_start) & (past.index <= pw_end)]
        if not len(pw):
            continue
        pwh = float(pw["High"].max()); pwl = float(pw["Low"].min())
        pdh = float(prev_row["High"]); pdl = float(prev_row["Low"])
        e10, e20, rsi = ema_rsi_at(b["intr"], ds)
        sec = sectors.get(sym, "Unknown")
        vwap = st["vwap"]
        openp = st["open"]
        gap = (openp / prev_close - 1) * 100
        move = (p950 / prev_close - 1) * 100
        vwap_dist = sgn * (p950 / vwap - 1) * 100
        sec_strength = sgn * sec_mean.get(sec, 0.0)

        fails = []
        if vol_ratio < 2:
            fails.append("volume")
        if long_side and p950 <= pwh:
            fails.append("pwh")
        if (not long_side) and p950 >= pwl:
            fails.append("pwl")
        if long_side and p950 <= pdh:
            fails.append("pdh")
        if (not long_side) and p950 >= pdl:
            fails.append("pdl")
        if e10 is None or e20 is None:
            fails.append("ema")
        elif long_side and (p950 <= e10 or p950 <= e20):
            fails.append("ema")
        elif (not long_side) and (p950 >= e10 or p950 >= e20):
            fails.append("ema")
        if long_side and sec not in top5:
            fails.append("sector")
        if (not long_side) and sec not in bottom5:
            fails.append("sector")
        if long_side and p950 <= vwap:
            fails.append("vwap")
        if (not long_side) and p950 >= vwap:
            fails.append("vwap")
        if long_side and p950 <= st["orh"]:
            fails.append("orange")
        if (not long_side) and p950 >= st["orl"]:
            fails.append("orange")
        if abs(gap) >= 3:
            fails.append("gap")
        if long_side and not (0 < move < 2.5):
            fails.append("move")
        if (not long_side) and not (-2.5 < move < 0):
            fails.append("move")

        # same-day close for scoring (known for past days; for live runs the
        # daily row holds the last price and is corrected on the next run)
        close = None
        if date in d.index:
            close = float(d.loc[date, "Close"])
        rows.append({
            "symbol": sym, "side": side, "entry": round(p950, 2),
            "fails": sorted(set(fails)), "vol_ratio": round(float(vol_ratio), 3),
            "vwap_dist": round(float(vwap_dist), 3),
            "sector_strength": round(float(sec_strength), 3),
            "sector": sec, "rsi": (round(float(rsi), 2) if rsi is not None else None),
            "close": close, "move_raw": round(float(move), 2),
            "move_signed": round(float(sgn * move), 3),
            "er": (round(float(st["er"]), 4) if st.get("er") is not None else None),
            "orh": st["orh"], "orl": st["orl"],
        })

    # ---- live OI state (criterion 10); only fetched on live runs, and
    # only for finalist / displayed rows (bounded fetch budget per run).
    oi_cache = {}
    oi_budget = [60]

    def oi_state(sym, fetch=False):
        if not live_oi:
            return "na", None
        if sym in oi_cache:
            v = oi_cache[sym]
        elif fetch and oi_budget[0] > 0:
            oi_budget[0] -= 1
            v = fetch_oi_chg_pct(sym)
            oi_cache[sym] = v
        else:
            return "na", None
        if v is None:
            return "na", None
        return ("pass" if v > 0 else "fail"), v

    ev_cache = {}
    ev_budget = [60]

    def ev_state(sym, fetch=False):
        if not live_events:
            return "na"
        if sym in ev_cache:
            return ev_cache[sym]
        if fetch and ev_budget[0] > 0:
            ev_budget[0] -= 1
            v = fetch_event_today(sym, ds)
            st = "na" if v is None else ("yes" if v else "no")
            ev_cache[sym] = st
            return st
        return "na"

    def live_passed(base, sym):
        p = base
        st, _ = oi_state(sym)
        if st == "pass":
            p += 1
        if ev_state(sym) == "no":
            p += 1
        return p

    def with_oi(d, sym):
        st, v = oi_state(sym)
        d["oi"] = st
        if v is not None:
            d["oi_chg_pct"] = round(float(v), 2)
        if live_events:
            d["event"] = ev_state(sym)
        return d

    # ---- display helpers (entry / SL / T1 reference levels, failed names)
    def levels(r):
        entry = r["entry"]
        if long_side:
            sl = round(float(r["orl"]), 2)
            if entry - sl <= 0:
                sl = round(entry * 0.98, 2)
            return sl, round(entry + 2 * (entry - sl), 2)
        sl = round(float(r["orh"]), 2)
        if sl - entry <= 0:
            sl = round(entry * 1.02, 2)
        return sl, round(entry - 2 * (sl - entry), 2)

    def disp(r, passed, failed_names=None):
        sl, t1 = levels(r)
        d = {"symbol": r["symbol"], "entry": r["entry"], "passed": passed,
             "move_pct": r["move_raw"], "sl": sl, "t1": t1}
        if failed_names is not None:
            d["failed"] = failed_names
        return d

    A_NAMES = {"volume": "volume 2x", "pwh": "previous week high",
               "pwl": "previous week low", "pdh": "previous day high",
               "pdl": "previous day low", "ema": "EMA 10/20",
               "sector": "sector top 5", "vwap": "VWAP",
               "orange": "opening range", "gap": "gap under 3%",
               "move": "move under 2.5%"}

    # ---- Scanner A: RJ's original criteria, 0 fails among the 10 checkable.
    a_rows = [r for r in rows if len(r["fails"]) == 0]
    a_rows.sort(key=lambda r: (-r["sector_strength"], -r["vwap_dist"]))
    a_pick_rows = []
    for r in a_rows:
        if len(a_pick_rows) >= 3:
            break
        _st, _ = oi_state(r["symbol"], fetch=True)
        if _st == "fail":
            continue
        if ev_state(r["symbol"], fetch=True) == "yes":
            continue
        a_pick_rows.append(r)
    a_pick_syms = {r["symbol"] for r in a_pick_rows}
    a_picks = []
    for r in a_pick_rows:
        d = disp(r, live_passed(10, r["symbol"]))
        if live_oi:
            d = with_oi(d, r["symbol"])
        a_picks.append(d)
    a_near_pool = [r for r in rows if r["symbol"] not in a_pick_syms]
    a_near_pool.sort(key=lambda r: (len(r["fails"]), -r["sector_strength"]))
    a_near = []
    for r in a_near_pool[:3]:
        _st, _ = oi_state(r["symbol"], fetch=True)
        _ev = ev_state(r["symbol"], fetch=True)
        _names = [A_NAMES.get(f, f) for f in r["fails"]]
        if _st == "fail":
            _names.append("OI buildup")
        if _ev == "yes":
            _names.append("event today")
        _total = 10 + (1 if _st != "na" else 0) + (1 if _ev != "na" else 0)
        d = disp(r, _total - len(_names), _names)
        if live_oi:
            d = with_oi(d, r["symbol"])
        a_near.append(d)

    # ---- Scanner B: V2-Quality pool -> quality gate -> cap 3 -> RSI filter.
    pool = []
    for r in rows:
        f = set(r["fails"]) - {"pwh", "pwl", "sector"}
        if r["vol_ratio"] >= 1.0:
            f.discard("volume")
        else:
            f.add("volume")
        if len(f) == 0 and r["vwap_dist"] >= 0.3:
            pool.append(r)
    if pool:
        ss = pd.Series([r["sector_strength"] for r in pool])
        vd = pd.Series([r["vwap_dist"] for r in pool])
        q_ss = ss.rank(pct=True).tolist()
        q_vd = vd.rank(pct=True).tolist()
        for r, a, b_ in zip(pool, q_ss, q_vd):
            r["q"] = a + b_
    gated = [r for r in pool
             if r["sector_strength"] >= 1.0 and r["vwap_dist"] >= 0.5]
    gated.sort(key=lambda r: -r["q"])
    b_pick_rows = []
    for r in gated:
        if len(b_pick_rows) >= 3:
            break
        if r["rsi"] is not None:
            if long_side and r["rsi"] > 80:
                continue
            if (not long_side) and r["rsi"] < 20:
                continue
        _st, _ = oi_state(r["symbol"], fetch=True)
        if _st == "fail":
            continue
        if ev_state(r["symbol"], fetch=True) == "yes":
            continue
        b_pick_rows.append(r)
    b_pick_syms = {r["symbol"] for r in b_pick_rows}

    # Scanner B judged by its own 10 checkable checks (market direction is
    # the 10th and is the same for every stock that day).
    def b_checks(r):
        ch = {
            "volume 1x": r["vol_ratio"] >= 1.0,
            "previous day high" if long_side else "previous day low":
                "pdh" not in r["fails"] and "pdl" not in r["fails"],
            "EMA 10/20": "ema" not in r["fails"],
            "opening range": "orange" not in r["fails"],
            "gap under 3%": "gap" not in r["fails"],
            "move under 2.5%": "move" not in r["fails"],
            "VWAP distance 0.5%": r["vwap_dist"] >= 0.5,
            "sector strength 1%": r["sector_strength"] >= 1.0,
            "RSI limit": (r["rsi"] is None or
                          (r["rsi"] <= 80 if long_side else r["rsi"] >= 20)),
        }
        if live_oi:
            _st, _ = oi_state(r["symbol"])
            ch["OI buildup"] = (True if _st == "pass" else
                                False if _st == "fail" else None)
        if live_events:
            _ev = ev_state(r["symbol"])
            ch["no event today"] = (True if _ev == "no" else
                                    False if _ev == "yes" else None)
        return ch

    def b_disp(r):
        ch = b_checks(r)
        passed = 1 + sum(1 for v in ch.values() if v)
        failed = [k for k, v in ch.items() if v is False]
        d = disp(r, passed, failed)
        if live_oi:
            d = with_oi(d, r["symbol"])
        return d

    b_picks = []
    for r in b_pick_rows:
        d = b_disp(r)
        d.pop("failed", None)
        d["passed"] = live_passed(10, r["symbol"])
        b_picks.append(d)
    pool_syms = {r["symbol"] for r in pool}
    b_near_rows = [r for r in pool if r["symbol"] not in b_pick_syms]
    b_near_rows.sort(key=lambda r: -r.get("q", 0))
    b_near_chosen = list(b_near_rows[:3])
    if len(b_near_chosen) < 3:
        rest = [r for r in rows
                if r["symbol"] not in b_pick_syms and r["symbol"] not in pool_syms]
        rest.sort(key=lambda r: (-sum(1 for v in b_checks(r).values() if v),
                                 -r["sector_strength"]))
        for r in rest:
            if len(b_near_chosen) >= 3:
                break
            b_near_chosen.append(r)
    for r in b_near_chosen:
        oi_state(r["symbol"], fetch=True)
        ev_state(r["symbol"], fetch=True)
    b_near = [b_disp(r) for r in b_near_chosen]

    # ---- Scanner C: Scanner B's final picks + two clean-trend gates,
    # no replacement picks: (a) efficiency ratio of the 09:15-09:45 morning
    # move >= 0.5; (b) signed move by 9:50 within 0.8%-2.0% inclusive.
    def c_checks(r):
        ch = {}
        for k, v in b_checks(r).items():
            if k == "move under 2.5%":
                ch["move band 0.8-2.0%"] = 0.8 <= r["move_signed"] <= 2.0
            else:
                ch[k] = v
        ch["efficiency ratio 0.5+"] = r.get("er") is not None and r["er"] >= 0.5
        return ch

    def c_disp(r):
        # failed names from c_checks (accurate), passed count on the
        # Scanner B convention (the 10 checkable checks), like b_disp.
        ch = b_checks(r)
        passed = 1 + sum(1 for v in ch.values() if v)
        failed = [k for k, v in c_checks(r).items() if v is False]
        d = disp(r, passed, failed)
        if live_oi:
            d = with_oi(d, r["symbol"])
        return d

    c_pick_rows = [r for r in b_pick_rows
                   if r.get("er") is not None and r["er"] >= 0.5
                   and 0.8 <= r["move_signed"] <= 2.0]
    c_pick_syms = {r["symbol"] for r in c_pick_rows}
    c_picks = []
    for r in c_pick_rows:
        d = c_disp(r)
        d.pop("failed", None)
        d["passed"] = live_passed(10, r["symbol"])
        c_picks.append(d)
    c_near_rows = [r for r in pool if r["symbol"] not in c_pick_syms]
    c_near_rows.sort(key=lambda r: (-sum(1 for v in c_checks(r).values() if v),
                                    -r.get("q", 0)))
    c_near_chosen = list(c_near_rows[:3])
    if len(c_near_chosen) < 3:
        rest = [r for r in rows
                if r["symbol"] not in c_pick_syms and r["symbol"] not in pool_syms]
        rest.sort(key=lambda r: (-sum(1 for v in c_checks(r).values() if v),
                                 -r["sector_strength"]))
        for r in rest:
            if len(c_near_chosen) >= 3:
                break
            c_near_chosen.append(r)
    for r in c_near_chosen:
        oi_state(r["symbol"], fetch=True)
        ev_state(r["symbol"], fetch=True)
    c_near = [c_disp(r) for r in c_near_chosen]

    # ---- Scanner D (Strict): the 12 winners conditions, each stock in
    # its OWN direction (sign of 9:50 price vs previous close; Nifty
    # ignored). Matches ranked by EMA20 distance, cap 3/day. No OI or
    # event checks - D's criteria are price/volume only.
    def s_levels(r, side_s):
        entry = r["entry"]
        if side_s == "LONG":
            sl = round(float(r["orl"]), 2)
            if entry - sl <= 0:
                sl = round(entry * 0.98, 2)
            return sl, round(entry + 2 * (entry - sl), 2)
        sl = round(float(r["orh"]), 2)
        if sl - entry <= 0:
            sl = round(entry * 1.02, 2)
        return sl, round(entry - 2 * (sl - entry), 2)

    def s_disp(r, passed, failed_names=None):
        sl, t1 = s_levels(r, r["strict"]["side"])
        d = {"symbol": r["symbol"], "side": r["strict"]["side"],
             "entry": r["entry"], "passed": passed,
             "move_pct": r["move_raw"], "sl": sl, "t1": t1}
        if failed_names is not None:
            d["failed"] = failed_names
        return d

    s_rows = []
    for sym, b in base.items():
        d, past, st = b["d"], b["past"], b["st"]
        prev_row = past.loc[b["prev_row_date"]]
        prev_close = float(prev_row["Close"])
        # morning volume ratio, same window/baseline as the rows loop;
        # the live strict script skips a symbol with <5 baseline days.
        vols_prev = []
        for p in prev10:
            pds = p.strftime("%Y-%m-%d")
            pd_day = b["intr"][b["intr"].index.strftime("%Y-%m-%d") == pds]
            if len(pd_day):
                pst = day_stats(pd_day)
                if pst is not None:
                    vols_prev.append(pst["vol_win"])
        if len(vols_prev) < 5 or float(np.mean(vols_prev)) <= 0:
            continue
        vol_ratio = st["vol_win"] / float(np.mean(vols_prev))
        sf = strict_features(b["intr"], ds, prev_close,
                             float(prev_row["High"]), float(prev_row["Low"]),
                             st["p950"], vol_ratio)
        if sf is None:
            continue
        r = {"symbol": sym, "side": sf["side"], "entry": round(st["p950"], 2),
             "move_raw": round(float((st["p950"] / prev_close - 1) * 100), 2),
             "orh": st["orh"], "orl": st["orl"], "strict": sf}
        s_rows.append(r)
    s_matches = [r for r in s_rows if r["strict"]["match"]]
    s_matches.sort(key=lambda r: (-r["strict"]["ema20_dist"], -r["strict"]["vol_ratio"]))
    s_pick_rows = s_matches[:3]
    s_pick_syms = {r["symbol"] for r in s_pick_rows}
    s_picks = [s_disp(r, 12) for r in s_pick_rows]
    s_near_rows = [r for r in s_rows if r["symbol"] not in s_pick_syms]
    s_near_rows.sort(key=lambda r: (-r["strict"]["passed"], -r["strict"]["ema20_dist"]))
    s_near = [s_disp(r, r["strict"]["passed"], r["strict"]["failed"])
              for r in s_near_rows[:3]]


    # ---- OG Scanner: exact 13-criteria Tab scanner (scan.py) ----
    prev15 = prev_list[-15:]
    og_dir, og_score, og_side = _og_market_direction(nifty_d, nifty_5, ds, date, prev, base, vix_d=vix_d)
    og_sides = [og_side] if og_side is not None else ["LONG", "SHORT"]
    og_all_evals = []
    for sd in og_sides:
        sgn_og = 1 if sd == "LONG" else -1
        # Top 20 F&O gainers (LONG) / losers (SHORT) by move %
        cand_list = []
        for sym, b in base.items():
            mv = moves[sym]
            if mv * sgn_og > 0:
                cand_list.append((sym, b, mv))
        cand_list.sort(key=lambda x: x[2], reverse=(sd == "LONG"))
        cand_list = cand_list[:20]

        for sym, b, mv in cand_list:
            d, past, st = b["d"], b["past"], b["st"]
            p950, prev_close = st["p950"], b["prev_close"]
            prev_row = past.loc[b["prev_row_date"]]
            iday = b["intr"][b["intr"].index.strftime("%Y-%m-%d") == ds]
            early_df = iday[iday.index.strftime("%H:%M").isin(EARLY)]
            if not len(early_df):
                continue

            # 1. market side
            c1 = (og_side == sd)

            # 2. volume >= 2x BOTH 10-day and 15-day same window (9:20..9:50)
            v10_list, v15_list = [], []
            for p_dt in prev15:
                pds = p_dt.strftime("%Y-%m-%d")
                p_day = b["intr"][b["intr"].index.strftime("%Y-%m-%d") == pds]
                if len(p_day):
                    pst = day_stats(p_day)
                    if pst is not None:
                        v15_list.append(pst["vol_win"])
                        if p_dt in prev10:
                            v10_list.append(pst["vol_win"])
            rvol10 = (st["vol_win"] / float(np.mean(v10_list))) if (len(v10_list) >= 10 and np.mean(v10_list) > 0) else float("nan")
            rvol15 = (st["vol_win"] / float(np.mean(v15_list))) if (len(v15_list) >= 15 and np.mean(v15_list) > 0) else float("nan")
            c2 = (not np.isnan(rvol10)) and (not np.isnan(rvol15)) and rvol10 >= 2.0 and rvol15 >= 2.0

            # 3 & 4. PWH/PWL & PDH/PDL breakout WITH at least one completed 15m close beyond level
            pw = past[(past.index >= pw_start) & (past.index <= pw_end)]
            pwh = float(pw["High"].max()) if len(pw) else float("nan")
            pwl = float(pw["Low"].min()) if len(pw) else float("nan")
            pdh = float(prev_row["High"])
            pdl = float(prev_row["Low"])
            r15 = ema15(b["intr"])
            c3 = False
            c4 = False
            e10_og, e20_og = None, None
            if r15 is not None:
                cutoff_ts = pd.Timestamp(f"{ds} 09:50:00", tz="Asia/Kolkata")
                r15_cut = r15[r15.index + pd.Timedelta(minutes=15) <= cutoff_ts]
                r15_day = r15_cut[r15_cut.index.strftime("%Y-%m-%d") == ds]
                if len(r15_cut):
                    e10_og = float(r15_cut["EMA10"].iloc[-1])
                    e20_og = float(r15_cut["EMA20"].iloc[-1])
                lvl_pw = pwh if sgn_og > 0 else pwl
                lvl_pd = pdh if sgn_og > 0 else pdl
                if not np.isnan(lvl_pw) and len(r15_day):
                    cb_pw = r15_day[(r15_day["Close"] - lvl_pw) * sgn_og > 0]
                    c3 = ((p950 - lvl_pw) * sgn_og > 0) and (len(cb_pw) > 0)
                if len(r15_day):
                    cb_pd = r15_day[(r15_day["Close"] - lvl_pd) * sgn_og > 0]
                    c4 = ((p950 - lvl_pd) * sgn_og > 0) and (len(cb_pd) > 0)

            # 5. 15m EMA10 & EMA20
            c5 = False
            if e10_og is not None and e20_og is not None:
                c5 = (p950 > e10_og and p950 > e20_og) if sgn_og > 0 else (p950 < e10_og and p950 < e20_og)

            # 6. Sector strength: top 5 / bottom 5, in trade direction, AND beating Nifty
            sec = sectors.get(sym)
            sp = sec_mean.get(sec) if sec else None
            rank_ok = (sec in top5) if sgn_og > 0 else (sec in bottom5)
            c6 = (sp is not None) and rank_ok and (sp * sgn_og > 0) and ((sp - float(nmove)) * sgn_og > 0)

            # A. VWAP
            cA = (p950 - st["vwap"]) * sgn_og > 0

            # B. Opening range (9:15-9:30)
            cB = (p950 > st["orh"]) if sgn_og > 0 else (p950 < st["orl"])

            # D. Gap < 3%
            gap_og = (st["open"] / prev_close - 1) * 100
            cD = abs(gap_og) < 3.0

            # H. Move < 2.5%
            cH = abs(mv) < 2.5

            # G. Risk:Reward >= 2.0 using 5m entry/SL and 60-day daily swing pivots
            l5 = early_df.iloc[-6:]
            if sgn_og > 0:
                og_entry = _og_tick(max(float(early_df["High"].iloc[-1]), p950) + 0.05)
                og_sl = _og_tick(float(l5["Low"].min()) - 0.05)
            else:
                og_entry = _og_tick(min(float(early_df["Low"].iloc[-1]), p950) - 0.05)
                og_sl = _og_tick(float(l5["High"].max()) + 0.05)
            og_risk = (og_entry - og_sl) * sgn_og
            og_t1 = _og_tick(og_entry + 2 * og_risk * sgn_og) if og_risk > 0 else round(p950, 2)
            lb = past.iloc[-60:]
            hi_arr, lo_arr = lb["High"].values, lb["Low"].values
            piv_hi = [float(hi_arr[i]) for i in range(len(hi_arr)) if hi_arr[i] == max(hi_arr[max(0, i - 2):i + 3])]
            piv_lo = [float(lo_arr[i]) for i in range(len(lo_arr)) if lo_arr[i] == min(lo_arr[max(0, i - 2):i + 3])]
            if sgn_og > 0:
                obst = [x for x in piv_hi if x > og_entry]
                nearest = min(obst) if obst else None
            else:
                obst = [x for x in piv_lo if x < og_entry]
                nearest = max(obst) if obst else None
            room_rr = ((nearest - og_entry) * sgn_og / og_risk) if (nearest and og_risk > 0) else float("inf")
            cG = (og_risk > 0) and (room_rr >= 2.0)

            # E. OI buildup & F. No event today (live fetch on top-20 candidates)
            oi_st, oi_v = oi_state(sym, fetch=True)
            ev_st = ev_state(sym, fetch=True)
            cE = (oi_st == "pass")
            cF = (ev_st == "no")

            checks_og = [
                ("1_market_side", c1),
                ("2_volume_2x", c2),
                ("3_breakout_PWH" if sgn_og > 0 else "3_breakdown_PWL", c3),
                ("4_breakout_PDH" if sgn_og > 0 else "4_breakdown_PDL", c4),
                ("5_15m_ema_10_20", c5),
                ("6_sector_strength", c6),
                ("A_vwap", cA),
                ("B_opening_range", cB),
                ("D_gap_under_3", cD),
                ("H_move_under_2_5", cH),
                ("E_oi_buildup", cE),
                ("F_no_event_today", cF),
                ("G_risk_reward_2", cG),
            ]
            # For non-live backtest runs, OI & events cannot be checked; exclude them from failed text like RJ scanner
            og_passed = sum(1 for _, ok in checks_og if ok)
            og_failed_keys = []
            for ck, ok in checks_og:
                if not ok:
                    if (not live_oi) and ck == "E_oi_buildup":
                        continue
                    if (not live_events) and ck == "F_no_event_today":
                        continue
                    og_failed_keys.append(ck)
            all_pass_og = (og_side is not None) and (og_passed == 13)
            # rank_score matching scan.py
            lvl_best = max(pdh, pwh if not np.isnan(pwh) else pdh) if sgn_og > 0 else min(pdl, pwl if not np.isnan(pwl) else pdl)
            brk_dist = (p950 / lvl_best - 1) * 100 * sgn_og
            edist = ((p950 / e20_og - 1) * 100) if e20_og else 0.0
            rscore = (
                min(0.0 if np.isnan(rvol10) else rvol10, 6.0)
                + min(abs(sp or 0.0), 3.0)
                + (1.0 if 0.2 <= brk_dist <= 1.5 else 0.3)
                + max(0.0, 1.5 - abs(edist)) * 0.7
                + min(99.0 if room_rr == float("inf") else room_rr, 4.0) * 0.3
            )
            item = {
                "symbol": sym,
                "side": sd,
                "entry": round(og_entry, 2) if og_risk > 0 else round(p950, 2),
                "sl": round(og_sl, 2) if og_risk > 0 else None,
                "t1": round(og_t1, 2) if og_risk > 0 else None,
                "move_pct": round(float(mv), 2),
                "passed": og_passed,
                "of": 13,
                "failed": [OG_FAIL_NAMES.get(k, k) for k in og_failed_keys],
                "all_pass": all_pass_og,
                "rank_score": round(rscore, 3),
                "oi": oi_st,
                "event": ev_st,
            }
            if oi_v is not None:
                item["oi_chg_pct"] = round(float(oi_v), 2)
            og_all_evals.append(item)

    og_pick_rows = sorted([x for x in og_all_evals if x["all_pass"]], key=lambda x: -x["rank_score"])[:3]
    og_pick_syms = {x["symbol"] for x in og_pick_rows}
    og_near_rows = sorted([x for x in og_all_evals if x["symbol"] not in og_pick_syms], key=lambda x: -x["passed"])[:3]

    def _og_clean(x, is_pick=False):
        d = {k: x[k] for k in ("symbol", "side", "entry", "move_pct", "passed", "of") if k in x}
        if x.get("sl") is not None:
            d["sl"] = x["sl"]
        if x.get("t1") is not None:
            d["t1"] = x["t1"]
        if not is_pick:
            d["failed"] = x["failed"]
        if live_oi:
            d["oi"] = x["oi"]
            if "oi_chg_pct" in x:
                d["oi_chg_pct"] = x["oi_chg_pct"]
        if live_events:
            d["event"] = x["event"]
        return d

    og_picks = [_og_clean(x, True) for x in og_pick_rows]
    og_near = [_og_clean(x, False) for x in og_near_rows]

    return {"date": ds, "side": side, "nifty_move_pct": round(float(nmove), 2),
            "breadth": breadth, "stock_stats": stock_stats,
            "rj": {"picks": a_picks, "near": a_near, "no_pick": len(a_picks) == 0},
            "claude": {"picks": b_picks, "near": b_near, "no_pick": len(b_picks) == 0},
            "trend": {"picks": c_picks, "near": c_near, "no_pick": len(c_picks) == 0},
            "strict": {"picks": s_picks, "near": s_near, "no_pick": len(s_picks) == 0},
            "og": {"picks": og_picks, "near": og_near, "no_pick": len(og_picks) == 0, "market_dir": og_dir, "market_score": og_score},
            "_rows": rows}


# ---------------------------------------------------------------- results store
def load_results():
    if os.path.exists(RESULTS):
        return json.load(open(RESULTS))
    return {"updated_at": None, "days": []}


def scoreboard(days):
    out = {}
    for key in ("og", "rj", "claude", "trend", "strict"):
        # days counted per scanner: a scanner only counts days on which it
        # has an entry (Strict starts 2026-11-23, the others cover all days).
        key_days = [d for d in days if key in d]
        picks = [p for d in key_days for p in (d.get(key) or {}).get("picks", [])]
        scored = [p for p in picks if p.get("return_pct") is not None]
        out[key] = {
            "days": len(key_days),
            "picks": len(picks),
            "scored": len(scored),
            "positive": sum(1 for p in scored if p["return_pct"] > 0),
            "pct_positive": (round(100 * sum(1 for p in scored if p["return_pct"] > 0) / len(scored), 1)
                             if scored else None),
            "avg_return": (round(float(np.mean([p["return_pct"] for p in scored])), 2)
                           if scored else None),
        }
    return out


def save_results(store):
    store["days"].sort(key=lambda d: d["date"], reverse=True)
    store["scoreboard"] = scoreboard(store["days"])
    store["updated_at"] = datetime.now(IST).isoformat(timespec="seconds")
    with open(RESULTS, "w") as f:
        json.dump(store, f, indent=1)


def score_pending(store, daily):
    """Fill return_pct for picks from earlier days using daily closes."""
    for d in store["days"]:
        date = pd.Timestamp(d["date"])
        for key in ("og", "rj", "claude", "trend", "strict"):
            for p in (d.get(key) or {}).get("picks", []):
                if p.get("return_pct") is not None:
                    continue
                t = p["symbol"] + ".NS"
                if t in daily and date in daily[t].index:
                    close = float(daily[t].loc[date, "Close"])
                    # Strict picks carry their own side; A/B/C picks use
                    # the day's side (they have no per-pick side field).
                    psgn = 1 if p.get("side", d["side"]) == "LONG" else -1
                    p["close"] = round(close, 2)
                    p["return_pct"] = round(psgn * (close / p["entry"] - 1) * 100, 2)


# ------------------------------------------------- top section (RJ, 2026-12-25)
# Screenshot-style tables above the scanners: NSE sector indices
# (Sector | Price %) and Category | Adv / Dec. Percentages are the 09:45
# candle close vs the previous trading day's last 5m close (Yahoo daily
# closes for sector indices are stale/missing, so the 5m series is used
# for both sides). Display only; scanner criteria are unchanged.
SECTOR_INDICES = [
    ("METAL", "^CNXMETAL"), ("ENERGY", "^CNXENERGY"),
    ("COMMODITIES", "^CNXCMDT"), ("PSU BANK", "^CNXPSUBANK"),
    ("BANKNIFTY", "^NSEBANK"), ("FINNIFTY", "^CNXFIN"),
    ("REALTY", "^CNXREALTY"), ("MIDCAP SELECT", "^NSEMDCP50"),
    ("PHARMA", "^CNXPHARMA"), ("CONSUMER DURABLES", "^CNXCONSUM"),
    ("NIFTY IT", "^CNXIT"), ("AUTO", "^CNXAUTO"),
    ("MEDIA", "^CNXMEDIA"), ("FMCG", "^CNXFMCG"),
]
# Nifty 50 constituents (current list since 30 Sep 2026: BSE in, Wipro
# out, TMPV for Tata Motors PV).
NIFTY50 = ["ADANIENT", "ADANIPORTS", "APOLLOHOSP", "ASIANPAINT",
           "AXISBANK", "BAJAJ-AUTO", "BAJFINANCE", "BAJAJFINSV", "BEL",
           "BHARTIARTL", "BSE", "CIPLA", "COALINDIA", "DRREDDY",
           "EICHERMOT", "ETERNAL", "GRASIM", "HCLTECH", "HDFCBANK",
           "HDFCLIFE", "HINDALCO", "HINDUNILVR", "ICICIBANK", "INDIGO",
           "INFY", "ITC", "JIOFIN", "JSWSTEEL", "KOTAKBANK", "LT",
           "M&M", "MARUTI", "MAXHEALTH", "NESTLEIND", "NTPC", "ONGC",
           "POWERGRID", "RELIANCE", "SBIN", "SBILIFE", "SHRIRAMFIN",
           "SUNPHARMA", "TATACONSUM", "TATASTEEL", "TCS", "TECHM",
           "TITAN", "TMPV", "TRENT", "ULTRACEMCO"]
BANKNIFTY_CONS = ["HDFCBANK", "ICICIBANK", "SBIN", "AXISBANK",
                  "KOTAKBANK", "INDUSINDBK", "BANKBARODA", "PNB",
                  "CANBK", "FEDERALBNK", "IDFCFIRSTB", "AUBANK",
                  "BANDHANBNK", "RBLBANK"]
# Sector index -> F&O stocks for the click-to-open heatmap (RJ,
# 2026-12-28). Approximation built from sectors.json groups + known
# constituents (official index membership is not in the free data);
# a stock can sit in several sectors, as in the real indices.
# MIDCAP SELECT has no midcap flag in the data: proxy = F&O stocks
# outside the Nifty 50, heatmap shows its top turnover tiles.
SECTOR_STOCKS = {
    "METAL": ["ADANIENT", "APLAPOLLO", "COALINDIA", "HINDALCO",
              "HINDZINC", "JINDALSTEL", "JSWSTEEL", "NATIONALUM",
              "NMDC", "SAIL", "TATASTEEL", "VEDL"],
    "ENERGY": ["ADANIENT", "ADANIPOWER", "BPCL", "COALINDIA", "GAIL",
               "HINDPETRO", "IOC", "JSWENERGY", "NTPC", "OIL", "ONGC",
               "PETRONET", "POWERGRID", "RELIANCE", "TATAPOWER"],
    "PSU BANK": ["BANKBARODA", "BANKINDIA", "CANBK", "INDIANB",
                 "MAHABANK", "PNB", "SBIN", "UNIONBANK"],
    "BANKNIFTY": BANKNIFTY_CONS,
    "FINNIFTY": ["AXISBANK", "BAJAJFINSV", "BAJFINANCE", "BSE",
                 "CHOLAFIN", "HDFCBANK", "HDFCLIFE", "ICICIBANK",
                 "IRFC", "JIOFIN", "KOTAKBANK", "LICHSGFIN", "LTF",
                 "MUTHOOTFIN", "PFC", "RECLTD", "SBILIFE", "SBIN",
                 "SHRIRAMFIN"],
    "REALTY": ["DLF", "GODREJPROP", "LODHA", "OBEROIRLTY",
               "PHOENIXLTD", "PRESTIGE"],
    "PHARMA": ["ALKEM", "AUROPHARMA", "BIOCON", "CIPLA", "DIVISLAB",
               "DRREDDY", "GLENMARK", "LAURUSLABS", "LUPIN", "MANKIND",
               "SUNPHARMA", "TORNTPHARM", "ZYDUSLIFE"],
    "CONSUMER DURABLES": ["AMBER", "BLUESTARCO", "CROMPTON", "DIXON",
                          "HAVELLS", "KALYANKJIL", "PAGEIND", "TITAN",
                          "VOLTAS"],
    "NIFTY IT": ["COFORGE", "HCLTECH", "INFY", "KPITTECH", "LTM",
                 "MPHASIS", "OFSS", "PERSISTENT", "TATAELXSI", "TCS",
                 "TECHM", "WIPRO"],
    "AUTO": ["ASHOKLEY", "BAJAJ-AUTO", "BOSCHLTD", "EICHERMOT",
             "FORCEMOT", "HEROMOTOCO", "HYUNDAI", "M&M", "MARUTI",
             "MOTHERSON", "SONACOMS", "TMPV", "TVSMOTOR", "UNOMINDA"],
    "MEDIA": ["BHARTIARTL", "IDEA", "INDUSTOWER", "NAUKRI"],
}


def sector_members(name, sectors, universe):
    """F&O stock list for a sector index (see SECTOR_STOCKS note)."""
    if name in SECTOR_STOCKS:
        # F&O only (RJ 28 Dec 2026): never show non-F&O stocks in a sector.
        return [s for s in SECTOR_STOCKS[name] if s in set(universe)]
    if name == "COMMODITIES":
        return [s for s in universe
                if sectors.get(s) in ("Basic Materials", "Energy")]
    if name == "FMCG":
        return [s for s in universe
                if sectors.get(s) == "Consumer Defensive"]
    if name == "MIDCAP SELECT":
        return [s for s in universe if s not in NIFTY50]
    return []


def _move_950(df, ds):
    """% move of the 09:45 candle close on ds vs the previous trading
    day's last 5m close; None when either side is missing."""
    try:
        d = norm_intra(df).dropna(subset=["Close"])
        days = d.index.strftime("%Y-%m-%d")
        cur = d[(days == ds) & (d.index.strftime("%H:%M") == "09:45")]
        prev_days = sorted({x for x in days if x < ds})
        if not len(cur) or not prev_days:
            return None
        prev = d[days == prev_days[-1]]
        if not len(prev):
            return None
        return (float(cur["Close"].iloc[0])
                / float(prev["Close"].iloc[-1]) - 1) * 100
    except Exception:
        return None


def fetch_top_section(date, breadth, stock_stats=None, generic_sectors=None,
                      universe=None):
    """Sector index table + Adv/Dec categories for the day. Any fetch
    failure omits that row; this must never break the scan."""
    ds = date.strftime("%Y-%m-%d")
    tickers = ([t for _, t in SECTOR_INDICES]
               + [s + ".NS" for s in NIFTY50 + BANKNIFTY_CONS])
    try:
        raw = download_all(sorted(set(tickers)), "5m", "10d")
    except Exception as e:
        print("top section download failed:", e, flush=True)
        raw = {}
    sectors = []
    for name, t in SECTOR_INDICES:
        mv = _move_950(raw[t], ds) if t in raw else None
        if mv is not None:
            sectors.append({"name": name, "pct": round(float(mv), 2)})
    sectors.sort(key=lambda x: -x["pct"])

    def adv_dec(syms):
        adv = dec = 0
        for sym in syms:
            t = sym + ".NS"
            mv = _move_950(raw[t], ds) if t in raw else None
            if mv is None:
                continue
            if mv > 0:
                adv += 1
            elif mv < 0:
                dec += 1
        return adv, dec

    categories = [{"name": "FNO Stocks",
                   "advance": breadth["advance"],
                   "decline": breadth["decline"]}]
    for label, syms in (("NIFTY", NIFTY50), ("BANKNIFTY", BANKNIFTY_CONS)):
        adv, dec = adv_dec(syms)
        if adv + dec:
            categories.append({"name": label, "advance": adv, "decline": dec})
    top = {"sectors": sectors, "categories": categories}
    if stock_stats:
        # Heatmap data: per-stock stats once + sector membership lists.
        top["stocks"] = stock_stats
        top["sector_members"] = {
            name: [s for s in sector_members(name, generic_sectors or {},
                                             universe or [])
                   if s in stock_stats]
            for name, _ in SECTOR_INDICES}
    return top


def record_day(store, day, source, rows_by_symbol):
    """Insert/replace a day entry, scoring its picks when closes are known."""
    entry = {"date": day["date"], "source": source, "side": day["side"],
             "nifty_move_pct": day["nifty_move_pct"],
             "breadth": day.get("breadth"),
             "top": day.get("top"),
             "rj": day["rj"], "claude": day["claude"], "trend": day["trend"],
             "strict": day["strict"], "og": day["og"]}
    for key in ("og", "rj", "claude", "trend", "strict"):
        for p in entry[key]["picks"]:
            r = rows_by_symbol.get(p["symbol"])
            psgn = 1 if p.get("side", day["side"]) == "LONG" else -1
            if r and r.get("close"):
                p["close"] = round(r["close"], 2)
                p["return_pct"] = round(psgn * (r["close"] / p["entry"] - 1) * 100, 2)
            else:
                p["return_pct"] = None
    store["days"] = [d for d in store["days"] if d["date"] != entry["date"]]
    store["days"].append(entry)
    return entry


# ---------------------------------------------------------------- main
def wait_for_candle(today_ds):
    """Live mode: poll until today's 09:45 candle exists for RELIANCE and
    Nifty (data lag buffer), or give up at 10:25 IST (holiday / no data).
    Nifty is included because evaluate() needs its 09:45 candle; waiting
    only for RELIANCE let a lagging Nifty feed silently skip the day."""
    deadline = datetime.now(IST).replace(hour=10, minute=25, second=0, microsecond=0)
    while True:
        try:
            ok = True
            for ticker in ("RELIANCE.NS", "^NSEI"):
                df = yf.download([ticker], period="5d", interval="5m",
                                 auto_adjust=False, progress=False)
                if not len(df):
                    ok = False
                    break
                d = norm_intra(df)
                day = d[d.index.strftime("%Y-%m-%d") == today_ds]
                if not len(day) or "09:45" not in set(day.index.strftime("%H:%M")):
                    ok = False
                    break
            if ok:
                return True
        except Exception as e:
            print("poll error", e, flush=True)
        if datetime.now(IST) >= deadline:
            return False
        print("waiting for 09:45 candle...", flush=True)
        time.sleep(60)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", help="trading date YYYY-MM-DD (default: today IST)")
    ap.add_argument("--backfill", action="store_true",
                    help="with --date: record the day as a backtest day")
    ap.add_argument("--dry-run", action="store_true", help="print only, write nothing")
    args = ap.parse_args()

    live = args.date is None
    if live:
        now = datetime.now(IST)
        date = pd.Timestamp(now.date())
        if now.weekday() >= 5:
            print("Weekend - market closed, nothing to do.")
            return
        if not wait_for_candle(date.strftime("%Y-%m-%d")):
            print("No 09:45 candle by 10:25 IST - market holiday or data outage. Skipping.")
            return
    else:
        date = pd.Timestamp(args.date)

    syms = load_universe()
    sectors = load_sectors()
    tickers = [s + ".NS" for s in syms]
    print("Universe:", len(syms), "symbols; date:", date.strftime("%Y-%m-%d"), flush=True)

    daily_raw = download_all(tickers, "1d", "6mo")
    m5_raw = download_all(tickers, "5m", "60d")
    daily = {t: norm_daily(df) for t, df in daily_raw.items()}
    m5 = {t: norm_intra(df) for t, df in m5_raw.items()}
    nd = yf.download("^NSEI", period="6mo", interval="1d", auto_adjust=False, progress=False)
    n5 = yf.download("^NSEI", period="60d", interval="5m", auto_adjust=False, progress=False)
    if not len(nd) or not len(n5):
        print("Nifty data unavailable - aborting.")
        return
    nifty_d = norm_daily(nd)
    nifty_5 = norm_intra(n5)
    vix_d = None
    try:
        vx = yf.download("^INDIAVIX", period="2mo", interval="1d", auto_adjust=False, progress=False)
        if len(vx):
            vix_d = norm_daily(vx)
    except Exception:
        vix_d = None
    print("Data ready: daily", len(daily), "intraday", len(m5), flush=True)

    store = load_results()
    store["sector_map"] = sectors
    if not args.dry_run:
        score_pending(store, daily)
    if live and any(d["date"] == date.strftime("%Y-%m-%d")
                    and d.get("source") == "live" for d in store["days"]):
        # An earlier trigger of today's scan already recorded the day
        # (backup schedule entries) - do not re-evaluate or overwrite it.
        if not args.dry_run:
            save_results(store)
        print("Today already recorded by an earlier live run - nothing to do.")
        return

    # Events check (criterion 11) starts Day 4, 2026-11-19 (RJ's call).
    day = evaluate(date, daily, m5, nifty_d, nifty_5, sectors, syms,
                   live_oi=live,
                   live_events=live and date >= pd.Timestamp("2026-11-19"),
                   vix_d=vix_d)
    if day is None:
        print("Not a trading day (or insufficient data) for", date.strftime("%Y-%m-%d"))
        if not args.dry_run:
            save_results(store)   # still persist any scoring updates
        return

    day["top"] = fetch_top_section(date, day["breadth"],
                                   day.pop("stock_stats", None),
                                   sectors, syms)
    rows_by_symbol = {r["symbol"]: r for r in day.pop("_rows")}
    print(f"{day['date']} side={day['side']} nifty={day['nifty_move_pct']:+.2f}%")
    print("RJ Scanner picks:    ", [p["symbol"] for p in day["rj"]["picks"]] or "no pick")
    print("Claude Scanner picks:", [p["symbol"] for p in day["claude"]["picks"]] or "no pick")
    print("One-Direction picks: ", [p["symbol"] for p in day["trend"]["picks"]] or "no pick")
    print("Strict picks:        ", [p["symbol"] for p in day["strict"]["picks"]] or "no pick")
    print("OG Scanner picks:    ", [p["symbol"] for p in day["og"]["picks"]] or "no pick", "| near:", [(p["symbol"], p["passed"]) for p in day["og"]["near"]])

    if not args.dry_run:
        source = "live" if live else ("backtest" if args.backfill else "live")
        # A live run must never overwrite a recorded live day with partial
        # same-day closes; scoring is refreshed by score_pending next run.
        record_day(store, day, source, rows_by_symbol)
        if live:
            # same-day closes are not final yet - clear today's returns so
            # they are scored properly by the next run
            for d in store["days"]:
                if d["date"] == day["date"]:
                    for key in ("og", "rj", "claude", "trend", "strict"):
                        for p in (d.get(key) or {}).get("picks", []):
                            p.pop("close", None)
                            p["return_pct"] = None
        save_results(store)
        print("Saved to", RESULTS)


if __name__ == "__main__":
    main()
