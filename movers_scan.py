#!/usr/bin/env python3
"""9:50 Top Movers scanner (RJ's criteria, 2026-12-20).

1. Universe: the 218 NSE F&O stocks in fo_symbols.txt. Nothing else.
2. Time: 09:50 IST. Data is the 09:45 five-minute candle's close.
3. Ranking: % move vs previous close, across all 218.
4. List: top 3 gainers and top 3 losers. Nothing more.
5. [10.0x] relative volume: volume so far today (09:15-09:50) divided by
   the last 20 trading days' average volume over the same window.
   Information only, never a filter.
6. Continuing: in the top 10 gainers, move > 2%, opening gap > 1%, and
   price within 0.3% of the morning high.
7. Fading: in the top 10 gainers, price more than 1% below the morning high.
8. Coverage: how many of the 218 stocks returned data.

This scanner does NOT look at OI, turnover/liquidity, news, or sector.

Writes docs/movers.json: {"days": [newest first, capped at 15]}.
Usage:
  python movers_scan.py              # today (IST), skip if already recorded
  python movers_scan.py --backfill 10  # last 10 trading days (recompute)
"""
import argparse
import datetime
import json
import os
import sys

import yfinance as yf

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "docs", "movers.json")
IST = datetime.timezone(datetime.timedelta(hours=5, minutes=30))


def load_symbols():
    with open(os.path.join(ROOT, "fo_symbols.txt")) as f:
        return [line.strip() for line in f if line.strip()]


def download(symbols, end_date):
    # 5m history is limited to the last 60 days; 45 calendar days back
    # covers the 20 prior trading days needed for relative volume.
    start = end_date - datetime.timedelta(days=45)
    tickers = [s + ".NS" for s in symbols]
    return yf.download(
        tickers,
        start=start.isoformat(),
        end=(end_date + datetime.timedelta(days=1)).isoformat(),
        interval="5m",
        group_by="ticker",
        threads=True,
        progress=False,
        auto_adjust=False,
    )


def compute_day(data, symbols, target):
    rows = []
    for sym in symbols:
        try:
            df = data[sym + ".NS"].dropna(subset=["Close"])
        except Exception:
            continue
        if df.empty:
            continue
        if df.index.tz is not None:
            df = df.tz_convert("Asia/Kolkata")
        days = sorted(set(df.index.date))
        if target not in days:
            continue
        prev_days = [d for d in days if d < target]
        if len(prev_days) < 5:
            continue
        prev_close = float(df[df.index.date == prev_days[-1]]["Close"].iloc[-1])
        today = df[df.index.date == target]
        morning = today[today.index.time <= datetime.time(9, 45)]
        if morning.empty or prev_close <= 0:
            continue
        price = float(morning["Close"].iloc[-1])
        day_open = float(today["Open"].iloc[0])
        high = float(morning["High"].max())
        vol_today = float(morning["Volume"].sum())
        vols = []
        for d in prev_days[-20:]:
            dd = df[df.index.date == d]
            mm = dd[dd.index.time <= datetime.time(9, 45)]
            if not mm.empty:
                vols.append(float(mm["Volume"].sum()))
        rel_vol = None
        if vols and sum(vols) > 0:
            rel_vol = round(vol_today / (sum(vols) / len(vols)), 1)
        rows.append(
            {
                "symbol": sym,
                "move_pct": round(100 * (price / prev_close - 1), 2),
                "gap_pct": round(100 * (day_open / prev_close - 1), 2),
                "below_high_pct": round(100 * (high / price - 1), 2),
                "rel_vol": rel_vol,
                "price": round(price, 2),
            }
        )
    if not rows:
        return None
    rows.sort(key=lambda r: -r["move_pct"])
    top10 = rows[:10]
    continuing = [
        r for r in top10
        if r["move_pct"] > 2 and r["gap_pct"] > 1 and r["below_high_pct"] <= 0.3
    ]
    fading = [r for r in top10 if r["below_high_pct"] > 1]
    return {
        "date": target.isoformat(),
        "coverage": f"{len(rows)}/{len(symbols)}",
        "gainers": rows[:3],
        "losers": rows[-3:][::-1],
        "continuing": continuing,
        "fading": fading,
    }


def trading_days(data, symbols, end_date, count):
    # Use RELIANCE's candle dates as the trading calendar.
    df = data["RELIANCE.NS"].dropna(subset=["Close"])
    if df.index.tz is not None:
        df = df.tz_convert("Asia/Kolkata")
    days = [d for d in sorted(set(df.index.date)) if d <= end_date]
    return days[-count:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backfill", type=int, default=0,
                    help="recompute the last N trading days")
    args = ap.parse_args()

    symbols = load_symbols()
    today = datetime.datetime.now(IST).date()

    existing = {"days": []}
    if os.path.exists(OUT):
        with open(OUT) as f:
            existing = json.load(f)
    by_date = {d["date"]: d for d in existing.get("days", [])}

    if args.backfill:
        # Backfill ends at the last completed trading day on or before today.
        end = today
        data = download(symbols, end)
        targets = trading_days(data, symbols, end, args.backfill)
    else:
        if today.isoformat() in by_date:
            print(f"{today} already recorded, skipping.")
            return
        data = download(symbols, today)
        targets = [today]

    changed = False
    for target in targets:
        day = compute_day(data, symbols, target)
        if day is None:
            print(f"{target}: no data (market closed?), skipping.")
            continue
        by_date[day["date"]] = day
        changed = True
        g = ", ".join(f"{r['symbol']} {r['move_pct']:+.2f}%" for r in day["gainers"])
        l = ", ".join(f"{r['symbol']} {r['move_pct']:+.2f}%" for r in day["losers"])
        print(f"{day['date']} coverage {day['coverage']} | gainers: {g} | losers: {l}")

    if not changed:
        print("Nothing to write.")
        return
    days = [by_date[d] for d in sorted(by_date, reverse=True)][:15]
    with open(OUT, "w") as f:
        json.dump({"days": days}, f, indent=1)
    print(f"Wrote {OUT} with {len(days)} day(s).")


if __name__ == "__main__":
    sys.exit(main())
