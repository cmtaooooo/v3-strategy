#!/usr/bin/env python3
"""Incrementally ingest Binance USD-M premium/metrics archives and Alternative.me FnG."""
from __future__ import annotations

import argparse
import csv
import json
import sqlite3
import sys
import urllib.request
from calendar import monthrange
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

BTC_AGENT_ROOT = Path(__file__).resolve().parents[1]
if str(BTC_AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(BTC_AGENT_ROOT))

from data_fetch.fetch_blind12 import BLIND_SYMBOLS
from data_fetch.fetch_multi12 import BASE_URL, DAILY_URL, DB_PATH as MARKET_DB, RECENT_DAYS, SYMBOLS, download_zip, gen_months

DB_PATH = MARKET_DB.with_name("ext_factors.sqlite")
HOUR_MS = 3_600_000
DAY_MS = 24 * HOUR_MS
METRICS_START = date(2022, 6, 1)
FNG_START = date(2021, 6, 14)
DEFAULT_THROUGH = date.fromisoformat(max(RECENT_DAYS))
METRICS_SYMBOL = "BTCUSDT"
METRICS_FIELDS = (
    "sum_open_interest", "sum_open_interest_value", "count_toptrader_long_short_ratio",
    "sum_toptrader_long_short_ratio", "count_long_short_ratio", "sum_taker_long_short_vol_ratio",
)
SCHEMA = """
CREATE TABLE IF NOT EXISTS fetch_log (
    kind TEXT NOT NULL, key1 TEXT NOT NULL, key2 TEXT NOT NULL, row_count INTEGER NOT NULL,
    PRIMARY KEY (kind,key1,key2)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS premium_1h (
    symbol TEXT NOT NULL, ts INTEGER NOT NULL, o REAL NOT NULL, h REAL NOT NULL,
    l REAL NOT NULL, c REAL NOT NULL, PRIMARY KEY (symbol,ts)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS fng_daily (day_ts INTEGER PRIMARY KEY, value INTEGER NOT NULL, label TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS btc_metrics_1h (
    close_ts INTEGER PRIMARY KEY, oi REAL, oi_val REAL, top_acc_ls REAL,
    top_pos_ls REAL, global_ls REAL, taker_ls_vol REAL
);
"""


def days_between(first, last):
    for i in range((last - first).days + 1):
        yield first + timedelta(days=i)


def archive_keys(through):
    months, daily = [], []
    for month in gen_months():
        first = date.fromisoformat(f"{month}-01")
        last = first.replace(day=monthrange(first.year, first.month)[1])
        if last <= through:
            months.append(month)
        elif first <= through:
            daily.extend(days_between(first, through))
    daily.extend(d for d in map(date.fromisoformat, RECENT_DAYS) if d <= through)
    daily.extend(days_between(DEFAULT_THROUGH + timedelta(days=1), through))
    for symbol in [*SYMBOLS, *BLIND_SYMBOLS]:
        for month in months:
            yield "prem_m", symbol, month
        for day in daily:
            yield "prem_d", symbol, day.isoformat()
    for day in days_between(METRICS_START, through):
        yield "btc_metrics", METRICS_SYMBOL, day.isoformat()


def premium_rows(symbol, lines):
    rows = []
    for parts in csv.reader(lines):
        if not parts or parts[0] == "open_time":
            continue
        rows.append((symbol, int(parts[0]), *(float(x) for x in parts[1:5])))
    return rows


def metrics_rows(lines):
    # Bin raw 5-minute observations into (previous hour, close_ts], including exact closes.
    latest = {}
    for item in csv.DictReader(lines):
        observed = datetime.fromisoformat(item["create_time"]).replace(tzinfo=timezone.utc)
        observed_ms = int(observed.timestamp() * 1000)
        close_ms = -(-observed_ms // HOUR_MS) * HOUR_MS
        if close_ms not in latest or observed_ms >= latest[close_ms][0]:
            values = tuple(float(item[key]) if item[key] else None for key in METRICS_FIELDS)
            latest[close_ms] = (observed_ms, (close_ms, *values))
    return [latest[t][1] for t in sorted(latest)]


def fetch_archive(key):
    kind, symbol, period = key
    if kind == "btc_metrics":
        url = f"{DAILY_URL}/metrics/{symbol}/{symbol}-metrics-{period}.zip"
        lines = download_zip(url)
        return key, metrics_rows(lines) if lines else []
    base = BASE_URL if kind == "prem_m" else DAILY_URL
    url = f"{base}/premiumIndexKlines/{symbol}/1h/{symbol}-1h-{period}.zip"
    lines = download_zip(url)
    return key, premium_rows(symbol, lines) if lines else []


def store_archive(db, key, rows):
    if not rows:
        print(f"Archive unavailable or empty, retry on next fetch: {key}", flush=True)
        return
    kind, _, period = key
    with db:
        if kind == "btc_metrics":
            end_ms = midnight_ms(date.fromisoformat(period) + timedelta(days=1))
            # A 23:55 observation is usable at 00:00. The next archive's actual 00:00
            # observation takes precedence, even when backfilling days out of order.
            boundary = [row for row in rows if row[0] == end_ms]
            interior = [row for row in rows if row[0] != end_ms]
            db.executemany("INSERT OR IGNORE INTO btc_metrics_1h VALUES (?,?,?,?,?,?,?)", boundary)
            db.executemany("INSERT OR REPLACE INTO btc_metrics_1h VALUES (?,?,?,?,?,?,?)", interior)
        else:
            db.executemany("INSERT OR IGNORE INTO premium_1h VALUES (?,?,?,?,?,?)", rows)
        db.execute("INSERT OR REPLACE INTO fetch_log VALUES (?,?,?,?)", (*key, len(rows)))


def midnight_ms(day):
    return (day - date(1970, 1, 1)).days * DAY_MS


def sync_fng(db, through):
    latest = db.execute("SELECT max(day_ts) FROM fng_daily").fetchone()[0]
    first = latest + DAY_MS if latest is not None else midnight_ms(FNG_START)
    end = midnight_ms(through)
    if first > end:
        return
    # The API counts backward from today; limit=0 supplies full historical backfill.
    today = datetime.now(timezone.utc).date()
    limit = (midnight_ms(today) - first) // DAY_MS + 2 if latest is not None else 0
    req = urllib.request.Request(f"https://api.alternative.me/fng/?format=json&limit={limit}",
                                 headers={"User-Agent": "btc-agent research"})
    with urllib.request.urlopen(req, timeout=30) as response:
        payload = json.load(response)
    if payload["metadata"]["error"]:
        raise RuntimeError(f"FnG source error: {payload['metadata']['error']}")
    rows = []
    for item in payload["data"]:
        day = (int(item["timestamp"]) * 1000 // DAY_MS) * DAY_MS
        if first <= day <= end:
            rows.append((day, int(item["value"]), item["value_classification"]))
    with db:
        db.executemany("INSERT OR IGNORE INTO fng_daily VALUES (?,?,?)", rows)
    print(f"FnG rows received for missing tail: {len(rows)}")


def status(db):
    for table, column in (("premium_1h", "ts"), ("fng_daily", "day_ts"), ("btc_metrics_1h", "close_ts")):
        count, lo, hi = db.execute(
            f"SELECT count(*), datetime(min({column})/1000,'unixepoch'), "
            f"datetime(max({column})/1000,'unixepoch') FROM {table}"
        ).fetchone()
        print(f"{table}: {count} rows, UTC {lo} .. {hi}")
    print(f"fetch_log: {db.execute('SELECT count(*) FROM fetch_log').fetchone()[0]} rows")
    for kind, count, lo, hi in db.execute(
        "SELECT kind,count(*),min(key2),max(key2) FROM fetch_log GROUP BY kind ORDER BY kind"
    ):
        print(f"  {kind}: {count} archives, {lo} .. {hi}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DB_PATH)
    parser.add_argument("--through", type=date.fromisoformat, default=DEFAULT_THROUGH, metavar="YYYY-MM-DD",
                        help="Last complete UTC archive day (inclusive); FnG includes the next UTC midnight")
    parser.add_argument("--status", action="store_true", help="Open the existing database in read-only mode")
    args = parser.parse_args()
    if args.status:
        with closing(sqlite3.connect(f"{args.db.resolve().as_uri()}?mode=ro", uri=True)) as db:
            status(db)
        return
    if args.through >= datetime.now(timezone.utc).date():
        parser.error("--through must be a completed UTC day")
    args.db.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(args.db)) as db:
        db.executescript(SCHEMA)
        done = set(db.execute("SELECT kind,key1,key2 FROM fetch_log WHERE row_count>0"))
        pending = [key for key in archive_keys(args.through) if key not in done
                   and not (key[0] == "prem_d" and ("prem_m", key[1], key[2][:7]) in done)]
        print(f"Pending archives: {len(pending)}", flush=True)
        with ThreadPoolExecutor(max_workers=8) as workers:
            for key, rows in workers.map(fetch_archive, pending):
                store_archive(db, key, rows)
        sync_fng(db, args.through + timedelta(days=1))
        status(db)


if __name__ == "__main__":
    main()
