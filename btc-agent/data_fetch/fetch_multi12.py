#!/usr/bin/env python3
"""Fetch 12 liquid USDT-M perpetuals 1h klines and 8h funding rates (2021-12..2026-10) from Binance public archive."""
from __future__ import annotations

import concurrent.futures
import io
import json
import sqlite3
import sys
import time
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

BTC_AGENT_ROOT = Path(__file__).resolve().parents[1]
if str(BTC_AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(BTC_AGENT_ROOT))

DB_PATH = BTC_AGENT_ROOT / "data" / "multi12_1h.sqlite"
SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT",
    "XRPUSDT", "DOGEUSDT", "ADAUSDT", "AVAXUSDT",
    "LINKUSDT", "DOTUSDT", "LTCUSDT", "NEARUSDT",
]
BASE_URL = "https://data.binance.vision/data/futures/um/monthly"
DAILY_URL = "https://data.binance.vision/data/futures/um/daily"
RECENT_DAYS = ["2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04"]
DEC1_MS = int(datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)


def gen_months() -> list[str]:
    months = ["2021-12"]
    for yr in range(2022, 2027):
        end_m = 11 if yr == 2026 else 12
        for m in range(1, end_m + 1):
            months.append(f"{yr}-{m:02d}")
    return months


def download_zip(url: str) -> list[str] | None:
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=15) as r:
                raw = r.read()
            with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                name = zf.namelist()[0]
                return zf.read(name).decode("utf-8", "ignore").splitlines()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(0.4 * (attempt + 1))
        except Exception:
            time.sleep(0.4 * (attempt + 1))
    raise RuntimeError(f"Failed to download {url}")


def _parse_kline_lines(sym: str, lines: list[str] | None) -> list[tuple]:
    if lines is None:
        return []
    rows = []
    for line in lines:
        if not line:
            continue
        p = line.split(",")
        if not p[0].isdigit():
            continue
        rows.append((
            sym,
            int(p[0]),
            float(p[1]),
            float(p[2]),
            float(p[3]),
            float(p[4]),
            float(p[5]),
            float(p[7]),
            float(p[9]),
            float(p[10]),
        ))
    return rows


def fetch_symbol_month_kline(task: tuple[str, str]):
    sym, ym = task
    url = f"{BASE_URL}/klines/{sym}/1h/{sym}-1h-{ym}.zip"
    return sym, ym, _parse_kline_lines(sym, download_zip(url))


def fetch_symbol_day_kline(task: tuple[str, str]):
    sym, ymd = task
    url = f"{DAILY_URL}/klines/{sym}/1h/{sym}-1h-{ymd}.zip"
    return sym, ymd, _parse_kline_lines(sym, download_zip(url))


def fetch_bitget_recent_funding(sym: str) -> list[tuple]:
    url = f"https://api.bitget.com/api/v2/mix/market/history-fund-rate?symbol={sym}&productType=USDT-FUTURES&pageSize=30"
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=10) as r:
                payload = json.loads(r.read().decode("utf-8"))
            rows = []
            for item in payload.get("data") or []:
                ts_hour = int(round(int(item["fundingTime"]) / 3_600_000) * 3_600_000)
                if ts_hour >= DEC1_MS:
                    rows.append((sym, ts_hour, float(item["fundingRate"])))
            return rows
        except Exception:
            time.sleep(0.4 * (attempt + 1))
    raise RuntimeError(f"Failed to fetch Bitget funding for {sym}")


def fetch_symbol_month_funding(task: tuple[str, str]):
    sym, ym = task
    url = f"{BASE_URL}/fundingRate/{sym}/{sym}-fundingRate-{ym}.zip"
    lines = download_zip(url)
    if lines is None:
        return sym, ym, []
    rows = []
    for line in lines:
        if not line:
            continue
        p = line.split(",")
        if not p[0].isdigit():
            continue
        ts_raw = int(p[0])
        ts_hour = int(round(ts_raw / 3_600_000) * 3_600_000)
        rows.append((sym, ts_hour, float(p[-1])))
    return sym, ym, rows


def init_db(conn: sqlite3.Connection) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS fetch_log (
            kind TEXT NOT NULL,
            symbol TEXT NOT NULL,
            ym TEXT NOT NULL,
            row_count INTEGER NOT NULL,
            PRIMARY KEY (kind, symbol, ym)
        ) WITHOUT ROWID
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS bars_1h (
            symbol TEXT NOT NULL,
            ts INTEGER NOT NULL,
            o REAL NOT NULL,
            h REAL NOT NULL,
            l REAL NOT NULL,
            c REAL NOT NULL,
            vol REAL NOT NULL,
            quote_vol REAL NOT NULL,
            tb_vol REAL NOT NULL,
            tb_quote REAL NOT NULL,
            PRIMARY KEY (symbol, ts)
        ) WITHOUT ROWID
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS funding (
            symbol TEXT NOT NULL,
            ts INTEGER NOT NULL,
            rate REAL NOT NULL,
            PRIMARY KEY (symbol, ts)
        ) WITHOUT ROWID
    """)
    conn.commit()


def main() -> None:
    t0 = time.time()
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    init_db(conn)

    months = gen_months()
    done_k = {(r[0], r[1]) for r in conn.execute("SELECT symbol, ym FROM fetch_log WHERE kind='kline_1h'")}
    done_f = {(r[0], r[1]) for r in conn.execute("SELECT symbol, ym FROM fetch_log WHERE kind='funding'")}

    todo_k = [(s, m) for s in SYMBOLS for m in months if (s, m) not in done_k]
    todo_f = [(s, m) for s in SYMBOLS for m in months if (s, m) not in done_f]
    print(f"Months={len(months)} ({months[0]}..{months[-1]}), todo kline_1h={len(todo_k)}, todo funding={len(todo_f)}", flush=True)

    if todo_k:
        done_cnt = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
            for sym, ym, rows in ex.map(fetch_symbol_month_kline, todo_k):
                conn.executemany("INSERT OR REPLACE INTO bars_1h VALUES (?,?,?,?,?,?,?,?,?,?)", rows)
                conn.execute("INSERT OR REPLACE INTO fetch_log VALUES ('kline_1h',?,?,?)", (sym, ym, len(rows)))
                done_cnt += 1
                if done_cnt % 100 == 0 or done_cnt == len(todo_k):
                    conn.commit()
                    print(f"  kline_1h {done_cnt}/{len(todo_k)} ({time.time()-t0:.1f}s)", flush=True)

    if todo_f:
        done_cnt = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
            for sym, ym, rows in ex.map(fetch_symbol_month_funding, todo_f):
                conn.executemany("INSERT OR REPLACE INTO funding VALUES (?,?,?)", rows)
                conn.execute("INSERT OR REPLACE INTO fetch_log VALUES ('funding',?,?,?)", (sym, ym, len(rows)))
                done_cnt += 1
                if done_cnt % 100 == 0 or done_cnt == len(todo_f):
                    conn.commit()
                    print(f"  funding {done_cnt}/{len(todo_f)} ({time.time()-t0:.1f}s)", flush=True)

    # Daily klines for 2026-12-01..04
    done_dk = {(r[0], r[1]) for r in conn.execute("SELECT symbol, ym FROM fetch_log WHERE kind='kline_1h_day'")}
    todo_dk = [(s, d) for s in SYMBOLS for d in RECENT_DAYS if (s, d) not in done_dk]
    if todo_dk:
        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
            for sym, ymd, rows in ex.map(fetch_symbol_day_kline, todo_dk):
                conn.executemany("INSERT OR REPLACE INTO bars_1h VALUES (?,?,?,?,?,?,?,?,?,?)", rows)
                conn.execute("INSERT OR REPLACE INTO fetch_log VALUES ('kline_1h_day',?,?,?)", (sym, ymd, len(rows)))
        conn.commit()
        print(f"  daily kline_1h {len(todo_dk)}/{len(todo_dk)} ({time.time()-t0:.1f}s)", flush=True)

    # Fill missing >= 2026-12-01 8h funding rates from Bitget public history
    for sym in SYMBOLS:
        bg_rows = fetch_bitget_recent_funding(sym)
        conn.executemany("INSERT OR IGNORE INTO funding VALUES (?,?,?)", bg_rows)
    conn.commit()
    print(f"  bitget recent funding synced ({time.time()-t0:.1f}s)", flush=True)

    conn.commit()
    print("\n--- Per-symbol summary ---")
    for sym in SYMBOLS:
        cnt, min_ts, max_ts = conn.execute(
            "SELECT count(*), datetime(min(ts)/1000,'unixepoch'), datetime(max(ts)/1000,'unixepoch') FROM bars_1h WHERE symbol=?",
            (sym,),
        ).fetchone()
        fcnt = conn.execute("SELECT count(*) FROM funding WHERE symbol=?", (sym,)).fetchone()[0]
        print(f"  {sym:10s} 1h_bars={cnt:6d} ({min_ts} -> {max_ts}) | funding={fcnt:5d}")
    conn.close()
    print(f"Total elapsed: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
