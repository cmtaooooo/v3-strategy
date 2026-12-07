#!/usr/bin/env python3
"""Fetch 12 completely unseen (blind out-of-universe) perpetuals into blind12_1h.sqlite."""
from __future__ import annotations

import concurrent.futures
import sqlite3
import sys
import time
from pathlib import Path

BTC_AGENT_ROOT = Path(__file__).resolve().parents[1]
if str(BTC_AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(BTC_AGENT_ROOT))

from data_fetch import fetch_multi12 as fm

BLIND_DB_PATH = BTC_AGENT_ROOT / "data" / "blind12_1h.sqlite"
BLIND_SYMBOLS = [
    "ATOMUSDT", "UNIUSDT", "AAVEUSDT", "FILUSDT",
    "ETCUSDT", "BCHUSDT", "ALGOUSDT", "SANDUSDT",
    "CRVUSDT", "TRXUSDT", "MANAUSDT", "AXSUSDT",
]


def main() -> None:
    t0 = time.time()
    BLIND_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(BLIND_DB_PATH))
    fm.init_db(conn)

    months = fm.gen_months()
    done_k = {(r[0], r[1]) for r in conn.execute("SELECT symbol, ym FROM fetch_log WHERE kind='kline_1h'")}
    done_f = {(r[0], r[1]) for r in conn.execute("SELECT symbol, ym FROM fetch_log WHERE kind='funding'")}
    todo_k = [(s, m) for s in BLIND_SYMBOLS for m in months if (s, m) not in done_k]
    todo_f = [(s, m) for s in BLIND_SYMBOLS for m in months if (s, m) not in done_f]
    print(f"Blind12 months={len(months)} ({months[0]}..{months[-1]}), todo kline={len(todo_k)}, funding={len(todo_f)}", flush=True)

    if todo_k:
        done_cnt = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=20) as ex:
            for sym, ym, rows in ex.map(fm.fetch_symbol_month_kline, todo_k):
                conn.executemany("INSERT OR REPLACE INTO bars_1h VALUES (?,?,?,?,?,?,?,?,?,?)", rows)
                conn.execute("INSERT OR REPLACE INTO fetch_log VALUES ('kline_1h',?,?,?)", (sym, ym, len(rows)))
                done_cnt += 1
                if done_cnt % 120 == 0 or done_cnt == len(todo_k):
                    conn.commit()
                    print(f"  kline_1h {done_cnt}/{len(todo_k)} ({time.time()-t0:.1f}s)", flush=True)

    if todo_f:
        done_cnt = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=20) as ex:
            for sym, ym, rows in ex.map(fm.fetch_symbol_month_funding, todo_f):
                conn.executemany("INSERT OR REPLACE INTO funding VALUES (?,?,?)", rows)
                conn.execute("INSERT OR REPLACE INTO fetch_log VALUES ('funding',?,?,?)", (sym, ym, len(rows)))
                done_cnt += 1
                if done_cnt % 120 == 0 or done_cnt == len(todo_f):
                    conn.commit()
                    print(f"  funding {done_cnt}/{len(todo_f)} ({time.time()-t0:.1f}s)", flush=True)

    done_dk = {(r[0], r[1]) for r in conn.execute("SELECT symbol, ym FROM fetch_log WHERE kind='kline_1h_day'")}
    todo_dk = [(s, d) for s in BLIND_SYMBOLS for d in fm.RECENT_DAYS if (s, d) not in done_dk]
    if todo_dk:
        with concurrent.futures.ThreadPoolExecutor(max_workers=20) as ex:
            for sym, ymd, rows in ex.map(fm.fetch_symbol_day_kline, todo_dk):
                conn.executemany("INSERT OR REPLACE INTO bars_1h VALUES (?,?,?,?,?,?,?,?,?,?)", rows)
                conn.execute("INSERT OR REPLACE INTO fetch_log VALUES ('kline_1h_day',?,?,?)", (sym, ymd, len(rows)))
        conn.commit()

    for sym in BLIND_SYMBOLS:
        conn.executemany("INSERT OR IGNORE INTO funding VALUES (?,?,?)", fm.fetch_bitget_recent_funding(sym))
    conn.commit()

    print("\n--- Blind12 completeness check ---")
    for sym in BLIND_SYMBOLS:
        cnt, min_ts, max_ts = conn.execute(
            "SELECT count(*), datetime(min(ts)/1000,'unixepoch'), datetime(max(ts)/1000,'unixepoch') FROM bars_1h WHERE symbol=?",
            (sym,),
        ).fetchone()
        fcnt = conn.execute("SELECT count(*) FROM funding WHERE symbol=?", (sym,)).fetchone()[0]
        print(f"  {sym:10s} 1h_bars={cnt:6d} ({min_ts} -> {max_ts}) | funding={fcnt:5d}")
        assert cnt >= 43500 and fcnt >= 5000, f"Incomplete history for {sym}: bars={cnt}, funding={fcnt}"
        assert min_ts.startswith("2021-12-01") and max_ts.startswith("2026-12-04"), f"Span mismatch for {sym}: {min_ts} -> {max_ts}"
    conn.close()
    print(f"Blind12 ready in {time.time()-t0:.1f}s -> {BLIND_DB_PATH}")


if __name__ == "__main__":
    main()
