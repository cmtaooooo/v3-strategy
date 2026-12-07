"""Local opening metadata and the persisted drawdown high-water mark."""
from __future__ import annotations

import fcntl
import sqlite3
from contextlib import contextmanager
from dataclasses import astuple, dataclass
from decimal import Decimal
from threading import Lock


@dataclass(frozen=True)
class Trade:
    symbol: str
    round_ms: int
    opened_ms: int
    order_id: str
    tp_id: str | None = None
    sl_id: str | None = None


@contextmanager
def round_lock(path):
    with path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


class Ledger:
    def __init__(self, path):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.trade_lock = Lock()
        self.db.executescript('''
            CREATE TABLE IF NOT EXISTS active (
                symbol TEXT PRIMARY KEY, round_ms INTEGER NOT NULL, opened_ms INTEGER NOT NULL,
                order_id TEXT NOT NULL, tp_id TEXT, sl_id TEXT
            );
            CREATE TABLE IF NOT EXISTS equity_peak (id INTEGER PRIMARY KEY CHECK (id = 1), value TEXT NOT NULL);
        ''')

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.db.close()

    def active(self):
        with self.trade_lock:
            return {row[0]: Trade(*row) for row in self.db.execute('SELECT * FROM active')}

    def put(self, trade):
        with self.trade_lock, self.db:
            self.db.execute('INSERT OR REPLACE INTO active VALUES (?, ?, ?, ?, ?, ?)', astuple(trade))

    def remove(self, symbol):
        with self.db:
            self.db.execute('DELETE FROM active WHERE symbol = ?', (symbol,))

    def peak(self):
        record = self.db.execute('SELECT value FROM equity_peak WHERE id = 1').fetchone()
        return Decimal(record[0]) if record is not None else None

    def set_peak(self, equity):
        with self.db:
            self.db.execute('INSERT OR REPLACE INTO equity_peak VALUES (1, ?)', (str(equity),))

    def observe(self, equity, threshold, stop, *, apply=True):
        old = self.peak()
        peak = max(equity, old) if old is not None else equity
        if peak != old:
            self.set_peak(peak)
        if (peak > 0 and equity <= peak * (Decimal(1) - threshold)
                and (not stop.exists() or stop.read_text() != 'drawdown\n')):
            if apply:
                stop.write_text('drawdown\n')
            return peak, True
        return peak, False

    def reset(self, equity, stop):
        self.set_peak(equity)
        stop.unlink(missing_ok=True)
