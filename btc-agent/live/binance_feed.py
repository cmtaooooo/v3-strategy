"""Binance USDⓈ-M market data. The running bar is exposed only as a reference open."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass
from itertools import chain
from urllib.parse import urlencode

import numpy as np
import pandas as pd
from engine.market_data import DAY, HOUR, load_pool, premium_24h
from strategies.v3_baseline import build_v3_signals

from live.decision import LOOKBACK, SYMBOLS
from live.transport import ConnectionFailure, request_json

BASE = 'https://fapi.binance.com/fapi/v1'
KLINES = 'klines'
PREMIUM = 'premiumIndexKlines'
CLOSE_WINDOW_MS = 20_000
PRICE_COLS = ['open', 'high', 'low', 'close']
VOLUME_COLS = ['volume', 'quote_vol', 'taker_buy_volume', 'tb_quote']


@dataclass(frozen=True)
class Snapshot:
    frames: dict
    premium: dict[str, float]
    reference_opens: dict[str, float]
    gaps: dict


def grid(start, end):
    return np.arange(start, end, HOUR, dtype=np.int64)


def market_frame(rows, axis):
    frame = pd.DataFrame(rows, columns=['ts', *PRICE_COLS, *VOLUME_COLS]).set_index('ts').reindex(axis)
    frame.index = pd.to_datetime(axis, unit='ms', utc=True)
    frame['ts'] = axis
    frame['close_ts'] = axis + HOUR
    frame['open_observed'] = frame.open > 0
    frame[VOLUME_COLS] = frame[VOLUME_COLS].fillna(0.0)
    frame['close'] = frame.close.ffill()
    for column in ('open', 'high', 'low'):
        frame[column] = frame[column].fillna(frame.close)
    return frame


def price_frame(rows, start, last_round):
    closed, opens = [], {}
    for row in rows:
        ts, open_price = int(row[0]), float(row[1])
        opens[ts] = open_price
        if ts + HOUR <= last_round and int(row[6]) == ts + HOUR - 1:
            closed.append((ts, open_price, *map(float, row[2:6]), *map(float, (row[7], row[9], row[10]))))
    return market_frame(closed, grid(start, last_round)), opens


@dataclass(frozen=True)
class History:
    frames: dict
    opens: dict
    basis: dict

    def snapshot(self, round_ms):
        frames, premium, opens, gaps = {}, {}, {}, {}
        for symbol, raw in self.frames.items():
            frame = raw.loc[(raw.ts >= round_ms - LOOKBACK) & (raw.ts < round_ms)]
            frames[symbol] = frame
            if round_ms in self.opens[symbol]:
                opens[symbol] = self.opens[symbol][round_ms]
            premium[symbol] = float(self.basis[symbol].loc[round_ms])
            gaps[symbol] = {
                'hourly_ms': frame.loc[~frame.open_observed, 'ts'].tolist(),
                'latest_closed_missing': not bool(frame.open_observed.iloc[-1]),
                'opening_print_missing': symbol not in opens,
                'premium_window_missing': not np.isfinite(premium[symbol]),
            }
        return Snapshot(frames, premium, opens, gaps)


def build_history(start, last_round, rows_for):
    axis = grid(start - DAY, last_round + HOUR)

    def get(symbol):
        prices, premiums = rows_for(symbol)
        frame, opens = price_frame(prices, start, last_round)
        closes = {int(r[0]): float(r[4]) for r in premiums if int(r[6]) == int(r[0]) + HOUR - 1}
        # Same reindex / full rolling window / shift as market_data.premium_24h.
        basis = pd.Series(closes, dtype=float).reindex(axis).rolling(24).mean().shift(1)
        return symbol, frame, opens, basis

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(get, SYMBOLS))
    return History(*({row[0]: row[i] for row in results} for i in range(1, 4)))


@dataclass(frozen=True)
class Prepared:
    round_ms: int
    rows: dict


class BinanceFeed:
    def __init__(self, request=request_json):
        self.request = request

    def _page(self, endpoint, symbol, left, right, limit, *, timeout=None):
        query = urlencode({'symbol': symbol, 'interval': '1h', 'startTime': left, 'endTime': right - 1, 'limit': limit})
        options = {'timeout': timeout} if timeout is not None else {}
        rows = self.request('GET', f'{BASE}/{endpoint}?{query}', service='Binance ' + endpoint, **options)
        return (row for row in rows if left <= int(row[0]) < right)

    def rows(self, endpoint, symbol, start, end):
        limit = 1000
        for left in range(start, end, limit * HOUR):
            right = min(left + limit * HOUR, end)
            yield from self._page(endpoint, symbol, left, right, limit)

    def bars(self, symbol, start, last_round, include_open=True):
        end = last_round + (HOUR if include_open else 0)
        return price_frame(self.rows(KLINES, symbol, start, end), start, last_round)

    def history(self, first_round, last_round):
        start = first_round - LOOKBACK

        def get(symbol):
            return (self.rows(KLINES, symbol, start, last_round + HOUR),
                    self.rows(PREMIUM, symbol, start - DAY, last_round))

        return build_history(start, last_round, get)

    def snapshot(self, round_ms):
        return self.history(round_ms, round_ms).snapshot(round_ms)

    def prefetch(self, round_ms):
        start, end = round_ms - LOOKBACK, round_ms - HOUR

        def get(symbol):
            return (list(self.rows(KLINES, symbol, start, end)),
                    list(self.rows(PREMIUM, symbol, start - DAY, end)))

        with ThreadPoolExecutor(max_workers=8) as pool:
            return Prepared(round_ms, dict(zip(SYMBOLS, pool.map(get, SYMBOLS))))

    def complete(self, round_ms, prepared, *, clock, sleep):
        if prepared.round_ms != round_ms:
            raise ValueError('币安预取数据与目标轮次不一致')
        while (early_ms := round_ms - clock()) > 0:
            sleep(early_ms / 1000)

        previous, deadline = round_ms - HOUR, round_ms + CLOSE_WINDOW_MS
        pending = {(symbol, endpoint) for symbol in SYMBOLS for endpoint in (KLINES, PREMIUM)}
        ready = {}

        def get(symbol, endpoint):
            remaining = deadline - clock()
            if remaining <= 0:
                return None
            try:
                page = {int(r[0]): r for r in self._page(
                    endpoint, symbol, previous, round_ms + HOUR, 2, timeout=min(2, remaining / 1000),
                )}
            except ConnectionFailure:
                return None
            received = clock()
            # The REST close time is scheduled, not a close flag. Require the next bar
            # in the same response as evidence that this endpoint crossed the boundary.
            if received >= deadline or previous not in page or round_ms not in page:
                return None
            closed, running = page[previous], page[round_ms]
            if int(closed[6]) != round_ms - 1:
                return None
            if endpoint == KLINES and not all(0 < float(r[1]) < np.inf for r in (closed, running)):
                return None
            if endpoint == PREMIUM and not np.isfinite(float(closed[4])):
                return None
            return ((closed, running) if endpoint == KLINES else (closed,)), received

        pool = ThreadPoolExecutor(max_workers=8)
        try:
            while pending and clock() < deadline:
                batch = {pool.submit(get, *key): key for key in pending}
                done, unfinished = wait(batch, timeout=max(0, deadline - clock()) / 1000)
                if unfinished:
                    return None, None
                for future in done:
                    if (result := future.result()) is not None:
                        key = batch[future]
                        ready[key] = result
                        pending.remove(key)
                if pending and (remaining := deadline - clock()) > 0:
                    sleep(min(1, remaining / 1000))
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
        if pending:
            return None, None

        def get_full(symbol):
            prices, premiums = prepared.rows[symbol]
            return (chain(prices, ready[symbol, KLINES][0]),
                    chain(premiums, ready[symbol, PREMIUM][0]))

        received = max(time for _, time in ready.values())
        return build_history(round_ms - LOOKBACK, round_ms, get_full).snapshot(round_ms), received

    def atr_at(self, symbol, round_ms):
        frame, _ = self.bars(symbol, round_ms - LOOKBACK, round_ms, include_open=False)
        return recovery_atr(symbol, round_ms, frame)


def recovery_atr(symbol, round_ms, frame):
    axis = grid(round_ms - LOOKBACK, round_ms + HOUR)
    atr = float(build_v3_signals(axis, {symbol: frame})[symbol]['ent_atr'][-1])
    if not np.isfinite(atr) or atr <= 0:
        raise RuntimeError(f'{symbol} 无法从开仓轮次重建平均波动幅度')
    return atr


class SQLiteFeed:
    """One-shot dry run against the same local corpus as the locked simulator."""
    def __init__(self, data_dir):
        axis, frames, _ = load_pool(SYMBOLS, data_dir)
        basis = premium_24h(axis, SYMBOLS, data_dir)
        opens = {s: dict(zip(f.loc[f.open_observed, 'ts'], f.loc[f.open_observed, 'open']))
                 for s, f in frames.items()}
        self.history = History(frames, opens, {s: pd.Series(basis[s], index=axis) for s in frames})
        self.first, self.last = axis[0] + LOOKBACK, axis[-1]

    def snapshot(self, round_ms):
        if not self.first <= round_ms <= self.last:
            raise ValueError('指定轮次不在本地数据完整覆盖范围内')
        return self.history.snapshot(round_ms)

    def atr_at(self, symbol, round_ms):
        return recovery_atr(symbol, round_ms, self.snapshot(round_ms).frames[symbol])
