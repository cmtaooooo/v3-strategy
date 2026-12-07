"""Run one hourly round, reset the breaker, or listen for confirmed Gate exits."""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import nullcontext
from dataclasses import asdict
from decimal import Decimal
from pathlib import Path

import pandas as pd
from engine.market_data import HOUR

from live.binance_feed import CLOSE_WINDOW_MS, BinanceFeed, SQLiteFeed
from live.decision import TF, AllocationState, decide
from live.execution import DryActions, LiveActions, clean_flat, reconcile
from live.gate_exchange import (
    BY_CONTRACT,
    WS_URL,
    Account,
    GateRead,
    GateREST,
    GateTrade,
)
from live.journal import Bark, Events, append_log, read_log
from live.state import Ledger, round_lock

ENTRY_DEADLINE = 60_000
PREP_LEAD = 60_000


class PaperRead:
    """No authentication in the default dry mode."""
    def __init__(self, equity):
        self.balance = Account(equity, equity, '')

    def account(self):
        return self.balance

    def positions(self):
        return {}

    def triggers(self):
        return []


def now_ms():
    return time.time_ns() // 1_000_000


def parse_round(value):
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        raise ValueError('轮次必须包含时区，建议使用 Z')
    ms = int(stamp.as_unit('ms').asm8.astype('int64'))
    if ms % HOUR:
        raise ValueError('轮次必须是整点')
    return ms


def scheduled_round(stamp):
    hour = stamp // HOUR * HOUR
    upcoming = hour + HOUR
    return upcoming if upcoming % TF == 0 and stamp >= upcoming - PREP_LEAD else hour


def allocation_state(account, positions):
    return AllocationState(float(account.equity), float(account.wallet),
                           float(sum(p.gross for p in positions.values())),
                           {s: p.side for s, p in positions.items()})


def gate_snapshot(reader, pool):
    pending = [pool.submit(fetch) for fetch in (reader.account, reader.positions, reader.triggers)]
    return tuple(task.result() for task in pending)


def collect_snapshot(feed, round_ms, prefetch, clock, sleep):
    if not wait([prefetch], timeout=max(0, (round_ms + CLOSE_WINDOW_MS - clock()) / 1000)).done:
        return None, None
    return feed.complete(round_ms, prefetch.result(), clock=clock, sleep=sleep)


def run_round(round_ms, reader, writer, feed, ledger, stop, threshold, log, bark,
              *, clock=now_ms, sleep=time.sleep, lock=None):
    mode = 'live' if writer is not None else 'dry'
    events = Events(bark)
    out = {'event': 'round', 'mode': mode, 'round_ms': round_ms, 'start_ms': clock(), 'status': 'ok',
           'events': events.items, 'decision': [],
           'timing': {'binance_closed_ms': None, 'inputs_ready_ms': None, 'decision_ms': None, 'orders': {}}}
    actions = LiveActions(reader, writer, ledger, events) if writer is not None else DryActions(events)
    signal_round = round_ms % TF == 0
    early = signal_round and out['start_ms'] < round_ms
    guard = (lambda: round_lock(lock)) if lock is not None else nullcontext
    with ThreadPoolExecutor(max_workers=6) as pool:
        prefetch = (pool.submit(feed.prefetch, round_ms) if signal_round and not stop.exists()
                    and not isinstance(feed, SQLiteFeed) else None)
        snapshot_task = (pool.submit(collect_snapshot, feed, round_ms, prefetch, clock, sleep)
                         if prefetch is not None else None)
        prepared, prep_error = False, None
        if early:
            try:
                with guard():
                    _, positions, triggers = gate_snapshot(reader, pool)
                    reconcile(clock(), reader, actions, ledger.active(), feed, events, positions, triggers)
                    if writer is not None and not stop.exists() and clock() < round_ms:
                        reader.contract_specs()
                        writer.prepare_leverage()
                        prepared = True
            except Exception as exc:
                prep_error = exc
            while (remaining := round_ms - clock()) > 0:
                sleep(remaining / 1000)

        with guard():
            try:
                finish_round(round_ms, reader, writer, actions, feed, ledger, stop, threshold, log,
                             events, out, pool, snapshot_task, prepared, prep_error, clock)
            except Exception as exc:
                out['status'] = 'error'
                events.add('error', alert=True, kind=type(exc).__name__, detail=str(exc))
                raise
            finally:
                out['end_ms'] = clock()
                events.dispatch()
                append_log(log, out)
    return out


def finish_round(round_ms, reader, writer, actions, feed, ledger, stop, threshold, log,
                 events, out, pool, snapshot_task, prepared, prep_error, clock):
    previous = max((r['round_ms'] for r in read_log(log)
                    if r['event'] == 'round' and r['round_ms'] < round_ms), default=None)
    if previous is not None:
        for missing in range(previous + HOUR, round_ms, HOUR):
            events.add('missed_round', alert=True, round_ms=missing)
    account, positions, triggers = gate_snapshot(reader, pool)
    peak, tripped = ledger.observe(account.equity, threshold, stop, apply=writer is not None)
    out.update(equity=str(account.equity), equity_peak=str(peak), drawdown_threshold=str(threshold))
    if tripped:
        events.add('breaker_triggered', alert=True, equity=str(account.equity), peak=str(peak), mode=out['mode'])
    timed_out, pending = reconcile(clock(), reader, actions, ledger.active(), feed, events, positions, triggers)
    if prep_error is not None:
        raise prep_error
    if round_ms % TF:
        out['entry_stage'] = 'not_signal_hour'
        return
    if stop.exists() or tripped:
        out['entry_stage'] = 'stopped'
        return
    if writer is not None and (pending or not prepared):
        reason = 'timeout_close_pending' if pending else 'entry_preparation'
        out['entry_stage'] = reason
        events.add('missed_round', alert=True, round_ms=round_ms, reason=reason)
        return
    if isinstance(feed, SQLiteFeed):
        snapshot, closed_ms = feed.snapshot(round_ms), None
    else:
        snapshot, closed_ms = snapshot_task.result() if snapshot_task is not None else (None, None)
    timing = out['timing']
    timing['binance_closed_ms'] = closed_ms
    if snapshot is None:
        out['entry_stage'] = 'missing_closed_data'
        events.add('missed_round', alert=True, round_ms=round_ms, reason='binance_close_timeout')
        return
    if timed_out and writer is not None:
        positions_future = pool.submit(reader.positions)
        account, positions = reader.account(), positions_future.result()
    timing['inputs_ready_ms'] = clock()
    state = allocation_state(account, positions)
    entries, signals = decide(round_ms, snapshot.frames, snapshot.premium, snapshot.reference_opens, state)
    timing['decision_ms'] = clock()
    out.update(entry_stage='calculated', inputs=asdict(state), reference_opens=snapshot.reference_opens,
               gaps=snapshot.gaps, decision=[asdict(e) for e in entries])
    try:
        deadline = round_ms + ENTRY_DEADLINE
        if stop.exists():
            events.add('stop_requested')
        elif writer is not None and clock() >= deadline:
            events.add('missed_round', alert=True, round_ms=round_ms, reason='entry_deadline')
        else:
            actions.enter_batch(entries, round_ms, deadline, timing['orders'], clock)
    finally:
        details = signals.diagnostics()
        last_seen = [r['last_observed_ms'] for r in details.values() if r['last_observed_ms'] is not None]
        out.update(markets=details, latest_closed_open_ms=max(last_seen, default=None),
                   latest_closed_ms=max(last_seen) + HOUR if last_seen else None)


def cleanup_exits(symbols, reader, writer, state_path, lock, log, bark):
    with round_lock(lock), Ledger(state_path) as ledger:
        events = Events(bark)
        actions = LiveActions(reader, writer, ledger, events)
        try:
            positions = reader.positions()
            records = ledger.active()
            triggers = reader.triggers()
            known = records.keys() | {t.symbol for t in triggers}
            for symbol in sorted((symbols & known) - positions.keys()):
                clean_flat(symbol, records.get(symbol), [t for t in triggers if t.symbol == symbol],
                           reader, actions, events)
        finally:
            events.dispatch()
            if any(e['event'] != 'bark_disabled' for e in events.items):
                append_log(log, {'event': 'exit_watch', 'time_ms': now_ms(), 'events': events.items})


def watch_exits(rest, reader, writer, state_path, lock, log, bark):
    from websocket import create_connection

    try:
        connection = create_connection(WS_URL, timeout=45)
        try:
            connection.send(json.dumps(rest.close_subscription(reader.account().user)))
            while True:
                message = json.loads(connection.recv())
                if message.get('channel') != 'futures.position_closes':
                    continue
                if message.get('error'):
                    raise RuntimeError('Gate 平仓通知订阅失败')
                if message['event'] == 'subscribe':
                    # Sweep the gap between previously disconnected and now subscribed.
                    symbols = set(BY_CONTRACT.values())
                elif message['event'] == 'update':
                    symbols = {BY_CONTRACT[r['contract']] for r in message['result'] if r['contract'] in BY_CONTRACT}
                else:
                    continue
                cleanup_exits(symbols, reader, writer, state_path, lock, log, bark)
        finally:
            connection.close()
    except Exception as exc:
        events = Events(bark)
        events.add('error', alert=True, kind=type(exc).__name__, detail=str(exc))
        events.dispatch()
        with round_lock(lock):
            append_log(log, {'event': 'exit_watch_error', 'time_ms': now_ms(), 'events': events.items})
        raise


def reset_breaker(reader, ledger, stop, log):
    old = ledger.peak()
    equity = reader.account().equity
    ledger.reset(equity, stop)
    append_log(log, {'event': 'breaker_reset', 'time_ms': now_ms(), 'equity': str(equity),
                         'old_peak': str(old) if old is not None else None})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('dry', 'live'))
    parser.add_argument('--workdir', type=Path, default=Path(os.getenv('V3_WORKDIR', '.')))
    parser.add_argument('--state', type=Path)
    parser.add_argument('--log', type=Path)
    parser.add_argument('--data-dir', type=Path, help='historical SQLite input, dry only')
    parser.add_argument('--round', help='explicit historical UTC stamp, only for --data-dir')
    parser.add_argument('--equity', type=Decimal, default=Decimal(100), help='synthetic dry equity')
    parser.add_argument('--gate-read-only', action='store_true', help='read real account data in dry mode')
    parser.add_argument('--breaker-threshold', type=Decimal, default=os.getenv('V3_BREAKER_DRAWDOWN', '0.40'))
    cmd = parser.add_mutually_exclusive_group()
    cmd.add_argument('--reset-breaker', action='store_true')
    cmd.add_argument('--watch-exits', action='store_true')
    args = parser.parse_args(argv)
    mode = args.mode or ('live' if args.reset_breaker else 'dry')
    if (args.round is None) != (args.data_dir is None) or (args.data_dir and mode != 'dry'):
        parser.error('--data-dir 和 --round 必须同时用于 dry')
    if args.gate_read_only and (mode != 'dry' or args.data_dir):
        parser.error('--gate-read-only 只用于在线 dry')
    if args.watch_exits and mode != 'live':
        parser.error('--watch-exits 需要 --mode live')
    if args.reset_breaker and (mode != 'live' or args.data_dir):
        parser.error('--reset-breaker 需要实际 Gate 权益')
    if not 0 < args.breaker_threshold < 1:
        parser.error('--breaker-threshold 必须在 0 与 1 之间')
    args.workdir.mkdir(parents=True, exist_ok=True)
    state = args.state or args.workdir / (mode + '.sqlite')
    log = args.log or args.workdir / (mode + '.jsonl')
    lock, stop = args.workdir / 'v3.lock', args.workdir / 'STOP_NEW_ENTRIES'
    bark = Bark(os.getenv('BARK_URL'))
    if mode == 'live' or args.gate_read_only:
        rest = GateREST(os.environ['GATE_API_KEY'], os.environ['GATE_API_SECRET'])
        reader = GateRead(rest, args.workdir / 'gate-contracts.json')
    else:
        reader = PaperRead(args.equity)
    if args.watch_exits:
        return watch_exits(rest, reader, GateTrade(reader), state, lock, log, bark)
    if args.reset_breaker:
        with round_lock(lock), Ledger(state) as ledger:
            return reset_breaker(reader, ledger, stop, log)
    with Ledger(state) as ledger:
        writer = GateTrade(reader, stop) if mode == 'live' else None
        feed = SQLiteFeed(args.data_dir) if args.data_dir else BinanceFeed()
        stamp = parse_round(args.round) if args.round else scheduled_round(now_ms())
        run_round(stamp, reader, writer, feed, ledger, stop, args.breaker_threshold, log, bark, lock=lock)


if __name__ == '__main__':
    main()
