"""Replay V3 decisions from independently reloaded Binance bars and logged account inputs."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from engine.market_data import DAY

from live.binance_feed import BinanceFeed, SQLiteFeed
from live.decision import TF, AllocationState, allocate, signals_at
from live.journal import read_log
from live.runner import now_ms, parse_round


def compare_rounds(rows, snapshot_for, first, last):
    by_time = {row['round_ms']: row for row in rows if row['event'] == 'round'}
    failures, matched, stopped = [], 0, 0
    for stamp in range(first, last + 1, TF):
        row = by_time.get(stamp)
        if row is None or row['status'] != 'ok':
            failures.append({'round_ms': stamp, 'reason': 'missing_or_failed_round'})
            continue
        if row.get('entry_stage') == 'stopped':
            stopped += 1
            if row['decision']:
                failures.append({'round_ms': stamp, 'reason': 'stopped_but_has_entries'})
            continue
        if row.get('entry_stage') != 'calculated':
            failures.append({'round_ms': stamp, 'reason': 'decision_not_calculated'})
            continue
        snapshot = snapshot_for(stamp)
        signals = signals_at(stamp, snapshot.frames, snapshot.premium)
        expected = [asdict(e) for e in allocate(signals, snapshot.reference_opens, AllocationState(**row['inputs']))]
        actual = row['decision']
        if len(expected) == len(actual) and all(
                (a['symbol'], a['side'], a['multiplier']) == (b['symbol'], b['side'], b['multiplier'])
                and abs(a['notional'] - b['notional']) / a['notional'] < 1e-9
                for a, b in zip(expected, actual)):
            matched += 1
        else:
            failures.append({'round_ms': stamp, 'reason': 'decision_differs', 'expected': expected, 'actual': actual})
    return {'matched': matched, 'stopped': stopped, 'mismatches': failures}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--log', required=True, type=Path)
    parser.add_argument('--days', type=int, default=7)
    parser.add_argument('--end', type=parse_round, help='last 4h round (inclusive)')
    parser.add_argument('--data-dir', type=Path, help='use the local corpus for offline verification')
    args = parser.parse_args(argv)
    last = args.end if args.end is not None else (now_ms() - 60_000) // TF * TF
    if args.days < 1 or last % TF:
        parser.error('需要至少一天且末轮必须为四小时整点')
    first = last - args.days * DAY + TF
    data = SQLiteFeed(args.data_dir) if args.data_dir else BinanceFeed().history(first, last)
    report = compare_rounds(read_log(args.log), data.snapshot, first, last)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return int(bool(report['mismatches']) or not report['matched'])


if __name__ == '__main__':
    raise SystemExit(main())
