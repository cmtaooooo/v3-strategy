"""Historical acceptance against actual simulator openings, without changing the simulator."""
from __future__ import annotations

import inspect
import json
import sys
import unittest
from multiprocessing import get_context

import pandas as pd
from engine.market_data import COSTS, HOUR
from engine.portfolio_sim import run_portfolio_sim_ext
from engine.sizing import select_entries
from strategies.v3_baseline import load_v3_inputs, prepare_v3_entry

from live.decision import LOOKBACK, SIM_CONFIG, SYMBOLS, TF, AllocationState, decide

FIRST = pd.Timestamp('2025-01-01', tz='UTC').as_unit('ms').asm8.astype('int64')
LAST = pd.Timestamp('2026-12-05', tz='UTC').as_unit('ms').asm8.astype('int64')
TOL = 1e-9


def observe_simulator(exp):
    """Read the actual pre-open state and sizing return via a test-only trace."""
    trace_rows = {}
    lines, begin = inspect.getsourcelines(run_portfolio_sim_ext)
    boundary = begin + next(i for i, line in enumerate(lines) if line.strip() == 'avail = max_slots - len(positions)')

    def before_open(frame, event, _):
        if event == 'line' and frame.f_lineno == boundary:
            values = frame.f_locals
            i, ts = values['i'], values['ts_now']
            if FIRST <= ts < LAST and ts % TF == 0:
                positions = values['positions'].values()
                state = AllocationState(values['eq_open'], values['wallet'],
                                        sum(abs(p.qty) * values['o'][p.symbol][i] for p in positions),
                                        {p.symbol: p.side for p in positions})
                trace_rows[i] = (state, [])
        return before_open

    def after_sizing(frame, event, result):
        if event == 'return':
            i = frame.f_back.f_locals['i']
            if i in trace_rows:
                factors = {c.symbol: c.size_mult for c in frame.f_locals['candidates']}
                trace_rows[i][1].extend((e.symbol, e.side, float(e.notional), factors[e.symbol]) for e in result)
        return after_sizing

    def trace(frame, event, _):
        if frame.f_code is run_portfolio_sim_ext.__code__:
            return before_open
        if frame.f_code is select_entries.__code__:
            frame.f_trace_lines = False
            return after_sizing
        return None

    raw, weights = prepare_v3_entry(exp)
    previous = sys.gettrace()
    sys.settrace(trace)
    try:
        run_portfolio_sim_ext(exp.axis, exp.execution, exp.funding, raw, COSTS['gate_rebate70'],
                              symbols=list(SYMBOLS), size_mult_map=weights, **SIM_CONFIG)
    finally:
        sys.settrace(previous)
    return trace_rows


def compare(i):
    state, ref = OBSERVED[i]
    ts = int(EXP.axis[i])
    start = i - LOOKBACK // HOUR
    frames = {s: EXP.frames[s].iloc[start:i] for s in SYMBOLS}
    opens = {s: EXP.frames[s].open.iloc[i] for s in SYMBOLS if EXP.frames[s].open_observed.iloc[i]}
    premium = {s: EXP.basis[s][i] for s in SYMBOLS}
    actual, _ = decide(ts, frames, premium, opens, state)
    got = [(e.symbol, e.side, e.notional, e.multiplier) for e in actual]
    if len(ref) == len(got) and all((a[0], a[1], a[3]) == (b[0], b[1], b[3])
                                    and abs(a[2]-b[2]) / a[2] < TOL for a, b in zip(ref, got)):
        return len(ref), None
    return len(ref), {'round_utc': pd.Timestamp(ts, tz='UTC', unit='ms').isoformat(),
                          'expected': ref, 'actual': got, 'observed_opens': list(opens),
                          'observed_last_closed': [s for s, f in frames.items() if f.open_observed.iloc[-1]]}


class HistoricalParity(unittest.TestCase):
    def test_all_rounds(self):
        global EXP, OBSERVED
        EXP = load_v3_inputs(SYMBOLS)
        OBSERVED = observe_simulator(EXP)
        self.assertEqual(len(OBSERVED), 4218)
        failures = []
        trades = 0
        with get_context('fork').Pool(6) as pool:
            for count, mismatch in pool.imap(compare, OBSERVED, chunksize=24):
                trades += count
                if mismatch is not None:
                    failures.append(mismatch)
        for mismatch in failures:
            print(json.dumps(mismatch, ensure_ascii=False))
        print(f'逐轮一致 {len(OBSERVED) - len(failures)}/{len(OBSERVED)}，参考开仓 {trades} 笔', flush=True)
        self.assertEqual(failures, [])
