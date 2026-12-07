#!/usr/bin/env python3
"""Shared causal multi-coin portfolio simulation kernel and timeframe utilities."""
from __future__ import annotations

import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, NamedTuple, Protocol

import numpy as np
import pandas as pd

BTC_AGENT_ROOT = Path(__file__).resolve().parents[1]
if str(BTC_AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(BTC_AGENT_ROOT))

from engine import market_data as bm
from engine.sizing import Candidate, Entry, SizingConfig, select_entries


@dataclass
class ExtPosition:
    symbol: str
    side: int
    qty: float
    entry_price: float
    entry_i: int
    entry_notional: float
    entry_atr: float
    tp_price: float
    sl_price: float
    trail_stop: float
    trail_active: bool = False
    stop_stage: str = "SL"
    tp_pct: float = 0.0
    sl_pct: float = 0.0
    funding_cash: float = 0.0
    entry_fee: float = 0.0
    timeout_i: int | None = None


class EntryHolding(NamedTuple):
    symbol: str
    side: int
    notional: float
    entry_price: float
    entry_ts: int


class EntryClose(NamedTuple):
    symbol: str
    side: int
    exit_ts: int
    reason: str


class ReplayOrderPolicy(Protocol):
    pending: list

    def submit(self, entry: Entry, ts_now: int, sl_mult: float, entry_cost: float
               ) -> tuple[Entry, tuple[float, float, float]] | None: ...

    def replace_expired(self, ts_now: int, opening: dict[str, float], quote_vol: dict[str, float],
                        rules: dict[str, dict], wallet: float) -> Iterator[Entry]: ...


@dataclass(frozen=True)
class ReplayExecution:
    """Optional fill conventions for historical execution studies."""

    order_size: Callable[[str, float, float, int], float]
    trigger_price: Callable[[str, float], float]
    reference_open: Callable[[str, int], float] | None = None
    hold_bar_ms: int | None = None
    maker_tp_buffer: float | None = None
    entry_orders: ReplayOrderPolicy | None = None


def resample_tf(df_1h: pd.DataFrame, hours: int) -> pd.DataFrame:
    """Resample 1h OHLCV+taker DataFrame to N-hour bars with millisecond-safe index."""
    agg_map = {
        "ts": "first",
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
        "quote_vol": "sum",
        "taker_buy_volume": "sum",
    }
    if "tb_quote" in df_1h.columns:
        agg_map["tb_quote"] = "sum"
    df_tf = df_1h.resample(f"{hours}h", label="left", closed="left").agg(agg_map)
    df_tf["ts"] = df_tf.index.as_unit("ms").asi8.astype(np.int64)
    df_tf["close_ts"] = df_tf["ts"] + hours * 3_600_000
    return df_tf


def align_tf_to_1h(df_tf: pd.DataFrame, df1: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Strictly causal alignment: only expose higher-TF bar whose close_ts <= 1h bar close_ts."""
    c_tf = df_tf["close_ts"].to_numpy(dtype=np.int64)
    c1 = df1["close_ts"].to_numpy(dtype=np.int64)
    idx = np.searchsorted(c_tf, c1, side="right") - 1
    valid = idx >= 0
    assert (c_tf[idx[valid]] <= c1[valid]).all(), "Higher-TF to 1h lookahead detected!"
    out = pd.DataFrame(index=df1.index)
    for col in cols:
        arr = np.full(len(df1), np.nan, dtype=float)
        arr[valid] = df_tf[col].to_numpy(dtype=float)[idx[valid]]
        out[col] = arr
    return out


def align_tf_to_1h_entry(ts_axis: np.ndarray, df_tf: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Causal alignment for open-of-bar entry decisions: only bars with close_ts <= ts_axis[i]."""
    c_tf = df_tf["close_ts"].to_numpy(dtype=np.int64)
    idx = np.searchsorted(c_tf, ts_axis, side="right") - 1
    valid = idx >= 0
    assert (c_tf[idx[valid]] <= ts_axis[valid]).all(), "Higher-TF to 1h open lookahead detected!"
    out = pd.DataFrame(index=np.arange(len(ts_axis)))
    for col in cols:
        arr = np.full(len(ts_axis), np.nan, dtype=float)
        arr[valid] = df_tf[col].to_numpy(dtype=float)[idx[valid]]
        out[col] = arr
    return out


def run_portfolio_sim_ext(
    ts_axis: np.ndarray,
    dfs_1h: dict[str, pd.DataFrame],
    funding_maps: dict[str, dict[int, float]],
    strat_signals: dict[str, dict],
    cost_tuple: tuple[float, float, float],
    *,
    symbols: list[str] | None = None,
    max_slots: int = 6,
    total_leverage: float = 1.5,
    sizing_mode: str = "equal",  # "equal" | "risk_parity" | "inv_vol_norm"
    risk_per_trade_pct: float = 0.01,
    max_slot_lev: float = 0.35,
    min_slot_lev: float = 0.12,
    long_size_mult: float = 1.0,
    short_size_mult: float = 1.0,
    size_mult_map: dict[str, np.ndarray] | None = None,
    be_trigger_atr: float | None = None,
    be_offset_atr: float = 0.15,
    step_lock_levels: list[tuple[float, float]] | None = None,
    trail_after_atr: float | None = None,
    trail_dist_atr: float | None = None,
    max_per_side: int | None = None,
    max_net_imbalance: int | None = None,
    dd_throttle: tuple[float, float, float] | None = None,
    sl_cooldown_h: int = 0,
    flip_on_reverse: bool = False,
    return_daily_eq: bool = False,
    return_trades: bool = False,
    renew_hold_on_signal: bool = False,
    max_total_hold_1h: int | None = None,
    max_pos_per_symbol: int = 1,
    min_stack_gap_1h: int = 0,
    return_occupancy: bool = False,
    entry_mult_fn: Callable[[int, str, int, float, tuple[EntryHolding, ...],
                             tuple[EntryClose, ...], float, Any], float] | None = None,
    eval_start_ms: int | None = None,
    return_hourly_stats: bool = False,
    replay_execution: ReplayExecution | None = None,
) -> dict[str, Any]:
    """Simulate causally. An optional sizing callback's ``ctx`` supplies its precomputed inputs."""
    entry_ctx = getattr(entry_mult_fn, "ctx", None) if entry_mult_fn is not None else None
    hold_cap = max_total_hold_1h if renew_hold_on_signal else None
    stacking = max_pos_per_symbol > 1
    sym_list = symbols if symbols is not None else list(bm.SYMBOLS)
    ent_cost, ex_tp_cost, ex_other_cost = cost_tuple
    n1 = len(ts_axis)
    eval_anchor = bm.EVAL_START_MS if eval_start_ms is None else eval_start_ms
    if eval_start_ms is None:
        start_i = int(np.argmax(ts_axis >= eval_anchor))
    else:
        start_i = int(ts_axis.searchsorted(eval_anchor))
        if start_i == n1:
            raise ValueError("回放起点晚于最后一个行情小时")
    day_arr = ts_axis // 86_400_000

    o = {s: dfs_1h[s]["open"].to_numpy(dtype=float) for s in sym_list}
    h = {s: dfs_1h[s]["high"].to_numpy(dtype=float) for s in sym_list}
    l = {s: dfs_1h[s]["low"].to_numpy(dtype=float) for s in sym_list}
    c = {s: dfs_1h[s]["close"].to_numpy(dtype=float) for s in sym_list}
    qv = {s: dfs_1h[s]["quote_vol"].to_numpy(dtype=float) for s in sym_list}

    is_custom_sizing = (
        stacking or sizing_mode != "equal"
        or long_size_mult != 1.0
        or short_size_mult != 1.0
        or size_mult_map is not None
        or dd_throttle is not None
    )
    sizing_cfg = SizingConfig(max_slots, total_leverage, sizing_mode, risk_per_trade_pct,
                             max_slot_lev, min_slot_lev, long_size_mult, short_size_mult,
                             max_per_side, max_net_imbalance, max_pos_per_symbol, is_custom_sizing)
    sorted_steps = sorted(step_lock_levels, key=lambda x: x[0]) if step_lock_levels else None

    wallet = 1.0
    positions: dict[int, ExtPosition] = {}
    last_open_i: dict[str, int] = {}
    lot_seq = stacked_opens = 0
    trades = []
    peak = 1.0
    min_eq = 1.0
    mdd = 0.0

    is_peak = 1.0
    is_mdd = 0.0
    oos_peak = None
    oos_mdd = 0.0

    slot_hist = np.zeros(max_slots + 1, dtype=int)
    total_fees = 0.0
    total_funding = 0.0
    daily_eq: dict[int, float] = {}
    oos_start_eq = None
    recent_start_eq = None
    gross_lev_sum = max_gross_lev = 0.0
    eval_bars = 0

    dd_throttled = False
    breaker_peak = 1.0
    breaker_at_ms = None
    reference_open = replay_execution.reference_open if replay_execution else None
    hold_bar_ms = replay_execution.hold_bar_ms if replay_execution else None
    maker_tp_buffer = replay_execution.maker_tp_buffer if replay_execution else None
    entry_orders = replay_execution.entry_orders if replay_execution else None
    fill_ranges: dict[int, tuple[float, float, float]] = {}
    last_sl_i: dict[str, int] = {}

    def timeout_at(i: int, entry_i: int, hold_hours: int) -> int | None:
        deadline = i + hold_hours - 1 if hold_hours > 0 else None
        if hold_bar_ms is not None and hold_hours > 0:
            target = ts_axis[i] + hold_hours * hold_bar_ms
            deadline = int(ts_axis.searchsorted(target)) - 1 if target <= ts_axis[-1] + hold_bar_ms else None
        if hold_cap is None:
            return deadline
        cap = entry_i + hold_cap - 1
        return cap if deadline is None else min(deadline, cap)

    def close_pos(lot: int, exit_p: float, reason: str, exit_i: int) -> None:
        nonlocal wallet, total_fees
        pos = positions.pop(lot)
        pnl = pos.qty * (exit_p - pos.entry_price)
        exit_notional = abs(pos.qty) * exit_p
        ex_rate = ex_tp_cost if reason == "TP" else ex_other_cost
        ex_fee = exit_notional * ex_rate
        wallet += pnl + pos.funding_cash - ex_fee
        total_fees += ex_fee
        net_dollar = pnl + pos.funding_cash - pos.entry_fee - ex_fee
        net_ret_on_margin = net_dollar / max(1e-12, pos.entry_notional / total_leverage)
        if reason == "SL":
            last_sl_i[pos.symbol] = exit_i
        trades.append({
            "symbol": pos.symbol,
            "side": pos.side,
            "entry_ts": int(ts_axis[pos.entry_i]),
            "exit_ts": int(ts_axis[exit_i]),
            "entry_day": int(day_arr[pos.entry_i]),
            "reason": reason,
            "tp_pct": float(pos.tp_pct),
            "sl_pct": float(pos.sl_pct),
            "hold_h": int(exit_i - pos.entry_i + 1),
            "net_dollar": float(net_dollar),
            "net_ret": float(net_ret_on_margin),
            "funding_cash": float(pos.funding_cash),
        })
        if stacking:
            trades[-1]["lot"] = lot

    def open_position(i, entry, held):
        nonlocal wallet, total_fees, lot_seq, stacked_opens
        sym, sd, a, ep, notional, fee, sl_p, sl_pct_tmp = entry
        sig = strat_signals[sym]
        wallet -= fee
        total_fees += fee
        qty = sd * (notional / ep)
        tp_p = (ep + sd * sig["tp_mult"] * a) if sig["tp_mult"] is not None else np.nan
        if replay_execution is not None:
            tp_p = replay_execution.trigger_price(sym, tp_p)
        tr_p = (ep - sd * sig["trail_mult"] * a) if sig["trail_mult"] is not None else np.nan

        lot_seq += 1
        positions[lot_seq] = ExtPosition(
            symbol=sym,
            side=sd,
            qty=qty,
            entry_price=ep,
            entry_i=i,
            entry_notional=notional,
            entry_atr=a,
            tp_price=tp_p,
            sl_price=sl_p,
            trail_stop=tr_p,
            trail_active=(sig["trail_mult"] is not None),
            stop_stage="SL",
            tp_pct=(abs(tp_p - ep) / ep * 100.0) if np.isfinite(tp_p) else 0.0,
            sl_pct=sl_pct_tmp * 100.0 if np.isfinite(sl_p) else 0.0,
            funding_cash=0.0,
            entry_fee=fee,
            timeout_i=timeout_at(i, i, sig["max_hold_1h"]),
        )
        if sym in held:
            stacked_opens += 1
        if stacking and min_stack_gap_1h > 0:
            last_open_i[sym] = i

    for i in range(start_i, n1):
        ts_now = int(ts_axis[i])

        for pos in positions.values():
            sym = pos.symbol
            rate = funding_maps[sym].get(ts_now)
            if rate is not None:
                f_cash = -pos.qty * o[sym][i] * rate
                pos.funding_cash += f_cash
                total_funding += f_cash

        if oos_start_eq is None and ts_now >= bm.OOS_START_MS:
            unr_open = sum(p.qty * (o[p.symbol][i] - p.entry_price) + p.funding_cash for p in positions.values())
            oos_start_eq = wallet + unr_open
            oos_peak = max(1e-12, oos_start_eq)
        if recent_start_eq is None and ts_now >= bm.RECENT_START_MS:
            unr_open = sum(p.qty * (o[p.symbol][i] - p.entry_price) + p.funding_cash for p in positions.values())
            recent_start_eq = wallet + unr_open

        held: dict[str, list[ExtPosition]] = {}
        for lot, pos in list(positions.items()):
            sym = pos.symbol
            sig = strat_signals[sym]
            rev_hit = not stacking and flip_on_reverse and (int(sig["ent_side"][i]) == -pos.side)
            if (pos.side == 1 and sig["ext_long"][i]) or (pos.side == -1 and sig["ext_short"][i]) or rev_hit:
                close_pos(lot, o[sym][i], "REV" if rev_hit else "SIGNAL", i)
            else:
                held.setdefault(sym, []).append(pos)

        if renew_hold_on_signal:
            for sym, lots in held.items():
                sig = strat_signals[sym]
                if len(lots) >= max_pos_per_symbol and sig["max_hold_1h"] > 0 and sig["ent_side"][i] == lots[-1].side:
                    lots[-1].timeout_i = timeout_at(i, lots[-1].entry_i, sig["max_hold_1h"])

        unr_open = sum(p.qty * (o[p.symbol][i] - p.entry_price) + p.funding_cash for p in positions.values())
        eq_open = max(0.0, wallet + unr_open)
        if replay_execution is not None and dd_throttle is not None and ts_now % bm.HOUR == 0:
            breaker_peak = max(breaker_peak, eq_open)
            if not dd_throttled and eq_open <= breaker_peak * (1 + dd_throttle[0]):
                dd_throttled = True
                breaker_at_ms = ts_now

        if entry_orders is not None:
            fill_ranges.clear()
            if entry_orders.pending:
                for fill in entry_orders.replace_expired(
                    ts_now, {s: o[s][i] for s in sym_list}, {s: qv[s][i] for s in sym_list},
                    strat_signals, wallet,
                ):
                    open_position(i, fill, held)

        avail = max_slots - len(positions)
        if avail > 0 and eq_open > 0.0:
            cands = []
            for sym in sym_list:
                if sl_cooldown_h > 0 and sym in last_sl_i and (i - last_sl_i[sym]) < sl_cooldown_h:
                    continue
                sig = strat_signals[sym]
                sd = int(sig["ent_side"][i])
                lots = held.get(sym)
                if lots and (len(lots) >= max_pos_per_symbol or sd != lots[-1].side
                             or (min_stack_gap_1h > 0 and i - last_open_i[sym] < min_stack_gap_1h)):
                    continue
                if (sd != 0 and (entry_orders is not None or qv[sym][i] > 0.0)
                        and np.isfinite(sig["ent_atr"][i]) and sig["ent_atr"][i] > 0.0):
                    opening = o[sym][i]
                    if reference_open is not None:
                        opening = reference_open(sym, ts_now)
                        if not np.isfinite(opening) or opening <= 0:
                            continue
                    cands.append(Candidate(float(sig["ent_score"][i]), sym, sd, float(sig["ent_atr"][i]),
                                           opening, sig["sl_mult"],
                                           float(size_mult_map[sym][i]) if size_mult_map is not None else None))
            if cands:
                cur_gross = sum(abs(p.qty) * o[p.symbol][i] for p in positions.values()) if is_custom_sizing else 0.0
                held_gross = {sym: sum(abs(p.qty) * o[sym][i] for p in held.get(sym, ()))
                              for _, sym, *_ in cands} if stacking else {}
                adjust = None
                if entry_mult_fn is not None:
                    prior_held = tuple(EntryHolding(p.symbol, p.side, p.entry_notional, p.entry_price,
                                                    int(ts_axis[p.entry_i])) for p in positions.values())
                    closed_view = tuple(EntryClose(tr["symbol"], tr["side"], tr["exit_ts"], tr["reason"])
                                        for tr in trades)

                    def adjust(sym, side, notional, chosen):
                        held_view = prior_held + tuple(EntryHolding(e.symbol, e.side, e.notional, e.price, ts_now)
                                                       for e in chosen)
                        return entry_mult_fn(ts_now, sym, side, notional, held_view, closed_view, eq_open, entry_ctx)

                entries = select_entries(
                    cands, [p.side for p in positions.values()], eq_open, sizing_cfg,
                    cur_gross=cur_gross, held_symbol_gross=held_gross, wallet=wallet, entry_cost=ent_cost,
                    drawdown_mult=dd_throttle[2] if dd_throttle is not None and dd_throttled else None,
                    adjust=adjust,
                )
                for entry in entries:
                    sym, sd, a, ep, notional, fee, sl_p, sl_pct_tmp = entry
                    sig = strat_signals[sym]
                    if entry_orders is not None:
                        fill = entry_orders.submit(entry, ts_now, sig["sl_mult"], ent_cost)
                        if fill is not None:
                            accepted, fill_range = fill
                            open_position(i, accepted, held)
                            fill_ranges[lot_seq] = fill_range
                        continue
                    if replay_execution is not None:
                        if reference_open is not None:
                            ep = o[sym][i]
                            sl_p = ep - sd * sig["sl_mult"] * a
                            sl_pct_tmp = abs(ep - sl_p) / ep
                        notional = replay_execution.order_size(sym, notional, ep, ts_now)
                        if notional <= 0:
                            continue
                        fee = notional * ent_cost
                        sl_p = replay_execution.trigger_price(sym, sl_p)
                        entry = Entry(sym, sd, a, ep, notional, fee, sl_p, sl_pct_tmp)
                    open_position(i, entry, held)

        for lot, pos in list(positions.items()):
            sym = pos.symbol
            sig = strat_signals[sym]
            bar_open, bar_high, bar_low = o[sym][i], h[sym][i], l[sym][i]
            if lot in fill_ranges:
                bar_open, bar_high, bar_low = fill_ranges[lot]
            ex_p = None
            reason = None

            if np.isfinite(pos.sl_price):
                if pos.side == 1 and bar_low <= pos.sl_price:
                    ex_p = min(bar_open, pos.sl_price)
                    reason = pos.stop_stage
                elif pos.side == -1 and bar_high >= pos.sl_price:
                    ex_p = max(bar_open, pos.sl_price)
                    reason = pos.stop_stage

            if ex_p is None and pos.trail_active and np.isfinite(pos.trail_stop):
                if pos.side == 1 and bar_low <= pos.trail_stop:
                    ex_p = min(bar_open, pos.trail_stop)
                    reason = "TRAIL"
                elif pos.side == -1 and bar_high >= pos.trail_stop:
                    ex_p = max(bar_open, pos.trail_stop)
                    reason = "TRAIL"

            if ex_p is None and np.isfinite(pos.tp_price):
                if maker_tp_buffer is not None:
                    if (pos.side == 1 and bar_high > pos.tp_price * (1 + maker_tp_buffer)
                            or pos.side == -1 and bar_low < pos.tp_price * (1 - maker_tp_buffer)):
                        ex_p = pos.tp_price
                        reason = "TP"
                elif pos.side == 1 and bar_high >= pos.tp_price:
                    ex_p = max(bar_open, pos.tp_price)
                    reason = "TP"
                elif pos.side == -1 and bar_low <= pos.tp_price:
                    ex_p = min(bar_open, pos.tp_price)
                    reason = "TP"

            if ex_p is None and pos.timeout_i is not None and i >= pos.timeout_i:
                ex_p = c[sym][i]
                reason = "TIME"

            if ex_p is not None:
                close_pos(lot, ex_p, reason, i)
                continue

            gain_atr = pos.side * (c[sym][i] - pos.entry_price) / pos.entry_atr

            if be_trigger_atr is not None and gain_atr >= be_trigger_atr and np.isfinite(pos.sl_price):
                new_sl = pos.entry_price + pos.side * be_offset_atr * pos.entry_atr
                if pos.side == 1 and new_sl > pos.sl_price:
                    pos.sl_price = new_sl
                    if pos.stop_stage == "SL":
                        pos.stop_stage = "BE_SL"
                elif pos.side == -1 and new_sl < pos.sl_price:
                    pos.sl_price = new_sl
                    if pos.stop_stage == "SL":
                        pos.stop_stage = "BE_SL"

            if sorted_steps is not None and np.isfinite(pos.sl_price):
                for trig_atr, lock_atr in sorted_steps:
                    if gain_atr >= trig_atr:
                        new_sl = pos.entry_price + pos.side * lock_atr * pos.entry_atr
                        if pos.side == 1 and new_sl > pos.sl_price:
                            pos.sl_price = new_sl
                            pos.stop_stage = "LOCK_SL"
                        elif pos.side == -1 and new_sl < pos.sl_price:
                            pos.sl_price = new_sl
                            pos.stop_stage = "LOCK_SL"

            active_dist = None
            if sig["trail_mult"] is not None:
                active_dist = sig["trail_mult"]
            elif trail_after_atr is not None and trail_dist_atr is not None:
                if gain_atr >= trail_after_atr:
                    pos.trail_active = True
                if pos.trail_active:
                    active_dist = trail_dist_atr

            if active_dist is not None and pos.trail_active:
                upd_atr = float(sig["trail_update_atr"][i]) if np.isfinite(sig["trail_update_atr"][i]) else pos.entry_atr
                cand_tr = c[sym][i] - pos.side * active_dist * upd_atr
                if not np.isfinite(pos.trail_stop):
                    pos.trail_stop = cand_tr
                elif pos.side == 1:
                    pos.trail_stop = max(pos.trail_stop, cand_tr)
                else:
                    pos.trail_stop = min(pos.trail_stop, cand_tr)

        slot_hist[len(positions)] += 1
        unr_close = sum(p.qty * (c[p.symbol][i] - p.entry_price) + p.funding_cash for p in positions.values())
        eq_close = max(0.0, wallet + unr_close)
        gross_close = sum(abs(p.qty) * c[p.symbol][i] for p in positions.values())
        if eq_close > 0:
            gross_lev = gross_close / eq_close
            gross_lev_sum += gross_lev
            if return_hourly_stats:
                max_gross_lev = max(max_gross_lev, gross_lev)
        eval_bars += 1

        if eq_close < min_eq:
            min_eq = eq_close
        if eq_close > peak:
            peak = eq_close
        dd = eq_close / peak - 1.0 if peak > 0 else 0.0
        if dd < mdd:
            mdd = dd

        if ts_now < bm.OOS_START_MS:
            if eq_close > is_peak:
                is_peak = eq_close
            dd_is = eq_close / is_peak - 1.0 if is_peak > 0 else 0.0
            if dd_is < is_mdd:
                is_mdd = dd_is
        elif oos_peak is not None:
            if eq_close > oos_peak:
                oos_peak = eq_close
            dd_oos = eq_close / oos_peak - 1.0 if oos_peak > 0 else 0.0
            if dd_oos < oos_mdd:
                oos_mdd = dd_oos

        if dd_throttle is not None and replay_execution is None:
            trig_dd, rec_dd, _ = dd_throttle
            if not dd_throttled and dd <= trig_dd:
                dd_throttled = True
            elif dd_throttled and dd >= rec_dd:
                dd_throttled = False

        daily_eq[int(day_arr[i])] = eq_close

    d_keys = sorted(daily_eq.keys())
    eq_series = pd.Series(
        [daily_eq[k] for k in d_keys],
        index=pd.to_datetime([k * 86_400_000 for k in d_keys], unit="ms", utc=True),
    )
    end_eq = float(eq_series.iloc[-1])
    total_ret_pct = (end_eq - 1.0) * 100.0
    total_days = int((ts_axis[-1] - eval_anchor) // 86_400_000) + 1
    years = total_days / 365.25
    cagr_pct = ((end_eq ** (1.0 / years)) - 1.0) * 100.0 if end_eq > 0 else -100.0
    daily_ret = eq_series.pct_change().dropna()
    sharpe = float(daily_ret.mean() / daily_ret.std() * math.sqrt(365.0)) if daily_ret.std() > 0 else 0.0
    calmar = (cagr_pct / abs(mdd * 100.0)) if mdd < 0 else 0.0

    is_daily = daily_ret[daily_ret.index < pd.Timestamp("2025-01-01T00:00:00Z")]
    oos_daily = daily_ret[daily_ret.index >= pd.Timestamp("2025-01-01T00:00:00Z")]
    is_sharpe = float(is_daily.mean() / is_daily.std() * math.sqrt(365.0)) if len(is_daily) > 5 and is_daily.std() > 0 else 0.0
    oos_sharpe = float(oos_daily.mean() / oos_daily.std() * math.sqrt(365.0)) if len(oos_daily) > 5 and oos_daily.std() > 0 else 0.0

    is_end_eq = float(oos_start_eq or end_eq)
    is_ret = (is_end_eq - 1.0) * 100.0
    oos_ret = (end_eq / is_end_eq - 1.0) * 100.0 if is_end_eq > 0 else -100.0
    rec_base = float(recent_start_eq or end_eq)
    recent_ret = (end_eq / rec_base - 1.0) * 100.0 if rec_base > 0 else -100.0

    annual = {}
    prev_y = 1.0
    for yr, grp in eq_series.groupby(eq_series.index.year):
        y_end = float(grp.iloc[-1])
        annual[str(yr)] = round((y_end / prev_y - 1.0) * 100.0, 2)
        prev_y = y_end

    day_counts = defaultdict(int)
    for t in trades:
        day_counts[t["entry_day"]] += 1

    wins = [t["net_dollar"] for t in trades if t["net_dollar"] > 0]
    losses = [t["net_dollar"] for t in trades if t["net_dollar"] <= 0]
    wr = (len(wins) / len(trades) * 100.0) if trades else 0.0
    pf = (sum(wins) / abs(sum(losses))) if losses and sum(losses) != 0 else 0.0

    long_pnl = sum(t["net_dollar"] for t in trades if t["side"] == 1) * 100.0
    short_pnl = sum(t["net_dollar"] for t in trades if t["side"] == -1) * 100.0
    avg_hold = float(np.mean([t["hold_h"] for t in trades])) if trades else 0.0

    per_symbol = {}
    for sym in sym_list:
        st = [t for t in trades if t["symbol"] == sym]
        sw = sum(1 for t in st if t["net_dollar"] > 0)
        per_symbol[sym] = {
            "trades": len(st),
            "win_rate_pct": round(sw / len(st) * 100.0, 1) if st else 0.0,
            "net_pnl_pct_init": round(sum(t["net_dollar"] for t in st) * 100.0, 2),
        }

    out: dict[str, Any] = {
        "final_nav": round(end_eq, 4),
        "min_nav": round(float(min_eq), 4),
        "total_return_pct": round(total_ret_pct, 2),
        "cagr_pct": round(cagr_pct, 2),
        "is_22_24_pct": round(is_ret, 2),
        "is_sharpe": round(is_sharpe, 2),
        "is_mdd_pct": round(float(is_mdd) * 100.0, 2),
        "oos_25_26_pct": round(oos_ret, 2),
        "oos_sharpe": round(oos_sharpe, 2),
        "oos_mdd_pct": round(float(oos_mdd) * 100.0, 2),
        "recent_2026_11_12_pct": round(recent_ret, 2),
        "mdd_pct": round(float(mdd) * 100.0, 2),
        "sharpe": round(sharpe, 2),
        "calmar": round(calmar, 2),
        "avg_gross_lev": round(gross_lev_sum / max(1, eval_bars), 2),
        "avg_hold_hours": round(avg_hold, 1),
        "total_trades": len(trades),
        "trades_per_day": round(len(trades) / total_days, 2),
        "active_day_pct": round(len(day_counts) / total_days * 100.0, 1),
        "win_rate_pct": round(wr, 2),
        "profit_factor": round(pf, 2),
        "fees_pct_init": round(total_fees * 100.0, 2),
        "funding_pct_init": round(total_funding * 100.0, 2),
        "long_pnl_pct_init": round(long_pnl, 2),
        "short_pnl_pct_init": round(short_pnl, 2),
        "annual_pct": annual,
        "exit_reasons": {k: sum(1 for t in trades if t["reason"] == k) for k in sorted({t["reason"] for t in trades})},
        "per_symbol": per_symbol,
    }
    if replay_execution is not None:
        out["breaker_at_ms"] = breaker_at_ms
    if return_daily_eq:
        out["daily_eq_series"] = {str(idx)[:10]: float(val) for idx, val in eq_series.items()}
    if return_trades:
        out["trades"] = trades
    if return_occupancy:
        out["slot_hist"] = slot_hist.tolist()
        out["stacked_opens"] = stacked_opens
        out["open_sides"] = [p.side for p in positions.values()]
    if return_hourly_stats:
        out["hourly_stats"] = dict(drawdown_pct=float(mdd) * 100.0,
                                   avg_gross_lev=gross_lev_sum / eval_bars, max_gross_lev=max_gross_lev)
    return out
