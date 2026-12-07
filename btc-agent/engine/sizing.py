"""Causal entry allocation shared by portfolio simulation and live decisions."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, NamedTuple

import numpy as np


class Candidate(NamedTuple):
    score: float
    symbol: str
    side: int
    atr: float
    price: float
    sl_mult: float | None
    size_mult: float | None


class Entry(NamedTuple):
    symbol: str
    side: int
    atr: float
    price: float
    notional: float
    fee: float
    stop_price: float
    stop_pct: float


@dataclass(frozen=True)
class SizingConfig:
    max_slots: int
    total_leverage: float
    sizing_mode: str
    risk_per_trade_pct: float
    max_slot_lev: float
    min_slot_lev: float
    long_size_mult: float
    short_size_mult: float
    max_per_side: int | None
    max_net_imbalance: int | None
    max_pos_per_symbol: int
    custom_caps: bool


def select_entries(candidates, held_sides, eq_open, cfg: SizingConfig, *,
                   cur_gross, held_symbol_gross, wallet, entry_cost, drawdown_mult=None,
                   adjust: Callable[[str, int, float, list[Entry]], float] | None = None) -> list[Entry]:
    """Allocate entry notionals without mutating holdings or account state."""
    avail = cfg.max_slots - len(held_sides)
    long_cnt = held_sides.count(1)
    short_cnt = held_sides.count(-1)
    entries = []
    for _, sym, sd, a, ep, sl_mult, size_mult in sorted(candidates, key=lambda item: (-item.score, item.symbol)):
        if len(entries) >= avail:
            break
        if cfg.max_per_side is not None:
            if sd == 1 and long_cnt >= cfg.max_per_side:
                continue
            if sd == -1 and short_cnt >= cfg.max_per_side:
                continue
        if cfg.max_net_imbalance is not None:
            new_net = (long_cnt + (1 if sd == 1 else 0)) - (short_cnt + (1 if sd == -1 else 0))
            if abs(new_net) > cfg.max_net_imbalance:
                continue

        sl_p_tmp = (ep - sd * sl_mult * a) if sl_mult is not None else np.nan
        sl_pct_tmp = (abs(ep - sl_p_tmp) / ep) if np.isfinite(sl_p_tmp) and ep > 0 else 0.04
        if cfg.sizing_mode == "equal":
            notional = (eq_open * cfg.total_leverage) / cfg.max_slots
        elif cfg.sizing_mode == "risk_parity":
            raw_notional = eq_open * (cfg.risk_per_trade_pct / max(sl_pct_tmp, 0.005))
            notional = min(raw_notional, eq_open * cfg.max_slot_lev)
        elif cfg.sizing_mode == "inv_vol_norm":
            base_w = cfg.total_leverage / cfg.max_slots
            w_lev = float(np.clip(base_w * (0.04 / max(sl_pct_tmp, 0.005)), cfg.min_slot_lev, cfg.max_slot_lev))
            notional = eq_open * w_lev
        else:
            raise ValueError(f"Unknown sizing_mode: {cfg.sizing_mode}")

        notional *= (cfg.long_size_mult if sd == 1 else cfg.short_size_mult)
        if size_mult is not None:
            if not np.isfinite(size_mult) or size_mult <= 0.0:
                continue
            notional *= size_mult
        if drawdown_mult is not None:
            notional *= drawdown_mult

        if cfg.max_pos_per_symbol > 1:
            slot_cap = eq_open * cfg.max_slot_lev
            rem_symbol = max(0.0, slot_cap * cfg.max_pos_per_symbol - held_symbol_gross.get(sym, 0.0))
            notional = min(notional, slot_cap, rem_symbol)
        if cfg.custom_caps:
            rem_gross = max(0.0, eq_open * cfg.total_leverage - cur_gross)
            notional = min(notional, rem_gross)
        if adjust is not None:
            multiplier = adjust(sym, sd, notional, entries)
            if multiplier <= 0.0:
                continue
            notional *= multiplier
        if cfg.custom_caps and notional < eq_open * 0.02:
            continue

        fee = notional * entry_cost
        if wallet <= fee:
            continue
        wallet -= fee
        entries.append(Entry(sym, sd, a, ep, notional, fee, sl_p_tmp, sl_pct_tmp))
        cur_gross += notional
        if sd == 1:
            long_cnt += 1
        else:
            short_cnt += 1
    return entries
