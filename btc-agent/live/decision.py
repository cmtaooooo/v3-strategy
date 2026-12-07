"""V3 allocation using closed Binance bars and a separate hourly opening print."""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
from engine import market_data as market
from engine.portfolio_sim import resample_tf
from engine.sizing import Candidate, SizingConfig, select_entries
from strategies.v3_baseline import BASELINE_V3_SPEC, build_v3_signals, prepare_v3_entry

SYMBOLS = tuple(market.POOLS['multi12'])
SPEC = BASELINE_V3_SPEC
TF_HOURS = int(SPEC['tf'][:-1])
TF = TF_HOURS * market.HOUR
LOOKBACK = 180 * market.DAY
ENTRY_COST = market.COSTS['gate_rebate70'][0]
CONFIG = SizingConfig(
    max_slots=SPEC['max_slots'], total_leverage=2.8125, sizing_mode=SPEC['sizing_mode'],
    risk_per_trade_pct=0.0225, max_slot_lev=0.75, min_slot_lev=0.12,
    long_size_mult=1.0, short_size_mult=1.0, max_per_side=None,
    max_net_imbalance=SPEC['max_net_imbalance'], max_pos_per_symbol=1, custom_caps=True,
)
SIM_CONFIG = dict(market.BASE_PORTFOLIO_CFG, total_leverage=CONFIG.total_leverage,
                  risk_per_trade_pct=CONFIG.risk_per_trade_pct, max_slot_lev=CONFIG.max_slot_lev)


@dataclass(frozen=True)
class AllocationState:
    equity: float
    wallet: float
    gross: float
    sides: dict[str, int]


@dataclass(frozen=True)
class Opening:
    symbol: str
    side: int
    notional: float
    atr: float
    multiplier: float
    score: float
    price: float


@dataclass(frozen=True)
class Signals:
    frames: dict
    rules: dict
    breadth: float
    premium: dict[str, float]
    weights: dict

    def diagnostics(self) -> dict:
        out = {}
        for symbol, frame in self.frames.items():
            bars = resample_tf(frame, TF_HOURS)
            ratio = market.ind.taker_buy_ratio(bars.taker_buy_volume, bars.volume)
            rule = self.rules[symbol]
            out[symbol] = {
                'side': int(rule['ent_side'][0]), 'score': float(rule['ent_score'][0]),
                'ratio': float(ratio.iloc[-1]),
                'ratio_mean': float(ratio.rolling(SPEC['taker_buy_ma_bars']).mean().iloc[-1]),
                'breadth': self.breadth, 'premium': self.premium[symbol],
                'multiplier': float(self.weights[symbol][0]),
                'last_observed_ms': (int(frame.loc[frame.open_observed, 'ts'].iloc[-1])
                                     if frame.open_observed.any() else None),
            }
        return out


def signals_at(round_ms: int, frames: dict, premium: dict[str, float]) -> Signals:
    """Keep the regular hourly decision axis, but exclude the current hour from all features."""
    frames = {s: f.loc[(f.ts >= round_ms - LOOKBACK) & (f.ts < round_ms)] for s, f in frames.items()}
    axis = np.arange(round_ms - LOOKBACK, round_ms + market.HOUR, market.HOUR, dtype=np.int64)
    raw = build_v3_signals(axis, frames)
    tail = {s: dict(r, **{k: r[k][-1:] for k in market.ENTRY_FIELDS}) for s, r in raw.items()}
    breadth = market.pool_breadth_4h(axis[-1:], frames)
    rules, weights = prepare_v3_entry(SimpleNamespace(
        signals=tail, breadth=breadth, basis={s: np.array([premium[s]]) for s in frames},
    ))
    return Signals(frames, rules, float(breadth[0]), premium, weights)


def allocate(signals: Signals, reference_opens: dict[str, float], state: AllocationState) -> list[Opening]:
    if state.equity <= 0:
        return []
    candidates = []
    for symbol, price in reference_opens.items():
        rule = signals.rules[symbol]
        side, score, atr = (int(rule['ent_side'][0]), float(rule['ent_score'][0]), float(rule['ent_atr'][0]))
        if (symbol not in state.sides and side and np.isfinite(atr) and atr > 0
                and bool(signals.frames[symbol].open_observed.iloc[-1])):
            candidates.append(Candidate(score, symbol, side, atr, price, rule['sl_mult'],
                                        float(signals.weights[symbol][0])))
    selected = select_entries(candidates, list(state.sides.values()), state.equity, CONFIG,
                              cur_gross=state.gross, held_symbol_gross={}, wallet=state.wallet,
                              entry_cost=ENTRY_COST)
    return [Opening(e.symbol, e.side, float(e.notional), e.atr, float(signals.weights[e.symbol][0]),
                    float(signals.rules[e.symbol]['ent_score'][0]), float(e.price)) for e in selected]


def decide(round_ms: int, frames: dict, premium: dict[str, float], reference_opens: dict[str, float],
           state: AllocationState) -> tuple[list[Opening], Signals]:
    signals = signals_at(round_ms, frames, premium)
    return allocate(signals, reference_opens, state), signals
