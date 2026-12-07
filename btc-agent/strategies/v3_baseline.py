#!/usr/bin/env python3
"""Lock and verify the Candidate B multi-pool backtest (m2-baseline-v3)."""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

BTC_AGENT_ROOT = Path(__file__).resolve().parents[1]
if str(BTC_AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(BTC_AGENT_ROOT))

from engine.market_data import (
    BASE_PORTFOLIO_CFG, COSTS, DATA_DIR, ENTRY_FIELDS, EVAL_END, POOLS,
    build_taker_flow_signals, execution_frames, extract_metrics, load_pool,
    pool_breadth_4h, premium_24h, same_side_halve, shift_entry,
)
from engine.portfolio_sim import run_portfolio_sim_ext

BASELINE_V3_JSON = Path(__file__).resolve().with_name("v3_baseline.json")
POOLED_TILT = "D3_pool_breadth_soft50"
LOCKED_PREMIUM_BPS = 5
PREMIUM = f"Ext3_{LOCKED_PREMIUM_BPS}bps"
V3_RULES = ["T120", POOLED_TILT, PREMIUM]
BASELINE_V3_SPEC = {
    "version": "m2-baseline-v3",
    "description": (
        "Candidate B-Simpler: 4h TakerFlow(3>0.54/<0.46) + EMA20 + RP + |L-S|<=4 "
        "+ T120 + D3_pool_breadth_soft50 + Ext3_5bps "
        "(no NATR band, no Inhouse_Sent_A; 2.5x primary (1.25x scale), 2.0x conservative, 1.5x ref)"
    ),
    "rules": V3_RULES,
    "tf": "4h",
    "taker_buy_ma_bars": 3,
    "taker_buy_threshold": 0.54,
    "ema_period": 20,
    "atr_period": 14,
    "tp_atr_mult": 4.0,
    "sl_atr_mult": 2.0,
    "max_hold_hours": 120,
    "max_slots": 6,
    "sizing_mode": "risk_parity",
    "max_net_imbalance": 4,
    "natr_min_pct": 0.0,
    "natr_max_pct": 100.0,
    "primary_scale": 1.25,
    "primary_leverage": 2.5,
    "primary_risk_per_trade_pct": 0.020,
    "primary_max_slot_lev": 0.40 * (2.5 / 1.5),
    "conservative_leverage": 2.0,
    "conservative_risk_per_trade_pct": 0.016,
    "conservative_max_slot_lev": 0.40 * (2.0 / 1.5),
    "reference_leverage": 1.5,
    "reference_risk_per_trade_pct": 0.012,
    "reference_max_slot_lev": 0.40,
    "eval_start": "2022-01-01",
    "oos_start": "2025-01-01",
    "eval_end": EVAL_END,
    "total_days": 1799,
}
FEES = ("rebate_taker", "full_taker")
LOCKED_METRICS = (
    "final_nav", "total_return_pct", "is_22_24_pct", "oos_25_26_pct",
    "mdd_pct", "sharpe", "calmar", "total_trades",
)
ANCHORS = {
    ("multi12", "primary_2_5x"): dict(
        total_return_pct=3064.62, oos_25_26_pct=312.65, mdd_pct=-30.23, sharpe=1.84, calmar=3.36, total_trades=1164,
    ),
    ("val16", "primary_2_5x"): dict(
        total_return_pct=1371.17, oos_25_26_pct=118.41, mdd_pct=-45.22, sharpe=1.34, calmar=1.61, total_trades=1837,
    ),
    ("multi12", "conservative_2_0x"): dict(
        total_return_pct=1623.26, oos_25_26_pct=224.40, mdd_pct=-24.81, total_trades=1164,
    ),
    ("val16", "conservative_2_0x"): dict(
        total_return_pct=849.57, oos_25_26_pct=91.81, mdd_pct=-37.66, total_trades=1836,
    ),
}


@dataclass
class V3Inputs:
    axis: np.ndarray
    frames: dict
    funding: dict
    execution: dict
    breadth: np.ndarray
    basis: dict
    signals: dict


def build_v3_signals(axis, frames):
    spec = BASELINE_V3_SPEC
    return build_taker_flow_signals(
        axis, frames, tf_hours=int(spec["tf"][:-1]),
        taker_buy_ma_bars=spec["taker_buy_ma_bars"], taker_buy_threshold=spec["taker_buy_threshold"],
        ema_period=spec["ema_period"], atr_period=spec["atr_period"],
        tp_atr_mult=spec["tp_atr_mult"], sl_atr_mult=spec["sl_atr_mult"],
        max_hold_hours=spec["max_hold_hours"], natr_band=(spec["natr_min_pct"], spec["natr_max_pct"]),
    )


def load_v3_inputs(symbols, data_dir=DATA_DIR):
    axis, frames, funding = load_pool(symbols, data_dir)
    return V3Inputs(
        axis, frames, funding, execution_frames(frames), pool_breadth_4h(axis, frames),
        premium_24h(axis, symbols, data_dir), build_v3_signals(axis, frames),
    )


def prepare_v3_entry(exp, delay=0, premium_bps=LOCKED_PREMIUM_BPS):
    """Freeze entry weights at signal time, including for a delayed fill."""
    signals, weights = {}, {}
    for symbol, raw in exp.signals.items():
        side = raw["ent_side"]
        # Breadth dampens bets against the majority, while premium dampens crowded bets.
        size = same_side_halve(-side, exp.breadth - 0.5, 0.0)
        if premium_bps is not None:
            size *= same_side_halve(side, exp.basis[symbol], premium_bps / 10_000)
        signals[symbol] = dict(raw, **{key: shift_entry(raw[key], delay, fill)
                                       for key, fill in ENTRY_FIELDS.items()})
        weights[symbol] = shift_entry(size, delay, 1.0)
    return signals, weights


def run_sizing(exp: V3Inputs, tier: str, signals: dict, size_maps: dict) -> dict:
    spec = BASELINE_V3_SPEC
    cfg = dict(
        BASE_PORTFOLIO_CFG,
        total_leverage=spec[f"{tier}_leverage"],
        risk_per_trade_pct=spec[f"{tier}_risk_per_trade_pct"],
        max_slot_lev=spec[f"{tier}_max_slot_lev"],
    )
    fees = {}
    for fee in FEES:
        result = run_portfolio_sim_ext(
            exp.axis, exp.execution, exp.funding, signals, COSTS[fee],
            symbols=list(exp.frames), size_mult_map=size_maps, **cfg,
        )
        fees[fee] = extract_metrics(result)
    return fees


def compute_snapshot(data_dir=DATA_DIR) -> dict:
    results = {}
    for pool, symbols in POOLS.items():
        exp = load_v3_inputs(symbols, data_dir)
        signals, size_maps = prepare_v3_entry(exp)
        leverage_results = {
            "primary_2_5x": run_sizing(exp, "primary", signals, size_maps),
            "conservative_2_0x": run_sizing(exp, "conservative", signals, size_maps),
        }
        if pool == "multi12":
            leverage_results["reference_1_5x"] = run_sizing(exp, "reference", signals, size_maps)
        results[pool] = leverage_results
    return {"spec": BASELINE_V3_SPEC, "results": results}


def assert_anchors(snapshot: dict) -> None:
    for (pool, leverage), expected in ANCHORS.items():
        path = f"{pool}.{leverage}.rebate_taker"
        actual = snapshot["results"][pool][leverage]["rebate_taker"]
        for metric, value in expected.items():
            assert actual[metric] == value, f"Anchor mismatch in {path}.{metric}: {actual[metric]} vs {value}"


def verify_against_locked(current: dict, locked: dict) -> float:
    assert current["spec"] == locked["spec"], "BASELINE_V3_SPEC mismatch vs locked JSON!"
    actual_pools, locked_pools = current["results"], locked["results"]
    assert actual_pools.keys() == locked_pools.keys(), "Pool coverage mismatch"
    max_diff = 0.0
    for pool, leverages in actual_pools.items():
        assert leverages.keys() == locked_pools[pool].keys(), f"Leverage coverage mismatch in {pool}"
        for leverage, fees in leverages.items():
            locked_fees = locked_pools[pool][leverage]
            assert fees.keys() == locked_fees.keys(), f"Fee coverage mismatch in {pool}.{leverage}"
            for fee, actual in fees.items():
                for metric in LOCKED_METRICS:
                    expected = locked_fees[fee][metric]
                    diff = abs(float(actual[metric]) - float(expected))
                    assert diff < 1e-6, (
                        f"Drift in {pool}.{leverage}.{fee}.{metric}: {actual[metric]} vs {expected}"
                    )
                    max_diff = max(max_diff, diff)
    return max_diff


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="write the verified baseline snapshot")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="directory containing the market databases")
    args = parser.parse_args()
    snapshot = compute_snapshot(args.data_dir)
    assert_anchors(snapshot)

    for pool, leverages in snapshot["results"].items():
        for leverage, fees in leverages.items():
            for fee, r in fees.items():
                print(f"{pool}.{leverage}.{fee}: NAV={r['final_nav']:.4f}, "
                      f"return={r['total_return_pct']:+.2f}%, OOS={r['oos_25_26_pct']:+.2f}%, "
                      f"MDD={r['mdd_pct']:.2f}%, Sh={r['sharpe']:.2f}, "
                      f"Cal={r['calmar']:.2f}, trades={r['total_trades']}")

    if args.write:
        BASELINE_V3_JSON.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n")
        print(f"Locked v3 baseline snapshot written -> {BASELINE_V3_JSON}")
    else:
        locked = json.loads(BASELINE_V3_JSON.read_text())
        max_diff = verify_against_locked(snapshot, locked)
        print(f"Consistency check PASSED (max absolute error {max_diff:.8g} < 1e-6) against {BASELINE_V3_JSON}")


if __name__ == "__main__":
    main()
