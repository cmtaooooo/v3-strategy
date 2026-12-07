"""Read-only market inputs and causal signal preparation for portfolio replay."""
from __future__ import annotations

import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd

BTC_AGENT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = BTC_AGENT_ROOT / "playbook" / "btc-trend-baseline" / "src"
for path in (BTC_AGENT_ROOT, SRC_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import indicators as ind

from data_fetch.fetch_blind12 import BLIND_SYMBOLS
from data_fetch.fetch_multi12 import SYMBOLS

DATA_DIR = BTC_AGENT_ROOT / "data"
DEV8 = "BTCUSDT SOLUSDT XRPUSDT DOGEUSDT LINKUSDT DOTUSDT AAVEUSDT ATOMUSDT".split()
VAL8_ETH = "ETHUSDT BNBUSDT ADAUSDT AVAXUSDT LTCUSDT NEARUSDT UNIUSDT BCHUSDT".split()
VAL8_MID = "FILUSDT ETCUSDT ALGOUSDT SANDUSDT CRVUSDT TRXUSDT MANAUSDT AXSUSDT".split()
POOLS = {"dev8": DEV8, "val8_eth": VAL8_ETH, "val8_mid": VAL8_MID,
         "val16": VAL8_ETH + VAL8_MID, "multi12": SYMBOLS}
EVAL_START_MS = int(pd.Timestamp("2022-01-01T00:00:00Z").timestamp() * 1000)
OOS_START_MS = int(pd.Timestamp("2025-01-01T00:00:00Z").timestamp() * 1000)
RECENT_START_MS = int(pd.Timestamp("2026-11-01T00:00:00Z").timestamp() * 1000)
EVAL_END = "2026-12-04"
HOUR = 3_600_000
DAY = 24 * HOUR
# Entry, take-profit exit, and other exit. Each includes assumed slippage.
COSTS = {
    "rebate_taker": (0.00056, 0.00056, 0.00056),
    "full_taker": (0.00080, 0.00080, 0.00080),
    "stress_12bps": (0.0012, 0.0012, 0.0012),
    "gate_rebate70": (0.000425,) * 3,
    "gate_full": (0.00095,) * 3,
}
METRICS = tuple((
    "total_return_pct cagr_pct is_22_24_pct oos_25_26_pct mdd_pct sharpe "
    "calmar avg_gross_lev trades_per_day profit_factor win_rate_pct annual_pct "
    "total_trades final_nav exit_reasons"
).split())
ENTRY_FIELDS = {"ent_side": 0, "ent_score": 0.0, "ent_atr": np.nan}
BASE_PORTFOLIO_CFG = dict(
    max_slots=6, total_leverage=2.0, sizing_mode="risk_parity", risk_per_trade_pct=0.016,
    max_slot_lev=0.40 * (2.0 / 1.5), max_net_imbalance=4,
)


def open_ro(path):
    return closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True))


def load_pool(symbols, data_dir=None, *, db_path=None, start="2021-12-01", end=EVAL_END):
    """Read requested symbols on a shared calendar, locked by default."""
    data_dir = DATA_DIR if data_dir is None else Path(data_dir)
    start = pd.Timestamp(start, tz="UTC")
    end = pd.Timestamp(end, tz="UTC") + pd.Timedelta(hours=23)
    index = pd.date_range(start, end, freq="1h").as_unit("ms")
    axis = index.asi8.astype(np.int64)
    frames, funding = {}, {}
    sources = ((data_dir / "multi12_1h.sqlite", SYMBOLS), (data_dir / "blind12_1h.sqlite", BLIND_SYMBOLS))
    if db_path is not None:
        sources = ((Path(db_path), symbols),)
    for path, universe in sources:
        selected = [symbol for symbol in symbols if symbol in universe]
        if not selected:
            continue
        with open_ro(path) as db:
            for symbol in selected:
                frame = pd.read_sql_query(
                    "SELECT ts, o AS open, h AS high, l AS low, c AS close, vol AS volume, "
                    "quote_vol, tb_vol AS taker_buy_volume, tb_quote FROM bars_1h "
                    "WHERE symbol=? AND ts BETWEEN ? AND ? ORDER BY ts",
                    db, params=(symbol, int(axis[0]), int(axis[-1])),
                )
                assert not frame.empty and frame.ts.iloc[-1] == axis[-1], (path, symbol)
                assert db_path is not None or frame.ts.iloc[0] == axis[0], (path, symbol)
                frame.index = pd.to_datetime(frame.pop("ts"), unit="ms", utc=True)
                frame = frame.reindex(index)
                frame["ts"] = frame.index.as_unit("ms").asi8.astype(np.int64)
                assert np.array_equal(frame.ts.to_numpy(), axis)
                frame["close_ts"] = axis + HOUR
                frame["open_observed"] = frame.open > 0
                volumes = "volume quote_vol taker_buy_volume tb_quote".split()
                frame[volumes] = frame[volumes].fillna(0.0)
                frame["close"] = frame.close.ffill()
                for col in ("open", "high", "low"):
                    frame[col] = frame[col].fillna(frame.close)
                frames[symbol] = frame
                funding[symbol] = dict(db.execute(
                    "SELECT ts,rate FROM funding WHERE symbol=? AND ts<=? ORDER BY ts", (symbol, int(axis[-1]))
                ))
    return axis, {s: frames[s] for s in symbols}, funding


def execution_frames(dfs_1h):
    """Use observed opening prices for fills and keep raw volume in the signal frames."""
    return {symbol: frame.assign(quote_vol=frame["open_observed"])
            for symbol, frame in dfs_1h.items()}


def pool_breadth_4h(axis, frames, ema_period=60):
    """Fraction above the moving average, using only fully observed closed 4h bars."""
    from engine.portfolio_sim import align_tf_to_1h_entry, resample_tf

    sections = {}
    for symbol, frame in frames.items():
        bars = resample_tf(frame, 4)
        observed = frame.open_observed.resample("4h").sum().eq(4)
        close = bars.close.where(observed)
        ema = ind.ema(close, ema_period)
        above = (close > ema).where(close.notna() & ema.notna())
        sections[symbol] = pd.DataFrame({"close_ts": bars.close_ts, "above": above})
    section = pd.DataFrame({"close_ts": next(iter(sections.values())).close_ts})
    section["above"] = pd.DataFrame({s: bars.above for s, bars in sections.items()}).mean(axis=1)
    return align_tf_to_1h_entry(axis, section, ["above"]).above.to_numpy()


def premium_24h(axis, symbols, data_dir=None, *, db_path=None):
    data_dir = DATA_DIR if data_dir is None else Path(data_dir)
    out = {}
    closes = np.arange(axis[0] - DAY, axis[-1] + HOUR, HOUR, dtype=np.int64)
    with open_ro(data_dir / "ext_factors.sqlite" if db_path is None else db_path) as db:
        for symbol in symbols:
            rows = pd.read_sql_query(
                "SELECT ts,c FROM premium_1h WHERE symbol=? AND ts BETWEEN ? AND ? ORDER BY ts",
                db, params=(symbol, int(axis[0] - DAY), int(axis[-1] - HOUR)),
            )
            out[symbol] = rows.set_index("ts").c.reindex(closes).rolling(24).mean().shift(1).reindex(axis).to_numpy()
    return out


def build_taker_flow_signals(
    axis, frames, tf_hours=4, *, taker_buy_ma_bars=3, taker_buy_threshold=0.54,
    ema_period=20, atr_period=14, tp_atr_mult=4.0, sl_atr_mult=2.0,
    max_hold_hours=120, natr_band=(0.0, 100.0),
):
    """Place signals at the first hourly open at or after each higher-timeframe close."""
    from engine.portfolio_sim import align_tf_to_1h, resample_tf

    signals = {}
    for symbol, hourly in frames.items():
        bars = resample_tf(hourly, tf_hours)
        high, low, close = bars["high"], bars["low"], bars["close"]
        tbr = ind.taker_buy_ratio(bars["taker_buy_volume"], bars["volume"]).rolling(taker_buy_ma_bars).mean()
        ema = ind.ema(close, ema_period)
        bars["atr"] = ind.atr(high, low, close, atr_period)
        natr_ok = ind.natr(high, low, close, atr_period).between(*natr_band)
        long = natr_ok & (close > ema) & (tbr > taker_buy_threshold)
        short = natr_ok & (close < ema) & (tbr < 1.0 - taker_buy_threshold)
        signal = (long.astype(np.int8) - short.astype(np.int8)).to_numpy()
        close_ts = bars["close_ts"].to_numpy(dtype=np.int64)
        next_open = np.searchsorted(axis, close_ts, side="left")
        valid = next_open < len(axis)
        assert (axis[next_open[valid]] >= close_ts[valid]).all()
        active = valid & (long ^ short).to_numpy()
        entry = next_open[active]
        side = np.zeros(len(axis), dtype=np.int8)
        score = np.zeros(len(axis))
        atr = np.full(len(axis), np.nan)
        side[entry] = signal[active]
        score[entry] = (tbr - 0.5).abs().to_numpy()[active]
        atr[entry] = bars["atr"].to_numpy()[active]
        signals[symbol] = {
            "ent_side": side, "ent_score": score, "ent_atr": atr,
            "ext_long": np.zeros(len(side), dtype=bool), "ext_short": np.zeros(len(side), dtype=bool),
            "trail_update_atr": align_tf_to_1h(bars, hourly, ["atr"])["atr"].to_numpy(),
            "tp_mult": tp_atr_mult, "sl_mult": sl_atr_mult,
            "trail_mult": None, "max_hold_1h": max_hold_hours,
        }
    return signals


def shift_entry(values, delay, fill):
    if not delay:
        return values
    out = np.full_like(values, fill)
    out[delay:] = values[:-delay]
    return out


def same_side_halve(side, values, threshold):
    crowded = ((side > 0) & (values > threshold)) | ((side < 0) & (values < -threshold))
    return np.where(crowded, 0.5, 1.0)


def extract_metrics(result):
    values = {key: result[key] for key in METRICS}
    return {key: value.item() if isinstance(value, np.generic) else value for key, value in values.items()}
