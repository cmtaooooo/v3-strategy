"""Causal technical indicators and signal primitives for GetAgent Playbooks.

Pure NumPy/Pandas implementation compatible with the GetAgent sandbox runtime
(no TA-Lib, pandas-ta, or external network dependencies). Every function is
strictly causal: bar ``t`` depends only on bars ``<= t``.
"""
import math
from typing import Any, Optional, Union

import numpy as np
import pandas as pd


def _to_series(values: Union[pd.Series, np.ndarray, list[float]], index: Optional[pd.Index] = None) -> pd.Series:
    if isinstance(values, pd.Series):
        return values.astype(float)
    return pd.Series(np.asarray(values, dtype=float), index=index)


# ---------------------------------------------------------------------------
# 1. Trend Indicators
# ---------------------------------------------------------------------------

def sma(series: pd.Series, period: int = 20) -> pd.Series:
    """Simple Moving Average."""
    s = _to_series(series)
    return s.rolling(window=period, min_periods=period).mean()


def ema(series: pd.Series, period: int = 20) -> pd.Series:
    """Exponential Moving Average (TradingView / standard recursive alpha=2/(N+1))."""
    s = _to_series(series)
    return s.ewm(span=period, adjust=False, min_periods=period).mean()


def rma(series: pd.Series, period: int = 14) -> pd.Series:
    """Wilder's Moving Average (RMA, alpha=1/N), initialized with SMA when sufficient bars exist."""
    s = _to_series(series)
    arr = s.to_numpy(dtype=float)
    out = np.full_like(arr, np.nan, dtype=float)
    valid_idx = np.flatnonzero(~np.isnan(arr))
    if len(valid_idx) < period:
        return pd.Series(out, index=s.index)
    start = valid_idx[period - 1]
    window = arr[valid_idx[:period]]
    out[start] = float(np.mean(window))
    alpha = 1.0 / period
    prev = out[start]
    for i in range(start + 1, len(arr)):
        if np.isnan(arr[i]):
            out[i] = np.nan
        else:
            prev = alpha * arr[i] + (1.0 - alpha) * prev
            out[i] = prev
    return pd.Series(out, index=s.index)


def wma(series: pd.Series, period: int = 20) -> pd.Series:
    """Weighted Moving Average."""
    s = _to_series(series)
    weights = np.arange(1, period + 1, dtype=float)
    denom = weights.sum()
    return s.rolling(window=period, min_periods=period).apply(
        lambda x: float(np.dot(x, weights) / denom), raw=True
    )


def hma(series: pd.Series, period: int = 20) -> pd.Series:
    """Hull Moving Average: WMA(2*WMA(N/2) - WMA(N), sqrt(N))."""
    s = _to_series(series)
    half = max(1, int(round(period / 2)))
    sqrt_n = max(1, int(round(math.sqrt(period))))
    diff = 2.0 * wma(s, half) - wma(s, period)
    return wma(diff, sqrt_n)


def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    """True Range."""
    h, l, c = _to_series(high), _to_series(low), _to_series(close)
    prev_c = c.shift(1)
    tr1 = h - l
    tr2 = (h - prev_c).abs()
    tr3 = (l - prev_c).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder Average True Range (ATR)."""
    tr = true_range(high, low, close)
    return rma(tr, period)


def natr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """Normalized ATR in percent: 100 * ATR / close."""
    c = _to_series(close)
    return 100.0 * atr(high, low, c, period) / c.replace(0.0, np.nan)


def supertrend(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 10,
    multiplier: float = 3.0,
) -> pd.DataFrame:
    """TradingView SuperTrend (returns line, direction (+1/-1), long_stop, short_stop)."""
    h = _to_series(high).to_numpy(dtype=float)
    l = _to_series(low).to_numpy(dtype=float)
    c = _to_series(close).to_numpy(dtype=float)
    idx = high.index if isinstance(high, pd.Series) else None

    atr_vals = atr(_to_series(high), _to_series(low), _to_series(close), period).to_numpy(dtype=float)
    n = len(c)
    hl2 = 0.5 * (h + l)
    long_stop = np.full(n, np.nan, dtype=float)
    short_stop = np.full(n, np.nan, dtype=float)
    direction = np.full(n, np.nan, dtype=float)
    line = np.full(n, np.nan, dtype=float)

    prev_ls = np.nan
    prev_ss = np.nan
    prev_dir = 1

    for i in range(n):
        if np.isnan(atr_vals[i]):
            continue
        raw_ls = hl2[i] - multiplier * atr_vals[i]
        raw_ss = hl2[i] + multiplier * atr_vals[i]

        if np.isnan(prev_ls):
            ls = raw_ls
            ss = raw_ss
            d = 1 if c[i] >= hl2[i] else -1
        else:
            ls = max(raw_ls, prev_ls) if c[i - 1] > prev_ls else raw_ls
            ss = min(raw_ss, prev_ss) if c[i - 1] < prev_ss else raw_ss
            if prev_dir == -1 and c[i] > prev_ss:
                d = 1
            elif prev_dir == 1 and c[i] < prev_ls:
                d = -1
            else:
                d = prev_dir

        long_stop[i] = ls
        short_stop[i] = ss
        direction[i] = float(d)
        line[i] = ls if d == 1 else ss
        prev_ls, prev_ss, prev_dir = ls, ss, d

    return pd.DataFrame(
        {
            "supertrend": line,
            "supertrend_dir": direction,
            "supertrend_long": long_stop,
            "supertrend_short": short_stop,
        },
        index=idx,
    )


def adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.DataFrame:
    """Wilder Average Directional Index (ADX, +DI, -DI)."""
    h, l, c = _to_series(high), _to_series(low), _to_series(close)
    up_move = h - h.shift(1)
    down_move = l.shift(1) - l
    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=h.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=h.index)
    plus_dm.iloc[0] = np.nan
    minus_dm.iloc[0] = np.nan

    atr_s = atr(h, l, c, period)
    plus_di = 100.0 * rma(plus_dm, period) / atr_s.replace(0.0, np.nan)
    minus_di = 100.0 * rma(minus_dm, period) / atr_s.replace(0.0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)
    adx_s = rma(dx, period)
    return pd.DataFrame({"adx": adx_s, "plus_di": plus_di, "minus_di": minus_di}, index=h.index)


def ichimoku(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    tenkan_period: int = 9,
    kijun_period: int = 26,
    senkou_b_period: int = 52,
    displacement: int = 26,
) -> pd.DataFrame:
    """Causal Ichimoku Cloud at bar t (Senkou spans shifted +displacement so no lookahead)."""
    h, l, c = _to_series(high), _to_series(low), _to_series(close)
    tenkan = 0.5 * (h.rolling(tenkan_period).max() + l.rolling(tenkan_period).min())
    kijun = 0.5 * (h.rolling(kijun_period).max() + l.rolling(kijun_period).min())
    senkou_a_raw = 0.5 * (tenkan + kijun)
    senkou_b_raw = 0.5 * (h.rolling(senkou_b_period).max() + l.rolling(senkou_b_period).min())
    # Cloud actually sitting at bar t was projected forward from t - displacement
    senkou_a = senkou_a_raw.shift(displacement)
    senkou_b = senkou_b_raw.shift(displacement)
    # Causal lagging comparison: current close vs close displacement bars ago
    chikou_vs_past_close = c - c.shift(displacement)
    return pd.DataFrame(
        {
            "tenkan": tenkan,
            "kijun": kijun,
            "senkou_a": senkou_a,
            "senkou_b": senkou_b,
            "cloud_top": pd.concat([senkou_a, senkou_b], axis=1).max(axis=1),
            "cloud_bottom": pd.concat([senkou_a, senkou_b], axis=1).min(axis=1),
            "chikou_momentum": chikou_vs_past_close,
        },
        index=c.index,
    )


def aroon(high: pd.Series, low: pd.Series, period: int = 25) -> pd.DataFrame:
    """Aroon Up, Aroon Down, and Aroon Oscillator."""
    h, l = _to_series(high), _to_series(low)
    up = 100.0 * h.rolling(period + 1).apply(lambda x: float(np.argmax(x)) / period, raw=True)
    down = 100.0 * l.rolling(period + 1).apply(lambda x: float(np.argmin(x)) / period, raw=True)
    return pd.DataFrame({"aroon_up": up, "aroon_down": down, "aroon_osc": up - down}, index=h.index)


# ---------------------------------------------------------------------------
# 2. Momentum Oscillators
# ---------------------------------------------------------------------------

def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder Relative Strength Index (0..100)."""
    c = _to_series(close)
    delta = c.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = rma(gain, period)
    avg_loss = rma(loss, period)
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out = 100.0 - (100.0 / (1.0 + rs))
    both_zero = (avg_gain == 0.0) & (avg_loss == 0.0)
    only_loss_zero = (avg_loss == 0.0) & (avg_gain > 0.0)
    out = out.where(~only_loss_zero, 100.0)
    out = out.where(~both_zero, 50.0)
    return out


def macd(
    close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9
) -> pd.DataFrame:
    """Moving Average Convergence Divergence (line, signal, histogram)."""
    c = _to_series(close)
    macd_line = ema(c, fast) - ema(c, slow)
    signal_line = ema(macd_line, signal)
    hist = macd_line - signal_line
    return pd.DataFrame({"macd": macd_line, "macd_signal": signal_line, "macd_hist": hist}, index=c.index)


def stoch_rsi(
    close: pd.Series,
    rsi_period: int = 14,
    stoch_period: int = 14,
    k_smooth: int = 3,
    d_smooth: int = 3,
) -> pd.DataFrame:
    """TradingView Stochastic RSI (K and D in 0..100)."""
    r = rsi(close, rsi_period)
    min_r = r.rolling(stoch_period, min_periods=stoch_period).min()
    max_r = r.rolling(stoch_period, min_periods=stoch_period).max()
    denom = (max_r - min_r).replace(0.0, np.nan)
    raw = 100.0 * (r - min_r) / denom
    raw = raw.where(~((max_r - min_r) == 0.0), 50.0)
    k = sma(raw, k_smooth)
    d = sma(k, d_smooth)
    return pd.DataFrame({"stoch_rsi_k": k, "stoch_rsi_d": d}, index=r.index)


def roc(close: pd.Series, period: int = 12) -> pd.Series:
    """Rate of Change (%): 100 * (close / close[t-N] - 1)."""
    c = _to_series(close)
    return 100.0 * (c / c.shift(period) - 1.0)


def cci(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 20) -> pd.Series:
    """Commodity Channel Index."""
    h, l, c = _to_series(high), _to_series(low), _to_series(close)
    tp = (h + l + c) / 3.0
    tp_sma = sma(tp, period)
    mad = tp.rolling(period, min_periods=period).apply(
        lambda x: float(np.mean(np.abs(x - np.mean(x)))), raw=True
    )
    return (tp - tp_sma) / (0.015 * mad.replace(0.0, np.nan))


def williams_r(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """Williams %R (-100..0)."""
    h, l, c = _to_series(high), _to_series(low), _to_series(close)
    hh = h.rolling(period, min_periods=period).max()
    ll = l.rolling(period, min_periods=period).min()
    return -100.0 * (hh - c) / (hh - ll).replace(0.0, np.nan)


def mfi(
    high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series, period: int = 14
) -> pd.Series:
    """Money Flow Index (0..100)."""
    h, l, c, v = _to_series(high), _to_series(low), _to_series(close), _to_series(volume)
    tp = (h + l + c) / 3.0
    raw_mf = tp * v
    tp_diff = tp.diff()
    pos_mf = pd.Series(np.where(tp_diff > 0, raw_mf, 0.0), index=c.index)
    neg_mf = pd.Series(np.where(tp_diff < 0, raw_mf, 0.0), index=c.index)
    pos_mf.iloc[0] = np.nan
    neg_mf.iloc[0] = np.nan
    pos_sum = pos_mf.rolling(period, min_periods=period).sum()
    neg_sum = neg_mf.rolling(period, min_periods=period).sum()
    mfr = pos_sum / neg_sum.replace(0.0, np.nan)
    out = 100.0 - (100.0 / (1.0 + mfr))
    out = out.where(~(neg_sum == 0.0), 100.0)
    out = out.where(~((pos_sum == 0.0) & (neg_sum == 0.0)), 50.0)
    return out


# ---------------------------------------------------------------------------
# 3. Volatility & Channels
# ---------------------------------------------------------------------------

def bollinger_bands(
    close: pd.Series, period: int = 20, num_std: float = 2.0
) -> pd.DataFrame:
    """Bollinger Bands (population std ddof=0 per TradingView default)."""
    c = _to_series(close)
    mid = sma(c, period)
    std = c.rolling(period, min_periods=period).std(ddof=0)
    upper = mid + num_std * std
    lower = mid - num_std * std
    width = (upper - lower) / mid.replace(0.0, np.nan)
    pct_b = (c - lower) / (upper - lower).replace(0.0, np.nan)
    return pd.DataFrame(
        {"bb_upper": upper, "bb_mid": mid, "bb_lower": lower, "bb_width": width, "bb_pct_b": pct_b},
        index=c.index,
    )


def keltner_channels(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 20,
    atr_period: int = 10,
    multiplier: float = 1.5,
) -> pd.DataFrame:
    """Keltner Channels (EMA center + ATR bands)."""
    c = _to_series(close)
    mid = ema(c, period)
    atr_s = atr(high, low, c, atr_period)
    upper = mid + multiplier * atr_s
    lower = mid - multiplier * atr_s
    return pd.DataFrame({"kc_upper": upper, "kc_mid": mid, "kc_lower": lower}, index=c.index)


def donchian_channels(
    high: pd.Series, low: pd.Series, period: int = 20, include_current: bool = True
) -> pd.DataFrame:
    """Donchian Channels. Set include_current=False for strict prior-N-bar breakout levels."""
    h, l = _to_series(high), _to_series(low)
    if include_current:
        upper = h.rolling(period, min_periods=period).max()
        lower = l.rolling(period, min_periods=period).min()
    else:
        upper = h.shift(1).rolling(period, min_periods=period).max()
        lower = l.shift(1).rolling(period, min_periods=period).min()
    mid = 0.5 * (upper + lower)
    return pd.DataFrame({"dc_upper": upper, "dc_mid": mid, "dc_lower": lower}, index=h.index)


def ttm_squeeze(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    bb_period: int = 20,
    bb_std: float = 2.0,
    kc_period: int = 20,
    kc_mult: float = 1.5,
) -> pd.DataFrame:
    """TradingView Squeeze Momentum (LazyBear-style BB inside KC + linear-reg momentum)."""
    h, l, c = _to_series(high), _to_series(low), _to_series(close)
    bb = bollinger_bands(c, bb_period, bb_std)
    kc = keltner_channels(h, l, c, kc_period, kc_period, kc_mult)
    squeeze_on = (bb["bb_lower"] > kc["kc_lower"]) & (bb["bb_upper"] < kc["kc_upper"])
    squeeze_off = (bb["bb_lower"] < kc["kc_lower"]) & (bb["bb_upper"] > kc["kc_upper"])

    highest_h = h.rolling(kc_period, min_periods=kc_period).max()
    lowest_l = l.rolling(kc_period, min_periods=kc_period).min()
    avg_hl = 0.5 * (highest_h + lowest_l)
    delta = c - 0.5 * (avg_hl + sma(c, kc_period))

    # Rolling linear regression endpoint over kc_period bars
    x = np.arange(kc_period, dtype=float)
    x_mean = x.mean()
    denom = float(np.sum((x - x_mean) ** 2))

    def _linreg_last(y: np.ndarray) -> float:
        y_mean = float(np.mean(y))
        slope_v = float(np.sum((x - x_mean) * (y - y_mean)) / denom)
        return y_mean + slope_v * (kc_period - 1 - x_mean)

    momentum = delta.rolling(kc_period, min_periods=kc_period).apply(_linreg_last, raw=True)
    return pd.DataFrame(
        {
            "squeeze_on": squeeze_on.astype(bool),
            "squeeze_off": squeeze_off.astype(bool),
            "squeeze_mom": momentum,
        },
        index=c.index,
    )


def chandelier_exit(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 22,
    multiplier: float = 3.0,
) -> pd.DataFrame:
    """TradingView Chandelier Exit (everget reference port)."""
    h = _to_series(high).to_numpy(dtype=float)
    l = _to_series(low).to_numpy(dtype=float)
    c = _to_series(close).to_numpy(dtype=float)
    idx = close.index if isinstance(close, pd.Series) else None

    atr_vals = (multiplier * atr(_to_series(high), _to_series(low), _to_series(close), period)).to_numpy(dtype=float)
    hh = _to_series(close).rolling(period, min_periods=period).max().to_numpy(dtype=float)
    ll = _to_series(close).rolling(period, min_periods=period).min().to_numpy(dtype=float)

    n = len(c)
    long_stop = np.full(n, np.nan, dtype=float)
    short_stop = np.full(n, np.nan, dtype=float)
    direction = np.full(n, np.nan, dtype=float)

    prev_ls = np.nan
    prev_ss = np.nan
    prev_dir = 1
    for i in range(n):
        if np.isnan(atr_vals[i]) or np.isnan(hh[i]):
            continue
        raw_ls = hh[i] - atr_vals[i]
        raw_ss = ll[i] + atr_vals[i]
        if np.isnan(prev_ls):
            ls, ss, d = raw_ls, raw_ss, 1
        else:
            ls = max(raw_ls, prev_ls) if c[i - 1] > prev_ls else raw_ls
            ss = min(raw_ss, prev_ss) if c[i - 1] < prev_ss else raw_ss
            if c[i] > prev_ss:
                d = 1
            elif c[i] < prev_ls:
                d = -1
            else:
                d = prev_dir
        long_stop[i], short_stop[i], direction[i] = ls, ss, float(d)
        prev_ls, prev_ss, prev_dir = ls, ss, d

    return pd.DataFrame(
        {"ce_long_stop": long_stop, "ce_short_stop": short_stop, "ce_dir": direction},
        index=idx,
    )


# ---------------------------------------------------------------------------
# 4. Volume & Perpetual Flow
# ---------------------------------------------------------------------------

def obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    """On-Balance Volume."""
    c, v = _to_series(close), _to_series(volume)
    sign = np.sign(c.diff().fillna(0.0))
    return (sign * v).cumsum()


def rolling_vwap(
    high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series, period: int = 20
) -> pd.Series:
    """Rolling Volume-Weighted Average Price."""
    tp = (_to_series(high) + _to_series(low) + _to_series(close)) / 3.0
    v = _to_series(volume)
    pv = (tp * v).rolling(period, min_periods=period).sum()
    vs = v.rolling(period, min_periods=period).sum().replace(0.0, np.nan)
    return pv / vs


def volume_ratio(volume: pd.Series, period: int = 20) -> pd.Series:
    """Current volume divided by prior-N-bar average volume (strictly excludes current bar in denominator)."""
    v = _to_series(volume)
    avg_prev = v.shift(1).rolling(period, min_periods=period).mean().replace(0.0, np.nan)
    return v / avg_prev


def cmf(
    high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series, period: int = 20
) -> pd.Series:
    """Chaikin Money Flow (-1..1)."""
    h, l, c, v = _to_series(high), _to_series(low), _to_series(close), _to_series(volume)
    hl = (h - l).replace(0.0, np.nan)
    mfm = ((c - l) - (h - c)) / hl
    mfv = mfm.fillna(0.0) * v
    return mfv.rolling(period, min_periods=period).sum() / v.rolling(period, min_periods=period).sum().replace(0.0, np.nan)


def taker_buy_ratio(taker_buy_volume: pd.Series, total_volume: pd.Series) -> pd.Series:
    """Taker buy share in [0, 1]."""
    tb = _to_series(taker_buy_volume)
    tv = _to_series(total_volume).replace(0.0, np.nan)
    return tb / tv


# ---------------------------------------------------------------------------
# 5. Market Structure & Risk Primitives
# ---------------------------------------------------------------------------

def swing_high_low(
    high: pd.Series, low: pd.Series, left: int = 5, right: int = 5
) -> pd.DataFrame:
    """Causal confirmed swing highs/lows.

    A pivot at ``t - right`` is only confirmed at bar ``t`` (never before),
    guaranteeing zero lookahead bias.
    """
    h = _to_series(high).to_numpy(dtype=float)
    l = _to_series(low).to_numpy(dtype=float)
    idx = high.index if isinstance(high, pd.Series) else None
    n = len(h)
    last_sh = np.full(n, np.nan, dtype=float)
    last_sl = np.full(n, np.nan, dtype=float)
    cur_sh = np.nan
    cur_sl = np.nan
    for t in range(left + right, n):
        p = t - right
        win_h = h[p - left : t + 1]
        win_l = l[p - left : t + 1]
        if h[p] == np.max(win_h):
            cur_sh = h[p]
        if l[p] == np.min(win_l):
            cur_sl = l[p]
        last_sh[t] = cur_sh
        last_sl[t] = cur_sl
    return pd.DataFrame({"last_swing_high": last_sh, "last_swing_low": last_sl}, index=idx)


def breakout_signal(
    high: pd.Series, low: pd.Series, close: pd.Series, period: int = 20
) -> pd.DataFrame:
    """Prior-N-bar breakout and failed-breakout (liquidity sweep) signals."""
    h, l, c = _to_series(high), _to_series(low), _to_series(close)
    dc = donchian_channels(h, l, period=period, include_current=False)
    prior_h = dc["dc_upper"]
    prior_l = dc["dc_lower"]
    breakout_up = c > prior_h
    breakout_down = c < prior_l
    # Liquidity sweep / false breakout: pierced level intrabar and closed back inside
    sweep_low_reclaim = (l < prior_l) & (c > prior_l) & (c <= prior_h)
    sweep_high_reject = (h > prior_h) & (c < prior_h) & (c >= prior_l)
    return pd.DataFrame(
        {
            "prior_high": prior_h,
            "prior_low": prior_l,
            "breakout_up": breakout_up,
            "breakout_down": breakout_down,
            "sweep_low_reclaim": sweep_low_reclaim,
            "sweep_high_reject": sweep_high_reject,
        },
        index=c.index,
    )


def volatility_regime(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    atr_period: int = 14,
    lookback: int = 100,
) -> pd.DataFrame:
    """Rolling NATR percentile rank (0..1) and regime label ('low'/'normal'/'high')."""
    natr_s = natr(high, low, close, period=atr_period)
    pct_rank = natr_s.rolling(lookback, min_periods=lookback).apply(
        lambda x: float(np.mean(x <= x[-1])), raw=True
    )
    regime = pd.Series("normal", index=natr_s.index, dtype=object)
    regime = regime.where(~(pct_rank < 0.25), "low")
    regime = regime.where(~(pct_rank > 0.75), "high")
    regime = regime.where(pct_rank.notna(), None)
    return pd.DataFrame({"natr": natr_s, "vol_pct_rank": pct_rank, "vol_regime": regime}, index=natr_s.index)


def atr_trailing_stop(
    close: pd.Series, atr_series: pd.Series, direction: int = 1, multiplier: float = 2.5
) -> pd.Series:
    """Unidirectional ratcheting ATR stop (direction=1 long, -1 short) for a single trend leg."""
    c = _to_series(close).to_numpy(dtype=float)
    a = _to_series(atr_series).to_numpy(dtype=float)
    out = np.full(len(c), np.nan, dtype=float)
    prev = np.nan
    for i in range(len(c)):
        if np.isnan(a[i]) or np.isnan(c[i]):
            continue
        raw = c[i] - multiplier * a[i] if direction >= 0 else c[i] + multiplier * a[i]
        if np.isnan(prev):
            prev = raw
        elif direction >= 0:
            prev = max(prev, raw)
        else:
            prev = min(prev, raw)
        out[i] = prev
    return pd.Series(out, index=close.index if isinstance(close, pd.Series) else None)


# ---------------------------------------------------------------------------
# 6. Signal Comparison Primitives
# ---------------------------------------------------------------------------

def cross_above(left: pd.Series, right: Union[pd.Series, float]) -> pd.Series:
    """True on bars where left[t-1] <= right[t-1] and left[t] > right[t]."""
    l = _to_series(left)
    r = _to_series(right, l.index) if not isinstance(right, (int, float)) else pd.Series(float(right), index=l.index)
    return (l.shift(1) <= r.shift(1)) & (l > r)


def cross_below(left: pd.Series, right: Union[pd.Series, float]) -> pd.Series:
    """True on bars where left[t-1] >= right[t-1] and left[t] < right[t]."""
    l = _to_series(left)
    r = _to_series(right, l.index) if not isinstance(right, (int, float)) else pd.Series(float(right), index=l.index)
    return (l.shift(1) >= r.shift(1)) & (l < r)


def is_rising(series: pd.Series, bars: int = 1) -> pd.Series:
    """True when series[t] > series[t - bars]."""
    s = _to_series(series)
    return s > s.shift(bars)


def is_falling(series: pd.Series, bars: int = 1) -> pd.Series:
    """True when series[t] < series[t - bars]."""
    s = _to_series(series)
    return s < s.shift(bars)


def slope(series: pd.Series, period: int = 1) -> pd.Series:
    """Rate of change per bar over `period` bars: (s[t] - s[t-period]) / period."""
    s = _to_series(series)
    return (s - s.shift(period)) / float(period)


# ---------------------------------------------------------------------------
# Unified Feature Bundle Helper
# ---------------------------------------------------------------------------

def compute_all_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute a comprehensive feature matrix from OHLCV(+taker_buy_volume) DataFrame."""
    h, l, c = df["high"], df["low"], df["close"]
    v = df["volume"] if "volume" in df.columns else pd.Series(0.0, index=df.index)

    parts: list[Union[pd.DataFrame, pd.Series]] = [
        sma(c, 20).rename("sma_20"),
        sma(c, 50).rename("sma_50"),
        sma(c, 200).rename("sma_200"),
        ema(c, 12).rename("ema_12"),
        ema(c, 20).rename("ema_20"),
        ema(c, 50).rename("ema_50"),
        ema(c, 60).rename("ema_60"),
        wma(c, 20).rename("wma_20"),
        hma(c, 20).rename("hma_20"),
        supertrend(h, l, c, 10, 3.0),
        adx(h, l, c, 14),
        ichimoku(h, l, c),
        aroon(h, l, 25),
        rsi(c, 14).rename("rsi_14"),
        macd(c),
        stoch_rsi(c),
        roc(c, 12).rename("roc_12"),
        cci(h, l, c, 20).rename("cci_20"),
        williams_r(h, l, c, 14).rename("williams_r_14"),
        mfi(h, l, c, v, 14).rename("mfi_14"),
        true_range(h, l, c).rename("tr"),
        atr(h, l, c, 14).rename("atr_14"),
        bollinger_bands(c, 20, 2.0),
        keltner_channels(h, l, c, 20, 10, 1.5),
        donchian_channels(h, l, 20, include_current=False),
        ttm_squeeze(h, l, c),
        chandelier_exit(h, l, c, 22, 3.0),
        obv(c, v).rename("obv"),
        rolling_vwap(h, l, c, v, 20).rename("vwap_20"),
        volume_ratio(v, 20).rename("volume_ratio_20"),
        cmf(h, l, c, v, 20).rename("cmf_20"),
        swing_high_low(h, l, 5, 5),
        breakout_signal(h, l, c, 20),
        volatility_regime(h, l, c, 14, 100),
    ]
    if "taker_buy_volume" in df.columns:
        parts.append(taker_buy_ratio(df["taker_buy_volume"], v).rename("taker_buy_ratio"))

    return pd.concat(parts, axis=1)


def latest_snapshot(df: pd.DataFrame) -> dict[str, Any]:
    """Return latest closed-bar indicator values and signal flags as a JSON-safe dict."""
    feats = compute_all_features(df)
    last = feats.iloc[-1]
    prev = feats.iloc[-2] if len(feats) >= 2 else last
    close_now = float(df["close"].iloc[-1])
    return {
        "close": close_now,
        "ema_20": float(last["ema_20"]),
        "ema_60": float(last["ema_60"]),
        "ema_20_60_cross_up": bool(prev["ema_20"] <= prev["ema_60"] and last["ema_20"] > last["ema_60"]),
        "ema_20_60_cross_down": bool(prev["ema_20"] >= prev["ema_60"] and last["ema_20"] < last["ema_60"]),
        "supertrend_dir": int(last["supertrend_dir"]) if pd.notna(last["supertrend_dir"]) else 0,
        "adx_14": float(last["adx"]) if pd.notna(last["adx"]) else None,
        "rsi_14": float(last["rsi_14"]) if pd.notna(last["rsi_14"]) else None,
        "macd_hist": float(last["macd_hist"]) if pd.notna(last["macd_hist"]) else None,
        "natr_14": float(last["natr"]) if pd.notna(last["natr"]) else None,
        "vol_regime": last["vol_regime"],
        "squeeze_on": bool(last["squeeze_on"]),
    }
