"""V3 币安信号 + 芝麻开门（Gate）真实成交五年验证。

在 btc-agent 目录运行：uv run --with pandas --with numpy python3 strategies/validate_v3_gate.py
原始数据放 data/raw/gate/（k1h 月度 K 线、fund 资金费存档、api 补数、contracts 规格），
曲线写入 ../output/v3_gate_curve_100u.csv（本地生成，不入库）。
"""
import sys, glob, gzip, json, csv
from pathlib import Path
import numpy as np, pandas as pd
AGENT = Path(__file__).resolve().parents[1]
G, out_csv = AGENT / "data/raw/gate", AGENT.parent / "output/v3_gate_curve_100u.csv"
sys.path.insert(0, str(AGENT))
import strategies.validate_v3_bitget as vb
from engine.portfolio_sim import run_portfolio_sim_ext
from engine.market_data import COSTS, extract_metrics, execution_frames
H = 3_600_000
ref = vb.load_v3_inputs(vb.SYMBOLS, vb.DATA_DIR)
axis = ref.axis; index = pd.to_datetime(axis, unit="ms", utc=True); win = axis >= vb.EVAL_START_MS
frames, native, audit = {}, {}, {}
for s in vb.SYMBOLS:
    c = s.replace("USDT", "_USDT"); b = s.replace("USDT", "")
    rows = []
    for f in sorted(glob.glob(f"{G}/k1h/{c}-*.csv.gz")):
        rows += [r for r in csv.reader(gzip.open(f, "rt")) if r]
    k = pd.DataFrame(rows, columns="t v close high low open".split()).astype(float)
    api = pd.DataFrame(json.load(open(f"{G}/api/k_{b}.json")))
    api = api.rename(columns={"o": "open", "h": "high", "l": "low", "c": "close"})[["t", "v", "close", "high", "low", "open"]].astype(float)
    k = pd.concat([k, api]).drop_duplicates("t", keep="last")
    k.index = pd.to_datetime((k.pop("t") * 1000).astype("int64"), unit="ms", utc=True)
    k = k.rename(columns={"v": "volume"}).reindex(index)
    k["quote_vol"] = k.volume
    k["open_observed"] = k.open.gt(0)
    k["ts"], k["close_ts"] = axis, axis + H
    frames[s] = k
    fr = {}
    for f in sorted(glob.glob(f"{G}/fund/{c}-*.csv.gz")):
        for r in csv.reader(gzip.open(f, "rt")):
            if r: fr[round(int(r[0]) / 3600) * H] = float(r[1])
    for r in json.load(open(f"{G}/api/f_{b}.json")): fr[round(int(r["t"]) / 3600) * H] = float(r["r"])
    native[s] = {t: v for t, v in sorted(fr.items()) if vb.EVAL_START_MS <= t <= axis[-1]}
    bn = ref.frames[s].close.where(ref.frames[s].open_observed)
    spread = 10_000 * (k.close[win] / bn[win] - 1)
    audit[s] = dict(missing_h=int((~k.open_observed[win]).sum()), med_abs_spread_bps=float(spread.abs().median()),
                    p99_abs_spread_bps=float(spread.abs().quantile(.99)), fund_events=len(native[s]),
                    off_grid=sum(t % H != 0 for t in native[s]))
for s, a in audit.items(): print(s, a)
gate = vb.bitget_inputs(axis, frames, ref.basis, native, flow=ref.frames)
funding = {s: {t: r for t, r in ref.funding[s].items() if t < min(native[s])} | native[s] for s in vb.SYMBOLS}
FEES = {**COSTS,
        "gate_rebate70": (0.000425,) * 3,  # 吃单万分之 7.5 × 30% + 万分之 2 滑点
        "gate_full": (0.00095,) * 3}       # 吃单万分之 7.5 + 万分之 2 滑点
def run(fee, delay=0, daily=False):
    sig, w = vb.prepare_v3_entry(ref, delay, vb.LOCKED_PREMIUM_BPS)
    r = run_portfolio_sim_ext(axis, gate.execution, funding, sig, FEES[fee], symbols=list(ref.frames),
                              size_mult_map=w, return_daily_eq=daily, return_trades=True, **vb.sizing_config(1.25))
    m = extract_metrics(r)
    print(f"{fee:14s} delay{delay}h: ret {m['total_return_pct']:+.2f}% recent2y {m['oos_25_26_pct']:+.2f}% mdd {m['mdd_pct']:.2f}% "
          f"sharpe {m['sharpe']:.2f} trades {m['total_trades']} win {m['win_rate_pct']:.1f}% yearly {m['annual_pct']}")
    return r
r = run("gate_rebate70", daily=True)
run("rebate_taker"); run("gate_full"); run("gate_rebate70", delay=1)
out_csv.parent.mkdir(exist_ok=True)
with open(out_csv, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["date", "balance_usdt"])
    for d, v in r["daily_eq_series"].items(): w.writerow([d, round(100 * v, 4)])
print("fees_pct_init", r.get("fees_pct_init"), "funding_pct_init", r.get("funding_pct_init"))
