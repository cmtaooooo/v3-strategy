# V3 Strategy

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.12%2B-blue)

面向 USDT 本位永续合约的 4 小时多空趋势策略。信号取自币安合约行情，下单在 Gate 执行。回测与实盘共用同一套信号和仓位代码。

## 特性

- **信号**：主动买入占比（3 根均值，> 0.54 做多、< 0.46 做空），以 EMA20 方向过滤
- **出场**：止盈 4 倍 ATR，止损 2 倍 ATR，最长持仓 120 小时
- **仓位**：风险平价分配，单笔风险 2.25%，最多 6 个仓位，多空仓数差不超过 4
- **风控**：账户回撤达 40% 时停止开新仓，已有仓位照常管理
- **品种**：BTC、ETH、SOL、BNB、XRP、DOGE、ADA、AVAX、LINK、DOT、LTC、NEAR
- **执行**：收盘前预取行情，收盘后并发市价下单，按实际成交均价挂止盈止损，逐段记录延迟

## 回测表现

2021-12 至 2026-11，币安信号、Gate 成交，K 线收盘后延迟市价成交，单边成本 0.0425%，计入资金费：

| 下单延迟 | 收益 | 最大回撤 |
| --- | --- | --- |
| 10 秒 | +3434% | 34.2% |
| 20 秒 | +3107% | 32.9% |
| 30 秒 | +2717% | 32.7% |

> 历史回测不代表未来收益。

## 目录结构

```
btc-agent/
├── strategies/
│   ├── v3_baseline.py        # 策略参数与信号
│   ├── v3_baseline.json      # 基准快照（复算校验）
│   └── validate_v3_gate.py   # Gate 成交回放
├── engine/
│   ├── market_data.py        # 行情装载与信号构造
│   ├── portfolio_sim.py      # 组合回测
│   └── sizing.py             # 仓位分配（回测与实盘共用）
├── live/
│   ├── runner.py             # 实盘调度入口
│   ├── decision.py           # 开仓决策
│   ├── execution.py          # 下单、保护单与对账
│   ├── gate_exchange.py      # Gate 接口
│   ├── binance_feed.py       # 币安行情
│   ├── deploy/               # systemd 配置与依赖
│   └── tests/
├── data_fetch/               # 历史行情下载
└── playbook/btc-trend-baseline/src/indicators.py
docs/
└── SELF_HOSTED_LIVE.md       # 部署清单
```

## 快速开始

需要 Python 3.12+ 和 [uv](https://github.com/astral-sh/uv)。以下命令在 `btc-agent/` 目录执行。

下载历史行情（写入 `btc-agent/data/`）：

```bash
uv run python3 data_fetch/fetch_multi12.py
```

```bash
uv run python3 data_fetch/fetch_blind12.py
```

```bash
uv run python3 data_fetch/fetch_external_data.py
```

运行回测并与基准快照校验：

```bash
uv run --with pandas --with numpy python3 strategies/v3_baseline.py
```

运行测试：

```bash
uv run --with-requirements live/deploy/requirements.txt python -m unittest discover -s live/tests
```

## 部署

见 [部署清单](docs/SELF_HOSTED_LIVE.md) 与 [实盘程序说明](btc-agent/live/deploy/README.md)。默认以只算不下单模式运行，切换到实盘需显式配置。

## 配置

凭据只从环境变量读取：

| 变量 | 说明 |
| --- | --- |
| `GATE_API_KEY` | Gate API Key |
| `GATE_API_SECRET` | Gate API Secret |
| `BARK_URL` | 告警推送地址（可选） |
| `V3_BREAKER_DRAWDOWN` | 熔断回撤阈值，默认 0.40 |

## 免责声明

本项目仅供研究与学习。合约交易风险极高，可能损失全部本金。使用者自行承担一切交易后果。

## 许可证

[MIT](LICENSE)
