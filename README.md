# V3 多空策略（现行实盘版）

12 个主流币永续合约的 4 小时多空策略：币安出信号，Gate（芝麻开门）成交，单笔风险 2.25%，回撤 40% 熔断停开新仓。

## 目录

| 路径 | 内容 |
| --- | --- |
| `btc-agent/strategies/v3_baseline.py` | V3 信号与参数（主动买入占比、均线方向、波动过滤、止盈止损、超时） |
| `btc-agent/strategies/v3_baseline.json` | 锁定快照，复算须与之误差为 0 |
| `btc-agent/strategies/validate_v3_gate.py` | 币安信号＋Gate 成交五年回放 |
| `btc-agent/engine/` | 回测引擎：行情装载、组合模拟、唯一仓位规则 `sizing.py`（回测与实盘共用） |
| `btc-agent/live/` | 实盘程序：取数、决策、Gate 下单与保护、对账、熔断、延迟日志；`deploy/` 为 systemd 样例 |
| `btc-agent/data_fetch/` | 从币安公开接口拉取历史行情到 `btc-agent/data/`（不入库） |
| `btc-agent/playbook/btc-trend-baseline/src/indicators.py` | 指标函数 |
| `docs/SELF_HOSTED_LIVE.md` | 服务器部署清单 |

## 运行

在 `btc-agent/` 下：

```bash
uv run --with-requirements live/deploy/requirements.txt python -m unittest discover -s live/tests
```

```bash
uv run python3 data_fetch/fetch_multi12.py
```

```bash
uv run --with pandas --with numpy python3 strategies/v3_baseline.py
```

## 凭据

Gate 密钥与告警地址只从环境变量读取（`GATE_API_KEY`、`GATE_API_SECRET`、`BARK_URL`），不写进代码或配置。

## 收益口径

旧回测（币安小时线开盘成交）五年 +5052%／回撤 32.6%，只作历史对照。按 Gate 成交、收盘后 20 秒市价回放约 +3100%／回撤 33%（10 秒约 +3430%，30 秒约 +2720%）。回测不代表未来收益。

## 许可证

[MIT](LICENSE)
