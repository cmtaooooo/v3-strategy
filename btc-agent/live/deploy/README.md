# V3 自建程序的只算不下单部署

## 先在候选服务器只读实测

核对时钟同步及本人和机房能否合规使用交易所。下面都不需要凭据。币安返回地区限制时不继续部署，不绕过。

```sh
timedatectl status
curl --fail-with-body -sS --max-time 12 'https://fapi.binance.com/fapi/v1/time'
curl --fail-with-body -sS --max-time 12 'https://fapi.binance.com/fapi/v1/klines?symbol=BTCUSDT&interval=1h&limit=2'
curl --fail-with-body -sS --max-time 12 'https://fapi.binance.com/fapi/v1/premiumIndexKlines?symbol=BTCUSDT&interval=1h&limit=2'
curl --fail-with-body -sS --max-time 12 -H 'X-Gate-Size-Decimal: 1' \
  'https://api.gateio.ws/api/v4/futures/usdt/contracts/BTC_USDT'
```

## 安装和启动 dry

把仓库放到 `/opt/v3`，保留 `btc-agent` 的目录结构（包括 `engine`、`strategies`、`data_fetch` 和基线指标所在的 `playbook`）。线上 dry 不需要拷历史数据库。下面假定服务器已有 `uv` 和 `systemd`，部署样例用 Python 3.12。

```sh
sudo useradd --system --no-create-home --shell /usr/sbin/nologin v3
cd /opt/v3/btc-agent
uv venv --python 3.12 .venv
uv pip sync --python .venv/bin/python live/deploy/requirements.txt
sudo install -m 0644 live/deploy/{v3-round.service,v3-round.timer} /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now v3-round.timer
systemctl list-timers v3-round.timer
sudo journalctl -u v3-round.service -n 20 --no-pager
```

默认 dry 不加载 Gate 密钥，以 100 USDT 模拟权益和空仓计算，绝不构造交易写入端。显式传 `--gate-read-only` 才会用环境变量读取真实账户和持仓，仍不能下单。dry 和 live 各有自己的数据库和逐轮日志，默认位于 `/var/lib/v3`。用 `--state`、`--log` 可以改路径，同一个实例的定时服务和退出监听必须共用工作目录、状态和日志。只用 dry 时不要安装或启动 `v3-exit-watch.service`。

世界标准时间每四小时整点前 60 秒预取行情和 Gate 状态。整点后只补最后一小时和本轮参考开盘价，20 秒未齐告警并跳过开仓。按开仓整点满 120 小时先平，再开新仓；非信号小时仍在 `:00:30` 对账。第 60 秒起不再提交。漏轮在下次成功启动时发现。

```sh
cd /opt/v3/btc-agent
sudo -u v3 .venv/bin/python -m live.replay_check --log /var/lib/v3/dry.jsonl --days 7
sudo -u v3 .venv/bin/python -m live.latency_report --log /var/lib/v3/dry.jsonl
```

复放按日志账户状态和独立行情复算决策，缺轮、失败或不一致返回非零，停开轮另计。耗时报告给中位数和九成分位，实盘读 `live.jsonl`。离线只记录本机计算，不伪造成交。

## 本机离线 dry 和验收

下面从 `btc-agent` 执行，`data` 可临时链接到已有行情库。无需注入任何凭据；测试后删除临时链接。

```sh
uv run --with-requirements live/deploy/requirements.txt python -m live.runner \
  --mode dry --data-dir data --round 2025-01-02T16:00:00Z --workdir /tmp/v3-dry
uv run --with-requirements live/deploy/requirements.txt python -m unittest discover -s live/tests -v
```

## 将来切实盘前的边界

获批后才把 `v3-round.service` 切为 `live`，并启用 `v3-exit-watch.service` 撤掉平仓后的另一侧。使用独占的经典合约单向账户。预备阶段给 12 币设全仓 5 倍上限，未预备不下单。只取一次 Gate 行情快照，多单并发并按订单编号查重，确认后依实际均价挂保护。两单未挂妥前的间隔计入报告。

`GATE_API_KEY`、`GATE_API_SECRET` 只从进程环境读取。`BARK_URL` 整串视为密钥，只从进程环境读取，未设置时日志记录 `bark_disabled`。不要把这些值写入服务文件、源码、命令参数或日志。若通过 `systemd` 管理环境，程序尚未交易时只需配置无密钥 dry，后续由运维向服务环境按上述变量名注入。

默认回撤阈值为 0.40，可用 `V3_BREAKER_DRAWDOWN` 或 `--breaker-threshold` 调整。创建工作目录中的 `STOP_NEW_ENTRIES` 会停止新仓，仍保留止盈、止损和超时管理。熔断同样创建该文件。确认需要恢复后，在相同工作目录和实际账户环境里运行 `python -m live.runner --reset-breaker`，程序读取当前 Gate 权益重设峰值并移除停止文件。dry 不会替 live 创建停止文件。
