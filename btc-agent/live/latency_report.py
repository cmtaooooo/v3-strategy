"""Summarize UTC-millisecond stages in the runner's JSONL journal."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import median, quantiles

from live.journal import read_log


def summarize(rows):
    stages, differences = defaultdict(list), defaultdict(list)

    def duration(name, start, end):
        if start is not None and end is not None:
            stages[name].append(end - start)

    for row in rows:
        if row['event'] != 'round' or 'timing' not in row:
            continue
        timing = row['timing']
        boundary, closed = row['round_ms'], timing.get('binance_closed_ms')
        ready, decision = timing.get('inputs_ready_ms'), timing.get('decision_ms')
        duration('整点到收到币安收盘行', boundary, closed)
        duration('收到收盘行到决策', closed, decision)
        duration('输入就绪到决策', ready, decision)
        for order in timing['orders'].values():
            submitted, filled, protected = (order.get(key) for key in ('submitted_ms', 'first_fill_ms', 'protected_ms'))
            duration('决策到提交', decision, submitted)
            if submitted is not None:
                duration('提交到首笔成交', submitted, filled)
                duration('整点到首笔成交', boundary, filled)
                duration('首笔成交到保护挂好', filled, protected)
                if 'price_difference_per_10000' in order:
                    side = '多' if order['side'] > 0 else '空'
                    differences[side].append(order['price_difference_per_10000'])

    def stats(group):
        return {name: {'笔数': len(values), '中位数': round(median(values), 3),
                       '九成分位': round(quantiles(values, n=10, method='inclusive')[-1] if len(values) > 1
                                        else values[0], 3)} for name, values in group.items()}

    return {'阶段耗时（毫秒）': stats(stages), '成交偏差（万分比，正值不利）': stats(differences)}


def main():
    parser = argparse.ArgumentParser(description='从实盘逐轮日志汇总成交耗时与偏差')
    parser.add_argument('--log', required=True, type=Path)
    path = parser.parse_args().log
    if not path.is_file():
        parser.error(f'日志不存在：{path}')
    print(json.dumps(summarize(read_log(path)), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
