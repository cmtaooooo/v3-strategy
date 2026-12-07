import unittest

from live.latency_report import summarize


class LatencyTests(unittest.TestCase):
    def test_quantiles_and_no_fictional_dry_or_recovered_fill_timings(self):
        row = {'event': 'round', 'round_ms': 1000, 'timing': {'binance_closed_ms': 1300, 'decision_ms': 1400,
               'orders': {
                   'ETH': {'side': 1, 'submitted_ms': 1410, 'first_fill_ms': 1510, 'protected_ms': 1810,
                           'price_difference_per_10000': 2},
                   'BTC': {'side': -1, 'submitted_ms': 1490, 'first_fill_ms': 1790, 'protected_ms': 2090,
                           'price_difference_per_10000': -4},
                   'XRP': {'side': 1, 'first_fill_ms': 1510, 'price_difference_per_10000': 90},
               }}}
        dry = {'event': 'round', 'round_ms': 0, 'timing': {'inputs_ready_ms': 1001, 'decision_ms': 1011, 'orders': {}}}
        report = summarize([row, dry, {'event': 'round', 'round_ms': 0}])
        stages = report['阶段耗时（毫秒）']
        self.assertEqual(stages['决策到提交'], {'笔数': 2, '中位数': 50, '九成分位': 82})
        self.assertEqual(stages['提交到首笔成交'], {'笔数': 2, '中位数': 200, '九成分位': 280})
        self.assertEqual(stages['输入就绪到决策']['中位数'], 10)
        self.assertEqual(stages['整点到收到币安收盘行']['笔数'], 1)
        prices = report['成交偏差（万分比，正值不利）']
        self.assertEqual(prices['多']['中位数'], 2)
        self.assertEqual(prices['空']['中位数'], -4)
