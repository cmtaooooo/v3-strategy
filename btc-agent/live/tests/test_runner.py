import json
import unittest
from decimal import Decimal as D
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace

from engine.market_data import HOUR

from live.binance_feed import Snapshot, grid, market_frame
from live.decision import LOOKBACK, TF
from live.execution import HOLD_MS
from live.gate_exchange import Account, Contract, Position, Trigger
from live.journal import Bark, Events, read_log
from live.replay_check import compare_rounds
from live.runner import cleanup_exits, reset_breaker, run_round, scheduled_round
from live.state import Ledger, Trade

ROUND = 1735689600000
NOW = ROUND + 30_000
SYMBOL = 'ETHUSDT'


class FixtureFeed:
    def __init__(self):
        self.calls = []
        self.boundary = Event()
        axis = grid(ROUND - LOOKBACK, ROUND)
        rows = [(t, p, p+.3, p-.3, p+.2, 100, 12_000, 64, 7600)
                for t, p in zip(axis, [100 + i/200 for i in range(len(axis))])]
        self.frame = market_frame(rows, axis)

    def snapshot(self, stamp):
        self.calls.append(('snapshot', stamp))
        return Snapshot({SYMBOL: self.frame}, {SYMBOL: 0.0}, {SYMBOL: 121.6}, {})

    def prefetch(self, stamp):
        return stamp

    def complete(self, stamp, prefetched, *, clock, sleep):
        assert stamp == prefetched
        if clock() < stamp:
            assert self.boundary.wait(3)
        return self.snapshot(stamp), clock()

    def atr_at(self, symbol, stamp):
        self.calls.append(('atr', symbol, stamp))
        return 4.2


class Reader:
    def __init__(self):
        self.equity = D(100)
        self.held = {}
        self.protection = []

    def account(self):
        return Account(self.equity, self.equity - D('0.05'), '42')

    def positions(self):
        return dict(self.held)

    def triggers(self):
        return list(self.protection)

    def recover_open(self, position):
        return (ROUND - TF, position.open_ms, 'from_gate')

    def closing_fill(self, symbol, since):
        return {'price': '114', 'fee': '0.03', 'size': '12'}

    def contract_specs(self):
        return {SYMBOL: Contract(D('.01'), D('0.1'), D('.01'), True)}

    def latest_prices(self):
        return {SYMBOL: D('121.55')}

    def fills(self, order_id):
        return [{'size': '12', 'price': '121.48', 'create_time': self.held[SYMBOL].open_ms/1000, 'fee': '0.07'}]


class Writer:
    def __init__(self, reader):
        self.reader, self.calls = reader, []
        self.rest = SimpleNamespace(clock=lambda: NOW / 1000)
        self.stop_file = None

    def prepare_leverage(self):
        self.calls.append(('leverage',))

    def open_market(self, symbol, side, size, round_ms, deadline_ms, on_submit):
        submitted = int(self.rest.clock() * 1000)
        on_submit(submitted)
        self.calls.append(('open', symbol, side, size))
        self.reader.held[symbol] = Position(symbol, D(side * 12), D('121.48'), D(14), submitted)
        return {'id': 567, 'status': 'finished', 'fill_price': '121.48', 'text': 't-2025010100-ETH',
                'finish_as': 'ioc', 'finish_time': submitted / 1000}

    def protect(self, symbol, side, price, kind, atr):
        self.calls.append(('protect', kind, price, atr))
        rule = 1 if (side > 0) == (kind == 'tp') else 2
        trigger = Trigger(f'new{len(self.calls)}', symbol, side, rule)
        self.reader.protection.append(trigger)
        return trigger.id

    def cancel_trigger(self, trigger):
        self.calls.append(('cancel', trigger.id))
        self.reader.protection.remove(trigger)

    def close_market(self, position):
        self.calls.append(('close', position.symbol))
        del self.reader.held[position.symbol]
        return {'id': 678, 'fill_price': '114', 'finish_as': 'filled'}


class RunnerTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.state = self.root / 'test.sqlite'
        self.log = self.root / 'test.jsonl'
        self.stop = self.root / 'STOP_NEW_ENTRIES'
        self.lock = self.root / 'v3.lock'
        self.feed = FixtureFeed()
        self.reader = Reader()
        self.writer = Writer(self.reader)
        self.bark = Bark(None)

    def execute(self, stamp=ROUND, *, live=False, now=NOW):
        current = stamp - 60_000 if live and stamp % TF == 0 else now

        def sleep(seconds):
            nonlocal current
            current += round(seconds * 1000)
            if now >= stamp:
                current = now
            self.feed.boundary.set()

        self.writer.rest.clock = lambda: current / 1000
        with Ledger(self.state) as ledger:
            return run_round(stamp, self.reader, self.writer if live else None, self.feed, ledger,
                             self.stop, D('.40'), self.log, self.bark, clock=lambda: current, sleep=sleep)

    def hold(self, opened):
        self.reader.held[SYMBOL] = Position(SYMBOL, D(12), D('121.48'), D(15), opened)

    def hold_until_round(self):
        self.hold(ROUND - HOLD_MS + 42_000)
        with Ledger(self.state) as ledger:
            ledger.put(Trade(SYMBOL, ROUND - HOLD_MS, self.reader.held[SYMBOL].open_ms, 'old'))

    def test_timer_maps_early_signal_and_normal_hour(self):
        self.assertEqual(scheduled_round(ROUND-60_001), ROUND-HOUR)
        self.assertEqual(scheduled_round(ROUND-60_000), ROUND)
        self.assertEqual(scheduled_round(ROUND+500), ROUND)
        self.assertEqual(scheduled_round(ROUND+HOUR+30_000), ROUND+HOUR)

    def test_dry_calculates_but_cannot_place_order(self):
        out = self.execute()
        self.assertEqual(out['entry_stage'], 'calculated')
        self.assertEqual(out['decision'][0]['symbol'], SYMBOL)
        self.assertEqual(out['decision'][0]['price'], 121.6)
        self.assertEqual(self.writer.calls, [])
        self.assertEqual(self.reader.held, {})
        self.assertIn('dry_open', [event['event'] for event in out['events']])
        self.assertIn('bark_disabled', [event['event'] for event in out['events']])
        self.assertEqual(len(list(read_log(self.log))), 1)
        self.assertEqual(compare_rounds(read_log(self.log), self.feed.snapshot, ROUND, ROUND)['matched'], 1)

    def test_live_mock_uses_actual_fill_price_for_both_conditions_and_records_fee(self):
        out = self.execute(live=True, now=ROUND+1000)
        self.assertEqual(self.writer.calls[0], ('leverage',))
        self.assertEqual(self.writer.calls[1][:3], ('open', SYMBOL, 1))
        self.assertEqual([action[:3] for action in self.writer.calls[2:]],
                         [('protect', 'sl', D('121.48')), ('protect', 'tp', D('121.48'))])
        self.assertEqual(next(e for e in out['events'] if e['event'] == 'open_order')['delay_seconds'], 1)
        self.assertEqual(next(e for e in out['events'] if e['event'] == 'open_fills')['fills']['fee'], '0.07')
        self.assertEqual(out['timing']['binance_closed_ms'], ROUND+1000)
        order = out['timing']['orders'][SYMBOL]
        self.assertEqual(order['submitted_ms'], ROUND+1000)
        self.assertEqual(order['first_fill_ms'], ROUND+1000)
        self.assertEqual(order['protected_ms'], ROUND+1000)
        self.assertEqual(order['price_effect'], 'favorable')
        with Ledger(self.state) as ledger:
            self.assertEqual(ledger.active()[SYMBOL], Trade(SYMBOL, ROUND, ROUND+1000, '567', 'new4', 'new3'))

    def test_stop_reconciles_missing_conditions_and_rebuilds_from_gate(self):
        self.stop.touch()
        self.hold(NOW - HOUR)
        self.reader.protection.append(Trigger('existent_tp', SYMBOL, 1, 1))
        out = self.execute(live=True)
        self.assertEqual(out['entry_stage'], 'stopped')
        self.assertEqual(self.feed.calls, [('atr', SYMBOL, ROUND - TF)])
        self.assertEqual(self.writer.calls, [('protect', 'sl', D('121.48'), 4.2)])
        self.assertTrue(any(e['event'] == 'protection_missing' for e in out['events']))
        with Ledger(self.state) as ledger:
            self.assertEqual(ledger.active()[SYMBOL].order_id, 'from_gate')

    def test_round_120h_closes_then_cancels_under_stop(self):
        self.stop.touch()
        self.hold_until_round()
        self.reader.protection.extend([Trigger('sl', SYMBOL, 1, 2), Trigger('tp', SYMBOL, 1, 1)])
        self.execute(ROUND-HOUR, live=True, now=ROUND-HOUR+30_000)
        self.assertEqual(self.writer.calls, [])
        self.execute(live=True, now=ROUND)
        self.assertEqual(self.writer.calls, [('close', SYMBOL), ('cancel', 'sl'), ('cancel', 'tp')])
        self.assertEqual(self.feed.calls, [])
        with Ledger(self.state) as ledger:
            self.assertFalse(ledger.active())

    def test_dry_stop_with_position_does_not_close_or_cancel(self):
        self.stop.touch()
        self.hold_until_round()
        self.reader.protection.append(Trigger('existing', SYMBOL, 1, 2))
        out = self.execute()
        self.assertEqual(self.writer.calls, [])
        self.assertEqual(out['entry_stage'], 'stopped')
        self.assertIn('dry_time_exit', [e['event'] for e in out['events']])
        self.assertIn(SYMBOL, self.reader.positions())

    def test_timeout_close_is_confirmed_before_same_symbol_opens(self):
        self.hold_until_round()
        self.reader.protection.extend([Trigger('sl', SYMBOL, 1, 2), Trigger('tp', SYMBOL, 1, 1)])
        out = self.execute(live=True, now=ROUND+1000)
        calls = [action[0] for action in self.writer.calls]
        self.assertEqual(calls, ['leverage', 'close', 'cancel', 'cancel', 'open', 'protect', 'protect'])
        self.assertEqual(out['inputs']['sides'], {})

    def test_missing_binance_close_alerts_without_submitting(self):
        class MissingClose(FixtureFeed):
            def complete(self, *args, **kwargs):
                return None, None

        self.feed = MissingClose()
        out = self.execute(live=True, now=ROUND+20_000)
        self.assertEqual(out['entry_stage'], 'missing_closed_data')
        self.assertEqual(self.writer.calls, [('leverage',)])
        self.assertIn('binance_close_timeout', [e.get('reason') for e in out['events']])

    def test_unconfirmed_timeout_close_blocks_new_orders(self):
        class PartialClose(Writer):
            def close_market(self, position):
                self.calls.append(('close', position.symbol))
                return {'id': 678, 'fill_price': '114', 'finish_as': 'ioc'}

        self.writer = PartialClose(self.reader)
        self.hold_until_round()
        self.reader.protection.extend([Trigger('sl', SYMBOL, 1, 2), Trigger('tp', SYMBOL, 1, 1)])
        out = self.execute(live=True, now=ROUND+1000)
        self.assertEqual(self.writer.calls, [('leverage',), ('close', SYMBOL)])
        self.assertEqual(out['entry_stage'], 'timeout_close_pending')
        self.assertIn(SYMBOL, self.reader.positions())

    def test_exit_watcher_cancels_orphan_and_cleans_state(self):
        with Ledger(self.state) as ledger:
            ledger.put(Trade(SYMBOL, ROUND-TF, NOW-HOUR, 'old', 'sibling', 'filled'))
        self.reader.protection.append(Trigger('sibling', SYMBOL, 1, 1))
        cleanup_exits({SYMBOL}, self.reader, self.writer, self.state, self.lock, self.log, self.bark)
        self.assertEqual(self.writer.calls, [('cancel', 'sibling')])
        self.assertTrue(any(e['event'] == 'closed' for e in next(read_log(self.log))['events']))
        with Ledger(self.state) as ledger:
            self.assertFalse(ledger.active())

    def test_breaker_persists_at_exact_boundary_and_reset_rebases(self):
        self.execute(ROUND-HOUR, live=True)
        self.reader.equity = D('60.01')
        self.execute(ROUND-2*HOUR, live=True)
        self.assertFalse(self.stop.exists())
        self.reader.equity = D(60)
        self.hold_until_round()
        self.reader.protection.extend([Trigger('sl', SYMBOL, 1, 2), Trigger('tp', SYMBOL, 1, 1)])
        trip = self.execute(live=True)
        self.assertTrue(self.stop.exists())
        self.assertEqual(trip['entry_stage'], 'stopped')
        self.assertEqual(self.writer.calls, [('leverage',), ('close', SYMBOL), ('cancel', 'sl'), ('cancel', 'tp')])
        self.assertIn('breaker_triggered', [e['event'] for e in trip['events']])
        self.reader.equity = D(75)
        with Ledger(self.state) as ledger:
            self.assertEqual(ledger.peak(), D(100))
            reset_breaker(self.reader, ledger, self.stop, self.log)
            self.assertEqual(ledger.peak(), D(75))
        self.assertEqual(list(read_log(self.log))[-1]['event'], 'breaker_reset')
        self.assertFalse(self.stop.exists())
        self.reader.equity = D(60)
        later = self.execute(ROUND+HOUR, live=True, now=NOW+HOUR)
        self.assertNotIn('breaker_triggered', [e['event'] for e in later['events']])
        self.assertFalse(self.stop.exists())

    def test_missing_round_and_bark_secret_not_logged(self):
        def fail(method, url, *, service):
            raise RuntimeError(url)
        self.bark = Bark('https://example.invalid/secret-device-token', fail)
        events = Events(self.bark)
        events.add('opened', alert=True, symbol=SYMBOL)
        events.dispatch()
        self.assertNotIn('secret-device-token', json.dumps(events.items))
        self.assertIn('bark_delivery_error', [item['event'] for item in events.items])
        self.execute(ROUND-HOUR)
        out = self.execute(ROUND+HOUR)
        self.assertTrue(any(e['event'] == 'missed_round' and e['round_ms'] == ROUND for e in out['events']))
