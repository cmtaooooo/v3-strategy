import json
import unittest
from http.client import IncompleteRead, RemoteDisconnected
from threading import Barrier
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import parse_qs, urlsplit
from unittest.mock import patch

from live.gate_exchange import (
    Contract,
    GateRead,
    GateREST,
    GateTrade,
    fill_report,
    trigger_body,
)
from live.decision import Opening, SYMBOLS
from live.execution import LiveActions
from live.journal import Bark, Events
from live.runner import run_round
from live.state import Ledger
from live.transport import ConnectionFailure, HTTPStatus, request_json

FIXTURE = json.loads((Path(__file__).parent / 'fixtures/gate.json').read_text())
ROUND = 1735689600000


class ExchangeTape:
    def __init__(self, found=False):
        self.calls = []
        self.found = found

    def __call__(self, method, url, *, headers, body, service):
        path = urlsplit(url).path.removeprefix('/api/v4/futures/usdt')
        query = parse_qs(urlsplit(url).query)
        body = json.loads(body) if body else None
        self.calls.append((method, path, query, body, headers))
        if path.endswith('/leverage'):
            return {}
        if path == '/orders/t-2025010100-ETH' and not self.found:
            raise HTTPStatus(method, service, 404)
        return {
            ('GET', '/accounts'): FIXTURE['account'],
            ('GET', '/contracts'): [FIXTURE['spec']],
            ('GET', '/tickers'): [{'contract': 'ETH_USDT', 'last': '2000'}],
            ('GET', '/positions'): [FIXTURE['position']],
            ('GET', '/price_orders'): [FIXTURE['trigger']],
            ('GET', '/my_trades'): FIXTURE['fills'],
            ('GET', '/orders/1234567'): FIXTURE['order'],
            ('GET', '/orders/t-2025010100-ETH'): FIXTURE['order'],
            ('POST', '/orders'): FIXTURE['order'],
            ('POST', '/price_orders'): FIXTURE['trigger'],
            ('DELETE', '/price_orders/4567'): {},
        }[method, path]


class GateTests(unittest.TestCase):
    def ports(self, found=False, clock=lambda: ROUND / 1000 + 31):
        tape = ExchangeTape(found)
        reader = GateRead(GateREST('fake-key', 'fake-secret', tape, clock))
        return tape, reader, GateTrade(reader)

    def test_account_position_specs_and_rebuild(self):
        tape, reader, _ = self.ports()
        self.assertEqual(reader.account().equity, Decimal('100.00'))
        pos = reader.positions()['ETHUSDT']
        self.assertEqual(pos.gross, Decimal('240.144'))
        self.assertEqual(reader.recover_open(pos), (ROUND, ROUND + 30_000, '1234567'))
        self.assertEqual(fill_report(reader.fills('1234567'))['fee'], '0.09')
        contract = reader.contract_specs()['ETHUSDT']
        self.assertEqual(contract.minimum, Decimal('0.1'))
        self.assertEqual(contract.size_for('39.99', Decimal(2000)), 1)
        self.assertEqual(contract.size_for('19.99', Decimal(2000)), 0)
        self.assertEqual(Contract(Decimal(1), Decimal(3), Decimal('.01'), False).size_for(29, Decimal(10)), 0)
        request = tape.calls[-1]
        self.assertEqual(request[4]['X-Gate-Size-Decimal'], '1')
        self.assertNotIn('KEY', request[4])

    def test_prepare_all_cross_5_separately_from_open_using_text(self):
        tape, _, writer = self.ports()
        writer.prepare_leverage()
        self.assertEqual(len(tape.calls), len(SYMBOLS))
        self.assertEqual({c[1] for c in tape.calls}, {f'/positions/{s[:-4]}_USDT/leverage' for s in SYMBOLS})
        self.assertTrue(all(c[2] == {'leverage':['0'], 'cross_leverage_limit':['5']} for c in tape.calls))
        tape.calls.clear()
        submitted = []
        writer.open_market('ETHUSDT', -1, 12, ROUND, ROUND + 60_000, submitted.append)
        self.assertEqual(submitted, [ROUND + 31_000])
        self.assertEqual([c[:2] for c in tape.calls], [('GET', '/orders/t-2025010100-ETH'), ('POST', '/orders')])
        self.assertEqual(tape.calls[1][3], {'contract': 'ETH_USDT', 'size': '-12', 'price': '0', 'tif': 'ioc',
                                               'text': 't-2025010100-ETH'})
        self.assertEqual(len(tape.calls[1][4]['SIGN']), 128)
        tape, _, writer = self.ports(found=True)
        submitted.clear()
        order = writer.open_market('ETHUSDT', 1, 12, ROUND, ROUND + 60_000, submitted.append)
        self.assertEqual(order, FIXTURE['order'])
        self.assertEqual(submitted, [])
        self.assertEqual([c[0] for c in tape.calls], ['GET'])

    def test_never_submits_an_early_or_late_open(self):
        for delay in (-1, 60):
            tape, _, writer = self.ports(clock=lambda: ROUND / 1000 + delay)
            order = writer.open_market('ETHUSDT', 1, 12, ROUND, ROUND + 60_000, self.fail)
            self.assertIsNone(order)
            self.assertNotIn(('POST', '/orders'), [c[:2] for c in tape.calls])

    def test_lost_order_response_is_checked_by_text_and_never_resent(self):
        tag_path = '/orders/t-2025010100-ETH'
        for accepted in (True, False):
            tape = ExchangeTape()

            def request(method, url, **kwargs):
                response = tape(method, url, **kwargs)
                if method == 'POST':
                    tape.found = accepted
                    with patch('live.transport.urlopen', side_effect=RemoteDisconnected()):
                        request_json(method, url, service='Gate /orders')
                return response

            reader = GateRead(GateREST('fake', 'fake', request, lambda: ROUND / 1000 + 1))
            submitted = []
            with patch('live.gate_exchange.time.sleep'):
                if accepted:
                    self.assertEqual(GateTrade(reader).open_market('ETHUSDT', 1, 12, ROUND, ROUND+60_000,
                                                                  submitted.append), FIXTURE['order'])
                else:
                    with self.assertRaises(ConnectionFailure):
                        GateTrade(reader).open_market('ETHUSDT', 1, 12, ROUND, ROUND+60_000, submitted.append)
            self.assertEqual(submitted, [ROUND+1000])
            self.assertEqual([c[:2] for c in tape.calls], [('GET', tag_path), ('POST', '/orders')]
                             + [('GET', tag_path)] * (1 if accepted else 3))

    def test_incomplete_response_is_connection_failure(self):
        with patch('live.transport.urlopen') as open_url:
            open_url.return_value.__enter__.return_value.read.side_effect = IncompleteRead(b'{')
            with self.assertRaises(ConnectionFailure):
                request_json('GET', 'https://example.invalid', service='Gate fixture')

    def test_stop_file_checked_again_just_before_submit(self):
        tape, reader, _ = self.ports()
        with TemporaryDirectory() as folder:
            stop = Path(folder) / 'STOP_NEW_ENTRIES'
            stop.touch()
            order = GateTrade(reader, stop).open_market('ETHUSDT', 1, 12, ROUND, ROUND + 60_000, self.fail)
        self.assertIsNone(order)
        self.assertNotIn(('POST', '/orders'), [c[:2] for c in tape.calls])

    def test_gate_backed_dry_only_sends_get_even_when_protection_is_missing(self):
        tape, reader, _ = self.ports()
        class Feed:
            def atr_at(self, symbol, stamp):
                return 4.0

        with TemporaryDirectory() as folder, Ledger(Path(folder) / 'dry.sqlite') as ledger:
            stop, log = Path(folder) / 'STOP_NEW_ENTRIES', Path(folder) / 'dry.jsonl'
            stop.touch()
            out = run_round(ROUND, reader, None, Feed(), ledger, stop, Decimal('.40'), log, Bark(None),
                            clock=lambda: ROUND + 30_000)
        self.assertTrue(any(e['event'] == 'dry_place_trigger' for e in out['events']))
        self.assertEqual({method for method, *_ in tape.calls}, {'GET'})

    def test_trigger_payload_rules_cancel_and_full_close(self):
        tape, reader, writer = self.ports()
        spec = reader.contract_specs()['ETHUSDT']
        position = reader.positions()['ETHUSDT']
        for side, kind, rule, price in [(1,'tp',1,'2021.20'), (1,'sl',2,'1991.20'),
                                         (-1,'tp',2,'1981.20'), (-1,'sl',1,'2011.20')]:
            with self.subTest(side=side, kind=kind):
                data = trigger_body('ETHUSDT', side, kind, position.entry_price, 5, spec)
                self.assertEqual(data['order_type'], ('close-long-position' if side > 0 else 'close-short-position'))
                self.assertEqual(data['initial'], {'contract': 'ETH_USDT', 'size': 0, 'price': '0', 'tif': 'ioc',
                                                       'close': True, 'reduce_only': True})
                self.assertEqual(data['trigger'], {'strategy_type': 0, 'price_type': 0, 'price': price, 'rule': rule,
                                                       'expiration': 604800})
        self.assertEqual(writer.protect(position.symbol, position.side, position.entry_price, 'sl', 5), '4567')
        writer.cancel_trigger(reader.triggers()[0])
        writer.close_market(position)
        self.assertEqual(tape.calls[-2][:2], ('DELETE', '/price_orders/4567'))
        self.assertTrue(tape.calls[-1][3]['close'] and tape.calls[-1][3]['reduce_only'])

    def test_ws_close_subscription_uses_private_channel_and_managed_contracts(self):
        _, reader, _ = self.ports()
        message = reader.rest.close_subscription('1234')
        self.assertEqual(message['channel'], 'futures.position_closes')
        self.assertEqual(message['payload'][0], '1234')
        self.assertEqual(len(message['payload']), 13)
        self.assertEqual(message['auth']['method'], 'api_key')

    def test_parallel_batch_uses_one_ticker_request_and_is_idempotent_on_repeat(self):
        submitted, protected, by_tag, calls = [], [], {}, []
        order_barrier, protection_barrier = Barrier(2, timeout=3), Barrier(2, timeout=3)
        contracts = ('ETH_USDT', 'BTC_USDT')

        def request(method, url, *, headers, body, service):
            path = urlsplit(url).path.removeprefix('/api/v4/futures/usdt')
            calls.append((method, path))
            if (method, path) == ('GET', '/contracts'):
                return [dict(FIXTURE['spec'], name=c) for c in contracts]
            if (method, path) == ('GET', '/tickers'):
                self.assertEqual(urlsplit(url).query, '')
                return [{'contract': c, 'last': '2000'} for c in contracts]
            if method == 'GET' and path.startswith('/orders/'):
                if (order := by_tag.get(path.rsplit('/', 1)[-1])) is not None:
                    return order
                raise HTTPStatus(method, service, 404)
            if (method, path) == ('POST', '/orders'):
                payload = json.loads(body)
                submitted.append(payload['contract'])
                order_barrier.wait()
                order = dict(FIXTURE['order'], id=payload['contract'], text=payload['text'])
                by_tag[order['text']] = order
                if payload['contract'] == 'BTC_USDT':
                    raise ConnectionFailure('test lost response after acceptance')
                return order
            if (method, path) == ('GET', '/positions'):
                return [dict(FIXTURE['position'], contract=c, size='12' if c == 'ETH_USDT' else '-12') for c in contracts]
            if (method, path) == ('GET', '/price_orders'):
                return list(protected)
            if (method, path) == ('POST', '/price_orders'):
                payload = json.loads(body)
                contract = payload['initial']['contract']
                rule = payload['trigger']['rule']
                if (contract, rule) in (('ETH_USDT', 2), ('BTC_USDT', 1)):
                    protection_barrier.wait()
                row = dict(FIXTURE['trigger'], id=f'{contract}-{rule}', order_type=payload['order_type'],
                           initial={'contract': contract, 'is_reduce_only': True}, trigger=payload['trigger'])
                protected.append(row)
                return row
            if (method, path) == ('GET', '/my_trades'):
                return FIXTURE['fills']
            self.fail(f'Unexpected request {method} {path}')

        reader = GateRead(GateREST('fake-key', 'fake-secret', request, lambda: ROUND / 1000 + 29))
        entries = [Opening('ETHUSDT', 1, 99, 5, 1, 1, 2002), Opening('BTCUSDT', -1, 99, 5, 1, 1, 2002)]
        with TemporaryDirectory() as folder, Ledger(Path(folder) / 'live.sqlite') as ledger:
            actions = LiveActions(reader, GateTrade(reader), ledger, Events(Bark(None)))
            timing = {}
            actions.enter_batch(entries, ROUND, ROUND + 60_000, timing, lambda: ROUND + 32_000)
            self.assertCountEqual(submitted, contracts)
            self.assertEqual(len(protected), 4)
            self.assertEqual(calls.count(('GET', '/tickers')), 1)
            self.assertEqual(timing['ETHUSDT']['price_effect'], 'favorable')
            self.assertEqual(timing['BTCUSDT']['price_effect'], 'adverse')
            self.assertTrue(all(item['first_fill_ms'] == ROUND+30_000 and item['protected_ms'] == ROUND+32_000
                                for item in timing.values()))
            calls.clear()
            actions.enter_batch(entries, ROUND, ROUND + 60_000, timing, lambda: ROUND + 33_000)
            self.assertEqual(len(submitted), 2)
            self.assertEqual(len(protected), 4)
            self.assertTrue(all(c[0] == 'GET' for c in calls))
            self.assertTrue(all(item['submitted_ms'] is None for item in timing.values()))
            self.assertEqual(set(ledger.active()), {'BTCUSDT', 'ETHUSDT'})
