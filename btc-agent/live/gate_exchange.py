"""Gate REST v4 trading adapter. Read-only and mutation ports are separate."""
from __future__ import annotations

import hashlib
import hmac
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import ROUND_FLOOR, ROUND_HALF_UP, Decimal
from itertools import count
from urllib.parse import urlencode

from live.decision import SPEC, SYMBOLS
from live.transport import ConnectionFailure, HTTPStatus, request_json

HOST = 'https://api.gateio.ws'
API = '/api/v4/futures/usdt'
WS_URL = 'wss://fx-ws.gateio.ws/v4/ws/usdt'
CONTRACTS = {s: s.removesuffix('USDT') + '_USDT' for s in SYMBOLS}
BY_CONTRACT = {v: k for k, v in CONTRACTS.items()}
CLOSE_TYPES = {1: 'close-long-position', -1: 'close-short-position'}


def order_text(round_ms, symbol):
    stamp = datetime.fromtimestamp(round_ms / 1000, UTC).strftime('%Y%m%d%H')
    return f't-{stamp}-{symbol.removesuffix("USDT")}'


def opening_round(text, symbol):
    match = re.fullmatch(r't-(\d{10})-([A-Z0-9]+)', text)
    if not match or match[2] + 'USDT' != symbol:
        raise RuntimeError(f'{symbol} 的 Gate 开仓订单不是本程序的轮次编号')
    return int(datetime.strptime(match[1], '%Y%m%d%H').replace(tzinfo=UTC).timestamp() * 1000)


def time_ms(value):
    return int(Decimal(str(value)) * 1000)


@dataclass(frozen=True)
class Account:
    equity: Decimal
    wallet: Decimal
    user: str


@dataclass(frozen=True)
class Position:
    symbol: str
    size: Decimal
    entry_price: Decimal
    gross: Decimal
    open_ms: int

    @property
    def side(self):
        return 1 if self.size > 0 else -1


@dataclass(frozen=True)
class Trigger:
    id: str
    symbol: str
    side: int
    rule: int

    @property
    def kind(self):
        return 'tp' if self.rule == (1 if self.side > 0 else 2) else 'sl'


@dataclass(frozen=True)
class Contract:
    multiplier: Decimal
    minimum: Decimal
    tick: Decimal
    decimal_sizes: bool

    def size_for(self, notional, price):
        size = int((Decimal(str(notional)) / (price * self.multiplier)).to_integral_value(rounding=ROUND_FLOOR))
        return size if size >= 1 and size >= self.minimum else 0

    def quantize_trigger(self, price):
        return format((price / self.tick).to_integral_value(rounding=ROUND_HALF_UP) * self.tick, 'f')


def trigger_body(symbol, side, kind, fill_price, atr, contract):
    mult = SPEC['tp_atr_mult'] if kind == 'tp' else -SPEC['sl_atr_mult']
    price = contract.quantize_trigger(fill_price + Decimal(str(mult)) * side * Decimal(str(atr)))
    rule = 1 if (side > 0) == (kind == 'tp') else 2
    return {
        'initial': {'contract': CONTRACTS[symbol], 'size': 0, 'price': '0', 'tif': 'ioc',
                    'close': True, 'reduce_only': True},
        'trigger': {'strategy_type': 0, 'price_type': 0, 'price': price, 'rule': rule,
                    'expiration': 7 * 24 * 3600},
        'order_type': CLOSE_TYPES[side],
    }


class GateREST:
    def __init__(self, key=None, secret=None, request=request_json, clock=time.time):
        self.key, self.secret, self.request, self.clock = key, secret, request, clock

    def sign(self, value):
        return hmac.new(self.secret.encode(), value.encode(), hashlib.sha512).hexdigest()

    def call(self, method, endpoint, query=None, data=None, *, private=True):
        path = API + endpoint
        query = urlencode(query or {})
        body = json.dumps(data, separators=(',', ':')).encode() if data is not None else None
        headers = {'Accept': 'application/json', 'X-Gate-Size-Decimal': '1'}
        if body is not None:
            headers['Content-Type'] = 'application/json'
        if private:
            stamp = str(int(self.clock()))
            signature = self.sign('\n'.join((method, path, query, hashlib.sha512(body or b'').hexdigest(), stamp)))
            headers.update(KEY=self.key, Timestamp=stamp, SIGN=signature)
        return self.request(method, HOST + path + ('?' + query if query else ''),
                            service='Gate ' + path, headers=headers, body=body)

    def close_subscription(self, user):
        channel, stamp = 'futures.position_closes', int(self.clock())
        return {'time': stamp, 'channel': channel, 'event': 'subscribe', 'payload': [user, *CONTRACTS.values()],
                    'auth': {'method': 'api_key', 'KEY': self.key,
                          'SIGN': self.sign(f'channel={channel}&event=subscribe&time={stamp}')}}


class GateRead:
    def __init__(self, rest, spec_cache=None):
        self.rest = rest
        self.spec_cache = spec_cache
        self._specs = None

    def account(self):
        row = self.rest.call('GET', '/accounts')
        if (row['in_dual_mode'] or row.get('position_mode', 'single') != 'single'
                or row.get('margin_mode', 0) != 0 or row.get('enable_credit', False)):
            raise RuntimeError('Gate 账户须使用经典合约账户和单向模式')
        wallet = Decimal(row['total'])
        return Account(wallet + Decimal(row['unrealised_pnl']), wallet, str(row['user']))

    def positions(self):
        result = {}
        for row in self.rest.call('GET', '/positions'):
            size = Decimal(str(row['size']))
            if size:
                symbol = BY_CONTRACT[row['contract']]
                if row['mode'] != 'single' or (row.get('pos_margin_mode') or 'cross') == 'isolated' or Decimal(row['leverage']) != 0:
                    raise RuntimeError(f'{symbol} 的 Gate 仓位不是单向全仓')
                result[symbol] = Position(symbol, size, Decimal(row['entry_price']),
                                          abs(Decimal(row['value'])), time_ms(row.get('open_time', 0)))
        return result

    def contract_specs(self):
        if self._specs is not None:
            return self._specs
        day = int(self.rest.clock()) // 86_400
        cache = json.loads(self.spec_cache.read_text()) if self.spec_cache and self.spec_cache.exists() else {}
        if cache.get('utc_day') != day:
            raw = self.rest.call('GET', '/contracts', private=False)
            cache = {'utc_day': day, 'rows': [r for r in raw if r['name'] in BY_CONTRACT]}
            if self.spec_cache:
                self.spec_cache.write_text(json.dumps(cache) + '\n')
        specs = {BY_CONTRACT[r['name']]: Contract(
            Decimal(r['quanto_multiplier']), Decimal(str(r['order_size_min'])),
            Decimal(r['order_price_round']), r['enable_decimal'],
        ) for r in cache['rows']}
        self._specs = specs
        return specs

    def latest_prices(self):
        return {BY_CONTRACT[row['contract']]: Decimal(row['last'])
                for row in self.rest.call('GET', '/tickers', private=False) if row['contract'] in BY_CONTRACT}

    def pages(self, endpoint, query):
        for offset in count(0, 100):
            result = self.rest.call('GET', endpoint, dict(query, limit=100, offset=offset))
            yield from result
            if len(result) < 100:
                break

    def triggers(self):
        out = []
        for row in self.pages('/price_orders', {'status': 'open'}):
            side = {kind: direction for direction, kind in CLOSE_TYPES.items()}.get(row['order_type'])
            initial, trigger = row['initial'], row['trigger']
            if (side is not None and initial['contract'] in BY_CONTRACT and initial['is_reduce_only']
                    and trigger['strategy_type'] == 0 and trigger['price_type'] == 0):
                out.append(Trigger(str(row['id']), BY_CONTRACT[initial['contract']], side, int(trigger['rule'])))
        return out

    def order(self, order_id):
        try:
            return self.rest.call('GET', f'/orders/{order_id}')
        except HTTPStatus as exc:
            if exc.status != 404:
                raise
            return None

    def confirm_order(self, identifier):
        for attempt in range(3):
            if attempt:
                time.sleep(0.2)
            try:
                order = self.order(identifier)
            except ConnectionFailure:
                continue
            if order is not None and order['status'] == 'finished':
                return order
        return None

    def fills(self, order_id):
        return list(self.pages('/my_trades', {'order': order_id}))

    def recover_open(self, position):
        """Walk signed fills back to the zero crossing or reversal of this position."""
        remaining = position.size
        # The trading history is read newest first.
        rows = self.pages('/my_trades', {'contract': CONTRACTS[position.symbol]})
        for row in rows:
            remaining -= Decimal(str(row['size']))
            if remaining * position.size <= 0:
                order = self.order(row['order_id'])
                if order is None:
                    raise RuntimeError(f'{position.symbol} 的开仓订单无法查询')
                return (opening_round(order['text'], position.symbol), position.open_ms or time_ms(row['create_time']),
                        str(order['id']))
        raise RuntimeError(f'{position.symbol} 的当前持仓找不到开仓成交')

    def closing_fill(self, symbol, opened_ms):
        for row in self.pages('/my_trades', {'contract': CONTRACTS[symbol]}):
            if time_ms(row['create_time']) < opened_ms:
                break
            if Decimal(str(row['close_size'])) != 0:
                return fill_report(self.fills(row['order_id']))
        return None


def fill_report(rows):
    if not rows:
        return None
    sizes = [abs(Decimal(str(row['size']))) for row in rows]
    average = sum(n * Decimal(row['price']) for n, row in zip(sizes, rows)) / sum(sizes)
    fee = sum(Decimal(row['fee']) for row in rows)
    return {'price': str(average), 'fee': str(fee), 'size': str(sum(sizes)),
            'first_fill_ms': min(time_ms(row['create_time']) for row in rows)}


class GateTrade:
    def __init__(self, reader, stop_file=None):
        self.reader = reader
        self.rest = reader.rest
        self.stop_file = stop_file

    def prepare_leverage(self):
        def set_cross(contract):
            self.rest.call('POST', f'/positions/{contract}/leverage', {'leverage': '0', 'cross_leverage_limit': '5'})

        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(set_cross, CONTRACTS.values()))

    def open_market(self, symbol, side, size, round_ms, deadline_ms, on_submit):
        tag = order_text(round_ms, symbol)
        found = self.reader.order(tag)
        if found is not None:
            return found
        submitted_ms = int(self.rest.clock() * 1000)
        if not round_ms <= submitted_ms < deadline_ms or (self.stop_file is not None and self.stop_file.exists()):
            return None
        on_submit(submitted_ms)
        try:
            return self.rest.call('POST', '/orders', data={
                'contract': CONTRACTS[symbol], 'size': str(side * size), 'price': '0', 'tif': 'ioc', 'text': tag,
            })
        except (ConnectionFailure, HTTPStatus) as exc:
            if isinstance(exc, HTTPStatus) and exc.status < 500:
                raise
            if (found := self.reader.confirm_order(tag)) is not None:
                return found
            raise  # An unknown result never causes a second POST in this round.

    def protect(self, symbol, side, fill_price, kind, atr):
        contract = self.reader.contract_specs()[symbol]
        out = self.rest.call('POST', '/price_orders', data=trigger_body(
            symbol, side, kind, fill_price, atr, contract,
        ))
        return str(out['id'])

    def cancel_trigger(self, trigger):
        return self.rest.call('DELETE', f'/price_orders/{trigger.id}')

    def close_market(self, position):
        return self.rest.call('POST', '/orders', data={
            'contract': CONTRACTS[position.symbol], 'size': '0', 'price': '0', 'tif': 'ioc',
            'close': True, 'reduce_only': True,
        })
