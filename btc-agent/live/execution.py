"""Reconciliation shared by the live writer and the no-order planner."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, replace
from decimal import Decimal
from functools import partial

from engine.market_data import HOUR

from live.decision import SPEC
from live.gate_exchange import fill_report, time_ms
from live.state import Trade

HOLD_MS = SPEC['max_hold_hours'] * HOUR


class DryActions:
    """No reference to the Gate writer. Only report actions that would be taken."""
    def __init__(self, events):
        self.events = events

    def remember(self, record):
        return record

    def clear(self, symbol):
        self.events.add('dry_record_exchange_exit', symbol=symbol)

    def cancel(self, trigger):
        self.events.add('dry_cancel_trigger', symbol=trigger.symbol, id=trigger.id)

    def close(self, position, record):
        self.events.add('dry_time_exit', symbol=position.symbol, opened_ms=record.opened_ms)
        return False

    def protect(self, symbol, side, price, record, kind, atr):
        self.events.add('dry_place_trigger', symbol=symbol, kind=kind, atr=atr)
        return record

    def enter_batch(self, entries, round_ms, deadline_ms, timings, clock):
        for opening in entries:
            self.events.add('dry_open', **asdict(opening))


class LiveActions:
    def __init__(self, reader, writer, ledger, events):
        self.reader, self.writer, self.ledger, self.events = reader, writer, ledger, events

    def remember(self, record):
        self.ledger.put(record)
        return record

    def clear(self, symbol):
        self.ledger.remove(symbol)

    def cancel(self, trigger):
        self.writer.cancel_trigger(trigger)
        self.events.add('cancel_trigger', symbol=trigger.symbol, id=trigger.id)

    def close(self, position, record):
        order = self.writer.close_market(position)
        self.events.add('time_exit_order', symbol=position.symbol, order_id=str(order['id']),
                        fill_price=order['fill_price'], finish_as=order.get('finish_as'))
        return position.symbol not in self.reader.positions()

    def protect(self, symbol, side, price, record, kind, atr):
        identifier = self.writer.protect(symbol, side, price, kind, atr)
        record = self.remember(replace(record, **{kind + '_id': identifier}))
        self.events.add('place_trigger', symbol=symbol, kind=kind, id=identifier)
        return record

    def enter_batch(self, entries, round_ms, deadline_ms, timings, clock):
        if not entries:
            return
        specs, prices = self.reader.contract_specs(), self.reader.latest_prices()
        orders = {}
        for opening in entries:
            symbol = opening.symbol
            contract, last = specs[symbol], prices[symbol]
            size = contract.size_for(opening.notional, last)
            if size:
                orders[opening] = size
            else:
                self.events.add('below_minimum_size', symbol=symbol, notional=opening.notional,
                                gate_price=str(last), minimum=str(contract.minimum))

        errors = []
        with ThreadPoolExecutor(max_workers=SPEC['max_slots']) as pool:
            submissions = {}
            for opening, size in orders.items():
                timing = timings[opening.symbol] = {'side': opening.side, 'submitted_ms': None,
                                                    'first_fill_ms': None, 'protected_ms': None}
                future = pool.submit(self.writer.open_market, opening.symbol, opening.side, size,
                                     round_ms, deadline_ms, partial(timing.__setitem__, 'submitted_ms'))
                submissions[future] = opening
            confirmations = {}
            # Queue every submission first. A slow response must not keep another filled order unprotected.
            for future in as_completed(submissions):
                opening = submissions[future]
                try:
                    order = future.result()
                except Exception as exc:
                    errors.append(exc)
                    self.events.add('entry_submit_error', symbol=opening.symbol, kind=type(exc).__name__)
                    continue
                confirmations[pool.submit(self.confirm_open, opening, order, round_ms,
                                          orders[opening], timings[opening.symbol], clock)] = opening.symbol
            for future in as_completed(confirmations):
                try:
                    future.result()
                except Exception as exc:
                    errors.append(exc)
                    self.events.add('entry_confirmation_error', symbol=confirmations[future], kind=type(exc).__name__)
        if errors:
            raise errors[0]

    def confirm_open(self, opening, order, round_ms, size, timing, clock):
        symbol = opening.symbol
        if order is None:
            if self.writer.stop_file is not None and self.writer.stop_file.exists():
                self.events.add('stop_requested', symbol=symbol)
            else:
                self.events.add('missed_round', alert=True, round_ms=round_ms, reason='entry_deadline', symbol=symbol)
            return
        submitted_ms = timing['submitted_ms']
        order_id = str(order['id'])
        if order['status'] != 'finished':
            order = self.reader.confirm_order(order_id)
            if order is None:
                raise RuntimeError(f'{symbol} 市价单 {order_id} 尚未确认完成')
        self.events.add('open_order', symbol=symbol, id=order_id, text=order['text'], size=size,
                        fill_price=order['fill_price'], finish_as=order.get('finish_as'),
                        delay_seconds=None if submitted_ms is None else (submitted_ms - round_ms) / 1000)
        if Decimal(order['fill_price']) <= 0:
            return
        price = Decimal(order['fill_price'])
        difference = (price / Decimal(str(opening.price)) - 1) * opening.side * 10_000
        timing.update(fill_price=str(price), reference_open=opening.price, price_difference_per_10000=float(difference),
                      price_effect='adverse' if difference > 0 else 'favorable' if difference < 0 else 'flat')
        active = []
        record = None
        if submitted_ms is None:
            position = self.reader.positions().get(symbol)
            if position is None or position.side != opening.side:
                return  # The previously submitted order may already have exited.
            active = [t for t in self.reader.triggers() if t.symbol == symbol]
            record = self.ledger.active().get(symbol)
        record = record or Trade(symbol, round_ms, time_ms(order['finish_time']), order_id)
        self.events.add('opened' if submitted_ms is not None else 'reconciled_open',
                        alert=submitted_ms is not None, symbol=symbol, id=order_id,
                        fill_price=order['fill_price'])
        try:
            ensure_protection(symbol, opening.side, price, record, active, self, self.events,
                              lambda: opening.atr, newly_opened=submitted_ms is not None)
            if submitted_ms is not None:
                timing['protected_ms'] = clock()
        finally:
            fills = fill_report(self.reader.fills(order_id))
            self.events.add('open_fills', symbol=symbol, id=order_id, fills=fills)
            if fills:
                timing['first_fill_ms'] = fills['first_fill_ms']
                latest = self.ledger.active()[symbol]
                self.remember(replace(latest, opened_ms=fills['first_fill_ms']))


def ensure_protection(symbol, side, price, record, triggers, actions, events, atr, *, newly_opened=False):
    active = {t.kind: t.id for t in triggers if t.side == side}
    record = actions.remember(replace(record, tp_id=active.get('tp'), sl_id=active.get('sl')))
    missing = [kind for kind in ('sl', 'tp') if kind not in active]
    if missing:
        if not newly_opened:
            events.add('protection_missing', alert=True, symbol=symbol, kinds=missing)
        value = atr()
        for index, kind in enumerate(missing):
            try:
                record = actions.protect(symbol, side, price, record, kind, value)
            except Exception:
                if newly_opened:
                    events.add('protection_missing', alert=True, symbol=symbol, kinds=missing[index:])
                raise


def clean_flat(symbol, record, triggers, reader, actions, events):
    for trigger in triggers:
        actions.cancel(trigger)
    if record:
        fills = reader.closing_fill(symbol, record.opened_ms)
        events.add('closed', alert=True, symbol=symbol, opening_order_id=record.order_id, fills=fills)
        actions.clear(symbol)


def reconcile(now_ms, reader, actions, records, feed, events, positions, triggers):
    timed_out, pending = False, False
    grouped = {s: [t for t in triggers if t.symbol == s] for s in {t.symbol for t in triggers}}
    for symbol in sorted((records.keys() | grouped.keys()) - positions.keys()):
        clean_flat(symbol, records.get(symbol), grouped.get(symbol, []), reader, actions, events)
    for symbol, position in positions.items():
        record = records.get(symbol)
        if record is None:
            record = actions.remember(Trade(symbol, *reader.recover_open(position)))
            events.add('recovered_open', symbol=symbol, order_id=record.order_id, opened_ms=record.opened_ms)
        attached = grouped.get(symbol, [])
        if now_ms >= record.round_ms + HOLD_MS:
            timed_out = True
            if actions.close(position, record):
                clean_flat(symbol, record, attached, reader, actions, events)
                continue
            pending = True
        for trigger in attached:
            if trigger.side != position.side:
                actions.cancel(trigger)
        ensure_protection(symbol, position.side, position.entry_price, record, attached, actions, events,
                          partial(feed.atr_at, symbol, record.round_ms))
    return timed_out, pending
