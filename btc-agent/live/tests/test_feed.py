import itertools
import unittest
from collections import Counter
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from pandas.testing import assert_frame_equal
from engine.market_data import HOUR

from live.binance_feed import BinanceFeed, build_history
from live.decision import LOOKBACK, SYMBOLS
from live.transport import ConnectionFailure

ROUND = 1735689600000


class BinanceTape:
    def __init__(self, *, missing_premium=True):
        self.pages = []
        self.missing_premium = missing_premium

    def __call__(self, method, url, *, service, timeout=None):
        url = urlsplit(url)
        q = parse_qs(url.query)
        symbol = q['symbol'][0]
        start, end = int(q['startTime'][0]), int(q['endTime'][0])
        self.pages.append((symbol, start, end, url.path))
        for ts in range(start, end + 1, HOUR):
            if url.path.endswith('/klines'):
                if ts == ROUND:
                    yield [ts, '999']  # Deliberately no fields past open.
                elif ts != ROUND - 2 * HOUR or symbol != 'ETHUSDT':
                    yield [ts,'101','109','95','104','128',ts + HOUR - 1,'1163',42,'56','576','0']
            elif ts == ROUND:
                yield [ts]  # The running premium is only a timestamp watermark.
            elif not self.missing_premium or ts != ROUND - HOUR or symbol != 'BTCUSDT':
                yield [ts,'0','0','0',str(ts // HOUR % 24 / 10000),'0',ts + HOUR - 1]


class Clock:
    def __init__(self, ms):
        self.ms = ms
        self.sleeps = []

    def __call__(self):
        return self.ms

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.ms += round(seconds * 1000)


class CloseTape(BinanceTape):
    def __init__(self, clock, *, ready=None, late=None):
        super().__init__(missing_premium=False)
        self.clock = clock
        self.ready = ready or {}
        self.late = late
        self.tail_queries = []

    def __call__(self, method, url, *, service, timeout=None):
        parsed = urlsplit(url)
        q = parse_qs(parsed.query)
        if q['startTime'] != [str(ROUND - HOUR)]:
            yield from super().__call__(method, url, service=service)
            return
        endpoint = parsed.path.rsplit('/', 1)[-1]
        key = q['symbol'][0], endpoint
        assert 0 < timeout <= min(2, (ROUND + 20_000 - self.clock()) / 1000)
        self.tail_queries.append((key, self.clock(), q))
        for row in super().__call__(method, url, service=service):
            mode = self.ready.get(key)
            if mode and self.clock() < mode[0]:
                # Previous metadata alone is not a watermark. In separate cases the
                # endpoint may be unreachable or show a stale close with a new bar.
                if mode[1] == 'connection':
                    raise ConnectionFailure('test timeout')
                if mode[1] == 'no_watermark' and row[0] == ROUND:
                    continue
                if mode[1] == 'bad_close_time' and row[0] == ROUND - HOUR:
                    row[6] -= 1
                if mode[1] == 'bad_open' and row[0] == ROUND:
                    row[1] = '0'
            if self.late == key and self.clock() == ROUND + 1000 and row[0] == ROUND:
                self.clock.ms = ROUND + 20_000
            yield row


class FeedTests(unittest.TestCase):
    def test_paging_closed_fields_missing_hours_and_premium(self):
        tape = BinanceTape()
        data = BinanceFeed(tape).snapshot(ROUND)
        self.assertEqual(tuple(data.frames), SYMBOLS)
        self.assertEqual(len(data.frames['BTCUSDT']), LOOKBACK // HOUR)
        self.assertEqual(data.reference_opens['BTCUSDT'], 999.0)
        last = data.frames['BTCUSDT'].iloc[-1]
        self.assertEqual((last.ts, last.close_ts, last.close, last.taker_buy_volume), (ROUND-HOUR, ROUND, 104., 56.))
        self.assertEqual(data.gaps['ETHUSDT']['hourly_ms'], [ROUND - 2 * HOUR])
        self.assertTrue(data.gaps['BTCUSDT']['premium_window_missing'])
        self.assertAlmostEqual(data.premium['ETHUSDT'], 0.00115)
        requests = sorted((start, end) for s,start,end,path in tape.pages if s == 'BTCUSDT' and path.endswith('/klines'))
        self.assertEqual(len(requests), 5)
        self.assertTrue(all(a[1] + 1 == b[0] for a,b in itertools.pairwise(requests)))
        self.assertEqual(requests[-1][1], ROUND + HOUR - 1)

    def test_prefetch_and_two_row_completion_match_fresh_snapshot(self):
        clock = Clock(ROUND - 1500)
        late = {
            ('BTCUSDT', 'klines'): (ROUND + 2000, 'no_watermark'),
            ('BTCUSDT', 'premiumIndexKlines'): (ROUND + 3000, 'bad_close_time'),
            ('ETHUSDT', 'klines'): (ROUND + 1000, 'bad_open'),
            ('ETHUSDT', 'premiumIndexKlines'): (ROUND + 1000, 'connection'),
        }
        tape = CloseTape(clock, ready=late)
        feed = BinanceFeed(tape)
        prepared = feed.prefetch(ROUND)
        self.assertEqual(len(tape.pages), len(SYMBOLS) * 10)
        self.assertEqual(tape.tail_queries, [])
        for symbol in SYMBOLS:
            for endpoint, start in (('klines', ROUND - LOOKBACK), ('premiumIndexKlines', ROUND - LOOKBACK - 24 * HOUR)):
                pages = sorted((left, right) for sym, left, right, path in tape.pages
                               if sym == symbol and path.endswith('/' + endpoint))
                self.assertEqual((pages[0][0], pages[-1][1]), (start, ROUND - HOUR - 1))
                self.assertTrue(all(a[1] + 1 == b[0] for a, b in itertools.pairwise(pages)))

        def rebuild(*args):
            clock.ms += 150
            return build_history(*args)

        with patch('live.binance_feed.build_history', side_effect=rebuild):
            actual, collected = feed.complete(ROUND, prepared, clock=clock, sleep=clock.sleep)
        self.assertEqual(collected, ROUND + 3000)
        self.assertEqual(clock(), ROUND + 3150)
        self.assertEqual(clock.sleeps, [1.5, 1, 1, 1])
        counts = Counter(key for key, _, _ in tape.tail_queries)
        self.assertEqual(len(counts), len(SYMBOLS) * 2)
        self.assertEqual(counts, {k: (late[k][0] - ROUND) // 1000 + 1 if k in late else 1 for k in counts})
        for _, requested, q in tape.tail_queries:
            self.assertGreaterEqual(requested, ROUND)
            self.assertEqual(q['limit'], ['2'])
            self.assertEqual(q['startTime'], [str(ROUND - HOUR)])
            self.assertEqual(q['endTime'], [str(ROUND + HOUR - 1)])

        full = BinanceFeed(BinanceTape(missing_premium=False)).snapshot(ROUND)
        self.assertEqual(actual.gaps, full.gaps)
        self.assertEqual(actual.reference_opens, full.reference_opens)
        self.assertEqual(actual.premium, full.premium)
        self.assertEqual(tuple(actual.frames), SYMBOLS)
        for symbol in SYMBOLS:
            assert_frame_equal(actual.frames[symbol], full.frames[symbol], check_exact=True)

    def test_missing_watermark_at_deadline_does_not_complete(self):
        clock = Clock(ROUND)
        missing = ('BTCUSDT', 'premiumIndexKlines')
        tape = CloseTape(clock, ready={missing: (ROUND + 20_000, 'no_watermark')})
        feed = BinanceFeed(tape)
        prepared = feed.prefetch(ROUND)
        self.assertEqual(feed.complete(ROUND, prepared, clock=clock, sleep=clock.sleep), (None, None))
        self.assertEqual(clock(), ROUND + 20_000)
        attempts = Counter(key for key, _, _ in tape.tail_queries)
        self.assertEqual(len(attempts), len(SYMBOLS) * 2)
        self.assertEqual(attempts.pop(missing), 20)
        self.assertTrue(all(count == 1 for count in attempts.values()))
        self.assertTrue(all(requested < ROUND + 20_000 for _, requested, _ in tape.tail_queries))

    def test_response_arriving_at_deadline_does_not_complete(self):
        clock = Clock(ROUND)
        key = ('BTCUSDT', 'klines')
        tape = CloseTape(clock, ready={key: (ROUND + 1000, 'no_watermark')}, late=key)
        feed = BinanceFeed(tape)
        prepared = feed.prefetch(ROUND)
        self.assertEqual(feed.complete(ROUND, prepared, clock=clock, sleep=clock.sleep), (None, None))
        self.assertEqual(Counter(k for k, _, _ in tape.tail_queries)[key], 2)
