"""One JSON line per round. Bark delivery never exposes its secret URL."""
import json
import math
from urllib.parse import quote, urlencode

from live.transport import request_json


def safe(value):
    if isinstance(value, dict):
        return {k: safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def read_log(path):
    if path.exists():
        with path.open() as source:
            for line in source:
                yield json.loads(line)


def append_log(path, row):
    text = json.dumps(safe(row), ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    with path.open('a') as dest:
        dest.write(text + '\n')
    print(text, flush=True)


class Bark:
    def __init__(self, url, request=request_json):
        self.url, self.request = url, request

    def notify(self, event, data):
        if self.url:
            # Bark documents /device-key/title/body, with the path components URL-encoded.
            body = quote(json.dumps(safe(data), ensure_ascii=False), safe='')
            query = urlencode({'group': 'V3'})
            result = self.request('GET', f'{self.url.rstrip("/")}/{quote("V3 " + event, safe="")}/{body}?{query}',
                                  service='Bark')
            if result['code'] != 200:
                raise RuntimeError('Bark 未确认送达')


class Events:
    def __init__(self, bark):
        self.bark = bark
        self.items = [] if bark.url else [{'event': 'bark_disabled'}]
        self.pending = []

    def add(self, event, *, alert=False, **data):
        self.items.append({'event': event, **data})
        if alert:
            self.pending.append((event, data))

    def dispatch(self):
        for event, data in self.pending:
            try:
                self.bark.notify(event, data)
            except (RuntimeError, OSError, ValueError, TypeError, KeyError) as exc:
                # This external notification is optional. Record the failure without blocking a close
                # or logging the request URL (the URL itself is the credential).
                self.items.append({'event': 'bark_delivery_error', 'type': type(exc).__name__})
        self.pending.clear()
