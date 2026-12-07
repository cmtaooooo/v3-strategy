"""Small JSON transport shared by the documented public and signed REST APIs."""
import json
from http.client import HTTPException
from urllib.error import HTTPError
from urllib.request import Request, urlopen


class HTTPStatus(RuntimeError):
    def __init__(self, method, service, status):
        super().__init__(f'{service} {method} HTTP {status}')
        self.status = status


class ConnectionFailure(RuntimeError):
    pass


def request_json(method, url, *, service, headers=None, body=None, timeout=12):
    request = Request(url, data=body, headers=headers or {}, method=method)
    try:
        with urlopen(request, timeout=timeout) as res:
            payload = res.read()
    except HTTPError as exc:
        raise HTTPStatus(method, service, exc.code) from None
    except (OSError, HTTPException):
        raise ConnectionFailure(f'{service} {method} 连接失败') from None
    if not payload:
        return None
    try:
        return json.loads(payload)
    except (ValueError, UnicodeError):
        raise RuntimeError(f'{service} {method} 返回无效数据') from None
