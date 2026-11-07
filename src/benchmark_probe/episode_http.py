"""Per-origin persistent connections with the existing owned total-deadline pool.

One exchange per call; no implicit retry, redirect, cookies, or credentials in
argv/logs. The DeepSeek CONNECT route stays the existing verified local proxy.
"""
import io
import json
from copy import deepcopy
import time
import urllib.parse
from fyp_pilot.pooled_http import HTTPProcessPool
from fyp_pilot.deadline_http import DeadlineHTTPError


class BufferedResponse(io.BytesIO):
    def __init__(self, raw, status, headers):
        super().__init__(raw)
        self.status, self.headers = status, headers
    def getcode(self): return self.status


class EpisodeHTTPError(OSError):
    """Keep the sanitized owned-worker evidence without exposing a request/key."""
    def __init__(self, evidence):
        super().__init__('pooled_exchange_failed_without_retry')
        self.evidence = deepcopy(evidence)


class EpisodeHTTP:
    def __init__(self, record=None):
        self.record = record
        self.pools = {}

    def open(self, request, timeout=600):
        parsed = urllib.parse.urlsplit(request.full_url)
        proxy = 'http://127.0.0.1:7897' if parsed.hostname == 'api.deepseek.com' else None
        origin = (parsed.scheme, parsed.hostname, parsed.port, proxy)
        if origin not in self.pools:
            self.pools[origin] = HTTPProcessPool(1)
        secrets = []
        for name, value in request.header_items():
            if name.lower() == 'authorization':
                secrets.extend([value, value.rsplit(' ',1)[-1]])
        def redact(value):
            text = json.dumps(value,ensure_ascii=False)
            for secret in secrets:
                text = text.replace(secret,'[REDACTED]')
            return json.loads(text)
        started = time.monotonic()
        try:
            status, headers, raw, evidence = self.pools[origin].exchange(request,
                deadline=started+timeout, operation_timeout=timeout, max_bytes=16*1024*1024,
                redact=redact, https_proxy=proxy)
        except DeadlineHTTPError as exc:
            if self.record:
                self.record('http_pool_failure', {'origin':parsed.netloc,'endpoint':parsed.path,
                                                'evidence':exc.evidence})
            raise EpisodeHTTPError(exc.evidence) from None
        if self.record:
            self.record('http_pool_exchange',{'origin':parsed.netloc,'endpoint':parsed.path,
                                            'evidence':evidence})
        return BufferedResponse(raw,status,headers)

    def close(self):
        for pool in self.pools.values(): pool.close()
        self.pools.clear()

    def __enter__(self): return self
    def __exit__(self, *_): self.close()
