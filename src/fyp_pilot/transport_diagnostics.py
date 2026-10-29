"""Bounded private exception evidence; no request bodies or traceback locals."""
import http.client
import re
import ssl
import traceback
import urllib.error
import urllib.request


class ProvenNotSent(OSError):
    """Only the instrumented connection setup may create this evidence."""
    def __init__(self, cause):
        super().__init__('connection_setup_failed_before_http_request')
        self.original = cause


class DiagnosticHTTPSConnection(http.client.HTTPSConnection):
    def connect(self):
        # A fresh connection: application HTTP headers/body have not been sent.
        # Proxy CONNECT and TLS setup may occur, but not the paid API request.
        try:
            super().connect()
        except OSError as exc:
            raise ProvenNotSent(exc) from exc


class DiagnosticHTTPSHandler(urllib.request.HTTPSHandler):
    def https_open(self, request):
        return self.do_open(DiagnosticHTTPSConnection, request,
                            context=self._context)


def not_sent_evidence(exc):
    reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
    return isinstance(reason, ProvenNotSent)


def diagnostics(exc, *, redact, phase, elapsed, status_code):
    def safe(text):
        text = redact(str(text))
        text = re.sub(r'(?i)(?:bearer|basic)\s+[^\s\"\'<>]+', '[REDACTED_AUTH]', text)
        text = re.sub(r'(?i)((?:api[_-]?key|token|password|secret|cookie|authorization)\s*[:=]\s*)[^\s,;]+', r'\1[REDACTED]', text)
        text = re.sub(r'(https?://)[^/@\s]+:[^/@\s]+@', r'\1[REDACTED]@', text)
        text = re.sub(r'(https?://[^\s?]+)\?[^\s]+', r'\1?[REDACTED_QUERY]', text)
        return text[:2048]
    chain, seen, current = [], set(), exc
    while isinstance(current, BaseException) and id(current) not in seen and len(chain) < 8:
        seen.add(id(current))
        frames = traceback.extract_tb(current.__traceback__)[-12:]
        chain.append({'type':type(current).__module__+'.'+type(current).__name__,
                      'message':safe(current), 'errno':getattr(current, 'errno', None),
                      'frames':[{'file':safe(f.filename), 'line':f.lineno, 'function':safe(f.name)} for f in frames]})
        current = (getattr(current, 'original', None) or getattr(current, 'reason', None)
                   or current.__cause__ or current.__context__)
    reason=exc.reason if isinstance(exc,urllib.error.URLError) else exc
    permanent=isinstance(getattr(reason,'original',reason),ssl.SSLCertVerificationError)
    return {'permanent_connection_error':permanent, 'version':'transport-diagnostics-v1', 'phase':phase,
            'send_state':'not_sent' if not_sent_evidence(exc) else 'possibly_sent',
            'elapsed_seconds':elapsed, 'status_code':status_code, 'exception_chain':chain}
