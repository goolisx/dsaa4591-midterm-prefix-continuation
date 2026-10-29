"""Bounded, non-streaming OpenRouter HTTP with a durable dollar ledger.

No implicit retries and no prompt/key logging. The ledger's outstanding holds
survive process death; an ambiguous response never releases a hold. The caller
must use one shared ledger for *all* paid calls. This is a client spending guard,
not an account-wide provider limit (other clients can still spend credits).

Prices are USD per million tokens. Input reservations count the entire encoded
request's UTF-8 bytes plus framing overhead, not a local-model token estimate.
This conservative text-token bound is an engineering assumption, not a guarantee
about an undocumented provider tokenizer; observed violations freeze the ledger.
Only text requests and token-priced inference are supported. No paid plugins,
image/audio inputs, automatic model fallback, streaming, or server-side tools.

API references (checked 2026-10-21):
https://openrouter.ai/docs/api/api-reference/alphadecisions/submit-a-decisions-request
https://openrouter.ai/docs/guides/community/jev
https://openrouter.ai/api/v1/models?output_modalities=decisions
"""
from __future__ import annotations

import contextlib
from copy import deepcopy
import fcntl
import hashlib
import json
import os
import socket
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Callable, Mapping


CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
DECISIONS_URL = "https://openrouter.ai/api/alpha/decisions"
GENERATION_URL = "https://openrouter.ai/api/v1/generation"
MILLION = Decimal(1_000_000)
DEFAULT_INPUT_OVERHEAD = 4096
MAX_RESPONSE_BYTES = 16 * 1024 * 1024


def _money(value: Any) -> Decimal:
    if isinstance(value, bool):
        raise ValueError("Expected a nonnegative finite monetary amount")
    try:
        amount = Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError):
        raise ValueError("Expected a nonnegative finite monetary amount") from None
    if not amount.is_finite() or amount < 0:
        raise ValueError("Expected a nonnegative finite monetary amount")
    return amount


def _count(value: Any) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("Expected a nonnegative integer token count")
    return value


def _json_bytes(value: Any) -> bytes:
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True,
                          separators=(",", ":"), allow_nan=False).encode("utf-8")
    except (TypeError, ValueError, UnicodeError):
        raise ValueError("Request must be finite UTF-8 JSON") from None


@dataclass(frozen=True)
class TokenPricing:
    input_per_million: Decimal
    output_per_million: Decimal

    def __post_init__(self) -> None:
        object.__setattr__(self, "input_per_million", _money(self.input_per_million))
        object.__setattr__(self, "output_per_million", _money(self.output_per_million))

    def cost(self, input_tokens: int, output_tokens: int) -> Decimal:
        return (self.input_per_million * _count(input_tokens) +
                self.output_per_million * _count(output_tokens)) / MILLION


# Catalog price, not an assumption of equal input/output pricing.
JEV_PRICING = TokenPricing(Decimal("0.042"), Decimal("0"))
# Standard-tier short-context rates; GPT-5.5 has a higher >272k input tier.
GPT55_PRICING = TokenPricing(Decimal("5"), Decimal("30"))
GPT54_MINI_PRICING = TokenPricing(Decimal("0.75"), Decimal("4.5"))


class TransportError(RuntimeError):
    """Generic string plus redacted diagnostics intended only for private logs.

    ``response`` can contain provider error context; it must not enter agent
    prompts or public reports. Authentication values are removed by the client.
    """
    def __init__(self, code: str, *, reservation_id: str | None = None,
                 status_code: int | None = None, timed_out: bool = False,
                 charge_unknown: bool = False, usage: dict | None = None,
                 cost_usd: str | None = None, provider_error: dict | None = None,
                 response: dict | None = None, response_headers: dict | None = None,
                 recovery_attempt_ids: list | None = None,
                 unresolved_prior_reservation_ids: list | None = None, diagnostics: dict | None = None):
        super().__init__(code)
        self.diagnostics = diagnostics or {}
        self.code = code
        self.reservation_id = reservation_id
        self.status_code = status_code
        self.timed_out = timed_out
        self.charge_unknown = charge_unknown
        self.usage = usage or {}
        self.cost_usd = cost_usd
        self.provider_error = provider_error or {}
        self.response = response
        self.response_headers = response_headers or {}
        self.recovery_attempt_ids = recovery_attempt_ids or []
        self.unresolved_prior_reservation_ids = unresolved_prior_reservation_ids or []


class CostLimitExceeded(TransportError):
    pass


class CostLedger:
    """Atomic JSON state guarded by a separate flock file (Unix platforms).

    All monetary values are decimal strings. Reopening cannot reset historical
    limits, outstanding estimates, or a freeze. Explicit accounting-only policy
    records costs and unresolved estimates without financial admission limits;
    the historical fields are retained as evidence, not enforced by that policy.
    """
    def __init__(self, path: str | Path, limit_usd: Any = "4.50", *, budget_policy="bounded-v1", cache_reads=False):
        if budget_policy not in {"bounded-v1", "accounting-only-v1"}:
            raise ValueError("invalid_budget_policy")
        self.budget_policy = budget_policy
        self.accounting_only = budget_policy == "accounting-only-v1"
        self.cache_reads = cache_reads
        self._cache = self._cache_stamp = self._cache_totals = None
        self.path = Path(path)
        self.lock_path = self.path.with_name(self.path.name + ".lock")
        self.limit = _money(limit_usd)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._locked():
            if self.path.exists():
                self._load()
            else:
                self._save({"version": 1, "limit_usd": str(self.limit),
                            "frozen": False, "reservations": {}})

    @contextlib.contextmanager
    def _locked(self):
        fd = os.open(self.lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            os.fchmod(fd, 0o600)
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

    def _load(self) -> dict:
        if self.cache_reads and self._cache_stamp == self._stamp():
            # Only the row being changed is copied by the mutation methods.
            return {**self._cache, "reservations": dict(self._cache["reservations"])}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if data["version"] != 1 or _money(data["limit_usd"]) != self.limit:
                raise ValueError
            if type(data["frozen"]) is not bool or not isinstance(data["reservations"], dict):
                raise ValueError
            for row in data["reservations"].values():
                _money(row["reserved_usd"])
                if row["status"] not in {"reserved", "unknown", "settled"}:
                    raise ValueError
                if row["status"] == "settled":
                    _money(row["cost_usd"])
        except (OSError, ValueError, TypeError, KeyError):
            raise TransportError("ledger_invalid_or_limit_mismatch") from None
        if self.cache_reads:
            self._cache, self._cache_stamp = data, self._stamp()
            self._cache_totals = self._totals(data)
            return {**data, "reservations": dict(data["reservations"])}
        return data

    def _stamp(self):
        s = self.path.stat()
        return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns

    def _save(self, data: dict) -> None:
        prior = self._cache
        totals = self._cache_totals
        # Failed writes must never leave an uncommitted in-memory state visible.
        self._cache = self._cache_stamp = self._cache_totals = None
        fd, name = tempfile.mkstemp(prefix=self.path.name + ".", dir=self.path.parent)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(_json_bytes(data))
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(name, self.path)
            dir_fd = os.open(self.path.parent, os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        finally:
            if os.path.exists(name):
                os.unlink(name)
        if self.cache_reads:
            if prior is not None and totals is not None:
                spent, held = totals
                for key in prior["reservations"].keys() | data["reservations"].keys():
                    before, after = prior["reservations"].get(key), data["reservations"].get(key)
                    if before is after:
                        continue
                    for row, sign in ((before, -1), (after, 1)):
                        if row is None: continue
                        if row["status"] == "settled": spent += sign * _money(row["cost_usd"])
                        else: held += sign * _money(row["reserved_usd"])
                totals = spent, held
            else:
                totals = self._totals(data)
            self._cache, self._cache_stamp, self._cache_totals = data, self._stamp(), totals

    @staticmethod
    def _totals(data: dict) -> tuple[Decimal, Decimal]:
        spent = sum((_money(row["cost_usd"]) for row in data["reservations"].values()
                     if row["status"] == "settled"), Decimal(0))
        held = sum((_money(row["reserved_usd"]) for row in data["reservations"].values()
                    if row["status"] != "settled"), Decimal(0))
        return spent, held

    def snapshot(self) -> dict:
        with self._locked():
            data = self._load()
            spent, held = self._cache_totals if self.cache_reads else self._totals(data)
            return {**(deepcopy(data) if self.cache_reads else data), "budget_policy": self.budget_policy,
                    "financial_admission_enforced": not self.accounting_only,
                    "spent_usd": str(spent), "held_usd": str(held),
                    "available_usd": str(max(Decimal(0), self.limit - spent - held))}

    def reservation_subset(self, ids):
        """Exact rows under the original file lock, without a full snapshot."""
        with self._locked():
            data = self._load()
            return {key: deepcopy(data['reservations'][key]) for key in ids if key in data['reservations']}

    def reserve(self, cost_usd: Any, *, endpoint: str,
                payload_sha256: str | None = None) -> str:
        amount = _money(cost_usd)
        if endpoint not in {"chat", "decisions"}:
            raise ValueError("Unknown endpoint type")
        if payload_sha256 is not None and (len(payload_sha256) != 64 or
                any(c not in "0123456789abcdef" for c in payload_sha256)):
            raise ValueError("Invalid payload hash")
        with self._locked():
            data = self._load()
            spent, held = ((Decimal(0), Decimal(0)) if self.accounting_only else
                           self._cache_totals if self.cache_reads else self._totals(data))
            if not self.accounting_only and (data["frozen"] or spent + held + amount > self.limit):
                raise CostLimitExceeded("cost_limit_before_call")
            reservation_id = uuid.uuid4().hex
            data["reservations"][reservation_id] = {
                "reserved_usd": str(amount), "status": "reserved", "endpoint": endpoint,
                "payload_sha256": payload_sha256, "created_unix_s": time.time(),
            }
            if self.accounting_only:
                data["reservations"][reservation_id]["budget_policy"] = self.budget_policy
            self._save(data)
            return reservation_id

    def mark_unknown(self, reservation_id: str) -> None:
        with self._locked():
            data = self._load()
            row = data["reservations"][reservation_id] = dict(data["reservations"][reservation_id])
            if row["status"] != "settled":
                row["status"] = "unknown"
                self._save(data)

    def confirm_not_sent(self, reservation_id):
        """Resolve only the current reserved attempt with positive pre-send proof."""
        with self._locked():
            data = self._load()
            row = data["reservations"][reservation_id] = dict(data["reservations"][reservation_id])
            if row["status"] != "reserved":
                raise TransportError("not_sent_requires_reserved_attempt")
            row.update(status="settled", cost_usd="0", usage={},
                       cost_source="instrumented_connection_not_sent", settled_unix_s=time.time())
            self._save(data)

    def settle(self, reservation_id: str, cost_usd: Any, *, usage: dict,
               source: str, bound_violated: bool = False) -> None:
        amount = _money(cost_usd)
        if source not in {"server_cost", "usage_at_list_price"}:
            raise ValueError("Invalid cost source")
        # Do not let free-form provider usage data enter the persistent ledger.
        safe_usage = {k: _count(v) for k, v in usage.items()
                      if k in {"input_tokens", "output_tokens"}}
        with self._locked():
            data = self._load()
            row = data["reservations"][reservation_id] = dict(data["reservations"][reservation_id])
            if row["status"] == "settled":
                raise TransportError("reservation_already_settled", reservation_id=reservation_id)
            overrun = amount > _money(row["reserved_usd"]) or bound_violated
            row.update(status="settled", cost_usd=str(amount), usage=safe_usage,
                       cost_source=source, settled_unix_s=time.time())
            if overrun and not self.accounting_only:
                data["frozen"] = True
            if self.accounting_only:
                row["estimate_exceeded"] = overrun
            self._save(data)
        if overrun and not self.accounting_only:
            raise CostLimitExceeded("reservation_bound_exceeded", reservation_id=reservation_id,
                                    usage=safe_usage, cost_usd=str(amount))


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # Never forward a bearer credential to a redirected endpoint.
        return None


class OpenRouterClient:
    def __init__(self, *, ledger: CostLedger, api_key: str | None = None,
                 timeout_s: float = 120, input_overhead_tokens: int = DEFAULT_INPUT_OVERHEAD,
                 opener: Callable | None = None, diagnose_connection: bool = False):
        key = api_key if api_key is not None else os.environ.get("OPENROUTER_API_KEY")
        if not isinstance(key, str) or not key.strip() or "\n" in key or "\r" in key:
            raise ValueError("OPENROUTER_API_KEY is missing or invalid")
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        self._key = key
        self.ledger = ledger
        self.timeout_s = timeout_s
        self.io_deadline_monotonic = None  # Opt-in v4; old frozen behavior stays unchanged.
        self.reconcile_decision_document = False  # Opt-in v5, one read-only lookup.
        self.readonly_reconciliation_wait = False  # Explicit wait policy only; never POST replay.
        self.decision_delivery_policy = 'verified-billing-v1'
        self.deferred_billing = None
        self.request_session_id = None  # Observability only, never an idempotency claim.
        self.http_exchange = None  # Opt-in reusable owned process pool.
        self.input_overhead_tokens = _count(input_overhead_tokens)
        if self.input_overhead_tokens < DEFAULT_INPUT_OVERHEAD:
            raise ValueError("Input overhead may only be increased")
        from fyp_pilot.transport_diagnostics import DiagnosticHTTPSHandler
        handlers = [_NoRedirect()] + ([DiagnosticHTTPSHandler()] if diagnose_connection else [])
        self._open = opener or urllib.request.build_opener(*handlers).open

    def input_bound(self, payload: Mapping) -> int:
        """Dollar-reservation bound; not the experiment's tokenizer context cap."""
        return len(_json_bytes(payload)) + self.input_overhead_tokens

    def _redact_error(self, value: Any) -> Any:
        """Remove this exact credential, including inside provider message text."""
        credential_fields = {"authorization", "proxy-authorization", "api_key", "apikey",
                             "x-api-key", "access_token", "refresh_token", "client_secret",
                             "password", "cookie", "set-cookie"}
        if isinstance(value, str):
            return value.replace(self._key, "[REDACTED]")
        if isinstance(value, dict):
            return {str(k).replace(self._key, "[REDACTED]"):
                    ("[REDACTED]" if str(k).lower() in credential_fields else self._redact_error(v))
                    for k, v in value.items()}
        if isinstance(value, list):
            return [self._redact_error(v) for v in value]
        return value

    def _error_details(self, parsed: Any, raw: bytes) -> tuple[dict, dict]:
        if len(raw) > MAX_RESPONSE_BYTES:
            safe = {"body_omitted": "response_exceeded_size_limit"}
        elif isinstance(parsed, dict):
            safe = self._redact_error(parsed)
        else:
            text = self._redact_error(raw.decode("utf-8", errors="replace"))
            safe = {"body_text": text[:16384], "body_text_truncated": len(text) > 16384}
        source = safe.get("error")
        source = source if isinstance(source, dict) else safe
        details = {}
        code = source.get("code")
        if type(code) is int:
            details["code"] = code
        elif isinstance(code, str):
            details["code"] = code[:128]
        message = source.get("message", safe.get("body_text"))
        if isinstance(message, str):
            details["message"] = message[:2048]
        return details, safe

    @staticmethod
    def _text_only(value: Any) -> None:
        if isinstance(value, dict):
            # A schema may itself have a property named "type", whose value is
            # another schema object or a union list, rather than a content tag.
            content_type = value.get("type")
            if isinstance(content_type, str) and content_type in {
                    "image_url", "input_image", "input_audio", "video_url",
                    "audio", "file", "input_file"}:
                raise ValueError("Only text inputs are priced by this client")
            for child in value.values():
                OpenRouterClient._text_only(child)
        elif isinstance(value, list):
            for child in value:
                OpenRouterClient._text_only(child)

    def chat(self, payload: Mapping, *, pricing: TokenPricing,
             max_output_tokens: int, max_input_tokens: int | None = None) -> dict:
        body = dict(payload)
        if not isinstance(body.get("model"), str) or not body["model"] or not isinstance(body.get("messages"), list):
            raise ValueError("chat requires one model and a messages list")
        forbidden = {"plugins", "models", "route", "transforms", "web_search_options",
                     "audio", "modalities", "prediction", "service_tier", "preset"}
        if (forbidden & body.keys() or body.get("stream", False) or body.get("n", 1) != 1
                or ":" in body["model"] or "@" in body["model"]):
            raise ValueError("Unsupported unbounded or additionally priced request option")
        for tool in body.get("tools", []):
            if not isinstance(tool, dict) or tool.get("type") != "function":
                raise ValueError("Only client-side function tool schemas are supported")
        self._text_only(body)
        limit = _count(max_output_tokens)
        if limit == 0:
            raise ValueError("max_output_tokens must be positive")
        for key in ("max_tokens", "max_completion_tokens"):
            if key in body and body[key] != limit:
                raise ValueError("Conflicting output cap")
        body.pop("max_completion_tokens", None)
        body["max_tokens"] = limit
        body["stream"] = False
        # Avoid silently using providers that ignore the requested output cap.
        provider = dict(body.get("provider", {}))
        if "order" not in provider and body["model"].startswith("openai/"):
            provider["order"] = ["openai"]
        order = provider.get("order")
        if (not isinstance(order, list) or len(order) != 1 or
                not isinstance(order[0], str) or not order[0]):
            raise ValueError("Specify exactly one provider slug")
        if "only" in provider and provider["only"] != order:
            raise ValueError("Conflicting provider allowlist")
        provider["only"] = order
        provider["require_parameters"] = True
        provider["allow_fallbacks"] = False
        # OpenRouter's max_price uses USD / million tokens, not USD / token.
        provider["max_price"] = {"prompt": float(pricing.input_per_million),
                                 "completion": float(pricing.output_per_million),
                                 "request": 0}
        body["provider"] = provider
        return self._post("chat", body, pricing, limit, max_input_tokens)

    def decide(self, payload: Mapping, *, pricing: TokenPricing = JEV_PRICING,
               max_input_tokens: int | None = None) -> dict:
        body = dict(payload)
        # The official Decisions API does not advertise max_tokens/sampling args.
        if set(body) != {"model", "state", "questions"} or body["model"] != "typesafe/jev-1.14":
            raise ValueError("Expected the frozen Jev model and Decisions request fields")
        questions = body["questions"]
        if not isinstance(questions, dict) or not questions:
            raise ValueError("questions must be a nonempty object")
        for question in questions.values():
            if (not isinstance(question, dict) or question.get("type") != "choice" or
                    not isinstance(question.get("criteria"), dict) or
                    not 2 <= len(question["criteria"]) <= 255 or
                    not all(isinstance(k, str) and isinstance(v, str)
                            for k, v in question["criteria"].items())):
                raise ValueError("Only bounded choice questions are supported")
        if pricing.output_per_million != 0:
            raise ValueError("Uncapped Decisions output must have zero output price")
        self._text_only(body)
        return self._post("decisions", body, pricing, 0, max_input_tokens)

    @staticmethod
    def _usage(response: dict, pricing: TokenPricing) -> tuple[dict, Decimal, str]:
        raw = response.get("usage")
        if not isinstance(raw, dict):
            raise ValueError("Missing usage")
        inp = raw.get("input_tokens", raw.get("prompt_tokens"))
        out = raw.get("output_tokens", raw.get("completion_tokens"))
        usage = {} if inp is None and out is None else {
            "input_tokens": _count(inp), "output_tokens": _count(out)}
        if raw.get("cost") is not None:
            return usage, _money(raw["cost"]), "server_cost"
        if not usage:
            raise ValueError("Missing cost and token usage")
        return usage, pricing.cost(inp, out), "usage_at_list_price"

    def _reconcile_document(self, error, body):
        from fyp_pilot.deadline_http import exchange,DeadlineHTTPError
        from fyp_pilot.response_reconciliation import decision_candidate,verify_generation
        candidate=decision_candidate(error.raw,body) if error.status==200 else None
        if candidate is None:raise error
        network_types={'http.client.IncompleteRead','http.client.RemoteDisconnected',
                       'builtins.ConnectionResetError','builtins.ConnectionAbortedError',
                       'ssl.SSLEOFError','ssl.SSLZeroReturnError',
                       'aiohttp.client_exceptions.ClientPayloadError',
                       'aiohttp.client_exceptions.ServerDisconnectedError',
                       'aiohttp.client_exceptions.ClientConnectionResetError'}
        if not error.timed_out and not any(x.get('type') in network_types for x in error.evidence.get('exception_chain',[])):
            raise error  # Do not hide a local implementation failure behind lookup.
        evidence=error.evidence
        evidence['provider_generation_id']=self._redact_error(candidate['id'])
        evidence['provider_name']=self._redact_error(candidate['provider'])
        evidence['candidate_usage']=candidate['usage']
        if self.decision_delivery_policy=='validated-document-v1':
            if not getattr(self.ledger,'accounting_only',False) or self.deferred_billing is None:
                raise ValueError('deferred_delivery_requires_accounting_only_and_durable_verifier')
            if not evidence.get('process_reaped'):
                raise error
            evidence.update(completion_source='validated_complete_json_deferred_billing',
                            http_framing_completed=False,
                            response_sha256=hashlib.sha256(error.raw).hexdigest(),
                            billing_status='pending_verification')
            return error.status,error.headers,error.raw,evidence
        lookup={'method':'GET','generation_id':self._redact_error(candidate['id']),
                'status':'not_started','inference_resends':0}
        evidence['readonly_reconciliation']=lookup
        # All network activity, including the read-only lookup, shares the
        # original monotonic deadline. Closing/reaping precedes this GET.
        deadline=min(self.io_deadline_monotonic,time.monotonic()+(30 if self.readonly_reconciliation_wait else 10))
        if deadline-time.monotonic()<.25:
            lookup['status']='deadline_exhausted';raise error
        req=urllib.request.Request(GENERATION_URL+'?'+urllib.parse.urlencode({'id':candidate['id']}),
            method='GET',headers={'Authorization':'Bearer '+self._key,'Accept':'application/json'})
        start=time.monotonic()
        lookup['attempts']=[]
        for delay in ((0,1,2,4,8,8) if self.readonly_reconciliation_wait else (0,)):
            if deadline-time.monotonic()<delay+.25:
                lookup['status']='deadline_exhausted';break
            if delay:time.sleep(delay)
            attempt={'number':len(lookup['attempts'])+1,'wait_before_s':delay,'method':'GET'}
            lookup['attempts'].append(attempt);retryable=False
            try:
                status,headers,raw,io=exchange(req,deadline=min(deadline,time.monotonic()+10),operation_timeout=10,
                    max_bytes=131072,redact=self._redact_error)
                attempt.update(http_status=status,response_headers=headers,io=io,
                               response_sha256=hashlib.sha256(raw).hexdigest())
                lookup.update({k:v for k,v in attempt.items() if k not in {'number','wait_before_s','method'}})
                retryable=status in {404,429,503,529}
                if status!=200:raise ValueError('generation_lookup_non_200')
                record=verify_generation(candidate,raw)
                lookup.update(status='verified',record=self._redact_error(record))
                lookup.pop('error',None);lookup.pop('error_type',None)
                break
            except Exception as exc:
                attempt.update(error_type=type(exc).__name__,error=self._redact_error(str(exc)))
                lookup.update(status='failed',error_type=type(exc).__name__,error=attempt['error'])
                if isinstance(exc,DeadlineHTTPError):
                    attempt['io']=lookup['io']=exc.evidence;retryable=True
                if not retryable:break
        lookup['elapsed_s']=time.monotonic()-start
        if lookup['status']!='verified':raise error from None
        evidence['completion_source']='complete_json_and_verified_generation_receipt'
        evidence['http_framing_completed']=False
        return error.status,error.headers,error.raw,evidence

    def _post(self, endpoint: str, body: dict, pricing: TokenPricing,
              output_bound: int, max_input_tokens: int | None) -> dict:
        preparation_start = time.monotonic()
        encoded = _json_bytes(body)
        required_bound = (len(encoded)+self.input_overhead_tokens if getattr(self.ledger,'efficient_serialization',False)
                          else self.input_bound(body))
        input_bound = required_bound if max_input_tokens is None else _count(max_input_tokens)
        if input_bound < required_bound and not getattr(self.ledger, 'accounting_only', False):
            raise ValueError("Input bound is below full UTF-8 JSON plus framing overhead")
        if getattr(self.ledger, 'accounting_only', False):
            input_bound = max(input_bound, required_bound)  # Estimate only; no admission veto.
        if (body["model"] == "openai/gpt-5.5" and input_bound > 272_000 and
                (pricing.input_per_million < 10 or pricing.output_per_million < 45)):
            raise ValueError("Input bound requires the GPT-5.5 long-context price tier")
        reservation = self.ledger.reserve(pricing.cost(input_bound, output_bound),
                                          endpoint=endpoint,
                                          payload_sha256=hashlib.sha256(encoded).hexdigest())
        request = urllib.request.Request(CHAT_URL if endpoint == "chat" else DECISIONS_URL,
                                         data=encoded, method="POST", headers={
                                             "Authorization": "Bearer " + self._key,
                                             "Content-Type": "application/json",
                                             "Accept": "application/json"})
        if self.request_session_id:
            request.add_header('X-Session-Id',self.request_session_id)
        start = time.monotonic()
        io_evidence = {}
        status = None
        response_headers = {}
        raw, parsed = b"", None
        phase = "connect_or_send"
        try:
            if self.io_deadline_monotonic is not None:
                from fyp_pilot.deadline_http import exchange,DeadlineHTTPError
                try:
                    status,response_headers,raw,io_evidence = (self.http_exchange or exchange)(request,
                        deadline=self.io_deadline_monotonic,operation_timeout=self.timeout_s,
                        max_bytes=MAX_RESPONSE_BYTES,redact=self._redact_error,
                        json_document_grace_s=.5 if endpoint=='decisions' and self.reconcile_decision_document else 0)
                except DeadlineHTTPError as error:
                    if endpoint!='decisions' or not self.reconcile_decision_document:raise
                    status,response_headers,raw,io_evidence=self._reconcile_document(error,body)
            else:
                try:
                    response = self._open(request, timeout=self.timeout_s)
                except urllib.error.HTTPError as exc:
                    response = exc  # A billed error may still report numeric usage.
                with response:
                    status = getattr(response, "status", None) or getattr(response, "code", 200)
                    headers = getattr(response, "headers", None)
                    if headers:
                        for name in ("retry-after", "retry-after-ms", "x-request-id", "request-id",
                                     "x-typesafe-request-id", "x-openrouter-request-id"):
                            value = headers.get(name)
                            if isinstance(value, str):
                                response_headers[name] = self._redact_error(value.replace("\r", "").replace("\n", "")[:256])
                    phase = "read_response"
                    raw = response.read(MAX_RESPONSE_BYTES + 1)
            if len(raw) > MAX_RESPONSE_BYTES:
                raise ValueError("Oversized response")
            phase = "parse_response"
            parse_start=time.monotonic()
            parsed = json.loads(raw)
            if not isinstance(parsed, dict):
                raise ValueError("Response must be a JSON object")
            usage, cost, source = self._usage(parsed, pricing)
            parse_seconds=time.monotonic()-parse_start
        except Exception as exc:
            from fyp_pilot.transport_diagnostics import diagnostics, not_sent_evidence
            from fyp_pilot.deadline_http import DeadlineHTTPError
            if isinstance(exc,DeadlineHTTPError):
                evidence=exc.evidence;status=exc.status;response_headers=exc.headers
                unsent=evidence['send_state']=='not_sent'
            else:
                evidence = diagnostics(exc, redact=self._redact_error, phase=phase,
                                       elapsed=time.monotonic()-start, status_code=status)
                if io_evidence:
                    evidence['io']=io_evidence
                    evidence['partial_body_text']=self._redact_error(raw[:65536].decode('utf-8',errors='replace'))
                    evidence['partial_body_truncated']=len(raw)>65536
                unsent = not_sent_evidence(exc)
            evidence['preparation_and_reservation_s']=start-preparation_start
            if self.request_session_id:evidence['request_session_id']=self.request_session_id
            accounting_start=time.monotonic()
            if unsent:
                self.ledger.confirm_not_sent(reservation)
            else:
                self.ledger.mark_unknown(reservation)
            evidence['failure_accounting_s']=time.monotonic()-accounting_start
            timed_out = isinstance(exc, (TimeoutError, socket.timeout)) or (
                isinstance(exc, urllib.error.URLError) and isinstance(exc.reason, (TimeoutError, socket.timeout))) or (
                isinstance(exc,DeadlineHTTPError) and exc.timed_out)
            is_provider_error = (status is not None and status >= 400) or (
                isinstance(parsed, dict) and "error" in parsed)
            details, safe_response = self._error_details(parsed, raw) if is_provider_error else ({}, None)
            code = "connection_setup_permanent" if unsent and evidence.get("permanent_connection_error") else "connection_not_sent" if unsent else "timeout" if timed_out else "provider_error" if is_provider_error else "response_or_transport_error"
            raise TransportError(code,
                                 reservation_id=reservation, status_code=status,
                                 timed_out=timed_out, charge_unknown=not unsent, diagnostics=evidence,
                                 provider_error=details, response=safe_response,
                                 response_headers=response_headers) from None
        bound_violated = usage.get("input_tokens", 0) > input_bound or (
            endpoint == "chat" and usage.get("output_tokens", 0) > output_bound)
        accounting_start=time.monotonic()
        billing_pending=io_evidence.get('billing_status')=='pending_verification'
        reported_cost=cost
        if billing_pending:
            self.ledger.mark_unknown(reservation)
            deferred_path=self.deferred_billing.enqueue(candidate=parsed,reservation_id=reservation,
                request_sha256=hashlib.sha256(encoded).hexdigest(),response_sha256=hashlib.sha256(raw).hexdigest())
            cost,source=Decimal(0),'pending_bill_not_counted_as_known_cost'
        elif getattr(self.ledger,'defer_success_settlement',False) and status < 400 and 'error' not in parsed:
            self.ledger.enqueue_settlement(reservation,cost,usage=usage,source=source,bound_violated=bound_violated,
                response=parsed,response_sha256=hashlib.sha256(raw).hexdigest(),request_sha256=hashlib.sha256(encoded).hexdigest())
            io_evidence['accounting_status']='durable_receipt_pending_projection'
        else:
            self.ledger.settle(reservation, cost, usage=usage, source=source,
                               bound_violated=bound_violated)
        settlement_seconds=time.monotonic()-accounting_start
        if status >= 400 or "error" in parsed:
            details, safe_response = self._error_details(parsed, raw)
            raise TransportError("provider_error", reservation_id=reservation,
                                 status_code=status, usage=usage, cost_usd=str(cost),
                                 provider_error=details, response=safe_response,
                                 response_headers=response_headers)
        if not usage:
            raise TransportError("missing_token_usage", reservation_id=reservation,
                                 status_code=status, cost_usd=str(cost), response_headers=response_headers)
        if endpoint == "decisions":
            try:
                for name, question in body["questions"].items():
                    answer = parsed["answers"][name]
                    if answer.get("type") != "choice" or answer["choice"] not in question["criteria"]:
                        raise ValueError
            except (KeyError, TypeError, AttributeError, ValueError):
                raise TransportError("invalid_decision_response", reservation_id=reservation,
                                     usage=usage, cost_usd=str(cost), response_headers=response_headers) from None
        parsed["_transport"] = {
            "reservation_id": reservation, "cost_usd": str(cost), "cost_source": source,
            "usage": usage, "reserved_input_tokens": input_bound,
            "output_cap_tokens": output_bound if endpoint == "chat" else None,
            "elapsed_s": time.monotonic() - start,
            "requested_model": body["model"], "resolved_model": parsed.get("model"),
            "response_headers": response_headers,
        }
        if billing_pending:
            parsed['_transport'].update(billing_status='pending_verification',
                reported_cost_usd=str(reported_cost),cost_is_final=False,
                deferred_billing_job=deferred_path,charge_unknown=True)
        if io_evidence:
            parsed['_transport'].update(io=io_evidence,
                preparation_and_reservation_s=start-preparation_start,
                settlement_s=settlement_seconds,
                parse_s=parse_seconds,
                provider_generation_id=self._redact_error(parsed.get('id')),
                provider_name=self._redact_error(parsed.get('provider')))
            if self.request_session_id:parsed['_transport']['request_session_id']=self.request_session_id
        return parsed
