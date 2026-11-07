"""Independent, durable TypeSafe route. Never replays an uncertain POST.

Receipts and accounting live in the caller's ignored artifact directory. The
historical OpenRouter and TypeSafe ledgers are not opened or modified here.
"""
from copy import deepcopy
from contextlib import nullcontext
from decimal import Decimal
from pathlib import Path
import hashlib
import json
import os
import time
import urllib.error
import urllib.request

from benchmark_probe.goal_window_bridge import GoalWindowBridge
from benchmark_probe.recent_result_view import prepare_recent_view
from benchmark_probe.episode_http import EpisodeHTTPError

MODEL = "jev-1.14.0"
ENDPOINT = "https://api.typesafe.ai/v1/systemone"
KEY_FILE = Path(os.environ.get("TYPESAFE_API_KEY_FILE", str(Path.home() / ".config/fyp/credentials/typesafe-api-key")))
INPUT_PRICE = Decimal("0.042") / 1_000_000


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def sha(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w") as f:
        f.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


class DirectError(RuntimeError):
    def __init__(self, code, *, row=None):
        super().__init__(code)
        self.code = code
        row = row or {}
        self.usage = row.get("usage")
        self.cost_usd = row.get("cost_usd")
        self.recovery_attempt_ids = [row["id"]] if "id" in row else []
        self.unresolved_prior_reservation_ids = (
            [row["id"]] if row.get("status") in {"sent", "unknown", "reserved"} else [])


class DirectRefusal(DirectError):
    def __init__(self, row, *, cached=False):
        super().__init__("typesafe_explicit_capacity_refusal", row=row)
        self.row, self.cached = deepcopy(row), cached


class DirectNotSent(DirectError):
    def __init__(self, row, *, cached=False):
        super().__init__("typesafe_proven_not_sent", row=row)
        self.row, self.cached = deepcopy(row), cached


def proven_not_sent(exc):
    """Only a completed pre-send worker fault is proof; missing events are not."""
    if not isinstance(exc, EpisodeHTTPError):
        return False
    evidence = exc.evidence
    events = evidence.get("events", [])
    errors = [e for e in events if e.get("kind") == "error"]
    phases = {"dns", "tcp_connect", "tls_handshake"}
    return bool(evidence.get("version") == "pooled-deadline-http-v1"
        and evidence.get("process_reaped") is True
        and evidence.get("send_state") == "not_sent"
        and evidence.get("phase") in phases
        and evidence.get("status_code") is None
        and evidence.get("received_body_bytes") == 0
        and not evidence.get("deadline_exceeded")
        and len(errors) == 1
        and errors[0].get("diagnostics", {}).get("send_state") == "not_sent"
        and not any(e.get("kind") in {"application_send_started", "headers", "body_progress", "complete"}
                    or (e.get("kind") == "phase" and e.get("phase") in {"send", "wait_status", "read_headers", "read_body"})
                    for e in events))


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise DirectError("typesafe_redirect_forbidden")


def post(payload, timeout, *, opener=None):
    if KEY_FILE.stat().st_mode & 0o777 != 0o600:
        raise DirectError("credential_permissions")
    # Neither the request object nor exception text is logged: both can carry secrets.
    request = urllib.request.Request(ENDPOINT, data=canonical(payload).encode(),
        headers={"Authorization": "Bearer " + KEY_FILE.read_text().strip(),
                 "Content-Type": "application/json"}, method="POST")
    open_request = opener or urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect()).open
    try:
        with open_request(request, timeout=timeout) as response:
            return response.status, response.read().decode(), dict(response.headers)
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode(errors="replace"), dict(exc.headers)


class TypeSafeDirect:
    def __init__(self, directory, *, record=None, task_clock=None, transport=post, sleep=time.sleep):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.record, self.clock, self.transport = record, task_clock, transport
        self.sleep = sleep
        self.ordinal = 0

    def emit(self, event, data):
        if self.record:
            self.record(event, data)

    def invoke(self, payload, identity):
        """An identity is delivered from cache, rejected, or sent exactly once."""
        path = self.directory / (identity + ".json")
        body_hash = sha(payload)
        if path.exists():
            row = json.loads(path.read_text())
            if row["request_sha256"] != body_hash:
                raise DirectError("typesafe_identity_payload_mismatch", row=row)
            if row["status"] == "settled" and row.get("http_status") == 200:
                return self._deliver(row)
            if row["status"] == "refused":
                raise DirectRefusal(row, cached=True)
            if row["status"] == "not_sent" and row.get("retryable"):
                raise DirectNotSent(row, cached=True)
            raise DirectError("typesafe_prior_request_not_replayed", row=row)
        row = {"id": identity, "provider": "typesafe-direct", "model": MODEL,
               "endpoint": ENDPOINT, "request_sha256": body_hash,
               "request": payload, "status": "reserved", "created_epoch": time.time(),
               "hold_usd": str(32000 * INPUT_PRICE), "cost_usd": None,
               "price_source": "2026-10-28-official-models-input-list-price",
               "billing_verified": False, "accounting_only": True}
        atomic(path, row)
        row.update(status="sent", sent_epoch=time.time())
        atomic(path, row)
        started = self.clock.now() if self.clock else time.monotonic()
        try:
            timeout = max(.1, min(600., self.clock.remaining())) if self.clock else 600.
            status, raw, headers = self.transport(payload, timeout)
        except Exception as exc:
            if proven_not_sent(exc):
                row.update(status="not_sent", inference_outcome="application_request_not_sent",
                    error_type=type(exc).__name__, ended_epoch=time.time(),
                    transport_evidence=deepcopy(exc.evidence), hold_usd="0", cost_usd="0",
                    cost_source="no_application_request_sent",
                    retryable=not exc.evidence.get("permanent_connection_error", False),
                    http_elapsed_seconds=(self.clock.now() if self.clock else time.monotonic())-started)
                atomic(path, row)
                if row["retryable"]:
                    raise DirectNotSent(row) from None
                raise DirectError("typesafe_permanent_presend_error", row=row) from None
            row.update(status="unknown", error_type=type(exc).__name__, ended_epoch=time.time())
            if isinstance(exc, EpisodeHTTPError):
                row["transport_evidence"] = deepcopy(exc.evidence)
            atomic(path, row)
            raise DirectError("typesafe_post_outcome_unknown", row=row) from None
        # Persist raw delivery before parsing, validation or accounting.
        row.update(http_status=status, raw_response=raw, received_epoch=time.time(),
                   response_sha256=hashlib.sha256(raw.encode()).hexdigest(),
                   http_elapsed_seconds=(self.clock.now() if self.clock else time.monotonic())-started)
        atomic(path, row)
        try:
            response = json.loads(raw)
            usage = response["usage"]
            if any(type(usage.get(k)) is not int or usage[k] < 0
                   for k in ("input_tokens", "output_tokens")):
                raise ValueError("invalid_usage")
            row.update(status="settled", usage=usage,
                       cost_usd=str(usage["input_tokens"] * INPUT_PRICE), hold_usd="0",
                       cost_source="usage_at_list_price", response=response)
        except (ValueError, KeyError, TypeError):
            row.update(status="unknown", error_code="missing_or_invalid_usage")
        try:
            error_body = json.loads(raw)
        except ValueError:
            error_body = None
        # The official errors contract explicitly permits retrying 429/529.
        # A malformed/empty document or an ambiguous 5xx remains unknown.
        if (status in {429, 529} and isinstance(error_body, dict) and error_body.get("error")
                and not error_body.get("answers")):
            lower_headers = {k.lower(): v for k,v in headers.items()}
            retry_after = None
            try:
                if "retry-after-ms" in lower_headers:
                    retry_after = float(lower_headers["retry-after-ms"])/1000
                elif "retry-after" in lower_headers:
                    retry_after = float(lower_headers["retry-after"])
                if retry_after is not None and not 0 <= retry_after <= 3600:
                    retry_after = None
            except (ValueError, TypeError):
                retry_after = None
            row.update(status="refused", inference_outcome="explicit_capacity_refusal",
                       retry_after_seconds=retry_after,
                       retry_authority="https://docs.typesafe.ai/api/errors")
            atomic(path, row)
            raise DirectRefusal(row)
        atomic(path, row)
        if status != 200 or row["status"] != "settled":
            # Even an HTTP error is conservatively retained; never infer free usage.
            raise DirectError("typesafe_http_or_usage_error", row=row)
        return self._deliver(row)

    def _deliver(self, row):
        response = deepcopy(row["response"])
        if response.get("model") != MODEL:
            raise DirectError("typesafe_resolved_model_mismatch", row=row)
        response["_transport"] = {"provider": "typesafe-direct", "model": MODEL,
            "usage": row["usage"], "cost_usd": row["cost_usd"],
            "billing_verified": False, "cost_source": "usage_at_list_price",
            "recovery_attempt_ids": [row["id"]], "unresolved_prior_reservation_ids": [],
            "request_sha256": row["request_sha256"], "response_sha256": row["response_sha256"]}
        return response

    def invoke_with_recovery(self, payload, identity):
        attempt, refused = 0, []
        while True:
            aid = identity if attempt == 0 else f"{identity}-r{attempt:04d}"
            try:
                response = self.invoke(payload, aid)
                meta = response["_transport"]
                meta["recovery_attempt_ids"] = [r["id"] for r in refused] + [aid]
                meta["unresolved_prior_reservation_ids"] = [r["id"] for r in refused if r.get("cost_usd") is None]
                meta["usage"] = deepcopy(response["usage"])
                for row in refused:
                    if row.get("usage"):
                        for key in ("input_tokens", "output_tokens"):
                            meta["usage"][key] += row["usage"][key]
                meta["cost_usd"] = str(Decimal(meta["cost_usd"]) + sum(
                    (Decimal(r.get("cost_usd") or "0") for r in refused), Decimal(0)))
                return response
            except (DirectRefusal, DirectNotSent) as exc:
                row = exc.row
                refused.append(row)
                if self.clock and not exc.cached:
                    self.clock.credit(aid, row["http_elapsed_seconds"],
                                      observed_wall_seconds=row["http_elapsed_seconds"])
                delay = max(min(60., 2. ** min(attempt, 6)), row.get("retry_after_seconds") or 0.)
                attempt += 1
                next_id = f"{identity}-r{attempt:04d}"
                if not (self.directory / (next_id + ".json")).exists():
                    not_sent = isinstance(exc, DirectNotSent)
                    self.emit("typesafe_presend_backoff" if not_sent else "typesafe_refusal_backoff",
                        {"attempt": aid, "seconds": delay, "http_status": row.get("http_status"),
                         "send_state": "not_sent" if not_sent else "explicit_capacity_refusal",
                         "unknown_inference_replayed": False})
                    reason = "recovery_admission" if not_sent else "explicit_refusal_backoff"
                    wait = self.clock.wait(aid+"-backoff", reason) if self.clock else nullcontext()
                    with wait:
                        self.sleep(delay)

    def decide(self, request):
        # New subtask envelopes are strictly validated by a separate opt-in
        # adapter. Legacy RF requests keep the original byte-for-byte path.
        from benchmark_probe.subtask_review import is_subtask_request, prepare_subtask_view
        view, receipt = (prepare_subtask_view(request) if is_subtask_request(request)
                         else prepare_recent_view(request))
        if not receipt.get("admitted"):
            raise DirectError("typesafe_view_not_admitted")
        payload = deepcopy(view)
        payload["model"] = MODEL
        self.emit("typesafe_view", {"receipt": receipt, "direct_body_sha256": sha(payload),
                                   "provider": "typesafe-direct", "model": MODEL})
        identity = f"decision-{self.ordinal:04d}"
        self.ordinal += 1
        response = self.invoke_with_recovery(payload, identity)
        if response["usage"]["input_tokens"] > 30000:
            raise DirectError("typesafe_observed_input_exceeds_30k", row={
                "usage": response["usage"], "cost_usd": response["_transport"]["cost_usd"]})
        return GoalWindowBridge._decision_result(response, payload)
