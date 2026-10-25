"""One-shot loopback broker callbacks. No API credential or network retry."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

from benchmark_probe.on_demand import digest


class BrokerError(RuntimeError):
    def __init__(self, code, *, usage=None, cost_usd=None, charge_unknown=False,
                 reservation_id=None, timed_out=False, recovery_attempt_ids=None,
                 unresolved_prior_reservation_ids=None):
        super().__init__(code)
        self.code, self.usage, self.cost_usd = code, usage or {}, cost_usd
        self.charge_unknown, self.reservation_id, self.timed_out = charge_unknown, reservation_id, timed_out
        self.recovery_attempt_ids = list(recovery_attempt_ids or [])
        self.unresolved_prior_reservation_ids = list(unresolved_prior_reservation_ids or [])


def read_token(path):
    path = Path(path)
    if not path.is_file() or path.stat().st_mode & 0o777 != 0o600:
        raise ValueError("broker_token_file_must_be_mode_600")
    value = path.read_text().strip()
    if re.fullmatch(r"[A-Za-z0-9_-]{32,256}", value) is None:
        raise ValueError("invalid_broker_token")
    return value


def public_snapshot_hash(request, kind):
    payload = request["decision_payload"]
    if kind == "route":
        return digest(payload["state"])
    return payload["binding"]["snapshot_sha256"]


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def make_broker_callback(url, token_path, run_id, kind, deadline_epoch, *, stage="pilot", opener=None):
    parsed = urllib.parse.urlparse(url)
    if (parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost"}
            or parsed.username or parsed.password or parsed.query or parsed.fragment):
        raise ValueError("broker_requires_loopback_http_url")
    if kind not in {"route", "context"} or stage not in {"smoke", "pilot"}:
        raise ValueError("invalid_broker_callback_kind_or_stage")
    if re.fullmatch(r"[A-Za-z0-9_.:-]{1,200}", run_id) is None:
        raise ValueError("invalid_broker_run_id")
    if not isinstance(deadline_epoch, (float, int)) or not math.isfinite(deadline_epoch):
        raise ValueError("invalid_broker_deadline")
    token = read_token(token_path)
    send = opener or urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect()).open
    counter, lock = 0, threading.Lock()
    def decide(request):
        nonlocal counter
        with lock:
            counter += 1
            sequence = counter
        payload_hash = digest(request["decision_payload"])
        if request.get("payload_hash") != payload_hash:
            raise BrokerError("broker_client_payload_hash_mismatch")
        index = request.get("call_index")
        # The kind prefix prevents separate route/context callbacks from ever
        # colliding, even when both start at sequence 1.
        identity = f"{kind}:{index if type(index) is int else sequence}"
        request_id = identity + ":" + hashlib.sha256(payload_hash.encode()).hexdigest()[:20]
        body = {"protocol": "context-api-broker-v1", "kind": kind, "run_id": run_id,
            "request_id": request_id, "stage": stage, "deadline_epoch": deadline_epoch,
            "payload_hash": payload_hash, "public_snapshot_sha256": public_snapshot_hash(request, kind),
            "request": deepcopy(request)}
        remaining = deadline_epoch - time.time()
        if remaining <= 0:
            raise BrokerError("broker_client_deadline")
        encoded = json.dumps(body, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
        req = urllib.request.Request(url.rstrip("/") + "/decide", data=encoded,
            headers={"Authorization": "Bearer " + token, "Content-Type": "application/json"}, method="POST")
        try:
            # This RPC includes waiting behind the global single-inflight gate.
            # The broker independently caps actual provider HTTP at 120 seconds.
            with send(req, timeout=remaining) as response:
                result = json.loads(response.read(16 * 1024 * 1024 + 1))
        except urllib.error.HTTPError as exc:
            try:
                result = json.loads(exc.read(1024 * 1024))
            except Exception:
                raise BrokerError("broker_http_error", charge_unknown=True) from None
        except (OSError, ValueError):
            # The broker may already have sent the paid request. Do not resubmit
            # automatically, even though a repeated ID is deduplicated server-side.
            raise BrokerError("broker_transport_unknown", charge_unknown=True) from None
        if not isinstance(result, dict) or result.get("ok") is not True:
            error = result.get("error", {}) if isinstance(result, dict) else {}
            allowed = {k: error[k] for k in ("usage", "cost_usd", "charge_unknown", "reservation_id", "timed_out",
                                            "recovery_attempt_ids", "unresolved_prior_reservation_ids")
                       if k in error}
            raise BrokerError(error.get("code", "invalid_broker_response"), **allowed)
        receipt = result.get("receipt", {})
        if receipt.get("run_id") != run_id or receipt.get("request_id") != request_id or receipt.get("payload_hash") != payload_hash:
            raise BrokerError("broker_receipt_mismatch", charge_unknown=True)
        response = deepcopy(result["response"])
        response["_broker_receipt"] = deepcopy(receipt)
        return response
    return decide
