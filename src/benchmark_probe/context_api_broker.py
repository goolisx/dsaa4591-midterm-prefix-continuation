"""Loopback-only, durable, single-inflight Jev broker for four GPU workers.

The original shared $4.50 ledger is mandatory and never reset. This module adds
a persistent $0.20 incremental exposure cap, with a nested $0.02 smoke cap.
"""
from __future__ import annotations

import argparse
import contextlib
from copy import deepcopy
from decimal import Decimal
import fcntl
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import re
import secrets
import tempfile
import threading
import time

from benchmark_probe.broker_client import read_token
from benchmark_probe.on_demand import digest
from fyp_pilot.transport import CostLimitExceeded, TransportError, _money


EXPERIMENT_ID = "exp-20261023-context-parameter-pilot"


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, name = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w") as stream:
            json.dump(value, stream, ensure_ascii=False, sort_keys=True, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def private_recorder(path, *, sanitize=None):
    """Append only sanitized private diagnostics, with one lock and fsync."""
    from fyp_pilot.openrouter_bridge import _safe_record
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    def record(kind, payload):
        value = {"kind": kind, "payload": _safe_record(sanitize(payload) if sanitize else payload),
                 "recorded_unix_s": time.time()}
        raw = (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode()
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            os.fchmod(fd, 0o600)
            fcntl.flock(fd, fcntl.LOCK_EX)
            offset = 0
            while offset < len(raw):
                offset += os.write(fd, raw[offset:])
            os.fsync(fd)
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)
    return record


class IncrementalLedger:
    """Durable nested exposure caps; unbound prepared reservations remain held."""
    def __init__(self, shared, path, *, limit_usd="0.20", smoke_limit_usd="0.02"):
        self.shared, self.path = shared, Path(path)
        self.limit, self.smoke_limit = _money(limit_usd), _money(smoke_limit_usd)
        if self.limit != Decimal("0.20") or self.smoke_limit != Decimal("0.02"):
            raise ValueError("broker_scope_caps_must_match_frozen_pilot")
        self.local = threading.local()
        with self.locked():
            if not self.path.exists():
                atomic(self.path, {"version": 1, "limit_usd": str(self.limit),
                    "smoke_limit_usd": str(self.smoke_limit),
                    "shared_ledger_path": str(self.shared.path.resolve()), "rows": []})
            self._load()

    @contextlib.contextmanager
    def locked(self):
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd = os.open(str(self.path) + ".lock", os.O_CREAT | os.O_RDWR, 0o600)
        try:
            os.fchmod(fd, 0o600)
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

    def _load(self):
        data = json.loads(self.path.read_text())
        if (data.get("version") != 1 or _money(data["limit_usd"]) != self.limit
                or _money(data["smoke_limit_usd"]) != self.smoke_limit
                or data.get("shared_ledger_path") != str(self.shared.path.resolve())
                or not isinstance(data.get("rows"), list)):
            raise TransportError("broker_scope_invalid")
        return data

    def _totals(self, data):
        shared = self.shared.snapshot()
        spent = held = smoke_spent = smoke_held = Decimal(0)
        for row in data["rows"]:
            if row["status"] == "denied":
                continue
            receipt = shared["reservations"].get(row.get("reservation_id"))
            settled = receipt is not None and receipt["status"] == "settled"
            amount = _money(receipt["cost_usd"] if settled else
                            receipt["reserved_usd"] if receipt else row["reserved_usd"])
            if settled:
                spent += amount
                if row["stage"] == "smoke":
                    smoke_spent += amount
            else:
                held += amount
                if row["stage"] == "smoke":
                    smoke_held += amount
        return {**data, "spent_usd": str(spent), "held_usd": str(held),
            "available_usd": str(max(Decimal(0), self.limit - spent - held)),
            "smoke_spent_usd": str(smoke_spent), "smoke_held_usd": str(smoke_held),
            "smoke_available_usd": str(max(Decimal(0), self.smoke_limit - smoke_spent - smoke_held)),
            "shared_available_usd": shared["available_usd"], "shared_frozen": shared["frozen"]}

    def snapshot(self):
        with self.locked():
            return self._totals(self._load())

    @contextlib.contextmanager
    def request_scope(self, stage, request_id):
        if stage not in {"smoke", "pilot"}:
            raise ValueError("broker_invalid_stage")
        self.local.stage, self.local.request_id = stage, request_id
        try:
            yield
        finally:
            self.local.stage = self.local.request_id = None

    def reserve(self, cost_usd, *, endpoint, payload_sha256=None):
        amount = _money(cost_usd)
        stage = getattr(self.local, "stage", None)
        if stage not in {"smoke", "pilot"}:
            raise TransportError("broker_scope_request_context_missing")
        with self.locked():
            data = self._load()
            totals = self._totals(data)
            if (amount > Decimal(totals["available_usd"]) or
                    stage == "smoke" and amount > Decimal(totals["smoke_available_usd"])):
                raise CostLimitExceeded("broker_incremental_cost_limit_before_call")
            row = {"stage": stage, "request_id": self.local.request_id,
                "reserved_usd": str(amount), "status": "prepared", "reservation_id": None,
                "payload_sha256": payload_sha256}
            data["rows"].append(row)
            atomic(self.path, data)
            try:
                reservation = self.shared.reserve(amount, endpoint=endpoint, payload_sha256=payload_sha256)
            except CostLimitExceeded as exc:
                if exc.code == "cost_limit_before_call":
                    row["status"] = "denied"
                    atomic(self.path, data)
                raise
            row.update(status="bound", reservation_id=reservation)
            atomic(self.path, data)
            return reservation

    def mark_unknown(self, reservation_id):
        self.shared.mark_unknown(reservation_id)

    def settle(self, reservation_id, cost_usd, **kwargs):
        self.shared.settle(reservation_id, cost_usd, **kwargs)


class BrokerEngine:
    def __init__(self, state_dir, ledger, route_decide, context_decide, *,
                 clock=time.time, set_timeout=None, sanitize_diagnostics=None,
                 max_inflight=1, experiment_id=EXPERIMENT_ID, authority_namespace=None,
                 set_deadline=None):
        if type(max_inflight) is not int or not 1 <= max_inflight <= 8:
            raise ValueError("invalid_broker_concurrency")
        if authority_namespace is not None and re.fullmatch(r"[a-z0-9-]{1,80}", authority_namespace) is None:
            raise ValueError("invalid_broker_authority_namespace")
        self.max_inflight = max_inflight
        self.path, self.ledger = Path(state_dir), ledger
        self.path.mkdir(parents=True, exist_ok=True, mode=0o700)
        self._singleton = os.open(self.path / "broker.lock", os.O_CREAT | os.O_RDWR, 0o600)
        self._authority = None
        try:
            fcntl.flock(self._singleton, fcntl.LOCK_EX | fcntl.LOCK_NB)
            shared_path = ledger.shared.path.resolve()
            self._authority = os.open(str(shared_path) + ".context-broker-owner.lock",
                                      os.O_CREAT | os.O_RDWR, 0o600)
            fcntl.flock(self._authority, fcntl.LOCK_EX | fcntl.LOCK_NB)
            # The active-owner lock alone cannot protect a pilot across a
            # restart: a new scope path would reset .20/.02, while a new state
            # directory would discard unknown/done request deduplication.
            # Bind both durably to the existing shared ledger before callbacks
            # can run. Never migrate, clear, or rewrite an existing binding.
            suffix = ".context-broker-authority" + ("-" + authority_namespace if authority_namespace else "") + ".json"
            authority_path = Path(str(shared_path) + suffix)
            expected = {"protocol": "context-broker-authority-v1", "experiment_id": experiment_id,
                "shared_ledger_path": str(shared_path),
                "scope_ledger_path": str(ledger.path.resolve()), "state_dir": str(self.path.resolve()),
                "limit_usd": str(ledger.limit), "smoke_limit_usd": str(ledger.smoke_limit)}
            if authority_path.exists():
                try:
                    actual = json.loads(authority_path.read_text())
                except (OSError, ValueError):
                    raise RuntimeError("broker_authority_binding_invalid") from None
                if actual != expected:
                    raise RuntimeError("broker_authority_binding_mismatch")
            else:
                atomic(authority_path, expected)
        except OSError:
            os.close(self._singleton)
            self._singleton = None
            if self._authority is not None:
                os.close(self._authority)
                self._authority = None
            raise RuntimeError("broker_state_directory_already_owned") from None
        except Exception:
            os.close(self._singleton)
            self._singleton = None
            if self._authority is not None:
                os.close(self._authority)
                self._authority = None
            raise
        self.callbacks = {"route": route_decide, "context": context_decide}
        self.clock, self.set_timeout = clock, set_timeout
        self.set_deadline = set_deadline
        self.sanitize_diagnostics = sanitize_diagnostics
        self.state_lock, self.inflight = threading.Lock(), threading.BoundedSemaphore(max_inflight)

    def close(self):
        if self._singleton is not None:
            os.close(self._singleton)
            self._singleton = None
        if self._authority is not None:
            os.close(self._authority)
            self._authority = None

    def _validate(self, envelope):
        if not (isinstance(envelope, dict) and set(envelope) == {"protocol", "kind", "run_id",
                "request_id", "stage", "deadline_epoch", "payload_hash", "public_snapshot_sha256", "request"}
                and envelope["protocol"] == "context-api-broker-v1"
                and envelope["kind"] in self.callbacks and envelope["stage"] in {"smoke", "pilot"}):
            raise ValueError("broker_invalid_envelope")
        for key in ("run_id", "request_id"):
            if not isinstance(envelope[key], str) or re.fullmatch(r"[A-Za-z0-9_.:-]{1,200}", envelope[key]) is None:
                raise ValueError("broker_invalid_identity")
        request = envelope["request"]
        if envelope["kind"] == "route":
            from benchmark_probe.stepwise_bridge import stepwise_jev_payload
            stepwise_jev_payload(request)
            snapshot_hash = digest(request["decision_payload"]["state"])
        else:
            if request.get("decision_payload", {}).get("protocol") == "parameter-view-choice-batch-v1":
                from benchmark_probe.parameter_view_bridge import validate_view_choice_request
                payload = validate_view_choice_request(request)
            else:
                from benchmark_probe.context_bridge import validate_choice_request
                payload = validate_choice_request(request)
            snapshot_hash = payload["binding"]["snapshot_sha256"]
            if payload["protocol"].startswith("lookup-") and digest(payload["state"]) != snapshot_hash:
                raise ValueError("broker_snapshot_binding_mismatch")
        if (request.get("payload_hash") != digest(request["decision_payload"])
                or envelope["payload_hash"] != request["payload_hash"]
                or envelope["public_snapshot_sha256"] != snapshot_hash):
            raise ValueError("broker_payload_binding_mismatch")
        deadline = envelope["deadline_epoch"]
        if type(deadline) not in (int, float) or not math.isfinite(deadline):
            raise ValueError("broker_invalid_deadline")
        if deadline > self.clock() + 601:
            raise ValueError("broker_deadline_exceeds_episode_cap")
        return digest(envelope)

    def decide(self, envelope):
        request_hash = self._validate(envelope)
        identity = envelope["run_id"] + "|" + envelope["request_id"]
        path = self.path / (digest(identity) + ".json")
        with self.state_lock:
            if path.exists():
                row = json.loads(path.read_text())
                if row["request_sha256"] != request_hash:
                    return {"ok": False, "error": {"code": "broker_request_id_payload_conflict"}}
                if row["status"] == "done":
                    return deepcopy(row["result"])
                return {"ok": False, "error": {"code": "broker_request_unresolved_no_resend", "charge_unknown": True}}
            row = {"request_sha256": request_hash, "status": "queued", "envelope": envelope,
                   "created_unix_s": self.clock()}
            atomic(path, row)
        remaining = envelope["deadline_epoch"] - self.clock()
        acquired = remaining > 0 and self.inflight.acquire(timeout=remaining)
        if not acquired:
            result = {"ok": False, "error": {"code": "broker_deadline_before_send", "charge_unknown": False}}
            row.update(status="done", result=result)
            atomic(path, row)
            return result
        try:
            remaining = envelope["deadline_epoch"] - self.clock()
            if remaining <= 0.5:
                raise TransportError("broker_deadline_before_send")
            row.update(status="sent", sent_unix_s=self.clock())
            atomic(path, row)  # Durable BEFORE any reservation/paid HTTP.
            if self.set_timeout:
                self.set_timeout(min(120., remaining - 0.5))
            if self.set_deadline:
                self.set_deadline(envelope["deadline_epoch"])
            with self.ledger.request_scope(envelope["stage"], identity):
                response = self.callbacks[envelope["kind"]](deepcopy(envelope["request"]))
            result = {"ok": True, "response": response, "receipt": {
                "run_id": envelope["run_id"], "request_id": envelope["request_id"],
                "payload_hash": envelope["payload_hash"], "public_snapshot_sha256": envelope["public_snapshot_sha256"],
                "queue_seconds": row["sent_unix_s"] - row["created_unix_s"],
                "provider_and_bridge_elapsed_seconds": self.clock() - row["sent_unix_s"]}}
            row.update(status="done", completed_unix_s=self.clock(), result=result)
            atomic(path, row)
            return deepcopy(result)
        except Exception as exc:
            error = {"code": getattr(exc, "code", "broker_callback_failed"),
                "charge_unknown": bool(getattr(exc, "charge_unknown", False)),
                "usage": getattr(exc, "usage", {}) or {}, "cost_usd": getattr(exc, "cost_usd", None),
                "reservation_id": getattr(exc, "reservation_id", None),
                "timed_out": bool(getattr(exc, "timed_out", False)),
                "recovery_attempt_ids": getattr(exc, "recovery_attempt_ids", []),
                "unresolved_prior_reservation_ids": getattr(exc, "unresolved_prior_reservation_ids", [])}
            # A failed/unvalidated response is never sent again for this ID.
            # Unknown ledger reservations survive independently of this receipt.
            result = {"ok": False, "error": error}
            # Never send provider text to workers/model prompts. The transport
            # normally redacts credentials already; sanitize again at storage.
            from fyp_pilot.openrouter_bridge import _safe_record
            private = {"status_code": getattr(exc, "status_code", None),
                "provider_error": getattr(exc, "provider_error", {}) or {},
                "response": getattr(exc, "response", None),
                "record_failed": bool(getattr(exc, "record_failed", False))}
            if self.sanitize_diagnostics:
                private = self.sanitize_diagnostics(private)
            row["private_provider_diagnostics"] = _safe_record(private)
            row.update(status="unknown" if error["charge_unknown"] else "done",
                       completed_unix_s=self.clock(), result=result)
            atomic(path, row)
            return result
        finally:
            self.inflight.release()


def make_server(engine, token, port):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass  # Never log authorization or public source text.

        def _reply(self, status, value):
            raw = json.dumps(value, ensure_ascii=False, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _authenticated(self):
            return hmac.compare_digest(self.headers.get("Authorization", ""), "Bearer " + token)

        def do_GET(self):
            if not self._authenticated():
                return self._reply(401, {"ok": False, "error": {"code": "broker_unauthorized"}})
            if self.path != "/status":
                return self._reply(404, {"ok": False, "error": {"code": "broker_not_found"}})
            return self._reply(200, {"ok": True, "global_inflight_limit": engine.max_inflight,
                "ledger": engine.ledger.snapshot()})

        def do_POST(self):
            if not self._authenticated():
                return self._reply(401, {"ok": False, "error": {"code": "broker_unauthorized"}})
            if self.path != "/decide":
                return self._reply(404, {"ok": False, "error": {"code": "broker_not_found"}})
            try:
                length = int(self.headers.get("Content-Length", "-1"))
                if not 0 < length <= 16 * 1024 * 1024:
                    raise ValueError()
                envelope = json.loads(self.rfile.read(length))
                result = engine.decide(envelope)
                self._reply(200 if result["ok"] else 409, result)
            except Exception:
                self._reply(400, {"ok": False, "error": {"code": "broker_invalid_request"}})
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    return server


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    token_parser = sub.add_parser("create-token")
    token_parser.add_argument("--token-file", required=True)
    serve = sub.add_parser("serve")
    for name in ("shared-ledger", "scope-ledger", "credentials", "token-file", "state-dir"):
        serve.add_argument("--" + name, required=True)
    serve.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)
    if args.command == "create-token":
        path = Path(args.token_file)
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as stream:
            stream.write(secrets.token_urlsafe(48) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        print(json.dumps({"created": True, "token_file": str(path), "network_calls": 0}))
        return
    from run_pilot import credentials, existing_shared_ledger
    from fyp_pilot.transport import OpenRouterClient
    from fyp_pilot.openrouter_bridge import OpenRouterBridge
    from benchmark_probe.stepwise_bridge import stepwise_jev_decide
    from benchmark_probe.context_bridge import context_jev_decide
    from benchmark_probe.parameter_view_bridge import BATCH_PROTOCOL, view_jev_decide
    if not 1 <= args.port <= 65535:
        raise ValueError("invalid_broker_port")
    if Path(args.credentials).stat().st_mode & 0o777 != 0o600:
        raise ValueError("broker_credentials_must_be_mode_600")
    shared = existing_shared_ledger(Path(args.shared_ledger), limit_usd="4.50")
    ledger = IncrementalLedger(shared, args.scope_ledger)
    credentials(Path(args.credentials))
    token = read_token(args.token_file)
    client = OpenRouterClient(ledger=ledger, timeout_s=120)
    record = private_recorder(Path(args.state_dir) / "transport.private.jsonl", sanitize=client._redact_error)
    bridge = OpenRouterBridge(client, record=record)
    engine = BrokerEngine(args.state_dir, ledger,
        lambda req: stepwise_jev_decide(bridge, req),
        lambda req: view_jev_decide(bridge, req)
            if req.get("decision_payload", {}).get("protocol") == BATCH_PROTOCOL
            else context_jev_decide(bridge, req),
        set_timeout=lambda seconds: setattr(client, "timeout_s", seconds),
        sanitize_diagnostics=client._redact_error)
    print(json.dumps({"status": "listening", "address": "127.0.0.1", "port": args.port,
        "global_inflight_limit": 1, "scope_limit_usd": "0.20", "smoke_limit_usd": "0.02"}), flush=True)
    make_server(engine, token, args.port).serve_forever()


if __name__ == "__main__":
    main()
