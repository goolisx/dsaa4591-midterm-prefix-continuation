"""Private checkpoint integrity and durable action receipts.

Proposed integration API
------------------------
* PrivateCheckpoint.create(identity=..., fingerprints=..., runner_state=...,
  environment_state=..., public_state=PublicState, runner_phase=...) creates the
  initial, private JSON document. Identity is run_id/branch_id/task_id; the six
  fingerprint fields below hash the caller's frozen configuration manifests.
* CheckpointStore(directory, identity=..., fingerprints=...) initializes, loads,
  and saves state using expected_digest compare-and-swap under a process lock.
* prepare_action persists the exact action and already-reserved runner budget;
  mark_dispatched MUST finish before the caller invokes any side effect;
  commit_action atomically records the post-environment state, public state,
  runner counters and committed receipt. A batch is one dispatch transaction,
  while the runner must still count each business action separately.
* recovery_for returns dispatch_prepared or already_committed. A dispatched
  action without a committed result raises uncertain_action: never resubmit it.
  Repeat prepare of the same ID/action returns the saved state without applying
  new counters. Reusing the ID for different arguments is rejected.
* abort_prepared_action terminally records a reserved but undispatched action;
  its budget is retained. Schema 2 adds aborted_sequence. Schema 1 remains
  readable and is upgraded on the next write; it cannot contain aborted rows.
* public_payload() returns ONLY a freshly validated PublicState. Private blobs,
  receipts, fingerprints, budgets and raw traces are never merged into it.
  environment_state(), runner_state() and private_document() are explicitly
  private accessors, for the trusted adapter and artifact writer only.

Limitations and integration obligations
--------------------------------------
This storage module does not itself serialize/restore BudgetLedger or
DelegationSession, resume a runner, restore a remote model's RNG, evaluate a
task, invoke tools/APIs, or implement L2/force-on/off research semantics.
runner_state is opaque JSON: the integrating runner must validate limits,
next call ID, role ordinals,
active delegation/repair/retry phase and elapsed/remaining deadline. PublicState
must come from the trusted adapter; an allowlist cannot detect hidden facts
manually pasted into public text. On restoration the adapter must verify that
its reconstructed public view matches the recorded public state.

The caller's fingerprint is an integrity binding, not proof that the process
actually loaded that model/source. Provider requests in flight require their
own durable receipts and must fail closed when outcome/usage is unknown. Never
restore or fork the shared financial ledger from a checkpoint. Cross-process
monotonic clocks are not interchangeable: the runner must distinguish a planned
mechanism fork's remaining budget from downtime in a continuous wall deadline.

Action receipts prevent automatic duplicate dispatch through this interface;
they do not make an arbitrary remote service exactly-once. If a process dies
after dispatch but before commit, whether a write occurred is unknown. No replay
or rollback is attempted. Restoring a completed receipt means restoring the
saved post-state and continuing, not executing the action again. No external
idempotency guarantee or complete harness-resume acceptance is claimed.

Files are private (0700 directory, 0600 files), JSON-only, and fsynced. Immutable
history is written before replacing current.private.json; current is the sole
authoritative recovery record. An orphan history file after a failed write is
retained but must not be interpreted as a completed transition. No dispatcher
may act until the corresponding current-record write has returned successfully.
Reserved-choice handling and the L2 intervention unit remain research decisions
to freeze separately; this layer adds no implicit fallback or new experiment.
checkpoint_sha256 hashes the canonical JSON document excluding that field;
component hashes independently bind runner, private environment and public state.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import tempfile
from typing import Mapping

from .protocol import PublicState, build_public_state, canonical_json


SCHEMA_VERSION = 2
FINGERPRINT_FIELDS = frozenset({"code_sha256", "model_sha256", "tokenizer_sha256",
    "prompts_sha256", "environment_sha256", "protocol_sha256"})
_IDENTITY_FIELDS = frozenset({"run_id", "branch_id", "task_id"})
_DOCUMENT_FIELDS = frozenset({"schema_version", "kind", "identity", "sequence", "fingerprints",
    "runner_phase", "runner_state", "environment_state", "public_state", "component_sha256",
    "action_receipts", "checkpoint_sha256"})
_RECEIPT_FIELDS_V1 = frozenset({"status", "action", "action_sha256", "prepared_sequence",
    "dispatched_sequence", "committed_sequence"})
_RECEIPT_FIELDS = _RECEIPT_FIELDS_V1 | {"aborted_sequence"}


class CheckpointError(ValueError):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


def _require(condition, code):
    if not condition:
        raise CheckpointError(code)


def _copy(value):
    try:
        return json.loads(canonical_json(value))
    except Exception as exc:
        raise CheckpointError("invalid_checkpoint_json") from exc


def _digest(value):
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _sha(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _identifier(value):
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}", value) is not None


def _identity(value):
    _require(isinstance(value, dict) and set(value) == _IDENTITY_FIELDS and
             all(_identifier(v) for v in value.values()), "invalid_checkpoint_identity")
    return _copy(value)


def _fingerprints(value):
    _require(isinstance(value, dict) and set(value) == FINGERPRINT_FIELDS and
             all(_sha(v) for v in value.values()), "invalid_checkpoint_fingerprints")
    return _copy(value)


def _public(value):
    try:
        _require(isinstance(value, dict), "invalid_checkpoint_public_state")
        return build_public_state(**value).as_dict()
    except Exception as exc:
        raise CheckpointError("invalid_checkpoint_public_state") from exc


def _action(value):
    actions = value if isinstance(value, list) else [value]
    _require(bool(actions), "invalid_checkpoint_action")
    for action in actions:
        _require(isinstance(action, dict), "invalid_checkpoint_action")
        if action.get("kind") == "tool":
            _require(set(action) == {"kind", "tool_name", "arguments"} and
                     isinstance(action["tool_name"], str) and bool(action["tool_name"].strip()) and
                     action["tool_name"] != "decision_request" and
                     isinstance(action["arguments"], dict), "invalid_checkpoint_action")
        else:
            _require(set(action) == {"kind", "content"} and action["kind"] == "message" and
                     isinstance(action["content"], str) and bool(action["content"].strip()),
                     "invalid_checkpoint_action")
    return _copy(value)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        _require(key not in result, "duplicate_checkpoint_key")
        result[key] = value
    return result


def _validate(document):
    _require(isinstance(document, dict) and set(document) == _DOCUMENT_FIELDS, "checkpoint_schema_mismatch")
    _require(type(document["schema_version"]) is int and document["schema_version"] in (1, SCHEMA_VERSION) and
             document["kind"] == "fyp-private-checkpoint", "checkpoint_schema_mismatch")
    _identity(document["identity"])
    _fingerprints(document["fingerprints"])
    sequence = document["sequence"]
    _require(type(sequence) is int and sequence >= 0 and _identifier(document["runner_phase"]),
             "invalid_checkpoint_sequence_or_phase")
    _require(isinstance(document["runner_state"], dict), "invalid_private_runner_state")
    environment = document["environment_state"]
    _require(isinstance(environment, dict) and environment.get("private_benchmark_state") is True,
             "private_environment_marker_required")
    _public(document["public_state"])
    components = {name: _digest(document[name]) for name in
                  ("runner_state", "environment_state", "public_state")}
    _require(document["component_sha256"] == components, "checkpoint_component_hash_mismatch")
    receipts = document["action_receipts"]
    _require(isinstance(receipts, dict), "invalid_action_receipts")
    active = 0
    for ident, receipt in receipts.items():
        fields = _RECEIPT_FIELDS_V1 if document["schema_version"] == 1 else _RECEIPT_FIELDS
        _require(_identifier(ident) and isinstance(receipt, dict) and set(receipt) == fields,
                 "invalid_action_receipts")
        action = _action(receipt["action"])
        _require(receipt["action_sha256"] == _digest(action), "action_hash_mismatch")
        prepared, dispatched, committed = (receipt[k] for k in
            ("prepared_sequence", "dispatched_sequence", "committed_sequence"))
        _require(type(prepared) is int and 0 < prepared <= sequence, "invalid_action_sequence")
        status = receipt["status"]
        aborted = receipt.get("aborted_sequence")
        if status != "aborted":
            _require(aborted is None, "invalid_action_sequence")
        if status == "prepared":
            _require(dispatched is None and committed is None, "invalid_action_sequence")
            active += 1
        elif status == "dispatched":
            _require(type(dispatched) is int and prepared < dispatched <= sequence and committed is None,
                     "invalid_action_sequence")
            active += 1
        elif status == "committed":
            _require(type(dispatched) is int and type(committed) is int and
                     prepared < dispatched < committed <= sequence, "invalid_action_sequence")
        elif status == "aborted":
            _require(document["schema_version"] == 2 and type(aborted) is int and
                     prepared < aborted <= sequence and dispatched is None and committed is None,
                     "invalid_action_sequence")
        else:
            raise CheckpointError("invalid_action_status")
    _require(active <= 1, "multiple_uncommitted_actions")
    unsigned = {k: v for k, v in document.items() if k != "checkpoint_sha256"}
    _require(_sha(document["checkpoint_sha256"]) and document["checkpoint_sha256"] == _digest(unsigned),
             "checkpoint_hash_mismatch")
    return document


def _make(*, identity, sequence, fingerprints, runner_phase, runner_state, environment_state,
          public_state, action_receipts):
    _require(isinstance(public_state, PublicState), "public_state_object_required")
    document = _copy({"schema_version": SCHEMA_VERSION, "kind": "fyp-private-checkpoint",
        "identity": identity, "sequence": sequence, "fingerprints": fingerprints,
        "runner_phase": runner_phase, "runner_state": runner_state,
        "environment_state": environment_state, "public_state": _public(public_state.as_dict()),
        "action_receipts": action_receipts})
    document["component_sha256"] = {name: _digest(document[name]) for name in
        ("runner_state", "environment_state", "public_state")}
    document["checkpoint_sha256"] = _digest(document)
    _validate(document)
    return PrivateCheckpoint(canonical_json(document))


@dataclass(frozen=True, repr=False)
class PrivateCheckpoint:
    """An opaque private document; repr and the public exporter omit hidden data."""
    _serialized: str

    def __post_init__(self):
        try:
            document = json.loads(self._serialized, object_pairs_hook=_unique_object)
            _validate(document)
            object.__setattr__(self, "_serialized", canonical_json(document))
        except CheckpointError:
            raise
        except Exception as exc:
            raise CheckpointError("invalid_checkpoint_json") from exc

    @classmethod
    def create(cls, *, identity: Mapping, fingerprints: Mapping, runner_state: dict,
               environment_state: dict, public_state: PublicState, runner_phase="agent_ready"):
        return _make(identity=dict(identity), sequence=0, fingerprints=dict(fingerprints),
            runner_phase=runner_phase, runner_state=runner_state, environment_state=environment_state,
            public_state=public_state, action_receipts={})

    @classmethod
    def from_private_document(cls, document):
        return cls(canonical_json(_copy(document)))

    @property
    def digest(self):
        return json.loads(self._serialized)["checkpoint_sha256"]

    @property
    def sequence(self):
        return json.loads(self._serialized)["sequence"]

    def __repr__(self):
        return f"PrivateCheckpoint(sequence={self.sequence}, sha256={self.digest!r})"

    def public_payload(self):
        return _public(json.loads(self._serialized)["public_state"])

    def private_document(self):
        return json.loads(self._serialized)

    def runner_state(self):
        return json.loads(self._serialized)["runner_state"]

    def environment_state(self):
        return json.loads(self._serialized)["environment_state"]


def _fsync_directory(directory):
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _private_directory(path):
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    _require(path.is_dir() and not path.is_symlink() and path.stat().st_mode & 0o077 == 0,
             "private_directory_permissions_required")


def _read_private(path):
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        with os.fdopen(descriptor, "r", encoding="utf-8") as stream:
            info = os.fstat(stream.fileno())
            _require(stat.S_ISREG(info.st_mode) and info.st_mode & 0o077 == 0,
                     "private_file_permissions_required")
            return stream.read()
    except OSError as exc:
        raise CheckpointError("checkpoint_file_unavailable") from exc


def _atomic_write(path, text, *, exclusive=False):
    descriptor, temporary = tempfile.mkstemp(prefix="." + path.name + ".", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        if exclusive:
            try:
                os.link(temporary, path)
            except FileExistsError:
                _require(_read_private(path) == text, "immutable_history_conflict")
            os.unlink(temporary)
        else:
            os.replace(temporary, path)
        _fsync_directory(path.parent)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


class CheckpointStore:
    """One run/branch store, using immutable history and atomic current state.

    No method calls the environment or a model. Holders of a prepared receipt
    must first mark_dispatched durably, then perform the action once, then commit
    the full post-state. An action ID covers one dispatch transaction, which may
    contain a validated native multi-tool batch. A failed partial batch is still
    uncertain unless its post-state and feedback were committed.
    """
    def __init__(self, directory, *, identity, fingerprints):
        self.directory = Path(directory).absolute()
        self.identity = _identity(dict(identity))
        self.fingerprints = _fingerprints(dict(fingerprints))
        self.current = self.directory / "current.private.json"

    @contextmanager
    def _locked(self):
        _private_directory(self.directory)
        path = self.directory / ".checkpoint.lock"
        descriptor = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        with os.fdopen(descriptor, "a") as stream:
            _require(os.fstat(stream.fileno()).st_mode & 0o077 == 0, "private_file_permissions_required")
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise CheckpointError("checkpoint_store_busy") from exc
            try:
                yield
            finally:
                fcntl.flock(stream, fcntl.LOCK_UN)

    def _bound(self, checkpoint):
        _require(isinstance(checkpoint, PrivateCheckpoint), "private_checkpoint_object_required")
        document = checkpoint.private_document()
        _require(document["identity"] == self.identity, "checkpoint_identity_mismatch")
        _require(document["fingerprints"] == self.fingerprints, "checkpoint_fingerprint_mismatch")
        return checkpoint

    def load(self):
        _require(self.directory.is_dir() and not self.directory.is_symlink() and
                 self.directory.stat().st_mode & 0o077 == 0, "private_directory_permissions_required")
        return self._bound(PrivateCheckpoint(_read_private(self.current)))

    def _expected(self, expected_digest):
        checkpoint = self.load()
        _require(_sha(expected_digest) and checkpoint.digest == expected_digest, "stale_checkpoint_write")
        return checkpoint

    def _persist(self, checkpoint, *, initial=False):
        self._bound(checkpoint)
        history = self.directory / "history"
        _private_directory(history)
        path = history / f"{checkpoint.sequence:012d}-{checkpoint.digest}.private.json"
        text = checkpoint._serialized + "\n"
        _atomic_write(path, text, exclusive=True)
        _atomic_write(self.current, text, exclusive=initial)
        return checkpoint

    def initialize(self, checkpoint):
        with self._locked():
            _require(not self.current.exists(), "checkpoint_already_initialized")
            self._bound(checkpoint)
            document = checkpoint.private_document()
            _require(checkpoint.sequence == 0 and not document["action_receipts"], "initial_checkpoint_required")
            return self._persist(checkpoint, initial=True)

    @staticmethod
    def _next(current, *, runner_state=None, environment_state=None, public_state=None,
              runner_phase=None, receipts=None):
        document = current.private_document()
        receipts = receipts if receipts is not None else document["action_receipts"]
        receipts = {key: {**row, "aborted_sequence": row.get("aborted_sequence")}
                    for key, row in receipts.items()}
        return _make(identity=document["identity"], sequence=current.sequence + 1,
            fingerprints=document["fingerprints"],
            runner_phase=runner_phase if runner_phase is not None else document["runner_phase"],
            runner_state=runner_state if runner_state is not None else document["runner_state"],
            environment_state=environment_state if environment_state is not None else document["environment_state"],
            public_state=public_state if public_state is not None else build_public_state(**document["public_state"]),
            action_receipts=receipts)

    @staticmethod
    def _no_active(document):
        _require(all(row["status"] in {"committed", "aborted"} for row in document["action_receipts"].values()),
                 "uncommitted_action_exists")

    def save_state(self, *, expected_digest, runner_state, environment_state, public_state, runner_phase):
        with self._locked():
            current = self._expected(expected_digest)
            self._no_active(current.private_document())
            return self._persist(self._next(current, runner_state=runner_state,
                environment_state=environment_state, public_state=public_state, runner_phase=runner_phase))

    def prepare_action(self, action_id, action, *, expected_digest, runner_state):
        """runner_state must already contain the action's one budget reservation."""
        _require(_identifier(action_id), "invalid_action_id")
        action = _action(action)
        with self._locked():
            current = self._expected(expected_digest)
            document = current.private_document()
            receipts = document["action_receipts"]
            if action_id in receipts:
                _require(receipts[action_id]["action_sha256"] == _digest(action), "action_id_conflict")
                _require(receipts[action_id]["status"] != "dispatched", "uncertain_action")
                return current  # never apply caller-supplied counters twice
            self._no_active(document)
            receipts[action_id] = {"status": "prepared", "action": action, "action_sha256": _digest(action),
                "prepared_sequence": current.sequence + 1, "dispatched_sequence": None, "committed_sequence": None,
                "aborted_sequence": None}
            return self._persist(self._next(current, runner_state=runner_state,
                runner_phase="action_prepared", receipts=receipts))

    def recovery_for(self, action_id, action):
        current = self.load()
        receipt = current.private_document()["action_receipts"].get(action_id)
        _require(receipt is not None, "action_not_prepared")
        _require(receipt["action_sha256"] == _digest(_action(action)), "action_id_conflict")
        _require(receipt["status"] != "dispatched", "uncertain_action")
        return {"prepared": "dispatch_prepared", "committed": "already_committed",
                "aborted": "already_aborted"}[receipt["status"]]

    def mark_dispatched(self, action_id, *, expected_digest):
        with self._locked():
            current = self._expected(expected_digest)
            receipts = current.private_document()["action_receipts"]
            receipt = receipts.get(action_id)
            _require(receipt is not None, "action_not_prepared")
            _require(receipt["status"] != "dispatched", "uncertain_action")
            _require(receipt["status"] != "aborted", "action_already_aborted")
            _require(receipt["status"] == "prepared", "action_already_committed")
            receipt.update(status="dispatched", dispatched_sequence=current.sequence + 1)
            return self._persist(self._next(current, runner_phase="action_dispatched", receipts=receipts))

    def commit_action(self, action_id, *, expected_digest, runner_state, environment_state,
                      public_state, runner_phase="agent_ready"):
        with self._locked():
            current = self._expected(expected_digest)
            receipts = current.private_document()["action_receipts"]
            receipt = receipts.get(action_id)
            _require(receipt is not None and receipt["status"] == "dispatched", "action_not_dispatched")
            receipt.update(status="committed", committed_sequence=current.sequence + 1)
            return self._persist(self._next(current, runner_state=runner_state,
                environment_state=environment_state, public_state=public_state,
                runner_phase=runner_phase, receipts=receipts))

    def abort_prepared_action(self, action_id, *, expected_digest, runner_state,
                              environment_state, public_state, runner_phase="finished"):
        """Persist terminal non-dispatch; retain the caller's reserved counters.

        A dispatched action may never be aborted or silently rolled back. A
        committed receipt means a known outcome/post-state, not business success.
        """
        with self._locked():
            current = self._expected(expected_digest)
            receipts = current.private_document()["action_receipts"]
            receipt = receipts.get(action_id)
            _require(receipt is not None and receipt["status"] == "prepared", "action_not_prepared")
            receipt.update(status="aborted", aborted_sequence=current.sequence + 1)
            return self._persist(self._next(current, runner_state=runner_state,
                environment_state=environment_state, public_state=public_state,
                runner_phase=runner_phase, receipts=receipts))
