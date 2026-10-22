"""Network-free delegation protocol for the frozen FYP pilot design.

Only a trusted environment adapter may construct PublicState. Field allowlists
prevent accidentally passing a task/snapshot object; they cannot detect a hidden
answer pasted into otherwise public text. Semantic faithfulness remains an audit
question. This module does not implement a provider API or a benchmark evaluator.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping, Optional, Sequence


class ProtocolError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class BudgetExceeded(ProtocolError):
    pass


class ReservedChoice(str, Enum):
    NEED_MORE_INFORMATION = "need_more_information"
    NONE_SUITABLE = "none_suitable"


RESERVED_CHOICES = tuple(item.value for item in ReservedChoice)
_HIDDEN_KEYS = frozenset({
    "hidden", "hidden_state", "hidden_task", "hidden_goal", "private_state",
    "evaluation_criteria", "reward_basis", "reference_actions", "ground_truth",
    "nl_assertions", "expected_answer", "oracle", "user_scenario",
    "reasoning_content", "chain_of_thought", "reasoning",
})


def canonical_json(value: Any) -> str:
    """Stable JSON, preserving list order and rejecting NaN/non-JSON objects."""
    try:
        return json.dumps(value, sort_keys=True, ensure_ascii=False,
                          separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ProtocolError("invalid_json", str(exc)) from exc


def _public_json(value: Any, path: str = "public") -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            if not isinstance(key, str) or key.lower() in _HIDDEN_KEYS:
                raise ProtocolError("private_field", f"Forbidden field at {path}.{key}")
            _public_json(child, f"{path}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _public_json(child, f"{path}[{index}]")
    elif value is not None and type(value) not in (str, bool, int, float):
        raise ProtocolError("invalid_json", f"Non-JSON value at {path}")
    canonical_json(value)


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ProtocolError("invalid_field", f"{name} must be a nonempty string")
    return value


def _keys(value: Any, required: set, optional: set = frozenset()) -> dict:
    if not isinstance(value, dict):
        raise ProtocolError("invalid_shape", "Expected a JSON object")
    missing, extra = required - value.keys(), value.keys() - required - optional
    if missing or extra:
        raise ProtocolError("invalid_fields", f"Missing={sorted(missing)} extra={sorted(extra)}")
    return value


def _integer(value: Any, name: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ProtocolError("invalid_count", f"{name} must be an integer >= {minimum}")
    return value


def _restore_json(value: Any) -> Any:
    """Detached strict JSON for private protocol state; no public-field filter."""
    if isinstance(value, dict):
        if any(type(key) is not str for key in value):
            raise ProtocolError("invalid_restore_state", "State object keys must be strings")
        for child in value.values():
            _restore_json(child)
    elif isinstance(value, list):
        for child in value:
            _restore_json(child)
    elif value is not None and type(value) not in (str, bool, int, float):
        raise ProtocolError("invalid_restore_state", "State must contain only JSON values")
    return json.loads(canonical_json(value))


def _restore_require(condition: bool, message: str) -> None:
    if not condition:
        raise ProtocolError("invalid_restore_state", message)


def _restore_header(state: dict, state_type: str, fields: set) -> dict:
    state = _restore_json(state)
    _keys(state, fields | {"schema_version", "state_type"})
    _restore_require(type(state["schema_version"]) is int and state["schema_version"] == 1
                     and state["state_type"] == state_type, "Unsupported state schema")
    return state


def _trace_time(value: Any) -> None:
    _restore_require(type(value) in (int, float) and
                     (type(value) is int or math.isfinite(value)) and value >= 0,
                     "Trace time must be finite and nonnegative")


def _tool_definition(tool: dict) -> dict:
    if not isinstance(tool, dict):
        raise ProtocolError("invalid_tools", "A public tool must be a JSON object")
    if tool.get("type") == "function":
        _keys(tool, {"type", "function"})
        tool = tool["function"]
    return _keys(tool, {"name", "parameters"}, {"description", "strict"})


@dataclass(frozen=True)
class PublicState:
    """An immutable serialized public view; use build_public_state()."""
    _json: str

    def as_dict(self) -> dict:
        return json.loads(self._json)

    @property
    def state_id(self) -> str:
        return self.as_dict()["state_id"]

    @property
    def evidence_ids(self) -> frozenset:
        data = self.as_dict()
        return frozenset([data["observation"]["id"]] + [m["id"] for m in data["history"]])

    @property
    def tools_by_name(self) -> dict:
        return {_tool_definition(t)["name"]: _tool_definition(t) for t in self.as_dict()["tools"]}


def build_public_state(*, state_id: str, policy: str, tools: Sequence[dict],
                       observation: dict, history: Sequence[dict]) -> PublicState:
    """No task, evaluator, DB snapshot or hidden-user-state argument is accepted.

    observation is {id, content}; history entries use public message fields only.
    Token counting must happen after the adapter renders the full chat template.
    """
    _text(state_id, "state_id")
    _text(policy, "policy")
    _keys(observation, {"id", "content"})
    _text(observation["id"], "observation.id")
    ids = [observation["id"]]
    for message in history:
        _keys(message, {"id", "role", "content"}, {"tool_calls", "tool_call_id", "name"})
        _text(message["id"], "message.id")
        if not isinstance(message["role"], str) or message["role"] not in {"user", "assistant", "tool"}:
            raise ProtocolError("private_role", "Only public user/assistant/tool history is allowed")
        ids.append(message["id"])
    if len(ids) != len(set(ids)):
        raise ProtocolError("duplicate_evidence", "Evidence IDs must be unique")
    names = []
    for tool in tools:
        definition = _tool_definition(tool)
        names.append(_text(definition["name"], "tool.name"))
        if not isinstance(definition["parameters"], dict):
            raise ProtocolError("invalid_schema", "Tool parameters must be a JSON schema object")
    if len(names) != len(set(names)) or "decision_request" in names:
        raise ProtocolError("invalid_tools", "Public business tools must be unique and exclude decision_request")
    data = dict(state_id=state_id, policy=policy, tools=list(tools),
                observation=observation, history=list(history))
    _public_json(data)
    return PublicState(canonical_json(data))


def validate_schema(value: Any, schema: dict, *, partial: bool = False,
                    root: Optional[dict] = None, path: str = "arguments") -> None:
    """Validate a deliberately bounded JSON-schema subset, failing closed.

    Annotation keywords are ignored; unsupported validation keywords raise rather
    than silently claim validation. partial applies only to the bound top-level
    arguments; a bound nested parameter is a complete immutable value.
    """
    root = schema if root is None else root
    allowed = {"type", "properties", "required", "additionalProperties", "items",
               "enum", "const", "anyOf", "oneOf", "allOf", "$ref", "$defs",
               "definitions", "title", "description", "default", "examples",
               "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum",
               "minLength", "maxLength", "pattern", "minItems", "maxItems"}
    if not isinstance(schema, dict) or set(schema) - allowed:
        raise ProtocolError("unsupported_schema", f"Unsupported schema at {path}")
    if "$ref" in schema:
        ref = schema["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ProtocolError("unsupported_schema", "Only local JSON-schema references are supported")
        resolved = root
        try:
            for part in ref[2:].split("/"):
                resolved = resolved[part.replace("~1", "/").replace("~0", "~")]
        except (KeyError, TypeError) as exc:
            raise ProtocolError("invalid_schema", "Unresolved schema reference") from exc
        validate_schema(value, resolved, partial=partial, root=root, path=path)
    for keyword in ("anyOf", "oneOf", "allOf"):
        if keyword in schema:
            successes = 0
            for branch in schema[keyword]:
                try:
                    validate_schema(value, branch, partial=partial, root=root, path=path)
                    successes += 1
                except ProtocolError as exc:
                    if exc.code in {"unsupported_schema", "invalid_schema"}:
                        raise
            expected = len(schema[keyword]) if keyword == "allOf" else 1
            if (keyword == "anyOf" and not successes) or (keyword != "anyOf" and successes != expected):
                raise ProtocolError("schema_violation", f"{path}: {keyword} mismatch")
    types = schema.get("type")
    if types is not None:
        types = [types] if isinstance(types, str) else types
        checks = {"object": isinstance(value, dict), "array": isinstance(value, list),
                  "string": isinstance(value, str), "integer": type(value) is int,
                  "number": type(value) in (int, float) and math.isfinite(value),
                  "boolean": type(value) is bool, "null": value is None}
        if any(t not in checks for t in types):
            raise ProtocolError("unsupported_schema", "Unknown schema type")
        if not any(checks[t] for t in types):
            raise ProtocolError("schema_violation", f"{path}: type mismatch")
    if "enum" in schema and canonical_json(value) not in [canonical_json(v) for v in schema["enum"]]:
        raise ProtocolError("schema_violation", f"{path}: enum mismatch")
    if "const" in schema and canonical_json(value) != canonical_json(schema["const"]):
        raise ProtocolError("schema_violation", f"{path}: const mismatch")
    if isinstance(value, dict):
        properties = schema.get("properties", {})
        if not partial and set(schema.get("required", [])) - value.keys():
            raise ProtocolError("schema_violation", f"{path}: missing required parameter")
        for key, child in value.items():
            if key in properties:
                validate_schema(child, properties[key], root=root, path=f"{path}.{key}")
            elif schema.get("additionalProperties", True) is False:
                raise ProtocolError("schema_violation", f"{path}: unknown parameter {key}")
            elif isinstance(schema.get("additionalProperties"), dict):
                validate_schema(child, schema["additionalProperties"], root=root, path=f"{path}.{key}")
    if isinstance(value, list):
        for child in value:
            if "items" in schema:
                validate_schema(child, schema["items"], root=root, path=path + "[]")
    for low, high, size in (("minLength", "maxLength", len(value) if isinstance(value, str) else None),
                            ("minItems", "maxItems", len(value) if isinstance(value, list) else None),
                            ("minimum", "maximum", value if type(value) in (int, float) else None)):
        if size is not None and ((low in schema and size < schema[low]) or (high in schema and size > schema[high])):
            raise ProtocolError("schema_violation", f"{path}: range violation")
    if type(value) in (int, float):
        if ("exclusiveMinimum" in schema and value <= schema["exclusiveMinimum"]) or ("exclusiveMaximum" in schema and value >= schema["exclusiveMaximum"]):
            raise ProtocolError("schema_violation", f"{path}: exclusive range violation")
    if isinstance(value, str) and "pattern" in schema and re.search(schema["pattern"], value) is None:
        raise ProtocolError("schema_violation", f"{path}: pattern mismatch")


@dataclass(frozen=True)
class Candidate:
    id: str
    kind: str
    intent: str
    tool_name: Optional[str] = None
    _bound_json: str = "{}"
    _objects_json: str = "{}"

    @property
    def bound_arguments(self) -> dict:
        return json.loads(self._bound_json)

    def as_dict(self) -> dict:
        result = dict(id=self.id, kind=self.kind, intent=self.intent)
        if self.kind == "tool":
            result.update(tool_name=self.tool_name, bound_arguments=self.bound_arguments)
            if self._objects_json != "{}":
                result["object_bindings"] = json.loads(self._objects_json)
        return result


@dataclass(frozen=True)
class DecisionRequest:
    state: PublicState
    decision_type: str
    question: str
    evidence_ids: tuple
    candidates: tuple

    @property
    def state_id(self) -> str:
        return self.state.state_id

    def as_dict(self) -> dict:
        return dict(state_id=self.state_id, decision_type=self.decision_type,
                    question=self.question, evidence_ids=list(self.evidence_ids),
                    candidates=[c.as_dict() for c in self.candidates])

    @property
    def payload_json(self) -> str:
        return canonical_json({"state": self.state.as_dict(), "decision": self.as_dict(),
                               "reserved_choices": list(RESERVED_CHOICES)})

    @property
    def payload_hash(self) -> str:
        return hashlib.sha256(self.payload_json.encode()).hexdigest()


def parse_decision_request(payload: dict, state: PublicState) -> DecisionRequest:
    _keys(payload, {"state_id", "decision_type", "question", "evidence_ids", "candidates"})
    _public_json(payload)
    if payload["state_id"] != state.state_id:
        raise ProtocolError("state_mismatch", "Request must refer to the frozen current state")
    evidence = payload["evidence_ids"]
    if not isinstance(evidence, list) or not evidence or any(not isinstance(e, str) for e in evidence):
        raise ProtocolError("invalid_evidence", "At least one public evidence ID is required")
    if len(evidence) != len(set(evidence)) or not set(evidence) <= state.evidence_ids:
        raise ProtocolError("invalid_evidence", "Evidence IDs must be unique and public")
    raw = payload["candidates"]
    if not isinstance(raw, list) or not 2 <= len(raw) <= 5:
        raise ProtocolError("candidate_count", "Exactly 2 to 5 normal candidates are required")
    candidates = []
    for item in raw:
        _keys(item, {"id", "kind", "intent"}, {"tool_name", "bound_arguments", "object_bindings"})
        cid, intent = _text(item["id"], "candidate.id"), _text(item["intent"], "candidate.intent")
        if cid in RESERVED_CHOICES or cid in [c.id for c in candidates]:
            raise ProtocolError("candidate_id", "Candidate IDs must be unique and nonreserved")
        if item["kind"] == "message":
            if set(item) != {"id", "kind", "intent"}:
                raise ProtocolError("invalid_candidate", "Message candidates cannot bind tools")
            candidates.append(Candidate(cid, "message", intent))
        elif item["kind"] == "tool":
            tool_name = item.get("tool_name")
            if not isinstance(tool_name, str) or tool_name not in state.tools_by_name:
                raise ProtocolError("unknown_tool", "Candidate tool is not a public business tool")
            bound, objects = item.get("bound_arguments", {}), item.get("object_bindings", {})
            if not isinstance(bound, dict) or not isinstance(objects, dict):
                raise ProtocolError("invalid_candidate", "Bindings must be JSON objects")
            if any(k not in bound or canonical_json(v) != canonical_json(bound[k]) for k, v in objects.items()):
                raise ProtocolError("unbound_object", "Object bindings must also be bound arguments")
            validate_schema(bound, state.tools_by_name[tool_name]["parameters"], partial=True)
            candidates.append(Candidate(cid, "tool", intent, tool_name, canonical_json(bound), canonical_json(objects)))
        else:
            raise ProtocolError("invalid_candidate", "Candidate kind must be tool or message")
    return DecisionRequest(state, _text(payload["decision_type"], "decision_type"),
                           _text(payload["question"], "question"), tuple(evidence), tuple(candidates))


def select_choice(request: DecisionRequest, choice_id: str):
    if not isinstance(choice_id, str):
        raise ProtocolError("invalid_choice", "Judge must return exactly one string ID")
    if choice_id in RESERVED_CHOICES:
        return ReservedChoice(choice_id)
    for candidate in request.candidates:
        if candidate.id == choice_id:
            return candidate
    raise ProtocolError("invalid_choice", "Judge returned an unknown candidate ID")


def validate_execution(candidate: Candidate, execution: dict, state: PublicState) -> dict:
    """Locks tool/object/bound values. Semantic message intent is not proven."""
    _public_json(execution)
    if candidate.kind == "message":
        _keys(execution, {"kind", "content"})
        if execution["kind"] != "message":
            raise ProtocolError("intent_changed", "Executor changed the chosen action kind")
        _text(execution["content"], "content")
    else:
        _keys(execution, {"kind", "tool_name", "arguments"})
        if execution["kind"] != "tool" or execution["tool_name"] != candidate.tool_name:
            raise ProtocolError("intent_changed", "Executor changed the chosen tool")
        arguments = execution["arguments"]
        if not isinstance(arguments, dict):
            raise ProtocolError("invalid_execution", "Arguments must be an object")
        for key, value in candidate.bound_arguments.items():
            if key not in arguments or canonical_json(arguments[key]) != canonical_json(value):
                raise ProtocolError("binding_changed", f"Executor changed bound argument {key}")
        validate_schema(arguments, state.tools_by_name[candidate.tool_name]["parameters"])
    return json.loads(canonical_json(execution))


class TraceRecorder:
    def __init__(self, clock=time.monotonic):
        self._events = []
        self._clock = clock
        self._restored = False

    def record(self, event: str, **fields) -> dict:
        data = json.loads(canonical_json(fields))
        stamp = self._clock()
        if self._restored:
            _text(event, "event")
            _trace_time(stamp)
            if self._events and stamp < self._events[-1]["time"]:
                raise ProtocolError("trace_clock_regression", "Restored clock precedes preserved history")
        data.update(event=event, event_index=len(self._events), time=stamp)
        self._events.append(data)
        return json.loads(canonical_json(data))

    @property
    def events(self) -> list:
        return json.loads(canonical_json(self._events))

    def to_jsonl(self) -> str:
        return "".join(canonical_json(event) + "\n" for event in self._events)

    @staticmethod
    def _validated_events(events: list) -> list:
        events = _restore_json(events)
        _restore_require(isinstance(events, list), "Trace events must be an array")
        previous = 0
        for index, event in enumerate(events):
            _restore_require(isinstance(event, dict), "Trace event must be an object")
            _restore_require(type(event.get("event_index")) is int and event["event_index"] == index,
                             "Trace event indices must be consecutive from zero")
            _text(event.get("event"), "event")
            _trace_time(event.get("time"))
            _restore_require(event["time"] >= previous, "Trace times cannot go backwards")
            previous = event["time"]
        return events

    def export_state(self) -> dict:
        return {"schema_version": 1, "state_type": "trace_recorder",
                "events": self._validated_events(self._events)}

    @classmethod
    def from_state(cls, state: dict, *, clock=time.monotonic) -> "TraceRecorder":
        """Restore without re-emitting events; clock must share their time axis."""
        state = _restore_header(state, "trace_recorder", {"events"})
        restored = cls(clock=clock)
        restored._events = cls._validated_events(state["events"])
        restored._restored = True
        return restored


@dataclass(frozen=True)
class BudgetLimits:
    input_tokens: int = 7680
    generated_tokens: int = 24576
    business_actions: int = 40
    local_calls: int = 64
    judge_calls: int = 6
    combined_tokens: int = 15872

    def __post_init__(self):
        for key, value in self.__dict__.items():
            _integer(value, key)


@dataclass(frozen=True)
class CallTicket:
    call_id: int
    role: str
    local: bool
    is_judge: bool
    retry: int
    input_tokens: int
    requested_output_tokens: int
    authorized_output_tokens: int


class BudgetLedger:
    """Per-episode, no shared RNG. Every dispatched retry is another call.

    Unknown local failure usage conservatively consumes its reserved maximum and
    is marked unknown, never reported as observed generation. The adapter must
    dispatch only after start_call and always finish_call, including exceptions.
    """
    def __init__(self, limits: BudgetLimits = BudgetLimits(), trace: Optional[TraceRecorder] = None):
        self.limits, self.trace = limits, trace if trace is not None else TraceRecorder()
        self.local_calls = self.judge_calls = self.business_actions = 0
        self.generated_tokens = self.observed_generated_tokens = 0
        self.unknown_usage_calls = 0
        self._pending = {}
        self._next_call_id = 0
        self._restored_terminal_budget_violation = False

    @property
    def remaining_generated_tokens(self) -> int:
        reserved = sum(t.authorized_output_tokens for t in self._pending.values() if t.local)
        return max(0, self.limits.generated_tokens - self.generated_tokens - reserved)

    @property
    def can_delegate(self) -> bool:
        return not self._restored_terminal_budget_violation and self.judge_calls < self.limits.judge_calls

    def _deny(self, resource: str):
        self.trace.record("budget_denied", resource=resource, counters=self.snapshot())
        raise BudgetExceeded(resource, f"Budget exhausted or exceeded: {resource}")

    def start_call(self, *, role: str, local: bool, is_judge: bool = False,
                   input_tokens: int = 0, max_output_tokens: int = 0, retry: int = 0) -> CallTicket:
        if self._restored_terminal_budget_violation:
            self._deny("generated_tokens")
        _text(role, "role")
        for name, value in (("input_tokens", input_tokens), ("max_output_tokens", max_output_tokens), ("retry", retry)):
            _integer(value, name)
        if type(local) is not bool or type(is_judge) is not bool:
            raise ProtocolError("invalid_call", "local/is_judge must be booleans")
        if retry > 1:
            raise ProtocolError("retry_limit", "At most one explicit network retry is allowed")
        if is_judge and not self.can_delegate:
            self._deny("judge_calls")
        authorized = 0
        if local:
            if any(t.local for t in self._pending.values()):
                raise ProtocolError("concurrent_local_call", "Only one in-flight local call per episode")
            if self.local_calls >= self.limits.local_calls:
                self._deny("local_calls")
            if input_tokens > self.limits.input_tokens:
                self._deny("input_tokens")
            if max_output_tokens <= 0:
                raise ProtocolError("invalid_call", "Local generation needs a positive output limit")
            if input_tokens + max_output_tokens > self.limits.combined_tokens:
                self._deny("combined_tokens")
            authorized = min(max_output_tokens, self.remaining_generated_tokens)
            if not authorized:
                self._deny("generated_tokens")
        ticket = CallTicket(self._next_call_id, role, local, is_judge, retry,
                            input_tokens, max_output_tokens, authorized)
        self._next_call_id += 1
        self.local_calls += int(local)
        self.judge_calls += int(is_judge)
        self._pending[ticket.call_id] = ticket
        self.trace.record("call_started", **ticket.__dict__)
        return ticket

    def finish_call(self, ticket: CallTicket, *, success: bool,
                    generated_tokens: Optional[int] = None, error: Optional[str] = None,
                    usage: Optional[dict] = None) -> dict:
        if not isinstance(ticket, CallTicket) or self._pending.get(ticket.call_id) is not ticket:
            raise ProtocolError("unknown_call", "Call already finished or not owned by this ledger")
        if type(success) is not bool:
            raise ProtocolError("invalid_call", "success must be a boolean")
        if generated_tokens is not None:
            _integer(generated_tokens, "generated_tokens")
        if usage is not None:
            canonical_json(usage)
        missing_usage = ticket.local and generated_tokens is None
        charged = (ticket.authorized_output_tokens if missing_usage else generated_tokens or 0) if ticket.local else 0
        if ticket.local:
            self.generated_tokens += charged
            self.observed_generated_tokens += generated_tokens or 0
            self.unknown_usage_calls += int(missing_usage)
        del self._pending[ticket.call_id]
        violation = ticket.local and (charged > ticket.authorized_output_tokens or self.generated_tokens > self.limits.generated_tokens)
        event = self.trace.record("call_finished", call_id=ticket.call_id, role=ticket.role,
                                  local=ticket.local, is_judge=ticket.is_judge, success=success,
                                  generated_tokens=generated_tokens, budget_charge_tokens=charged,
                                  usage_unknown=missing_usage, usage=usage, error=error,
                                  budget_violation=violation)
        if violation:
            raise BudgetExceeded("generated_tokens", "Provider exceeded authorized output; usage and failure retained")
        if missing_usage and success:
            raise ProtocolError("missing_usage", "Successful local response lacks generation usage; reservation retained as charge")
        return event

    def cancel_before_dispatch(self, ticket: CallTicket, *, reason: str) -> None:
        """Only for a confirmed pre-network rejection, never a timeout/unknown call.

        IDs and trace remain append-only. No model call or generation occurred, so
        release its reservation and call counters without fabricating usage.
        """
        if not isinstance(ticket, CallTicket) or self._pending.get(ticket.call_id) is not ticket:
            raise ProtocolError("unknown_call", "Call already finished or not owned by this ledger")
        _text(reason, "reason")
        del self._pending[ticket.call_id]
        self.local_calls -= int(ticket.local)
        self.judge_calls -= int(ticket.is_judge)
        self.trace.record("call_not_dispatched", call_id=ticket.call_id, role=ticket.role, reason=reason)

    def record_action(self, action: dict) -> int:
        """Reserve/count before dispatch; environment failures do not refund it."""
        if self._restored_terminal_budget_violation:
            self._deny("generated_tokens")
        if not isinstance(action, dict) or action.get("kind") not in ("tool", "message") or action.get("tool_name") == "decision_request":
            raise ProtocolError("internal_action", "Only business actions may reach the environment")
        if action["kind"] == "message":
            _keys(action, {"kind", "content"})
            _text(action["content"], "content")
        else:
            _keys(action, {"kind", "tool_name", "arguments"})
            _text(action["tool_name"], "tool_name")
            if not isinstance(action["arguments"], dict):
                raise ProtocolError("invalid_action", "Tool arguments must be an object")
        canonical_json(action)
        if self.business_actions >= self.limits.business_actions:
            self._deny("business_actions")
        self.business_actions += 1
        self.trace.record("business_action_started", action_number=self.business_actions, action=action)
        return self.business_actions

    def snapshot(self) -> dict:
        return dict(local_calls=self.local_calls, judge_calls=self.judge_calls,
                    business_actions=self.business_actions, generated_tokens=self.generated_tokens,
                    observed_generated_tokens=self.observed_generated_tokens,
                    unknown_usage_calls=self.unknown_usage_calls,
                    reserved_output_tokens=sum(t.authorized_output_tokens for t in self._pending.values() if t.local),
                    pending_call_ids=sorted(self._pending))

    def pending_ticket(self, call_id: int) -> CallTicket:
        """Return the owned object needed by finish/cancel, never a copied ticket."""
        _integer(call_id, "call_id")
        try:
            return self._pending[call_id]
        except KeyError as exc:
            raise ProtocolError("unknown_call", "No pending call with this ID") from exc

    def export_state(self) -> dict:
        counters = {name: getattr(self, name) for name in (
            "local_calls", "judge_calls", "business_actions", "generated_tokens",
            "observed_generated_tokens", "unknown_usage_calls")}
        terminal = self._restored_terminal_budget_violation or any(
            event.get("event") == "call_finished" and event.get("budget_violation") is True
            for event in self.trace.events)
        return _restore_json({"schema_version": 1, "state_type": "budget_ledger",
            "limits": self.limits.__dict__, "counters": counters,
            "next_call_id": self._next_call_id,
            "pending": [self._pending[key].__dict__ for key in sorted(self._pending)],
            "terminal_budget_violation": terminal})

    @staticmethod
    def _restored_ticket(data: dict, limits: BudgetLimits) -> CallTicket:
        _keys(data, set(CallTicket.__dataclass_fields__))
        _text(data["role"], "role")
        for name in ("call_id", "retry", "input_tokens", "requested_output_tokens", "authorized_output_tokens"):
            _integer(data[name], name)
        _restore_require(type(data["local"]) is bool and type(data["is_judge"]) is bool
                         and data["retry"] <= 1, "Invalid call flags or retry count")
        if data["local"]:
            _restore_require(data["input_tokens"] <= limits.input_tokens and
                0 < data["authorized_output_tokens"] <= data["requested_output_tokens"] and
                data["input_tokens"] + data["requested_output_tokens"] <= limits.combined_tokens,
                "Invalid local call reservation")
        else:
            _restore_require(data["authorized_output_tokens"] == 0, "Remote call reserves no local generation")
        return CallTicket(**data)

    @classmethod
    def from_state(cls, state: dict, *, trace: Optional[TraceRecorder] = None,
                   expected_limits: Optional[BudgetLimits] = None) -> "BudgetLedger":
        """Restore counters/ticket identity without replaying accounting events.

        Passing the full shared trace additionally checks the accounting history.
        Without it, only structural/numeric consistency can be established.
        Financial reservations belong to the external ledger and are untouched.
        """
        state = _restore_header(state, "budget_ledger", {
            "limits", "counters", "next_call_id", "pending", "terminal_budget_violation"})
        _keys(state["limits"], set(BudgetLimits.__dataclass_fields__))
        limits = BudgetLimits(**state["limits"])
        if expected_limits is not None and limits != expected_limits:
            raise ProtocolError("restore_limits_mismatch", "Frozen limits differ from checkpoint")
        names = {"local_calls", "judge_calls", "business_actions", "generated_tokens",
                 "observed_generated_tokens", "unknown_usage_calls"}
        counters = _keys(state["counters"], names)
        for name, value in counters.items():
            _integer(value, name)
        _integer(state["next_call_id"], "next_call_id")
        _restore_require(type(state["terminal_budget_violation"]) is bool and isinstance(state["pending"], list),
                         "Invalid terminal flag or pending calls")
        pending = [cls._restored_ticket(value, limits) for value in state["pending"]]
        ids = [ticket.call_id for ticket in pending]
        _restore_require(ids == sorted(set(ids)) and all(i < state["next_call_id"] for i in ids),
                         "Pending IDs must be unique, ordered and below next_call_id")
        locals_pending = sum(ticket.local for ticket in pending)
        judges_pending = sum(ticket.is_judge for ticket in pending)
        _restore_require(locals_pending <= 1 and locals_pending <= counters["local_calls"]
                         and judges_pending <= counters["judge_calls"], "Pending counts exceed recorded calls")
        for name in ("local_calls", "judge_calls", "business_actions"):
            _restore_require(counters[name] <= getattr(limits, name), "Call/action counter exceeds limits")
        _restore_require(max(counters["local_calls"], counters["judge_calls"], len(pending)) <= state["next_call_id"],
                         "Call counters exceed allocated IDs")
        unknown = counters["unknown_usage_calls"]
        difference = counters["generated_tokens"] - counters["observed_generated_tokens"]
        _restore_require(0 <= unknown <= counters["local_calls"] - locals_pending and
                         difference >= unknown and (unknown > 0 or difference == 0),
                         "Observed and conservative generation accounting disagree")
        reserved = sum(ticket.authorized_output_tokens for ticket in pending if ticket.local)
        _restore_require(state["terminal_budget_violation"] or counters["generated_tokens"] + reserved <= limits.generated_tokens,
                         "Generation exceeds limits without a recorded terminal violation")
        if trace is not None:
            _restore_require(isinstance(trace, TraceRecorder), "Expected a TraceRecorder")
            cls._check_accounting_trace(state, trace)
        restored = cls(limits, trace)
        for name, value in counters.items():
            setattr(restored, name, value)
        restored._next_call_id = state["next_call_id"]
        restored._pending = {ticket.call_id: ticket for ticket in pending}
        restored._restored_terminal_budget_violation = state["terminal_budget_violation"]
        return restored

    @classmethod
    def _check_accounting_trace(cls, state: dict, trace: TraceRecorder) -> None:
        """Check historical arithmetic without calling ledger mutation methods."""
        limits = BudgetLimits(**state["limits"])
        counters = {name: 0 for name in state["counters"]}
        pending, next_id, terminal = {}, 0, False
        for event in TraceRecorder._validated_events(trace.events):
            kind = event["event"]
            if kind == "call_started":
                _restore_require(set(CallTicket.__dataclass_fields__) <= event.keys(), "Incomplete call start event")
                ticket = cls._restored_ticket({name: event[name] for name in CallTicket.__dataclass_fields__}, limits)
                _restore_require(ticket.call_id == next_id, "Call allocation history is not consecutive")
                if ticket.local:
                    _restore_require(not any(t.local for t in pending.values()), "Overlapping local call history")
                    available = max(0, limits.generated_tokens - counters["generated_tokens"])
                    _restore_require(ticket.authorized_output_tokens == min(ticket.requested_output_tokens, available),
                                     "Reservation disagrees with remaining generation budget")
                next_id += 1
                pending[ticket.call_id] = ticket
                counters["local_calls"] += int(ticket.local)
                counters["judge_calls"] += int(ticket.is_judge)
                _restore_require(counters["local_calls"] <= limits.local_calls and
                                 counters["judge_calls"] <= limits.judge_calls, "Call history exceeds limits")
            elif kind in ("call_finished", "call_not_dispatched"):
                call_id = event.get("call_id")
                _integer(call_id, "call_id")
                _restore_require(call_id in pending, "Finish/cancel has no pending start")
                ticket = pending.pop(call_id)
                _restore_require(event.get("role") == ticket.role, "Call role differs from its reservation")
                if kind == "call_not_dispatched":
                    _text(event.get("reason"), "reason")
                    counters["local_calls"] -= int(ticket.local)
                    counters["judge_calls"] -= int(ticket.is_judge)
                    continue
                _restore_require({"success", "local", "is_judge", "generated_tokens",
                    "budget_charge_tokens", "usage_unknown", "budget_violation"} <= event.keys(),
                    "Incomplete call completion event")
                _restore_require(type(event.get("success")) is bool and
                    type(event.get("local")) is bool and event["local"] == ticket.local and
                    type(event.get("is_judge")) is bool and event["is_judge"] == ticket.is_judge,
                    "Invalid call completion flags")
                generated = event.get("generated_tokens")
                if generated is not None:
                    _integer(generated, "generated_tokens")
                unknown = ticket.local and generated is None
                charged = (ticket.authorized_output_tokens if unknown else generated or 0) if ticket.local else 0
                _restore_require(type(event.get("usage_unknown")) is bool and event["usage_unknown"] == unknown
                    and type(event.get("budget_charge_tokens")) is int and event["budget_charge_tokens"] == charged,
                    "Call charge differs from completion usage")
                if ticket.local:
                    counters["generated_tokens"] += charged
                    counters["observed_generated_tokens"] += generated or 0
                    counters["unknown_usage_calls"] += int(unknown)
                violation = ticket.local and (charged > ticket.authorized_output_tokens or
                                               counters["generated_tokens"] > limits.generated_tokens)
                _restore_require(type(event.get("budget_violation")) is bool and event["budget_violation"] == violation,
                                 "Call budget violation flag is inconsistent")
                terminal = terminal or violation
            elif kind == "business_action_started":
                counters["business_actions"] += 1
                _restore_require(type(event.get("action_number")) is int and
                                 event["action_number"] == counters["business_actions"],
                                 "Action reservation history is not consecutive")
        actual_pending = [pending[key].__dict__ for key in sorted(pending)]
        if (counters != state["counters"] or next_id != state["next_call_id"] or
                actual_pending != state["pending"] or terminal != state["terminal_budget_violation"]):
            raise ProtocolError("restore_trace_mismatch", "Budget state differs from preserved accounting history")


def stable_seed(*, design: str, protocol: str, task_id: str, repeat: int,
                role: str, local_call: int, retry: int = 0) -> int:
    """No arm/worker/completion-order component: B/C share the same role map."""
    for name, value in (("design", design), ("protocol", protocol), ("task_id", task_id), ("role", role)):
        _text(value, name)
    for name, value in (("repeat", repeat), ("local_call", local_call), ("retry", retry)):
        _integer(value, name)
    payload = canonical_json([design, protocol, task_id, repeat, role, local_call, retry])
    return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:8], "big") % (2**31)


class DelegationSession:
    """Finite-state policy for one request, including at most one rebuild."""
    def __init__(self, request: DecisionRequest, trace: Optional[TraceRecorder] = None):
        self.request = request
        self.trace = trace if trace is not None else TraceRecorder()
        self.phase, self.rebuilds, self.repairs = "awaiting_judge", 0, {}
        self.selection = None
        self.trace.record("decision_requested", payload_hash=request.payload_hash, payload=json.loads(request.payload_json))

    def choose(self, choice_id: str):
        if self.phase != "awaiting_judge":
            raise ProtocolError("invalid_transition", "Not awaiting a judge")
        try:
            choice = select_choice(self.request, choice_id)
        except ProtocolError as exc:
            self.phase = "failed"
            self.trace.record("protocol_failure", code=exc.code, raw_choice=choice_id)
            raise
        self.trace.record("judge_choice", choice_id=choice_id, payload_hash=self.request.payload_hash)
        if choice == ReservedChoice.NONE_SUITABLE:
            if self.rebuilds >= 1:
                self.phase = "failed"
                self.trace.record("protocol_failure", code="rebuild_limit")
                raise ProtocolError("rebuild_limit", "No suitable choice after the single allowed rebuild")
            self.phase = "awaiting_rebuild"
        elif choice == ReservedChoice.NEED_MORE_INFORMATION:
            self.phase = "awaiting_information_action"
        else:
            self.phase, self.selection = "awaiting_execution", choice
        return choice

    def rebuild(self, request: DecisionRequest) -> None:
        if self.phase != "awaiting_rebuild" or request.state._json != self.request.state._json:
            raise ProtocolError("invalid_transition", "Rebuild requires the same complete frozen public state")
        self.request, self.phase = request, "awaiting_judge"
        self.rebuilds += 1
        self.trace.record("decision_rebuilt", payload_hash=request.payload_hash, payload=json.loads(request.payload_json))

    def record_invalid(self, stage: str, error: str) -> bool:
        """Return True once for request/execution repair; False means terminal."""
        if stage not in {"request", "execution"} or self.phase in {"failed", "complete"}:
            raise ProtocolError("invalid_transition", "Repair is allowed only for active request/execution format errors")
        attempts = self.repairs.get(stage, 0)
        self.trace.record("invalid_output", stage=stage, error=error, repair_index=attempts)
        if attempts >= 1:
            self.phase = "failed"
            self.trace.record("protocol_failure", code="repair_limit", stage=stage)
            return False
        self.repairs[stage] = attempts + 1
        return True

    def complete_execution(self, execution: dict) -> dict:
        if self.phase != "awaiting_execution":
            raise ProtocolError("invalid_transition", "No selected intent awaits execution")
        action = validate_execution(self.selection, execution, self.request.state)
        self.phase = "complete"
        self.trace.record("intent_execution_validated", action=action)
        return action

    def complete_information_action(self, action: dict, *, allowed_query_tools: Sequence[str] = ()) -> dict:
        if self.phase != "awaiting_information_action":
            raise ProtocolError("invalid_transition", "No information action is pending")
        if not isinstance(action, dict):
            raise ProtocolError("invalid_information_action", "Information action must be a JSON object")
        if action.get("kind") == "message":
            candidate = Candidate("clarify", "message", "Ask for missing public information")
        elif isinstance(action.get("tool_name"), str) and action.get("tool_name") in allowed_query_tools and action.get("tool_name") in self.request.state.tools_by_name:
            candidate = Candidate("query", "tool", "Query missing public information", action["tool_name"])
        else:
            raise ProtocolError("invalid_information_action", "Only one public clarification or allowlisted query; no recursive delegation")
        result = validate_execution(candidate, action, self.request.state)
        self.phase = "complete"
        self.trace.record("information_action_validated", action=result)
        return result

    def export_state(self) -> dict:
        """Private checkpoint state; the payload remains the same public request."""
        return _restore_json({"schema_version": 1, "state_type": "delegation_session",
            "payload": json.loads(self.request.payload_json), "payload_hash": self.request.payload_hash,
            "public_state_hash": hashlib.sha256(self.request.state._json.encode()).hexdigest(),
            "phase": self.phase, "rebuilds": self.rebuilds, "repairs": self.repairs,
            "selection_id": self.selection.id if self.selection is not None else None})

    @classmethod
    def from_state(cls, state: dict, *, trace: Optional[TraceRecorder] = None,
                   expected_state: Optional[PublicState] = None) -> "DelegationSession":
        """Validate and restore without emitting a new request or judge choice.

        With a full trace, this must be its latest delegation session; recorded
        choices, transitions and repair/rebuild counts are checked read-only.
        Without a trace only internal structure and payload/state hashes can be
        checked. No historical provider call is replayed.
        """
        state = _restore_header(state, "delegation_session", {
            "payload", "payload_hash", "public_state_hash", "phase", "rebuilds", "repairs", "selection_id"})
        request = cls._restored_request(state["payload"], state["payload_hash"])
        public = request.state
        if state["public_state_hash"] != hashlib.sha256(public._json.encode()).hexdigest():
            raise ProtocolError("restore_public_state_mismatch", "Public state hash mismatch")
        if expected_state is not None:
            _restore_require(isinstance(expected_state, PublicState), "Expected a PublicState")
            if expected_state._json != public._json:
                raise ProtocolError("restore_public_state_mismatch", "Frozen public state differs from checkpoint")
        _restore_require(isinstance(state["phase"], str) and state["phase"] in {
            "awaiting_judge", "awaiting_rebuild", "awaiting_information_action",
            "awaiting_execution", "complete", "failed"}, "Unknown delegation phase")
        _restore_require(type(state["rebuilds"]) is int and state["rebuilds"] in (0, 1),
                         "At most one request rebuild is allowed")
        _restore_require(state["phase"] != "awaiting_rebuild" or state["rebuilds"] == 0,
                         "A second rebuild cannot be pending")
        repairs = state["repairs"]
        _restore_require(isinstance(repairs, dict) and set(repairs) <= {"request", "execution"} and
                         all(type(value) is int and value == 1 for value in repairs.values()),
                         "Repair state must preserve at most one attempt per stage")
        selection = None
        if state["selection_id"] is not None:
            _restore_require(isinstance(state["selection_id"], str), "Selection ID must be a string or null")
            selection = select_choice(request, state["selection_id"])
            _restore_require(isinstance(selection, Candidate), "Reserved choices cannot become an execution selection")
        if state["phase"] == "awaiting_execution":
            _restore_require(selection is not None, "Execution requires an ordinary selected candidate")
        elif state["phase"] in {"awaiting_judge", "awaiting_rebuild", "awaiting_information_action"}:
            _restore_require(selection is None, "No ordinary selection exists in this phase")
        if trace is not None:
            _restore_require(isinstance(trace, TraceRecorder), "Expected a TraceRecorder")
            cls._check_session_trace(state, trace)
        restored = cls.__new__(cls)
        restored.request = request
        restored.trace = trace if trace is not None else TraceRecorder()
        restored.phase, restored.rebuilds = state["phase"], state["rebuilds"]
        restored.repairs, restored.selection = repairs, selection
        return restored

    @staticmethod
    def _restored_request(payload: dict, payload_hash: str) -> DecisionRequest:
        payload = _keys(payload, {"state", "decision", "reserved_choices"})
        _keys(payload["state"], {"state_id", "policy", "tools", "observation", "history"})
        public = build_public_state(**payload["state"])
        request = parse_decision_request(payload["decision"], public)
        if canonical_json(payload) != request.payload_json or payload_hash != request.payload_hash:
            raise ProtocolError("restore_payload_mismatch", "Request payload or hash differs from its normalized contract")
        return request

    @classmethod
    def _check_session_trace(cls, state: dict, trace: TraceRecorder) -> None:
        """Validate the latest session's events without constructing a session."""
        events = TraceRecorder._validated_events(trace.events)
        starts = [i for i, event in enumerate(events) if event["event"] == "decision_requested"]
        _restore_require(bool(starts), "Delegation checkpoint lacks a request event")
        first = events[starts[-1]]
        request = cls._restored_request(first.get("payload"), first.get("payload_hash"))
        public_json = request.state._json
        phase, rebuilds, repairs, selection = "awaiting_judge", 0, {}, None
        for event in events[starts[-1] + 1:]:
            kind = event["event"]
            if kind == "decision_rebuilt":
                _restore_require(phase == "awaiting_rebuild" and rebuilds == 0,
                                 "Request rebuild history exceeds its permitted transition")
                request = cls._restored_request(event.get("payload"), event.get("payload_hash"))
                _restore_require(request.state._json == public_json, "Rebuild changed the frozen public state")
                phase, rebuilds = "awaiting_judge", 1
            elif kind == "judge_choice":
                _restore_require(phase == "awaiting_judge" and event.get("payload_hash") == request.payload_hash,
                                 "Judge choice is not bound to the pending request")
                choice = select_choice(request, event.get("choice_id"))
                if choice == ReservedChoice.NONE_SUITABLE:
                    phase = "failed" if rebuilds else "awaiting_rebuild"
                elif choice == ReservedChoice.NEED_MORE_INFORMATION:
                    phase = "awaiting_information_action"
                else:
                    phase, selection = "awaiting_execution", choice
            elif kind == "invalid_output" and "raw_request" not in event:
                # The runner's raw-request parser has its own repair index and
                # emits raw_request. Only session.record_invalid owns repairs.
                stage, index = event.get("stage"), event.get("repair_index")
                _restore_require(isinstance(stage, str) and stage in {"request", "execution"} and
                    phase not in {"failed", "complete"} and type(index) is int and
                    index == repairs.get(stage, 0), "Session repair history is inconsistent")
                if index:
                    phase = "failed"
                else:
                    repairs[stage] = 1
            elif kind == "protocol_failure":
                code = event.get("code")
                if code == "invalid_choice":
                    _restore_require(phase == "awaiting_judge" and "raw_choice" in event,
                                     "Invalid-choice failure has no pending judge")
                    try:
                        select_choice(request, event["raw_choice"])
                    except ProtocolError:
                        phase = "failed"
                    else:
                        raise ProtocolError("restore_trace_mismatch", "Reported invalid choice is actually valid")
                elif code == "rebuild_limit":
                    _restore_require(phase == "failed" and rebuilds == 1,
                                     "Rebuild-limit failure lacks its triggering choice")
                elif code == "repair_limit":
                    _restore_require(phase == "failed" and isinstance(event.get("stage"), str) and
                                     repairs.get(event["stage"]) == 1,
                                     "Repair-limit failure lacks its triggering attempt")
                else:
                    raise ProtocolError("restore_trace_mismatch", "Unknown delegation failure event")
            elif kind == "intent_execution_validated":
                _restore_require(phase == "awaiting_execution" and selection is not None,
                                 "Intent execution lacks an ordinary selected choice")
                validate_execution(selection, event.get("action"), request.state)
                phase = "complete"
            elif kind == "information_action_validated":
                _restore_require(phase == "awaiting_information_action", "No information action was selected")
                action = event.get("action")
                _restore_require(isinstance(action, dict), "Invalid recorded information action")
                if action.get("kind") == "message":
                    candidate = Candidate("clarify", "message", "Recorded public clarification")
                else:
                    name = action.get("tool_name")
                    _restore_require(isinstance(name, str) and name in request.state.tools_by_name,
                                     "Recorded information tool is unavailable")
                    candidate = Candidate("query", "tool", "Recorded public query", name)
                # The caller-frozen runner config binds the query allowlist;
                # the session can check the actual schema and transition only.
                validate_execution(candidate, action, request.state)
                phase = "complete"
        if (request.payload_hash != state["payload_hash"] or phase != state["phase"] or
                rebuilds != state["rebuilds"] or repairs != state["repairs"] or
                (selection.id if selection is not None else None) != state["selection_id"]):
            raise ProtocolError("restore_trace_mismatch", "Delegation state differs from preserved session history")
