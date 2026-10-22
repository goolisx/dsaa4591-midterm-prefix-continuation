"""Synchronous, dependency-injected A--E episode runner; no provider/network code.

Callbacks receive a JSON request and return {message, usage} for local calls or
{choice_id, usage?} for Jev. Local usage requires completion_tokens; count_tokens
must count the actual chat template including every prompt/tool part. An adapter
exception is retried once only when its ``retryable`` attribute is exactly True.
Known partial usage can be attached as ``generated_tokens`` and ``usage``.

Only environment.agent_view() enters prompts. Evaluation, private snapshots,
simulator transport, durable output files and money limits belong to the driver.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass, field, replace
from typing import Callable, Optional, Tuple

from .protocol import (
    BudgetExceeded, BudgetLedger, BudgetLimits, Candidate, DelegationSession,
    ProtocolError, PublicState, ReservedChoice, TraceRecorder, build_public_state,
    canonical_json, parse_decision_request, stable_seed, validate_execution,
)


ACTOR_INSTRUCTION = (
    "Follow the domain policy. Use the provided tools or respond to the user."
)
DELEGATION_INSTRUCTION = (
    "Usually act directly. If plausible next intentions have materially different "
    "consequences and you cannot choose, use decision_request with 2 to 5 concrete "
    "candidates. Cite public evidence IDs and bind known target objects/conditions. "
    "Each candidate describes one next action, not a sequence. Asking the user is "
    "a message candidate with only id, kind and intent. For tool candidates, omit "
    "unknown arguments instead of inserting null or other placeholders. "
    "You may directly clarify missing user facts. The judge sees the same public "
    "information and is neither omniscient nor guaranteed to be stronger."
)
JUDGE_INSTRUCTION = (
    "Choose exactly one candidate ID using the complete public state and policy. "
    "You may instead choose need_more_information: Need additional public information "
    "before selecting an intention. Or none_suitable: None of the supplied candidate "
    "intentions is suitable. Do not assume "
    "hidden facts. Return only JSON: {\"choice_id\": \"the exact ID\"}."
)
EXECUTOR_INSTRUCTION = (
    ACTOR_INSTRUCTION + " Execute exactly the one selected intention. Do not change its action "
    "kind, selected tool, target objects or bound arguments. Only fill unbound "
    "parameters or write the selected message."
)
DECISION_TOOL = {"type": "function", "function": {
    "name": "decision_request", "description": (
        "Ask a separate judge to choose one next action from 2 to 5 candidates. "
        "Each candidate is one tool invocation OR one message to the user, not a sequence. "
        "Use only known public facts; omit unknown argument values rather than guessing or using placeholders."),
    "parameters": {"type": "object", "properties": {
        "state_id": {"type": "string"}, "decision_type": {"type": "string"},
        "question": {"type": "string"},
        "evidence_ids": {"type": "array", "items": {"type": "string"}, "minItems": 1},
        "candidates": {"type": "array", "minItems": 2, "maxItems": 5, "items": {
            "oneOf": [
                {"type": "object", "description": (
                    "One message to the user, including asking for missing information. "
                    "Use exactly id, kind and intent; omit all tool and binding fields, even empty ones."),
                 "properties": {
                    "id": {"type": "string", "minLength": 1},
                    "kind": {"type": "string", "const": "message"},
                    "intent": {"type": "string", "minLength": 1,
                               "description": "The purpose of one next message to the user."}},
                 "required": ["id", "kind", "intent"], "additionalProperties": False},
                {"type": "object", "description": "One invocation of an available public business tool.",
                 "properties": {
                    "id": {"type": "string", "minLength": 1},
                    "kind": {"type": "string", "const": "tool"},
                    "intent": {"type": "string", "minLength": 1,
                               "description": "The purpose of this single next tool invocation."},
                    "tool_name": {"type": "string", "minLength": 1,
                                  "description": "Exact name of a tool in the complete public state."},
                    "bound_arguments": {"type": "object", "description": (
                        "Optional partial arguments whose values are already known from public evidence. "
                        "Each supplied value must match the named tool's parameter schema and is locked "
                        "during execution. Omit unknown parameters; do not use null or another placeholder "
                        "for missing information. A known null value is allowed only if the parameter "
                        "schema explicitly accepts null. A supplied nested value must be complete.")},
                    "object_bindings": {"type": "object", "description": (
                        "Optional known target-object bindings. Every key/value must also occur "
                        "identically in bound_arguments. Omit unknown bindings.")}},
                 "required": ["id", "kind", "intent", "tool_name"], "additionalProperties": False},
            ]}},
    }, "required": ["state_id", "decision_type", "question", "evidence_ids", "candidates"],
        "additionalProperties": False},
}}
_BUDGET_FAILURE_CODES = frozenset({"cost_limit_before_call", "cost_limit",
    "reservation_bound_exceeded", "output_limit_reached", "output_budget_exceeded",
    "input_tokens", "combined_tokens"})
_PROTOCOL_FAILURE_CODES = frozenset({"missing_usage", "missing_token_usage", "invalid_usage",
    "empty_output", "invalid_decision_response", "token_count_changed", "tokenization_mismatch",
    "invalid_choices", "incomplete_or_filtered_response", "invalid_assistant_message",
    "unparsed_reasoning_in_content"})


class InfrastructureFailure(RuntimeError):
    pass


@dataclass(frozen=True)
class RunnerConfig:
    arm: str
    task_id: str
    repeat: int = 101
    design: str = "design-v3-a100"
    protocol: str = "proposed-v2"
    output_tokens: int = 4096
    limits: BudgetLimits = field(default_factory=BudgetLimits)
    deadline_seconds: float = 3600.0
    allowed_query_tools: Tuple[str, ...] = ()

    def __post_init__(self):
        if self.arm not in {"A", "B", "C", "D", "E"}:
            raise ValueError("arm must be A, B, C, D or E")
        if not isinstance(self.task_id, str) or not self.task_id:
            raise ValueError("task_id must be a nonempty string")
        if type(self.output_tokens) is not int or self.output_tokens <= 0:
            raise ValueError("output_tokens must be a positive integer")
        if self.deadline_seconds <= 0:
            raise ValueError("deadline_seconds must be positive")

    @property
    def effective_limits(self):
        return replace(self.limits, generated_tokens=self.limits.generated_tokens * 2) if self.arm == "E" else self.limits

    @property
    def effective_output_tokens(self):
        return self.output_tokens * (2 if self.arm == "E" else 1)


@dataclass
class EpisodeResult:
    status: str
    termination_reason: str
    arm: str
    task_id: str
    repeat: int
    elapsed_seconds: float
    budget: dict
    role_ordinals: dict
    final_view: Optional[dict]
    trace: list
    error: Optional[dict] = None

    def as_dict(self):
        return json.loads(canonical_json(self.__dict__))


def _assistant_payload(message: dict):
    """Return ('decision_request', raw arguments) or ('action', normalized action)."""
    if not isinstance(message, dict) or message.get("role", "assistant") != "assistant":
        raise ProtocolError("invalid_message", "Expected an assistant message")
    calls = message.get("tool_calls")
    if calls is None:
        calls = []
    if not isinstance(calls, list):
        raise ProtocolError("invalid_tool_call", "tool_calls must be a list")
    if message.get("content") is not None and not isinstance(message.get("content"), str):
        raise ProtocolError("invalid_message", "Assistant content must be text or null")
    if calls:
        actions = []
        for call in calls:
            if not isinstance(call, dict) or call.get("type", "function") != "function":
                raise ProtocolError("invalid_tool_call", "Expected a function tool call")
            function = call.get("function")
            if not isinstance(function, dict) or not isinstance(function.get("name"), str):
                raise ProtocolError("invalid_tool_call", "Missing tool name")
            arguments = function.get("arguments")
            if function["name"] == "decision_request":
                if len(calls) != 1:
                    raise ProtocolError("mixed_delegation", "decision_request must be the only tool call")
                return "decision_request", arguments
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except ValueError as exc:
                    raise ProtocolError("invalid_arguments", "Tool arguments are not valid JSON") from exc
            actions.append({"kind": "tool", "tool_name": function["name"], "arguments": arguments})
        return ("action", actions[0]) if len(actions) == 1 else ("actions", actions)
    return "action", {"kind": "message", "content": message.get("content")}


def _environment_message(actions: list, first_number: int, narration=None) -> dict:
    if actions[0]["kind"] == "message":
        return {"role": "assistant", "content": actions[0]["content"]}
    return {"role": "assistant", "content": narration, "tool_calls": [{
        "id": f"business-{first_number + index:04d}", "type": "function", "function": {
            "name": action["tool_name"], "arguments": canonical_json(action["arguments"])}}
        for index, action in enumerate(actions)]}


class EpisodeRunner:
    def __init__(self, environment, *, config: RunnerConfig,
                 local_generate: Callable[[dict], dict], count_tokens: Callable[[dict], int],
                 jev_decide: Optional[Callable[[dict], dict]] = None,
                 trace: Optional[TraceRecorder] = None, clock=time.monotonic):
        self.environment, self.config = environment, config
        self.local_generate, self.count_tokens, self.jev_decide = local_generate, count_tokens, jev_decide
        self.clock = clock
        self.trace = trace if trace is not None else TraceRecorder(clock=clock)
        self.ledger = BudgetLedger(config.effective_limits, self.trace)
        self.role_ordinals = {}
        self.started = None
        self.view = None

    def _deadline(self):
        if self.clock() - self.started >= self.config.deadline_seconds:
            raise BudgetExceeded("episode_deadline", "Episode elapsed-time deadline reached")

    def _state(self) -> PublicState:
        view = self.view
        history = []
        for index, message in enumerate(view["messages"]):
            if not isinstance(message, dict):
                raise ProtocolError("invalid_public_view", "Public messages must be objects")
            allowed = {"role", "content", "tool_calls", "tool_call_id", "name"}
            if set(message) - allowed:
                raise ProtocolError("invalid_public_view", "Adapter must strip private/provider message fields")
            history.append({"id": f"message-{index:04d}", **message})
        observation = {"id": "current-observation", "content": history[-1] if history else "No public message yet."}
        return build_public_state(state_id=f"state-{self.ledger.business_actions:04d}",
            policy=view["policy"], tools=view["tools"], observation=observation, history=history)

    def _call(self, *, role: str, messages: list, tools: list, is_judge=False,
              local=True, extra: Optional[dict] = None) -> dict:
        ordinal = self.role_ordinals.get(role, 0)
        self.role_ordinals[role] = ordinal + 1
        for retry in range(2):
            self._deadline()
            request = dict(arm=self.config.arm, role=role, purpose=role, messages=messages,
                tools=tools, local=local, is_judge=is_judge, retry=retry,
                seed=stable_seed(design=self.config.design, protocol=self.config.protocol,
                    task_id=self.config.task_id, repeat=self.config.repeat, role=role,
                    local_call=ordinal, retry=retry),
                max_output_tokens=self.config.effective_output_tokens)
            if extra:
                request.update(extra)
            count = self.count_tokens(request)
            if type(count) is not int or count < 0:
                raise ProtocolError("invalid_token_count", "Token counter must return a nonnegative integer")
            # Count C against the same public judge prompt budget, even though its
            # provider tokenizer/usage units may differ from the local tokenizer.
            if count > self.ledger.limits.input_tokens:
                self.trace.record("context_overflow", role=role, input_tokens=count,
                                  limit=self.ledger.limits.input_tokens)
                raise BudgetExceeded("input_tokens", "Complete prompt exceeds common input limit")
            ticket = self.ledger.start_call(role=role, local=local, is_judge=is_judge,
                input_tokens=count, max_output_tokens=request["max_output_tokens"] if local else 0, retry=retry)
            request["input_tokens"] = count
            if local:
                request["max_output_tokens"] = ticket.authorized_output_tokens
            self.trace.record("model_request", call_id=ticket.call_id, request=request,
                prompt_hash=hashlib.sha256(canonical_json({"messages": messages, "tools": tools}).encode()).hexdigest())
            call_started = self.clock()
            try:
                callback = self.local_generate if local else self.jev_decide
                if callback is None:
                    raise InfrastructureFailure("No Jev callback was configured")
                response = callback(json.loads(canonical_json(request)))
            except Exception as exc:
                code = getattr(exc, "code", None)
                generated = getattr(exc, "generated_tokens", None)
                usage = getattr(exc, "usage", None)
                if generated is None and isinstance(usage, dict):
                    generated = usage.get("completion_tokens", usage.get("output_tokens"))
                if type(generated) is not int or generated < 0:
                    generated = None
                provider_metadata = getattr(exc, "provider_metadata", {})
                self.trace.record("model_exception", call_id=ticket.call_id,
                    elapsed_seconds=self.clock() - call_started, exception_type=type(exc).__name__,
                    code=code, error=str(exc), generated_tokens=generated,
                    public_response=getattr(exc, "public_response", None), provider_metadata=provider_metadata)
                undispatched = (isinstance(provider_metadata, dict) and
                                provider_metadata.get("generation_dispatched") is False)
                if code == "cost_limit_before_call" or undispatched:
                    self.ledger.cancel_before_dispatch(ticket, reason=code)
                else:
                    self.ledger.finish_call(ticket, success=False, generated_tokens=generated,
                                            error=f"{type(exc).__name__}: {exc}", usage=usage)
                if code in _BUDGET_FAILURE_CODES:
                    raise BudgetExceeded(code, f"{role}: {exc}") from exc
                if code in _PROTOCOL_FAILURE_CODES:
                    raise ProtocolError(code, f"{role}: {exc}") from exc
                transient = (getattr(exc, "retryable", False) is True or
                    getattr(exc, "timed_out", False) is True or
                    getattr(exc, "status_code", None) in {408, 429, 500, 502, 503, 504})
                if transient and retry == 0:
                    self.trace.record("network_retry", role=role, next_retry=1)
                    continue
                raise InfrastructureFailure(f"{role}: {type(exc).__name__}: {exc}") from exc
            # Retain a normalized response before parsing or validating it.
            if not isinstance(response, dict):
                self.ledger.finish_call(ticket, success=False, error="Response is not a JSON object")
                raise ProtocolError("invalid_response", "Callback must return an object")
            usage = response.get("usage")
            generated = usage.get("completion_tokens") if isinstance(usage, dict) else None
            if local and generated is not None and (type(generated) is not int or generated < 0):
                self.ledger.finish_call(ticket, success=False, error="Malformed completion token usage")
                raise ProtocolError("invalid_usage", "completion_tokens must be a nonnegative integer")
            self.trace.record("model_response", call_id=ticket.call_id,
                elapsed_seconds=self.clock() - call_started, response=response)
            self.ledger.finish_call(ticket, success=True, generated_tokens=generated if local else None, usage=usage)
            if local and isinstance(usage, dict) and usage.get("prompt_tokens", count) > self.ledger.limits.input_tokens:
                raise BudgetExceeded("input_tokens", "Provider reported prompt larger than counted input limit")
            self._deadline()
            return response
        raise AssertionError("Unreachable retry state")

    def _actor(self, state: PublicState, *, delegate: bool) -> dict:
        instruction = ACTOR_INSTRUCTION
        if delegate:
            instruction += " " + DELEGATION_INSTRUCTION
            instruction += f" Current state_id: {state.state_id}. Public evidence IDs: {canonical_json(sorted(state.evidence_ids))}."
            instruction += " message-NNNN IDs are zero-based positions in the public messages below, excluding this system prompt; current-observation is the latest public message."
        return self._call(role="actor", messages=[
            {"role": "system", "content": self.view["policy"] + "\n\n" + instruction},
            *self.view["messages"]], tools=self.view["tools"] + ([DECISION_TOOL] if delegate else []))

    def _request(self, raw, state: PublicState, *, role="request_repair"):
        for repair in range(2):
            try:
                value = json.loads(raw) if isinstance(raw, str) else raw
                return parse_decision_request(value, state)
            except (ProtocolError, ValueError) as exc:
                self.trace.record("invalid_output", stage="request", repair_index=repair,
                                  error=str(exc), raw_request=raw)
                if repair:
                    raise ProtocolError("repair_limit", "Request invalid after one format repair") from exc
                response = self._call(role=role, messages=[
                    {"role": "system", "content": "Repair the invalid decision_request once. Return one decision_request tool call, keeping the complete frozen public state."},
                    {"role": "user", "content": canonical_json({"state": state.as_dict(), "invalid_request": raw, "error": str(exc)})}],
                    tools=[DECISION_TOOL])
                kind, raw = _assistant_payload(response.get("message"))
                if kind != "decision_request":
                    raise ProtocolError("invalid_repair", "Request repair must return decision_request")

    def _judge(self, request):
        messages = [{"role": "system", "content": JUDGE_INSTRUCTION},
                    {"role": "user", "content": request.payload_json}]
        response = self._call(role="judge", messages=messages, tools=[], is_judge=True,
            local=self.config.arm == "B", extra={"decision_payload": json.loads(request.payload_json),
                                                 "payload_hash": request.payload_hash})
        if self.config.arm == "C":
            return response.get("choice_id")
        message = response.get("message")
        if not isinstance(message, dict) or message.get("tool_calls"):
            raise ProtocolError("invalid_choice", "Judge must return one choice ID")
        try:
            choice = json.loads(message.get("content", ""))
        except (ValueError, TypeError) as exc:
            raise ProtocolError("invalid_choice", "Judge output must be JSON with one choice_id") from exc
        if not isinstance(choice, dict) or set(choice) != {"choice_id"}:
            raise ProtocolError("invalid_choice", "Judge output must contain only choice_id")
        return choice["choice_id"]

    def _execute_selection(self, session: DelegationSession, *, information=False) -> Tuple[dict, Optional[str]]:
        state = session.request.state
        if information:
            allowed = set(self.config.allowed_query_tools)
            tools = [tool for tool in state.as_dict()["tools"]
                     if (tool.get("function", tool))["name"] in allowed]
            instruction = ACTOR_INSTRUCTION + " Ask one public clarification, or use exactly one provided information-query tool. Do not delegate again."
            selection = {"choice_id": "need_more_information"}
        else:
            selection = session.selection.as_dict()
            tools = [tool for tool in state.as_dict()["tools"]
                     if (tool.get("function", tool))["name"] == session.selection.tool_name] if session.selection.kind == "tool" else []
            instruction = EXECUTOR_INSTRUCTION
        extra = {"state": state.as_dict(), "selection": selection}
        for repair in range(2):
            response = self._call(role="executor" if not repair else "execution_repair",
                messages=[{"role": "system", "content": instruction},
                          {"role": "user", "content": canonical_json(extra)}], tools=tools)
            try:
                kind, action = _assistant_payload(response.get("message"))
                if kind != "action":
                    raise ProtocolError("invalid_execution", "Execution must realize one selected action without delegation")
                if information:
                    validated = session.complete_information_action(action, allowed_query_tools=self.config.allowed_query_tools)
                else:
                    validated = session.complete_execution(action)
                return validated, response["message"].get("content")
            except ProtocolError as exc:
                if not session.record_invalid("execution", f"{exc.code}: {exc}"):
                    raise ProtocolError("repair_limit", "Execution invalid after one format repair") from exc
                extra.update(invalid_message=response.get("message"), repair_error=str(exc))
        raise AssertionError("Unreachable execution repair state")

    def _delegate(self, raw, state):
        session = DelegationSession(self._request(raw, state), self.trace)
        while True:
            choice = session.choose(self._judge(session.request))
            if choice == ReservedChoice.NONE_SUITABLE:
                response = self._call(role="candidate_rebuild", messages=[
                    {"role": "system", "content": "The judge chose none_suitable. Rebuild 2 to 5 candidates once and call decision_request using the same complete public state."},
                    {"role": "user", "content": session.request.payload_json}], tools=[DECISION_TOOL])
                kind, raw = _assistant_payload(response.get("message"))
                if kind != "decision_request":
                    raise ProtocolError("invalid_rebuild", "Rebuild must return decision_request")
                session.rebuild(self._request(raw, state))
            elif choice == ReservedChoice.NEED_MORE_INFORMATION:
                return self._execute_selection(session, information=True)
            else:
                return self._execute_selection(session)

    def run(self) -> EpisodeResult:
        if self.started is not None:
            raise RuntimeError("An EpisodeRunner may run only once")
        self.started = self.clock()
        error, reason, status = None, "unknown", "infrastructure_failure"
        self.trace.record("episode_started", arm=self.config.arm, task_id=self.config.task_id,
            repeat=self.config.repeat, design=self.config.design, protocol=self.config.protocol,
            limits=self.ledger.limits.__dict__, output_tokens=self.config.effective_output_tokens,
            seed_mapping="design/protocol/task/repeat/role/per-role-episode-call/retry")
        try:
            self.view = self.environment.reset()
            initialized = self.clock()
            self.trace.record("episode_ready", initialization_seconds=initialized - self.started,
                              primary_latency_starts="initial_public_input_available")
            self.started = initialized
            while not self.view["done"]:
                self._deadline()
                if self.ledger.business_actions >= self.ledger.limits.business_actions:
                    raise BudgetExceeded("business_actions", "No further business action is permitted")
                state = self._state()
                self.trace.record("public_state", state=state.as_dict())
                enabled = self.config.arm in {"B", "C"} and self.ledger.can_delegate
                response = self._actor(state, delegate=enabled)
                kind, action = _assistant_payload(response.get("message"))
                narration = response["message"].get("content")
                if kind == "decision_request":
                    if not enabled:
                        raise ProtocolError("unauthorized_delegation", "decision_request is unavailable for this call")
                    try:
                        action, narration = self._delegate(action, state)
                    except BudgetExceeded as exc:
                        if exc.code != "judge_calls":
                            raise
                        self.trace.record("delegation_budget_fallback", policy="frozen_native_small")
                        continue
                    actions = [action]
                else:
                    actions = action if kind == "actions" else [action]
                    validated = []
                    for action in actions:
                        if action["kind"] == "tool":
                            if action["tool_name"] not in state.tools_by_name:
                                raise ProtocolError("unknown_tool", "Native action uses an unavailable tool")
                            candidate = Candidate("native", "tool", "Native model action", action["tool_name"])
                        else:
                            candidate = Candidate("native", "message", "Native model message")
                        validated.append(validate_execution(candidate, action, state))
                    actions = validated
                self._deadline()
                if len(actions) > self.ledger.limits.business_actions - self.ledger.business_actions:
                    self.trace.record("action_batch_denied", requested_actions=len(actions),
                                      remaining_actions=self.ledger.limits.business_actions - self.ledger.business_actions)
                    raise BudgetExceeded("business_actions", "Whole native tool batch exceeds remaining action budget")
                numbers = [self.ledger.record_action(action) for action in actions]
                action_started = self.clock()
                try:
                    self.view = self.environment.step(_environment_message(actions, numbers[0], narration))
                except Exception as exc:
                    self.trace.record("business_action_failed", action_numbers=numbers,
                        elapsed_seconds=self.clock() - action_started, error=f"{type(exc).__name__}: {exc}")
                    raise
                self.trace.record("business_action_finished", action_numbers=numbers,
                    elapsed_seconds=self.clock() - action_started, done=self.view["done"],
                    termination_reason=self.view.get("termination_reason"))
                self._deadline()
            reason = self.view.get("termination_reason") or "environment_done"
            status = "completed" if reason == "user_stop" else "environment_failure"
        except BudgetExceeded as exc:
            status, reason = "budget_exhausted", exc.code
            error = {"type": type(exc).__name__, "code": exc.code, "message": str(exc)}
        except ProtocolError as exc:
            status, reason = "protocol_failure", exc.code
            error = {"type": type(exc).__name__, "code": exc.code, "message": str(exc)}
        except Exception as exc:
            code = getattr(exc, "code", None)
            if code in _BUDGET_FAILURE_CODES:
                status, reason = "budget_exhausted", code
            elif code in _PROTOCOL_FAILURE_CODES:
                status, reason = "protocol_failure", code
            else:
                status, reason = "infrastructure_failure", "infrastructure_error"
            error = {"type": type(exc).__name__, "code": code, "message": str(exc)}
        if status != "completed":
            self.trace.record("episode_failed", status=status, reason=reason, error=error)
            try:
                if not self.view or not self.view.get("done"):
                    adapter_reason = "infrastructure_error"
                    if status == "budget_exhausted":
                        adapter_reason = ("timeout" if reason == "episode_deadline" else
                            "context_window_exceeded" if reason in {"input_tokens", "combined_tokens"} else "max_steps")
                    self.environment.terminate(reason=adapter_reason)
                self.view = self.environment.agent_view()
            except Exception as exc:
                self.trace.record("termination_record_failed", error=f"{type(exc).__name__}: {exc}")
        elapsed = self.clock() - self.started
        self.trace.record("episode_finished", status=status, termination_reason=reason,
                          elapsed_seconds=elapsed, budget=self.ledger.snapshot())
        return EpisodeResult(status, reason, self.config.arm, self.config.task_id,
            self.config.repeat, elapsed, self.ledger.snapshot(), dict(self.role_ordinals),
            self.view, self.trace.events, error)


def run_episode(environment, **kwargs) -> EpisodeResult:
    """Run one new episode. Completion is not a claim of evaluator success."""
    return EpisodeRunner(environment, **kwargs).run()


class ResumableEpisodeRunner(EpisodeRunner):
    """Explicit opt-in phase machine; the historical CLI runner is unchanged.

    ``start()`` performs one fresh reset and saves the first checkpoint only once
    the initial public input exists. ``advance()`` performs one phase; ``run()``
    continues until terminal. ``from_checkpoint(...)`` never calls reset.
    Initialization in flight is intentionally not resumable. The caller must
    retain that failed attempt instead of automatically creating another one.

    Model requests persist prepared/dispatched/received states before consuming
    their response or error. A recovered dispatched request without a received
    outcome is uncertain and never resent. A received transport error follows
    the existing one-retry policy, with a new ticket and retry seed. Business
    steps use the store's action receipts; a native multi-tool batch is one
    dispatch, with one budget charge per tool and its narration retained.

    Only the adapter's public view enters model requests. Checkpoints contain
    private simulator/environment state and must stay private. Six fingerprint
    hashes bind caller-frozen manifests, not independently loaded weights.
    The financial ledger and remote provider RNG are never restored. Continuous
    recovery counts wall-clock downtime against the remaining deadline; no
    pause/resume or L2 causal-intervention policy is implicitly introduced.

    This class is not enabled by the existing CLI, scheduler or evaluator.
    Every phase currently saves the full trace and private environment in an
    immutable history record. Cumulative storage can grow quadratically with
    trajectory length; disk use and latency on real long trajectories have not
    been accepted. Do not enable it across batch Q runs on a space-limited GPU
    instance based on fake tests or the single-action cal21 mechanical fixture.
    """
    _PHASES = frozenset({"new", "actor_ready", "actor_response", "request_parse",
        "request_repair_response", "judge_ready", "judge_response", "rebuild_ready",
        "rebuild_response", "executor_ready", "executor_response", "action_ready",
        "action_prepared", "call_prepared", "call_dispatched", "call_received",
        "call_retry", "finished"})
    _MACHINE_KEYS = frozenset({"frozen_state", "delegate_enabled", "request_raw",
        "request_repair_index", "request_source", "execution_extra", "information",
        "actions", "narration", "action_numbers", "action_id", "call", "response"})

    def __init__(self, environment, *, checkpoint_store, wall_clock=time.time, **kwargs):
        super().__init__(environment, **kwargs)
        from .checkpoint import CheckpointStore, CheckpointError
        if not isinstance(checkpoint_store, CheckpointStore):
            raise CheckpointError("checkpoint_store_required")
        if checkpoint_store.identity["task_id"] != self.config.task_id:
            raise CheckpointError("checkpoint_identity_mismatch")
        self.store, self.wall_clock = checkpoint_store, wall_clock
        self.phase, self.session, self._checkpoint, self._result = "new", None, None, None
        self._poisoned = False
        self.machine = dict(frozen_state=None, delegate_enabled=False, request_raw=None,
            request_repair_index=0, request_source=None, execution_extra=None, information=False,
            actions=None, narration=None, action_numbers=[], action_id=None, call=None, response=None)

    @staticmethod
    def _copy(value):
        return json.loads(canonical_json(value))

    @staticmethod
    def _require(condition, code="invalid_runner_checkpoint"):
        from .checkpoint import CheckpointError
        if not condition:
            raise CheckpointError(code)

    def _elapsed(self):
        return max(0.0, self.clock() - self.started) if self.started is not None else 0.0

    def export_state(self):
        """Private, versioned complete interpreter state, not a model payload."""
        elapsed = self._result.elapsed_seconds if self._result else self._elapsed()
        return self._copy({"schema_version": 1, "state_type": "resumable_episode_runner",
            "config": asdict(self.config), "phase": self.phase,
            "role_ordinals": self.role_ordinals, "ledger": self.ledger.export_state(),
            "trace": self.trace.export_state(), "machine": self.machine,
            "delegation": self.session.export_state() if self.session else None,
            "timing": {"elapsed_seconds": elapsed, "saved_at_unix": self.wall_clock(),
                       "remaining_seconds": max(0.0, self.config.deadline_seconds - elapsed),
                       "deadline_mode": "continuous"},
            "terminal_result": self._result.as_dict() if self._result else None})

    def _environment_snapshot(self):
        # The complete runner state lives once in the enclosing checkpoint.
        # An adapter-only snapshot with this empty hint is not a harness resume.
        # Preserve insertion order inside the environment. Upstream tools emit
        # JSON strings from nested dictionaries; canonicalizing the raw DB can
        # otherwise change the next public observation's literal token stream.
        return {"private_benchmark_state": True, "snapshot_encoding": "ordered-json-v1",
                "snapshot_json": json.dumps(self.environment.snapshot(runner_state={}),
                                            ensure_ascii=False, allow_nan=False, separators=(",", ":"))}

    @classmethod
    def _decode_environment(cls, encoded):
        cls._require(isinstance(encoded, dict) and set(encoded) == {
            "private_benchmark_state", "snapshot_encoding", "snapshot_json"} and
            encoded["private_benchmark_state"] is True and
            encoded["snapshot_encoding"] == "ordered-json-v1" and isinstance(encoded["snapshot_json"], str))
        def unique(pairs):
            result = {}
            for key, value in pairs:
                cls._require(key not in result, "duplicate_environment_key")
                result[key] = value
            return result
        result = json.loads(encoded["snapshot_json"], object_pairs_hook=unique)
        canonical_json(result)  # reject nonfinite/non-JSON values without reordering
        cls._require(isinstance(result, dict) and result.get("private_benchmark_state") is True)
        return result

    def _persist(self, *, action_method=None):
        from .checkpoint import PrivateCheckpoint
        try:
            state = self.export_state()
            if action_method == "prepare":
                self._checkpoint = self.store.prepare_action(self.machine["action_id"],
                    self.machine["actions"], expected_digest=self._checkpoint.digest, runner_state=state)
            elif action_method == "dispatch":
                self._checkpoint = self.store.mark_dispatched(self.machine["action_id"],
                    expected_digest=self._checkpoint.digest)
            else:
                kwargs = dict(runner_state=state, environment_state=self._environment_snapshot(),
                              public_state=self._state(), runner_phase=self.phase)
                if self._checkpoint is None:
                    checkpoint = PrivateCheckpoint.create(identity=self.store.identity,
                        fingerprints=self.store.fingerprints, **kwargs)
                    self._checkpoint = self.store.initialize(checkpoint)
                else:
                    kwargs["expected_digest"] = self._checkpoint.digest
                    if action_method == "commit":
                        self._checkpoint = self.store.commit_action(self.machine["action_id"], **kwargs)
                    elif action_method == "abort":
                        self._checkpoint = self.store.abort_prepared_action(self.machine["action_id"], **kwargs)
                    else:
                        self._checkpoint = self.store.save_state(**kwargs)
        except BaseException:
            # A failed durable write never grants permission to dispatch. The
            # caller must reload current; mutating this object again is unsafe.
            self._poisoned = True
            raise
        return self._checkpoint

    def start(self):
        self._require(self.phase == "new" and not self.store.current.exists(),
                      "fresh_runner_or_empty_store_required")
        self.started = self.clock()
        self.trace.record("episode_started", arm=self.config.arm, task_id=self.config.task_id,
            repeat=self.config.repeat, design=self.config.design, protocol=self.config.protocol,
            limits=self.ledger.limits.__dict__, output_tokens=self.config.effective_output_tokens,
            seed_mapping="design/protocol/task/repeat/role/per-role-episode-call/retry")
        try:
            self.view = self.environment.reset()
        except Exception as exc:
            self.trace.record("episode_initialization_failed", primary_latency_valid=False,
                              initialization_seconds=self._elapsed(), error=str(exc))
            self._fail(exc, persist=False)
            return self._result
        initialized = self.clock()
        self.trace.record("episode_ready", initialization_seconds=initialized - self.started,
                          primary_latency_starts="initial_public_input_available")
        self.started, self.phase = initialized, "actor_ready"
        self._persist()
        return None

    @classmethod
    def from_checkpoint(cls, environment, *, checkpoint_store, **kwargs):
        """Load a quiescent/received checkpoint; reject unknown dispatch first.

        Refusing unknown actions before adapter.restore avoids rolling an actual
        irreversible write back to the pre-dispatch database snapshot.
        """
        checkpoint = checkpoint_store.load()
        document = checkpoint.private_document()
        state = checkpoint.runner_state()
        cls._require(isinstance(state, dict) and set(state) == {"schema_version", "state_type",
            "config", "phase", "role_ordinals", "ledger", "trace", "machine", "delegation",
            "timing", "terminal_result"})
        cls._require(state["schema_version"] == 1 and type(state["schema_version"]) is int and
                     state["state_type"] == "resumable_episode_runner")
        cls._require(state["phase"] in cls._PHASES - {"new"})
        receipts = document["action_receipts"]
        cls._require(not any(r["status"] == "dispatched" for r in receipts.values()), "uncertain_action")
        cls._require(state["phase"] != "call_dispatched", "uncertain_model_call")
        cls._require(document["runner_phase"] == state["phase"])
        runner = cls(environment, checkpoint_store=checkpoint_store, **kwargs)
        cls._require(state["config"] == runner._copy(asdict(runner.config)), "runner_config_mismatch")
        timing = state["timing"]
        cls._require(isinstance(timing, dict) and set(timing) == {
            "elapsed_seconds", "saved_at_unix", "remaining_seconds", "deadline_mode"})
        cls._require(timing["deadline_mode"] == "continuous")
        for key in ("elapsed_seconds", "saved_at_unix", "remaining_seconds"):
            cls._require(type(timing[key]) in (int, float) and math.isfinite(timing[key]) and timing[key] >= 0)
        cls._require(timing["remaining_seconds"] == max(0.0,
            runner.config.deadline_seconds - timing["elapsed_seconds"]))
        now = runner.wall_clock()
        cls._require(math.isfinite(now) and now >= timing["saved_at_unix"], "checkpoint_wall_clock_regression")
        events = state["trace"].get("events", []) if isinstance(state["trace"], dict) else []
        last_time = events[-1].get("time", 0) if events else 0
        cls._require(type(last_time) in (int, float) and math.isfinite(last_time))
        offset = max(0.0, last_time - runner.clock())
        runner.trace = TraceRecorder.from_state(state["trace"], clock=lambda: runner.clock() + offset)
        runner.ledger = BudgetLedger.from_state(state["ledger"], trace=runner.trace,
                                               expected_limits=runner.config.effective_limits)
        ordinals = state["role_ordinals"]
        cls._require(isinstance(ordinals, dict) and all(isinstance(k, str) and k and
            type(v) is int and v >= 0 for k, v in ordinals.items()))
        runner.role_ordinals = runner._copy(ordinals)
        runner.machine = runner._copy(state["machine"])
        runner.phase = state["phase"]
        runner._validate_machine()
        frozen = runner.machine["frozen_state"]
        runner.session = (DelegationSession.from_state(state["delegation"], trace=runner.trace,
            expected_state=build_public_state(**frozen) if frozen else None)
            if state["delegation"] is not None else None)
        runner._validate_phase()
        prepared = {key: row for key, row in receipts.items() if row["status"] == "prepared"}
        if runner.phase == "action_prepared":
            cls._require(set(prepared) == {runner.machine["action_id"]} and
                         prepared[runner.machine["action_id"]]["action"] == runner.machine["actions"])
        else:
            cls._require(not prepared)
        if runner.phase not in {"actor_ready", "finished"}:
            cls._require(runner.machine["frozen_state"] == checkpoint.public_payload(),
                         "frozen_public_state_mismatch")
        runner.started = runner.clock() - timing["elapsed_seconds"] - (now - timing["saved_at_unix"])
        runner._checkpoint = checkpoint
        terminal = state["terminal_result"]
        cls._require((terminal is not None) == (runner.phase == "finished"))
        if terminal is not None:
            cls._require(isinstance(terminal, dict) and
                terminal.get("budget") == runner.ledger.snapshot() and
                terminal.get("role_ordinals") == runner.role_ordinals and
                terminal.get("trace") == runner.trace.events and
                terminal.get("elapsed_seconds") == timing["elapsed_seconds"])
            runner._result = EpisodeResult(**terminal)
        runner.view = environment.restore(cls._decode_environment(checkpoint.environment_state()))
        # Prepared actions have already charged action counters while the
        # recorded public state is still the pre-action view/state ID.
        actual = runner._state().as_dict()
        if runner.phase == "action_prepared":
            before_count = runner.ledger.business_actions - len(runner.machine["actions"])
            cls._require(before_count >= 0)
            actual["state_id"] = f"state-{before_count:04d}"
        cls._require(actual == checkpoint.public_payload(), "restored_public_view_mismatch")
        if runner.phase == "actor_ready" and runner.view["done"]:
            # A complete post-step observation was already committed before
            # death. Restart delay cannot turn that observed completion into
            # additional task latency or erase its pre-deadline completion.
            runner.started = runner.clock() - timing["elapsed_seconds"]
        if terminal is not None:
            cls._require(runner.view == terminal["final_view"], "restored_public_view_mismatch")
        return runner

    def _validate_machine(self):
        m = self.machine
        self._require(isinstance(m, dict) and set(m) == self._MACHINE_KEYS)
        self._require(type(m["delegate_enabled"]) is bool and type(m["information"]) is bool)
        self._require(type(m["request_repair_index"]) is int and m["request_repair_index"] in (0, 1))
        self._require(m["request_source"] in (None, "initial", "rebuild"))
        if m["frozen_state"] is not None:
            build_public_state(**m["frozen_state"])
        self._require(m["narration"] is None or isinstance(m["narration"], str))
        self._require(isinstance(m["action_numbers"], list) and all(type(n) is int and n > 0 for n in m["action_numbers"]))
        self._require(m["actions"] is None or isinstance(m["actions"], list) and bool(m["actions"]))
        call = m["call"]
        if call is not None:
            self._require(isinstance(call, dict) and set(call) == {"spec", "ordinal", "retry",
                "return_phase", "ticket_id", "request", "outcome", "elapsed_seconds"})
            spec = call["spec"]
            self._require(isinstance(spec, dict) and set(spec) == {
                "role", "messages", "tools", "is_judge", "local", "extra"})
            self._require(isinstance(spec["role"], str) and spec["role"] and
                isinstance(spec["messages"], list) and isinstance(spec["tools"], list) and
                type(spec["local"]) is bool and type(spec["is_judge"]) is bool and
                isinstance(spec["extra"], dict))
            self._require(type(call["ordinal"]) is int and call["ordinal"] >= 0 and
                self.role_ordinals.get(spec["role"], 0) == call["ordinal"] + 1 and
                type(call["retry"]) is int and call["retry"] in (0, 1) and
                call["return_phase"] in {"actor_response", "request_repair_response", "judge_response",
                    "rebuild_response", "executor_response"})
            self._require(type(call["elapsed_seconds"]) in (int, float) and
                math.isfinite(call["elapsed_seconds"]) and call["elapsed_seconds"] >= 0)
            outcome = call["outcome"]
            if outcome is not None:
                self._require(isinstance(outcome, dict) and set(outcome) == {"kind", "value"} and
                              outcome["kind"] in {"response", "error"})
                if outcome["kind"] == "error":
                    error = outcome["value"]
                    self._require(isinstance(error, dict) and set(error) == {"type", "message", "code",
                        "generated_tokens", "usage", "provider_metadata", "public_response", "retryable",
                        "timed_out", "status_code", "charge_unknown"} and
                        isinstance(error["type"], str) and isinstance(error["message"], str) and
                        all(type(error[k]) is bool for k in ("retryable", "timed_out", "charge_unknown")))

    def _validate_phase(self):
        call, phase = self.machine["call"], self.phase
        pending = self.ledger.snapshot()["pending_call_ids"]
        if phase in {"call_prepared", "call_received"}:
            self._require(call is not None and pending == [call["ticket_id"]])
            ticket = self.ledger.pending_ticket(call["ticket_id"])
            request, spec = call["request"], call["spec"]
            self._require(isinstance(request, dict) and ticket.role == spec["role"] and
                ticket.local == spec["local"] and ticket.is_judge == spec["is_judge"] and
                ticket.retry == call["retry"] and request["input_tokens"] == ticket.input_tokens)
            self._require(request["seed"] == stable_seed(design=self.config.design,
                protocol=self.config.protocol, task_id=self.config.task_id, repeat=self.config.repeat,
                role=spec["role"], local_call=call["ordinal"], retry=call["retry"]))
            expected_request = dict(arm=self.config.arm, role=spec["role"], purpose=spec["role"],
                messages=spec["messages"], tools=spec["tools"], local=spec["local"],
                is_judge=spec["is_judge"], retry=call["retry"], seed=request["seed"],
                max_output_tokens=self.config.effective_output_tokens)
            expected_request.update(spec["extra"])
            expected_request["input_tokens"] = ticket.input_tokens
            if ticket.local:
                expected_request["max_output_tokens"] = ticket.authorized_output_tokens
            self._require(request == expected_request)
            self._require((call["outcome"] is not None) == (phase == "call_received"))
        else:
            self._require(not pending)
            self._require((call is not None) == (phase == "call_retry"))
            if phase == "call_retry":
                self._require(call["retry"] == 1 and call["ticket_id"] is None and
                              call["request"] is None and call["outcome"] is None)
        if call is not None:
            destination = call["return_phase"]
            allowed_roles = {"actor_response": {"actor"}, "judge_response": {"judge"},
                "rebuild_response": {"candidate_rebuild"}, "request_repair_response": {"request_repair"},
                "executor_response": {"executor", "execution_repair"}}
            self._require(call["spec"]["role"] in allowed_roles[destination])
            required_session = {"judge_response": {"awaiting_judge"},
                "rebuild_response": {"awaiting_rebuild"},
                "executor_response": {"awaiting_execution", "awaiting_information_action"}}
            if destination in required_session:
                self._require(self.session is not None and self.session.phase in required_session[destination])
        session_phases = {"judge_ready": "awaiting_judge", "judge_response": "awaiting_judge",
            "rebuild_ready": "awaiting_rebuild", "rebuild_response": "awaiting_rebuild",
            "executor_ready": "awaiting_information_action" if self.machine["information"] else "awaiting_execution",
            "executor_response": "awaiting_information_action" if self.machine["information"] else "awaiting_execution"}
        if phase in session_phases:
            self._require(self.session is not None and self.session.phase == session_phases[phase])
        if phase in {"action_ready", "action_prepared"} and self.session is not None:
            self._require(self.session.phase == "complete")
        if phase in {"request_parse", "request_repair_response"}:
            self._require((self.session is None) if self.machine["request_source"] == "initial"
                          else self.session is not None and self.session.phase == "awaiting_rebuild")
        if phase == "action_prepared":
            numbers = self.machine["action_numbers"]
            self._require(numbers and len(numbers) == len(self.machine["actions"]) and
                numbers == list(range(numbers[0], self.ledger.business_actions + 1)))

    def _queue_call(self, return_phase, *, role, messages, tools, is_judge=False, local=True, extra=None):
        ordinal = self.role_ordinals.get(role, 0)
        self.role_ordinals[role] = ordinal + 1
        self.machine["call"] = dict(spec=dict(role=role, messages=messages, tools=tools,
            is_judge=is_judge, local=local, extra=extra or {}), ordinal=ordinal, retry=0,
            return_phase=return_phase, ticket_id=None, request=None, outcome=None, elapsed_seconds=0)
        self._prepare_call()

    def _prepare_call(self):
        self._deadline()
        call = self.machine["call"]
        spec, retry = call["spec"], call["retry"]
        request = dict(arm=self.config.arm, role=spec["role"], purpose=spec["role"],
            messages=spec["messages"], tools=spec["tools"], local=spec["local"],
            is_judge=spec["is_judge"], retry=retry,
            seed=stable_seed(design=self.config.design, protocol=self.config.protocol,
                task_id=self.config.task_id, repeat=self.config.repeat, role=spec["role"],
                local_call=call["ordinal"], retry=retry), max_output_tokens=self.config.effective_output_tokens)
        request.update(spec["extra"])
        count = self.count_tokens(request)
        if type(count) is not int or count < 0:
            raise ProtocolError("invalid_token_count", "Token counter must return a nonnegative integer")
        if count > self.ledger.limits.input_tokens:
            self.trace.record("context_overflow", role=spec["role"], input_tokens=count,
                              limit=self.ledger.limits.input_tokens)
            raise BudgetExceeded("input_tokens", "Complete prompt exceeds common input limit")
        ticket = self.ledger.start_call(role=spec["role"], local=spec["local"], is_judge=spec["is_judge"],
            input_tokens=count, max_output_tokens=request["max_output_tokens"] if spec["local"] else 0, retry=retry)
        request["input_tokens"] = count
        if spec["local"]:
            request["max_output_tokens"] = ticket.authorized_output_tokens
        self.trace.record("model_request", call_id=ticket.call_id, request=request,
            prompt_hash=hashlib.sha256(canonical_json({"messages": spec["messages"], "tools": spec["tools"]}).encode()).hexdigest())
        call.update(ticket_id=ticket.call_id, request=request, outcome=None, elapsed_seconds=0)
        self.phase = "call_prepared"
        self._persist()

    @staticmethod
    def _received_error(exc):
        return {"type": type(exc).__name__, "message": str(exc), "code": getattr(exc, "code", None),
            "generated_tokens": getattr(exc, "generated_tokens", None), "usage": getattr(exc, "usage", None),
            "provider_metadata": getattr(exc, "provider_metadata", {}),
            "public_response": getattr(exc, "public_response", None),
            "retryable": getattr(exc, "retryable", False) is True,
            "timed_out": getattr(exc, "timed_out", False) is True,
            "status_code": getattr(exc, "status_code", None),
            "charge_unknown": getattr(exc, "charge_unknown", False) is True}

    def _dispatch_call(self):
        self._deadline()
        call = self.machine["call"]
        self.phase = "call_dispatched"
        self._persist()  # must return successfully before calling any provider
        started = self.clock()
        try:
            callback = self.local_generate if call["spec"]["local"] else self.jev_decide
            if callback is None:
                raise InfrastructureFailure("No Jev callback was configured")
            response = callback(self._copy(call["request"]))
            outcome = {"kind": "response", "value": self._copy(response)}
        except Exception as exc:
            outcome = {"kind": "error", "value": self._received_error(exc)}
        call.update(outcome=outcome, elapsed_seconds=max(0.0, self.clock() - started))
        self.phase = "call_received"
        self._persist()  # pending ticket remains reserved until the next phase

    def _consume_call(self):
        call = self.machine["call"]
        spec, request = call["spec"], call["request"]
        ticket = self.ledger.pending_ticket(call["ticket_id"])
        outcome = call["outcome"]
        self.machine["call"] = None
        if outcome["kind"] == "error":
            error = outcome["value"]
            code, generated, usage = error["code"], error["generated_tokens"], error["usage"]
            if generated is None and isinstance(usage, dict):
                generated = usage.get("completion_tokens", usage.get("output_tokens"))
            if type(generated) is not int or generated < 0:
                generated = None
            provider = error["provider_metadata"]
            self.trace.record("model_exception", call_id=ticket.call_id,
                elapsed_seconds=call["elapsed_seconds"], exception_type=error["type"], code=code,
                error=error["message"], generated_tokens=generated,
                public_response=error["public_response"], provider_metadata=provider)
            undispatched = isinstance(provider, dict) and provider.get("generation_dispatched") is False
            if code == "cost_limit_before_call" or undispatched:
                self.ledger.cancel_before_dispatch(ticket, reason=code)
            else:
                self.ledger.finish_call(ticket, success=False, generated_tokens=generated,
                    error=f"{error['type']}: {error['message']}", usage=usage)
            if code in _BUDGET_FAILURE_CODES:
                raise BudgetExceeded(code, f"{spec['role']}: {error['message']}")
            if code in _PROTOCOL_FAILURE_CODES:
                raise ProtocolError(code, f"{spec['role']}: {error['message']}")
            transient = error["retryable"] or error["timed_out"] or error["status_code"] in {408, 429, 500, 502, 503, 504}
            if transient and call["retry"] == 0:
                self.trace.record("network_retry", role=spec["role"], next_retry=1)
                call.update(retry=1, ticket_id=None, request=None, outcome=None, elapsed_seconds=0)
                self.machine["call"], self.phase = call, "call_retry"
                self._persist()
                return
            raise InfrastructureFailure(f"{spec['role']}: {error['type']}: {error['message']}")
        response = outcome["value"]
        if not isinstance(response, dict):
            self.ledger.finish_call(ticket, success=False, error="Response is not a JSON object")
            raise ProtocolError("invalid_response", "Callback must return an object")
        usage = response.get("usage")
        generated = usage.get("completion_tokens") if isinstance(usage, dict) else None
        if spec["local"] and generated is not None and (type(generated) is not int or generated < 0):
            self.ledger.finish_call(ticket, success=False, error="Malformed completion token usage")
            raise ProtocolError("invalid_usage", "completion_tokens must be a nonnegative integer")
        self.trace.record("model_response", call_id=ticket.call_id,
            elapsed_seconds=call["elapsed_seconds"], response=response)
        self.ledger.finish_call(ticket, success=True, generated_tokens=generated if spec["local"] else None, usage=usage)
        if spec["local"] and isinstance(usage, dict) and usage.get("prompt_tokens", request["input_tokens"]) > self.ledger.limits.input_tokens:
            raise BudgetExceeded("input_tokens", "Provider reported prompt larger than counted input limit")
        self._deadline()
        self.machine["response"], self.phase = response, call["return_phase"]
        self._persist()

    def _begin_actor(self):
        if self.view["done"]:
            reason = self.view.get("termination_reason") or "environment_done"
            self._finish("completed" if reason == "user_stop" else "environment_failure", reason)
            return
        self._deadline()
        if self.ledger.business_actions >= self.ledger.limits.business_actions:
            raise BudgetExceeded("business_actions", "No further business action is permitted")
        state = self._state()
        self.trace.record("public_state", state=state.as_dict())
        enabled = self.config.arm in {"B", "C"} and self.ledger.can_delegate
        self.machine.update(frozen_state=state.as_dict(), delegate_enabled=enabled,
            request_raw=None, request_repair_index=0, request_source=None, execution_extra=None,
            information=False, actions=None, narration=None, action_numbers=[], action_id=None,
            call=None, response=None)
        self.session = None
        instruction = ACTOR_INSTRUCTION
        if enabled:
            instruction += " " + DELEGATION_INSTRUCTION
            instruction += f" Current state_id: {state.state_id}. Public evidence IDs: {canonical_json(sorted(state.evidence_ids))}."
            instruction += " message-NNNN IDs are zero-based positions in the public messages below, excluding this system prompt; current-observation is the latest public message."
        self._queue_call("actor_response", role="actor", messages=[
            {"role": "system", "content": self.view["policy"] + "\n\n" + instruction},
            *self.view["messages"]], tools=self.view["tools"] + ([DECISION_TOOL] if enabled else []))

    def _actor_response(self):
        response = self.machine["response"]
        kind, action = _assistant_payload(response.get("message"))
        self.machine["narration"] = response["message"].get("content")
        if kind == "decision_request":
            if not self.machine["delegate_enabled"]:
                raise ProtocolError("unauthorized_delegation", "decision_request is unavailable for this call")
            self.machine.update(request_raw=action, request_repair_index=0, request_source="initial")
            self.phase = "request_parse"
        else:
            state = build_public_state(**self.machine["frozen_state"])
            actions, validated = action if kind == "actions" else [action], []
            for action in actions:
                if action["kind"] == "tool":
                    if action["tool_name"] not in state.tools_by_name:
                        raise ProtocolError("unknown_tool", "Native action uses an unavailable tool")
                    candidate = Candidate("native", "tool", "Native model action", action["tool_name"])
                else:
                    candidate = Candidate("native", "message", "Native model message")
                validated.append(validate_execution(candidate, action, state))
            self.machine["actions"], self.phase = validated, "action_ready"
        self._persist()

    def _parse_request_phase(self):
        raw, index = self.machine["request_raw"], self.machine["request_repair_index"]
        state = build_public_state(**self.machine["frozen_state"])
        try:
            request = parse_decision_request(json.loads(raw) if isinstance(raw, str) else raw, state)
        except (ProtocolError, ValueError) as exc:
            self.trace.record("invalid_output", stage="request", repair_index=index,
                              error=str(exc), raw_request=raw)
            if index:
                raise ProtocolError("repair_limit", "Request invalid after one format repair") from exc
            self.machine["request_repair_index"] = 1
            self._queue_call("request_repair_response", role="request_repair", messages=[
                {"role": "system", "content": "Repair the invalid decision_request once. Return one decision_request tool call, keeping the complete frozen public state."},
                {"role": "user", "content": canonical_json({"state": state.as_dict(), "invalid_request": raw, "error": str(exc)})}], tools=[DECISION_TOOL])
            return
        if self.machine["request_source"] == "initial":
            self.session = DelegationSession(request, self.trace)
        else:
            self.session.rebuild(request)
        self.phase = "judge_ready"
        self._persist()

    def _judge_ready(self):
        request = self.session.request
        self._queue_call("judge_response", role="judge", messages=[
            {"role": "system", "content": JUDGE_INSTRUCTION},
            {"role": "user", "content": request.payload_json}], tools=[], is_judge=True,
            local=self.config.arm == "B", extra={"decision_payload": json.loads(request.payload_json),
                                                 "payload_hash": request.payload_hash})

    def _judge_response(self):
        response = self.machine["response"]
        if self.config.arm == "C":
            choice = response.get("choice_id")
        else:
            message = response.get("message")
            if not isinstance(message, dict) or message.get("tool_calls"):
                raise ProtocolError("invalid_choice", "Judge must return one choice ID")
            try:
                value = json.loads(message.get("content", ""))
            except (ValueError, TypeError) as exc:
                raise ProtocolError("invalid_choice", "Judge output must be JSON with one choice_id") from exc
            if not isinstance(value, dict) or set(value) != {"choice_id"}:
                raise ProtocolError("invalid_choice", "Judge output must contain only choice_id")
            choice = value["choice_id"]
        chosen = self.session.choose(choice)
        self.machine["information"] = chosen == ReservedChoice.NEED_MORE_INFORMATION
        self.phase = "rebuild_ready" if chosen == ReservedChoice.NONE_SUITABLE else "executor_ready"
        self._persist()

    def _executor_ready(self):
        state, information = self.session.request.state, self.machine["information"]
        if information:
            tools = [tool for tool in state.as_dict()["tools"]
                     if (tool.get("function", tool))["name"] in set(self.config.allowed_query_tools)]
            instruction = ACTOR_INSTRUCTION + " Ask one public clarification, or use exactly one provided information-query tool. Do not delegate again."
            selection = {"choice_id": "need_more_information"}
        else:
            selection = self.session.selection.as_dict()
            tools = [tool for tool in state.as_dict()["tools"]
                     if (tool.get("function", tool))["name"] == self.session.selection.tool_name] if self.session.selection.kind == "tool" else []
            instruction = EXECUTOR_INSTRUCTION
        if self.machine["execution_extra"] is None:
            self.machine["execution_extra"] = {"state": state.as_dict(), "selection": selection}
        self._queue_call("executor_response",
            role="execution_repair" if self.session.repairs.get("execution", 0) else "executor",
            messages=[{"role": "system", "content": instruction},
                      {"role": "user", "content": canonical_json(self.machine["execution_extra"])}], tools=tools)

    def _executor_response(self):
        response = self.machine["response"]
        try:
            kind, action = _assistant_payload(response.get("message"))
            if kind != "action":
                raise ProtocolError("invalid_execution", "Execution must realize one selected action without delegation")
            validated = (self.session.complete_information_action(action, allowed_query_tools=self.config.allowed_query_tools)
                if self.machine["information"] else self.session.complete_execution(action))
        except ProtocolError as exc:
            if not self.session.record_invalid("execution", f"{exc.code}: {exc}"):
                raise ProtocolError("repair_limit", "Execution invalid after one format repair") from exc
            self.machine["execution_extra"].update(invalid_message=response.get("message"), repair_error=str(exc))
            self.phase = "executor_ready"
        else:
            self.machine.update(actions=[validated], narration=response["message"].get("content"))
            self.phase = "action_ready"
        self._persist()

    def _prepare_action_phase(self):
        self._deadline()
        actions = self.machine["actions"]
        remaining = self.ledger.limits.business_actions - self.ledger.business_actions
        if len(actions) > remaining:
            self.trace.record("action_batch_denied", requested_actions=len(actions), remaining_actions=remaining)
            raise BudgetExceeded("business_actions", "Whole native tool batch exceeds remaining action budget")
        numbers = [self.ledger.record_action(action) for action in actions]
        self.machine.update(action_numbers=numbers, action_id=f"business-batch-{numbers[0]:04d}")
        self.phase = "action_prepared"
        self._persist(action_method="prepare")

    def _dispatch_action(self):
        self._deadline()
        self._persist(action_method="dispatch")
        started = self.clock()
        numbers = self.machine["action_numbers"]
        try:
            self.view = self.environment.step(_environment_message(self.machine["actions"],
                numbers[0], self.machine["narration"]))
        except Exception as exc:
            self.trace.record("business_action_failed", action_numbers=numbers,
                elapsed_seconds=self.clock() - started, error=f"{type(exc).__name__}: {exc}")
            raise
        self.trace.record("business_action_finished", action_numbers=numbers,
            elapsed_seconds=self.clock() - started, done=self.view["done"],
            termination_reason=self.view.get("termination_reason"))
        self._deadline()
        self.phase = "actor_ready"
        self._persist(action_method="commit")

    def _finish(self, status, reason, error=None, *, persist=True):
        if status != "completed":
            self.trace.record("episode_failed", status=status, reason=reason, error=error)
            try:
                if not self.view or not self.view.get("done"):
                    adapter_reason = "infrastructure_error"
                    if status == "budget_exhausted":
                        adapter_reason = ("timeout" if reason == "episode_deadline" else
                            "context_window_exceeded" if reason in {"input_tokens", "combined_tokens"} else "max_steps")
                    self.environment.terminate(reason=adapter_reason)
                self.view = self.environment.agent_view()
            except Exception as exc:
                self.trace.record("termination_record_failed", error=f"{type(exc).__name__}: {exc}")
        elapsed = self._elapsed()
        self.trace.record("episode_finished", status=status, termination_reason=reason,
                          elapsed_seconds=elapsed, budget=self.ledger.snapshot())
        self.phase = "finished"
        self._result = EpisodeResult(status, reason, self.config.arm, self.config.task_id,
            self.config.repeat, elapsed, self.ledger.snapshot(), dict(self.role_ordinals),
            self._copy(self.view), self.trace.events, error)
        if persist:
            action_id = self.machine["action_id"]
            receipt = self._checkpoint.private_document()["action_receipts"].get(action_id)
            method = ("commit" if receipt["status"] == "dispatched" else
                      "abort" if receipt["status"] == "prepared" else None) if receipt else None
            self._persist(action_method=method)

    def _fail(self, exc, *, persist=True):
        call = self.machine["call"]
        if self.phase == "call_prepared" and call is not None:
            ticket = self.ledger.pending_ticket(call["ticket_id"])
            self.ledger.cancel_before_dispatch(ticket, reason=getattr(exc, "code", None) or "pre_dispatch_failure")
        self.machine["call"] = None
        code = getattr(exc, "code", None)
        if isinstance(exc, BudgetExceeded) or code in _BUDGET_FAILURE_CODES:
            status, reason = "budget_exhausted", code
        elif isinstance(exc, ProtocolError) or code in _PROTOCOL_FAILURE_CODES:
            status, reason = "protocol_failure", code
        else:
            status, reason = "infrastructure_failure", "infrastructure_error"
        self._finish(status, reason, {"type": type(exc).__name__, "code": code, "message": str(exc)}, persist=persist)

    def advance(self):
        """Perform one durable phase. A BaseException simulates process death."""
        from .checkpoint import CheckpointError
        self._require(not self._poisoned, "runner_requires_reload")
        if self.phase == "new":
            return self.start()
        if self.phase == "finished":
            return self._result
        try:
            if self.phase == "actor_ready": self._begin_actor()
            elif self.phase == "call_prepared": self._dispatch_call()
            elif self.phase == "call_received": self._consume_call()
            elif self.phase == "call_retry": self._prepare_call()
            elif self.phase == "actor_response": self._actor_response()
            elif self.phase == "request_parse": self._parse_request_phase()
            elif self.phase in {"request_repair_response", "rebuild_response"}:
                rebuilding = self.phase == "rebuild_response"
                kind, raw = _assistant_payload(self.machine["response"].get("message"))
                if kind != "decision_request":
                    raise ProtocolError("invalid_rebuild" if rebuilding else "invalid_repair",
                        "Rebuild must return decision_request" if rebuilding else "Request repair must return decision_request")
                self.machine["request_raw"] = raw
                if rebuilding:
                    self.machine.update(request_source="rebuild", request_repair_index=0)
                self.phase = "request_parse"
                self._persist()
            elif self.phase == "judge_ready": self._judge_ready()
            elif self.phase == "judge_response": self._judge_response()
            elif self.phase == "rebuild_ready":
                self._queue_call("rebuild_response", role="candidate_rebuild", messages=[
                    {"role": "system", "content": "The judge chose none_suitable. Rebuild 2 to 5 candidates once and call decision_request using the same complete public state."},
                    {"role": "user", "content": self.session.request.payload_json}], tools=[DECISION_TOOL])
            elif self.phase == "executor_ready": self._executor_ready()
            elif self.phase == "executor_response": self._executor_response()
            elif self.phase == "action_ready": self._prepare_action_phase()
            elif self.phase == "action_prepared": self._dispatch_action()
            else: raise CheckpointError("uncertain_model_call")
        except CheckpointError:
            self._poisoned = True
            raise
        except Exception as exc:
            if self._poisoned:
                raise
            if isinstance(exc, BudgetExceeded) and exc.code == "judge_calls" and self.session is not None:
                self.trace.record("delegation_budget_fallback", policy="frozen_native_small")
                self.machine["call"], self.session, self.phase = None, None, "actor_ready"
                self._persist()
            else:
                self._fail(exc)
        except BaseException:
            self._poisoned = True
            raise
        return self._result

    def run(self):
        self._require(not self._poisoned, "runner_requires_reload")
        while self.phase != "finished":
            self.advance()
        return self._result
