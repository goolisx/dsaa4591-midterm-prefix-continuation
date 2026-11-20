"""TurnAffordanceProjector protocol, adapter implementations, and v2.1 projected Jev transport.

Benchmark-agnostic interface elevating turn-level option projection, termination
affordance, and zero-lookahead public feasibility checks out of benchmark heuristics.
Contains zero benchmark-name branches; leaves frozen stepwise-decision-v1 intact.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from decimal import Decimal
import json
import math
from pathlib import Path
import re
from typing import Any, Callable, Protocol, Sequence, runtime_checkable

from benchmark_probe.episode_http import EpisodeHTTP
from benchmark_probe.goal_window import _calls
from benchmark_probe.goal_window_bridge import GoalWindowBridge
from benchmark_probe.jev_context import FIT_TARGET, _complete_transactions, estimated_input_tokens
from benchmark_probe.on_demand import PUBLIC_POLICY, digest, public_state, require
from benchmark_probe.recent_result_view import prepare_recent_view
from benchmark_probe.stepwise import (
    FIXED_QUESTION,
    JUDGE_INSTRUCTION,
    build_judge_payload,
    rf_candidates,
)
from benchmark_probe.typesafe_direct import DirectError, TypeSafeDirect, post, sha as ts_sha
from fyp_pilot.protocol import ProtocolError, PublicState, canonical_json, validate_schema


def fresh_typesafe_post(payload: dict[str, Any], timeout: float, *, record=None):
    """Open a non-reused HTTPS transport per external judge call to avoid idle TLS half-close unknowns."""
    with EpisodeHTTP(record=record) as ts_pool:
        return post(payload, timeout, opener=ts_pool.open)


def is_empty_object_parameters(schema: Any) -> bool:
    """Return True iff schema explicitly requires an empty JSON object argument map."""
    return (
        isinstance(schema, dict)
        and set(schema) <= {"type", "properties", "required", "additionalProperties", "description", "title"}
        and schema.get("type") == "object"
        and schema.get("properties") == {}
        and schema.get("required") == []
        and ("additionalProperties" not in schema or schema["additionalProperties"] is False)
    )

PROJECTED_DECISION_PROTOCOL = "stepwise-affordance-projected-v1"
PLACEHOLDER_SUBSTRINGS = (
    "placeholder",
    "dummy",
    "your_",
    "<insert",
    "unknown_id",
    "todo_",
    "example_id",
)


@dataclass(frozen=True)
class AffordanceConfig:
    """Orthogonal H-A1..H-A4 behavioral switches consumed by the Harness Core."""

    enable_termination_affordance: bool = False
    enable_choice_space_projection: bool = False
    enable_feasibility_monotonic_veto: bool = False
    disable_step0_q3_trigger: bool = False

    def uses_projected_envelope(self) -> bool:
        return bool(self.enable_termination_affordance or self.enable_choice_space_projection)

    def tag(self) -> str:
        flags = []
        if self.enable_termination_affordance:
            flags.append("A1")
        if self.enable_choice_space_projection:
            flags.append("A2")
        if self.enable_feasibility_monotonic_veto:
            flags.append("A3")
        if self.disable_step0_q3_trigger:
            flags.append("A4")
        return "+".join(flags) if flags else "BASE"


@dataclass(frozen=True)
class StopAffordance:
    admissible: bool
    rationale: str


@dataclass(frozen=True)
class FeasibilityVerdict:
    feasible: bool
    reasons: tuple[str, ...] = ()
    canonical_action: str | None = None


@runtime_checkable
class TurnAffordanceProjector(Protocol):
    """Formal Harness-to-Adapter interface operating strictly on PublicState."""

    def project_choice_space(self, state: PublicState) -> list[dict[str, Any]]:
        """Project active public tool options & grounded summaries for Jev."""

    def termination_affordance(self, state: PublicState) -> StopAffordance:
        """Determine whether stopping/responding without a tool call is publicly coherent."""

    def verify_public_feasibility(self, assistant_msg: dict[str, Any], state: PublicState) -> FeasibilityVerdict:
        """Evaluate zero-lookahead public preconditions of an assistant message."""


def build_public_corpus(request_like: dict[str, Any]) -> str:
    chunks: list[str] = []
    for m in request_like.get("messages", []):
        if m.get("content"):
            chunks.append(str(m["content"]))
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function") or {}
            if fn.get("arguments"):
                chunks.append(str(fn["arguments"]))
    for t in request_like.get("tools", []):
        chunks.append(json.dumps(t, ensure_ascii=False))
    return "\n".join(chunks).lower()


def check_public_argument_grounding(
    msg: dict[str, Any], tools: Sequence[dict[str, Any]], messages: Sequence[dict[str, Any]], *, forced_mode: bool
) -> tuple[float, list[str]]:
    """Zero-lookahead argument grounding check over public messages and declared tools."""
    calls = _calls(msg)
    if not calls:
        return 0.0, []
    allowed = {t["function"]["name"] for t in tools}
    corpus = build_public_corpus({"messages": messages, "tools": tools})
    reasons: list[str] = []

    def walk_values(val: Any):
        if isinstance(val, str):
            yield val
        elif isinstance(val, list):
            for item in val:
                yield from walk_values(item)
        elif isinstance(val, dict):
            for item in val.values():
                yield from walk_values(item)

    for tc in calls:
        fn_obj = tc.get("function") or {}
        fn_name = fn_obj.get("name", "")
        if fn_name not in allowed:
            return -1.0, [f"unknown_tool:{fn_name}"]
        raw_args = fn_obj.get("arguments", "{}")
        try:
            parsed = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            if not isinstance(parsed, dict):
                return -1.0, ["non_dict_arguments"]
        except Exception:
            return -1.0, ["malformed_json_arguments"]

        for s_val in walk_values(parsed):
            s_strip = s_val.strip()
            if not s_strip:
                continue
            s_low = s_strip.lower()
            if any(ph in s_low for ph in PLACEHOLDER_SUBSTRINGS):
                reasons.append(f"placeholder_arg:{s_strip[:32]}")
                continue
            if forced_mode and " " not in s_strip and len(s_strip) >= 4:
                looks_like_id_or_path = (
                    any(ch.isdigit() for ch in s_strip)
                    or any(ch in s_strip for ch in ("/", ".", "_", "-"))
                    or (s_strip.isupper() and 3 <= len(s_strip) <= 6)
                )
                if looks_like_id_or_path and s_low not in corpus:
                    base_tok = s_low.rsplit("/", 1)[-1]
                    if len(base_tok) >= 4 and base_tok not in corpus:
                        reasons.append(f"ungrounded_forced_id:{s_strip[:32]}")

    if reasons:
        return -1.0, reasons
    return 0.0, []


def _extract_latest_public_observation_json(state: PublicState) -> dict[str, Any] | None:
    """Walk backward over public source messages to find the latest structured observation dict."""
    data = state.as_dict()
    source_messages = (data.get("observation") or {}).get("content", {}).get("source_messages") or []
    for msg in reversed(source_messages):
        if msg.get("role") not in ("tool", "user"):
            continue
        raw = msg.get("content")
        if not isinstance(raw, str) or not raw.strip().startswith("{"):
            continue
        try:
            obj = json.loads(raw)
        except Exception:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def _compile_template_regex(template: str) -> re.Pattern[str]:
    """Turn a format template like 'put {object} into {receptacle}' into an exact matcher."""
    parts = re.split(r"(\{[A-Za-z0-9_]+\})", template)
    regex_chunks = ["^"]
    for part in parts:
        if part.startswith("{") and part.endswith("}"):
            regex_chunks.append(r"(.+?)")
        else:
            regex_chunks.append(re.escape(part))
    regex_chunks.append("$")
    return re.compile("".join(regex_chunks))


class EnumeratedAffordanceProjector:
    """TurnAffordanceProjector for environments exposing public command whitelists and completion booleans."""

    def __init__(
        self,
        *,
        command_builder: Callable[[str, dict[str, Any]], str],
        action_templates: dict[str, tuple[str, list[str]]],
        commands_key: str = "admissible_commands",
        done_key: str = "won",
    ):
        self.command_builder = command_builder
        self.action_templates = deepcopy(action_templates)
        self.commands_key = commands_key
        self.done_key = done_key
        # Order matchers by descending literal length so 'put X into Y' precedes 'put X in Y' if needed
        self._matchers: list[tuple[str, re.Pattern[str]]] = sorted(
            [(name, _compile_template_regex(tmpl)) for name, (tmpl, _keys) in self.action_templates.items()],
            key=lambda kv: len(kv[1].pattern),
            reverse=True,
        )

    def _classify_command(self, cmd: str) -> str | None:
        for name, pat in self._matchers:
            if pat.match(cmd):
                return name
        return None

    def _grouped_commands(self, state: PublicState) -> tuple[dict[str, list[str]] | None, dict[str, Any] | None]:
        obs = _extract_latest_public_observation_json(state)
        if not isinstance(obs, dict) or not isinstance(obs.get(self.commands_key), list):
            return None, obs
        cmds = [str(c) for c in obs[self.commands_key]]
        grouped: dict[str, list[str]] = {}
        for cmd in cmds:
            tool_name = self._classify_command(cmd)
            if tool_name is not None:
                grouped.setdefault(tool_name, []).append(cmd)
        return grouped, obs

    def project_choice_space(self, state: PublicState) -> list[dict[str, Any]]:
        grouped, _ = self._grouped_commands(state)
        tools_by_name = state.tools_by_name
        if grouped is None:
            return [c for c in rf_candidates(state) if c["kind"] == "tool"]

        projected: list[dict[str, Any]] = []
        idx = 0
        for name in tools_by_name:
            cmds = grouped.get(name, [])
            if not cmds:
                continue
            sample = cmds[:8]
            sample_str = "; ".join(sample)
            if len(cmds) > 8:
                sample_str += f"; ... (+{len(cmds) - 8} more)"
            intent = f"Use public tool {name} ({len(cmds)} admissible: {sample_str})"
            if len(intent) > 260:
                intent = intent[:257] + "..."
            projected.append(
                {
                    "id": f"TOOL_{idx:03d}",
                    "kind": "tool",
                    "intent": intent,
                    "tool_name": name,
                }
            )
            idx += 1

        if not projected:
            return [c for c in rf_candidates(state) if c["kind"] == "tool"]
        return projected

    def termination_affordance(self, state: PublicState) -> StopAffordance:
        grouped, obs = self._grouped_commands(state)
        if isinstance(obs, dict) and obs.get(self.done_key) is False:
            if grouped is None or any(bool(v) for v in grouped.values()):
                return StopAffordance(admissible=False, rationale="public_observation_incomplete_with_admissible_actions")
        return StopAffordance(admissible=True, rationale="public_observation_complete_or_no_whitelist")

    def verify_public_feasibility(self, assistant_msg: dict[str, Any], state: PublicState) -> FeasibilityVerdict:
        calls = _calls(assistant_msg)
        if not calls:
            stop = self.termination_affordance(state)
            return FeasibilityVerdict(
                feasible=stop.admissible,
                reasons=(stop.rationale,),
                canonical_action="RESPOND",
            )

        grouped, obs = self._grouped_commands(state)
        admissible_set: set[str] | None = (
            {str(c) for c in obs[self.commands_key]}
            if isinstance(obs, dict) and isinstance(obs.get(self.commands_key), list)
            else None
        )
        tools_by_name = state.tools_by_name
        built_cmds: list[str] = []
        for tc in calls:
            fn = tc["function"]["name"]
            if fn not in tools_by_name:
                return FeasibilityVerdict(feasible=False, reasons=(f"unknown_tool:{fn}",), canonical_action=fn)
            raw_args = tc["function"].get("arguments", "{}")
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                cmd = self.command_builder(fn, args)
            except Exception as exc:
                return FeasibilityVerdict(
                    feasible=False,
                    reasons=(f"command_build_error:{exc}",),
                    canonical_action=fn,
                )
            built_cmds.append(cmd)
            if admissible_set is not None and cmd not in admissible_set:
                return FeasibilityVerdict(
                    feasible=False,
                    reasons=(f"command_not_in_admissible_whitelist:{cmd}",),
                    canonical_action=cmd,
                )
        return FeasibilityVerdict(
            feasible=True,
            reasons=("admissible_command_verified",),
            canonical_action=built_cmds[0] if built_cmds else None,
        )


_BENIGN_SCHEMA_ANNOTATIONS = frozenset({"format", "$comment", "deprecated", "readOnly", "writeOnly"})


def _strip_benign_schema_annotations(schema: Any) -> Any:
    """Drop non-constraining JSON Schema annotation keys while preserving dialect ($schema) and property names."""
    if not isinstance(schema, dict):
        return deepcopy(schema)
    cleaned: dict[str, Any] = {}
    for k, v in schema.items():
        if k in _BENIGN_SCHEMA_ANNOTATIONS:
            continue
        if k in {"properties", "definitions", "$defs"} and isinstance(v, dict):
            cleaned[k] = {pk: _strip_benign_schema_annotations(pv) for pk, pv in v.items()}
        elif k in {"items", "additionalProperties"} and isinstance(v, dict):
            cleaned[k] = _strip_benign_schema_annotations(v)
        elif k in {"anyOf", "oneOf", "allOf"} and isinstance(v, list):
            cleaned[k] = [_strip_benign_schema_annotations(sub) for sub in v]
        else:
            cleaned[k] = deepcopy(v)
    return cleaned


class SchemaGroundingProjector:
    """Default TurnAffordanceProjector for open-parameter schema APIs without command enumeration."""

    def __init__(self, *, enforce_grounding: bool = True):
        self.enforce_grounding = enforce_grounding

    def project_choice_space(self, state: PublicState) -> list[dict[str, Any]]:
        projected: list[dict[str, Any]] = []
        for index, (name, definition) in enumerate(state.tools_by_name.items()):
            params = definition.get("parameters") or {}
            if is_empty_object_parameters(params):
                sig = "empty_args"
            else:
                req = list(params.get("required") or [])
                props = list((params.get("properties") or {}).keys())
                opt = [p for p in props if p not in req]
                sig = f"required={req[:6]}" + (f", optional={opt[:4]}" if opt else "")
            desc = str(definition.get("description") or "").strip()
            if len(desc) > 160:
                desc = desc[:157] + "..."
            intent = f"Use public tool {name} [{sig}]" + (f": {desc}" if desc else "")
            projected.append(
                {
                    "id": f"TOOL_{index:03d}",
                    "kind": "tool",
                    "intent": intent,
                    "tool_name": name,
                }
            )
        return projected

    def termination_affordance(self, state: PublicState) -> StopAffordance:
        return StopAffordance(admissible=True, rationale="conversational_stop_admissible")

    def verify_public_feasibility(self, assistant_msg: dict[str, Any], state: PublicState) -> FeasibilityVerdict:
        calls = _calls(assistant_msg)
        if not calls:
            return FeasibilityVerdict(feasible=True, reasons=("conversational_stop_admissible",), canonical_action="RESPOND")

        state_dict = state.as_dict()
        tools_by_name = state.tools_by_name
        tools_list = state_dict.get("tools") or []
        source_messages = (state_dict.get("observation") or {}).get("content", {}).get("source_messages") or []

        for tc in calls:
            fn = tc["function"]["name"]
            if fn not in tools_by_name:
                return FeasibilityVerdict(feasible=False, reasons=(f"unknown_tool:{fn}",), canonical_action=fn)
            raw_args = tc["function"].get("arguments", "{}")
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except Exception:
                return FeasibilityVerdict(feasible=False, reasons=("malformed_json_arguments",), canonical_action=fn)
            if not isinstance(args, dict):
                return FeasibilityVerdict(feasible=False, reasons=("non_dict_arguments",), canonical_action=fn)
            try:
                validate_schema(args, _strip_benign_schema_annotations(tools_by_name[fn]["parameters"]))
            except ProtocolError as exc:
                return FeasibilityVerdict(
                    feasible=False, reasons=(f"{exc.code}:{exc}",), canonical_action=fn
                )

        if self.enforce_grounding:
            g_score, g_reasons = check_public_argument_grounding(
                assistant_msg, tools_list, source_messages, forced_mode=False
            )
            if g_score < 0.0:
                return FeasibilityVerdict(feasible=False, reasons=tuple(g_reasons), canonical_action=calls[0]["function"]["name"])

        return FeasibilityVerdict(
            feasible=True,
            reasons=("schema_and_public_grounding_verified",),
            canonical_action=calls[0]["function"]["name"],
        )


def build_projected_judge_payload(
    state: PublicState, candidates: list[dict[str, Any]]
) -> dict[str, Any]:
    """Validate and construct a versioned stepwise-affordance-projected-v1 payload."""
    require(bool(candidates), "projected_empty_candidates")
    ids: set[str] = set()
    tools_by_name = state.tools_by_name
    for cand in candidates:
        require(isinstance(cand, dict), "projected_invalid_candidate")
        cid = cand.get("id")
        kind = cand.get("kind")
        intent = cand.get("intent")
        require(isinstance(cid, str) and bool(cid.strip()) and cid not in ids, "projected_invalid_candidate_id")
        require(isinstance(intent, str) and bool(intent.strip()), "projected_invalid_candidate_intent")
        ids.add(cid)
        if kind == "tool":
            require(cand.get("tool_name") in tools_by_name, "projected_unknown_tool")
        elif kind != "message":
            raise ProtocolError("projected_invalid_candidate_kind", f"Unexpected kind: {kind!r}")

    return json.loads(
        canonical_json(
            {
                "protocol": PROJECTED_DECISION_PROTOCOL,
                "variant": "rf-projected",
                "state": state.as_dict(),
                "question": FIXED_QUESTION,
                "candidates": deepcopy(candidates),
                "reserved_choices": [],
            }
        )
    )


def prepare_projected_jev_view(payload: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build <=30k Jev wire payload for stepwise-affordance-projected-v1 without mutating frozen stepwise.py."""
    criteria = {c["id"]: canonical_json(c) for c in payload["candidates"]}
    require(2 <= len(criteria) <= 255, "projected_unsupported_choice_count")

    view = {
        "model": "jev-1.14.0",
        "state": deepcopy(payload),
        "questions": {
            "decision": {
                "type": "choice",
                "instructions": JUDGE_INSTRUCTION,
                "criteria": criteria,
            }
        },
    }
    state_block = view["state"]["state"]
    content = state_block["observation"]["content"]
    messages = content["source_messages"]
    if "history" in state_block:
        del state_block["history"]
    cand_order = [c["id"] for c in view["state"]["candidates"]]
    del view["state"]["candidates"]
    view["state"]["view_manifest"] = {
        "policy": "jev-only-estimated30k-projected-v1",
        "source_body_sha256": digest(payload),
        "source_messages_sha256": digest(messages),
        "candidate_order": cand_order,
        "source_message_indices": list(range(len(messages))),
        "omitted_transactions": [],
        "view_is_lossy": False,
    }

    manifest = view["state"]["view_manifest"]
    original = deepcopy(messages)
    groups = _complete_transactions(original)
    omitted: set[int] = set()
    initial = estimated_input_tokens(view)
    measured = initial
    for group in groups[:-1]:
        if measured <= FIT_TARGET:
            break
        omitted.update(group)
        manifest["omitted_transactions"].append(
            {
                "source_indices": group,
                "source_sha256": digest([original[i] for i in group]),
                "reason": "old-complete-transaction-for-jev-estimated-budget",
            }
        )
        manifest["source_message_indices"] = [i for i in range(len(original)) if i not in omitted]
        manifest["view_is_lossy"] = True
        messages[:] = [deepcopy(original[i]) for i in manifest["source_message_indices"]]
        measured = estimated_input_tokens(view)

    abridged: dict[int, dict[str, Any]] = {}
    if measured > FIT_TARGET:
        tool_cands = [
            (i, m) for i, m in enumerate(messages) if m.get("role") == "tool" and isinstance(m.get("content"), str)
        ]
        for cap in (4096, 2048, 1024, 512, 128):
            for i, message in sorted(tool_cands, key=lambda item: len(item[1]["content"]), reverse=True):
                source_index = manifest["source_message_indices"][i]
                raw = original[source_index]["content"]
                if len(raw) <= cap or (source_index in abridged and abridged[source_index]["excerpt_cap"] <= cap):
                    continue
                head = cap * 2 // 3
                tail = cap - head
                message["content"] = (
                    raw[:head]
                    + f"\n[... {len(raw) - cap} characters omitted in Jev view; full result retained for executor ...]\n"
                    + raw[-tail:]
                )
                abridged[source_index] = {
                    "source_index": source_index,
                    "source_sha256": digest(original[source_index]),
                    "original_characters": len(raw),
                    "excerpt_cap": cap,
                    "tool_call_id": message.get("tool_call_id"),
                }
                manifest["view_is_lossy"] = True
                manifest["abridged_results"] = list(abridged.values())
                measured = estimated_input_tokens(view)
                if measured <= FIT_TARGET:
                    break
            if measured <= FIT_TARGET:
                break

    receipt = {
        "policy": "jev-only-estimated30k-projected-v1",
        "estimated_limit": FIT_TARGET,
        "initial_estimated_tokens": initial,
        "estimated_input_tokens": measured,
        "view_body_sha256": digest(view),
        "view_is_lossy": manifest["view_is_lossy"],
        "admitted": measured <= FIT_TARGET,
    }
    return view, receipt


class ProjectedStateTypeSafe:
    """State-bound TypeSafe router parameterized strictly by TurnAffordanceProjector + AffordanceConfig.

    When AffordanceConfig disables both termination affordance and choice-space projection,
    it emits bit-identical stepwise-decision-v1 requests (preserving full E-2R cache parity).
    """

    def __init__(
        self,
        shared_dir: Path,
        *,
        projector: TurnAffordanceProjector,
        config: AffordanceConfig,
        record=None,
        task_clock=None,
        transport=post,
    ):
        self.client = TypeSafeDirect(shared_dir, record=record, task_clock=task_clock, transport=transport)
        self.projector = projector
        self.config = config
        self.effective_calls = 0
        self.cache_hits = 0
        self.unique_http_calls = 0
        self.skipped_over_30k = 0
        self.singleton_routes = 0
        self.failed_or_unknown_http_calls = 0
        self.effective_cost_usd = Decimal("0")
        self.unique_cost_usd = Decimal("0")

    def build_wire_for_candidates(
        self, state: PublicState, candidates: list[dict[str, Any]], *, seed: int = 0
    ) -> tuple[dict[str, Any], str, dict[str, Any]]:
        """Construct wire payload, deterministic state identity, and fit receipt cleanly in memory."""
        if (not self.config.uses_projected_envelope()) or candidates == rf_candidates(state):
            payload = build_judge_payload(state, "rf", candidates)
            judge_req = {
                "messages": [
                    {"role": "system", "content": JUDGE_INSTRUCTION},
                    {"role": "user", "content": canonical_json(payload)},
                ],
                "tools": [],
                "seed": seed,
                "max_output_tokens": 4096,
                "decision_payload": payload,
                "payload_hash": digest(payload),
                "decision_metadata_policy": "goal-confidence-v1",
            }
            view, receipt = prepare_recent_view(judge_req)
        else:
            payload = build_projected_judge_payload(state, candidates)
            view, receipt = prepare_projected_jev_view(payload)

        wire_payload = deepcopy(view)
        wire_payload["model"] = "jev-1.14.0"
        body_hash = ts_sha(wire_payload)
        identity = f"state-{body_hash[:24]}"
        return wire_payload, identity, receipt

    def build_candidates_for_state(self, state: PublicState) -> tuple[list[dict[str, Any]], StopAffordance]:
        stop_aff = (
            self.projector.termination_affordance(state)
            if self.config.enable_termination_affordance
            else StopAffordance(admissible=True, rationale="legacy_unconditional_stop")
        )
        if self.config.enable_choice_space_projection:
            tool_cands = list(self.projector.project_choice_space(state))
        else:
            tool_cands = [c for c in rf_candidates(state) if c["kind"] == "tool"]

        candidates = list(tool_cands)
        if stop_aff.admissible or not candidates:
            candidates.append(
                {
                    "id": "RESPOND",
                    "kind": "message",
                    "intent": "Respond to the user using current public information",
                }
            )
        return candidates, stop_aff

    def decide_state(self, request: dict[str, Any], case_id: str, ordinal_tag: str | int) -> dict[str, Any]:
        ordinal_int = ordinal_tag if isinstance(ordinal_tag, int) else 9000
        state = public_state(request, case_id, ordinal_int, source_format_policy="preserve-v1")
        candidates, stop_aff = self.build_candidates_for_state(state)

        if len(candidates) == 1:
            only = candidates[0]
            action_name = "RESPOND" if only["kind"] == "message" else only["tool_name"]
            self.singleton_routes += 1
            if self.client.record:
                self.client.record(
                    "hd_v21_singleton_route",
                    {"tag": str(ordinal_tag), "choice_id": only["id"], "action": action_name},
                )
            return {
                "kind": f"singleton_{action_name.lower()}",
                "selected": only,
                "choice_id": only["id"],
                "jev_action": action_name,
                "tool_probs": {action_name: 1.0},
                "confidence": 1.0,
                "entropy": 0.0,
                "p_respond": 1.0 if action_name == "RESPOND" else 0.0,
                "phi_jev": 0.5 if action_name == "RESPOND" else 0.0,
                "stop_affordance": {"admissible": stop_aff.admissible, "rationale": stop_aff.rationale},
                "candidate_count": 1,
                "cached": True,
            }

        wire_payload, identity, receipt = self.build_wire_for_candidates(
            state, candidates, seed=request.get("seed", 0)
        )

        if not receipt.get("admitted"):
            self.skipped_over_30k += 1
            if self.client.record:
                self.client.record("hd_v2_jev_skipped_over_30k", {"tag": str(ordinal_tag), "receipt": receipt})
            fallback = next((c for c in candidates if c["kind"] == "message"), candidates[0])
            fb_act = "RESPOND" if fallback["kind"] == "message" else fallback["tool_name"]
            return {
                "kind": "skipped_over_30k",
                "selected": fallback,
                "choice_id": fallback["id"],
                "jev_action": fb_act,
                "tool_probs": {fb_act: 1.0},
                "confidence": 0.0,
                "entropy": 0.0,
                "p_respond": 1.0 if fb_act == "RESPOND" else 0.0,
                "phi_jev": 0.0,
                "stop_affordance": {"admissible": stop_aff.admissible, "rationale": stop_aff.rationale},
                "candidate_count": len(candidates),
                "cached": True,
            }

        receipt_file = self.client.directory / f"{identity}.json"
        existed_settled = (
            receipt_file.exists()
            and json.loads(receipt_file.read_text(encoding="utf-8")).get("status") == "settled"
        )

        try:
            response = self.client.invoke_with_recovery(wire_payload, identity)
        except DirectError as exc:
            if (not existed_settled) and exc.code not in {
                "typesafe_proven_not_sent",
                "typesafe_prior_request_not_replayed",
            }:
                self.failed_or_unknown_http_calls += 1
            raise
        if response["usage"]["input_tokens"] > 30000:
            raise DirectError(
                "typesafe_observed_input_exceeds_30k",
                row={"usage": response["usage"], "cost_usd": response["_transport"]["cost_usd"]},
            )
        parsed = GoalWindowBridge._decision_result(response, wire_payload)
        choice_id = parsed["choice_id"]
        selected = next(c for c in candidates if c["id"] == choice_id)
        jev_action = "RESPOND" if selected["kind"] == "message" else selected["tool_name"]

        id_to_action = {
            c["id"]: ("RESPOND" if c["kind"] == "message" else c["tool_name"]) for c in candidates
        }
        dist = parsed.get("decision_distribution") or {}
        raw_probs = dist.get("probabilities") or {}
        tool_probs: dict[str, float] = {}
        for oid, pv in raw_probs.items():
            act = id_to_action.get(oid, oid)
            tool_probs[act] = tool_probs.get(act, 0.0) + float(pv)
        if not tool_probs:
            tool_probs[jev_action] = 1.0

        entropy = -sum(p * math.log(p + 1e-12) for p in tool_probs.values() if p > 0.0)
        p_respond = float(tool_probs.get("RESPOND", 0.0))
        phi_jev = -entropy + 0.5 * p_respond
        conf = float(dist.get("confidence") or tool_probs.get(jev_action, 0.0))

        cost = Decimal(str(response["_transport"]["cost_usd"]))
        self.effective_calls += 1
        self.effective_cost_usd += cost
        if existed_settled:
            self.cache_hits += 1
        else:
            self.unique_http_calls += 1
            self.unique_cost_usd += cost

        return {
            "kind": "jev_decided",
            "selected": selected,
            "choice_id": choice_id,
            "jev_action": jev_action,
            "confidence": round(conf, 4),
            "entropy": round(entropy, 4),
            "p_respond": round(p_respond, 4),
            "phi_jev": round(phi_jev, 4),
            "tool_probs": {k: round(v, 4) for k, v in tool_probs.items()},
            "stop_affordance": {"admissible": stop_aff.admissible, "rationale": stop_aff.rationale},
            "candidate_count": len(candidates),
            "cached": existed_settled,
        }


def should_check_boundary(
    *,
    config: AffordanceConfig,
    is_stop: bool,
    ordinal: int,
    step_in_turn: int,
    last_step_had_tool_error: bool,
    stop_checked_in_turn: bool,
    q3_intervened_in_turn: bool,
) -> bool:
    """Benchmark-agnostic HD-SpecTree-v2.1 trigger gate enforcing H-A4 cleanly."""
    if is_stop:
        return not stop_checked_in_turn
    if config.disable_step0_q3_trigger and ordinal == 0 and step_in_turn == 0 and (not last_step_had_tool_error):
        return False
    if not q3_intervened_in_turn and (step_in_turn == 0 or last_step_had_tool_error):
        return True
    return False


def verify_response_public_feasibility(
    projector: TurnAffordanceProjector,
    request: dict[str, Any],
    response: dict[str, Any],
    case_id: str,
    ordinal: int,
) -> FeasibilityVerdict:
    state = public_state(request, case_id, ordinal, source_format_policy="preserve-v1")
    return projector.verify_public_feasibility(response["message"], state)
