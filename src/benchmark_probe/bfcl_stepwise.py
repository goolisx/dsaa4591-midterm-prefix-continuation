"""Bounded BFCL single-case acceptance for every-step routing and proposals.

This independent protocol never mutates the historical on-demand entry. Only
the pinned 4B service and serial execution are supported; case44 is the default.
An explicit --case-id multi_turn_base_110 opts RF into the separate argument
repair diagnostic; the default historical case remains 44.
Official references are read after generation. Technical acceptance and the
official task result are recorded separately; a score of zero is still scored.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark_probe import bfcl_agent as prior

old = prior.old
require, utc, _hash, _is_hash = prior.require, prior.utc, prior._hash, prior._is_hash
validate_service, service_binding = prior.validate_service, prior.service_binding
load_official_utils = prior.load_official_utils
index_artifacts = prior.index_artifacts
MODEL, MODEL_REVISION, CASE_ID = prior.MODEL, prior.MODEL_REVISION, prior.CASE_ID
PROTOCOL = "bfcl-stepwise-single-case-v1"
REBUILD_POLICIES = ("outcome-only-v1", "rejected-pool-v2")
ZERO_ARGUMENT_POLICIES = ("model-fill", "bfcl-empty-v1")
ZERO_ARGUMENT_EXPERIMENT_ID = "exp-20261023-zero-argument-repair"
EXPERIMENT_ID = "exp-20261022-agent-design-matrix"
MODES = ("rf_self", "rf_jev", "ready_self", "ready_jev")
LIMITS = {"max_outer_requests": 32, "max_total_calls": 128,
          "max_local_calls": 128, "max_judge_calls": 64,
          "max_output_tokens_per_call": 4096, "max_completion_tokens_total": 128 * 4096,
          "case_timeout_s": 600, "request_timeout_s": 120,
          "max_model_len": 131072, "input_cap": 126976, "concurrency": 1}
METHOD = {"shared_processor": "benchmark_probe.stepwise.StepwiseProcessor",
          "decision_boundary": "every_official_query",
          "rf_candidates": "all_current_public_tools_plus_respond",
          "ready_candidates": "real_4b_generated_complete_single_actions",
          "ready_max_candidate_batches_per_state": 2,
          "candidate_rebuild_feedback": "outcome-only-v1",
          "self_readout": "generated-choice-json-not-prefill",
          "judge_ablation": "same_public_information_contract_replace_judge_only",
          "actual_end_to_end_payloads_paired": False,
          "rf_executor": "real_local_fill_locked_to_selected_tool_or_response",
          "ready_executor": "exact_selected_model_generated_action_no_second_fill",
          "references_opened": "after_generation_only", "retries": 0,
          "resume": False, "bulk_supported": False,
          "action_opportunities_equal_to_old_outer_cap": True,
          "compute_budget_equal_to_old_on_demand": False}


def source_hashes(upstream):
    source = Path(__file__).resolve().parents[1]
    names = ("benchmark_probe/bfcl_stepwise.py", "benchmark_probe/stepwise.py",
             "benchmark_probe/stepwise_bridge.py")
    return {**prior.source_hashes(upstream), **{
        "custom/" + name: old.digest((source / name).read_bytes()) for name in names}}


def make_plan(upstream, *, mode, service_manifest, seed=0,
              candidate_rebuild_feedback="outcome-only-v1", zero_argument_policy="model-fill", case_id=CASE_ID):
    old.verify_upstream(upstream)
    require(mode in MODES, "unsupported_stepwise_mode")
    require(type(seed) is int and 0 <= seed < 2 ** 31, "invalid_seed")
    require(candidate_rebuild_feedback in REBUILD_POLICIES and
            (candidate_rebuild_feedback == "outcome-only-v1" or mode.startswith("ready_")),
            "invalid_candidate_rebuild_feedback")
    require(zero_argument_policy in ZERO_ARGUMENT_POLICIES and
            (zero_argument_policy == "model-fill" or mode.startswith("rf_")),
            "invalid_zero_argument_policy")
    require(case_id == CASE_ID or (case_id == "multi_turn_base_110" and mode.startswith("rf_")),
            "unsupported_stepwise_case")
    entries = old.rows(old.root_path(upstream) / f"bfcl_eval/data/BFCL_v4_{old.CATEGORY}.json")
    require(len(entries) == 200 and sum(e.get("id") == case_id for e in entries) == 1,
            "fixed_task_population_changed")
    plan = {"protocol": PROTOCOL if candidate_rebuild_feedback == "outcome-only-v1" else "bfcl-stepwise-single-case-v2",
            "experiment_id": EXPERIMENT_ID, "benchmark": "bfcl",
            "upstream_commit": old.COMMIT, "category": old.CATEGORY,
            "selection": "fixed-single-case-acceptance", "ids": [case_id], "planned": 1,
            "mode": mode, "model": MODEL, "model_revision": MODEL_REVISION,
            "tokenizer_revision": MODEL_REVISION, "profile": "N",
            "sampling": {**old.SAMPLING, "seed": seed}, "base_url": "http://127.0.0.1:8000",
            "limits": deepcopy(LIMITS), "method": dict(deepcopy(METHOD), candidate_rebuild_feedback=candidate_rebuild_feedback),
            "condition": "every-step-fixed-menu" if mode.startswith("rf_") else "every-step-generated-ready",
            "service_binding": service_binding(service_manifest), "source_hashes": source_hashes(upstream),
            "api_budget": {"shared_limit_usd": "4.50", "scope_limit_usd": "1.00"} if mode.endswith("_jev") else None,
            "official_cli_reproduction": False, "model_card_score_reproduction": False,
            "single_case_only": True, "global_gate_authorized": False,
            "latency_scope": "serial_requires_exclusive_service"}
    if case_id != CASE_ID or zero_argument_policy != "model-fill":
        plan.update(protocol="bfcl-stepwise-argument-repair-single-case-v1",
                    experiment_id=ZERO_ARGUMENT_EXPERIMENT_ID,
                    selection="fixed-argument-repair-diagnostic")
    if zero_argument_policy != "model-fill":
        plan["condition"] = "every-step-fixed-menu-zero-arguments"
        plan["method"].update(zero_argument_policy=zero_argument_policy,
            rf_executor="program_empty_arguments_for_explicit_bfcl_empty_signature_else_original_fill")
    return plan


def validate_plan(plan, upstream, service_manifest):
    require(isinstance(plan, dict), "plan_not_object")
    require(isinstance(plan.get("ids"), list) and len(plan["ids"]) == 1, "invalid_stepwise_case_ids")
    expected = make_plan(upstream, mode=plan.get("mode"), service_manifest=service_manifest,
                         seed=plan.get("sampling", {}).get("seed"),
                         candidate_rebuild_feedback=plan.get("method", {}).get("candidate_rebuild_feedback"),
                         zero_argument_policy=plan.get("method", {}).get("zero_argument_policy", "model-fill"),
                         case_id=plan["ids"][0])
    require(plan == expected, "frozen_stepwise_plan_source_service_mismatch")


def prepare(upstream, output, *, mode, service_manifest, seed=0,
            candidate_rebuild_feedback="outcome-only-v1", zero_argument_policy="model-fill", case_id=CASE_ID):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    plan = make_plan(upstream, mode=mode, service_manifest=service_manifest, seed=seed,
                     candidate_rebuild_feedback=candidate_rebuild_feedback, zero_argument_policy=zero_argument_policy,
                     case_id=case_id)
    output.parent.mkdir(parents=True, exist_ok=True)
    old.save(output, plan)
    return {"plan": str(output), "sha256": old.digest(output.read_bytes()), "planned": 1,
            "case_id": case_id, "mode": mode, "condition": plan["condition"], "network_calls": 0}


def read_plan(upstream, plan_path, expected_hash, service_manifest):
    require(_is_hash(expected_hash), "plan_sha256_invalid")
    raw = Path(plan_path).read_bytes()
    require(old.digest(raw) == expected_hash, "plan_sha256_mismatch")
    plan = json.loads(raw)
    validate_plan(plan, upstream, service_manifest)
    return plan


def validate_external_arguments(plan, ledger, credentials):
    if plan["mode"].endswith("_jev"):
        require(ledger is not None and credentials is not None, "jev_requires_explicit_ledger_and_credentials")
    else:
        require(ledger is None and credentials is None, "non_jev_must_not_open_ledger_or_credentials")


def default_local_client(plan, record):
    return prior.default_local_client(plan, record)


def make_jev_callback(ledger, credentials, output, record, *, deadline_monotonic=None):
    from run_pilot import credentials as load_credentials, existing_shared_ledger
    from benchmark_probe.bfcl_decision_probe import ScopedLedger
    from benchmark_probe.stepwise_bridge import stepwise_jev_decide
    from fyp_pilot.openrouter_bridge import OpenRouterBridge
    from fyp_pilot.transport import OpenRouterClient
    shared = existing_shared_ledger(Path(ledger), limit_usd="4.50")
    scope = ScopedLedger(shared, Path(output) / "scope-ledger.private.json")
    old.save(Path(output) / "cost-before.private.json", prior._safe_cost_snapshot(shared))
    load_credentials(Path(credentials))
    client = OpenRouterClient(ledger=scope, timeout_s=120)
    bridge = OpenRouterBridge(client, record=record)
    def decide(request):
        if deadline_monotonic is not None:
            remaining = deadline_monotonic - time.monotonic()
            if remaining <= 0:
                raise old.ProbeStop("case_timeout")
            client.timeout_s = min(120, remaining)
        return stepwise_jev_decide(bridge, request)
    return decide, scope, shared


def make_handler(upstream, scratch, processor, record, plan, clock=time.monotonic):
    prototype, scorer = old.make_handler(upstream, scratch, processor, record,
        max_calls=plan["limits"]["max_outer_requests"], clock=clock)
    class StepwiseBridge(type(prototype)):
        def __init__(self):
            super().__init__()
            self.tool_feedback = set()

        def _query_FC(self, data):
            if plan["limits"]["max_outer_requests"] is not None and self.calls >= plan["limits"]["max_outer_requests"]:
                raise old.ProbeStop("outer_query_limit")
            request = {"messages": deepcopy(data["message"]), "tools": deepcopy(data["tools"]),
                       "max_output_tokens": plan["sampling"]["max_output_tokens"],
                       "seed": plan["sampling"]["seed"]}
            for position, message in enumerate(request["messages"]):
                if message.get("role") == "tool":
                    identity = _hash({"position": position, "message": message})
                    if identity not in self.tool_feedback:
                        self.tool_feedback.add(identity)
                        record("bfcl_tool_feedback", {"outer_request_index": self.calls,
                            "message": deepcopy(message), "message_sha256": _hash(message)})
            self.allowed_names = {tool["function"]["name"] for tool in data["tools"]}
            data["inference_input_log"] = deepcopy(request)
            ordinal = self.calls
            self.calls += 1
            record("bfcl_agent_request", {"outer_request_index": ordinal, "request": request})
            started = clock()
            response = processor.generate(request)
            record("bfcl_agent_response", {"outer_request_index": ordinal, "response": response})
            return response, clock() - started
    handler = StepwiseBridge()
    if plan.get("execution_policy") == "official-turns-durable-v1":
        from benchmark_probe.bfcl_closeout import install
        install(handler, upstream, Path(scratch).parent, record)
    return handler, scorer


def _summary(plan):
    return {"protocol": plan["protocol"], "experiment_id": plan["experiment_id"], "id": plan["ids"][0],
            "mode": plan["mode"], "model": MODEL, "condition": plan["condition"],
            "candidate_rebuild_feedback": plan["method"]["candidate_rebuild_feedback"],
            "status": "started", "official_valid": None, "official_scored": False,
            "full_agent_run_completed": False, "technical_gate_passed": False,
            "statistical_benefit_established": False, "single_case_only": plan.get("single_case_only", True),
            "global_gate_authorized": False, "planned": 1, "retries": 0, "started_at": utc()}


class Evidence:
    """Bind validated public actions to returned messages and official feedback."""
    def __init__(self, mode, *, zero_argument_policy="model-fill"):
        self.mode, self.outer = mode, -1
        self.zero_argument_policy = zero_argument_policy
        self.requests, self.validated, self.responses, self.feedback = {}, {}, {}, {}
        self.issues = []

    def observe(self, kind, payload):
        if kind == "bfcl_agent_request":
            self.outer = payload["outer_request_index"]
            self.requests[self.outer] = deepcopy(payload["request"])
        elif kind == "processor_execution_validated":
            if self.outer in self.validated:
                self.issues.append("multiple_validated_actions_at_one_boundary")
            self.validated[self.outer] = deepcopy(payload)
        elif kind == "bfcl_agent_response":
            self.responses[payload["outer_request_index"]] = deepcopy(payload["response"])
        elif kind == "bfcl_tool_feedback":
            message = payload.get("message", {})
            for ordinal, event in self.validated.items():
                for call in event.get("message", {}).get("tool_calls") or []:
                    if (payload.get("outer_request_index") == ordinal + 1 and
                            call.get("id") == message.get("tool_call_id")):
                        self.feedback[ordinal] = {"outer_request_index": ordinal,
                            "tool_call_id": call["id"], "source": "next_query_matching_call_id",
                            "feedback_sha256": _hash(message)}

    def official_metadata(self, metadata):
        """Final official tool output need not have a subsequent model request.

        The pinned log does not retain tool call IDs. Bind that output to its
        ordered step using the exact inference input and tool name/arguments.
        This supplements, and never invents, the stronger next-query ID binding.
        """
        ordinal = 0
        for turn in metadata.get("inference_log", []):
            if not isinstance(turn, dict):
                continue
            for name, rows in turn.items():
                if not name.startswith("step_") or not isinstance(rows, list):
                    continue
                inputs = [r.get("content") for r in rows if isinstance(r, dict) and r.get("role") == "inference_input"]
                if not inputs:
                    continue
                event = self.validated.get(ordinal, {})
                calls = event.get("message", {}).get("tool_calls") or []
                if len(calls) == 1 and inputs == [self.requests.get(ordinal)]:
                    function = calls[0].get("function", {})
                    expected_assistant = [{function.get("name"): function.get("arguments")}]
                    assistants = [r.get("content") for r in rows if isinstance(r, dict) and r.get("role") == "assistant"]
                    tools = [r for r in rows if isinstance(r, dict) and r.get("role") == "tool"]
                    if assistants == [expected_assistant] and len(tools) == 1 and ordinal not in self.feedback:
                        self.feedback[ordinal] = {"outer_request_index": ordinal,
                            "tool_call_id": calls[0].get("id"),
                            "source": "official_step_exact_input_and_action",
                            "feedback_sha256": _hash(tools[0])}
                ordinal += 1

    def finalize(self, *, scored, outer_requests, stats):
        expected = set(range(outer_requests))
        issues = list(self.issues)
        if not scored:
            issues.append("official_scoring_incomplete")
        if not expected or set(self.requests) != expected or set(self.responses) != expected or set(self.validated) != expected:
            issues.append("incomplete_boundary_action_evidence")
        tool_actions = set()
        zero_actions = 0
        expected_source = "model_fill" if self.mode.startswith("rf_") else "model_generated_complete_candidate"
        for ordinal in sorted(self.validated):
            event = self.validated[ordinal]
            message = event.get("message", {})
            response_message = self.responses.get(ordinal, {}).get("message")
            if message != response_message or event.get("message_sha256") != _hash(message):
                issues.append("validated_returned_message_mismatch:" + str(ordinal))
            provenance = event.get("provenance", {})
            source = provenance.get("source")
            if source == "program_zero_args":
                from benchmark_probe.stepwise import is_bfcl_empty_parameters
                zero_actions += 1
                action = event.get("action", {})
                matching = [t.get("function", {}) for t in self.requests.get(ordinal, {}).get("tools", [])
                            if t.get("function", {}).get("name") == action.get("tool_name")]
                schema = matching[0].get("parameters") if len(matching) == 1 else None
                selected = event.get("selected_candidate", {})
                if not (self.mode.startswith("rf_") and self.zero_argument_policy == "bfcl-empty-v1"
                        and is_bfcl_empty_parameters(schema) and action.get("kind") == "tool"
                        and action.get("arguments") == {} and selected.get("kind") == "tool"
                        and selected.get("tool_name") == action.get("tool_name")
                        and provenance.get("parameter_schema_sha256") == _hash(schema)
                        and provenance.get("zero_argument_policy") == self.zero_argument_policy
                        and provenance.get("fill_model_called") is False
                        and provenance.get("wrapper_generated_by_program") is True):
                    issues.append("zero_argument_provenance_unverified:" + str(ordinal))
            elif source != expected_source:
                issues.append("wrong_execution_provenance:" + str(ordinal))
            if event.get("provenance", {}).get("arguments_rewritten") is not False:
                issues.append("execution_argument_preservation_unverified:" + str(ordinal))
            if not _is_hash(event.get("payload_hash")) or not _is_hash(event.get("state_sha256")):
                issues.append("missing_state_or_payload_binding:" + str(ordinal))
            calls = message.get("tool_calls") or []
            if calls:
                tool_actions.add(ordinal)
                if len(calls) != 1 or event.get("action", {}).get("kind") != "tool":
                    issues.append("single_action_contract_unverified:" + str(ordinal))
                else:
                    function = calls[0].get("function", {})
                    try:
                        actual_action = {"kind": "tool", "tool_name": function.get("name"),
                                         "arguments": json.loads(function.get("arguments", ""))}
                    except (TypeError, ValueError):
                        actual_action = None
                    if event.get("action") != actual_action:
                        issues.append("validated_action_message_mismatch:" + str(ordinal))
            elif event.get("action") != {"kind": "message", "content": message.get("content")}:
                issues.append("validated_action_message_mismatch:" + str(ordinal))
            if self.mode.startswith("ready_"):
                provenance = event.get("provenance", {})
                if not (_is_hash(provenance.get("candidate_pool_sha256")) and
                        provenance.get("wrapper_generated_by_program") is True and
                        isinstance(event.get("selected_candidate"), dict)):
                    issues.append("complete_candidate_provenance_missing:" + str(ordinal))
        if not tool_actions:
            issues.append("no_real_tool_action_observed")
        if tool_actions - set(self.feedback):
            issues.append("unmatched_official_tool_feedback")
        if not stats or stats.get("selection_boundaries") != outer_requests:
            issues.append("selection_boundary_coverage_incomplete")
        if self.zero_argument_policy != "model-fill" and (stats or {}).get("zero_argument_calls_constructed") != zero_actions:
            issues.append("zero_argument_count_mismatch")
        if self.mode.endswith("_jev") and not (stats or {}).get("jev_calls_attempted", 0):
            issues.append("no_real_jev_call_observed")
        return {"technical_gate_passed": not issues, "technical_gate_issues": sorted(set(issues)),
                "validated_action_count": len(self.validated), "tool_actions": len(tool_actions),
                "official_feedback_bindings": [self.feedback[k] for k in sorted(self.feedback)],
                "unmatched_tool_action_ordinals": sorted(tool_actions - set(self.feedback)),
                "technical_gate_scope": "single-case-interface-and-real-feedback-not-task-success"}


def case_run(upstream, plan_path, expected_hash, output, *, service_manifest, ledger=None, credentials=None):
    plan = read_plan(upstream, plan_path, expected_hash, service_manifest)
    validate_external_arguments(plan, ledger, credentials)
    return _case_run_plan(upstream, plan, expected_hash, output, ledger=ledger, credentials=credentials)


def _case_run_plan(upstream, plan, expected_hash, output, *, ledger=None, credentials=None):
    """Execute an already frozen/validated plan; shared by the full-subset worker.

    The public CLI validates the default case44 or explicit RF repair case110.
    Plans bind the opt-in repair policy; limits and official scoring are shared.
    """
    validate_external_arguments(plan, ledger, credentials)
    case_id = plan["ids"][0]
    output = Path(output)
    output.mkdir(parents=True, mode=0o700, exist_ok=False)
    started = time.monotonic()
    zero_argument_policy = plan["method"].get("zero_argument_policy", "model-fill")
    summary, evidence = _summary(plan), Evidence(plan["mode"], zero_argument_policy=zero_argument_policy)
    old.save(output / "config.json", {"plan": plan, "plan_sha256": expected_hash,
        "service_manifest_sha256": plan["service_binding"]["file_sha256"],
        "command": prior._redacted_command(sys.argv), "python": sys.version,
        "credentials_explicit": credentials is not None, "credentials_path_archived": False})
    old.save(output / "summary.json", summary)
    def record(kind, payload):
        evidence.observe(kind, payload)
        with (output / "wire.private.jsonl").open("ab") as stream:
            os.chmod(stream.name, 0o600)
            stream.write(old.canonical({"kind": kind, "payload": payload}) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
    processor = handler = scope = shared = None
    try:
        from benchmark_probe.stepwise import StepwiseProcessor
        local = default_local_client(plan, record)
        def remaining_time():
            remaining = LIMITS["case_timeout_s"] - (time.monotonic() - started)
            if remaining <= 0:
                raise old.ProbeStop("case_timeout")
            local.timeout_s = min(LIMITS["request_timeout_s"], remaining)
        def local_generate(request):
            remaining_time()
            response = local.generate(request)
            resolved = response.get("provider_metadata", {}).get("resolved_model")
            if resolved is not None and resolved != MODEL:
                from fyp_pilot.local_client import LocalClientError
                usage = response.get("usage")
                generated = usage.get("completion_tokens") if isinstance(usage, dict) else None
                raise LocalClientError("model_identity_mismatch", usage=usage,
                    generated_tokens=generated if type(generated) is int and generated >= 0 else None,
                    provider_metadata=response.get("provider_metadata"))
            return response
        def count_tokens(request):
            remaining_time()
            return local.count_tokens(request)
        jev_decide = None
        if plan["mode"].endswith("_jev"):
            jev_decide, scope, shared = make_jev_callback(ledger, credentials, output, record,
                deadline_monotonic=started + LIMITS["case_timeout_s"])
        processor = StepwiseProcessor(local_generate, mode=plan["mode"], case_id=case_id, record=record,
            candidate_rebuild_feedback=plan["method"]["candidate_rebuild_feedback"],
            zero_argument_policy=zero_argument_policy,
            jev_decide=jev_decide, count_tokens=count_tokens,
            max_input_tokens=LIMITS["input_cap"], max_model_len=LIMITS["max_model_len"],
            max_outer_requests=LIMITS["max_outer_requests"], max_local_calls=LIMITS["max_local_calls"],
            max_judge_calls=LIMITS["max_judge_calls"], max_total_calls=LIMITS["max_total_calls"],
            max_output_tokens=4096, seed=plan["sampling"]["seed"],
            deadline_seconds=max(0.001, LIMITS["case_timeout_s"] - (time.monotonic() - started)))
        handler, scorer = make_handler(upstream, output / "official-scratch", processor, record, plan)
        load_entries, load_truth, serializable = load_official_utils()
        entry = next(e for e in load_entries(old.CATEGORY) if e["id"] == case_id)
        result, metadata = handler.inference(deepcopy(entry), include_input_log=True, exclude_state_log=False)
        old.save(output / "inference.private.json", serializable({"id": case_id, "result": result, **metadata}), sort_keys=False)
        evidence.official_metadata(metadata)
        record("bfcl_generation_completed", {"id": case_id, "outer_requests": handler.calls})
        truth = next(e for e in load_truth(old.CATEGORY) if e["id"] == case_id)
        score = scorer(handler, case_id, result, truth["ground_truth"], deepcopy(entry),
                       handler.model_name_underline_replaced, old.CATEGORY)
        require(isinstance(score, dict) and type(score.get("valid")) is bool, "official_score_not_boolean")
        old.save(output / "score.private.json", serializable(score), sort_keys=False)
        summary.update(status="scored", official_valid=score["valid"], official_scored=True,
                       full_agent_run_completed=True)
    except Exception as exc:
        code = getattr(exc, "code", str(exc) if isinstance(exc, old.ProbeStop) else type(exc).__name__)
        summary.update(status="stopped", termination_reason=code)
        old.save(output / "error.private.json", {"type": type(exc).__name__, "code": code})
    finally:
        stats = processor.summary() if processor is not None else None
        outer_requests = handler.calls if handler is not None else 0
        summary.update(processor=stats, outer_requests=outer_requests,
            official_tool_feedback_count=len(handler.tool_feedback) if handler is not None else 0,
            elapsed_seconds=time.monotonic() - started, ended_at=utc(),
            official_score_zero_is_pipeline_failure=False,
            **evidence.finalize(scored=summary["official_scored"], outer_requests=outer_requests, stats=stats))
        if scope is not None:
            cost = scope.snapshot()
            summary["api_accounting"] = {key: cost[key] for key in (
                "limit_usd", "spent_usd", "held_usd", "available_usd", "shared_available_usd", "shared_frozen")}
            summary["api_accounting"]["reservation_rows"] = len(cost["rows"])
        if shared is not None:
            old.save(output / "cost-after.private.json", prior._safe_cost_snapshot(shared))
        old.save(output / "summary.json", summary)
        index_artifacts(output)
    return summary


def run(upstream, plan_path, expected_hash, output, *, service_manifest, ledger=None, credentials=None):
    """Run one fresh child under a hard deadline; never restart or expand it."""
    plan_path, service_manifest = Path(plan_path).resolve(), Path(service_manifest).resolve()
    plan = read_plan(upstream, plan_path, expected_hash, service_manifest)
    validate_external_arguments(plan, ledger, credentials)
    output = Path(output).resolve()
    output.mkdir(parents=True, mode=0o700, exist_ok=False)
    command = [sys.executable, str(Path(__file__).resolve()), "_case", "--upstream", str(Path(upstream).resolve()),
        "--plan", str(plan_path), "--plan-sha256", expected_hash, "--service-manifest", str(service_manifest),
        "--output", str(output / "case")]
    if plan["mode"].endswith("_jev"):
        command.extend(["--ledger", str(Path(ledger).resolve()), "--credentials", str(Path(credentials).resolve())])
    hard_timeout = LIMITS["case_timeout_s"]
    old.save(output / "config.json", {"plan": plan, "plan_sha256": expected_hash,
        "service_manifest_sha256": plan["service_binding"]["file_sha256"], "python": sys.version,
        "command": prior._redacted_command(command), "hard_timeout_s": hard_timeout,
        "packages": {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()},
        "credentials_path_archived": False})
    summary, started = _summary(plan), time.monotonic()
    old.save(output / "summary.json", summary)
    execution = {"started_at": utc(), "command": prior._redacted_command(command),
                 "hard_timeout_s": hard_timeout, "status": "started", "attempts": 1}
    try:
        with (output / "console.private.log").open("xb") as console:
            process = subprocess.run(command, stdout=console, stderr=subprocess.STDOUT, timeout=hard_timeout)
        execution.update(returncode=process.returncode, timed_out=False)
        child = json.loads((output / "case/summary.json").read_text())
        require(process.returncode == 0 and child.get("id") == plan["ids"][0] and child.get("protocol") == plan["protocol"]
                and child.get("mode") == plan["mode"] and child.get("status") in {"scored", "stopped"}, "worker_failure")
        summary = child
        execution["status"] = "finished"
    except subprocess.TimeoutExpired:
        execution.update(status="stopped", timed_out=True, returncode=None)
        summary.update(status="stopped", termination_reason="case_timeout")
    except Exception as exc:
        execution.update(status="stopped", error_type=type(exc).__name__)
        summary.update(status="stopped", termination_reason="worker_failure", exception_type=type(exc).__name__)
    finally:
        summary.update(worker_elapsed_seconds=time.monotonic() - started, parent_ended_at=utc())
        execution.update(ended_at=utc(), elapsed_seconds=time.monotonic() - started)
        old.save(output / "execution.json", execution)
        old.save(output / "summary.json", summary)
        index_artifacts(output)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "run", "_case"):
        sub = commands.add_parser(name)
        sub.add_argument("--upstream", required=True)
        sub.add_argument("--service-manifest", required=True)
        sub.add_argument("--output", required=True)
        if name == "prepare":
            sub.add_argument("--mode", choices=MODES, required=True)
            sub.add_argument("--seed", type=int, default=0)
            sub.add_argument("--candidate-rebuild-feedback", choices=REBUILD_POLICIES,
                             default="outcome-only-v1")
            sub.add_argument("--zero-argument-policy", choices=ZERO_ARGUMENT_POLICIES, default="model-fill")
            sub.add_argument("--case-id", choices=(CASE_ID, "multi_turn_base_110"), default=CASE_ID)
        else:
            sub.add_argument("--plan", required=True)
            sub.add_argument("--plan-sha256", required=True)
            sub.add_argument("--ledger")
            sub.add_argument("--credentials")
    args = parser.parse_args(argv)
    if args.command == "prepare":
        result = prepare(args.upstream, args.output, mode=args.mode, service_manifest=args.service_manifest,
                         seed=args.seed, candidate_rebuild_feedback=args.candidate_rebuild_feedback,
                         zero_argument_policy=args.zero_argument_policy, case_id=args.case_id)
    else:
        method = run if args.command == "run" else case_run
        result = method(args.upstream, args.plan, args.plan_sha256, args.output,
                        service_manifest=args.service_manifest, ledger=args.ledger, credentials=args.credentials)
    print(json.dumps(result, ensure_ascii=False))
    return 0 if args.command in {"prepare", "_case"} or result.get("status") == "scored" else 2


if __name__ == "__main__":
    raise SystemExit(main())
