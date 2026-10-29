"""Four-GPU round worker: online Jev planning and source-bound context methods.

All conditions route with Jev's complete public RF menu. Paid calls only pass
through the existing single broker, whose durable ledgers and unknown charges
remain authoritative. The worker never creates a ledger or opens credentials.
Historical runners and their condition IDs are deliberately left unchanged.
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
from benchmark_probe import bfcl_context_probe as context_prior
from benchmark_probe import bfcl_stepwise as stepwise
from benchmark_probe.on_demand import require, digest

old = prior.old
PROTOCOL = "bfcl-parameter-view-round-case-v1"
EXPERIMENT_ID = "exp-20261024-parameter-view-mechanism"
CONDITIONS = ("N0", "R0", "RZ", "F", "S", "C", "DM", "TRIM", "READ", "D", "M", "READ-UI", "READ-DIRECT")
VIEW_POLICIES = {"F":"full", "S":"score", "C":"select", "DM":"graded", "TRIM":"trim", "READ":"read", "D":"delete", "M":"marker", "READ-UI":"read-ui", "READ-DIRECT":"read-direct"}
CASES = tuple(range(200))  # Controllers separately freeze their authorized task subset.
LIMITS = deepcopy(stepwise.LIMITS)
service_binding = context_prior.service_binding
source_hashes = context_prior.source_hashes


def wire_record_bytes(kind, payload):
    # Runtime parameter order comes from schema insertion order. Canonical
    # hashes still sort object keys, but the private journal must retain that
    # order so an independent offline replay sees the same original request.
    return json.dumps({"kind": kind, "payload": payload}, ensure_ascii=False,
                      allow_nan=False, separators=(",", ":")).encode("utf-8")


def broker_run_identity(output, condition, case_id):
    # Different attempts may reuse the same leaf slot name, but must not replay
    # an earlier provider response through the broker's persistent deduplication.
    return EXPERIMENT_ID + ":" + digest(str(Path(output).resolve()))[:20] + ":" + condition + ":" + case_id


def condition_policy(condition_id):
    require(condition_id in CONDITIONS, "round_condition_outside_plan")
    policy = VIEW_POLICIES.get(condition_id)
    return {"route": "native" if condition_id == "N0" else "jev-complete-public-rf-menu",
        "fill_granularity": "one-parameter-at-a-time" if policy else "whole-function",
        "fill_instruction_policy": "per-parameter-value-v1" if policy else "legacy-fill-v1",
        "zero_argument_policy": "model-fill" if condition_id in {"N0","R0"} else "bfcl-empty-v1",
        "view_policy": policy, "source_mutation_allowed": False,
        "binding_hashes_visible_to_fill_model": False if policy else None,
        "user_requirements_verbatim": True, "parameter_values_generated_by": "local-4b",
        "lookup_enabled": condition_id in {"READ","READ-UI","READ-DIRECT"},
        "internal_attention_bias_enabled": False,
        "parameter_semantic_audit_enabled": False,
        "generated_interpretation_candidates_enabled": False}


def make_plan(upstream, service_manifest, *, case_id, condition_id, seed=0, stage="pilot", scope_limit_usd="5", execution_policy="legacy-32-v1"):
    old.verify_upstream(upstream)
    require(case_id in {f"multi_turn_base_{i}" for i in CASES},
            "parameter_view_case_outside_plan")
    method = condition_policy(condition_id)
    require(type(seed) is int and seed in (0, 1, 2), "parameter_view_seed_outside_plan")
    require(stage in {"smoke", "pilot"}, "parameter_view_invalid_budget_stage")
    require(scope_limit_usd in {"5", "40"}, "round_invalid_scope_limit")
    require(execution_policy in {"legacy-32-v1", "official-turns-durable-v1"}, "bfcl_execution_policy")
    limits = deepcopy(LIMITS)
    if execution_policy == "official-turns-durable-v1":
        limits["max_outer_requests"] = None
    binding = service_binding(service_manifest)
    plan = {
        "protocol": PROTOCOL, "experiment_id": EXPERIMENT_ID,
        "condition_id": condition_id, "ids": [case_id], "planned": 1,
        "upstream_commit": old.COMMIT, "model": prior.MODEL,
        "model_revision": prior.MODEL_REVISION,
        "sampling": {**old.SAMPLING, "seed": seed}, "limits": limits,
        "method": method, "service_binding": binding, "source_hashes": source_hashes(upstream),
        "base_url": binding["manifest"]["base_url"].removesuffix("/v1"),
        "budget_stage": stage, "shared_ledger_owned_by_broker": True,
        "api_budget": {"shared_limit_usd": "50", "round_scope_limit_usd": scope_limit_usd,
                       "round_smoke_limit_usd": "1", "reset_allowed": False},
        "references_decoded_for_scoring": "after_generation_only",
        "reference_file_hashed_before_generation": True,
        "reference_content_sent_to_model": False, "retries": 0,
        "historically_exposed_case_population": True,
        "statistical_benefit_established": False,
        "native_budget_differs_from_historical": True,
    }
    if execution_policy != "legacy-32-v1":
        plan["execution_policy"] = execution_policy
    return plan


def read_plan(upstream, path, expected_hash, service_manifest):
    raw = Path(path).read_bytes()
    require(old.digest(raw) == expected_hash, "parameter_view_plan_sha256_mismatch")
    plan = json.loads(raw)
    require(isinstance(plan, dict) and isinstance(plan.get("ids"), list)
            and len(plan["ids"]) == 1, "parameter_view_invalid_plan")
    expected = make_plan(upstream, service_manifest, case_id=plan["ids"][0],
                         condition_id=plan.get("condition_id"),
                         seed=plan.get("sampling", {}).get("seed"),
                         stage=plan.get("budget_stage"),
                         scope_limit_usd=plan.get("api_budget", {}).get("round_scope_limit_usd"),
                         execution_policy=plan.get("execution_policy", "legacy-32-v1"))
    require(plan == expected, "parameter_view_plan_source_service_changed")
    return plan


def make_processor(plan, local_generate, count_tokens, record, *, route=None, context=None, remaining=600):
    from benchmark_probe.stepwise import StepwiseProcessor
    from benchmark_probe.parameter_view_processor import ParameterViewProcessor
    from benchmark_probe.parameter_lookup import LookupParameterProcessor
    from benchmark_probe.context_native import NativeContextProcessor
    cid = plan["condition_id"]
    policy = condition_policy(cid)
    require(plan["method"] == policy, "round_policy_mismatch")
    common = dict(case_id=plan["ids"][0], record=record, count_tokens=count_tokens,
        max_outer_requests=plan["limits"]["max_outer_requests"],
        max_local_calls=plan["limits"]["max_local_calls"], max_judge_calls=plan["limits"]["max_judge_calls"],
        max_total_calls=plan["limits"]["max_total_calls"], max_output_tokens=4096, seed=plan["sampling"]["seed"],
        max_input_tokens=126976, max_model_len=131072, deadline_seconds=max(0.001, remaining))
    if cid == "N0":
        return NativeContextProcessor(local_generate, condition_id="N0", **common)
    require(callable(route), "round_route_broker_required")
    common.update(jev_decide=route, zero_argument_policy=policy["zero_argument_policy"])
    if cid in VIEW_POLICIES:
        if cid != "F": require(callable(context), "round_context_broker_required")
        cls = LookupParameterProcessor if policy["lookup_enabled"] else ParameterViewProcessor
        return cls(local_generate, view_policy=policy["view_policy"], context_decide=context,
            visible_binding_hashes=False, **common)
    return StepwiseProcessor(local_generate, mode="rf_jev", fill_instruction_policy="legacy-fill-v1", **common)


def _new_evidence(condition_id):
    if condition_id == "N0":
        from benchmark_probe.context_evidence import ContextEvidence
        return ContextEvidence("N0")
    if condition_id in {"R0","RZ"}:
        from benchmark_probe.parameter_view_evidence import ParameterViewEvidence
        return ParameterViewEvidence("RJ-OLD" if condition_id == "R0" else "RJ-OLD-Z")
    from benchmark_probe.round_evidence import RoundEvidence
    return RoundEvidence(VIEW_POLICIES[condition_id], visible_binding_hashes=False)


def _base_summary(plan):
    return {"protocol": PROTOCOL, "experiment_id": EXPERIMENT_ID,
        "id": plan["ids"][0], "condition_id": plan["condition_id"],
        "status": "started", "official_valid": None, "official_scored": False,
        "technical_gate_passed": False, "technical_gate_evaluated": False,
        "statistical_benefit_established": False, "started_at": prior.utc(),
        "planned": 1, "retries": 0}


def case_run(upstream, plan, output, *, broker_url=None, broker_token=None, broker_recovery=False,
             task_clock=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    started = time.monotonic()
    summary = _base_summary(plan)
    old.save(output / "summary.json", summary)
    old.save(output / "config.json", {"plan": plan, "python": sys.version,
        "packages": {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()},
        "broker_used": True, "api_credentials_opened_by_worker": False,
        "ledger_created_or_reset_by_worker": False})
    evidence = processor = handler = None
    entry = scorer = load_truth = serializable = None
    heartbeat=None
    if task_clock is not None:
        from benchmark_probe.task_clock import ClockHeartbeat
        heartbeat=ClockHeartbeat(output,task_clock).__enter__()

    def record(kind, payload):
        if evidence is not None:
            evidence.observe(kind, payload)
        with (output / "wire.private.jsonl").open("ab") as stream:
            os.chmod(stream.name, 0o600)
            stream.write(wire_record_bytes(kind, payload) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())

    try:
        require(broker_url is not None and broker_token is not None,
                "parameter_view_broker_required")
        evidence = _new_evidence(plan["condition_id"])
        from fyp_pilot.local_client import LocalClient
        client = LocalClient(prior.MODEL, profile="N", base_url=plan["base_url"], record=record,
                             input_cap=126976, max_model_len=131072, timeout_s=120)

        def remaining():
            value = task_clock.remaining() if task_clock is not None else LIMITS["case_timeout_s"] - (time.monotonic() - started)
            if value <= 0:
                raise old.ProbeStop("case_timeout")
            client.timeout_s = min(LIMITS["request_timeout_s"], value)
            return value

        def generate(request):
            remaining()
            response = client.generate(request)
            resolved = response.get("provider_metadata", {}).get("resolved_model")
            if resolved is not None and resolved != prior.MODEL:
                from fyp_pilot.local_client import LocalClientError
                usage = response.get("usage")
                generated = usage.get("completion_tokens") if isinstance(usage, dict) else None
                raise LocalClientError("model_identity_mismatch", usage=usage,
                    generated_tokens=generated if type(generated) is int and generated >= 0 else None,
                    provider_metadata=response.get("provider_metadata"))
            return response

        def count_tokens(request):
            remaining()
            return client.count_tokens(request)

        from benchmark_probe.broker_client import make_broker_callback
        identity = broker_run_identity(output, plan["condition_id"], plan["ids"][0])
        deadline = time.time() + remaining()
        if task_clock is not None:
            from benchmark_probe.clocked_broker import make_callback
            task_clock.record=record
            route=make_callback(broker_url,broker_token,identity,'route',task_clock,
                                stage=plan['budget_stage'],record=record)
        else:
            route = make_broker_callback(broker_url, broker_token, identity, "route", deadline,
                                         stage=plan["budget_stage"], recover_lost_reply=broker_recovery)
        context = None
        if plan["condition_id"] in VIEW_POLICIES and plan["condition_id"] != "F":
            context = make_broker_callback(broker_url, broker_token, identity, "context", deadline,
                                           stage=plan["budget_stage"], recover_lost_reply=broker_recovery)
        if plan["condition_id"] in {"READ", "READ-UI", "READ-DIRECT"}:
            evidence.count_tokens = count_tokens
        processor = make_processor(plan, generate, count_tokens, record, route=route,
                                   context=context, remaining=remaining())
        processor.task_clock=task_clock
        handler, scorer = stepwise.make_handler(upstream, output / "official-scratch", processor, record, plan)
        load_entries, load_truth, serializable = prior.load_official_utils()
        entry = next(e for e in load_entries(old.CATEGORY) if e["id"] == plan["ids"][0])
        result, metadata = handler.inference(deepcopy(entry), include_input_log=True, exclude_state_log=False)
        old.save(output / "inference.private.json", serializable({"id": entry["id"], "result": result, **metadata}),
                 sort_keys=False)
        closeout = getattr(handler, "closeout", None) or {}
        require(not getattr(handler, "closeout_errors", []), "bfcl_closeout_persistence_failed")
        summary["inference_returned"] = True
        summary["official_loop_force_quit"] = bool(closeout.get("force_quit"))
        summary["execution_complete"] = not summary["official_loop_force_quit"]
        evidence.official_metadata(metadata)
        record("bfcl_generation_completed", {"id": entry["id"], "outer_requests": handler.calls})
        # This is deliberately the first decoding of the reference contents.
        truth = next(e for e in load_truth(old.CATEGORY) if e["id"] == entry["id"])
        score = scorer(handler, entry["id"], result, truth["ground_truth"], deepcopy(entry),
                       handler.model_name_underline_replaced, old.CATEGORY)
        require(isinstance(score, dict) and type(score.get("valid")) is bool,
                "parameter_view_official_score_not_boolean")
        old.save(output / "score.private.json", serializable(score), sort_keys=False)
        summary.update(status="scored", official_scored=True, official_valid=score["valid"],
                       task_success=score["valid"], score_scope="returned_official_result")
    except Exception as exc:
        code = getattr(exc, "code", str(exc) if isinstance(exc, old.ProbeStop) else type(exc).__name__)
        summary.update(status="stopped", termination_reason=code)
        from benchmark_probe.wait_all_recovery import fault_metadata
        summary['fault'] = fault_metadata(exc)
        old.save(output / "error.private.json", {"type": type(exc).__name__, "code": code})
        summary["execution_complete"] = False
        summary["task_success"] = False
        if plan.get("execution_policy") == "official-turns-durable-v1" and handler is not None:
            from benchmark_probe.bfcl_closeout import score_interrupted
            score_interrupted(handler, scorer, entry,
                              load_truth, serializable, output, summary, evidence, record)
    finally:
        if heartbeat is not None:
            heartbeat.__exit__(None,None,None)
            summary['task_clock']=task_clock.snapshot()
        stats = processor.summary() if processor else None
        outer = handler.calls if handler else 0
        checks = {"technical_gate_passed": False, "technical_gate_evaluated": False,
                  "technical_gate_status": "interface_gate_pending"}
        if evidence is not None:
            try:
                checks = evidence.finalize(scored=summary["official_scored"], outer_requests=outer, stats=stats)
                checks["technical_gate_evaluated"] = True
            except Exception as exc:
                checks = {"technical_gate_passed": False, "technical_gate_evaluated": False,
                          "technical_gate_status": "evidence_audit_failed",
                          "evidence_error_type": type(exc).__name__}
        summary.update(processor=stats, outer_requests=outer,
            elapsed_seconds=time.monotonic() - started, ended_at=prior.utc(), **checks)
        old.save(output / "summary.json", summary)
        prior.index_artifacts(output)
    return summary


def prepare(args):
    plan = make_plan(args.upstream, args.service_manifest, case_id=args.case_id,
                     condition_id=args.condition_id, seed=args.seed, stage=args.stage, scope_limit_usd=args.scope_limit)
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation prevents an accidental preflight from replacing a run.
    with output.open("xb") as stream:
        stream.write(old.canonical(plan) + b"\n")
    return {"plan": str(output), "sha256": old.digest(output.read_bytes()),
            "planned": 1, "condition_id": args.condition_id, "id": args.case_id,
            "model_calls": 0, "paid_api_calls": 0}


def execute(args):
    require(args.broker_url is not None and args.broker_token is not None,
            "parameter_view_broker_required")
    plan = make_plan(args.upstream, args.service_manifest, case_id=args.case_id,
                     condition_id=args.condition_id, seed=args.seed, stage=args.stage, scope_limit_usd=args.scope_limit)
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    path = output / "run-plan.json"
    old.save(path, plan)
    command = [sys.executable, str(Path(__file__).resolve()), "_case",
        "--upstream", str(Path(args.upstream).resolve()), "--service-manifest",
        str(Path(args.service_manifest).resolve()), "--plan", str(path),
        "--plan-sha256", old.digest(path.read_bytes()), "--output", str(output / "case"),
        "--broker-url", args.broker_url, "--broker-token", str(Path(args.broker_token).resolve())]
    old.save(output / "execution.json", {"command": prior._redacted_command(command),
        "hard_timeout_s": LIMITS["case_timeout_s"], "started_at": prior.utc(), "attempts": 1})
    started = time.monotonic()
    result = _base_summary(plan)
    try:
        with (output / "console.private.log").open("xb") as log:
            os.chmod(log.name, 0o600)
            done = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                  timeout=LIMITS["case_timeout_s"])
        child_summary = output / "case/summary.json"
        if child_summary.is_file():
            result = json.loads(child_summary.read_text())
        else:
            result.update(status="stopped", termination_reason="worker_exited_without_summary")
        result["worker_returncode"] = done.returncode
    except subprocess.TimeoutExpired:
        result.update(status="stopped", termination_reason="case_timeout",
                      official_scored=False, official_valid=None,
                      usage_incomplete=True, charge_unknown=True)
    except Exception as exc:
        result.update(status="stopped", termination_reason="worker_parent_error",
                      parent_error_type=type(exc).__name__, usage_incomplete=True)
    result.update(parent_elapsed_seconds=time.monotonic() - started, ended_at=prior.utc())
    old.save(output / "summary.json", result)
    prior.index_artifacts(output)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "execute", "_case"):
        child = sub.add_parser(name)
        for flag in ("upstream", "service-manifest", "output"):
            child.add_argument("--" + flag, required=True)
        child.add_argument("--broker-url")
        child.add_argument("--broker-token")
        if name != "_case":
            child.add_argument("--case-id", required=True)
            child.add_argument("--condition-id", required=True, choices=CONDITIONS)
            child.add_argument("--seed", type=int, default=0)
            child.add_argument("--stage", choices=("smoke", "pilot"), default="pilot")
            child.add_argument("--scope-limit", choices=("5", "40"), default="5")
        else:
            child.add_argument("--plan", required=True)
            child.add_argument("--plan-sha256", required=True)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        result = prepare(args)
    elif args.command == "execute":
        result = execute(args)
    else:
        plan = read_plan(args.upstream, args.plan, args.plan_sha256, args.service_manifest)
        result = case_run(args.upstream, plan, args.output,
                          broker_url=args.broker_url, broker_token=args.broker_token)
    keys = ("id", "condition_id", "status", "official_valid", "technical_gate_passed",
            "termination_reason", "elapsed_seconds", "plan", "sha256", "model_calls", "paid_api_calls")
    print(json.dumps({k: result[k] for k in keys if k in result}))


if __name__ == "__main__":
    main()
