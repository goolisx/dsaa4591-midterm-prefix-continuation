"""Single fixed BFCL case through the shared on-demand H0/self/Jev processor.

This entry point can run only multi_turn_base_44, 4B N4096, serially. It uses
BFCL's pinned native conversation, executor and official per-case checker.
Preparing metadata is offline. Jev is constructed only by an explicitly invoked
Jev run with an existing shared ledger and a private credential file. There are
no retries, resume, arbitrary-case, batch, service-start, or shutdown options.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark_probe import bfcl_probe as old

PROTOCOL = "bfcl-on-demand-single-case-v1"
CASE_ID = "multi_turn_base_44"
MODEL = "Qwen/Qwen3.5-4B"
MODEL_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
MODES = ("h0", "self", "jev")
LIMITS = {"max_total_calls": 32, "max_local_calls": 32, "max_judge_calls": 4,
          "max_output_tokens_per_call": 4096, "max_completion_tokens_total": 32 * 4096,
          "case_timeout_s": 300, "request_timeout_s": 120,
          "max_model_len": 131072, "input_cap": 126976, "concurrency": 1}
METHOD = {"shared_processor": "benchmark_probe.on_demand.OnDemandProcessor",
          "delegation": "actor_generated_decision_request_only",
          "judge_ablation": "same_public_information_contract_replace_judge_only",
          "actual_end_to_end_payloads_paired": False,
          "executor": "real_local_model_response_validated_before_official_loop",
          "references_opened": "after_generation_only", "retries": 0,
          "resume": False, "bulk_supported": False,
          "controlled_condition_is_natural_benefit_evidence": False}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def utc():
    return datetime.now(timezone.utc).isoformat()


def _hash(value):
    return old.digest(old.canonical(value))


def _is_hash(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def source_hashes(upstream):
    """Hash pinned official code/data plus every imported custom decision layer."""
    source = Path(__file__).resolve().parents[1]
    custom = [Path(__file__).resolve(), source / "benchmark_probe/on_demand.py",
              source / "benchmark_probe/bfcl_decision_probe.py", source / "run_pilot.py",
              *sorted((source / "fyp_pilot").glob("*.py"))]
    return {**old.source_hashes(upstream), **{
        "custom/" + str(p.relative_to(source)): old.digest(p.read_bytes()) for p in custom}}


def validate_service(service):
    """Validate an archived readiness receipt; this does not start a service."""
    require(isinstance(service, dict), "service_manifest_not_object")
    for key, expected in {"model": MODEL, "model_revision": MODEL_REVISION,
                          "tokenizer_revision": MODEL_REVISION, "status": "ready",
                          "dtype": "bfloat16", "max_model_len": 131072,
                          "max_num_seqs": 1}.items():
        require(service.get(key) == expected and
                (type(service[key]) is type(expected)), "service_configuration_mismatch:" + key)
    require(service.get("base_url") in {"http://127.0.0.1:8000", "http://127.0.0.1:8000/v1"},
            "service_loopback_origin_mismatch")
    require(type(service.get("pid")) is int and service["pid"] > 0 and
            str(service.get("proc_start_ticks", "")).isdigit(), "service_process_identity_missing")
    require(isinstance(service.get("ready_at"), str), "service_ready_at_missing")
    ready = datetime.fromisoformat(service["ready_at"])
    require(ready.tzinfo is not None and ready <= datetime.now(timezone.utc), "service_ready_time_invalid")
    files = service.get("model_file_checks")
    require(isinstance(files, list) and bool(files) and all(
        isinstance(f, dict) and isinstance(f.get("name"), str) and _is_hash(f.get("sha256")) and
        type(f.get("bytes")) is int and f["bytes"] > 0 for f in files), "model_file_receipts_missing")
    names = {f["name"] for f in files}
    require("config.json" in names and "chat_template.jinja" in names and
            any(name.endswith(".safetensors") for name in names), "model_file_receipts_incomplete")
    require(all(f.get("hash_rechecked") is True for f in files if f["bytes"] < 64 * 1024 * 1024),
            "small_model_files_not_rechecked")
    require(any(row.get("id") == MODEL and row.get("max_model_len") == 131072
                for row in service.get("models_response", {}).get("data", [])
                if isinstance(row, dict)), "service_models_response_missing")


def service_binding(path):
    path = Path(path)
    raw = path.read_bytes()
    service = json.loads(raw)
    validate_service(service)
    return {"file_sha256": old.digest(raw), "canonical_sha256": _hash(service), "manifest": service}


def make_plan(upstream, *, mode, service_manifest, controlled_first_delegation=False, seed=0):
    old.verify_upstream(upstream)
    require(mode in MODES, "unsupported_agent_mode")
    require(type(seed) is int and 0 <= seed < 2 ** 31, "invalid_seed")
    require(type(controlled_first_delegation) is bool and
            not (mode == "h0" and controlled_first_delegation), "invalid_controlled_condition")
    entries = old.rows(old.root_path(upstream) / f"bfcl_eval/data/BFCL_v4_{old.CATEGORY}.json")
    require(len(entries) == 200 and sum(e.get("id") == CASE_ID for e in entries) == 1,
            "fixed_task_population_changed")
    return {"protocol": PROTOCOL, "benchmark": "bfcl", "upstream_commit": old.COMMIT,
            "category": old.CATEGORY, "selection": "fixed-single-case-acceptance",
            "ids": [CASE_ID], "planned": 1, "mode": mode, "model": MODEL,
            "model_revision": MODEL_REVISION, "tokenizer_revision": MODEL_REVISION,
            "profile": "N", "sampling": {**old.SAMPLING, "seed": seed},
            "base_url": "http://127.0.0.1:8000", "limits": deepcopy(LIMITS),
            "method": deepcopy(METHOD), "controlled_first_delegation": controlled_first_delegation,
            "condition": "controlled-delegation-wiring" if controlled_first_delegation else "natural",
            "service_binding": service_binding(service_manifest), "source_hashes": source_hashes(upstream),
            "api_budget": {"shared_limit_usd": "4.50", "scope_limit_usd": "1.00"} if mode == "jev" else None,
            "official_cli_reproduction": False, "model_card_score_reproduction": False,
            "single_case_only": True, "global_gate_authorized": False,
            "latency_scope": "serial_requires_exclusive_service"}


def validate_plan(plan, upstream, service_manifest):
    require(isinstance(plan, dict), "plan_not_object")
    expected = make_plan(upstream, mode=plan.get("mode"), service_manifest=service_manifest,
                         controlled_first_delegation=plan.get("controlled_first_delegation"),
                         seed=plan.get("sampling", {}).get("seed"))
    require(plan == expected, "frozen_agent_plan_source_service_mismatch")


def prepare(upstream, output, *, mode, service_manifest, controlled_first_delegation=False, seed=0):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    plan = make_plan(upstream, mode=mode, service_manifest=service_manifest,
                     controlled_first_delegation=controlled_first_delegation, seed=seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    old.save(output, plan)
    return {"plan": str(output), "sha256": old.digest(output.read_bytes()), "planned": 1,
            "case_id": CASE_ID, "mode": mode, "condition": plan["condition"], "network_calls": 0}


def read_plan(upstream, plan_path, expected_hash, service_manifest):
    require(_is_hash(expected_hash), "plan_sha256_invalid")
    raw = Path(plan_path).read_bytes()
    require(old.digest(raw) == expected_hash, "plan_sha256_mismatch")
    plan = json.loads(raw)
    validate_plan(plan, upstream, service_manifest)
    return plan


def make_handler(upstream, scratch, processor, record, plan, clock=time.monotonic):
    """Inherit the pinned native parser/loop; replace only its query callback."""
    prototype, scorer = old.make_handler(upstream, scratch, processor, record,
                                        max_calls=plan["limits"]["max_total_calls"], clock=clock)
    class AgentBridge(type(prototype)):
        def __init__(self):
            super().__init__()
            self.tool_feedback = set()
            self.tool_feedback_after_delegation = set()
            self.delegation_seen = False

        def _query_FC(self, data):
            if self.calls >= plan["limits"]["max_total_calls"]:
                raise old.ProbeStop("outer_query_limit")
            request = {"messages": deepcopy(data["message"]), "tools": deepcopy(data["tools"]),
                       "max_output_tokens": plan["sampling"]["max_output_tokens"],
                       "seed": plan["sampling"]["seed"]}
            for position, message in enumerate(request["messages"]):
                if message.get("role") == "tool":
                    identity = _hash({"position": position, "message": message})
                    newly_observed = identity not in self.tool_feedback
                    self.tool_feedback.add(identity)
                    if newly_observed:
                        record("bfcl_tool_feedback", {"outer_request_index": self.calls,
                            "message": deepcopy(message), "message_sha256": _hash(message)})
                    if self.delegation_seen and newly_observed:
                        self.tool_feedback_after_delegation.add(identity)
            self.allowed_names = {tool["function"]["name"] for tool in data["tools"]}
            data["inference_input_log"] = deepcopy(request)
            self.calls += 1
            record("bfcl_agent_request", {"outer_request_index": self.calls - 1, "request": request})
            started = clock()
            response = processor.generate(request)
            self.delegation_seen = processor.summary().get("delegations_requested", 0) > 0
            record("bfcl_agent_response", {"outer_request_index": self.calls - 1, "response": response})
            return response, clock() - started
    return AgentBridge(), scorer


def load_official_utils():
    from bfcl_eval.utils import load_dataset_entry, load_ground_truth_entry, make_json_serializable
    return load_dataset_entry, load_ground_truth_entry, make_json_serializable


def index_artifacts(output):
    output = Path(output)
    index = output / "artifact-index.json"
    old.save(index, {"files": {str(p.relative_to(output)): old.digest(p.read_bytes())
                               for p in sorted(output.rglob("*")) if p.is_file() and p != index},
                     "private_payloads_present": True})


def validate_external_arguments(plan, ledger, credentials):
    if plan["mode"] == "jev":
        require(ledger is not None and credentials is not None, "jev_requires_explicit_ledger_and_credentials")
    else:
        require(ledger is None and credentials is None, "non_jev_must_not_open_ledger_or_credentials")


def default_local_client(plan, record):
    from fyp_pilot.local_client import LocalClient
    return LocalClient(MODEL, "N", base_url=plan["base_url"], record=record,
                       timeout_s=120, input_cap=LIMITS["input_cap"], max_model_len=131072)


def _safe_cost_snapshot(shared):
    snapshot = shared.snapshot()
    return {key: snapshot[key] for key in ("limit_usd", "spent_usd", "held_usd", "available_usd", "frozen")}


def make_jev_callback(ledger, credentials, output, record, *, deadline_monotonic=None):
    from run_pilot import credentials as load_credentials, existing_shared_ledger
    from benchmark_probe.bfcl_decision_probe import ScopedLedger
    from fyp_pilot.openrouter_bridge import OpenRouterBridge
    from fyp_pilot.transport import OpenRouterClient
    # This function is called only inside an explicit Jev worker, after output
    # creation. Never create/reset the shared history, clear holds, or resume.
    shared = existing_shared_ledger(Path(ledger), limit_usd="4.50")
    scope = ScopedLedger(shared, Path(output) / "scope-ledger.private.json")
    old.save(Path(output) / "cost-before.private.json", _safe_cost_snapshot(shared))
    load_credentials(Path(credentials))
    client = OpenRouterClient(ledger=scope, timeout_s=120)
    bridge = OpenRouterBridge(client, record=record)
    def decide(request):
        if deadline_monotonic is not None:
            remaining = deadline_monotonic - time.monotonic()
            if remaining <= 0:
                raise old.ProbeStop("case_timeout")
            client.timeout_s = min(120, remaining)
        return bridge.jev_decide(request)
    return decide, scope, shared


def _redacted_command(command):
    values = list(command)
    for flag in ("--credentials",):
        for i, value in enumerate(values[:-1]):
            if value == flag:
                values[i + 1] = "<explicit-private-file>"
    return values


def _summary(plan):
    return {"protocol": plan["protocol"], "id": plan["ids"][0], "mode": plan["mode"], "model": MODEL,
            "condition": plan["condition"], "controlled_first_delegation": plan["controlled_first_delegation"],
            "status": "started", "official_valid": None, "official_scored": False,
            "full_agent_run_completed": False, "delegation_path_verified": False,
            "delegated_tool_path_verified": False,
            "natural_benefit_analysis_eligible": not plan["controlled_first_delegation"],
            "statistical_benefit_established": False, "single_case_only": plan.get("single_case_only", True),
            "global_gate_authorized": False, "planned": 1, "retries": 0, "started_at": utc()}


def case_run(upstream, plan_path, expected_hash, output, *, service_manifest, ledger=None, credentials=None):
    """Fresh worker only. References are first loaded after inference returns."""
    plan = read_plan(upstream, plan_path, expected_hash, service_manifest)
    validate_external_arguments(plan, ledger, credentials)
    return _case_run_plan(upstream, plan, expected_hash, output, ledger=ledger, credentials=credentials)


def _case_run_plan(upstream, plan, expected_hash, output, *, ledger=None, credentials=None):
    """Execute an already frozen/validated plan; shared by the full-subset worker.

    The public single-case CLI still validates and permits only its original ID.
    No processor prompts, limits, score handling, or runtime globals are changed.
    """
    validate_external_arguments(plan, ledger, credentials)
    case_id = plan["ids"][0]
    output = Path(output)
    output.mkdir(parents=True, mode=0o700, exist_ok=False)
    started = time.monotonic()
    summary = _summary(plan)
    old.save(output / "config.json", {"plan": plan, "plan_sha256": expected_hash,
                                       "service_manifest": plan["service_binding"]["manifest"],
                                       "service_manifest_sha256": plan["service_binding"]["file_sha256"],
                                       "command": _redacted_command(sys.argv), "python": sys.version,
                                       "credentials_explicit": credentials is not None,
                                       "credentials_path_archived": False})
    old.save(output / "summary.json", summary)
    events = {"delegated_tool_actions": 0, "execution_messages": 0}
    expected_tool_feedback, matched_tool_feedback = {}, {}
    current_outer_request = -1
    def record(kind, payload):
        nonlocal current_outer_request
        if kind == "bfcl_agent_request":
            current_outer_request = payload["outer_request_index"]
        elif kind == "processor_execution_validated":
            message = payload.get("message", {})
            action = payload.get("action", {})
            is_tool = (isinstance(message, dict) and bool(message.get("tool_calls"))) or (
                isinstance(action, dict) and action.get("kind", action.get("type")) == "tool")
            events["execution_messages"] += 1
            events["delegated_tool_actions"] += int(is_tool)
            if is_tool and isinstance(message, dict):
                for call in message.get("tool_calls") or []:
                    if isinstance(call, dict) and isinstance(call.get("id"), str):
                        expected_ordinal = current_outer_request + 1
                        expected_tool_feedback[(call["id"], expected_ordinal)] = {"tool_call_id": call["id"],
                            "expected_feedback_outer_request_index": expected_ordinal,
                            "action_sha256": _hash(action), "message_sha256": _hash(message),
                            "payload_hash": payload.get("payload_hash"), "state_id": payload.get("state_id")}
        elif kind == "bfcl_tool_feedback":
            message = payload.get("message", {})
            call_id = message.get("tool_call_id") if isinstance(message, dict) else None
            binding_key = (call_id, payload.get("outer_request_index"))
            if binding_key in expected_tool_feedback and binding_key not in matched_tool_feedback:
                matched_tool_feedback[binding_key] = {**expected_tool_feedback[binding_key],
                    "tool_feedback_message_sha256": _hash(message)}
        with (output / "wire.private.jsonl").open("ab") as stream:
            os.chmod(stream.name, 0o600)
            stream.write(old.canonical({"kind": kind, "payload": payload}) + b"\n")
            stream.flush(); os.fsync(stream.fileno())
    processor = handler = scope = shared = None
    try:
        from benchmark_probe.on_demand import OnDemandProcessor
        local = default_local_client(plan, record)
        def local_generate(request):
            remaining = LIMITS["case_timeout_s"] - (time.monotonic() - started)
            if remaining <= 0:
                raise old.ProbeStop("case_timeout")
            local.timeout_s = min(LIMITS["request_timeout_s"], remaining)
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
            remaining = LIMITS["case_timeout_s"] - (time.monotonic() - started)
            if remaining <= 0:
                raise old.ProbeStop("case_timeout")
            local.timeout_s = min(LIMITS["request_timeout_s"], remaining)
            return local.count_tokens(request)
        jev_decide = None
        if plan["mode"] == "jev":
            jev_decide, scope, shared = make_jev_callback(ledger, credentials, output, record,
                                                           deadline_monotonic=started + LIMITS["case_timeout_s"])
        processor = OnDemandProcessor(local_generate, mode=plan["mode"], case_id=case_id, record=record,
            jev_decide=jev_decide, count_tokens=count_tokens,
            max_input_tokens=LIMITS["input_cap"], max_model_len=LIMITS["max_model_len"],
            max_local_calls=LIMITS["max_local_calls"],
            max_judge_calls=LIMITS["max_judge_calls"], max_total_calls=LIMITS["max_total_calls"],
            max_output_tokens=4096, seed=plan["sampling"]["seed"],
            deadline_seconds=max(0.001, LIMITS["case_timeout_s"] - (time.monotonic() - started)),
            controlled_first_delegation=plan["controlled_first_delegation"])
        handler, scorer = make_handler(upstream, output / "official-scratch", processor, record, plan)
        load_entries, load_truth, serializable = load_official_utils()
        entry = next(e for e in load_entries(old.CATEGORY) if e["id"] == case_id)
        result, metadata = handler.inference(deepcopy(entry), include_input_log=True, exclude_state_log=False)
        old.save(output / "inference.private.json", serializable({"id": case_id, "result": result, **metadata}), sort_keys=False)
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
        requested = stats.get("delegations_requested", 0) if stats else 0
        validated = stats.get("executions_validated", 0) if stats else 0
        feedback = len(handler.tool_feedback) if handler is not None else 0
        delegated_feedback = len(handler.tool_feedback_after_delegation) if handler is not None else 0
        path = summary["official_scored"] and requested > 0 and validated > 0
        summary.update(processor=stats, outer_requests=handler.calls if handler is not None else 0,
                       official_tool_feedback_count=feedback,
                       new_tool_feedback_after_any_delegation=delegated_feedback,
                       tool_feedback_after_delegation=len(matched_tool_feedback),
                       delegated_feedback_bindings=list(matched_tool_feedback.values()),
                       unmatched_delegated_feedback_bindings=[v for k, v in expected_tool_feedback.items()
                                                             if k not in matched_tool_feedback],
                       **events, delegation_path_verified=path,
                       delegated_tool_path_verified=path and bool(matched_tool_feedback),
                       elapsed_seconds=time.monotonic() - started, ended_at=utc(),
                       official_score_zero_is_pipeline_failure=False)
        if scope is not None:
            cost = scope.snapshot()
            summary["api_accounting"] = {key: cost[key] for key in
                ("limit_usd", "spent_usd", "held_usd", "available_usd", "shared_available_usd", "shared_frozen")}
            summary["api_accounting"]["reservation_rows"] = len(cost["rows"])
        if shared is not None:
            old.save(output / "cost-after.private.json", _safe_cost_snapshot(shared))
        old.save(output / "summary.json", summary)
        index_artifacts(output)
    return summary


def run(upstream, plan_path, expected_hash, output, *, service_manifest, ledger=None, credentials=None):
    """One child, one fixed episode, hard 300 s cap; never restart a child."""
    plan_path, service_manifest = Path(plan_path).resolve(), Path(service_manifest).resolve()
    plan = read_plan(upstream, plan_path, expected_hash, service_manifest)
    validate_external_arguments(plan, ledger, credentials)
    output = Path(output).resolve()
    output.mkdir(parents=True, mode=0o700, exist_ok=False)
    command = [sys.executable, str(Path(__file__).resolve()), "_case", "--upstream", str(Path(upstream).resolve()),
               "--plan", str(plan_path), "--plan-sha256", expected_hash,
               "--service-manifest", str(service_manifest), "--output", str(output / "case")]
    if plan["mode"] == "jev":
        command.extend(["--ledger", str(Path(ledger).resolve()), "--credentials", str(Path(credentials).resolve())])
    config = {"plan": plan, "plan_sha256": expected_hash, "service_manifest": plan["service_binding"]["manifest"],
              "service_manifest_sha256": plan["service_binding"]["file_sha256"], "python": sys.version,
              "command": _redacted_command(command), "hard_timeout_s": 300,
              "packages": {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()},
              "credentials_path_archived": False}
    old.save(output / "config.json", config)
    summary = _summary(plan)
    old.save(output / "summary.json", summary)
    started = time.monotonic()
    execution = {"started_at": utc(), "command": _redacted_command(command), "hard_timeout_s": 300,
                 "status": "started", "attempts": 1}
    try:
        with (output / "console.private.log").open("xb") as console:
            process = subprocess.run(command, stdout=console, stderr=subprocess.STDOUT, timeout=300)
        execution.update(returncode=process.returncode, timed_out=False)
        child = json.loads((output / "case/summary.json").read_text())
        require(process.returncode == 0 and child.get("id") == CASE_ID and child.get("protocol") == PROTOCOL
                and child.get("status") in {"scored", "stopped"}, "worker_failure")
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
            sub.add_argument("--controlled-first-delegation", action="store_true")
        else:
            sub.add_argument("--plan", required=True)
            sub.add_argument("--plan-sha256", required=True)
            sub.add_argument("--ledger")
            sub.add_argument("--credentials")
    args = parser.parse_args(argv)
    if args.command == "prepare":
        result = prepare(args.upstream, args.output, mode=args.mode, service_manifest=args.service_manifest,
                         controlled_first_delegation=args.controlled_first_delegation, seed=args.seed)
    else:
        method = run if args.command == "run" else case_run
        result = method(args.upstream, args.plan, args.plan_sha256, args.output,
                        service_manifest=args.service_manifest, ledger=args.ledger, credentials=args.credentials)
    print(json.dumps(result, ensure_ascii=False))
    return 0 if args.command in {"prepare", "_case"} or result.get("status") == "scored" else 2


if __name__ == "__main__":
    raise SystemExit(main())
