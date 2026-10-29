"""Fresh bounded BFCL episodes for the context/parameter v2 experiment only."""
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
from benchmark_probe import bfcl_stepwise as stepwise
from benchmark_probe.context_evidence import ContextEvidence
from benchmark_probe.on_demand import require

old = prior.old
PROTOCOL = "bfcl-context-parameter-case-v1"
CONDITIONS = ("N0", "N0Z", "RS0", "RSZ", "RJ0", "RJZ", "PLANZ", "PC", "P1", "P2", "P2S", "P3", "L1", "L2", "L3", "L4")
CASES = (88, 110, 144, 186, 155, 145, 5, 97, 2, 3, 66, 76, 79, 93, 32, 67)
JEV = frozenset(CONDITIONS) - {"N0", "N0Z", "RS0", "RSZ", "PLANZ"}
LIMITS = deepcopy(stepwise.LIMITS)


def service_binding(path):
    raw = Path(path).read_bytes()
    service = json.loads(raw)
    if service.get("base_url") not in {f"http://127.0.0.1:{port}{suffix}" for port in (8000, 8001)
                                       for suffix in ("", "/v1")}:
        raise ValueError("context_service_origin_not_allowed")
    # Reuse strict model/shape/weight validation without changing the old entry.
    validated = deepcopy(service)
    validated["base_url"] = "http://127.0.0.1:8000/v1"
    prior.validate_service(validated)
    return {"file_sha256": old.digest(raw), "manifest": service}


def source_hashes(upstream):
    source = Path(__file__).resolve().parents[1]
    custom = [*sorted((source / "benchmark_probe").glob("*.py")),
              *sorted((source / "fyp_pilot").glob("*.py")), source / "run_pilot.py"]
    return {**old.source_hashes(upstream), **{
        "custom/" + str(path.relative_to(source)): old.digest(path.read_bytes()) for path in custom}}


def make_plan(upstream, service_manifest, *, case_id, condition_id, seed=0, stage="pilot"):
    old.verify_upstream(upstream)
    require(condition_id in CONDITIONS and case_id in {f"multi_turn_base_{i}" for i in CASES},
                  "outside_context_v2_population")
    require(type(seed) is int and seed in (0, 1, 2), "context_seed_outside_plan")
    require(stage in {"smoke", "pilot"}, "context_invalid_budget_stage")
    binding = service_binding(service_manifest)
    return {"protocol": PROTOCOL, "experiment_id": "exp-20261023-context-parameter-pilot",
        "condition_id": condition_id, "ids": [case_id], "planned": 1,
        "upstream_commit": old.COMMIT, "model": prior.MODEL, "model_revision": prior.MODEL_REVISION,
        "sampling": {**old.SAMPLING, "seed": seed}, "limits": deepcopy(LIMITS),
        "service_binding": binding, "source_hashes": source_hashes(upstream),
        "base_url": binding["manifest"]["base_url"].removesuffix("/v1"),
        "budget_stage": stage, "references_decoded_for_scoring": "after_generation_only",
        "reference_file_hashed_before_generation": True, "reference_content_sent_to_model": False,
        "retries": 0, "native_budget_differs_from_historical": True,
        "shared_ledger_owned_by_broker": condition_id in JEV}


def read_plan(upstream, path, expected_hash, service_manifest):
    raw = Path(path).read_bytes()
    require(old.digest(raw) == expected_hash, "context_plan_sha256_mismatch")
    plan = json.loads(raw)
    expected = make_plan(upstream, service_manifest, case_id=plan["ids"][0],
                         condition_id=plan["condition_id"], seed=plan["sampling"]["seed"],
                         stage=plan["budget_stage"])
    require(plan == expected, "context_plan_source_service_changed")
    return plan


def make_processor(plan, local_generate, count_tokens, record, *, route=None, context=None, remaining=600):
    from benchmark_probe.context_native import NativeContextProcessor
    from benchmark_probe.stepwise import StepwiseProcessor
    from benchmark_probe.planning_processor import PlanningProcessor
    from benchmark_probe.lookup_processor import LookupProcessor
    from benchmark_probe.context_processor import ContextParameterProcessor
    common = dict(case_id=plan["ids"][0], record=record, count_tokens=count_tokens,
        max_outer_requests=32, max_local_calls=128, max_judge_calls=64, max_total_calls=128,
        max_output_tokens=4096, seed=plan["sampling"]["seed"], max_input_tokens=126976,
        max_model_len=131072, deadline_seconds=max(0.001, remaining))
    cid = plan["condition_id"]
    if cid in {"N0", "N0Z"}:
        return NativeContextProcessor(local_generate, condition_id=cid, **common)
    if cid in {"RS0", "RSZ", "RJ0", "RJZ"}:
        return StepwiseProcessor(local_generate, mode="rf_self" if cid.startswith("RS") else "rf_jev",
            zero_argument_policy="bfcl-empty-v1" if cid.endswith("Z") else "model-fill",
            jev_decide=route, **common)
    if cid == "PLANZ":
        return PlanningProcessor(local_generate, **common)
    if cid in {"PC", "P1", "P2", "P2S", "P3"}:
        return ContextParameterProcessor(local_generate, condition_id=cid,
            jev_decide=route, context_decide=context, **common)
    return LookupProcessor(local_generate, mode=cid, jev_decide=route, lookup_decide=context, **common)


def case_run(upstream, plan, output, *, broker_url=None, broker_token=None, broker_recovery=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    started = time.monotonic()
    cid = plan["condition_id"]
    summary = {"protocol": PROTOCOL, "experiment_id": plan["experiment_id"], "id": plan["ids"][0],
        "condition_id": cid, "status": "started", "official_valid": None, "official_scored": False,
        "started_at": prior.utc(), "planned": 1, "retries": 0}
    evidence = ContextEvidence(cid)
    old.save(output / "summary.json", summary)
    old.save(output / "config.json", {"plan": plan, "python": sys.version,
        "packages": {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()},
        "broker_used": cid in JEV, "api_credentials_opened_by_worker": False})
    def record(kind, payload):
        evidence.observe(kind, payload)
        with (output / "wire.private.jsonl").open("ab") as stream:
            os.chmod(stream.name, 0o600)
            stream.write(old.canonical({"kind": kind, "payload": payload}) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
    processor = handler = None
    try:
        from fyp_pilot.local_client import LocalClient
        client = LocalClient(prior.MODEL, profile="N", base_url=plan["base_url"], record=record,
                             input_cap=126976, max_model_len=131072, timeout_s=120)
        def remaining():
            value = 600 - (time.monotonic() - started)
            if value <= 0:
                raise old.ProbeStop("case_timeout")
            client.timeout_s = min(120, value)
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
        route = context = None
        if cid in JEV:
            require(broker_url is not None and broker_token is not None, "context_broker_required")
            from benchmark_probe.broker_client import make_broker_callback
            identity = output.parent.name + ":" + cid + ":" + plan["ids"][0]
            deadline = time.time() + remaining()
            route = make_broker_callback(broker_url, broker_token, identity, "route", deadline,
                                         stage=plan["budget_stage"], recover_lost_reply=broker_recovery)
            context = make_broker_callback(broker_url, broker_token, identity, "context", deadline,
                                           stage=plan["budget_stage"], recover_lost_reply=broker_recovery)
        processor = make_processor(plan, generate, count_tokens, record, route=route,
                                   context=context, remaining=remaining())
        handler, scorer = stepwise.make_handler(upstream, output / "official-scratch", processor, record, plan)
        load_entries, load_truth, serializable = prior.load_official_utils()
        entry = next(e for e in load_entries(old.CATEGORY) if e["id"] == plan["ids"][0])
        result, metadata = handler.inference(deepcopy(entry), include_input_log=True, exclude_state_log=False)
        old.save(output / "inference.private.json", serializable({"id": entry["id"], "result": result, **metadata}), sort_keys=False)
        evidence.official_metadata(metadata)
        record("bfcl_generation_completed", {"id": entry["id"], "outer_requests": handler.calls})
        truth = next(e for e in load_truth(old.CATEGORY) if e["id"] == entry["id"])
        score = scorer(handler, entry["id"], result, truth["ground_truth"], deepcopy(entry),
                       handler.model_name_underline_replaced, old.CATEGORY)
        require(isinstance(score, dict) and type(score.get("valid")) is bool, "official_score_not_boolean")
        old.save(output / "score.private.json", serializable(score), sort_keys=False)
        summary.update(status="scored", official_scored=True, official_valid=score["valid"])
    except Exception as exc:
        code = getattr(exc, "code", str(exc) if isinstance(exc, old.ProbeStop) else type(exc).__name__)
        summary.update(status="stopped", termination_reason=code)
        from benchmark_probe.wait_all_recovery import fault_metadata
        summary['fault'] = fault_metadata(exc)
        old.save(output / "error.private.json", {"type": type(exc).__name__, "code": code})
    finally:
        stats = processor.summary() if processor else None
        outer = handler.calls if handler else 0
        summary.update(processor=stats, outer_requests=outer, elapsed_seconds=time.monotonic() - started,
            ended_at=prior.utc(), **evidence.finalize(scored=summary["official_scored"], outer_requests=outer, stats=stats))
        old.save(output / "summary.json", summary)
        prior.index_artifacts(output)
    return summary


def execute(args):
    require(args.condition_id not in JEV or (args.broker_url is not None and args.broker_token is not None),
            "context_broker_required")
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    plan = make_plan(args.upstream, args.service_manifest, case_id=args.case_id,
                     condition_id=args.condition_id, seed=args.seed, stage=args.stage)
    path = output / "run-plan.json"
    old.save(path, plan)
    command = [sys.executable, str(Path(__file__).resolve()), "_case", "--upstream", str(Path(args.upstream).resolve()),
        "--service-manifest", str(Path(args.service_manifest).resolve()), "--plan", str(path),
        "--plan-sha256", old.digest(path.read_bytes()), "--output", str(output / "case")]
    if plan["condition_id"] in JEV:
        command += ["--broker-url", args.broker_url, "--broker-token", args.broker_token]
    old.save(output / "execution.json", {"command": prior._redacted_command(command),
        "hard_timeout_s": 600, "started_at": prior.utc(), "attempts": 1})
    started = time.monotonic()
    try:
        with (output / "console.private.log").open("xb") as log:
            done = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=600)
        result = json.loads((output / "case/summary.json").read_text())
        result["worker_returncode"] = done.returncode
    except subprocess.TimeoutExpired:
        result = {"status": "stopped", "termination_reason": "case_timeout", "official_scored": False,
                  "official_valid": None, "id": args.case_id, "condition_id": args.condition_id}
    result.update(parent_elapsed_seconds=time.monotonic() - started, ended_at=prior.utc())
    old.save(output / "summary.json", result)
    prior.index_artifacts(output)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("execute", "_case"):
        child = sub.add_parser(name)
        for flag in ("upstream", "service-manifest", "output"):
            child.add_argument("--" + flag, required=True)
        child.add_argument("--broker-url")
        child.add_argument("--broker-token")
        if name == "execute":
            child.add_argument("--case-id", required=True)
            child.add_argument("--condition-id", required=True, choices=CONDITIONS)
            child.add_argument("--seed", type=int, default=0)
            child.add_argument("--stage", choices=("smoke", "pilot"), default="pilot")
        else:
            child.add_argument("--plan", required=True)
            child.add_argument("--plan-sha256", required=True)
    args = parser.parse_args(argv)
    if args.command == "execute":
        result = execute(args)
    else:
        plan = read_plan(args.upstream, args.plan, args.plan_sha256, args.service_manifest)
        result = case_run(args.upstream, plan, args.output, broker_url=args.broker_url, broker_token=args.broker_token)
    print(json.dumps({k: result.get(k) for k in ("id", "condition_id", "status", "official_valid", "technical_gate_passed", "termination_reason", "elapsed_seconds")}))


if __name__ == "__main__":
    main()
