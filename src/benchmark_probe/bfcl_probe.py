"""Pinned BFCL loop/checker with a CUSTOM local Qwen3.5 bridge, not official CLI.

Only multi_turn_base is supported. Prepare freezes selection before inference;
run uses one new subprocess per case and never resumes/retries a started case.
No reference answer or initial_config is passed to the model client.
"""
from __future__ import annotations

import argparse
import ast
from copy import deepcopy
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time

COMMIT = "6ea57973c7a6097fd7c5915698c54c17c5b1b6c8"
CATEGORY = "multi_turn_base"
SELECTION_SALT = "fyp-bfcl-probe-v1:"
EXPECTED_IDS = [f"multi_turn_base_{i}" for i in (44, 197, 106, 109, 83, 72, 10, 78, 149, 8, 57, 153)]
PROTOCOL = "bfcl-custom-local-bridge-v1"
SAMPLING = {"enable_thinking": False, "temperature": 0.7, "top_p": 0.8,
            "top_k": 20, "seed": 0, "max_output_tokens": 4096,
            "presence_penalty": 1.5, "min_p": 0.0, "repetition_penalty": 1.0}
LIMITS = {"max_calls": 32, "case_timeout_s": 300, "request_timeout_s": 120,
          "input_cap": 20480, "max_model_len": 24576, "concurrency": 1}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value, *, sort_keys=True):
    return json.dumps(value, ensure_ascii=False, sort_keys=sort_keys,
                      separators=(",", ":"), allow_nan=False).encode()


def save(path, value, *, sort_keys=True):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "wb") as stream:
        os.chmod(temporary, 0o600)
        stream.write(canonical(value, sort_keys=sort_keys) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def root_path(upstream):
    return Path(upstream).resolve() / "berkeley-function-call-leaderboard"


def verify_upstream(upstream):
    upstream = Path(upstream).resolve()
    head = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    if head != COMMIT:
        raise ValueError("BFCL checkout commit mismatch")
    subprocess.run(["git", "-C", str(upstream), "diff", "--exit-code", "HEAD", "--",
                    "berkeley-function-call-leaderboard"], check=True, capture_output=True)
    return root_path(upstream)


def source_hashes(upstream):
    base = root_path(upstream)
    result = {str(p.relative_to(base)): digest(p.read_bytes())
              for p in sorted((base / "bfcl_eval").rglob("*.py"))}
    data = base / "bfcl_eval/data"
    for p in [data / f"BFCL_v4_{CATEGORY}.json",
              data / "possible_answer" / f"BFCL_v4_{CATEGORY}.json",
              *sorted((data / "multi_turn_func_doc").glob("*.json"))]:
        result[str(p.relative_to(base))] = digest(p.read_bytes())
    result["custom/bfcl_probe.py"] = digest(Path(__file__).read_bytes())
    result["custom/local_client.py"] = digest((Path(__file__).parents[1] / "fyp_pilot/local_client.py").read_bytes())
    return result


def select_ids(entries):
    ordered = sorted(entries, key=lambda r: digest((SELECTION_SALT + r["id"]).encode()))
    selected, groups = [], set()
    for entry in ordered:
        group = tuple(sorted(entry["involved_classes"]))
        if group not in groups:
            groups.add(group)
            selected.append(entry["id"])
        if len(selected) == 12:
            return selected
    return (selected + [r["id"] for r in ordered if r["id"] not in selected])[:12]


def prepare(upstream, output):
    base = verify_upstream(upstream)
    entries = rows(base / f"bfcl_eval/data/BFCL_v4_{CATEGORY}.json")
    ids = select_ids(entries)
    if ids != EXPECTED_IDS:
        raise ValueError("Predeclared selection changed")
    plan = {"protocol": PROTOCOL, "upstream_commit": COMMIT, "category": CATEGORY,
            "ids": ids, "selection": "sha256(salt+id), first distinct involved_classes combinations",
            "selection_salt": SELECTION_SALT, "population_size": len(entries),
            "model": "Qwen/Qwen3.5-4B", "model_revision": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
            "base_url": "http://127.0.0.1:8000", "sampling": SAMPLING, "limits": LIMITS,
            "upstream_files": source_hashes(upstream), "official_cli_reproduction": False,
            "full_bfcl_score": False, "model_card_score_reproduction": False}
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    save(output, plan)
    return {"plan": str(output), "sha256": digest(output.read_bytes()), "ids": ids}


def validate_plan(plan, upstream):
    verify_upstream(upstream)
    if (plan.get("protocol") != PROTOCOL or plan.get("upstream_commit") != COMMIT
            or plan.get("ids") != EXPECTED_IDS or plan.get("sampling") != SAMPLING
            or plan.get("limits") != LIMITS or plan.get("category") != CATEGORY
            or plan.get("base_url") != "http://127.0.0.1:8000"
            or plan.get("model") != "Qwen/Qwen3.5-4B"
            or plan.get("upstream_files") != source_hashes(upstream)):
        raise ValueError("Frozen plan/source mismatch")


def load_official(upstream, scratch):
    os.environ["BFCL_PROJECT_ROOT"] = str(Path(scratch).resolve())
    sys.path.insert(0, str(root_path(upstream)))
    from bfcl_eval.model_handler.api_inference.openai_completion import OpenAICompletionsHandler
    from bfcl_eval.model_handler.base_handler import BaseHandler
    from bfcl_eval.constants.enums import ModelStyle
    from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import multi_turn_checker
    from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_utils import is_empty_execute_response
    # Compile the pinned official per-entry evaluation function UNCHANGED. Importing
    # its enclosing module eagerly imports every provider/model in the registry.
    # No answers are evaluated/loaded here. Both function source and checker are hashed.
    path = root_path(upstream) / "bfcl_eval/eval_checker/eval_runner.py"
    tree = ast.parse(path.read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                    and n.name == "_evaluate_single_multi_turn_entry")
    scope = {"BaseHandler": BaseHandler, "multi_turn_checker": multi_turn_checker,
             "is_empty_execute_response": is_empty_execute_response}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), scope)
    return OpenAICompletionsHandler, BaseHandler, ModelStyle, scope[function.name]


class ProbeStop(RuntimeError):
    pass


def make_handler(upstream, scratch, client, record, max_calls=32, clock=time.monotonic):
    official, base, style, scorer = load_official(upstream, scratch)

    class LocalBridge(official):
        def __init__(self):
            # Do not construct an SDK client or read any API credentials.
            base.__init__(self, "Qwen/Qwen3.5-4B", 0.7, "FYP-custom-Qwen35-4B-FC", True)
            self.model_style = style.OPENAI_COMPLETIONS
            self.calls = 0

        def _query_FC(self, data):
            if self.calls >= max_calls:
                raise ProbeStop("model_call_limit")
            request = {"messages": deepcopy(data["message"]), "tools": deepcopy(data["tools"]),
                       "max_output_tokens": 4096, "seed": 0}
            data["inference_input_log"] = deepcopy(request)
            self.allowed_names = {t["function"]["name"] for t in data["tools"]}
            self.calls += 1
            start = clock()
            response = client.generate(request)
            record("normalized_local_response", response)
            return response, clock() - start

        def _parse_query_response_FC(self, response):
            message, usage = response["message"], response["usage"]
            calls = message.get("tool_calls") or []
            for call in calls:
                if (not isinstance(call, dict) or call.get("type") != "function"
                        or not isinstance(call.get("id"), str) or not call["id"].strip()
                        or not isinstance(call.get("function"), dict)):
                    raise ProbeStop("model_contract_error")
                function = call["function"]
                if (not isinstance(function.get("name"), str)
                        or not isinstance(function.get("arguments"), str)):
                    raise ProbeStop("model_contract_error")
                try:
                    arguments = json.loads(function["arguments"])
                except (ValueError, TypeError):
                    raise ProbeStop("model_contract_error") from None
                # Official executor uses eval on decoder output; admit only exposed
                # function identifiers and keyword identifiers, with repr-encoded JSON.
                if (function["name"] not in self.allowed_names
                        or not function["name"].isidentifier()
                        or not isinstance(arguments, dict)
                        or any(not k.isidentifier() for k in arguments)):
                    raise ProbeStop("model_contract_error")
            return {"model_responses": [{c["function"]["name"]: c["function"]["arguments"]}
                                        for c in calls] if calls else message.get("content"),
                    "model_responses_message_for_chat_history": deepcopy(message),
                    "tool_call_ids": [c["id"] for c in calls],
                    "input_token": usage["prompt_tokens"], "output_token": usage["completion_tokens"]}

    return LocalBridge(), scorer


def case_run(upstream, plan, case_id, output):
    validate_plan(plan, upstream)
    if case_id not in plan["ids"]:
        raise ValueError("Unplanned case")
    output = Path(output)
    output.mkdir(mode=0o700)
    def record(kind, value):
        with open(output / "wire.private.jsonl", "ab") as stream:
            os.chmod(stream.name, 0o600)
            stream.write(canonical({"kind": kind, "payload": value}) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
    sys.path.insert(0, str(Path(__file__).parents[1]))
    from fyp_pilot.local_client import LocalClient
    client = LocalClient(plan["model"], "N", base_url=plan["base_url"], timeout_s=120,
                         input_cap=20480, max_model_len=24576, record=record)
    started = time.monotonic()
    handler, scorer = make_handler(upstream, output / "official-scratch", client, record)
    from bfcl_eval.utils import load_dataset_entry, load_ground_truth_entry, make_json_serializable
    entry = next(e for e in load_dataset_entry(CATEGORY) if e["id"] == case_id)
    summary = {"id": case_id, "status": "started", "official_valid": None,
               "model_calls_attempted": 0, "protocol": PROTOCOL}
    save(output / "summary.json", summary)
    try:
        result, metadata = handler.inference(deepcopy(entry), include_input_log=True, exclude_state_log=False)
        # Official state logs can contain sets and domain objects. Use the same
        # serializer as BaseHandler.write; do not change the live tool state.
        # Official state dictionaries may mix integer and string keys, so use
        # the official writer's unsorted JSON for these private artifacts only.
        save(output / "inference.private.json", make_json_serializable({"id": case_id, "result": result, **metadata}), sort_keys=False)
        # Load references only after generation, outside all model-visible requests.
        truth = next(e for e in load_ground_truth_entry(CATEGORY) if e["id"] == case_id)
        score = scorer(handler, case_id, result, truth["ground_truth"], deepcopy(entry),
                       handler.model_name_underline_replaced, CATEGORY)
        save(output / "score.private.json", make_json_serializable(score), sort_keys=False)
        summary.update(status="scored", official_valid=score["valid"])
    except Exception as exc:
        code = getattr(exc, "code", str(exc) if isinstance(exc, ProbeStop) else type(exc).__name__)
        summary.update(status="stopped", termination_reason=code)
        save(output / "error.private.json", {"type": type(exc).__name__, "message": str(exc)})
    finally:
        summary.update(model_calls_attempted=handler.calls, elapsed_seconds=time.monotonic() - started)
        save(output / "summary.json", summary)
    return summary


def run(upstream, plan_path, expected_hash, output):
    plan_path, output = Path(plan_path).resolve(), Path(output).resolve()
    if digest(plan_path.read_bytes()) != expected_hash:
        raise ValueError("Plan SHA256 mismatch")
    plan = json.loads(plan_path.read_text())
    validate_plan(plan, upstream)
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    save(output / "config.json", {"plan": plan, "plan_sha256": expected_hash,
                                   "command": sys.argv, "python": sys.version,
                                   "packages": {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()}})
    report = {"protocol": PROTOCOL, "planned": 12, "rows": [{"id": i, "status": "unstarted"} for i in plan["ids"]],
              "official_cli_reproduction": False, "full_bfcl_score": False}
    save(output / "summary.json", report)
    non_infra_stops = {"model_call_limit", "case_timeout", "input_tokens", "combined_tokens",
                       "output_limit_reached", "model_contract_error", "empty_output"}
    for index, case_id in enumerate(plan["ids"]):
        case_dir = output / case_id
        command = [sys.executable, str(Path(__file__).resolve()), "_case", "--upstream", str(Path(upstream).resolve()),
                   "--plan", str(plan_path), "--case-id", case_id, "--output", str(case_dir)]
        report["rows"][index]["status"] = "started"
        save(output / "summary.json", report)
        with open(output / f"{case_id}.console.log", "xb") as console:
            try:
                child = subprocess.run(command, stdout=console, stderr=subprocess.STDOUT, timeout=300)
                outcome_path = case_dir / "summary.json"
                outcome = json.loads(outcome_path.read_text()) if outcome_path.exists() else {}
                if child.returncode or outcome.get("status") not in {"scored", "stopped"}:
                    outcome = {"id": case_id, "status": "stopped", "termination_reason": "worker_failure", "official_valid": None}
            except subprocess.TimeoutExpired:
                outcome = {"id": case_id, "status": "stopped", "termination_reason": "case_timeout", "official_valid": None}
        report["rows"][index] = outcome
        save(output / "summary.json", report)
        if outcome["status"] == "stopped" and outcome["termination_reason"] not in non_infra_stops:
            report["halted_for_infrastructure"] = True
            break
    report.update(scored=sum(r["status"] == "scored" for r in report["rows"]),
                  successes=sum(r.get("official_valid") is True for r in report["rows"]),
                  run_status="infrastructure_stopped" if report.get("halted_for_infrastructure") else "finished")
    report["success_over_planned"] = report["successes"] / report["planned"]
    report["denominator_note"] = "All 12 planned slots retained; unscored stops are not official checker failures."
    save(output / "summary.json", report)
    save(output / "artifact-index.json", {str(p.relative_to(output)): digest(p.read_bytes())
                                          for p in sorted(output.rglob("*")) if p.is_file()})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for name in ("prepare", "run", "_case"):
        command = sub.add_parser(name)
        command.add_argument("--upstream", required=True)
        command.add_argument("--output", required=True)
        if name != "prepare":
            command.add_argument("--plan", required=True)
        if name == "run":
            command.add_argument("--plan-sha256", required=True)
        if name == "_case":
            command.add_argument("--case-id", required=True)
    args = parser.parse_args()
    if args.mode == "prepare":
        result = prepare(args.upstream, args.output)
    elif args.mode == "run":
        result = run(args.upstream, args.plan, args.plan_sha256, args.output)
    else:
        result = case_run(args.upstream, json.loads(Path(args.plan).read_text()), args.case_id, args.output)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
