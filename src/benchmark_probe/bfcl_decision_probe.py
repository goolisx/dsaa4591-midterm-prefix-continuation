"""Frozen, static BFCL candidate/self/Jev diagnostic; no environment execution.

build reads only indexed public HTTP requests from the already observed 12-case
run. local generates candidates once and self-selects once. jev selects from the
same immutable candidates once, with a $1 scope and the existing $4.50 ledger.
No reference answers, scores, initial_config, retry, repair, or implicit resume.
"""
from __future__ import annotations

import argparse
import contextlib
from copy import deepcopy
from datetime import datetime, timezone
from decimal import Decimal
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time

from fyp_pilot.protocol import (RESERVED_CHOICES, build_public_state, canonical_json,
                                parse_decision_request, select_choice, validate_execution)
from fyp_pilot.runner import DECISION_TOOL, JUDGE_INSTRUCTION
from fyp_pilot.transport import CostLimitExceeded

DESIGN = "bfcl-static-same-state-choice-v1"
SOURCE_INDEX_SHA256 = "7f49c858455cb608f84edc49c306284f1113fcd9ba7691317b0f2979ea074a07"
CASE_IDS = tuple("multi_turn_base_" + str(x) for x in
                 (44, 197, 106, 109, 83, 72, 10, 78, 149, 8, 57, 153))
MODEL = "Qwen/Qwen3.5-4B"
SCOPE_LIMIT = Decimal("1.00")
POLICY = "Follow the exact visible BFCL conversation and public tool schemas. Do not assume hidden facts."
CANDIDATE_INSTRUCTION = (
    "Propose 2 to 5 distinct plausible next single actions for this frozen public state. "
    "Return exactly one decision_request tool call. Do not execute actions or choose a winner. "
    "Use the given state_id and public evidence IDs. Each tool candidate must have complete, "
    "schema-valid arguments in bound_arguments, not placeholders or an action sequence. "
    "For a message candidate, intent must be the exact complete next user-facing message "
    "to send, not a description of a message. Candidate IDs must be unique. "
    "Use no reference solution and do not infer facts absent from this state."
)


class ProbeError(ValueError):
    def __init__(self, code):
        super().__init__(code)
        self.code = code


def require(condition, code):
    if not condition:
        raise ProbeError(code)


def sha(value):
    return hashlib.sha256(value).hexdigest()


def digest(value):
    return sha(canonical_json(value).encode())


def read(path):
    return json.loads(Path(path).read_text())


def utc():
    return datetime.now(timezone.utc).isoformat()


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".")
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write((canonical_json(value) + "\n").encode())
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def new_output(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False, mode=0o700)
    return path


def index_output(output):
    atomic(output / "artifact-index.json", {"files": {
        str(p.relative_to(output)): sha(p.read_bytes()) for p in sorted(output.rglob("*"))
        if p.is_file() and p.name != "artifact-index.json"}, "contains_private_data": True})


def verify_index(output, expected_hash):
    path = Path(output) / "artifact-index.json"
    require(sha(path.read_bytes()) == expected_hash, "index_hash_mismatch")
    value = read(path)
    files = value.get("files", value)
    require(isinstance(files, dict), "invalid_index")
    for name, expected in files.items():
        p = Path(output) / name
        require(p.resolve().is_relative_to(Path(output).resolve()) and p.is_file(), "index_path_invalid")
        require(sha(p.read_bytes()) == expected, "indexed_file_changed")
    return files


def source_snapshot():
    src = Path(__file__).resolve().parents[1]
    files = [Path(__file__).resolve(), src / "run_pilot.py", *sorted((src / "fyp_pilot").glob("*.py"))]
    return {str(p.relative_to(src)): sha(p.read_bytes()) for p in files}


def claim(directory, stage, binding):
    """An irreversible first-attempt marker; changing output dirs cannot resume it."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    p = directory / (DESIGN + "-" + stage + "-" + binding + ".claim.json")
    try:
        fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        raise ProbeError("first_attempt_already_claimed") from None
    with os.fdopen(fd, "w") as stream:
        stream.write(canonical_json({"design": DESIGN, "stage": stage, "binding": binding,
                                     "created_at": utc(), "resume_allowed": False}))
        stream.flush()
        os.fsync(stream.fileno())


def public_state(case_id, request_index, request):
    require(isinstance(request.get("messages"), list) and isinstance(request.get("tools"), list), "invalid_public_request")
    history, systems = [], []
    allowed = {"role", "content", "tool_calls", "tool_call_id", "name"}
    for i, message in enumerate(request["messages"]):
        require(isinstance(message, dict) and set(message) <= allowed, "unexpected_public_message_fields")
        if message.get("role") == "system":
            require(set(message) == {"role", "content"} and isinstance(message["content"], str), "invalid_system_message")
            systems.append(message["content"])
        else:
            history.append({"id": f"m{i:04d}", **deepcopy(message)})
    # Actual BFCL source requests contain no system messages; fail rather than
    # flatten/reorder them silently if the source format changes.
    require(not systems, "source_system_message_requires_new_design")
    tools, annotations = [], {}
    for original in request["tools"]:
        tool = deepcopy(original)
        require(set(tool) == {"type", "function"} and tool["type"] == "function", "invalid_source_tool")
        function = tool["function"]
        require(set(function) <= {"name", "description", "parameters", "response", "strict"}, "unknown_tool_fields")
        extra = {}
        if "response" in function:
            extra["response"] = function.pop("response")
        formats = {}
        def normalize(schema, path):
            if isinstance(schema, dict):
                if "format" in schema:
                    require(schema["format"] == "float" and schema.get("type") == "number", "unsupported_source_format")
                    formats[path] = schema.pop("format")
                for key, value in schema.items():
                    if key == "properties" and isinstance(value, dict):
                        for name, child in value.items():
                            normalize(child, path + "/properties/" + name)
                    elif key in {"items", "anyOf", "oneOf", "allOf", "$defs", "definitions"}:
                        normalize(value, path + "/" + key)
            elif isinstance(schema, list):
                for i, child in enumerate(schema):
                    normalize(child, path + "/" + str(i))
        normalize(function["parameters"], "parameters")
        if formats:
            extra["parameter_format_annotations"] = formats
        if extra:
            annotations[function["name"]] = extra
        tools.append(tool)
    return build_public_state(state_id=f"{case_id}:r{request_index:03d}", policy=POLICY,
        tools=tools, observation={"id": "observation", "content": {
            "note": "Frozen public conversation is in history. Original response schemas and float annotations remain public here.",
            "tool_schema_annotations": annotations}}, history=history)


def extract_cases(source, *, expected_index=SOURCE_INDEX_SHA256, case_ids=CASE_IDS):
    """Do not open score, inference, task data, or initial environment files."""
    source = Path(source)
    index = source / "artifact-index.json"
    require(sha(index.read_bytes()) == expected_index, "source_index_hash_mismatch")
    files, cases = read(index), []
    for ordinal, case_id in enumerate(case_ids):
        relative = case_id + "/wire.private.jsonl"
        path = source / relative
        require(relative in files and sha(path.read_bytes()) == files[relative], "source_wire_hash_mismatch")
        requests = []
        for line_no, line in enumerate(path.read_text().splitlines(), 1):
            event = json.loads(line)
            if event.get("kind") != "local_http_request":
                continue
            value = event["payload"]
            if value.get("endpoint") != "/v1/chat/completions":
                continue
            payload = value["payload"]
            require(digest(payload) == value["request_sha256"], "source_request_hash_mismatch")
            requests.append((line_no, payload))
        require(len(requests) >= 3, "insufficient_distinct_source_positions")
        positions = {"first": 0, "middle": (len(requests) - 1) // 2, "last": len(requests) - 1}
        labels = (("first", "middle"), ("middle", "last"), ("first", "last"))[ordinal % 3]
        for label in labels:
            request_index = positions[label]
            line_no, original = requests[request_index]
            state = public_state(case_id, request_index, original)
            cases.append({"state_key": state.state_id, "case_id": case_id,
                "request_index": request_index, "position": label,
                "source_chat_request_count": len(requests), "source_wire_line_1based": line_no,
                "source_wire_sha256": files[relative], "source_request_sha256": digest(original),
                "source_request": original, "public_state": state.as_dict(),
                "public_state_hash": digest(state.as_dict())})
    return cases


def build(source, output):
    cases = extract_cases(source)
    require(len(cases) == 24, "expected_24_states")
    output = new_output(output)
    dataset = {"design": DESIGN, "source_index_sha256": SOURCE_INDEX_SHA256,
               "selection": "case ordinal modulo 3: first/middle, middle/last, first/last; middle=floor((n-1)/2)",
               "cases": cases}
    atomic(output / "dataset.private.json", dataset)
    atomic(output / "manifest.json", {"design": DESIGN, "created_at": utc(),
        "dataset_sha256": sha((output / "dataset.private.json").read_bytes()),
        "source_index_sha256": SOURCE_INDEX_SHA256, "count": 24,
        "source_files": source_snapshot(), "used_outcomes_or_references_for_selection": False,
        "public_schema_adaptation": "response schema and number/format=float annotations moved without loss to public observation; original wire request retained",
        "positions": {key: sum(c["position"] == key for c in cases) for key in ("first", "middle", "last")}})
    index_output(output)
    return dataset


def load_dataset(path, expected_hash):
    path = Path(path)
    require(sha(path.read_bytes()) == expected_hash, "dataset_hash_mismatch")
    value = read(path)
    require(value["design"] == DESIGN and value["source_index_sha256"] == SOURCE_INDEX_SHA256
            and len(value["cases"]) == 24, "dataset_contract_mismatch")
    require(len({c["state_key"] for c in value["cases"]}) == 24, "duplicate_state")
    for case in value["cases"]:
        state = public_state(case["case_id"], case["request_index"], case["source_request"])
        require(state.as_dict() == case["public_state"] and digest(state.as_dict()) == case["public_state_hash"]
                and digest(case["source_request"]) == case["source_request_sha256"], "public_state_changed")
    return value


def candidate_request(case, ordinal):
    return {"role": "candidate_generator", "messages": [
        {"role": "system", "content": CANDIDATE_INSTRUCTION},
        {"role": "user", "content": canonical_json(case["public_state"])}],
        "tools": [DECISION_TOOL], "seed": 10000 + ordinal, "max_output_tokens": 4096}


def freeze_candidates(case, response, ordinal):
    message = response["message"]
    calls = message.get("tool_calls") or []
    require(len(calls) == 1 and calls[0].get("function", {}).get("name") == "decision_request", "expected_candidate_tool_call")
    raw = calls[0]["function"]["arguments"]
    require(isinstance(raw, str), "candidate_arguments_not_string")
    state = build_public_state(**case["public_state"])
    decision = parse_decision_request(json.loads(raw), state)
    actions = {}
    for candidate in decision.candidates:
        action = ({"kind": "tool", "tool_name": candidate.tool_name, "arguments": candidate.bound_arguments}
                  if candidate.kind == "tool" else {"kind": "message", "content": candidate.intent})
        actions[candidate.id] = validate_execution(candidate, action, state)
    require(len({digest(a) for a in actions.values()}) == len(actions), "duplicate_candidate_action")
    request = {"messages": [{"role": "system", "content": JUDGE_INSTRUCTION},
                {"role": "user", "content": decision.payload_json}], "tools": [],
               "decision_payload": json.loads(decision.payload_json), "payload_hash": decision.payload_hash,
               "seed": 20000 + ordinal, "max_output_tokens": 4096}
    return {**case, "decision_payload": json.loads(decision.payload_json), "payload_hash": decision.payload_hash,
            "judge_request": request, "candidate_actions": actions, "candidate_coverage": "unknown"}


def selected_action(frozen, choice):
    decision = parse_decision_request(frozen["decision_payload"]["decision"],
        build_public_state(**frozen["decision_payload"]["state"]))
    select_choice(decision, choice)
    return deepcopy(frozen["candidate_actions"].get(choice))


def error_metadata(exc):
    code = getattr(exc, "code", None)
    if not isinstance(code, str) or not re.fullmatch(r"[a-z0-9_:-]{1,120}", code):
        code = "protocol_failure" if isinstance(exc, (ValueError, KeyError, TypeError)) else "infrastructure_error"
    return {"code": code, "type": type(exc).__name__, **{k: getattr(exc, k) for k in
        ("reservation_id", "status_code", "timed_out", "charge_unknown", "cost_usd", "usage")
        if getattr(exc, k, None) is not None}}


def base_summary(stage, cases):
    return {"design": DESIGN, "stage": stage, "status": "running", "started_at": utc(),
        "static": True, "environment_executed": False, "candidate_coverage": "unknown",
        "correction_rate": None, "end_to_end_benefit": None, "benchmark_score": None,
        "retries": 0, "repairs": 0, "rows": [{"state_key": c["state_key"], "case_id": c["case_id"],
            "request_index": c["request_index"], "status": "unstarted"} for c in cases]}


def run_local(dataset, output, client, *, dataset_sha256, claims_dir):
    claim(claims_dir, "local", dataset_sha256)
    output = new_output(output)
    atomic(output / "dataset.private.json", dataset)
    summary = base_summary("local", dataset["cases"])
    atomic(output / "config.json", {"design": DESIGN, "dataset_sha256": dataset_sha256,
        "model": MODEL, "profile": "N", "output_cap": 4096, "input_cap": 126976,
        "max_model_len": 131072, "max_generations": 48, "request_timeout_seconds": 120,
        "source_files": source_snapshot(), "candidate_instruction_sha256": sha(CANDIDATE_INSTRUCTION.encode()),
        "judge_instruction_sha256": sha(JUDGE_INSTRUCTION.encode())})
    started = time.monotonic()
    try:
        for ordinal, (case, row) in enumerate(zip(dataset["cases"], summary["rows"])):
            stem = f"state-{ordinal:02d}"
            row.update(status="candidate_started", started_at=utc())
            atomic(output / "summary.json", summary)
            request = candidate_request(case, ordinal)
            atomic(output / (stem + "-candidate-request.private.json"), request)
            try:
                response = client.generate(request)
                atomic(output / (stem + "-candidate-response.private.json"), response)
            except Exception as exc:
                row.update(status="local_transport_stopped", error=error_metadata(exc))
                summary["status"] = "stopped"
                break
            try:
                frozen = freeze_candidates(case, response, ordinal)
            except (ValueError, KeyError, TypeError) as exc:
                row.update(status="candidate_protocol_failure", error=error_metadata(exc))
                continue
            path = output / (stem + "-frozen.private.json")
            atomic(path, frozen)
            row.update(status="self_started", frozen_file=path.name, frozen_sha256=sha(path.read_bytes()),
                       payload_hash=frozen["payload_hash"], candidate_count=len(frozen["candidate_actions"]))
            atomic(output / "summary.json", summary)
            try:
                response = client.generate(deepcopy(frozen["judge_request"]))
                atomic(output / (stem + "-self-response.private.json"), response)
            except Exception as exc:
                row.update(status="local_transport_stopped", error=error_metadata(exc))
                summary["status"] = "stopped"
                break
            try:
                message = response["message"]
                require(not message.get("tool_calls"), "self_choice_must_be_text_json")
                value = json.loads(message["content"])
                require(set(value) == {"choice_id"}, "self_choice_fields")
                action = selected_action(frozen, value["choice_id"])
                choice = {"choice_id": value["choice_id"], "selected_action": action,
                          "payload_hash": frozen["payload_hash"], "static": True}
                atomic(output / (stem + "-self-choice.private.json"), choice)
                row.update(status="self_selected", self_choice_id=value["choice_id"],
                           self_choice_file=stem + "-self-choice.private.json", reserved=action is None)
            except (ValueError, KeyError, TypeError) as exc:
                row.update(status="self_protocol_failure", error=error_metadata(exc))
            row["ended_at"] = utc()
    finally:
        if summary["status"] == "running":
            summary["status"] = "finished"
        summary.update(ended_at=utc(), elapsed_seconds=time.monotonic() - started)
        atomic(output / "summary.json", summary)
        index_output(output)
    return summary


class ScopedLedger:
    """Persistent single-run $1 exposure, layered on the original shared ledger."""
    def __init__(self, shared, path):
        self.shared, self.path = shared, Path(path)
        require(not self.path.exists(), "scope_already_exists_no_resume")
        atomic(self.path, {"limit_usd": str(SCOPE_LIMIT), "rows": []})

    @contextlib.contextmanager
    def locked(self):
        fd = os.open(str(self.path) + ".lock", os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

    def totals(self, data):
        shared = self.shared.snapshot()
        spent, held = Decimal(0), Decimal(0)
        for row in data["rows"]:
            if row["status"] == "denied":
                continue
            receipt = shared["reservations"].get(row.get("reservation_id"))
            if receipt and receipt["status"] == "settled":
                spent += Decimal(receipt["cost_usd"])
            else:
                held += Decimal(receipt["reserved_usd"] if receipt else row["reserved_usd"])
        return {**data, "spent_usd": str(spent), "held_usd": str(held),
                "available_usd": str(max(Decimal(0), SCOPE_LIMIT - spent - held)),
                "shared_available_usd": shared["available_usd"], "shared_frozen": shared["frozen"]}

    def snapshot(self):
        with self.locked():
            return self.totals(read(self.path))

    def reserve(self, cost_usd, *, endpoint, payload_sha256=None):
        amount = Decimal(cost_usd)
        require(amount.is_finite() and amount >= 0, "invalid_reservation")
        with self.locked():
            data = read(self.path)
            if amount > Decimal(self.totals(data)["available_usd"]):
                raise CostLimitExceeded("diagnostic_cost_limit_before_call")
            row = {"reserved_usd": str(amount), "status": "prepared", "reservation_id": None,
                   "payload_sha256": payload_sha256}
            data["rows"].append(row)
            atomic(self.path, self.totals(data))
            try:
                reservation = self.shared.reserve(amount, endpoint=endpoint, payload_sha256=payload_sha256)
            except CostLimitExceeded:
                row["status"] = "denied"
                atomic(self.path, self.totals(data))
                raise
            row.update(status="bound", reservation_id=reservation)
            atomic(self.path, self.totals(data))  # Must succeed before HTTP dispatch.
            return reservation

    def mark_unknown(self, reservation_id):
        try:
            return self.shared.mark_unknown(reservation_id)
        finally:
            with self.locked():
                atomic(self.path, self.totals(read(self.path)))

    def settle(self, reservation_id, cost_usd, **kwargs):
        try:
            return self.shared.settle(reservation_id, cost_usd, **kwargs)
        finally:
            with self.locked():
                atomic(self.path, self.totals(read(self.path)))


def load_frozen_run(path, expected_index):
    path = Path(path)
    files = verify_index(path, expected_index)
    summary = read(path / "summary.json")
    dataset = load_dataset(path / "dataset.private.json", read(path / "config.json")["dataset_sha256"])
    require(summary["design"] == DESIGN and summary["stage"] == "local" and len(summary["rows"]) == 24,
            "local_run_contract_mismatch")
    from fyp_pilot.openrouter_bridge import OpenRouterBridge
    frozen = []
    for case, row in zip(dataset["cases"], summary["rows"]):
        require(case["state_key"] == row["state_key"], "case_order_changed")
        if "frozen_file" not in row:
            frozen.append(None)
            continue
        require(files.get(row["frozen_file"]) == row["frozen_sha256"], "frozen_binding_changed")
        value = read(path / row["frozen_file"])
        require(all(value[k] == case[k] for k in case), "frozen_public_state_changed")
        OpenRouterBridge.jev_payload(value["judge_request"])
        decision = parse_decision_request(value["decision_payload"]["decision"],
                                         build_public_state(**value["decision_payload"]["state"]))
        require(decision.payload_hash == value["payload_hash"] == row["payload_hash"]
                and value["judge_request"]["decision_payload"] == value["decision_payload"], "decision_hash_changed")
        require(set(value["candidate_actions"]) == {c.id for c in decision.candidates}, "action_set_changed")
        for candidate in decision.candidates:
            validate_execution(candidate, value["candidate_actions"][candidate.id], decision.state)
            if candidate.kind == "message":
                require(value["candidate_actions"][candidate.id]["content"] == candidate.intent, "message_action_changed")
        frozen.append(value)
    return dataset, summary, frozen


def run_jev(dataset, local_summary, frozen_cases, output, bridge, scope):
    """output/claim/scope are created by the CLI before constructing the client."""
    output = Path(output)
    summary = base_summary("jev", dataset["cases"])
    started = time.monotonic()
    try:
        for ordinal, (case, frozen, row, local) in enumerate(zip(dataset["cases"], frozen_cases,
                                                               summary["rows"], local_summary["rows"])):
            if frozen is None:
                row.update(status="no_valid_candidates", local_status=local["status"])
                continue
            row.update(status="started", payload_hash=frozen["payload_hash"], started_at=utc(),
                       self_choice_id=local.get("self_choice_id"))
            atomic(output / "summary.json", summary)
            try:
                result = bridge.jev_decide(deepcopy(frozen["judge_request"]))
                atomic(output / f"state-{ordinal:02d}-jev-response.private.json", result)
                action = selected_action(frozen, result["choice_id"])
                atomic(output / f"state-{ordinal:02d}-jev-choice.private.json", {
                    "choice_id": result["choice_id"], "selected_action": action,
                    "payload_hash": frozen["payload_hash"], "static": True})
                row.update(status="jev_selected", jev_choice_id=result["choice_id"], reserved=action is None,
                    reservation_id=result["_transport"]["reservation_id"],
                    agrees_with_self=(result["choice_id"] == local["self_choice_id"] if local.get("self_choice_id") else None),
                    usage=result.get("usage"), cost_usd=result["_transport"].get("cost_usd"))
            except Exception as exc:
                row.update(status="jev_stopped", error=error_metadata(exc))
                summary["status"] = "stopped"
                break  # Paid errors/unknown billing are never retried.
            row["ended_at"] = utc()
    finally:
        if summary["status"] == "running":
            summary["status"] = "finished"
        summary.update(ended_at=utc(), elapsed_seconds=time.monotonic() - started,
                       scope=scope.snapshot())
        atomic(output / "summary.json", summary)
        index_output(output)
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="stage", required=True)
    buildp = sub.add_parser("build")
    buildp.add_argument("--source-run", type=Path, required=True)
    buildp.add_argument("--output", type=Path, required=True)
    local = sub.add_parser("local")
    local.add_argument("--dataset", type=Path, required=True)
    local.add_argument("--dataset-sha256", required=True)
    local.add_argument("--claims-dir", type=Path, required=True)
    local.add_argument("--output", type=Path, required=True)
    jev = sub.add_parser("jev")
    jev.add_argument("--local-run", type=Path, required=True)
    jev.add_argument("--local-index-sha256", required=True)
    jev.add_argument("--ledger", type=Path, required=True)
    jev.add_argument("--credentials", type=Path)
    jev.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    if args.stage == "build":
        build(args.source_run, args.output)
        return 0
    if args.stage == "local":
        from fyp_pilot.local_client import LocalClient
        dataset = load_dataset(args.dataset, args.dataset_sha256)
        # Record only after run_local has created the private output directory.
        def record(kind, payload):
            with (args.output / "wire.private.jsonl").open("a") as stream:
                os.chmod(stream.name, 0o600)
                stream.write(canonical_json({"kind": kind, "payload": payload}) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
        client = LocalClient(MODEL, "N", timeout_s=120, input_cap=126976,
                             max_model_len=131072, record=record)
        result = run_local(dataset, args.output, client, dataset_sha256=args.dataset_sha256,
                           claims_dir=args.claims_dir)
    else:
        from run_pilot import credentials, existing_shared_ledger
        from fyp_pilot.openrouter_bridge import OpenRouterBridge, JEV_MODEL
        from fyp_pilot.transport import OpenRouterClient
        dataset, local_summary, frozen = load_frozen_run(args.local_run, args.local_index_sha256)
        shared = existing_shared_ledger(args.ledger, limit_usd="4.50")
        # One paid batch per frozen source/design, across arbitrary output dirs.
        claim(args.ledger.parent / "bfcl-decision-claims", "jev", SOURCE_INDEX_SHA256)
        output = new_output(args.output)
        scope = ScopedLedger(shared, output / "scope-ledger.json")
        atomic(output / "config.json", {"design": DESIGN, "stage": "jev", "model": JEV_MODEL,
            "local_index_sha256": args.local_index_sha256, "local_run": str(args.local_run.resolve()),
            "shared_ledger": str(args.ledger.resolve()), "shared_limit_usd": "4.50", "scope_limit_usd": "1.00",
            "max_jev_calls": 24, "source_files": source_snapshot(), "static": True})
        def record(kind, payload):
            with (output / "wire.private.jsonl").open("a") as stream:
                os.chmod(stream.name, 0o600)
                stream.write(canonical_json({"kind": kind, "payload": payload}) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
        credentials(args.credentials)
        bridge = OpenRouterBridge(OpenRouterClient(ledger=scope, timeout_s=120), record=record)
        result = run_jev(dataset, local_summary, frozen, output, bridge, scope)
    return 0 if result["status"] == "finished" else 2


if __name__ == "__main__":
    raise SystemExit(main())
