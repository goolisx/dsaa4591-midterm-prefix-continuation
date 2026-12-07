#!/usr/bin/env python3
"""Run BFCL component-ablation episodes in a single slot or a persistent worker."""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from typing import Any, Mapping
import zlib

EXP_DIR = Path(__file__).resolve().parent
WORKTREE_ROOT = EXP_DIR.parents[1]
for directory in (
    EXP_DIR,
    EXP_DIR.parent / "exp-20261201-t052-jev-except-mt-self-ablation",
    EXP_DIR.parent / "exp-20261129-t046-executor-scaling-clef27b",
):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from run_bfcl_t052_episode import (
    WarmBFCLRuntime,
    WireCapturingT043VLLMClient,
    compute_bfcl_turn_has_prior_tool_success,
)
try:
    import check_gates  # type: ignore  # noqa: E402
except ImportError:
    check_gates = None  # type: ignore
import run_bfcl_episode as t036_bfcl
from m04_core import SandboxProbeOutcome
from m04_core_accel import JudgeFatalAbort
from m04_v2_3_component_ablation_controller import Bo4SandboxController, M04V23ComponentAblationController
from t046_clef_client import LocalClefDecisionClient
def parse_replica_groups_arg(vllm_urls_arg: str) -> list[list[str]]:
    groups: list[list[str]] = []
    for raw_grp in str(vllm_urls_arg).split(","):
        lanes = [u.strip().rstrip("/") for u in raw_grp.split("|") if u.strip()]
        if lanes:
            groups.append(lanes)
    if not groups:
        raise ValueError(f"Empty vllm_urls_arg={vllm_urls_arg!r}")
    return groups
from t057_frozen_guard import (
    BRANCH_NAME, EXP_ID, EXECUTOR_4B_SPEC, TGATE_MANIFEST_REL, TGATE_MANIFEST_SHA256,
    PRESCALE_5090_OPT_REL, PRESCALE_5090_REC_REL, PRESCALE_COLAB_OPT_REL, PRESCALE_COLAB_REC_REL,
    build_ledger_slot_id, is_billing_402_halt_record, is_terminal_model_contract_error, load_tgate_bfcl_manifest,
    load_verified_4b_self_profile, load_verified_t043_jev_profile, load_verified_t045_clef_profile,
    load_verified_tdev_bfcl_66, validate_arm, verify_frozen_assets,
)
from t057_jev_gateway import T057JevGatewayClient
from vllm_method1a_client import VLLMMethod1ADecisionClient
from vllm_t043_client import T043VLLMClient


def verify_tgate_prescale_release_inprocess(lane: str) -> None:
    if check_gates is None:
        return
    opt_rel, rec_rel = {
        "5090": (PRESCALE_5090_OPT_REL, PRESCALE_5090_REC_REL),
        "colab": (PRESCALE_COLAB_OPT_REL, PRESCALE_COLAB_REC_REL),
    }[lane]
    opt_path = WORKTREE_ROOT / opt_rel
    if not opt_path.is_file():
        raise RuntimeError(f"TGATE_EPISODE_PRESCALE_BLOCKED: missing {opt_path}")
    head_commit = subprocess.check_output(
        ["git", "-C", str(WORKTREE_ROOT), "rev-parse", "HEAD"], text=True, timeout=15
    ).strip()
    failures = check_gates.check_optimization_saturation(
        opt_path, 12.0, expected_exp_id=EXP_ID, expected_total_tasks=600,
        expected_manifest_sha256=TGATE_MANIFEST_SHA256, require_efficiency_profile=True,
    )
    failures.extend(check_gates.verify_review_receipt(
        WORKTREE_ROOT, rec_rel, expected_exp_id=EXP_ID, expected_branch=BRANCH_NAME,
        expected_commit=head_commit, expected_manifest_sha256=TGATE_MANIFEST_SHA256,
        required_bound_files=[TGATE_MANIFEST_REL, opt_rel], required_risk_tier="H",
        require_rigor_for_prescale=True,
    ))
    if failures:
        raise RuntimeError("TGATE_EPISODE_PRESCALE_BLOCKED:\n" + "\n".join(failures))


def judge_endpoints(kind: str, urls: str) -> list[str]:
    endpoints = [url.strip() for url in urls.split(",")]
    if kind == "self_m1a":
        if endpoints != ["none"]:
            raise ValueError("4B-Bo4-Sandbox requires --judge-urls none")
        return []
    if any(url in ("", "none") for url in endpoints) or (kind == "jev" and len(endpoints) != 1):
        raise ValueError(f"Invalid --judge-urls for {kind}: {urls!r}")
    return endpoints


def empty_slot(slot_id, spec, calibration_sha):
    category, seed, task_id = t036_bfcl._parse_slot_id(slot_id)
    return {
        "env": "bfcl", "slot_id": slot_id, "ledger_slot_id": build_ledger_slot_id(spec["arm"], slot_id),
        "category": category, "seed": seed, "task_id": task_id, **spec,
        "executor_slug": EXECUTOR_4B_SPEC["executor_slug"],
        "served_model_name": EXECUTOR_4B_SPEC["served_model_name"],
        "max_model_len": EXECUTOR_4B_SPEC["max_model_len"], "enable_thinking": False,
        "calibration_sha256": calibration_sha, "steps": 0, "interventions": 0,
        "status": "error", "error": None, "scored": False, "task_success": False, "official_valid": None,
        "action_judge_calls_total": 0, "action_judge_http_calls_total": 0,
        "mt_judge_calls_total": 0, "mt_judge_http_calls_total": 0, "sandbox_probes_total": 0,
        "vllm_calls_total": 0, "step_traces": [],
        "external_api_cost_usd": 0.0, "external_api_cost_usd_str": "0.00000000",
        "timing": {
            "wall_sec": 0.0, "vllm_exec_sec": 0.0, "local_judge_req_sec": 0.0,
            "jev_judge_req_sec": 0.0, "judge_server_infer_sec": 0.0, "judge_queue_wait_sec": 0.0,
            "sandbox_sec": 0.0,
        },
    }


def wal_freeze_status(stats):
    if stats.get("lifetime_unknown_holds") or stats.get("unknown_holds"):
        return "unknown_hold"
    if stats.get("lifetime_judge_errors") or stats.get("judge_errors"):
        return "judge_error"
    return None


def reconcile_jev(record, gateway, base):
    start = int(base["ledger_line_cursor"])
    stats = gateway.slot_stats(
        record["ledger_slot_id"], since_line=start, since_uhold_line=int(base["uhold_line_cursor"])
    )
    stats["attempt_start_ledger_line"] = start
    stats["attempt_end_ledger_line"] = int(stats["ledger_line_cursor"])
    record.update(jev_accounting=stats, external_api_cost_usd=stats["lifetime_cost_usd"],
                  external_api_cost_usd_str=stats["lifetime_cost_usd_str"])
    status = wal_freeze_status(stats)
    if status:
        record.update(status=status, scored=False, task_success=False,
                      error=record["error"] or f"{status}_detected_in_jev_ledger")


def frozen_jev_slot(record, stats):
    start = int(stats["ledger_line_cursor"])
    record["jev_accounting"] = dict(
        stats, ok_calls=0, unknown_holds=0, judge_errors=0, long_context_calls=0,
        retry_429_529=0, input_tokens=0, output_tokens=0, cost_usd_str="0.00000000",
        cost_usd=0.0, attempt_start_ledger_line=start, attempt_end_ledger_line=start,
    )
    status = wal_freeze_status(stats)
    record.update(status=status, error=f"PRE_DISPATCH_WAL_{status.upper()}_FROZEN",
                  external_api_cost_usd=stats["lifetime_cost_usd"],
                  external_api_cost_usd_str=stats["lifetime_cost_usd_str"])
    return record


def run_bfcl_t057_slot(*, slot_id, spec, vllm, judge, judge_url, calibration, calibration_sha,
                       capture_wire, warm_runtime):
    arm = spec["arm"]
    kind = spec["judge_kind"]
    record = empty_slot(slot_id, spec, calibration_sha)
    served_model_name = record["served_model_name"]
    expected_max_len = record["max_model_len"]
    record["observed_server_max_model_len"] = warm_runtime.verify_endpoint_cached(
        vllm, served_model_name, expected_max_len
    )
    record["pinned_vllm_endpoint"] = f"{vllm._endpoint()[0]}:{vllm._endpoint()[1]}"
    if kind == "jev":
        base = judge.slot_stats(record["ledger_slot_id"])
        if wal_freeze_status(base):
            return frozen_jev_slot(record, base)

    common = dict(arm=arm, capture_wire=capture_wire, slot_id=slot_id, ledger_slot_id=record["ledger_slot_id"])
    if kind == "self_m1a":
        controller = Bo4SandboxController(
            **common, mt_judge_client=judge, mt_calibration_profile=calibration, num_samples=4
        )
    else:
        controller = M04V23ComponentAblationController(
            **common, variant=spec["variant"], decision_client=judge, calibration_profile=calibration, m_max=3
        )

    seed, category, task_id = record["seed"], record["category"], record["task_id"]
    entry, truth = warm_runtime.get_entry_and_truth(category, task_id)
    serializable = warm_runtime.serializable

    tmp_dir = Path(tempfile.mkdtemp(prefix="t057_bfcl_"))
    t_start = time.perf_counter()
    step_traces: list[dict[str, Any]] = []
    outer_calls = 0
    vllm_sum_req_sec = 0.0
    vllm_prompt_tokens = 0
    vllm_completion_tokens = 0
    vllm_calls_total = 0
    vllm_lock = threading.Lock()
    sandbox_sec = 0.0

    class _NoopJournal:
        def __call__(self, *_a: Any, **_kw: Any) -> None:
            return

    clock_tape = t036_bfcl.HybridClockTape(None)
    scope_holder: dict[str, Any] = {"scope": None, "handler": None}

    class _BFCLProcessor:
        def generate(self, agent_req: dict[str, Any]) -> dict[str, Any]:
            nonlocal outer_calls, vllm_sum_req_sec, sandbox_sec
            nonlocal vllm_prompt_tokens, vllm_completion_tokens, vllm_calls_total
            step_idx = outer_calls
            outer_calls += 1
            msgs = agent_req["messages"]
            tools = agent_req.get("tools") or []
            sys_inst = "\n\n".join(
                str(m.get("content") or "") for m in msgs if str(m.get("role") or "").lower() == "system"
            )
            allowed_names, action_descs = t036_bfcl._extract_tool_names_and_descs(tools)
            allowed_set = set(allowed_names)
            prior_tool_ok = compute_bfcl_turn_has_prior_tool_success(msgs)

            def _exec_gen(
                req_msgs: list[dict[str, Any]],
                tag: str,
                *,
                gen_idx: int = 0,
                tool_choice_override: str | Mapping[str, Any] | None = None,
            ) -> dict[str, Any]:
                nonlocal vllm_sum_req_sec, vllm_prompt_tokens, vllm_completion_tokens, vllm_calls_total
                _ = tag
                step_seed = seed * 1009 + step_idx * 31 + gen_idx * 7
                t0 = time.perf_counter()
                out: dict[str, Any] | None = None
                try:
                    out = vllm.generate(
                        messages=req_msgs,
                        tools=tools,
                        seed=step_seed,
                        capture_wire=capture_wire,
                        tool_choice_override=tool_choice_override,
                    )
                    if capture_wire and isinstance(out, dict) and isinstance(out.get("_request_wire"), dict):
                        out["_request_wire"]["full_messages"] = deepcopy(req_msgs)
                        out["_request_wire"]["full_tools"] = deepcopy(list(tools))
                        out["_request_wire"]["full_messages_tools_sha256"] = hashlib.sha256(
                            json.dumps(
                                {
                                    "model": served_model_name,
                                    "max_model_len": expected_max_len,
                                    "seed": step_seed,
                                    "tool_choice": "auto" if tool_choice_override is None else tool_choice_override,
                                    "messages": req_msgs,
                                    "tools": list(tools),
                                },
                                sort_keys=False,
                                ensure_ascii=False,
                            ).encode("utf-8")
                        ).hexdigest()
                    return out
                finally:
                    dt = time.perf_counter() - t0
                    u = (out or {}).get("usage") or {}
                    with vllm_lock:
                        vllm_sum_req_sec += dt
                        vllm_calls_total += 1
                        vllm_prompt_tokens += int(u.get("prompt_tokens") or 0)
                        vllm_completion_tokens += int(u.get("completion_tokens") or 0)

            def _probe(act: dict[str, Any]) -> SandboxProbeOutcome:
                nonlocal sandbox_sec
                t0 = time.perf_counter()
                res = t036_bfcl._probe_bfcl_action_cloned(
                    action=act,
                    live_scope=scope_holder["scope"],
                    entry=entry,
                    model_name_underline=scope_holder["handler"].model_name_underline_replaced,
                    allowed_tools=allowed_set,
                    clock_tape=clock_tape,
                )
                sandbox_sec += time.perf_counter() - t0
                return res

            t_ctrl0 = time.perf_counter()
            try:
                step_out = controller.run_step(
                    env="bfcl",
                    step_idx=step_idx,
                    system_instructions=sys_inst,
                    tools=tools,
                    messages=msgs,
                    allowed_actions=allowed_names,
                    action_descriptions=action_descs,
                    admissible_commands=None,
                    executor_generate_fn=_exec_gen,
                    sandbox_probe_fn=_probe,
                    sandbox_probe_batch_fn=None,
                    turn_has_prior_tool_success=prior_tool_ok,
                )
            except JudgeFatalAbort as jfa:
                tr = jfa.trace
                tr["arm"] = arm
                tr["step_wall_sec"] = round(time.perf_counter() - t_ctrl0, 4)
                step_traces.append(tr)
                raise
            except Exception as step_exc:
                ptr = getattr(step_exc, "_partial_step_trace", None)
                if isinstance(ptr, dict):
                    ptr["arm"] = arm
                    ptr["step_wall_sec"] = round(time.perf_counter() - t_ctrl0, 4)
                    step_traces.append(ptr)
                raise

            tr = step_out["trace"]
            tr["arm"] = arm
            tr["step_wall_sec"] = round(time.perf_counter() - t_ctrl0, 4)
            step_traces.append(tr)
            return step_out["chosen_response"]

    plan_stub = {
        "protocol": "t057-m04v23-component-ablation-v1",
        "category": category,
        "ids": [task_id],
        "condition_id": f"qwen3.5-4b__{arm}",
        "execution_policy": "official-turns-durable-v1",
        "sampling": {**t036_bfcl.b.old.SAMPLING, "seed": seed},
        "limits": {**deepcopy(t036_bfcl.b.LIMITS), "max_outer_requests": None},
    }

    error_info = None
    slot_status = "error"
    scored = False
    task_success = False
    official_valid = None
    try:
        proc = _BFCLProcessor()
        journal = _NoopJournal()
        handler, scorer = t036_bfcl.b.stepwise.make_handler(
            t036_bfcl.BFCL_UPSTREAM, tmp_dir / "scratch", proc, journal, plan_stub
        )
        scope_holder["handler"] = handler
        with clock_tape.installed():
            scope, scorer = t036_bfcl.install_isolated_scope(
                handler, scorer, entry, tmp_dir, journal, serializable
            )
            scope_holder["scope"] = scope
            result, _metadata = handler.inference(
                deepcopy(entry), include_input_log=False, exclude_state_log=True
            )
        score = scorer(
            handler,
            entry["id"],
            result,
            truth["ground_truth"],
            deepcopy(entry),
            handler.model_name_underline_replaced,
            category,
        )
        official_valid = bool(score.get("valid"))
        task_success = official_valid
        scored = True
        slot_status = "ok"
    except JudgeFatalAbort as jfa:
        slot_status = jfa.status
        error_info = f"{jfa.status}@{jfa.stage}: {jfa.error}"
        scored = False
        task_success = False
    except Exception as exc:
        slot_status = "model_contract_error" if is_terminal_model_contract_error(exc) else "error"
        error_info = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-800:]}"
        scored = False
        task_success = False
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    wall_sec = time.perf_counter() - t_start
    calls = [jc for tr in step_traces for jc in tr["judge_calls"]]
    http_judge_calls = [jc for jc in calls if int(jc.get("batched_call_index") or 0) == 0]
    for level in ("action", "mt_judge"):
        prefix = "action_judge" if level == "action" else level
        record[f"{prefix}_calls_total"] = sum(jc["level"] == level for jc in calls)
        record[f"{prefix}_http_calls_total"] = sum(jc["level"] == level for jc in http_judge_calls)
    infer_ms = sum(float(jc.get("server_infer_ms") or 0.0) for jc in http_judge_calls)
    queue_ms = sum(float(jc.get("queue_wait_ms") or 0.0) for jc in http_judge_calls)
    judge_sec = sum(float(jc.get("latency_ms") or 0.0) for jc in http_judge_calls) / 1000.0
    if kind == "self_m1a":
        executor_sec = sum(float(tr["entry_parallel_wall_sec"]) for tr in step_traces)
    else:
        executor_sec = sum(float(tr.get("draft_a0_wall_sec") or 0) + float(tr.get("regen_wall_sec") or 0)
                           for tr in step_traces)
    record.update(
        status=slot_status, scored=scored, task_success=task_success, official_valid=official_valid,
        error=error_info, steps=outer_calls, interventions=sum(bool(tr.get("intervened")) for tr in step_traces),
        step_traces=step_traces, sandbox_probes_total=sum(len(tr["sandbox_probes"]) for tr in step_traces),
        vllm_calls_total=vllm_calls_total,
        tokens={"vllm_prompt_tokens": vllm_prompt_tokens, "vllm_completion_tokens": vllm_completion_tokens},
    )
    record["timing"].update(
        wall_sec=round(wall_sec, 3), vllm_exec_sec=round(executor_sec, 3),
        vllm_sum_req_sec=round(vllm_sum_req_sec, 3), sandbox_sec=round(sandbox_sec, 3),
        local_judge_req_sec=round(judge_sec, 3) if kind != "jev" else 0.0,
        jev_judge_req_sec=round(judge_sec, 3) if kind == "jev" else 0.0,
        judge_server_infer_sec=round(infer_ms / 1000.0, 3), judge_queue_wait_sec=round(queue_ms / 1000.0, 3),
    )
    if kind == "jev":
        reconcile_jev(record, judge, base)
    elif kind == "clef":
        record["clef_accounting"] = {
            "judge_url": judge_url, "forward_calls": len(http_judge_calls),
            "server_infer_ms_sum": round(infer_ms, 3), "queue_wait_ms_sum": round(queue_ms, 3),
        }
    return record


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--lane", choices=("5090", "colab"), required=True)
    ap.add_argument("--vllm-urls", required=True)
    ap.add_argument("--judge-urls", required=True)
    ap.add_argument("--worker-idx", type=int, default=0)
    split = ap.add_mutually_exclusive_group()
    split.add_argument("--allow-tgate", action="store_true")
    split.add_argument("--allow-tdev", action="store_true")
    ap.add_argument("--capture-wire", action="store_true")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--slot-id")
    mode.add_argument("--worker-loop", action="store_true")
    ap.add_argument("--out-json", type=Path)
    args = ap.parse_args()
    if bool(args.slot_id) != bool(args.out_json):
        ap.error("--slot-id and --out-json must be supplied together")
    if args.worker_loop:
        proto_fd = os.dup(1)
        os.dup2(2, 1)
        sys.stdout = sys.stderr
        proto_out = os.fdopen(proto_fd, "w", encoding="utf-8", buffering=1)
    verify_frozen_assets()
    spec = validate_arm(args.arm)
    if spec["lane"] != args.lane:
        raise ValueError(f"Arm {args.arm} does not belong to lane {args.lane}")
    kind = spec["judge_kind"]
    judge_endpoints(kind, args.judge_urls)
    groups = parse_replica_groups_arg(args.vllm_urls)
    if args.allow_tgate:
        verify_tgate_prescale_release_inprocess(args.lane)
        _, slots = load_tgate_bfcl_manifest()
        allowed = {slot["slot_id"] for slot in slots}
    else:
        allowed = set(load_verified_tdev_bfcl_66())
    profile_loaders = {
        "jev": load_verified_t043_jev_profile, "clef": load_verified_t045_clef_profile,
        "self_m1a": load_verified_4b_self_profile,
    }
    profiles = {}
    runtime = WarmBFCLRuntime()
    executors = {}
    judges = {}

    def execute(slot_id, arm, out_json, capture_wire):
        spec = validate_arm(arm)
        if spec["lane"] != args.lane:
            raise ValueError(f"Arm {arm} does not belong to lane {args.lane}")
        kind = spec["judge_kind"]
        endpoints = judge_endpoints(kind, "none" if kind == "self_m1a" else args.judge_urls)
        if kind not in profiles:
            profiles[kind] = profile_loaders[kind]()
        profile, sha = profiles[kind]
        if slot_id not in allowed:
            raise ValueError(f"SLOT_NOT_AUTHORIZED: {slot_id}")
        crc = zlib.crc32(slot_id.encode("utf-8"))
        group = groups[crc % len(groups)]
        lane_url = group[args.worker_idx % len(group)]
        key = (lane_url, capture_wire)
        if key not in executors:
            client_type = WireCapturingT043VLLMClient if capture_wire else T043VLLMClient
            executors[key] = client_type(
                [lane_url], pinned_endpoint_idx=0, model="Qwen/Qwen3.5-4B", max_model_len=196608,
            )
        if kind == "jev":
            url = endpoints[0]
            if url not in judges:
                judges[url] = T057JevGatewayClient(url)
                judges[url].health()
        elif kind == "clef":
            url = endpoints[(crc + args.worker_idx) % len(endpoints)]
            if url not in judges:
                judges[url] = LocalClefDecisionClient(url)
        else:
            url = lane_url
            if url not in judges:
                judges[url] = VLLMMethod1ADecisionClient(
                    [url], pinned_endpoint_idx=0, executor_slug="qwen3.5-4b", served_model_name="Qwen/Qwen3.5-4B"
                )
        record = run_bfcl_t057_slot(
            slot_id=slot_id, spec=spec, vllm=executors[key], judge=judges[url], judge_url=url,
            calibration=profile, calibration_sha=sha, capture_wire=capture_wire, warm_runtime=runtime,
        )
        write_json(out_json, record)
        return record["status"]

    if not args.worker_loop:
        if args.out_json.is_file() and kind == "jev":
            existing = json.loads(args.out_json.read_text(encoding="utf-8"))
            if existing.get("status") in ("unknown_hold", "model_contract_error"):
                return 0
            if existing.get("status") == "judge_error":
                gw = T057JevGatewayClient(judge_endpoints("jev", args.judge_urls)[0])
                st = gw.slot_stats(existing.get("ledger_slot_id") or build_ledger_slot_id(args.arm, args.slot_id))
                if not is_billing_402_halt_record(existing, int(st.get("lifetime_judge_errors") or 0)):
                    return 1
        status = execute(args.slot_id, args.arm, args.out_json, args.capture_wire)
        return int(status not in ("ok", "unknown_hold", "model_contract_error"))

    with proto_out:
        print(json.dumps({"event": "ready", "pid": os.getpid()}), file=proto_out)
        for line in sys.stdin:
            cmd = json.loads(line)
            if cmd["op"] == "shutdown":
                print(json.dumps({"event": "bye"}), file=proto_out)
                break
            status = execute(cmd["slot_id"], cmd["arm"], Path(cmd["out_json"]), args.capture_wire or cmd["capture_wire"])
            print(json.dumps({"event": "done", "slot_id": cmd["slot_id"], "status": status,
                              "out_json": cmd["out_json"]}), file=proto_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
