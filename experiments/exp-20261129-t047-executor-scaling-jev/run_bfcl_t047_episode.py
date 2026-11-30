#!/usr/bin/env python3
"""T-047 BFCL episode runner across 5 non-4B Qwen3.5 Executor scales (`N0` & `U-Prog-Clean-NoE3` + `jev-1.14.0`).

Strictly enforces S1.5 approved_design_spec.md (`d2a54c94...`):
- Hard-blocks `qwen3.5-4b` reruns (`get_runnable_executor_spec`).
- Verifies live `/v1/models` on pinned vLLM endpoint matches `served_model_name` before executing.
- Within-tier single-variable orthogonality: `N0` and `U-Prog-Clean-NoE3` share identical Profile `N`
  `T043VLLMClient(..., model=served_model_name, max_model_len=131072)`, identical `step_seed` formula,
  and identical BFCL environment + `HybridClockTape` scorer; `N0` bypasses controller (`0` Judge calls).
- Reconciles exact per-slot Jev API cost & token usage from `T047JevGatewayClient.slot_stats(<executor_slug>::<slot_id>)`.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import http.client
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import time
import traceback
from typing import Any, Mapping, Sequence

EXP_DIR = Path(__file__).resolve().parent
WORKTREE_ROOT = EXP_DIR.parents[1]
T036_DIR = WORKTREE_ROOT / "experiments" / "exp-20261125-t036-m04-online-harness"
T040_DIR = WORKTREE_ROOT / "experiments" / "exp-20261127-t040-m04-jev-confirm"
T043_DIR = WORKTREE_ROOT / "experiments" / "exp-20261128-t043-thinking-anchor-and-progressive-m04"
for _p in (str(WORKTREE_ROOT / "src"), str(EXP_DIR), str(T043_DIR), str(T040_DIR), str(T036_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_bfcl_episode as t036_bfcl  # type: ignore  # noqa: E402
from m04_core import (  # type: ignore  # noqa: E402
    SandboxProbeOutcome,
    canonical_action_signature,
    extract_draft_action_from_response,
)
from m04_core_accel import JudgeFatalAbort  # type: ignore  # noqa: E402
from m04_v2_3_jev_noe3_controller import M04V23JevNoE3Controller  # noqa: E402
from t047_frozen_guard import (  # noqa: E402
    DEFAULT_CALIBRATION_PATH,
    FROZEN_M_MAX,
    NEW_EXECUTOR_TIERS,
    T047_ARMS,
    UNIFIED_NEW_TIER_MAX_MODEL_LEN,
    build_ledger_slot_id,
    get_runnable_executor_spec,
    is_terminal_model_contract_error as _is_model_contract_error,
    load_tgate_manifest,
    load_verified_t043_profile,
    load_verified_tdev_90_units,
    parse_bfcl_task_key,
    validate_arm,
    verify_frozen_assets,
)
from t047_jev_gateway import T047JevGatewayClient  # noqa: E402
from vllm_t043_client import T043VLLMClient  # type: ignore  # noqa: E402


def verify_pinned_vllm_model(
    vllm: T043VLLMClient,
    expected_model_name: str,
    expected_max_model_len: int = UNIFIED_NEW_TIER_MAX_MODEL_LEN,
) -> int:
    host, port, prefix = vllm._endpoint()
    conn = http.client.HTTPConnection(host, port, timeout=15.0)
    try:
        conn.request("GET", f"{prefix}/models")
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        if resp.status != 200:
            raise RuntimeError(f"vLLM /models HTTP {resp.status} ({host}:{port}): {raw[:300]}")
        data = json.loads(raw)
    finally:
        conn.close()
    entries = [m for m in (data.get("data") or []) if isinstance(m, Mapping)]
    ids = [str(m.get("id") or "") for m in entries]
    matched = [m for m in entries if str(m.get("id") or "") == expected_model_name]
    if not matched:
        raise RuntimeError(
            f"VLLM_MODEL_IDENTITY_MISMATCH at {host}:{port}: expected {expected_model_name!r}, got {ids!r}"
        )
    srv_mml = matched[0].get("max_model_len")
    if not isinstance(srv_mml, int) or isinstance(srv_mml, bool) or srv_mml != expected_max_model_len:
        raise RuntimeError(
            f"VLLM_SERVER_MAX_MODEL_LEN_MISMATCH at {host}:{port}: expected {expected_max_model_len}, got {srv_mml!r}"
        )
    return int(srv_mml)


def compute_bfcl_turn_has_prior_tool_success(messages: Sequence[Mapping[str, Any]]) -> bool:
    last_user_idx = -1
    for idx, m in enumerate(messages):
        if str(m.get("role") or "").lower() == "user":
            last_user_idx = idx
    if last_user_idx < 0:
        return False
    for m in messages[last_user_idx + 1 :]:
        if str(m.get("role") or "").lower() == "tool":
            if not t036_bfcl.has_tool_error_str(str(m.get("content") or "")):
                return True
    return False


def run_bfcl_t047_slot(
    *,
    slot_id: str,
    executor_slug: str,
    arm: str,
    vllm: T043VLLMClient,
    decision_client: T047JevGatewayClient | None,
    calibration_profile: Mapping[str, Any] | None,
    calibration_sha256: str,
    allowed_slots: set[str],
    forbidden_task_keys: set[tuple[str, str]] | None = None,
    m_max: int = FROZEN_M_MAX,
    capture_wire: bool = False,
) -> dict[str, Any]:
    exec_spec = get_runnable_executor_spec(executor_slug)
    validate_arm(arm)
    if slot_id not in allowed_slots:
        raise RuntimeError(f"SLOT_NOT_AUTHORIZED: bfcl slot_id={slot_id!r}")
    t_key = parse_bfcl_task_key(slot_id)
    if forbidden_task_keys is not None and t_key in forbidden_task_keys:
        raise RuntimeError(f"TGATE_TASK_LEAKAGE_DETECTED: bfcl task_key={t_key!r} is in opposite split")

    served_model_name = str(exec_spec["served_model_name"])
    if vllm.model != served_model_name or vllm.max_model_len != UNIFIED_NEW_TIER_MAX_MODEL_LEN:
        raise RuntimeError(
            f"VLLM_CLIENT_SPEC_MISMATCH: model={vllm.model!r} max_len={vllm.max_model_len} "
            f"expected {served_model_name!r}/{UNIFIED_NEW_TIER_MAX_MODEL_LEN}"
        )
    observed_server_max_model_len = verify_pinned_vllm_model(
        vllm, served_model_name, UNIFIED_NEW_TIER_MAX_MODEL_LEN
    )

    ledger_slot_id = build_ledger_slot_id(executor_slug, slot_id) if arm != "N0" else "none"
    controller: M04V23JevNoE3Controller | None = None
    start_ledger_line = 0
    start_uhold_line = 0
    if arm == "U-Prog-Clean-NoE3":
        if decision_client is None or calibration_profile is None:
            raise ValueError("U-Prog-Clean-NoE3 requires non-None decision_client and calibration_profile")
        decision_client.health()
        base_jev = decision_client.slot_stats(ledger_slot_id)
        start_ledger_line = int(base_jev.get("ledger_line_cursor") or 0)
        start_uhold_line = int(base_jev.get("uhold_line_cursor") or 0)
        controller = M04V23JevNoE3Controller(
            arm=arm,
            decision_client=decision_client,
            calibration_profile=calibration_profile,
            m_max=m_max,
            capture_wire=capture_wire,
            slot_id=slot_id,
            ledger_slot_id=ledger_slot_id,
            parallel_microtree_regen=True,
        )
    elif decision_client is not None:
        raise ValueError("N0 must receive decision_client=None")

    category, seed, task_id = t036_bfcl._parse_slot_id(slot_id)
    t036_bfcl.b.old.verify_upstream(t036_bfcl.BFCL_UPSTREAM)
    bfcl_pkg_root = str(t036_bfcl.b.old.root_path(t036_bfcl.BFCL_UPSTREAM))
    if bfcl_pkg_root not in sys.path:
        sys.path.insert(0, bfcl_pkg_root)

    load_entries, load_truth, serializable = t036_bfcl.b.prior.load_official_utils()
    entry = next(e for e in load_entries(category) if e["id"] == task_id)
    truth = next(e for e in load_truth(category) if e["id"] == task_id)

    tmp_dir = Path(tempfile.mkdtemp(prefix="t047_bfcl_"))
    t_start = time.perf_counter()
    step_traces: list[dict[str, Any]] = []
    outer_calls = 0
    vllm_sum_req_sec = 0.0
    vllm_wall_sec = 0.0
    vllm_prompt_tokens = 0
    vllm_completion_tokens = 0
    vllm_calls_total = 0
    vllm_lock = threading.Lock()
    judge_http_req_sec = 0.0
    judge_http_unmasked_sec = 0.0
    sandbox_sec = 0.0

    class _NoopJournal:
        def __call__(self, *_a: Any, **_kw: Any) -> None:
            return

    clock_tape = t036_bfcl.HybridClockTape(None)
    scope_holder: dict[str, Any] = {"scope": None, "handler": None}

    def _accum_step_timing(tr: Mapping[str, Any]) -> None:
        nonlocal vllm_wall_sec, judge_http_req_sec, judge_http_unmasked_sec
        a0_w = float(tr.get("draft_a0_wall_sec") or 0.0)
        rg_w = float(tr.get("regen_wall_sec") or 0.0)
        vllm_wall_sec += a0_w + rg_w
        http_jcs = [
            jc for jc in (tr.get("judge_calls") or []) if int(jc.get("batched_call_index") or 0) == 0
        ]
        j_req_ms = sum(float(jc.get("latency_ms") or 0.0) for jc in http_jcs)
        judge_http_req_sec += j_req_ms / 1000.0
        if "entry_parallel_wall_sec" in tr and http_jcs:
            entry_unmasked = max(0.0, float(tr["entry_parallel_wall_sec"]) - a0_w)
            post_entry_sec = sum(float(jc.get("latency_ms") or 0.0) for jc in http_jcs[1:]) / 1000.0
            judge_http_unmasked_sec += entry_unmasked + post_entry_sec
        else:
            judge_http_unmasked_sec += j_req_ms / 1000.0

    class _T047BFCLProcessor:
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
                        out["_request_wire"]["full_messages_tools_sha256"] = hashlib.sha256(
                            json.dumps(
                                {
                                    "model": served_model_name,
                                    "max_model_len": UNIFIED_NEW_TIER_MAX_MODEL_LEN,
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

            if controller is None:
                t_n0 = time.perf_counter()
                base_msgs = [deepcopy(dict(m)) for m in msgs]
                resp_n0 = _exec_gen(base_msgs, "n0_direct", gen_idx=0, tool_choice_override=None)
                dt_n0 = time.perf_counter() - t_n0
                act_n0 = extract_draft_action_from_response(resp_n0, env="bfcl")
                sig_n0 = canonical_action_signature(act_n0, env="bfcl")
                u_n0 = resp_n0.get("usage") if isinstance(resp_n0.get("usage"), Mapping) else {}
                tr_n0: dict[str, Any] = {
                    "arm": "N0",
                    "env": "bfcl",
                    "step_idx": step_idx,
                    "user_turn_count": sum(1 for m in msgs if str(m.get("role") or "").lower() == "user"),
                    "allowed_actions": [str(a) for a in allowed_names],
                    "turn_has_prior_tool_success": bool(prior_tool_ok),
                    "draft_a0_kind": act_n0["kind"],
                    "draft_a0_tool": act_n0.get("tool_name"),
                    "draft_a0_sig": sig_n0,
                    "chosen_kind": act_n0["kind"],
                    "chosen_tool": act_n0.get("tool_name"),
                    "chosen_sig": sig_n0,
                    "draft_a0_usage": {
                        "prompt_tokens": int(u_n0.get("prompt_tokens") or 0),
                        "completion_tokens": int(u_n0.get("completion_tokens") or 0),
                        "reasoning_tokens": int(resp_n0.get("reasoning_tokens") or 0),
                    },
                    "draft_a0_wall_sec": round(dt_n0, 4),
                    "regen_wall_sec": 0.0,
                    "step_wall_sec": round(dt_n0, 4),
                    "judge_calls": [],
                    "regen_calls": [],
                    "sandbox_probes": [],
                    "intervened": False,
                    "route_path": "n0_direct_pass",
                }
                if capture_wire:
                    tr_n0["n0_wire"] = {
                        "messages_count": len(base_msgs),
                        "request_wire": resp_n0.get("_request_wire"),
                        "draft_action": act_n0,
                    }
                _accum_step_timing(tr_n0)
                step_traces.append(tr_n0)
                return resp_n0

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
                _accum_step_timing(tr)
                step_traces.append(tr)
                raise
            except Exception as step_exc:
                ptr = getattr(step_exc, "_partial_step_trace", None)
                if isinstance(ptr, dict):
                    ptr["arm"] = arm
                    ptr["step_wall_sec"] = round(time.perf_counter() - t_ctrl0, 4)
                    _accum_step_timing(ptr)
                    step_traces.append(ptr)
                raise

            tr = step_out["trace"]
            tr["arm"] = arm
            _accum_step_timing(tr)
            tr["step_wall_sec"] = round(time.perf_counter() - t_ctrl0, 4)
            step_traces.append(tr)
            return step_out["chosen_response"]

    plan_stub = {
        "protocol": "t047-m04v23-executor-scaling-jev-v1",
        "category": category,
        "ids": [task_id],
        "condition_id": f"{executor_slug}__{arm}",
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
        proc = _T047BFCLProcessor()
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
        slot_status = "model_contract_error" if _is_model_contract_error(exc) else "error"
        error_info = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-800:]}"
        scored = False
        task_success = False
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    wall_sec = round(time.perf_counter() - t_start, 3)
    judge_http_calls = sum(
        1
        for t in step_traces
        for jc in (t.get("judge_calls") or [])
        if int(jc.get("batched_call_index") or 0) == 0
    )

    jev_stats: dict[str, Any] = {
        "ok_calls": 0,
        "unknown_holds": 0,
        "judge_errors": 0,
        "long_context_calls": 0,
        "retry_429_529": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "cost_usd_str": "0.00000000",
        "cost_usd": 0.0,
    }
    if decision_client is not None:
        jev_stats = decision_client.slot_stats(
            ledger_slot_id,
            since_line=start_ledger_line,
            since_uhold_line=start_uhold_line,
        )

    return {
        "env": "bfcl",
        "slot_id": slot_id,
        "ledger_slot_id": ledger_slot_id,
        "category": category,
        "task_id": task_id,
        "seed": seed,
        "executor_slug": executor_slug,
        "served_model_name": served_model_name,
        "max_model_len": UNIFIED_NEW_TIER_MAX_MODEL_LEN,
        "observed_server_max_model_len": observed_server_max_model_len,
        "arm": arm,
        "enable_thinking": False,
        "judge_slug": decision_client.model_slug if decision_client is not None else "none",
        "judge_family": decision_client.model_family if decision_client is not None else "none",
        "calibration_sha256": calibration_sha256 if arm != "N0" else "none",
        "external_api_cost_usd": float(jev_stats["cost_usd"]),
        "external_api_cost_usd_str": str(jev_stats["cost_usd_str"]),
        "jev_accounting": jev_stats,
        "pinned_vllm_endpoint": f"{vllm._endpoint()[0]}:{vllm._endpoint()[1]}",
        "pinned_judge_endpoint": f"{decision_client.host}:{decision_client.port}" if decision_client else "none",
        "status": slot_status,
        "scored": scored,
        "task_success": task_success,
        "official_valid": official_valid,
        "error": error_info,
        "steps": outer_calls,
        "interventions": sum(1 for t in step_traces if t.get("intervened")),
        "vllm_calls_total": vllm_calls_total,
        "judge_calls_total": sum(len(t.get("judge_calls") or []) for t in step_traces),
        "judge_http_calls_total": judge_http_calls,
        "sandbox_probes_total": sum(len(t.get("sandbox_probes") or []) for t in step_traces),
        "v23_skipped_non_allowed_elites": sum(
            len(t.get("skipped_non_allowed_elites") or []) for t in step_traces
        ),
        "tokens": {
            "vllm_prompt_tokens": vllm_prompt_tokens,
            "vllm_completion_tokens": vllm_completion_tokens,
            "vllm_reasoning_tokens": 0,
            "vllm_reasoning_chars": 0,
            "jev_input_tokens": int(jev_stats["input_tokens"]),
            "jev_output_tokens": int(jev_stats["output_tokens"]),
        },
        "timing": {
            "wall_sec": wall_sec,
            "vllm_sec": round(vllm_wall_sec, 3),
            "vllm_sum_req_sec": round(vllm_sum_req_sec, 3),
            "judge_http_req_sec": round(judge_http_req_sec, 3),
            "judge_http_unmasked_sec": round(judge_http_unmasked_sec, 3),
            "sandbox_sec": round(sandbox_sec, 3),
        },
        "step_traces": step_traces,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Run one BFCL slot under T-047 Executor Scaling (Jev-1.14)")
    ap.add_argument("--slot-id", required=True)
    ap.add_argument("--executor-slug", required=True, choices=NEW_EXECUTOR_TIERS)
    ap.add_argument("--arm", required=True, choices=T047_ARMS)
    ap.add_argument("--vllm-urls", required=True)
    ap.add_argument("--pinned-gpu-idx", type=int, default=0)
    ap.add_argument("--judge-url", default="")
    ap.add_argument("--calibration-json", type=Path, default=DEFAULT_CALIBRATION_PATH)
    ap.add_argument("--m-max", type=int, default=FROZEN_M_MAX)
    ap.add_argument("--capture-wire", action="store_true")
    ap.add_argument("--allow-tgate", action="store_true")
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    verify_frozen_assets()
    if int(args.m_max) != FROZEN_M_MAX:
        raise RuntimeError(f"FROZEN_M_MAX_VIOLATION: expected {FROZEN_M_MAX}, got {args.m_max}")
    exec_spec = get_runnable_executor_spec(args.executor_slug)

    tdev = load_verified_tdev_90_units()
    tdev_slots = set(tdev["bfcl"])
    tdev_tasks = {parse_bfcl_task_key(s) for s in tdev_slots}
    tg = load_tgate_manifest()
    tgate_slots = {str(s["slot_id"]) for s in tg["environments"]["bfcl"]["slots"]}
    tgate_tasks = {parse_bfcl_task_key(s) for s in tgate_slots}

    if args.allow_tgate:
        allowed = tgate_slots
        forbidden_tasks = tdev_tasks
    else:
        allowed = tdev_slots
        forbidden_tasks = tgate_tasks

    vllm_urls = [u.strip() for u in args.vllm_urls.split(",") if u.strip()]
    vllm = T043VLLMClient(
        vllm_urls,
        pinned_endpoint_idx=args.pinned_gpu_idx,
        model=str(exec_spec["served_model_name"]),
        max_model_len=UNIFIED_NEW_TIER_MAX_MODEL_LEN,
    )

    client: T047JevGatewayClient | None = None
    cal_prof: dict[str, Any] | None = None
    cal_sha = "none"
    if args.arm == "U-Prog-Clean-NoE3":
        if not args.judge_url.strip():
            raise ValueError("--judge-url is required for U-Prog-Clean-NoE3")
        client = T047JevGatewayClient(args.judge_url.strip())
        cal_prof, cal_sha = load_verified_t043_profile(args.calibration_json)

    res = run_bfcl_t047_slot(
        slot_id=args.slot_id,
        executor_slug=args.executor_slug,
        arm=args.arm,
        vllm=vllm,
        decision_client=client,
        calibration_profile=cal_prof,
        calibration_sha256=cal_sha,
        allowed_slots=allowed,
        forbidden_task_keys=forbidden_tasks,
        m_max=args.m_max,
        capture_wire=args.capture_wire,
    )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out_json.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, args.out_json)
    print(json.dumps({k: v for k, v in res.items() if k != "step_traces"}, ensure_ascii=False))
    return 0 if res["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
