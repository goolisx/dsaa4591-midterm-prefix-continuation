#!/usr/bin/env python3
"""T-043 BFCL episode runner for Stage 1 (`T_dev 66`) & Stage 0 (`T_dev 66` + `T_gate 600` Thinking).

Strictly implements S1.5 approved_design_spec.md (1326b857...) §1, §2, §3 & §4:
- Stage 1 arms (`T041-A2-MT`, `U-Prog-NoE3`, `U-Prog-Full`): strictly restricted to `T_dev` (`--allow-tgate`
  is programmatically refused for all Stage 1 arms in T-043 to guarantee 0% `T_gate` contact).
- Stage 0 arms (`B4-Think-T1`, `B4-Think-T2`): native unbounded `Qwen/Qwen3.5-4B` (`enable_thinking=True`)
  with zero judge calls, stripping `reasoning_content` from persistent `messages` while recording exact
  `reasoning_tokens`, `reasoning_chars`, `prompt_tokens`, `completion_tokens`, and timing telemetry.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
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
T041_DIR = WORKTREE_ROOT / "experiments" / "exp-20261127-t041-m04-jev-dequant-confirm"
for _p in (str(WORKTREE_ROOT / "src"), str(EXP_DIR), str(T041_DIR), str(T040_DIR), str(T036_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_bfcl_episode as t036_bfcl  # type: ignore  # noqa: E402
from m04_core import SandboxProbeOutcome  # type: ignore  # noqa: E402
from m04_core_accel import JudgeFatalAbort  # type: ignore  # noqa: E402
from m04_v2_progressive_controller import M04V2ProgressiveController  # noqa: E402
from t043_frozen_guard import (  # noqa: E402
    ALL_T043_ARMS,
    FROZEN_JUDGE_SLUG,
    FROZEN_M_MAX,
    STAGE0_ARMS,
    STAGE1_ARMS,
    load_tgate_manifest,
    load_verified_t041_profile,
    load_verified_t043_profile,
    load_verified_tdev_90_units,
    parse_bfcl_task_key,
    validate_bfcl_tgate_arm,
    verify_frozen_assets,
)
from typesafe_jev_gateway import GatewayJevDecisionClient  # type: ignore  # noqa: E402
from vllm_t043_client import T043VLLMClient  # noqa: E402


def _is_model_contract_error(exc: BaseException) -> bool:
    return type(exc).__name__ == "ProbeStop" and "model_contract_error" in str(exc)


def compute_bfcl_turn_has_prior_tool_success(messages: Sequence[Mapping[str, Any]]) -> bool:
    """True iff after the latest `role=='user'` turn, >= 1 `role=='tool'` output had no error."""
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


def run_bfcl_t043_slot(
    *,
    slot_id: str,
    arm: str,
    vllm: T043VLLMClient,
    decision_client: Any | None,
    calibration_profile: Mapping[str, Any] | None,
    allowed_slots: set[str],
    forbidden_task_keys: set[tuple[str, str]] | None = None,
    m_max: int = FROZEN_M_MAX,
    capture_wire: bool = False,
) -> dict[str, Any]:
    if slot_id not in allowed_slots:
        raise RuntimeError(f"SLOT_NOT_AUTHORIZED: bfcl slot_id={slot_id!r}")
    t_key = parse_bfcl_task_key(slot_id)
    if forbidden_task_keys is not None and t_key in forbidden_task_keys:
        raise RuntimeError(f"TGATE_TASK_LEAKAGE_DETECTED: bfcl task_key={t_key!r} is in opposite split")

    category, seed, task_id = t036_bfcl._parse_slot_id(slot_id)
    t036_bfcl.b.old.verify_upstream(t036_bfcl.BFCL_UPSTREAM)
    bfcl_pkg_root = str(t036_bfcl.b.old.root_path(t036_bfcl.BFCL_UPSTREAM))
    if bfcl_pkg_root not in sys.path:
        sys.path.insert(0, bfcl_pkg_root)

    load_entries, load_truth, serializable = t036_bfcl.b.prior.load_official_utils()
    entry = next(e for e in load_entries(category) if e["id"] == task_id)
    truth = next(e for e in load_truth(category) if e["id"] == task_id)

    ctrl_arm = "N0" if arm in STAGE0_ARMS else arm
    controller = M04V2ProgressiveController(
        arm=ctrl_arm,
        decision_client=decision_client,
        calibration_profile=calibration_profile,
        m_max=m_max,
        capture_wire=capture_wire,
        slot_id=slot_id,
        parallel_microtree_regen=True,
    )

    tmp_dir = Path(tempfile.mkdtemp(prefix="t043_bfcl_"))
    t_start = time.perf_counter()
    step_traces: list[dict[str, Any]] = []
    outer_calls = 0
    vllm_sum_req_sec = 0.0
    vllm_wall_sec = 0.0
    vllm_prompt_tokens = 0
    vllm_completion_tokens = 0
    vllm_reasoning_tokens = 0
    vllm_reasoning_chars = 0
    vllm_calls_total = 0
    vllm_lock = threading.Lock()
    judge_sec = 0.0
    judge_unmasked_sec = 0.0
    sandbox_sec = 0.0

    class _NoopJournal:
        def __call__(self, *_a: Any, **_kw: Any) -> None:
            return

    clock_tape = t036_bfcl.HybridClockTape(None)
    scope_holder: dict[str, Any] = {"scope": None, "handler": None}

    def _accum_step_timing(tr: Mapping[str, Any]) -> None:
        nonlocal vllm_wall_sec, judge_sec, judge_unmasked_sec
        a0_w = float(tr.get("draft_a0_wall_sec") or 0.0)
        rg_w = float(tr.get("regen_wall_sec") or 0.0)
        vllm_wall_sec += a0_w + rg_w
        http_jcs = [
            jc for jc in (tr.get("judge_calls") or []) if int(jc.get("batched_call_index") or 0) == 0
        ]
        j_ms = sum(float(jc.get("latency_ms") or 0.0) for jc in http_jcs)
        judge_sec += j_ms / 1000.0
        if "entry_parallel_wall_sec" in tr and http_jcs:
            entry_unmasked = max(0.0, float(tr["entry_parallel_wall_sec"]) - a0_w)
            post_entry_sec = sum(float(jc.get("latency_ms") or 0.0) for jc in http_jcs[1:]) / 1000.0
            judge_unmasked_sec += entry_unmasked + post_entry_sec
        else:
            judge_unmasked_sec += j_ms / 1000.0

    class _T043BFCLProcessor:
        def generate(self, agent_req: dict[str, Any]) -> dict[str, Any]:
            nonlocal outer_calls, vllm_sum_req_sec, sandbox_sec
            nonlocal vllm_prompt_tokens, vllm_completion_tokens, vllm_reasoning_tokens, vllm_reasoning_chars, vllm_calls_total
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
                nonlocal vllm_sum_req_sec, vllm_prompt_tokens, vllm_completion_tokens
                nonlocal vllm_reasoning_tokens, vllm_reasoning_chars, vllm_calls_total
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
                    return out
                finally:
                    dt = time.perf_counter() - t0
                    u = (out or {}).get("usage") or {}
                    with vllm_lock:
                        vllm_sum_req_sec += dt
                        vllm_calls_total += 1
                        vllm_prompt_tokens += int(u.get("prompt_tokens") or 0)
                        vllm_completion_tokens += int(u.get("completion_tokens") or 0)
                        vllm_reasoning_tokens += int((out or {}).get("reasoning_tokens") or 0)
                        vllm_reasoning_chars += int((out or {}).get("reasoning_chars") or 0)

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

            tr = step_out["trace"]
            tr["arm"] = arm
            if arm in STAGE0_ARMS:
                tr["route_path"] = f"{arm}_direct"
                tr["reasoning_chars"] = int(step_out["chosen_response"].get("reasoning_chars") or 0)
            _accum_step_timing(tr)
            tr["step_wall_sec"] = round(time.perf_counter() - t_ctrl0, 4)
            step_traces.append(tr)
            return step_out["chosen_response"]

    plan_stub = {
        "protocol": "t043-m04v2-and-thinking-anchor-v1",
        "category": category,
        "ids": [task_id],
        "condition_id": arm,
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
        proc = _T043BFCLProcessor()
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
    return {
        "env": "bfcl",
        "slot_id": slot_id,
        "category": category,
        "task_id": task_id,
        "seed": seed,
        "arm": arm,
        "enable_thinking": bool(vllm.enable_thinking),
        "judge_slug": decision_client.model_slug if decision_client else "none",
        "pinned_vllm_endpoint": f"{vllm._endpoint()[0]}:{vllm._endpoint()[1]}",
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
        "tokens": {
            "vllm_prompt_tokens": vllm_prompt_tokens,
            "vllm_completion_tokens": vllm_completion_tokens,
            "vllm_reasoning_tokens": vllm_reasoning_tokens,
            "vllm_reasoning_chars": vllm_reasoning_chars,
        },
        "timing": {
            "wall_sec": wall_sec,
            "vllm_sec": round(vllm_wall_sec, 3),
            "vllm_sum_req_sec": round(vllm_sum_req_sec, 3),
            "judge_sec": round(judge_sec, 3),
            "judge_unmasked_sec": round(judge_unmasked_sec, 3),
            "sandbox_sec": round(sandbox_sec, 3),
        },
        "step_traces": step_traces,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Run one BFCL slot under T-043 Stage 1 (M04-v2) or Stage 0 (Thinking)")
    ap.add_argument("--slot-id", required=True)
    ap.add_argument("--arm", required=True, choices=ALL_T043_ARMS)
    ap.add_argument("--vllm-urls", required=True)
    ap.add_argument("--pinned-gpu-idx", type=int, default=0)
    ap.add_argument("--judge-url", default=None)
    ap.add_argument("--calibration-json", type=Path, default=EXP_DIR / "t043_jev_calibrated_profile.json")
    ap.add_argument("--m-max", type=int, default=FROZEN_M_MAX)
    ap.add_argument("--capture-wire", action="store_true")
    ap.add_argument("--allow-tdev", action="store_true")
    ap.add_argument("--allow-tgate", action="store_true")
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    verify_frozen_assets(require_arena_dataset=False)
    if args.m_max != FROZEN_M_MAX:
        raise RuntimeError(f"FROZEN_M_MAX_VIOLATION: expected {FROZEN_M_MAX}, got {args.m_max}")
    if args.allow_tdev and args.allow_tgate:
        raise ValueError("Specify exactly one of --allow-tdev or --allow-tgate")
    if not args.allow_tdev and not args.allow_tgate:
        raise ValueError("Specify --allow-tdev or --allow-tgate")

    m_tg = load_tgate_manifest()
    tdev_units = load_verified_tdev_90_units()
    tg_slots = {str(s["slot_id"]) for s in m_tg["environments"]["bfcl"]["slots"]}
    tg_task_keys = {parse_bfcl_task_key(s) for s in tg_slots}
    tdev_slots = set(tdev_units["bfcl"])
    tdev_task_keys = {parse_bfcl_task_key(s) for s in tdev_slots}

    if args.allow_tgate:
        validate_bfcl_tgate_arm(args.arm)
        allowed_slots = tg_slots
        forbidden_task_keys = tdev_task_keys
    else:
        allowed_slots = tdev_slots
        forbidden_task_keys = tg_task_keys

    urls = [u.strip() for u in args.vllm_urls.split(",") if u.strip()]
    if args.arm in STAGE0_ARMS:
        vllm = T043VLLMClient.from_thinking_preset(
            urls, preset_arm=args.arm, pinned_endpoint_idx=args.pinned_gpu_idx
        )
    else:
        vllm = T043VLLMClient(urls, pinned_endpoint_idx=args.pinned_gpu_idx, enable_thinking=False)

    client = None
    cal_prof = None
    cal_sha = "none"
    if args.arm in STAGE1_ARMS:
        if not args.judge_url:
            raise ValueError(f"--judge-url is required for Stage 1 arm={args.arm!r}")
        client = GatewayJevDecisionClient(args.judge_url)
        if client.model_slug != FROZEN_JUDGE_SLUG:
            raise RuntimeError(f"FROZEN_JUDGE_VIOLATION: {client.model_slug}")
        if args.arm == "T041-A2-MT":
            cal_prof, cal_sha = load_verified_t041_profile()
        else:
            cal_prof, cal_sha = load_verified_t043_profile(args.calibration_json)

    res = run_bfcl_t043_slot(
        slot_id=args.slot_id,
        arm=args.arm,
        vllm=vllm,
        decision_client=client,
        calibration_profile=cal_prof,
        allowed_slots=allowed_slots,
        forbidden_task_keys=forbidden_task_keys,
        m_max=args.m_max,
        capture_wire=args.capture_wire,
    )
    res["calibration_sha256"] = cal_sha

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out_json.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, args.out_json)
    print(json.dumps({k: v for k, v in res.items() if k != "step_traces"}, ensure_ascii=False))
    return 0 if res["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
