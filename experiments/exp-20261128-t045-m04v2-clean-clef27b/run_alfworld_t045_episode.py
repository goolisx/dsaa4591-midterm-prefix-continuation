#!/usr/bin/env python3
"""T-045 ALFWorld episode runner for `M04-v2.3 Clean` (`U-Prog-Clean-NoE3`, `U-Prog-Clean-Full`) on local `Clef-27B` ($0.00).

Strictly enforces S1.5 approved_design_spec.md (`4556d4b0...`):
- Uses `M04V23CleanController` (zero fake `role="user"`, `messages[0]` ephemeral system guidance + `tool_choice="auto"`).
- Locked strictly to `LocalClefDecisionClient` (`cloudflare-clef-27b`, `$0.00` external API).
- On `T_gate`, only `U-Prog-Clean-NoE3` is permitted (shared by code identity with `U-Prog-Clean-Full`).
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import sys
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

import run_alfworld_episode as t036_alf  # type: ignore  # noqa: E402
from m04_core import SandboxProbeOutcome  # type: ignore  # noqa: E402
from m04_core_accel import JudgeFatalAbort  # type: ignore  # noqa: E402
from m04_v2_3_controller import M04V23CleanController  # noqa: E402
from run_alfworld_jev_episode import ALFWorldSandboxProxyPool  # type: ignore  # noqa: E402
from t045_clef_client import LocalClefDecisionClient  # noqa: E402
from t045_frozen_guard import (  # noqa: E402
    FROZEN_JUDGE_SLUG,
    FROZEN_M_MAX,
    T045_ARMS,
    load_tgate_manifest,
    load_verified_t045_profile,
    load_verified_tdev_90_units,
    validate_alfworld_tgate_arm,
    verify_frozen_assets,
)
from vllm_t043_client import T043VLLMClient  # type: ignore  # noqa: E402


def _is_model_contract_error(exc: BaseException) -> bool:
    return type(exc).__name__ == "ProbeStop" and "model_contract_error" in str(exc)


def _resolve_verified_tgate_game_path(slot_id: str) -> tuple[Path, str, int]:
    m = load_tgate_manifest()
    alf_env = m["environments"]["alfworld"]
    data_root = Path(alf_env["data_root"])
    by_slot = {str(s["slot_id"]): s for s in alf_env["slots"]}
    if slot_id not in by_slot:
        raise RuntimeError(f"SLOT_NOT_AUTHORIZED: alfworld slot_id={slot_id!r}")
    rec = by_slot[slot_id]
    gpath = data_root / rec["game_relpath"]
    if not gpath.is_file():
        raise RuntimeError(f"ALF_TGATE_GAMEFILE_MISSING: {gpath}")
    actual_sha = hashlib.sha256(gpath.read_bytes()).hexdigest()
    if actual_sha != rec["game_sha256"]:
        raise RuntimeError(f"ALF_TGATE_SHA_MISMATCH: {slot_id} expected={rec['game_sha256']} actual={actual_sha}")
    return gpath, str(rec["trial_id"]), int(rec["seed"])


def run_alfworld_t045_trial(
    *,
    slot_id: str,
    trial_id: str,
    seed: int,
    game_path: Path,
    arm: str,
    vllm: T043VLLMClient,
    decision_client: LocalClefDecisionClient,
    calibration_profile: Mapping[str, Any],
    m_max: int = FROZEN_M_MAX,
    capture_wire: bool = False,
) -> dict[str, Any]:
    controller = M04V23CleanController(
        arm=arm,
        decision_client=decision_client,
        calibration_profile=calibration_profile,
        m_max=m_max,
        capture_wire=capture_wire,
        slot_id=slot_id,
        parallel_microtree_regen=True,
    )

    t_start = time.perf_counter()
    engine = None
    sandbox_pool = ALFWorldSandboxProxyPool(game_path, max_workers=3)
    step_traces: list[dict[str, Any]] = []
    vllm_sum_req_sec = 0.0
    vllm_wall_sec = 0.0
    vllm_prompt_tokens = 0
    vllm_completion_tokens = 0
    vllm_calls_total = 0
    vllm_lock = threading.Lock()
    judge_sec = 0.0
    judge_unmasked_sec = 0.0
    sandbox_sec = 0.0
    attempts = 0
    outer_calls = 0
    won = False
    done = False
    error_info = None
    slot_status = "error"
    scored = False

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

    try:
        engine = t036_alf.alf.engine_for(game_path)
        if getattr(engine.unwrapped.request_infos, "policy_commands", False):
            raise RuntimeError("ALF_POLICY_COMMANDS_MUST_BE_DISABLED")
        state = engine.reset()
        done = bool(state.won)
        won = bool(state.won)
        applied_commands: list[str] = []

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": t036_alf.alf.PROMPT},
            {"role": "user", "content": json.dumps(t036_alf.alf.public(state), ensure_ascii=False)},
        ]

        while not done and attempts < 50 and outer_calls < 60:
            step_idx = outer_calls
            outer_calls += 1
            admissible = [c for c in list(state.admissible_commands) if c != "help"]
            cur_facts_sha = t036_alf._facts_digest(state)

            def _exec_gen(
                req_msgs: list[dict[str, Any]],
                tag: str,
                *,
                gen_idx: int = 0,
                tool_choice_override: str | Mapping[str, Any] | None = None,
            ) -> dict[str, Any]:
                nonlocal vllm_sum_req_sec, vllm_prompt_tokens, vllm_completion_tokens, vllm_calls_total
                step_seed = seed * 1009 + step_idx * 29 + gen_idx * 7
                t0 = time.perf_counter()
                out: dict[str, Any] | None = None
                try:
                    out = vllm.generate(
                        messages=req_msgs,
                        tools=t036_alf.alf.TOOLS,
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

            def _probe_one(act: dict[str, Any]) -> SandboxProbeOutcome:
                nonlocal sandbox_sec
                t0 = time.perf_counter()
                res = sandbox_pool.probe_one(
                    action=act,
                    applied_commands=applied_commands,
                    expected_facts_sha256=cur_facts_sha,
                    attempts_so_far=attempts,
                )
                sandbox_sec += time.perf_counter() - t0
                return res

            def _probe_batch(acts: Sequence[dict[str, Any]]) -> list[SandboxProbeOutcome]:
                nonlocal sandbox_sec
                t0 = time.perf_counter()
                res = sandbox_pool.probe_batch(
                    actions=acts,
                    applied_commands=applied_commands,
                    expected_facts_sha256=cur_facts_sha,
                    attempts_so_far=attempts,
                )
                sandbox_sec += time.perf_counter() - t0
                return res

            t_ctrl0 = time.perf_counter()
            try:
                step_out = controller.run_step(
                    env="alfworld",
                    step_idx=step_idx,
                    system_instructions=t036_alf.alf.PROMPT,
                    tools=t036_alf.alf.TOOLS,
                    messages=messages,
                    allowed_actions=admissible,
                    action_descriptions=None,
                    admissible_commands=admissible,
                    executor_generate_fn=_exec_gen,
                    sandbox_probe_fn=_probe_one,
                    sandbox_probe_batch_fn=_probe_batch,
                    alfworld_cmd_renderer=t036_alf._alf_cmd_renderer,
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
            _accum_step_timing(tr)
            tr["step_wall_sec"] = round(time.perf_counter() - t_ctrl0, 4)
            step_traces.append(tr)

            msg = deepcopy(step_out["chosen_response"]["message"])
            messages.append(msg)
            tcs = msg.get("tool_calls") or []
            if not tcs:
                break

            for tc in tcs:
                if done or attempts >= 50:
                    fb = {"status": "not_executed_episode_ended"}
                else:
                    attempts += 1
                    fn = tc["function"]
                    try:
                        args_d = (
                            json.loads(fn.get("arguments") or "{}")
                            if isinstance(fn.get("arguments"), str)
                            else dict(fn.get("arguments") or {})
                        )
                        cmd = t036_alf.alf.command_for(fn["name"], args_d)
                    except (ValueError, TypeError, json.JSONDecodeError) as exc:
                        fb = {"status": "tool_error", "error": str(exc)}
                    else:
                        legal = cmd in state.admissible_commands
                        state, _, step_done = engine.step(cmd)
                        applied_commands.append(cmd)
                        done = bool(step_done) or bool(state.won)
                        won = bool(state.won)
                        fb = t036_alf.alf.public(state)
                        fb["command"] = cmd
                        fb["legal"] = legal
                        fb["attempts"] = attempts
                        fb["won"] = won
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": str(tc.get("id") or "call_0"),
                        "name": str(tc["function"]["name"]),
                        "content": json.dumps(fb, ensure_ascii=False),
                    }
                )

        scored = True
        slot_status = "ok"
    except JudgeFatalAbort as jfa:
        slot_status = jfa.status
        error_info = f"{jfa.status}@{jfa.stage}: {jfa.error}"
        scored = False
        won = False
    except Exception as exc:
        slot_status = "model_contract_error" if _is_model_contract_error(exc) else "error"
        error_info = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-800:]}"
        scored = False
        won = False
    finally:
        sandbox_pool.close()
        if engine is not None:
            try:
                engine.close()
            except Exception:
                pass

    wall_sec = round(time.perf_counter() - t_start, 3)
    judge_http_calls = sum(
        1
        for t in step_traces
        for jc in (t.get("judge_calls") or [])
        if int(jc.get("batched_call_index") or 0) == 0
    )
    return {
        "env": "alfworld",
        "slot_id": slot_id,
        "trial_id": trial_id,
        "seed": seed,
        "arm": arm,
        "enable_thinking": False,
        "judge_slug": decision_client.model_slug,
        "judge_family": decision_client.model_family,
        "pinned_vllm_endpoint": f"{vllm._endpoint()[0]}:{vllm._endpoint()[1]}",
        "status": slot_status,
        "scored": scored,
        "task_success": bool(won) if scored else False,
        "won": bool(won) if scored else False,
        "attempts": attempts,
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
            "vllm_reasoning_tokens": 0,
            "vllm_reasoning_chars": 0,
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
    ap = argparse.ArgumentParser(description="Run one ALFWorld slot under T-045 M04-v2.3 Clean (local Clef-27B)")
    ap.add_argument("--slot-id", required=True)
    ap.add_argument("--trial-id", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--arm", required=True, choices=T045_ARMS)
    ap.add_argument("--vllm-urls", required=True)
    ap.add_argument("--pinned-gpu-idx", type=int, default=0)
    ap.add_argument("--judge-url", required=True)
    ap.add_argument("--calibration-json", type=Path, default=EXP_DIR / "t045_clef27b_calibrated_profile.json")
    ap.add_argument("--m-max", type=int, default=FROZEN_M_MAX)
    ap.add_argument("--capture-wire", action="store_true")
    ap.add_argument("--allow-tdev", action="store_true")
    ap.add_argument("--allow-tgate", action="store_true")
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    verify_frozen_assets(require_arena_dataset=False)
    if args.m_max != FROZEN_M_MAX:
        raise RuntimeError(f"FROZEN_M_MAX_VIOLATION: expected {FROZEN_M_MAX}, got {args.m_max}")
    if args.allow_tdev == args.allow_tgate:
        raise ValueError("Specify exactly one of --allow-tdev or --allow-tgate")

    if args.allow_tgate:
        validate_alfworld_tgate_arm(args.arm)
        gpath, trial_id, seed = _resolve_verified_tgate_game_path(args.slot_id)
    else:
        tdev_units = load_verified_tdev_90_units()
        allowed_trials = set(tdev_units["alfworld"])
        trial_id = args.trial_id or args.slot_id.split("__", 1)[0]
        if trial_id not in allowed_trials:
            raise RuntimeError(f"SLOT_NOT_AUTHORIZED: alfworld T_dev trial_id={trial_id!r}")
        seed = int(args.seed if args.seed is not None else 1)
        gpath = t036_alf._resolve_verified_tdev_game_path(trial_id)

    urls = [u.strip() for u in args.vllm_urls.split(",") if u.strip()]
    vllm = T043VLLMClient(urls, pinned_endpoint_idx=args.pinned_gpu_idx, enable_thinking=False)
    client = LocalClefDecisionClient(args.judge_url)
    if client.model_slug != FROZEN_JUDGE_SLUG:
        raise RuntimeError(f"FROZEN_JUDGE_VIOLATION: {client.model_slug}")
    cal_prof, cal_sha = load_verified_t045_profile(args.calibration_json)

    res = run_alfworld_t045_trial(
        slot_id=args.slot_id,
        trial_id=trial_id,
        seed=seed,
        game_path=gpath,
        arm=args.arm,
        vllm=vllm,
        decision_client=client,
        calibration_profile=cal_prof,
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
