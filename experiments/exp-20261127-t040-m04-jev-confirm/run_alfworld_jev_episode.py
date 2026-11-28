#!/usr/bin/env python3
"""T-040 ALFWorld T_gate (or T_dev pilot/wire) episode runner under accelerated Jev-1.14 M04.

Strictly implements S1.5 approved_design_spec.md §2, §3 & §5:
- Sticky GPU affinity + HTTP/1.1 Keep-Alive (`StickyVLLMExecutorClient`).
- Zero-drift accelerated controller (`M04AccelController`: parallel microtree regen with
  deterministic pre-assigned seeds, A1 L2A fan-out, and parallel ALFWorld sandbox probes).
- `ALFWorldSandboxProxyPool`: lazily maintains up to 3 independent `ALFWorldSandboxProxy(game_path)`
  child workers per episode so 2-3 microtree branches probe concurrently, each verifying
  `expected_facts_sha256` and authoritative `won`, returning outcomes in exact canonical branch order.
- Any TypeSafe `unknown_hold` or non-retryable `judge_error` aborts ONLY this slot cleanly as
  `status="unknown_hold"` or `status="judge_error"`, `scored=False`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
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
for _p in (str(WORKTREE_ROOT / "src"), str(EXP_DIR), str(T036_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_alfworld_episode as t036_alf  # type: ignore  # noqa: E402
from m04_core import SandboxProbeOutcome  # type: ignore  # noqa: E402
from m04_core_accel import JudgeFatalAbort, M04AccelController  # noqa: E402
from t040_frozen_guard import (  # noqa: E402
    FROZEN_JUDGE_SLUG,
    FROZEN_M_MAX,
    T040_VALID_ARMS,
    load_tgate_manifest,
    load_verified_jev_calibration_profile,
    verify_frozen_assets,
)
from typesafe_jev_gateway import GatewayJevDecisionClient  # noqa: E402
from vllm_sticky_client import StickyVLLMExecutorClient  # noqa: E402


class ALFWorldSandboxProxyPool:
    """Lazy pool of up to `max_workers` independent ALFWorldSandboxProxy subprocesses for one episode."""

    def __init__(self, game_path: Path, *, max_workers: int = 3) -> None:
        self.game_path = Path(game_path)
        self.max_workers = max(1, int(max_workers))
        self._proxies: list[t036_alf.ALFWorldSandboxProxy] = []

    def _ensure_count(self, needed: int) -> None:
        target = min(self.max_workers, max(1, needed))
        while len(self._proxies) < target:
            self._proxies.append(t036_alf.ALFWorldSandboxProxy(self.game_path))

    def probe_one(
        self,
        *,
        action: Mapping[str, Any],
        applied_commands: Sequence[str],
        expected_facts_sha256: str,
        attempts_so_far: int,
    ) -> SandboxProbeOutcome:
        self._ensure_count(1)
        return self._proxies[0].probe_action(
            action=action,
            applied_commands=applied_commands,
            expected_facts_sha256=expected_facts_sha256,
            attempts_so_far=attempts_so_far,
        )

    def probe_batch(
        self,
        *,
        actions: Sequence[Mapping[str, Any]],
        applied_commands: Sequence[str],
        expected_facts_sha256: str,
        attempts_so_far: int,
    ) -> list[SandboxProbeOutcome]:
        if not actions:
            return []
        if len(actions) == 1:
            return [
                self.probe_one(
                    action=actions[0],
                    applied_commands=applied_commands,
                    expected_facts_sha256=expected_facts_sha256,
                    attempts_so_far=attempts_so_far,
                )
            ]
        self._ensure_count(len(actions))
        # Assign each proxy a disjoint subset of actions (<= 3 branches -> 1-to-1 parallel)
        n_workers = min(len(self._proxies), len(actions))
        cmds_tuple = tuple(applied_commands)
        out: list[SandboxProbeOutcome | None] = [None] * len(actions)

        def _worker_run(worker_idx: int, indices: list[int]) -> list[tuple[int, SandboxProbeOutcome]]:
            px = self._proxies[worker_idx]
            res_list: list[tuple[int, SandboxProbeOutcome]] = []
            for idx in indices:
                r = px.probe_action(
                    action=actions[idx],
                    applied_commands=cmds_tuple,
                    expected_facts_sha256=expected_facts_sha256,
                    attempts_so_far=attempts_so_far,
                )
                res_list.append((idx, r))
            return res_list

        buckets: list[list[int]] = [[] for _ in range(n_workers)]
        for idx in range(len(actions)):
            buckets[idx % n_workers].append(idx)

        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            futs = [pool.submit(_worker_run, wi, idxs) for wi, idxs in enumerate(buckets) if idxs]
            for fut in futs:
                for idx, r in fut.result():
                    out[idx] = r

        return [r for r in out if r is not None]

    def close(self) -> None:
        for px in self._proxies:
            try:
                px.close()
            except Exception:
                pass
        self._proxies.clear()


def _resolve_verified_tgate_game_path(slot_id: str) -> tuple[Path, str, int]:
    m = load_tgate_manifest()
    alf_env = m["environments"]["alfworld"]
    data_root = Path(alf_env["data_root"])
    by_slot = {s["slot_id"]: s for s in alf_env["slots"]}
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


def run_alfworld_jev_trial(
    *,
    slot_id: str,
    trial_id: str,
    seed: int,
    game_path: Path,
    arm: str,
    vllm: StickyVLLMExecutorClient,
    decision_client: Any | None,
    calibration_profile: Mapping[str, Any] | None,
    m_max: int = FROZEN_M_MAX,
    capture_wire: bool = False,
) -> dict[str, Any]:
    controller = M04AccelController(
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
    vllm_lock = threading.Lock()
    judge_sec = 0.0
    sandbox_sec = 0.0
    attempts = 0
    outer_calls = 0
    won = False
    done = False
    error_info = None
    slot_status = "error"
    scored = False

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

            def _exec_gen(req_msgs: list[dict[str, Any]], tag: str, *, gen_idx: int = 0) -> dict[str, Any]:
                nonlocal vllm_sum_req_sec
                step_seed = seed * 1009 + step_idx * 29 + gen_idx * 7
                t0 = time.perf_counter()
                out = vllm.generate(
                    messages=req_msgs, tools=t036_alf.alf.TOOLS, seed=step_seed, capture_wire=capture_wire
                )
                dt = time.perf_counter() - t0
                with vllm_lock:
                    vllm_sum_req_sec += dt
                return out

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
                tr["step_wall_sec"] = round(time.perf_counter() - t_ctrl0, 4)
                vllm_wall_sec += float(tr.get("draft_a0_wall_sec") or 0.0) + float(tr.get("regen_wall_sec") or 0.0)
                j_ms = sum(
                    float(jc.get("latency_ms") or 0.0)
                    for jc in (tr.get("judge_calls") or [])
                    if int(jc.get("batched_call_index") or 0) == 0
                )
                judge_sec += j_ms / 1000.0
                step_traces.append(tr)
                raise

            tr = step_out["trace"]
            vllm_wall_sec += float(tr.get("draft_a0_wall_sec") or 0.0) + float(tr.get("regen_wall_sec") or 0.0)
            j_ms = sum(
                float(jc.get("latency_ms") or 0.0)
                for jc in (tr.get("judge_calls") or [])
                if int(jc.get("batched_call_index") or 0) == 0
            )
            judge_sec += j_ms / 1000.0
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
        slot_status = jfa.status  # "unknown_hold" | "judge_error"
        error_info = f"{jfa.status}@{jfa.stage}: {jfa.error}"
        scored = False
        won = False
    except Exception as exc:
        slot_status = "error"
        error_info = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-800:]}"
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
        "judge_slug": decision_client.model_slug if decision_client else "none",
        "pinned_vllm_endpoint": f"{vllm._endpoint()[0]}:{vllm._endpoint()[1]}",
        "status": slot_status,
        "scored": scored,
        "task_success": bool(won) if scored else False,
        "won": bool(won) if scored else False,
        "attempts": attempts,
        "error": error_info,
        "steps": outer_calls,
        "interventions": sum(1 for t in step_traces if t.get("intervened")),
        "judge_calls_total": sum(len(t.get("judge_calls") or []) for t in step_traces),
        "judge_http_calls_total": judge_http_calls,
        "sandbox_probes_total": sum(len(t.get("sandbox_probes") or []) for t in step_traces),
        "timing": {
            "wall_sec": wall_sec,
            "vllm_sec": round(vllm_wall_sec, 3),
            "vllm_sum_req_sec": round(vllm_sum_req_sec, 3),
            "judge_sec": round(judge_sec, 3),
            "sandbox_sec": round(sandbox_sec, 3),
        },
        "step_traces": step_traces,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Run one ALFWorld slot under T-040 accelerated Jev-1.14 M04")
    ap.add_argument("--slot-id", required=True)
    ap.add_argument("--trial-id", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--arm", required=True, choices=T040_VALID_ARMS)
    ap.add_argument("--vllm-urls", required=True)
    ap.add_argument("--pinned-gpu-idx", type=int, default=0)
    ap.add_argument("--judge-url", default=None)
    ap.add_argument("--judge-slug", default=FROZEN_JUDGE_SLUG)
    ap.add_argument("--calibration-json", type=Path, default=EXP_DIR / "t040_jev_calibrated_profile.json")
    ap.add_argument("--m-max", type=int, default=FROZEN_M_MAX)
    ap.add_argument("--capture-wire", action="store_true")
    ap.add_argument("--allow-tdev", action="store_true")
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    verify_frozen_assets(require_arena_dataset=True)
    if args.m_max != FROZEN_M_MAX:
        raise RuntimeError(f"FROZEN_M_MAX_VIOLATION: expected {FROZEN_M_MAX}, got {args.m_max}")
    if args.arm != "N0" and args.judge_slug != FROZEN_JUDGE_SLUG:
        raise RuntimeError(f"FROZEN_JUDGE_VIOLATION: expected {FROZEN_JUDGE_SLUG}, got {args.judge_slug}")

    vllm = StickyVLLMExecutorClient(
        [u.strip() for u in args.vllm_urls.split(",") if u.strip()],
        pinned_endpoint_idx=args.pinned_gpu_idx,
    )
    client = None
    cal_prof = None
    cal_sha = "none"
    if args.arm != "N0":
        if not args.judge_url:
            raise ValueError("--judge-url is required for non-N0 arms")
        client = GatewayJevDecisionClient(args.judge_url)
        cal_prof, cal_sha = load_verified_jev_calibration_profile(
            args.calibration_json, judge_slug=args.judge_slug
        )

    if args.allow_tdev:
        trial_id = args.trial_id or args.slot_id.split("__", 1)[0]
        seed = int(args.seed if args.seed is not None else 1)
        gpath = t036_alf._resolve_verified_tdev_game_path(trial_id)
    else:
        gpath, trial_id, seed = _resolve_verified_tgate_game_path(args.slot_id)

    res = run_alfworld_jev_trial(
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
