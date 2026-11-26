#!/usr/bin/env python3
"""Official ALFWorld online episode runner for T-036 M04 Harness.

Runs inside `ALFWORLD_PYTHON` (`experiments/exp-20261031-toas-m9-m13/artifacts/venv/bin/python`).
- Enforces 0% T_gate contact against `m05_split_manifest.json` + SHA-256 verification of `game.tw-pddl`.
- Strictly runs with `policy_commands=False` (never reads oracle).
- Uses isolated `alfworld_sandbox_worker.py` child process for 1-step cloned microtree probes,
  preserving FULL public `{had_error, obs_text=real feedback, won=bool(state.won), action_sig}`
  (ZERO hardcoded `won=False`!).
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from typing import Any, Mapping

EXP_DIR = Path(__file__).resolve().parent
WORKTREE_ROOT = EXP_DIR.parents[1]
MAIN_REPO_ROOT = Path(os.environ.get("FYP_REPO_ROOT", str(Path(__file__).resolve().parents[2])))
for _p in (str(WORKTREE_ROOT / "src"), str(EXP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from benchmark_probe import alfworld_direct as alf  # type: ignore  # noqa: E402
from benchmark_probe.on_demand import digest  # type: ignore  # noqa: E402

from decision_client import LocalDecisionHTTPClient  # noqa: E402
from m04_core import (  # noqa: E402
    M04HarnessController,
    SandboxProbeOutcome,
    VALID_ARMS,
    canonical_action_signature,
)
from vllm_executor_client import VLLMExecutorClient  # noqa: E402


SPLIT_MANIFEST_PATH = MAIN_REPO_ROOT / "experiments/exp-20261122-m05-stage0/manifests/m05_split_manifest.json"
ALF_PLAN_PATH = MAIN_REPO_ROOT / "experiments/exp-20261117-overnight-e2r/cohorts/alfworld_unseen_s2/plan.json"
SANDBOX_WORKER_SCRIPT = MAIN_REPO_ROOT / "experiments/exp-20261117-overnight-e2r/alfworld_sandbox_worker.py"


def _facts_digest(state: Any) -> str:
    return digest(sorted(str(f) for f in state["_facts"]))


def _resolve_verified_tdev_game_path(trial_id: str) -> Path:
    split_m = json.loads(SPLIT_MANIFEST_PATH.read_text(encoding="utf-8"))
    alf_m = split_m["environments"]["alfworld"]
    allowed_trials = set(alf_m["t_dev_24_trials"]) | set(alf_m.get("t_demo_teacher_8_trials") or []) | set(alf_m.get("t_demo_reserved_trials") or [])
    if trial_id not in allowed_trials:
        raise RuntimeError(f"TGATE_GUARD_BLOCKED: ALFWorld trial_id={trial_id!r} is NOT in T_dev!")
    expected_sha = alf_m["dev_gamefile_sha256_by_trial"][trial_id]
    plan = json.loads(ALF_PLAN_PATH.read_text(encoding="utf-8"))
    rel = plan["task_relpaths"][trial_id]
    gpath = Path(plan["data_root"]) / rel
    actual_sha = hashlib.sha256(gpath.read_bytes()).hexdigest()
    if actual_sha != expected_sha:
        raise RuntimeError(f"ALF_GAMEFILE_SHA_MISMATCH: {trial_id} expected={expected_sha} actual={actual_sha}")
    return gpath


def _alf_cmd_renderer(tool_name: str, args: Mapping[str, Any]) -> str:
    try:
        return str(alf.command_for(tool_name, dict(args)))
    except Exception:
        return f"{tool_name}({json.dumps(dict(args), sort_keys=True, ensure_ascii=False)})"


class ALFWorldSandboxProxy:
    """Persistent OS-isolated ALFWorld clone worker for 1-step microtree probes."""

    def __init__(self, game_path: Path) -> None:
        self.game_path = game_path
        self.proc: subprocess.Popen[str] | None = None

    def _ensure_started(self) -> subprocess.Popen[str]:
        if self.proc is not None and self.proc.poll() is None:
            return self.proc
        self.proc = subprocess.Popen(
            [sys.executable, "-u", str(SANDBOX_WORKER_SCRIPT), str(self.game_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        assert self.proc.stdout is not None
        ready_line = self.proc.stdout.readline()
        if not ready_line:
            raise RuntimeError("ALFWorld sandbox worker exited before ready")
        obj = json.loads(ready_line)
        if not obj.get("ready"):
            raise RuntimeError(f"ALFWorld sandbox worker init failed: {obj}")
        return self.proc

    def probe_action(
        self,
        *,
        action: dict[str, Any],
        applied_commands: list[str],
        expected_facts_sha256: str,
        attempts_so_far: int,
    ) -> SandboxProbeOutcome:
        sig = canonical_action_signature(action, env="alfworld")
        if action.get("kind") != "tool_call":
            reply_txt = str(action.get("content") or "").strip()
            return SandboxProbeOutcome(
                had_error=False,
                obs_text=f"[Direct Reply to User — no tool executed]\n{reply_txt or '(empty)'}",
                won=False,
                action_sig=sig,
                is_direct_reply=True,
            )

        tcs = action.get("all_tool_calls") or [
            {
                "id": "probe_0",
                "type": "function",
                "function": {
                    "name": str(action.get("tool_name") or ""),
                    "arguments": json.dumps(action.get("arguments") or {}, ensure_ascii=False),
                },
            }
        ]
        proc = self._ensure_started()
        assert proc.stdin is not None and proc.stdout is not None
        req = {
            "applied_commands": list(applied_commands),
            "expected_facts_sha256": expected_facts_sha256,
            "attempts_so_far": int(attempts_so_far),
            "steps": [tcs],
        }
        proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
        proc.stdin.flush()
        resp_line = proc.stdout.readline()
        if not resp_line:
            raise RuntimeError("ALFWorld sandbox worker closed unexpectedly")
        res = json.loads(resp_line)
        if not res.get("ok"):
            return SandboxProbeOutcome(
                had_error=True,
                obs_text=f"[Sandbox Worker Error] {res.get('error')}",
                won=False,
                action_sig=sig,
                is_direct_reply=False,
            )
        sr0 = res["step_results"][0]
        if not isinstance(sr0.get("won"), bool):
            raise RuntimeError(f"ALF_SANDBOX_MISSING_AUTHORITATIVE_WON: {sr0!r}")
        worker_won = sr0["won"]
        raw_outputs = sr0.get("outputs") or []
        pretty_obs_parts: list[str] = []
        obs_won_flags: list[bool] = []
        for raw_o in raw_outputs:
            try:
                parsed = json.loads(raw_o)
                fb = str(parsed.get("feedback") or parsed.get("error") or raw_o).strip()
                if isinstance(parsed.get("won"), bool):
                    obs_won_flags.append(bool(parsed["won"]))
                    if parsed["won"] is True:
                        fb = fb + "\nTask status: WON"
                pretty_obs_parts.append(fb)
            except Exception:
                pretty_obs_parts.append(str(raw_o))
        if obs_won_flags and any(obs_won_flags) != worker_won:
            raise RuntimeError(
                f"ALF_SANDBOX_WON_CONFLICT: observation won flags={obs_won_flags} disagree with authoritative step won={worker_won}"
            )
        obs_text = "\n\n".join(pretty_obs_parts) if pretty_obs_parts else "(empty feedback)"
        return SandboxProbeOutcome(
            had_error=bool(sr0.get("had_error")),
            obs_text=obs_text,
            won=worker_won,
            action_sig=sig,
            is_direct_reply=False,
        )

    def close(self) -> None:
        if self.proc is not None:
            try:
                if self.proc.poll() is None and self.proc.stdin is not None:
                    self.proc.stdin.write(json.dumps({"cmd": "close"}) + "\n")
                    self.proc.stdin.flush()
                    self.proc.wait(timeout=3)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
            self.proc = None


def run_alfworld_trial(
    *,
    trial_id: str,
    seed: int,
    arm: str,
    vllm: VLLMExecutorClient,
    decision_client: LocalDecisionHTTPClient | None,
    calibration_profile: Mapping[str, Any] | None,
    m_max: int = 3,
    capture_wire: bool = False,
) -> dict[str, Any]:
    game_path = _resolve_verified_tdev_game_path(trial_id)
    controller = M04HarnessController(
        arm=arm,
        decision_client=decision_client,
        calibration_profile=calibration_profile,
        m_max=m_max,
        capture_wire=capture_wire,
    )

    t_start = time.perf_counter()
    engine = None
    sandbox_proxy = ALFWorldSandboxProxy(game_path)
    step_traces: list[dict[str, Any]] = []
    vllm_sec = 0.0
    judge_sec = 0.0
    sandbox_sec = 0.0
    attempts = 0
    outer_calls = 0
    won = False
    done = False
    error_info = None

    try:
        engine = alf.engine_for(game_path)
        if getattr(engine.unwrapped.request_infos, "policy_commands", False):
            raise RuntimeError("ALF_POLICY_COMMANDS_MUST_BE_DISABLED")
        state = engine.reset()
        done = bool(state.won)
        won = bool(state.won)
        applied_commands: list[str] = []

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": alf.PROMPT},
            {"role": "user", "content": json.dumps(alf.public(state), ensure_ascii=False)},
        ]

        while not done and attempts < 50 and outer_calls < 60:
            step_idx = outer_calls
            outer_calls += 1
            admissible = [c for c in list(state.admissible_commands) if c != "help"]
            cur_facts_sha = _facts_digest(state)
            gen_counter = 0

            def _exec_gen(req_msgs: list[dict[str, Any]], tag: str) -> dict[str, Any]:
                nonlocal gen_counter, vllm_sec
                step_seed = seed * 1009 + step_idx * 29 + gen_counter * 7
                gen_counter += 1
                t0 = time.perf_counter()
                out = vllm.generate(messages=req_msgs, tools=alf.TOOLS, seed=step_seed, capture_wire=capture_wire)
                vllm_sec += time.perf_counter() - t0
                return out

            def _probe(act: dict[str, Any]) -> SandboxProbeOutcome:
                nonlocal sandbox_sec
                t0 = time.perf_counter()
                res = sandbox_proxy.probe_action(
                    action=act,
                    applied_commands=applied_commands,
                    expected_facts_sha256=cur_facts_sha,
                    attempts_so_far=attempts,
                )
                sandbox_sec += time.perf_counter() - t0
                return res

            t_ctrl0 = time.perf_counter()
            step_out = controller.run_step(
                env="alfworld",
                system_instructions=alf.PROMPT,
                tools=alf.TOOLS,
                messages=messages,
                allowed_actions=admissible,
                action_descriptions=None,
                admissible_commands=admissible,
                executor_generate_fn=_exec_gen,
                sandbox_probe_fn=_probe,
                alfworld_cmd_renderer=_alf_cmd_renderer,
            )
            tr = step_out["trace"]
            tr["step_idx"] = step_idx
            j_ms = sum(float(jc.get("latency_ms") or 0.0) for jc in tr.get("judge_calls") or [])
            judge_sec += j_ms / 1000.0
            tr["step_wall_sec"] = round(time.perf_counter() - t_ctrl0, 4)
            step_traces.append(tr)

            msg = deepcopy(step_out["chosen_response"]["message"])
            messages.append(msg)
            tcs = msg.get("tool_calls") or []
            if not tcs:
                # Direct stop message ends episode per official alfworld_direct loop
                break

            for tc in tcs:
                if done or attempts >= 50:
                    fb = {"status": "not_executed_episode_ended"}
                else:
                    attempts += 1
                    fn = tc["function"]
                    try:
                        args_d = json.loads(fn.get("arguments") or "{}") if isinstance(fn.get("arguments"), str) else dict(fn.get("arguments") or {})
                        cmd = alf.command_for(fn["name"], args_d)
                    except (ValueError, TypeError, json.JSONDecodeError) as exc:
                        fb = {"status": "tool_error", "error": str(exc)}
                    else:
                        legal = cmd in state.admissible_commands
                        state, _, step_done = engine.step(cmd)
                        applied_commands.append(cmd)
                        done = bool(step_done) or bool(state.won)
                        won = bool(state.won)
                        fb = dict(alf.public(state), status="applied" if legal else "tool_error")
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "name": tc["function"]["name"],
                        "content": json.dumps(fb, ensure_ascii=False),
                    }
                )
    except Exception as exc:
        error_info = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-800:]}"
    finally:
        sandbox_proxy.close()
        if engine is not None:
            try:
                alf.close_engine(engine)
            except Exception:
                pass

    wall_sec = round(time.perf_counter() - t_start, 3)
    return {
        "env": "alfworld",
        "slot_id": f"{trial_id}__s{seed}",
        "trial_id": trial_id,
        "seed": seed,
        "arm": arm,
        "judge_slug": decision_client.model_slug if decision_client else "none",
        "status": "ok" if error_info is None else "error",
        "scored": error_info is None,
        "task_success": bool(won) if error_info is None else False,
        "attempts": attempts,
        "steps": outer_calls,
        "error": error_info,
        "interventions": sum(1 for t in step_traces if t.get("intervened")),
        "judge_calls_total": sum(len(t.get("judge_calls") or []) for t in step_traces),
        "sandbox_probes_total": sum(len(t.get("sandbox_probes") or []) for t in step_traces),
        "timing": {
            "wall_sec": wall_sec,
            "vllm_sec": round(vllm_sec, 3),
            "judge_sec": round(judge_sec, 3),
            "sandbox_sec": round(sandbox_sec, 3),
        },
        "step_traces": step_traces,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Run one ALFWorld T_dev trial under T-036 M04 Harness")
    ap.add_argument("--trial-id", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--arm", required=True, choices=VALID_ARMS)
    ap.add_argument("--vllm-urls", required=True)
    ap.add_argument("--judge-url", default=None)
    ap.add_argument("--judge-slug", default="cloudflare-clef-27b")
    ap.add_argument("--calibration-json", type=Path, default=EXP_DIR / "calibrated_routing_profiles.json")
    ap.add_argument("--m-max", type=int, default=3)
    ap.add_argument("--capture-wire", action="store_true")
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    vllm = VLLMExecutorClient([u.strip() for u in args.vllm_urls.split(",") if u.strip()])
    client = None
    cal_prof = None
    if args.arm != "N0":
        if not args.judge_url:
            raise ValueError("--judge-url is required for non-N0 arms")
        client = LocalDecisionHTTPClient(args.judge_url, model_slug=args.judge_slug)
        cal_all = json.loads(args.calibration_json.read_text(encoding="utf-8"))
        cal_prof = cal_all["models"][args.judge_slug]

    res = run_alfworld_trial(
        trial_id=args.trial_id,
        seed=args.seed,
        arm=args.arm,
        vllm=vllm,
        decision_client=client,
        calibration_profile=cal_prof,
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
