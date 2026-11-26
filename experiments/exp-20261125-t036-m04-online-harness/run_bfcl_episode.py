#!/usr/bin/env python3
"""Official BFCL Multi-Turn online episode runner for T-036 M04 Harness.

Runs inside `BFCL_PYTHON` (`experiments/exp-20261030-t-cross-benchmark/artifacts/venv312/bin/python`).
- Enforces 0% T_gate contact against `m05_split_manifest.json`.
- Runs official `bfcl_eval` `handler.inference` + official `scorer` under isolated tool instances.
- Cloned-sandbox 1-step microtree probes deep-copy the live tool instance namespace + `HybridClockTape`
  and return FULL public `{had_error, obs_text, won=False, action_sig, is_direct_reply}` without
  mutating live state.
"""

from __future__ import annotations

import argparse
import ast
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import traceback
from typing import Any, Mapping, Sequence

EXP_DIR = Path(__file__).resolve().parent
WORKTREE_ROOT = EXP_DIR.parents[1]
MAIN_REPO_ROOT = Path(os.environ.get("FYP_REPO_ROOT", str(Path(__file__).resolve().parents[2])))
for _p in (str(WORKTREE_ROOT / "src"), str(EXP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from benchmark_probe import bfcl_round_probe as b  # type: ignore  # noqa: E402
from benchmark_probe.bfcl_instance_isolation import clone_function, install as install_isolated_scope  # type: ignore  # noqa: E402

from decision_client import LocalDecisionHTTPClient  # noqa: E402
from m04_core import (  # noqa: E402
    M04HarnessController,
    SandboxProbeOutcome,
    VALID_ARMS,
    canonical_action_signature,
)
from vllm_executor_client import VLLMExecutorClient  # noqa: E402


def has_tool_error_str(raw: str) -> bool:
    s = (raw or "").strip()
    if not s:
        return False
    low = s.lower()
    err_prefixes = (
        "error:",
        "error during execution:",
        "traceback",
        "valueerror",
        "keyerror",
        "typeerror",
        "attributeerror",
        "runtimeerror",
        "filenotfounderror",
        "indexerror",
        "zerodivisionerror",
        "permissionerror",
        "oserror",
        "assertionerror",
        "nameerror",
        "syntaxerror",
    )
    if low.startswith(err_prefixes):
        return True
    if s.startswith("{"):
        obj: Any = None
        try:
            obj = json.loads(s)
        except Exception:
            try:
                obj = ast.literal_eval(s)
            except Exception:
                obj = None
        if isinstance(obj, dict) and (obj.get("error") or obj.get("tool_error") or obj.get("ok") is False):
            return True
    return False


class HybridClockTape:
    def __init__(self, prefix_records: list[dict[str, Any]] | None = None) -> None:
        self.prefix_records = deepcopy(prefix_records or [])
        self.records: list[dict[str, Any]] = []
        self.position = 0
        self.replay_limit = len(self.prefix_records)
        self.live_unlocked = True

    def snapshot_state(self) -> dict[str, Any]:
        return {
            "records": deepcopy(self.records),
            "position": self.position,
            "replay_limit": self.replay_limit,
            "live_unlocked": self.live_unlocked,
        }

    def restore_state(self, snap: dict[str, Any]) -> None:
        self.records = deepcopy(snap["records"])
        self.position = int(snap["position"])
        self.replay_limit = int(snap["replay_limit"])
        self.live_unlocked = bool(snap["live_unlocked"])

    def switch_to_sandbox_live(self) -> None:
        self.live_unlocked = True

    def read(self, method: str, tz: Any = None) -> datetime:
        if self.position < self.replay_limit:
            expected = self.prefix_records[self.position]
            val = datetime.fromisoformat(expected["value"])
            self.records.append({"method": method, "value": expected["value"], "replayed": True})
        else:
            val = datetime(2026, 10, 29, 12, 0, 0)
            self.records.append({"method": method, "value": val.isoformat(), "replayed": False})
        self.position += 1
        return val

    @contextmanager
    def installed(self):
        from bfcl_eval.eval_checker.multi_turn_eval.func_source_code import (  # type: ignore
            gorilla_file_system,
            travel_booking,
        )

        tape = self

        class TapedDatetime(datetime):
            @classmethod
            def now(cls, tz=None):
                return tape.read("now", tz)

            @classmethod
            def today(cls):
                return tape.read("today")

        orig_mod, orig_cls = gorilla_file_system.datetime, travel_booking.datetime

        class DateModule:
            datetime = TapedDatetime

            def __getattr__(self, name: str) -> Any:
                return getattr(orig_mod, name)

        gorilla_file_system.datetime, travel_booking.datetime = DateModule(), TapedDatetime
        try:
            yield
        finally:
            gorilla_file_system.datetime, travel_booking.datetime = orig_mod, orig_cls


def format_bfcl_call_strings(calls: list[dict[str, Any]], allowed_tools: set[str]) -> list[str]:
    from bfcl_eval.model_handler.utils import convert_to_function_call  # type: ignore

    decoded_dicts = []
    for tc in calls:
        fn_obj = tc.get("function") if isinstance(tc.get("function"), dict) else tc
        fn = str((fn_obj or {}).get("name") or "")
        if not fn or fn not in allowed_tools:
            raise ValueError(f"Unavailable tool: {fn}")
        raw_args = (fn_obj or {}).get("arguments", "{}")
        args = json.loads(raw_args) if isinstance(raw_args, str) else deepcopy(raw_args)
        if not isinstance(args, dict):
            raise ValueError("Arguments must be JSON object")
        decoded_dicts.append({fn: args})
    return convert_to_function_call(decoded_dicts)


BFCL_UPSTREAM = str(MAIN_REPO_ROOT / "data/raw/bfcl-upstream-20261021")
SPLIT_MANIFEST_PATH = MAIN_REPO_ROOT / "experiments/exp-20261122-m05-stage0/manifests/m05_split_manifest.json"


def _load_allowed_bfcl_tdev_slots() -> set[str]:
    m = json.loads(SPLIT_MANIFEST_PATH.read_text(encoding="utf-8"))
    bf = m["environments"]["bfcl"]
    return set(bf["t_dev_seed_slots_66"]) | set(bf.get("t_demo_teacher_6_slots") or [])


def _parse_slot_id(slot_id: str) -> tuple[str, int, str]:
    # e.g. multi_turn_base__s1__multi_turn_base_100
    parts = slot_id.split("__")
    if len(parts) != 3 or not parts[1].startswith("s"):
        raise ValueError(f"Unexpected BFCL slot_id: {slot_id!r}")
    return parts[0], int(parts[1][1:]), parts[2]


def _extract_tool_names_and_descs(tools: Sequence[Mapping[str, Any]]) -> tuple[list[str], dict[str, str]]:
    names: list[str] = []
    descs: dict[str, str] = {}
    for t in tools:
        fn = t.get("function") if isinstance(t.get("function"), Mapping) else t
        name = str(fn.get("name") or "").strip()
        if name and name not in descs:
            names.append(name)
            descs[name] = str(fn.get("description") or "").strip()
    return names, descs


def _probe_bfcl_action_cloned(
    *,
    action: dict[str, Any],
    live_scope: Any,
    entry: Mapping[str, Any],
    model_name_underline: str,
    allowed_tools: set[str],
    clock_tape: HybridClockTape,
) -> SandboxProbeOutcome:
    sig = canonical_action_signature(action, env="bfcl")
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
    clk_snap = clock_tape.snapshot_state()
    clock_tape.switch_to_sandbox_live()
    try:
        cloned_ns = {
            k: (deepcopy(v) if k.endswith("_instance") else v)
            for k, v in live_scope.namespace.items()
        }
        cloned_exec = clone_function(live_scope.execute, cloned_ns)
        call_strs = format_bfcl_call_strings(tcs, allowed_tools)
        category = str(entry["id"]).rsplit("_", 1)[0]
        exec_results, _ = cloned_exec(
            call_strs,
            deepcopy(entry.get("initial_config", {})),
            entry["involved_classes"],
            model_name_underline,
            entry["id"],
            long_context=("long_context" in category or "composite" in category),
            is_evaL_run=False,
        )
        outputs = [str(r) for r in exec_results]
        had_err = any(has_tool_error_str(o) for o in outputs)
        obs_text = "\n\n".join(outputs) if outputs else "(empty tool output)"
        return SandboxProbeOutcome(
            had_error=had_err,
            obs_text=obs_text,
            won=False,
            action_sig=sig,
            is_direct_reply=False,
        )
    except Exception as exc:
        return SandboxProbeOutcome(
            had_error=True,
            obs_text=f"[Sandbox Execution Exception] {type(exc).__name__}: {str(exc)[:300]}",
            won=False,
            action_sig=sig,
            is_direct_reply=False,
        )
    finally:
        clock_tape.restore_state(clk_snap)


def run_bfcl_slot(
    *,
    slot_id: str,
    arm: str,
    vllm: VLLMExecutorClient,
    decision_client: LocalDecisionHTTPClient | None,
    calibration_profile: Mapping[str, Any] | None,
    m_max: int = 3,
    capture_wire: bool = False,
) -> dict[str, Any]:
    allowed_slots = _load_allowed_bfcl_tdev_slots()
    if slot_id not in allowed_slots:
        raise RuntimeError(f"TGATE_GUARD_BLOCKED: BFCL slot_id={slot_id!r} is NOT in T_dev!")

    category, seed, task_id = _parse_slot_id(slot_id)
    b.old.verify_upstream(BFCL_UPSTREAM)
    bfcl_pkg_root = str(b.old.root_path(BFCL_UPSTREAM))
    if bfcl_pkg_root not in sys.path:
        sys.path.insert(0, bfcl_pkg_root)

    load_entries, load_truth, serializable = b.prior.load_official_utils()
    entry = next(e for e in load_entries(category) if e["id"] == task_id)
    truth = next(e for e in load_truth(category) if e["id"] == task_id)

    controller = M04HarnessController(
        arm=arm,
        decision_client=decision_client,
        calibration_profile=calibration_profile,
        m_max=m_max,
        capture_wire=capture_wire,
    )

    tmp_dir = Path(tempfile.mkdtemp(prefix="t036_bfcl_"))
    t_start = time.perf_counter()
    step_traces: list[dict[str, Any]] = []
    outer_calls = 0
    vllm_sec = 0.0
    judge_sec = 0.0
    sandbox_sec = 0.0

    class _NoopJournal:
        def __call__(self, *_a: Any, **_kw: Any) -> None:
            return

    clock_tape = HybridClockTape(None)
    scope_holder: dict[str, Any] = {"scope": None, "handler": None}

    class _T036BFCLProcessor:
        def generate(self, agent_req: dict[str, Any]) -> dict[str, Any]:
            nonlocal outer_calls, vllm_sec, judge_sec, sandbox_sec
            step_idx = outer_calls
            outer_calls += 1
            msgs = agent_req["messages"]
            tools = agent_req.get("tools") or []
            sys_inst = "\n\n".join(str(m.get("content") or "") for m in msgs if str(m.get("role") or "").lower() == "system")
            allowed_names, action_descs = _extract_tool_names_and_descs(tools)
            allowed_set = set(allowed_names)
            gen_counter = 0

            def _exec_gen(req_msgs: list[dict[str, Any]], tag: str) -> dict[str, Any]:
                nonlocal gen_counter, vllm_sec
                step_seed = seed * 1009 + step_idx * 31 + gen_counter * 7
                gen_counter += 1
                t0 = time.perf_counter()
                out = vllm.generate(messages=req_msgs, tools=tools, seed=step_seed, capture_wire=capture_wire)
                vllm_sec += time.perf_counter() - t0
                return out

            def _probe(act: dict[str, Any]) -> SandboxProbeOutcome:
                nonlocal sandbox_sec
                t0 = time.perf_counter()
                res = _probe_bfcl_action_cloned(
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
            step_out = controller.run_step(
                env="bfcl",
                system_instructions=sys_inst,
                tools=tools,
                messages=msgs,
                allowed_actions=allowed_names,
                action_descriptions=action_descs,
                admissible_commands=None,
                executor_generate_fn=_exec_gen,
                sandbox_probe_fn=_probe,
            )
            tr = step_out["trace"]
            tr["step_idx"] = step_idx
            j_ms = sum(float(jc.get("latency_ms") or 0.0) for jc in tr.get("judge_calls") or [])
            judge_sec += j_ms / 1000.0
            tr["step_wall_sec"] = round(time.perf_counter() - t_ctrl0, 4)
            step_traces.append(tr)
            return step_out["chosen_response"]

    plan_stub = {
        "protocol": "t036-m04-online-v1",
        "category": category,
        "ids": [task_id],
        "condition_id": arm,
        "execution_policy": "official-turns-durable-v1",
        "sampling": {**b.old.SAMPLING, "seed": seed},
        "limits": {**deepcopy(b.LIMITS), "max_outer_requests": None},
    }

    error_info = None
    scored = False
    task_success = False
    official_valid = None
    try:
        proc = _T036BFCLProcessor()
        journal = _NoopJournal()
        handler, scorer = b.stepwise.make_handler(BFCL_UPSTREAM, tmp_dir / "scratch", proc, journal, plan_stub)
        scope_holder["handler"] = handler
        with clock_tape.installed():
            scope, scorer = install_isolated_scope(handler, scorer, entry, tmp_dir, journal, serializable)
            scope_holder["scope"] = scope
            result, metadata = handler.inference(
                deepcopy(entry), include_input_log=False, exclude_state_log=True
            )
        score = scorer(handler, entry["id"], result, truth["ground_truth"], deepcopy(entry), handler.model_name_underline_replaced, category)
        official_valid = bool(score.get("valid"))
        task_success = official_valid
        scored = True
    except Exception as exc:
        error_info = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-800:]}"
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    wall_sec = round(time.perf_counter() - t_start, 3)
    return {
        "env": "bfcl",
        "slot_id": slot_id,
        "category": category,
        "task_id": task_id,
        "seed": seed,
        "arm": arm,
        "judge_slug": decision_client.model_slug if decision_client else "none",
        "status": "ok" if (scored and error_info is None) else "error",
        "scored": scored,
        "task_success": task_success,
        "official_valid": official_valid,
        "error": error_info,
        "steps": outer_calls,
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
    ap = argparse.ArgumentParser(description="Run one BFCL T_dev slot under T-036 M04 Harness")
    ap.add_argument("--slot-id", required=True)
    ap.add_argument("--arm", required=True, choices=VALID_ARMS)
    ap.add_argument("--vllm-urls", required=True, help="Comma-separated vLLM URLs")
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

    res = run_bfcl_slot(
        slot_id=args.slot_id,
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
