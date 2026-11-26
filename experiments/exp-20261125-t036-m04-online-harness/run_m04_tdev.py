#!/usr/bin/env python3
"""Concurrent T_dev coordinator for Stage 2 (T-036) M04 Online Harness.

Supports three clean modes:
- `wire_dump`: 1 task per environment (BFCL, ALFWorld, ToolSandbox) across requested arms with
  `--capture-wire`, saving complete S2.5 runtime dump.
- `pilot_1plus8`: 1+8 pilot cohort across the 3 environments + v2 structured efficiency profile.
- `full_tdev`: Complete zero-T_gate T_dev matrix (BFCL 66 + ALFWorld 24 + ToolSandbox 12 = 102 slots)
  with live-lock progress heartbeat (`check_gates.write_live_lock`) for progress monitor.

Strict invariants:
- 0% T_gate contact: every scheduled unit is asserted against `m05_split_manifest.json` T_dev lists.
- Run-isolated atomic checkpoint paths under `artifacts/runs/<run_id>/`.
- Never auto-resends uncertain external requests; failed subprocesses are recorded explicitly as errors.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any, Mapping, Sequence

EXP_DIR = Path(__file__).resolve().parent
WORKTREE_ROOT = EXP_DIR.parents[1]
MAIN_REPO_ROOT = Path(os.environ.get("FYP_REPO_ROOT", str(Path(__file__).resolve().parents[2])))
for _p in (str(MAIN_REPO_ROOT / "scripts/orchestrator"), str(EXP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    import check_gates  # type: ignore  # noqa: E402
except ImportError:
    check_gates = None  # type: ignore
from m04_core import VALID_ARMS  # noqa: E402


SPLIT_MANIFEST_PATH = MAIN_REPO_ROOT / "experiments/exp-20261122-m05-stage0/manifests/m05_split_manifest.json"
BFCL_PYTHON = MAIN_REPO_ROOT / "experiments/exp-20261030-t-cross-benchmark/artifacts/venv312/bin/python"
ALFWORLD_PYTHON = MAIN_REPO_ROOT / "experiments/exp-20261031-toas-m9-m13/artifacts/venv/bin/python"
TOOLSANDBOX_PYTHON = Path("./data/experiments/exp-20261029-toolsandbox-variants/artifacts/venv311/bin/python")


def build_tdev_task_list(mode: str, envs: Sequence[str]) -> list[dict[str, Any]]:
    """Build deterministic zero-T_gate T_dev unit list from m05_split_manifest.json."""
    m = json.loads(SPLIT_MANIFEST_PATH.read_text(encoding="utf-8"))
    bfcl_slots = list(m["environments"]["bfcl"]["t_dev_seed_slots_66"])
    alf_trials = list(m["environments"]["alfworld"]["t_dev_24_trials"])
    ts_packs = list(m["environments"]["toolsandbox_mtc"]["t_dev_12_packs"])

    if mode == "wire_dump":
        # 1 real T_dev task per environment
        bf_sel = [bfcl_slots[22]]  # multi_turn_miss_func__s1__multi_turn_miss_func_100 (rich tool/ASK/param step)
        alf_sel = [alf_trials[0]]  # alfworld_unseen_007
        ts_sel = [ts_packs[0]]     # s0__modify_reminder_with_recency_latest
    elif mode == "pilot_1plus8":
        # 1+8 = 9 slots balanced across all 3 environments (3 BFCL across base/miss_func/miss_param + 3 ALF + 3 TS)
        bf_sel = [bfcl_slots[0], bfcl_slots[22], bfcl_slots[44]]
        alf_sel = alf_trials[:3]
        ts_sel = ts_packs[:3]
    elif mode == "full_tdev":
        bf_sel = bfcl_slots
        alf_sel = alf_trials
        ts_sel = ts_packs
    else:
        raise ValueError(f"Unknown mode={mode!r}")

    tasks: list[dict[str, Any]] = []
    if "bfcl" in envs:
        for sid in bf_sel:
            tasks.append({"env": "bfcl", "unit_id": sid, "slot_id": sid})
    if "alfworld" in envs:
        for tid in alf_sel:
            tasks.append({"env": "alfworld", "unit_id": tid, "slot_id": f"{tid}__s1", "seed": 1})
    if "toolsandbox" in envs:
        for pid in ts_sel:
            tasks.append({"env": "toolsandbox", "unit_id": pid, "slot_id": pid})
    return tasks


def _run_one_unit(
    *,
    task: Mapping[str, Any],
    arm: str,
    run_id: str,
    run_dir: Path,
    vllm_urls: str,
    judge_url: str | None,
    judge_slug: str,
    calibration_json: Path,
    calibration_sha256: str,
    m_max: int,
    capture_wire: bool,
    resume: bool,
) -> dict[str, Any]:
    env = str(task["env"])
    slot_id = str(task["slot_id"])
    safe_arm = arm.replace("+", "_")
    out_json = run_dir / "slots" / safe_arm / env / f"{slot_id}.json"
    expected_judge = "none" if arm == "N0" else judge_slug
    expected_cal_sha = "none" if arm == "N0" else calibration_sha256

    def _matches_provenance(rec: Mapping[str, Any]) -> bool:
        prov = rec.get("_provenance") or {}
        return (
            rec.get("status") == "ok"
            and rec.get("scored") is True
            and rec.get("arm") == arm
            and rec.get("slot_id") == slot_id
            and rec.get("judge_slug") == expected_judge
            and prov.get("calibration_sha256") == expected_cal_sha
            and int(prov.get("m_max", -1)) == int(m_max)
        )

    if resume and out_json.is_file():
        try:
            existing = json.loads(out_json.read_text(encoding="utf-8"))
            if _matches_provenance(existing):
                existing["_cached"] = True
                return existing
        except Exception:
            pass

    attempt_json = out_json.with_name(f"{slot_id}.attempt_{os.getpid()}_{int(time.time() * 1000)}.json")
    attempt_json.parent.mkdir(parents=True, exist_ok=True)

    if env == "bfcl":
        cmd = [
            str(BFCL_PYTHON),
            "-B",
            str(EXP_DIR / "run_bfcl_episode.py"),
            "--slot-id",
            str(task["unit_id"]),
        ]
    elif env == "alfworld":
        cmd = [
            str(ALFWORLD_PYTHON),
            "-B",
            str(EXP_DIR / "run_alfworld_episode.py"),
            "--trial-id",
            str(task["unit_id"]),
            "--seed",
            str(task.get("seed", 1)),
        ]
    elif env == "toolsandbox":
        cmd = [
            str(TOOLSANDBOX_PYTHON),
            "-B",
            str(EXP_DIR / "run_toolsandbox_episode.py"),
            "--pack-id",
            str(task["unit_id"]),
        ]
    else:
        raise ValueError(f"Unsupported env={env!r}")

    cmd.extend(
        [
            "--arm",
            arm,
            "--vllm-urls",
            vllm_urls,
            "--judge-slug",
            judge_slug,
            "--calibration-json",
            str(calibration_json),
            "--m-max",
            str(m_max),
            "--out-json",
            str(attempt_json),
        ]
    )
    if judge_url and arm != "N0":
        cmd.extend(["--judge-url", judge_url])
    if capture_wire:
        cmd.append("--capture-wire")

    provenance = {
        "run_id": run_id,
        "judge_slug": expected_judge,
        "calibration_sha256": expected_cal_sha,
        "m_max": int(m_max),
    }

    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
        elapsed = round(time.perf_counter() - t0, 3)
        if proc.returncode == 0 and attempt_json.is_file():
            data = json.loads(attempt_json.read_text(encoding="utf-8"))
            if data.get("arm") == arm and data.get("slot_id") == slot_id and data.get("judge_slug") == expected_judge:
                data["_provenance"] = provenance
                data["_subprocess_wall_sec"] = elapsed
                tmp_final = out_json.with_suffix(".json.tmp")
                tmp_final.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                os.replace(tmp_final, out_json)
                attempt_json.unlink(missing_ok=True)
                return data
        inner_err = ""
        if attempt_json.is_file():
            try:
                inner_err = str(json.loads(attempt_json.read_text(encoding="utf-8")).get("error") or "")[:600]
            except Exception:
                pass
        err_msg = f"subprocess_rc={proc.returncode} inner_err={inner_err} stderr={proc.stderr[-600:]}"
    except subprocess.TimeoutExpired:
        elapsed = round(time.perf_counter() - t0, 3)
        err_msg = "subprocess_timeout_1800s"
    except Exception as exc:
        elapsed = round(time.perf_counter() - t0, 3)
        err_msg = f"coordinator_exception: {type(exc).__name__}: {exc}"
    finally:
        attempt_json.unlink(missing_ok=True)

    failed = {
        "env": env,
        "slot_id": slot_id,
        "arm": arm,
        "judge_slug": expected_judge,
        "status": "error",
        "scored": False,
        "task_success": False,
        "error": err_msg,
        "_provenance": provenance,
        "timing": {"wall_sec": elapsed, "vllm_sec": 0.0, "judge_sec": 0.0, "sandbox_sec": 0.0},
        "step_traces": [],
    }
    tmp_err = out_json.with_suffix(".json.tmp")
    tmp_err.write_text(json.dumps(failed, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_err, out_json)
    return failed


def summarize_results(results: Sequence[Mapping[str, Any]], *, wall_sec: float, concurrency: int) -> dict[str, Any]:
    by_arm: dict[str, dict[str, Any]] = {}
    total_vllm = 0.0
    total_judge = 0.0
    total_sandbox = 0.0
    total_ep_wall = 0.0
    n_non_cached = 0
    n_scored_total = 0

    for r in results:
        arm = str(r["arm"])
        env = str(r["env"])
        a_blk = by_arm.setdefault(
            arm,
            {
                "n_total": 0,
                "n_ok": 0,
                "n_errors": 0,
                "n_success": 0,
                "steps": 0,
                "interventions": 0,
                "judge_calls": 0,
                "sandbox_probes": 0,
                "route_counts": {},
                "by_env": {},
            },
        )
        e_blk = a_blk["by_env"].setdefault(env, {"n_total": 0, "n_ok": 0, "n_errors": 0, "n_success": 0, "interventions": 0})
        a_blk["n_total"] += 1
        e_blk["n_total"] += 1
        if r.get("status") == "ok" and r.get("scored"):
            n_scored_total += 1
            a_blk["n_ok"] += 1
            e_blk["n_ok"] += 1
            if r.get("task_success"):
                a_blk["n_success"] += 1
                e_blk["n_success"] += 1
        else:
            a_blk["n_errors"] += 1
            e_blk["n_errors"] += 1
        a_blk["steps"] += int(r.get("steps") or 0)
        a_blk["interventions"] += int(r.get("interventions") or 0)
        e_blk["interventions"] += int(r.get("interventions") or 0)
        a_blk["judge_calls"] += int(r.get("judge_calls_total") or 0)
        a_blk["sandbox_probes"] += int(r.get("sandbox_probes_total") or 0)
        for tr in r.get("step_traces") or []:
            rp = str(tr.get("route_path") or "unknown")
            a_blk["route_counts"][rp] = a_blk["route_counts"].get(rp, 0) + 1

        if not r.get("_cached"):
            n_non_cached += 1
            tm = r.get("timing") or {}
            total_ep_wall += float(tm.get("wall_sec") or 0.0)
            total_vllm += float(tm.get("vllm_sec") or 0.0)
            total_judge += float(tm.get("judge_sec") or 0.0)
            total_sandbox += float(tm.get("sandbox_sec") or 0.0)

    for arm, blk in by_arm.items():
        blk["scored_coverage"] = round(blk["n_ok"] / blk["n_total"], 4) if blk["n_total"] else 0.0
        blk["success_rate"] = round(blk["n_success"] / blk["n_ok"], 4) if blk["n_ok"] else None
        blk["itt_success_rate"] = round(blk["n_success"] / blk["n_total"], 4) if blk["n_total"] else None
        all_envs_scored = True
        env_rates: list[float] = []
        for env, eb in blk["by_env"].items():
            eb["scored_coverage"] = round(eb["n_ok"] / eb["n_total"], 4) if eb["n_total"] else 0.0
            eb["success_rate"] = round(eb["n_success"] / eb["n_ok"], 4) if eb["n_ok"] else None
            eb["itt_success_rate"] = round(eb["n_success"] / eb["n_total"], 4) if eb["n_total"] else None
            if eb["success_rate"] is None:
                all_envs_scored = False
            else:
                env_rates.append(eb["success_rate"])
        blk["macro_env_success_rate"] = (
            round(sum(env_rates) / len(env_rates), 4) if (all_envs_scored and env_rates) else None
        )

    eff_par = round(total_ep_wall / max(1e-6, wall_sec), 3) if n_non_cached else 0.0
    tph = round((n_non_cached / max(1e-6, wall_sec)) * 3600.0, 2) if n_non_cached else 0.0
    mean_sec = round(wall_sec / max(1, n_non_cached), 3) if n_non_cached else 0.0
    active_compute = round((total_vllm + total_judge + total_sandbox) / max(1, n_non_cached), 3)
    other_overhead = round(max(0.0, total_ep_wall - (total_vllm + total_judge + total_sandbox)) / max(1, n_non_cached), 3)
    n_total = len(results)
    return {
        "n_slots_total": n_total,
        "n_slots_scored": n_scored_total,
        "n_slots_unscored": n_total - n_scored_total,
        "scored_coverage": round(n_scored_total / n_total, 4) if n_total else 0.0,
        "complete": (n_scored_total == n_total and n_total > 0),
        "n_slots_executed": n_non_cached,
        "wall_sec": round(wall_sec, 3),
        "tasks_per_hour": tph,
        "mean_wall_sec_per_slot": mean_sec,
        "effective_parallelism": eff_par,
        "target_capacity": concurrency,
        "mean_active_compute_sec": active_compute,
        "mean_other_overhead_sec": other_overhead,
        "by_arm": by_arm,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="T-036 M04 Online Harness T_dev Coordinator")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--mode", required=True, choices=("wire_dump", "pilot_1plus8", "full_tdev"))
    ap.add_argument("--envs", default="bfcl,alfworld,toolsandbox")
    ap.add_argument("--arms", default="N0,A1+MT-Judge,A1+MT-Obj,A2+MT-Judge,A1-NoMT")
    ap.add_argument("--vllm-urls", required=True)
    ap.add_argument("--judge-url", default=None)
    ap.add_argument("--judge-slug", default="cloudflare-clef-27b")
    ap.add_argument("--calibration-json", type=Path, default=EXP_DIR / "calibrated_routing_profiles.json")
    ap.add_argument("--m-max", type=int, default=3)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--capture-wire", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--pilot-tph", type=float, default=0.0, help="Pilot tasks/hour written to live progress lock")
    ap.add_argument("--opt-state-file", default="", help="Relative opt_state path written to live progress lock")
    args = ap.parse_args()

    envs = [e.strip() for e in args.envs.split(",") if e.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in arms:
        if a not in VALID_ARMS:
            raise ValueError(f"Unknown arm={a!r}")

    tasks = build_tdev_task_list(args.mode, envs)
    jobs = [(arm, task) for arm in arms for task in tasks]
    run_dir = EXP_DIR / "artifacts" / "runs" / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    calibration_sha256 = hashlib.sha256(args.calibration_json.read_bytes()).hexdigest() if args.calibration_json.is_file() else "missing"

    use_lock = len(jobs) > 3 and args.mode != "wire_dump"
    lock_path = None
    lock_token = None
    lock_name = f"t036_{args.run_id}.json"
    if use_lock and check_gates is not None:
        lock_path, lock_token = check_gates.write_live_lock(
            MAIN_REPO_ROOT,
            lock_name,
            protected_paths=[f"experiments/exp-20261125-t036-m04-online-harness/artifacts/runs/{args.run_id}"],
            exp_id="exp-20261125-t036-m04-online-harness",
            branch="exp/20261125-t036-m04-online-harness",
            pid=os.getpid(),
            status="running",
            extra={
                "completed_slots": 0,
                "planned_slots": len(jobs),
                "pilot_tasks_per_hour": float(args.pilot_tph),
                "opt_state_file": args.opt_state_file,
                "judge_slug": args.judge_slug,
                "mode": args.mode,
            },
        )

    results: list[dict[str, Any]] = []
    done_count = 0
    done_lock = threading.Lock()
    t0 = time.perf_counter()

    try:
        with ThreadPoolExecutor(max_workers=max(1, int(args.concurrency))) as pool:
            futs = [
                pool.submit(
                    _run_one_unit,
                    task=task,
                    arm=arm,
                    run_id=args.run_id,
                    run_dir=run_dir,
                    vllm_urls=args.vllm_urls,
                    judge_url=args.judge_url,
                    judge_slug=args.judge_slug,
                    calibration_json=args.calibration_json,
                    calibration_sha256=calibration_sha256,
                    m_max=args.m_max,
                    capture_wire=(args.capture_wire or args.mode == "wire_dump"),
                    resume=args.resume,
                )
                for arm, task in jobs
            ]
            for fut in as_completed(futs):
                res = fut.result()
                with done_lock:
                    results.append(res)
                    done_count += 1
                    elapsed = time.perf_counter() - t0
                    cur_tph = round((done_count / max(1e-6, elapsed)) * 3600.0, 1)
                    print(
                        f"[{done_count}/{len(jobs)}] env={res['env']} arm={res['arm']} slot={res['slot_id']} "
                        f"ok={res.get('status')=='ok'} succ={res.get('task_success')} "
                        f"steps={res.get('steps')} intv={res.get('interventions')} "
                        f"wall={res.get('timing',{}).get('wall_sec')}s | rate={cur_tph}/h",
                        flush=True,
                    )
                    if use_lock and check_gates is not None and lock_token is not None and (done_count % 4 == 0 or done_count == len(jobs)):
                        check_gates.write_live_lock(
                            MAIN_REPO_ROOT,
                            lock_name,
                            protected_paths=[f"experiments/exp-20261125-t036-m04-online-harness/artifacts/runs/{args.run_id}"],
                            exp_id="exp-20261125-t036-m04-online-harness",
                            branch="exp/20261125-t036-m04-online-harness",
                            pid=os.getpid(),
                            status="running",
                            lock_token=lock_token,
                            extra={
                                "completed_slots": done_count,
                                "planned_slots": len(jobs),
                                "pilot_tasks_per_hour": float(args.pilot_tph),
                                "observed_tasks_per_hour": cur_tph,
                                "opt_state_file": args.opt_state_file,
                                "judge_slug": args.judge_slug,
                                "mode": args.mode,
                            },
                        )
    finally:
        if lock_path is not None and lock_path.exists():
            try:
                lock_path.unlink()
            except Exception:
                pass

    wall_sec = time.perf_counter() - t0
    summary = summarize_results(results, wall_sec=wall_sec, concurrency=args.concurrency)
    summary["run_id"] = args.run_id
    summary["mode"] = args.mode
    summary["judge_slug"] = args.judge_slug
    summary["calibration_sha256"] = calibration_sha256
    summary["arms"] = arms
    summary["envs"] = envs

    summary_path = run_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\n=== SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
