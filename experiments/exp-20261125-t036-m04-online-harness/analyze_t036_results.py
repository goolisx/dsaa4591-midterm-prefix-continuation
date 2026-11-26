#!/usr/bin/env python3
"""Zero-dependency analyzer for T-036 Stage 2 M04 Online Harness T_dev results.

Reads per-slot JSON outputs from experiment run directories and computes:
1. Per-environment & 3-env macro success rates across all arms and all 3 local Judges.
2. Paired rescue/harm breakdown vs N0 + exact two-sided McNemar p-values.
3. Routing path distribution (A1 L1 PASS, P2 Param Advisory/Directive, Action 2-1/2-2/2-3, MT-Judge vs MT-Obj).
4. Counterfactual M_max in {2, 3, 4} elite-count diagnostics.
5. Step count, intervention rate, judge calls/step, sandbox probes/step, and wall-clock latency Pareto.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence


def exact_mcnemar_two_sided_p(b: int, c: int) -> float:
    """Exact two-sided binomial McNemar p-value for discordant counts (b=rescued, c=harmed)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Sum_{i=0..k} C(n, i) / 2^n * 2
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0**n)
    return min(1.0, 2.0 * tail)


def load_run_slots(run_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    slots_root = run_dir / "slots"
    if not slots_root.is_dir():
        return rows
    for p in sorted(slots_root.rglob("*.json")):
        if ".attempt_" in p.name:
            continue
        rows.append(json.loads(p.read_text(encoding="utf-8")))
    return rows


def analyze_arm_slots(
    slots: Sequence[Mapping[str, Any]],
    n0_by_key: Mapping[tuple[str, str], Mapping[str, Any]],
) -> dict[str, Any]:
    by_env: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    route_counts: Counter[str] = Counter()
    m_star_cf: dict[str, Counter[str]] = {"2": Counter(), "3": Counter(), "4": Counter()}
    p2_triggers = Counter()
    mt_regimes = Counter()

    total_steps = 0
    total_intv = 0
    total_jcalls = 0
    total_probes = 0
    wall_secs: list[float] = []
    judge_lat_ms: list[float] = []

    rescued = harmed = both_ok = both_fail = paired_n = 0
    env_paired: dict[str, dict[str, int]] = defaultdict(lambda: {"rescued": 0, "harmed": 0, "both_ok": 0, "both_fail": 0, "n": 0})

    for r in slots:
        env = str(r["env"])
        by_env[env].append(r)
        if r.get("status") != "ok" or not r.get("scored"):
            continue
        total_steps += int(r.get("steps") or 0)
        total_intv += int(r.get("interventions") or 0)
        total_jcalls += int(r.get("judge_calls_total") or 0)
        total_probes += int(r.get("sandbox_probes_total") or 0)
        wall_secs.append(float((r.get("timing") or {}).get("wall_sec") or 0.0))

        for tr in r.get("step_traces") or []:
            rp = str(tr.get("route_path") or "unknown")
            route_counts[rp] += 1
            if rp.startswith("a1_l2a_p2_"):
                p2_triggers[rp] += 1
            if "2-2_mt_m1_hard_soft" in rp:
                mt_regimes["2-2_m1_hard_soft"] += 1
            elif "2-2_mt_multi_elite" in rp:
                mt_regimes["2-2_multi_elite"] += 1
            elif "action_23_direct_force" in rp:
                mt_regimes["2-3_direct_force"] += 1
            elif "action_21_flat_pass_a0" in rp:
                mt_regimes["2-1_flat_pass"] += 1
            ar = tr.get("action_routing") or {}
            cf = ar.get("counterfactual_m_star") or {}
            for mm in ("2", "3", "4"):
                if mm in cf:
                    m_star_cf[mm][str(cf[mm])] += 1
            for jc in tr.get("judge_calls") or []:
                if jc.get("status") == "ok" and jc.get("latency_ms") is not None:
                    judge_lat_ms.append(float(jc["latency_ms"]))

        key = (env, str(r["slot_id"]))
        if key in n0_by_key and n0_by_key[key].get("status") == "ok" and n0_by_key[key].get("scored"):
            n0_ok = bool(n0_by_key[key].get("task_success"))
            arm_ok = bool(r.get("task_success"))
            paired_n += 1
            ep = env_paired[env]
            ep["n"] += 1
            if not n0_ok and arm_ok:
                rescued += 1
                ep["rescued"] += 1
            elif n0_ok and not arm_ok:
                harmed += 1
                ep["harmed"] += 1
            elif n0_ok and arm_ok:
                both_ok += 1
                ep["both_ok"] += 1
            else:
                both_fail += 1
                ep["both_fail"] += 1

    env_summary: dict[str, Any] = {}
    env_rates: list[float] = []
    for env in ("bfcl", "alfworld", "toolsandbox"):
        erows = by_env.get(env, [])
        ok_rows = [x for x in erows if x.get("status") == "ok" and x.get("scored")]
        succ = sum(1 for x in ok_rows if x.get("task_success"))
        rate = (succ / len(ok_rows)) if ok_rows else None
        if rate is not None:
            env_rates.append(rate)
        ep = env_paired[env]
        env_summary[env] = {
            "n_total": len(erows),
            "n_ok": len(ok_rows),
            "n_success": succ,
            "success_rate": round(rate, 4) if rate is not None else None,
            "rescued_vs_n0": ep["rescued"],
            "harmed_vs_n0": ep["harmed"],
            "net_vs_n0": ep["rescued"] - ep["harmed"],
            "mcnemar_p": round(exact_mcnemar_two_sided_p(ep["rescued"], ep["harmed"]), 4),
            "mean_steps": round(sum(int(x.get("steps") or 0) for x in ok_rows) / len(ok_rows), 2) if ok_rows else None,
            "mean_interventions": round(sum(int(x.get("interventions") or 0) for x in ok_rows) / len(ok_rows), 2) if ok_rows else None,
        }

    ok_all = [x for x in slots if x.get("status") == "ok" and x.get("scored")]
    succ_all = sum(1 for x in ok_all if x.get("task_success"))
    macro_rate = round(sum(env_rates) / len(env_rates), 4) if env_rates else None
    judge_lat_ms.sort()
    p50_j = round(judge_lat_ms[len(judge_lat_ms) // 2], 1) if judge_lat_ms else None
    return {
        "n_total": len(slots),
        "n_ok": len(ok_all),
        "n_errors": len(slots) - len(ok_all),
        "n_success": succ_all,
        "micro_success_rate": round(succ_all / len(ok_all), 4) if ok_all else None,
        "macro_3env_success_rate": macro_rate,
        "paired_vs_n0": {
            "n": paired_n,
            "rescued": rescued,
            "harmed": harmed,
            "net": rescued - harmed,
            "both_ok": both_ok,
            "both_fail": both_fail,
            "mcnemar_p": round(exact_mcnemar_two_sided_p(rescued, harmed), 4),
        },
        "efficiency": {
            "mean_steps_per_ep": round(total_steps / max(1, len(ok_all)), 2),
            "mean_interventions_per_ep": round(total_intv / max(1, len(ok_all)), 2),
            "intervention_rate_per_step": round(total_intv / max(1, total_steps), 4),
            "mean_judge_calls_per_ep": round(total_jcalls / max(1, len(ok_all)), 2),
            "mean_sandbox_probes_per_ep": round(total_probes / max(1, len(ok_all)), 2),
            "mean_wall_sec_per_ep": round(sum(wall_secs) / max(1, len(wall_secs)), 2),
            "judge_latency_p50_ms": p50_j,
        },
        "by_env": env_summary,
        "action_regimes": dict(mt_regimes),
        "p2_param_triggers": dict(p2_triggers),
        "counterfactual_m_star": {k: dict(v) for k, v in m_star_cf.items()},
        "route_counts": dict(route_counts),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Analyze T-036 M04 Online Harness T_dev results")
    ap.add_argument("--run-dirs", required=True, help="Comma-separated run_label=path entries")
    ap.add_argument("--n0-run-dir", type=Path, required=True, help="Run directory containing baseline N0 slots")
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    n0_slots = [r for r in load_run_slots(args.n0_run_dir) if r.get("arm") == "N0"]
    n0_by_key = {(str(r["env"]), str(r["slot_id"])): r for r in n0_slots}

    report: dict[str, Any] = {
        "schema_version": "t036-m04-tdev-analysis-v1",
        "n0_baseline_slots": len(n0_slots),
        "runs": {},
    }

    for spec in args.run_dirs.split(","):
        spec = spec.strip()
        if not spec:
            continue
        label, path_s = spec.split("=", 1)
        slots = load_run_slots(Path(path_s))
        by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for s in slots:
            by_arm[str(s["arm"])].append(s)
        arm_results = {arm: analyze_arm_slots(rows, n0_by_key) for arm, rows in sorted(by_arm.items())}
        report["runs"][label] = arm_results

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] Wrote analysis JSON -> {args.out_json}")
    for rlabel, arms in report["runs"].items():
        print(f"\n=== {rlabel} ===")
        for arm, st in arms.items():
            pv = st["paired_vs_n0"]
            be = st["by_env"]
            print(
                f"  {arm:14s} | Macro={st['macro_3env_success_rate']} "
                f"| BFCL={be['bfcl']['success_rate']}({be['bfcl']['n_success']}/{be['bfcl']['n_ok']}) "
                f"| ALF={be['alfworld']['success_rate']}({be['alfworld']['n_success']}/{be['alfworld']['n_ok']}) "
                f"| TS={be['toolsandbox']['success_rate']}({be['toolsandbox']['n_success']}/{be['toolsandbox']['n_ok']}) "
                f"| vsN0=+{pv['rescued']}/-{pv['harmed']}(net={pv['net']:+d},p={pv['mcnemar_p']}) "
                f"| intv/ep={st['efficiency']['mean_interventions_per_ep']} wall={st['efficiency']['mean_wall_sec_per_ep']}s"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
