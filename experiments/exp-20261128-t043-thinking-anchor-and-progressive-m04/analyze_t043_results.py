#!/usr/bin/env python3
"""Statistical & Mechanism Analyzer for T-043 (`M04-v2` on `T_dev 90` + `4B-Thinking` on `T_gate 868`).

Computes (strictly enforcing verified numerical invariants):
1. Full-cohort (`n_planned`) reconciled ITT & paired evaluation on `T_dev 90` (`BFCL 66` + `ALFWorld 24`)
   with explicit `n_absent`, `n_unscored_returned`, and `n_scored_fail` accounting (zero silent pair dropping).
2. Honest `miss_func` Post-Holdout Diagnostic per unlock user-turn:
   - Tracks exact menu transitions `cur_tools - prev_tools` across user turns (supporting multiple unlocks per episode);
   - Distinguishes true 4B-generated tool calls (`synthesized_empty_direct == False`) from synthesized 0-arg calls;
   - Credits `selected_unlocked_tool` strictly from the controller's actual `chosen_tool` (never unselected candidates).
3. Pre-Sandbox `Exam III` Parameter Audit Diagnostic (`U-Prog-Full` vs `U-Prog-NoE3`).
4. Stage 0 `T_gate 868` Official Unbounded `Qwen3.5-4B-Thinking` Target (winner derived & verified from complete
   90-slot `T_dev` cohorts, tie -> `B4-Think-T1`) & Pareto Frontier Table with strictly separated `scored`-only
   means vs `attempted` totals, including `gpu_sec` (`vllm_sum_req_sec`).
"""

from __future__ import annotations

import argparse
from collections import Counter
from decimal import Decimal
import json
import math
from pathlib import Path
import random
import sys
from typing import Any, Mapping, Sequence

EXP_DIR = Path(__file__).resolve().parent
WORKTREE_ROOT = EXP_DIR.parents[1]
T036_DIR = WORKTREE_ROOT / "experiments" / "exp-20261125-t036-m04-online-harness"
for _p in (str(EXP_DIR), str(T036_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from t043_frozen_guard import (  # noqa: E402
    T036_SSD_RUNS_DIR,
    T037_SSD_RUNS_DIR,
    T041_SSD_RUNS_DIR,
    derive_verified_stage0_winner_from_tdev,
    load_tgate_manifest,
    load_verified_tdev_90_units,
)


def exact_mcnemar_two_sided(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0**n)
    return min(1.0, 2.0 * tail)


def clopper_pearson_95(k: int, n: int) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)

    def _binom_cdf(x: int, nn: int, p: float) -> float:
        if p <= 0.0:
            return 1.0 if x >= 0 else 0.0
        if p >= 1.0:
            return 1.0 if x >= nn else 0.0
        return sum(math.comb(nn, i) * (p**i) * ((1.0 - p) ** (nn - i)) for i in range(x + 1))

    if k == 0:
        lo = 0.0
    else:
        l_b, r_b = 0.0, 1.0
        for _ in range(60):
            mid = 0.5 * (l_b + r_b)
            if _binom_cdf(k - 1, n, mid) > 0.975:
                l_b = mid
            else:
                r_b = mid
        lo = 0.5 * (l_b + r_b)

    if k == n:
        hi = 1.0
    else:
        l_b, r_b = 0.0, 1.0
        for _ in range(60):
            mid = 0.5 * (l_b + r_b)
            if _binom_cdf(k, n, mid) > 0.025:
                l_b = mid
            else:
                r_b = mid
        hi = 0.5 * (l_b + r_b)
    return (round(lo, 4), round(hi, 4))


def cluster_sign_flip_p(diffs_by_cluster: Sequence[float], *, n_perm: int = 20000, seed: int = 20261128) -> float:
    nonzero = [float(d) for d in diffs_by_cluster if abs(d) > 1e-12]
    m = len(nonzero)
    if m == 0:
        return 1.0
    obs = abs(sum(nonzero))
    if m <= 16:
        ge = 0
        for mask in range(1 << m):
            tot = 0.0
            for idx, val in enumerate(nonzero):
                tot += val if ((mask >> idx) & 1) else -val
            if abs(tot) >= obs - 1e-12:
                ge += 1
        return round(ge / float(1 << m), 6)
    rng = random.Random(seed)
    ge = 0
    for _ in range(n_perm):
        tot = sum(v if rng.getrandbits(1) else -v for v in nonzero)
        if abs(tot) >= obs - 1e-12:
            ge += 1
    return round((ge + 1) / float(n_perm + 1), 6)


def _load_arm_slots_from_run(run_dir: Path, arm: str) -> dict[str, dict[str, Any]]:
    arm_dir = arm.replace("+", "_")
    out: dict[str, dict[str, Any]] = {}
    base = run_dir / "slots" / arm_dir
    if not base.is_dir():
        return out
    for fp in sorted(base.rglob("*.json")):
        if fp.name.endswith(".dispatched.json"):
            continue
        d = json.loads(fp.read_text(encoding="utf-8"))
        out[f"{d['env']}::{d['slot_id']}"] = d
    return out


def _cluster_key(env_slot_key: str, rec: Mapping[str, Any] | None) -> str:
    env, sid = env_slot_key.split("::", 1)
    if env == "bfcl":
        cat, _s, tid = sid.split("__", 2)
        return f"bfcl::{cat}::{tid}"
    tid_alf = (rec or {}).get("trial_id") or sid.split("__", 1)[0]
    return f"alfworld::{tid_alf}"


def _slot_outcome_bucket(rec: Mapping[str, Any] | None) -> tuple[bool, str]:
    """Return `(itt_pass, bucket)` where bucket in `{'pass', 'scored_fail', 'unscored_returned', 'absent'}`."""
    if rec is None:
        return False, "absent"
    if rec.get("status") == "ok" and bool(rec.get("scored")):
        return (True, "pass") if bool(rec.get("task_success")) else (False, "scored_fail")
    return False, "unscored_returned"


def compute_paired_itt_diff(
    slots_a: Mapping[str, Mapping[str, Any]],
    slots_b: Mapping[str, Mapping[str, Any]],
    planned_keys: Sequence[str],
) -> dict[str, Any]:
    """Full-cohort ITT paired comparison across all `planned_keys` (never silently dropping missing slots)."""
    win_a = 0
    win_b = 0
    both_pass = 0
    both_fail = 0
    buckets_a: Counter[str] = Counter()
    buckets_b: Counter[str] = Counter()
    n_both_scored = 0
    by_cluster: dict[str, list[float]] = {}

    for k in planned_keys:
        ra = slots_a.get(k)
        rb = slots_b.get(k)
        sa, ba = _slot_outcome_bucket(ra)
        sb, bb = _slot_outcome_bucket(rb)
        buckets_a[ba] += 1
        buckets_b[bb] += 1
        if ba in ("pass", "scored_fail") and bb in ("pass", "scored_fail"):
            n_both_scored += 1
        if sa and sb:
            both_pass += 1
        elif sa and not sb:
            win_a += 1
        elif sb and not sa:
            win_b += 1
        else:
            both_fail += 1
        ck = _cluster_key(k, ra or rb)
        by_cluster.setdefault(ck, []).append(float(int(sa) - int(sb)))

    cluster_means = [sum(v) / len(v) for v in by_cluster.values()]
    n_plan = len(planned_keys)
    return {
        "n_planned": n_plan,
        "n_both_scored": n_both_scored,
        "a_pass": both_pass + win_a,
        "b_pass": both_pass + win_b,
        "a_buckets": {
            "pass": buckets_a["pass"],
            "scored_fail": buckets_a["scored_fail"],
            "unscored_returned": buckets_a["unscored_returned"],
            "absent": buckets_a["absent"],
        },
        "b_buckets": {
            "pass": buckets_b["pass"],
            "scored_fail": buckets_b["scored_fail"],
            "unscored_returned": buckets_b["unscored_returned"],
            "absent": buckets_b["absent"],
        },
        "net_slots": win_a - win_b,
        "net_pp": round((win_a - win_b) / max(1, n_plan) * 100.0, 2),
        "win_a_only": win_a,
        "win_b_only": win_b,
        "both_pass": both_pass,
        "both_fail": both_fail,
        "mcnemar_p_two_sided": float(f"{exact_mcnemar_two_sided(win_a, win_b):.6g}"),
        "cluster_sign_flip_p": cluster_sign_flip_p(cluster_means),
    }


def _extract_step_menu_tools(tr: Mapping[str, Any]) -> set[str]:
    if isinstance(tr.get("allowed_actions"), list):
        return {str(a) for a in tr["allowed_actions"] if str(a) not in ("COMPLETE", "ASK", "")}
    jcs = tr.get("judge_calls") or []
    if jcs:
        raw_p = jcs[0].get("raw_probabilities") or {}
        return {str(a) for a in raw_p.keys() if str(a) not in ("COMPLETE", "ASK", "")}
    return set()


def _parse_sig_tools(sig_str: str) -> set[str]:
    if not sig_str:
        return set()
    try:
        parsed = json.loads(sig_str)
    except Exception:
        return set()
    if not isinstance(parsed, Mapping):
        return set()
    out: set[str] = set()
    if parsed.get("tool"):
        out.add(str(parsed["tool"]))
    for tc in parsed.get("tool_calls") or []:
        if isinstance(tc, Mapping) and tc.get("tool"):
            out.add(str(tc["tool"]))
    return out


def _extract_step_chosen_tools(tr: Mapping[str, Any]) -> set[str]:
    if "chosen_kind" in tr:
        if tr.get("chosen_kind") != "tool_call":
            return set()
        tools = _parse_sig_tools(str(tr.get("chosen_sig") or ""))
        if tr.get("chosen_tool"):
            tools.add(str(tr["chosen_tool"]))
        return tools
    # Fallback reconstruction for legacy T-041 trace dicts without `chosen_kind`:
    if not tr.get("intervened"):
        if tr.get("draft_a0_kind") != "tool_call":
            return set()
        tools = _parse_sig_tools(str(tr.get("draft_a0_sig") or ""))
        if tr.get("draft_a0_tool"):
            tools.add(str(tr["draft_a0_tool"]))
        return tools
    mt = tr.get("mt_arbitrator") or {}
    chosen_bid = mt.get("chosen_branch_id")
    if chosen_bid:
        for sp in tr.get("sandbox_probes") or []:
            if sp.get("branch_id") == chosen_bid:
                return _parse_sig_tools(str(sp.get("action_sig") or ""))
        return set()
    rcalls = tr.get("regen_calls") or []
    if rcalls:
        return _parse_sig_tools(str(rcalls[-1].get("sig") or ""))
    return set()


def analyze_miss_func_organic_wakeup(
    stage1_by_arm: Mapping[str, Mapping[str, Mapping[str, Any]]],
    *,
    heldout_tools_by_task_id: Mapping[str, set[str]] | None = None,
    allowed_keys: set[str] | None = None,
) -> dict[str, Any]:
    """Per-unlock-turn `miss_func` diagnostic (exact menu-diff turns, generated vs synthesized, chosen action)."""
    if heldout_tools_by_task_id is None:
        if str(WORKTREE_ROOT / "src") not in sys.path:
            sys.path.insert(0, str(WORKTREE_ROOT / "src"))
        import run_bfcl_episode as t036_bfcl  # type: ignore

        bfcl_pkg_root = str(t036_bfcl.b.old.root_path(t036_bfcl.BFCL_UPSTREAM))
        if bfcl_pkg_root not in sys.path:
            sys.path.insert(0, bfcl_pkg_root)
        load_entries, _load_truth, _serial = t036_bfcl.b.prior.load_official_utils()
        def _fn_name(item: Any) -> str:
            if isinstance(item, str):
                return item
            if isinstance(item, Mapping):
                inner = item.get("function") if isinstance(item.get("function"), Mapping) else item
                return str(inner.get("name") or "")
            return ""

        heldout_tools_by_task_id = {
            e["id"]: {_fn_name(fn) for fns in (e.get("missed_function") or {}).values() for fn in fns if _fn_name(fn)}
            for e in load_entries("multi_turn_miss_func")
        }

    out_by_arm: dict[str, Any] = {}
    for arm, slot_map in stage1_by_arm.items():
        mf_slots = [
            rec
            for k, rec in sorted(slot_map.items())
            if (allowed_keys is None or k in allowed_keys)
            and k.startswith("bfcl::multi_turn_miss_func__")
            and rec.get("status") == "ok"
            and bool(rec.get("scored"))
        ]
        n_mf_slots = len(mf_slots)
        n_mf_pass = sum(1 for r in mf_slots if r.get("task_success"))

        unlock_turns_total = 0
        a0_spontaneous_tool_on_unlock = 0
        a0_spontaneous_unlocked_tool_on_unlock = 0
        a0_refusal_dm_on_unlock = 0
        judge_detected_any_tool = 0
        judge_detected_newly_unlocked_tool = 0
        judge_infected_terminal_or_flat = 0
        executor_generated_tool_wakeup = 0
        synthesized_zero_arg_only_wakeup = 0
        executor_stayed_text_refusal = 0
        unlock_first_step_selected_unlocked_tool = 0
        unlock_turn_any_step_selected_unlocked_tool = 0

        for rec in mf_slots:
            tid = str(rec.get("task_id") or "")
            heldout_filter = heldout_tools_by_task_id.get(tid)
            traces = list(rec.get("step_traces") or [])
            if not traces:
                continue

            # Group contiguous steps belonging to each user turn
            turns_grouped: list[list[Mapping[str, Any]]] = []
            cur_u: int | None = None
            for tr in traces:
                u_cnt = tr.get("user_turn_count")
                if u_cnt is not None:
                    if cur_u != int(u_cnt):
                        turns_grouped.append([tr])
                        cur_u = int(u_cnt)
                    else:
                        turns_grouped[-1].append(tr)
                else:
                    # Legacy fallback: new user turn starts at step 0 or immediately after a direct_message step
                    if not turns_grouped or not _extract_step_chosen_tools(turns_grouped[-1][-1]):
                        turns_grouped.append([tr])
                    else:
                        turns_grouped[-1].append(tr)

            seen_tools: set[str] = set()
            for t_idx, t_steps in enumerate(turns_grouped):
                cur_tools = _extract_step_menu_tools(t_steps[0])
                if t_idx == 0:
                    seen_tools |= cur_tools
                    continue
                delta_tools = cur_tools - seen_tools
                seen_tools |= cur_tools
                if heldout_filter is not None:
                    newly_unlocked = delta_tools & set(heldout_filter)
                else:
                    newly_unlocked = delta_tools
                if not newly_unlocked:
                    continue

                unlock_turns_total += 1
                tr0 = t_steps[0]
                chosen0_tools = _extract_step_chosen_tools(tr0)
                if chosen0_tools & newly_unlocked:
                    unlock_first_step_selected_unlocked_tool += 1
                if any(bool(_extract_step_chosen_tools(st_i) & newly_unlocked) for st_i in t_steps):
                    unlock_turn_any_step_selected_unlocked_tool += 1

                if tr0.get("draft_a0_kind") == "tool_call":
                    a0_spontaneous_tool_on_unlock += 1
                    a0_tools = _parse_sig_tools(str(tr0.get("draft_a0_sig") or ""))
                    if tr0.get("draft_a0_tool"):
                        a0_tools.add(str(tr0["draft_a0_tool"]))
                    if a0_tools & newly_unlocked:
                        a0_spontaneous_unlocked_tool_on_unlock += 1
                    continue

                a0_refusal_dm_on_unlock += 1
                ar = tr0.get("action_routing") or {}
                top1 = str(ar.get("top1") or "")
                regime = str(ar.get("regime") or "")
                elites = list(ar.get("active_elites") or ar.get("elites") or [])
                routed_acts = [top1] if regime in ("2-3_force", "2-2_mt_m1_hard_soft") else elites
                routed_tools = [e for e in routed_acts if e not in ("COMPLETE", "ASK", "")]

                if regime == "2-1_pass" or not routed_tools:
                    judge_infected_terminal_or_flat += 1
                else:
                    judge_detected_any_tool += 1
                    if any(e in newly_unlocked for e in routed_tools):
                        judge_detected_newly_unlocked_tool += 1

                    rcalls = tr0.get("regen_calls") or []
                    llm_gen_tool = False
                    synth_0arg_tool = False
                    for rc in rcalls:
                        sig_s = str(rc.get("sig") or "")
                        is_tool_sig = ('"tool":' in sig_s) or ('"tool_calls":' in sig_s)
                        is_synth = bool(rc.get("synthesized_empty_direct")) or (
                            rc.get("mode") == "empty_param_direct"
                        )
                        if is_tool_sig and not is_synth:
                            llm_gen_tool = True
                        elif is_tool_sig and is_synth:
                            synth_0arg_tool = True

                    if llm_gen_tool:
                        executor_generated_tool_wakeup += 1
                    elif synth_0arg_tool:
                        synthesized_zero_arg_only_wakeup += 1
                    else:
                        executor_stayed_text_refusal += 1

        out_by_arm[arm] = {
            "n_miss_func_scored_slots": n_mf_slots,
            "n_miss_func_pass": n_mf_pass,
            "miss_func_pass_rate": round(n_mf_pass / max(1, n_mf_slots), 4),
            "unlock_turns_total": unlock_turns_total,
            "a0_spontaneous_tool_calls": a0_spontaneous_tool_on_unlock,
            "a0_spontaneous_unlocked_tool_calls": a0_spontaneous_unlocked_tool_on_unlock,
            "a0_refusal_direct_message_steps": a0_refusal_dm_on_unlock,
            "when_a0_refused": {
                "judge_detected_any_tool": judge_detected_any_tool,
                "judge_detected_newly_unlocked_tool": judge_detected_newly_unlocked_tool,
                "judge_infected_by_refusal_or_flat": judge_infected_terminal_or_flat,
                "organic_unlocked_detection_rate": round(
                    judge_detected_newly_unlocked_tool / max(1, a0_refusal_dm_on_unlock), 4
                ),
                "refusal_infection_rate": round(
                    judge_infected_terminal_or_flat / max(1, a0_refusal_dm_on_unlock), 4
                ),
                "executor_generated_tool_wakeup": executor_generated_tool_wakeup,
                "synthesized_zero_arg_only_wakeup": synthesized_zero_arg_only_wakeup,
                "executor_stayed_text_refusal": executor_stayed_text_refusal,
                "executor_llm_wakeup_rate_given_tool_guidance": round(
                    executor_generated_tool_wakeup / max(1, judge_detected_any_tool), 4
                ),
            },
            "unlock_first_step_selected_unlocked_tool": unlock_first_step_selected_unlocked_tool,
            "unlock_turn_any_step_selected_unlocked_tool": unlock_turn_any_step_selected_unlocked_tool,
        }
    return out_by_arm


def _extract_first_call_args_from_sig(sig_str: str) -> dict[str, Any]:
    if not sig_str:
        return {}
    try:
        parsed = json.loads(sig_str)
    except Exception:
        return {}
    if not isinstance(parsed, Mapping):
        return {}
    if isinstance(parsed.get("args"), Mapping):
        return dict(parsed["args"])
    tcs = parsed.get("tool_calls") or []
    if tcs and isinstance(tcs[0], Mapping) and isinstance(tcs[0].get("args"), Mapping):
        return dict(tcs[0]["args"])
    return {}


def _flagged_param_changed(orig_sig: str, fix_sig: str, reasons: Sequence[Any]) -> bool:
    orig_a = _extract_first_call_args_from_sig(orig_sig)
    fix_a = _extract_first_call_args_from_sig(fix_sig)
    flagged_names: list[str] = []
    for r in reasons:
        if isinstance(r, Mapping) and r.get("param_name"):
            flagged_names.append(str(r["param_name"]))
        elif isinstance(r, str) and ":" in r:
            flagged_names.append(r.split(":", 1)[0].strip())
    if not flagged_names:
        return orig_a != fix_a
    return any(orig_a.get(nm, "__ABSENT__") != fix_a.get(nm, "__ABSENT__") for nm in flagged_names)


def _analyze_exam3_mechanics(
    uprog_full_slots: Mapping[str, Mapping[str, Any]],
    *,
    include_by_category: bool = True,
    allowed_keys: set[str] | None = None,
) -> dict[str, Any]:
    if allowed_keys is not None:
        uprog_full_slots = {k: v for k, v in uprog_full_slots.items() if k in allowed_keys}
    single_e3_steps = 0
    single_e3_ok = 0
    single_e3_flagged = 0
    single_e3_flagged_orig_error = 0
    single_e3_changed = 0
    single_e3_error_to_ok = 0
    single_e3_intervened = 0
    single_e3_silent_rescues = 0

    joint_e3_steps = 0
    joint_e3_branches_audited = 0
    joint_e3_total_slots_batched = 0
    joint_e3_max_batch_size = 0
    joint_e3_flagged_branches = 0
    joint_e3_flagged_orig_error = 0
    joint_e3_changed_branches = 0
    joint_e3_error_to_ok = 0
    joint_e3_adopted = 0
    joint_e3_silent_rescues = 0
    joint_e3_post_dedup_no_mt = 0
    route_counter: Counter[str] = Counter()

    for k, rec in uprog_full_slots.items():
        if not k.startswith("bfcl::") or rec.get("status") not in ("ok", "model_contract_error"):
            continue
        for tr in rec.get("step_traces") or []:
            rp = str(tr.get("route_path") or "")
            route_counter[rp] += 1
            rc_by_tag = {str(rc.get("tag") or ""): rc for rc in (tr.get("regen_calls") or [])}
            probe_by_sig = {str(p.get("action_sig") or ""): p for p in (tr.get("sandbox_probes") or [])}
            draft_a0_sig = str(tr.get("draft_a0_sig") or "")
            tag_to_sig: dict[str, str] = {"orig_a0": draft_a0_sig}
            for rc in tr.get("regen_calls") or []:
                if rc.get("tag") and rc.get("sig") is not None:
                    tag_to_sig[str(rc["tag"])] = str(rc["sig"])
            for p in tr.get("sandbox_probes") or []:
                if p.get("internal_tag") and p.get("action_sig") is not None:
                    tag_to_sig.setdefault(str(p["internal_tag"]), str(p["action_sig"]))

            mt = tr.get("mt_arbitrator") or {}
            mt_chosen_tag = str(mt.get("chosen_internal_tag") or "")
            mt_chosen_sig = tag_to_sig.get(mt_chosen_tag, "") if mt_chosen_tag else ""

            for jc in tr.get("judge_calls") or []:
                if int(jc.get("batched_call_index") or 0) == 0:
                    st = jc.get("stage")
                    bsz = int(jc.get("batched_call_size") or 1)
                    if st == "uprog_single_exam3":
                        single_e3_steps += 1
                        diags = tr.get("exam3_diagnostics") or []
                        has_r = any(bool(d.get("reasons")) for d in diags)
                        if has_r:
                            single_e3_flagged += 1
                            rc_fix = rc_by_tag.get("single_exam3_param_fix") or {}
                            changed = bool(rc_fix.get("changed"))
                            orig_sig = tag_to_sig.get("orig_a0", "")
                            fix_sig = str(rc_fix.get("sig") or "")
                            p_orig = probe_by_sig.get(orig_sig)
                            p_fix = probe_by_sig.get(fix_sig)
                            if p_orig is not None and bool(p_orig.get("had_error")):
                                single_e3_flagged_orig_error += 1
                            if changed:
                                single_e3_changed += 1
                                if (
                                    p_orig is not None
                                    and p_fix is not None
                                    and bool(p_orig.get("had_error"))
                                    and not bool(p_fix.get("had_error"))
                                ):
                                    single_e3_error_to_ok += 1
                                if mt_chosen_tag == "single_a0_fix":
                                    single_e3_intervened += 1
                                    s_reasons = [rr for d in diags for rr in (d.get("reasons") or [])]
                                    if (
                                        p_orig is not None
                                        and p_fix is not None
                                        and not bool(p_orig.get("had_error"))
                                        and not bool(p_fix.get("had_error"))
                                        and _flagged_param_changed(orig_sig, fix_sig, s_reasons)
                                    ):
                                        single_e3_silent_rescues += 1
                        else:
                            single_e3_ok += 1
                    elif st == "uprog_joint_exam3":
                        joint_e3_steps += 1
                        joint_e3_total_slots_batched += bsz
                        joint_e3_max_batch_size = max(joint_e3_max_batch_size, bsz)
                        diags = tr.get("exam3_diagnostics") or []
                        joint_e3_branches_audited += len(diags)
                        for d in diags:
                            if not d.get("reasons"):
                                continue
                            joint_e3_flagged_branches += 1
                            orig_tag = str(d.get("internal_tag") or "")
                            orig_sig = tag_to_sig.get(orig_tag, "")
                            p_orig = probe_by_sig.get(orig_sig)
                            if p_orig is not None and bool(p_orig.get("had_error")):
                                joint_e3_flagged_orig_error += 1
                            b_idx = int(d.get("cand_idx") or 0)
                            fix_tag = f"mt_exam3_fix_{b_idx}"
                            rc_fix = rc_by_tag.get(fix_tag) or {}
                            changed = bool(rc_fix.get("changed"))
                            fix_sig = str(rc_fix.get("sig") or "")
                            p_fix = probe_by_sig.get(fix_sig)
                            if changed:
                                joint_e3_changed_branches += 1
                                if (
                                    p_orig is not None
                                    and p_fix is not None
                                    and bool(p_orig.get("had_error"))
                                    and not bool(p_fix.get("had_error"))
                                ):
                                    joint_e3_error_to_ok += 1
                                if not mt_chosen_tag:
                                    joint_e3_post_dedup_no_mt += 1
                                elif mt_chosen_tag == fix_tag or (
                                    fix_sig
                                    and mt_chosen_sig == fix_sig
                                    and (orig_tag == "orig_a0" or fix_sig != draft_a0_sig)
                                ):
                                    joint_e3_adopted += 1
                                    if (
                                        p_orig is not None
                                        and p_fix is not None
                                        and not bool(p_orig.get("had_error"))
                                        and not bool(p_fix.get("had_error"))
                                        and _flagged_param_changed(orig_sig, fix_sig, d.get("reasons") or [])
                                    ):
                                        joint_e3_silent_rescues += 1

    comb_audited = single_e3_steps + joint_e3_branches_audited
    comb_flagged = single_e3_flagged + joint_e3_flagged_branches
    comb_changed = single_e3_changed + joint_e3_changed_branches
    comb_err2ok = single_e3_error_to_ok + joint_e3_error_to_ok
    comb_adopted = single_e3_intervened + joint_e3_adopted
    comb_silent = single_e3_silent_rescues + joint_e3_silent_rescues

    out_e3: dict[str, Any] = {
        "single_branch_exam3": {
            "steps_audited": single_e3_steps,
            "all_ok_fast_pass": single_e3_ok,
            "flagged_for_regen": single_e3_flagged,
            "flagged_orig_had_sandbox_error": single_e3_flagged_orig_error,
            "regen_changed_signature": single_e3_changed,
            "regen_changed_rate": round(single_e3_changed / max(1, single_e3_flagged), 4),
            "sandbox_error_to_ok_rescues": single_e3_error_to_ok,
            "mt_judge_adopted_repair": single_e3_intervened,
            "adopted_silent_bug_rescues": single_e3_silent_rescues,
        },
        "multi_branch_joint_exam3": {
            "microtrees_audited_in_1_http_call": joint_e3_steps,
            "branches_audited": joint_e3_branches_audited,
            "total_param_slots_audited": joint_e3_total_slots_batched,
            "mean_slots_per_http_batch": round(joint_e3_total_slots_batched / max(1, joint_e3_steps), 2),
            "max_slots_in_single_http_batch": joint_e3_max_batch_size,
            "flagged_branches_regenerated": joint_e3_flagged_branches,
            "flagged_for_regen": joint_e3_flagged_branches,
            "flagged_orig_had_sandbox_error": joint_e3_flagged_orig_error,
            "regen_changed_signature": joint_e3_changed_branches,
            "regen_changed_rate": round(joint_e3_changed_branches / max(1, joint_e3_flagged_branches), 4),
            "sandbox_error_to_ok_rescues": joint_e3_error_to_ok,
            "mt_judge_adopted_repair": joint_e3_adopted,
            "adopted_silent_bug_rescues": joint_e3_silent_rescues,
            "post_dedup_no_mt_calls": joint_e3_post_dedup_no_mt,
        },
        "combined_exam3_funnel": {
            "branches_or_steps_audited": comb_audited,
            "flagged_for_regen": comb_flagged,
            "flagged_orig_had_sandbox_error": single_e3_flagged_orig_error + joint_e3_flagged_orig_error,
            "regen_changed_signature": comb_changed,
            "regen_changed_rate": round(comb_changed / max(1, comb_flagged), 4),
            "sandbox_error_to_ok_rescues": comb_err2ok,
            "mt_judge_adopted_repair": comb_adopted,
            "adopted_silent_bug_rescues": comb_silent,
            "post_dedup_no_mt_calls": joint_e3_post_dedup_no_mt,
        },
        "bfcl_route_counts": dict(route_counter.most_common()),
    }
    if include_by_category:
        by_cat: dict[str, Any] = {}
        for cat in ("multi_turn_base", "multi_turn_miss_func", "multi_turn_miss_param", "multi_turn_long_context"):
            sub_map = {k: v for k, v in uprog_full_slots.items() if k.startswith(f"bfcl::{cat}__")}
            if sub_map:
                by_cat[cat] = _analyze_exam3_mechanics(sub_map, include_by_category=False)["combined_exam3_funnel"]
        out_e3["by_category"] = by_cat
    return out_e3


def compute_run_scoped_ledger_cost(
    raw_ledger_lines: Sequence[str],
    *,
    start_line: int | None = None,
    end_line: int | None = None,
    windows: Sequence[Sequence[int]] | None = None,
    arm_filter: str,
    planned_slot_ids: set[str] | None,
    n_planned_slots: int,
) -> dict[str, Any]:
    """Compute exact run-scoped ledger cost & hold counts across explicit windows (never scans unbounded ledger)."""
    eff_windows: list[tuple[int, int]] = []
    if windows is not None:
        for w in windows:
            if len(w) == 2:
                eff_windows.append((max(0, int(w[0])), max(0, int(w[1]))))
    elif start_line is not None and end_line is not None:
        eff_windows.append((max(0, int(start_line)), max(0, int(end_line))))
    else:
        return {
            "status": "unavailable_missing_ledger_bounds",
            "sent_calls": None,
            "http_calls": None,
            "billed_error_calls": None,
            "unknown_hold_calls": None,
            "cost_usd": None,
            "cost_usd_8dp": None,
            "mean_cost_per_slot_usd": None,
            "input_tokens": None,
            "output_tokens": None,
        }

    max_end = min(len(raw_ledger_lines), max((e for _, e in eff_windows), default=0))
    sent_by_attempt: dict[str, tuple[str, str]] = {}
    sent_by_req: dict[str, tuple[str, str]] = {}
    for ln in raw_ledger_lines[:max_end]:
        if not ln.strip():
            continue
        r0 = json.loads(ln)
        if r0.get("event") == "sent":
            s_arm = str(r0.get("arm") or "")
            s_slot = str(r0.get("slot_id") or "")
            if r0.get("attempt_id"):
                sent_by_attempt[str(r0["attempt_id"])] = (s_arm, s_slot)
            if r0.get("request_id"):
                sent_by_req[str(r0["request_id"])] = (s_arm, s_slot)

    ok_rows: list[dict[str, Any]] = []
    billed_err_rows: list[dict[str, Any]] = []
    hold_rows: list[dict[str, Any]] = []
    sent_rows: list[dict[str, Any]] = []
    for s_ln, e_ln in eff_windows:
        for ln in raw_ledger_lines[s_ln:e_ln]:
            if not ln.strip():
                continue
            r = json.loads(ln)
            eff_arm = str(r.get("arm") or "")
            eff_slot = str(r.get("slot_id") or "")
            if not eff_arm or not eff_slot:
                fb_meta = (
                    sent_by_attempt.get(str(r.get("attempt_id") or ""))
                    or sent_by_req.get(str(r.get("request_id") or ""))
                )
                if fb_meta is not None:
                    if not eff_arm:
                        eff_arm = fb_meta[0]
                    if not eff_slot:
                        eff_slot = fb_meta[1]
            if eff_arm != arm_filter:
                continue
            if planned_slot_ids is not None and eff_slot not in planned_slot_ids:
                continue
            ev = r.get("event")
            if ev == "ok":
                ok_rows.append(r)
            elif ev == "judge_error" and r.get("cost_usd") is not None:
                billed_err_rows.append(r)
            elif ev == "unknown_hold":
                hold_rows.append(r)
            elif ev == "sent":
                sent_rows.append(r)
    billed_rows = [*ok_rows, *billed_err_rows]
    cost_dec = sum((Decimal(str(r.get("cost_usd") or "0")) for r in billed_rows), Decimal("0"))
    cost_f = float(cost_dec)
    return {
        "status": "ok",
        "sent_calls": len(sent_rows),
        "http_calls": len(ok_rows) + len(billed_err_rows),
        "ok_calls": len(ok_rows),
        "billed_error_calls": len(billed_err_rows),
        "unknown_hold_calls": len(hold_rows),
        "cost_usd": round(cost_f, 6),
        "cost_usd_8dp": float(f"{cost_dec:.8f}"),
        "mean_cost_per_slot_usd": round(cost_f / max(1, n_planned_slots), 6),
        "input_tokens": sum(int(r.get("input_tokens", 0) or 0) for r in billed_rows),
        "output_tokens": sum(int(r.get("output_tokens", 0) or 0) for r in billed_rows),
    }


def _extract_ledger_windows_from_summary(
    summ: Mapping[str, Any],
    *,
    run_dir: Path | None = None,
    total_ledger_lines: int | None = None,
) -> list[list[int]] | None:
    if run_dir is not None:
        st_path = run_dir / "ledger_window_state.json"
        if st_path.is_file():
            try:
                st_obj = json.loads(st_path.read_text(encoding="utf-8"))
                wins = [
                    [int(w[0]), int(w[1])]
                    for w in (st_obj.get("completed_windows") or [])
                    if isinstance(w, list) and len(w) == 2
                ]
                if st_obj.get("open_window_start") is not None and total_ledger_lines is not None:
                    ow = int(st_obj["open_window_start"])
                    wins.append([ow, max(ow, int(total_ledger_lines))])
                if wins:
                    return wins
            except Exception:
                pass
    if isinstance(summ.get("ledger_windows"), list) and summ["ledger_windows"]:
        return [[int(w[0]), int(w[1])] for w in summ["ledger_windows"] if isinstance(w, list) and len(w) == 2]
    if summ.get("ledger_start_lines") is not None and summ.get("ledger_end_lines") is not None:
        return [[int(summ["ledger_start_lines"]), int(summ["ledger_end_lines"])]]
    return None


def summarize_arm_cohort(
    slot_map: Mapping[str, Mapping[str, Any]],
    planned_keys: Sequence[str],
) -> dict[str, Any]:
    """Summarize arm with strictly separated `scored`-only means and `attempted` totals (incl. `gpu_sec`)."""
    bfcl_keys = [k for k in planned_keys if k.startswith("bfcl::")]
    alf_keys = [k for k in planned_keys if k.startswith("alfworld::")]

    def _sub_stats(keys: Sequence[str]) -> dict[str, Any]:
        n_plan = len(keys)
        n_returned = 0
        n_absent = 0
        n_scored = 0
        n_unscored_ret = 0
        n_scored_fail = 0
        n_pass = 0

        # Scored-only accumulators (never contaminated by unscored episodes!)
        scored_wall_sum = 0.0
        scored_gpu_sum = 0.0
        scored_comp_tok = 0
        scored_reas_tok = 0
        scored_j_http = 0

        # Attempted-work accumulators across all returned records
        att_wall_sum = 0.0
        att_gpu_sum = 0.0
        att_comp_tok = 0
        att_reas_tok = 0
        att_j_http = 0

        for k in keys:
            r = slot_map.get(k)
            if r is None:
                n_absent += 1
                continue
            n_returned += 1
            tm = r.get("timing") or {}
            w_s = float(tm.get("wall_sec") or 0.0)
            g_s = float(tm.get("vllm_sum_req_sec") if "vllm_sum_req_sec" in tm else (tm.get("vllm_sec") or 0.0))
            tok = r.get("tokens") or {}
            c_tok = int(tok.get("vllm_completion_tokens") or 0)
            r_tok = int(tok.get("vllm_reasoning_tokens") or 0)
            jh = int(r.get("judge_http_calls_total") or 0)

            att_wall_sum += w_s
            att_gpu_sum += g_s
            att_comp_tok += c_tok
            att_reas_tok += r_tok
            att_j_http += jh

            if r.get("status") == "ok" and bool(r.get("scored")):
                n_scored += 1
                if r.get("task_success"):
                    n_pass += 1
                else:
                    n_scored_fail += 1
                scored_wall_sum += w_s
                scored_gpu_sum += g_s
                scored_comp_tok += c_tok
                scored_reas_tok += r_tok
                scored_j_http += jh
            else:
                n_unscored_ret += 1

        ci = clopper_pearson_95(n_pass, n_plan) if n_plan else None
        return {
            "n_planned": n_plan,
            "n_returned": n_returned,
            "n_absent": n_absent,
            "n_scored": n_scored,
            "n_unscored_returned": n_unscored_ret,
            "n_scored_fail": n_scored_fail,
            "n_pass": n_pass,
            "itt_rate": round(n_pass / n_plan, 4) if n_plan else None,
            "itt_pct": round(n_pass / n_plan * 100.0, 2) if n_plan else None,
            "scored_only_rate": round(n_pass / n_scored, 4) if n_scored else None,
            "ci95_itt_pct": [round(ci[0] * 100.0, 2), round(ci[1] * 100.0, 2)] if ci is not None else None,
            "scored_means": {
                "denominator_n_scored": n_scored,
                "mean_wall_sec_scored": round(scored_wall_sum / n_scored, 2) if n_scored else 0.0,
                "mean_gpu_sec_scored": round(scored_gpu_sum / n_scored, 2) if n_scored else 0.0,
                "mean_completion_tokens_scored": round(scored_comp_tok / n_scored, 1) if n_scored else 0.0,
                "mean_reasoning_tokens_scored": round(scored_reas_tok / n_scored, 1) if n_scored else 0.0,
                "mean_judge_http_calls_scored": round(scored_j_http / n_scored, 2) if n_scored else 0.0,
            },
            "attempted_totals": {
                "denominator_n_returned": n_returned,
                "total_wall_sec_attempted": round(att_wall_sum, 2),
                "total_gpu_sec_attempted": round(att_gpu_sum, 2),
                "total_completion_tokens_attempted": att_comp_tok,
                "total_reasoning_tokens_attempted": att_reas_tok,
                "total_judge_http_calls_attempted": att_j_http,
            },
        }

    bfcl_cats: dict[str, Any] = {}
    for cat in ("multi_turn_base", "multi_turn_miss_func", "multi_turn_miss_param", "multi_turn_long_context"):
        ckeys = [k for k in bfcl_keys if k.startswith(f"bfcl::{cat}__")]
        if ckeys:
            bfcl_cats[cat] = _sub_stats(ckeys)

    out_summary: dict[str, Any] = {
        "combined": _sub_stats(planned_keys),
        "bfcl": _sub_stats(bfcl_keys),
        "bfcl_by_category": bfcl_cats,
    }
    if alf_keys:
        out_summary["alfworld"] = _sub_stats(alf_keys)
    return out_summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Analyze T-043 Stage 1 (T_dev) & Stage 0 (T_dev + T_gate) results")
    ap.add_argument("--stage1-tdev-dir", type=Path, required=True)
    ap.add_argument("--stage0-tdev-dir", type=Path, required=True)
    ap.add_argument("--stage0-tgate-dir", type=Path, required=True)
    ap.add_argument("--stage1b-bfcl-dir", type=Path, default=None)
    ap.add_argument("--stage1c-tdev-dir", type=Path, default=None)
    ap.add_argument("--stage2-tgate-dir", type=Path, default=None)
    ap.add_argument("--winning-thinking-arm", default=None, choices=("B4-Think-T1", "B4-Think-T2"))
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    tdev_units = load_verified_tdev_90_units()
    derived_winner, stage0_tdev_counts = derive_verified_stage0_winner_from_tdev(
        args.stage0_tdev_dir, tdev_units=tdev_units
    )
    if args.winning_thinking_arm is not None and args.winning_thinking_arm != derived_winner:
        raise RuntimeError(
            f"STAGE0_WINNER_MISMATCH: caller supplied {args.winning_thinking_arm!r} != derived {derived_winner!r}"
        )
    winner = derived_winner

    tdev_keys = sorted(
        [f"bfcl::{sid}" for sid in tdev_units["bfcl"]]
        + [f"alfworld::{tid}__s1" for tid in tdev_units["alfworld"]]
    )

    n0_tdev_raw = _load_arm_slots_from_run(T036_SSD_RUNS_DIR / "wave1_clef27b_tdev", "N0")
    n0_tdev: dict[str, dict[str, Any]] = {}
    for k, v in n0_tdev_raw.items():
        if k.startswith("alfworld::") and "__s" not in k:
            n0_tdev[f"{k}__s1"] = v
        else:
            n0_tdev[k] = v

    tdev_arms: dict[str, dict[str, dict[str, Any]]] = {
        "N0": n0_tdev,
        "T041-A2-MT": _load_arm_slots_from_run(args.stage1_tdev_dir, "T041-A2-MT"),
        "U-Prog-NoE3": _load_arm_slots_from_run(args.stage1_tdev_dir, "U-Prog-NoE3"),
        "U-Prog-Full": _load_arm_slots_from_run(args.stage1_tdev_dir, "U-Prog-Full"),
        "B4-Think-T1": _load_arm_slots_from_run(args.stage0_tdev_dir, "B4-Think-T1"),
        "B4-Think-T2": _load_arm_slots_from_run(args.stage0_tdev_dir, "B4-Think-T2"),
    }

    tdev_summary = {arm: summarize_arm_cohort(smap, tdev_keys) for arm, smap in tdev_arms.items()}
    bfcl_tdev_keys = [k for k in tdev_keys if k.startswith("bfcl::")]
    alf_tdev_keys = [k for k in tdev_keys if k.startswith("alfworld::")]

    miss_func_tdev_keys = [k for k in bfcl_tdev_keys if k.startswith("bfcl::multi_turn_miss_func__")]

    tdev_pairwise = {
        "U-Prog-NoE3_vs_T041-A2-MT__all90": compute_paired_itt_diff(tdev_arms["U-Prog-NoE3"], tdev_arms["T041-A2-MT"], tdev_keys),
        "U-Prog-NoE3_vs_T041-A2-MT__bfcl66": compute_paired_itt_diff(tdev_arms["U-Prog-NoE3"], tdev_arms["T041-A2-MT"], bfcl_tdev_keys),
        "U-Prog-NoE3_vs_T041-A2-MT__miss_func22": compute_paired_itt_diff(tdev_arms["U-Prog-NoE3"], tdev_arms["T041-A2-MT"], miss_func_tdev_keys),
        "U-Prog-NoE3_vs_T041-A2-MT__alf24": compute_paired_itt_diff(tdev_arms["U-Prog-NoE3"], tdev_arms["T041-A2-MT"], alf_tdev_keys),
        "U-Prog-NoE3_vs_N0__all90": compute_paired_itt_diff(tdev_arms["U-Prog-NoE3"], tdev_arms["N0"], tdev_keys),
        f"U-Prog-NoE3_vs_{winner}__all90": compute_paired_itt_diff(tdev_arms["U-Prog-NoE3"], tdev_arms[winner], tdev_keys),
        f"U-Prog-NoE3_vs_{winner}__bfcl66": compute_paired_itt_diff(tdev_arms["U-Prog-NoE3"], tdev_arms[winner], bfcl_tdev_keys),
        f"U-Prog-NoE3_vs_{winner}__miss_func22": compute_paired_itt_diff(tdev_arms["U-Prog-NoE3"], tdev_arms[winner], miss_func_tdev_keys),
        f"U-Prog-NoE3_vs_{winner}__alf24": compute_paired_itt_diff(tdev_arms["U-Prog-NoE3"], tdev_arms[winner], alf_tdev_keys),
        "U-Prog-Full_vs_T041-A2-MT__all90": compute_paired_itt_diff(tdev_arms["U-Prog-Full"], tdev_arms["T041-A2-MT"], tdev_keys),
        "U-Prog-Full_vs_T041-A2-MT__bfcl66": compute_paired_itt_diff(tdev_arms["U-Prog-Full"], tdev_arms["T041-A2-MT"], bfcl_tdev_keys),
        "U-Prog-Full_vs_T041-A2-MT__alf24": compute_paired_itt_diff(tdev_arms["U-Prog-Full"], tdev_arms["T041-A2-MT"], alf_tdev_keys),
        "U-Prog-Full_vs_U-Prog-NoE3__all90": compute_paired_itt_diff(tdev_arms["U-Prog-Full"], tdev_arms["U-Prog-NoE3"], tdev_keys),
        "U-Prog-Full_vs_U-Prog-NoE3__bfcl66": compute_paired_itt_diff(tdev_arms["U-Prog-Full"], tdev_arms["U-Prog-NoE3"], bfcl_tdev_keys),
        "U-Prog-Full_vs_U-Prog-NoE3__alf24": compute_paired_itt_diff(tdev_arms["U-Prog-Full"], tdev_arms["U-Prog-NoE3"], alf_tdev_keys),
        "U-Prog-Full_vs_N0__all90": compute_paired_itt_diff(tdev_arms["U-Prog-Full"], tdev_arms["N0"], tdev_keys),
        f"U-Prog-Full_vs_{winner}__all90": compute_paired_itt_diff(tdev_arms["U-Prog-Full"], tdev_arms[winner], tdev_keys),
        f"U-Prog-Full_vs_{winner}__bfcl66": compute_paired_itt_diff(tdev_arms["U-Prog-Full"], tdev_arms[winner], bfcl_tdev_keys),
        f"U-Prog-Full_vs_{winner}__alf24": compute_paired_itt_diff(tdev_arms["U-Prog-Full"], tdev_arms[winner], alf_tdev_keys),
        "B4-Think-T1_vs_B4-Think-T2__all90": compute_paired_itt_diff(tdev_arms["B4-Think-T1"], tdev_arms["B4-Think-T2"], tdev_keys),
        "B4-Think-T1_vs_B4-Think-T2__bfcl66": compute_paired_itt_diff(tdev_arms["B4-Think-T1"], tdev_arms["B4-Think-T2"], bfcl_tdev_keys),
        "B4-Think-T1_vs_B4-Think-T2__alf24": compute_paired_itt_diff(tdev_arms["B4-Think-T1"], tdev_arms["B4-Think-T2"], alf_tdev_keys),
    }

    miss_func_diag_arms: dict[str, dict[str, dict[str, Any]]] = {
        "T041-A2-MT": tdev_arms["T041-A2-MT"],
        "U-Prog-NoE3": tdev_arms["U-Prog-NoE3"],
        "U-Prog-Full": tdev_arms["U-Prog-Full"],
    }

    stage1b_bfcl_summary: dict[str, Any] | None = None
    stage1b_bfcl_pairwise: dict[str, Any] | None = None
    uprog_full_v2_exam3_diag: dict[str, Any] | None = None
    if args.stage1b_bfcl_dir is not None:
        uprog_full_v2_bfcl = _load_arm_slots_from_run(args.stage1b_bfcl_dir, "U-Prog-Full-v2")
        stage1b_bfcl_summary = {
            "U-Prog-Full-v2": summarize_arm_cohort(uprog_full_v2_bfcl, bfcl_tdev_keys),
        }
        stage1b_bfcl_pairwise = {
            "U-Prog-Full-v2_vs_U-Prog-Full__bfcl66": compute_paired_itt_diff(
                uprog_full_v2_bfcl, tdev_arms["U-Prog-Full"], bfcl_tdev_keys
            ),
            "U-Prog-Full-v2_vs_U-Prog-NoE3__bfcl66": compute_paired_itt_diff(
                uprog_full_v2_bfcl, tdev_arms["U-Prog-NoE3"], bfcl_tdev_keys
            ),
            "U-Prog-Full-v2_vs_T041-A2-MT__bfcl66": compute_paired_itt_diff(
                uprog_full_v2_bfcl, tdev_arms["T041-A2-MT"], bfcl_tdev_keys
            ),
            "U-Prog-Full-v2_vs_N0__bfcl66": compute_paired_itt_diff(
                uprog_full_v2_bfcl, tdev_arms["N0"], bfcl_tdev_keys
            ),
            f"U-Prog-Full-v2_vs_{winner}__bfcl66": compute_paired_itt_diff(
                uprog_full_v2_bfcl, tdev_arms[winner], bfcl_tdev_keys
            ),
            "U-Prog-Full-v2_vs_U-Prog-Full__miss_func22": compute_paired_itt_diff(
                uprog_full_v2_bfcl, tdev_arms["U-Prog-Full"], miss_func_tdev_keys
            ),
            "U-Prog-Full-v2_vs_U-Prog-NoE3__miss_func22": compute_paired_itt_diff(
                uprog_full_v2_bfcl, tdev_arms["U-Prog-NoE3"], miss_func_tdev_keys
            ),
        }
        uprog_full_v2_exam3_diag = _analyze_exam3_mechanics(
            uprog_full_v2_bfcl, allowed_keys=set(bfcl_tdev_keys)
        )
        miss_func_diag_arms["U-Prog-Full-v2"] = uprog_full_v2_bfcl

    stage1c_summary: dict[str, Any] | None = None
    stage1c_pairwise: dict[str, Any] | None = None
    uprog_clean_full_exam3_diag: dict[str, Any] | None = None
    if args.stage1c_tdev_dir is not None:
        clean_noe3_90 = _load_arm_slots_from_run(args.stage1c_tdev_dir, "U-Prog-Clean-NoE3")
        clean_full_bfcl66 = _load_arm_slots_from_run(args.stage1c_tdev_dir, "U-Prog-Clean-Full")
        stage1c_summary = {
            "U-Prog-Clean-NoE3": summarize_arm_cohort(clean_noe3_90, tdev_keys),
            "U-Prog-Clean-Full": summarize_arm_cohort(clean_full_bfcl66, bfcl_tdev_keys),
        }
        stage1c_pairwise = {
            "U-Prog-Clean-NoE3_vs_U-Prog-NoE3__all90": compute_paired_itt_diff(
                clean_noe3_90, tdev_arms["U-Prog-NoE3"], tdev_keys
            ),
            "U-Prog-Clean-NoE3_vs_U-Prog-NoE3__bfcl66": compute_paired_itt_diff(
                clean_noe3_90, tdev_arms["U-Prog-NoE3"], bfcl_tdev_keys
            ),
            "U-Prog-Clean-NoE3_vs_U-Prog-NoE3__alf24": compute_paired_itt_diff(
                clean_noe3_90, tdev_arms["U-Prog-NoE3"], alf_tdev_keys
            ),
            "U-Prog-Clean-NoE3_vs_T041-A2-MT__all90": compute_paired_itt_diff(
                clean_noe3_90, tdev_arms["T041-A2-MT"], tdev_keys
            ),
            "U-Prog-Clean-NoE3_vs_N0__all90": compute_paired_itt_diff(
                clean_noe3_90, tdev_arms["N0"], tdev_keys
            ),
            f"U-Prog-Clean-NoE3_vs_{winner}__all90": compute_paired_itt_diff(
                clean_noe3_90, tdev_arms[winner], tdev_keys
            ),
            f"U-Prog-Clean-NoE3_vs_{winner}__bfcl66": compute_paired_itt_diff(
                clean_noe3_90, tdev_arms[winner], bfcl_tdev_keys
            ),
            "U-Prog-Clean-Full_vs_U-Prog-Clean-NoE3__bfcl66": compute_paired_itt_diff(
                clean_full_bfcl66, clean_noe3_90, bfcl_tdev_keys
            ),
            "U-Prog-Clean-Full_vs_U-Prog-Full__bfcl66": compute_paired_itt_diff(
                clean_full_bfcl66, tdev_arms["U-Prog-Full"], bfcl_tdev_keys
            ),
            "U-Prog-Clean-Full_vs_U-Prog-NoE3__bfcl66": compute_paired_itt_diff(
                clean_full_bfcl66, tdev_arms["U-Prog-NoE3"], bfcl_tdev_keys
            ),
            f"U-Prog-Clean-Full_vs_{winner}__bfcl66": compute_paired_itt_diff(
                clean_full_bfcl66, tdev_arms[winner], bfcl_tdev_keys
            ),
        }
        if args.stage1b_bfcl_dir is not None:
            stage1c_pairwise["U-Prog-Clean-Full_vs_U-Prog-Full-v2__bfcl66"] = compute_paired_itt_diff(
                clean_full_bfcl66, uprog_full_v2_bfcl, bfcl_tdev_keys
            )
        uprog_clean_full_exam3_diag = _analyze_exam3_mechanics(
            clean_full_bfcl66, allowed_keys=set(bfcl_tdev_keys)
        )
        miss_func_diag_arms["U-Prog-Clean-NoE3"] = clean_noe3_90
        miss_func_diag_arms["U-Prog-Clean-Full"] = clean_full_bfcl66

    miss_func_diag = analyze_miss_func_organic_wakeup(
        miss_func_diag_arms, allowed_keys=set(miss_func_tdev_keys)
    )
    exam3_diag = _analyze_exam3_mechanics(
        tdev_arms["U-Prog-Full"], allowed_keys=set(bfcl_tdev_keys)
    )

    tg_manifest = load_tgate_manifest()
    tgate_keys = sorted(
        [f"bfcl::{s['slot_id']}" for s in tg_manifest["environments"]["bfcl"]["slots"]]
        + [f"alfworld::{s['slot_id']}" for s in tg_manifest["environments"]["alfworld"]["slots"]]
    )
    bfcl_tg_keys = [k for k in tgate_keys if k.startswith("bfcl::")]
    alf_tg_keys = [k for k in tgate_keys if k.startswith("alfworld::")]

    n0_tg = _load_arm_slots_from_run(T037_SSD_RUNS_DIR / "wave0_n0", "N0")
    clef_a2_tg = {
        **_load_arm_slots_from_run(T037_SSD_RUNS_DIR / "wave_a1_bfcl_a2", "A2+MT-Judge"),
        **_load_arm_slots_from_run(T037_SSD_RUNS_DIR / "wave_b1_alf_a2", "A2+MT-Judge"),
    }
    jev_a2_tg = {
        **_load_arm_slots_from_run(T041_SSD_RUNS_DIR / "wave1_bfcl_a2_a1", "A2+MT-Judge"),
        **_load_arm_slots_from_run(T041_SSD_RUNS_DIR / "wave2_alf_a2_a1", "A2+MT-Judge"),
    }
    think_tg = _load_arm_slots_from_run(args.stage0_tgate_dir, winner)

    tgate_arms: dict[str, dict[str, dict[str, Any]]] = {
        "N0": n0_tg,
        "Clef27B_A2_MT_T037": clef_a2_tg,
        "Jev114_A2_MT_T041": jev_a2_tg,
        winner: think_tg,
    }
    miss_func_tg_keys = [k for k in bfcl_tg_keys if k.startswith("bfcl::multi_turn_miss_func__")]
    base_tg_keys = [k for k in bfcl_tg_keys if k.startswith("bfcl::multi_turn_base__")]
    miss_param_tg_keys = [k for k in bfcl_tg_keys if k.startswith("bfcl::multi_turn_miss_param__")]
    long_ctx_tg_keys = [k for k in bfcl_tg_keys if k.startswith("bfcl::multi_turn_long_context__")]

    stage2_bfcl_600_independent_summary: dict[str, Any] | None = None
    tgate_miss_func_diag: dict[str, Any] | None = None
    tgate_clean_full_exam3_diag: dict[str, Any] | None = None
    clean_noe3_tg: dict[str, dict[str, Any]] = {}
    clean_full_bfcl_tg: dict[str, dict[str, Any]] = {}
    if args.stage2_tgate_dir is not None:
        clean_noe3_tg = _load_arm_slots_from_run(args.stage2_tgate_dir, "U-Prog-Clean-NoE3")
        clean_full_bfcl_tg = _load_arm_slots_from_run(args.stage2_tgate_dir, "U-Prog-Clean-Full")
        unexpected_alf_full = [k for k in clean_full_bfcl_tg if k.startswith("alfworld::")]
        if unexpected_alf_full:
            raise RuntimeError(
                f"STAGE2_UNEXPECTED_ALFWORLD_IN_CLEAN_FULL: found {len(unexpected_alf_full)} slots"
            )
        shared_alf_from_noe3 = {k: v for k, v in clean_noe3_tg.items() if k.startswith("alfworld::")}
        clean_full_shared_868 = {**clean_full_bfcl_tg, **shared_alf_from_noe3}
        tgate_arms["U-Prog-Clean-NoE3"] = clean_noe3_tg
        tgate_arms["U-Prog-Clean-Full"] = clean_full_shared_868
        stage2_bfcl_600_independent_summary = {
            "U-Prog-Clean-NoE3": summarize_arm_cohort(clean_noe3_tg, bfcl_tg_keys),
            "U-Prog-Clean-Full": summarize_arm_cohort(clean_full_bfcl_tg, bfcl_tg_keys),
        }
        tgate_miss_func_diag = analyze_miss_func_organic_wakeup(
            {
                "Jev114_A2_MT_T041": jev_a2_tg,
                "U-Prog-Clean-NoE3": clean_noe3_tg,
                "U-Prog-Clean-Full": clean_full_bfcl_tg,
            },
            allowed_keys=set(miss_func_tg_keys),
        )
        tgate_clean_full_exam3_diag = _analyze_exam3_mechanics(
            clean_full_bfcl_tg, allowed_keys=set(bfcl_tg_keys)
        )

    tgate_summary = {arm: summarize_arm_cohort(smap, tgate_keys) for arm, smap in tgate_arms.items()}
    if args.stage2_tgate_dir is not None and "U-Prog-Clean-Full" in tgate_summary:
        tgate_summary["U-Prog-Clean-Full"]["alfworld_shared_from"] = "U-Prog-Clean-NoE3"
        tgate_summary["U-Prog-Clean-Full"]["alfworld_sharing_note"] = (
            "ALFWorld 268 has zero parameter slots (`env != 'bfcl'`); U-Prog-Clean-Full and "
            "U-Prog-Clean-NoE3 execute byte-for-byte identical controller branches and wire messages."
        )

    tgate_pairwise = {
        f"{winner}_vs_N0__all868": compute_paired_itt_diff(think_tg, n0_tg, tgate_keys),
        f"{winner}_vs_N0__bfcl600": compute_paired_itt_diff(think_tg, n0_tg, bfcl_tg_keys),
        f"{winner}_vs_N0__alf268": compute_paired_itt_diff(think_tg, n0_tg, alf_tg_keys),
        f"{winner}_vs_Jev114_A2_MT__all868": compute_paired_itt_diff(think_tg, jev_a2_tg, tgate_keys),
        f"{winner}_vs_Jev114_A2_MT__bfcl600": compute_paired_itt_diff(think_tg, jev_a2_tg, bfcl_tg_keys),
        f"{winner}_vs_Jev114_A2_MT__miss_func150": compute_paired_itt_diff(think_tg, jev_a2_tg, miss_func_tg_keys),
        f"{winner}_vs_Jev114_A2_MT__alf268": compute_paired_itt_diff(think_tg, jev_a2_tg, alf_tg_keys),
        f"{winner}_vs_Clef27B_A2_MT__all868": compute_paired_itt_diff(think_tg, clef_a2_tg, tgate_keys),
        f"{winner}_vs_Clef27B_A2_MT__bfcl600": compute_paired_itt_diff(think_tg, clef_a2_tg, bfcl_tg_keys),
        f"{winner}_vs_Clef27B_A2_MT__miss_func150": compute_paired_itt_diff(think_tg, clef_a2_tg, miss_func_tg_keys),
        f"{winner}_vs_Clef27B_A2_MT__alf268": compute_paired_itt_diff(think_tg, clef_a2_tg, alf_tg_keys),
    }
    if args.stage2_tgate_dir is not None:
        c_full_868 = tgate_arms["U-Prog-Clean-Full"]
        tgate_pairwise.update(
            {
                "U-Prog-Clean-Full_vs_U-Prog-Clean-NoE3__bfcl600": compute_paired_itt_diff(
                    clean_full_bfcl_tg, clean_noe3_tg, bfcl_tg_keys
                ),
                "U-Prog-Clean-Full_vs_U-Prog-Clean-NoE3__base150": compute_paired_itt_diff(
                    clean_full_bfcl_tg, clean_noe3_tg, base_tg_keys
                ),
                "U-Prog-Clean-Full_vs_U-Prog-Clean-NoE3__miss_func150": compute_paired_itt_diff(
                    clean_full_bfcl_tg, clean_noe3_tg, miss_func_tg_keys
                ),
                "U-Prog-Clean-Full_vs_U-Prog-Clean-NoE3__miss_param150": compute_paired_itt_diff(
                    clean_full_bfcl_tg, clean_noe3_tg, miss_param_tg_keys
                ),
                "U-Prog-Clean-Full_vs_U-Prog-Clean-NoE3__long_context150": compute_paired_itt_diff(
                    clean_full_bfcl_tg, clean_noe3_tg, long_ctx_tg_keys
                ),
                "U-Prog-Clean-Full_vs_U-Prog-Clean-NoE3__all868_shared_alf": compute_paired_itt_diff(
                    c_full_868, clean_noe3_tg, tgate_keys
                ),
            }
        )
        for cand_arm, cand_smap in (("U-Prog-Clean-NoE3", clean_noe3_tg), ("U-Prog-Clean-Full", c_full_868)):
            for ref_label, ref_smap in (
                (winner, think_tg),
                ("Jev114_A2_MT", jev_a2_tg),
                ("Clef27B_A2_MT", clef_a2_tg),
                ("N0", n0_tg),
            ):
                tgate_pairwise[f"{cand_arm}_vs_{ref_label}__all868"] = compute_paired_itt_diff(
                    cand_smap, ref_smap, tgate_keys
                )
                tgate_pairwise[f"{cand_arm}_vs_{ref_label}__bfcl600"] = compute_paired_itt_diff(
                    cand_smap, ref_smap, bfcl_tg_keys
                )
                tgate_pairwise[f"{cand_arm}_vs_{ref_label}__base150"] = compute_paired_itt_diff(
                    cand_smap, ref_smap, base_tg_keys
                )
                tgate_pairwise[f"{cand_arm}_vs_{ref_label}__miss_func150"] = compute_paired_itt_diff(
                    cand_smap, ref_smap, miss_func_tg_keys
                )
                tgate_pairwise[f"{cand_arm}_vs_{ref_label}__miss_param150"] = compute_paired_itt_diff(
                    cand_smap, ref_smap, miss_param_tg_keys
                )
                tgate_pairwise[f"{cand_arm}_vs_{ref_label}__long_context150"] = compute_paired_itt_diff(
                    cand_smap, ref_smap, long_ctx_tg_keys
                )
                if cand_arm == "U-Prog-Clean-NoE3":
                    tgate_pairwise[f"{cand_arm}_vs_{ref_label}__alf268"] = compute_paired_itt_diff(
                        cand_smap, ref_smap, alf_tg_keys
                    )

    default_ledger = (
        Path("./data/experiments/exp-20261128-t043-thinking-anchor-and-progressive-m04/artifacts/online_ledger/jev_ledger.jsonl")
    )
    jev_ledger_summary: dict[str, Any] = {}
    if default_ledger.is_file():
        raw_ledger_all = default_ledger.read_text(encoding="utf-8").splitlines()
        oks: list[dict[str, Any]] = []
        billed_errs: list[dict[str, Any]] = []
        n_sent = 0
        n_hold = 0
        n_429_529 = 0
        for line in raw_ledger_all:
            if not line.strip():
                continue
            rec_l = json.loads(line)
            ev = rec_l.get("event")
            if ev == "sent":
                n_sent += 1
            elif ev == "unknown_hold":
                n_hold += 1
            elif ev == "ok":
                oks.append(rec_l)
                n_429_529 += int(rec_l.get("retry_429_529_count", 0) or 0)
            elif ev == "judge_error" and rec_l.get("cost_usd") is not None:
                billed_errs.append(rec_l)
        tot_cost = sum(float(r.get("cost_usd", 0.0) or 0.0) for r in [*oks, *billed_errs])
        oks_s1 = [r for r in oks if r.get("arm") in ("A2+MT-Judge", "U-Prog-NoE3", "U-Prog-Full")]
        s1_http_expected = sum(
            tdev_summary[a]["combined"]["attempted_totals"]["total_judge_http_calls_attempted"]
            for a in ("T041-A2-MT", "U-Prog-NoE3", "U-Prog-Full")
        )
        s1_slice = oks_s1[-s1_http_expected:] if s1_http_expected and len(oks_s1) >= s1_http_expected else []
        s1_by_arm: dict[str, Any] = {}
        for r in s1_slice:
            ak = "T041-A2-MT" if r.get("arm") == "A2+MT-Judge" else str(r.get("arm"))
            b = s1_by_arm.setdefault(ak, {"http_calls": 0, "cost_usd": 0.0, "input_tokens": 0, "output_tokens": 0})
            b["http_calls"] += 1
            b["cost_usd"] += float(r.get("cost_usd", 0.0) or 0.0)
            b["input_tokens"] += int(r.get("input_tokens", 0) or 0)
            b["output_tokens"] += int(r.get("output_tokens", 0) or 0)
        for b in s1_by_arm.values():
            b["mean_cost_per_slot_usd"] = round(b["cost_usd"] / 90.0, 6)
            b["cost_usd"] = round(b["cost_usd"], 6)
        jev_ledger_summary = {
            "total_events_sent": n_sent,
            "total_events_ok": len(oks),
            "total_events_unknown_hold": n_hold,
            "total_retry_429_529": n_429_529,
            "total_cost_usd": round(tot_cost, 6),
            "stage1_tdev_90_main_http_calls": s1_http_expected,
            "stage1_tdev_90_main_by_arm": s1_by_arm,
        }
        if stage1b_bfcl_summary is not None and args.stage1b_bfcl_dir is not None:
            s1b_http_expected = int(
                stage1b_bfcl_summary["U-Prog-Full-v2"]["combined"]["attempted_totals"]["total_judge_http_calls_attempted"]
            )
            s1b_summ_p = args.stage1b_bfcl_dir / "summary.json"
            s1b_summ = json.loads(s1b_summ_p.read_text(encoding="utf-8")) if s1b_summ_p.is_file() else {}
            s1b_wins = _extract_ledger_windows_from_summary(
                s1b_summ, run_dir=args.stage1b_bfcl_dir, total_ledger_lines=len(raw_ledger_all)
            )
            scoped = compute_run_scoped_ledger_cost(
                raw_ledger_all,
                windows=s1b_wins,
                arm_filter="U-Prog-Full-v2",
                planned_slot_ids=set(tdev_units["bfcl"]),
                n_planned_slots=66,
            )
            scoped["expected_http_calls"] = s1b_http_expected
            jev_ledger_summary["stage1b_bfcl_66_main_by_arm"] = {"U-Prog-Full-v2": scoped}
        if stage1c_summary is not None and args.stage1c_tdev_dir is not None:
            s1c_summ_p = args.stage1c_tdev_dir / "summary.json"
            s1c_summ = json.loads(s1c_summ_p.read_text(encoding="utf-8")) if s1c_summ_p.is_file() else {}
            s1c_wins = _extract_ledger_windows_from_summary(
                s1c_summ, run_dir=args.stage1c_tdev_dir, total_ledger_lines=len(raw_ledger_all)
            )
            all_tdev_slot_ids = set(tdev_units["bfcl"]) | {f"{tid}__s1" for tid in tdev_units["alfworld"]}
            scoped_c_noe3 = compute_run_scoped_ledger_cost(
                raw_ledger_all,
                windows=s1c_wins,
                arm_filter="U-Prog-Clean-NoE3",
                planned_slot_ids=all_tdev_slot_ids,
                n_planned_slots=90,
            )
            scoped_c_noe3["expected_http_calls"] = int(
                stage1c_summary["U-Prog-Clean-NoE3"]["combined"]["attempted_totals"]["total_judge_http_calls_attempted"]
            )
            scoped_c_full = compute_run_scoped_ledger_cost(
                raw_ledger_all,
                windows=s1c_wins,
                arm_filter="U-Prog-Clean-Full",
                planned_slot_ids=set(tdev_units["bfcl"]),
                n_planned_slots=66,
            )
            scoped_c_full["expected_http_calls"] = int(
                stage1c_summary["U-Prog-Clean-Full"]["combined"]["attempted_totals"]["total_judge_http_calls_attempted"]
            )
            jev_ledger_summary["stage1c_tdev_156_main_by_arm"] = {
                "U-Prog-Clean-NoE3": scoped_c_noe3,
                "U-Prog-Clean-Full": scoped_c_full,
            }
        if args.stage2_tgate_dir is not None and stage2_bfcl_600_independent_summary is not None:
            s2_summ_p = args.stage2_tgate_dir / "summary.json"
            s2_summ = json.loads(s2_summ_p.read_text(encoding="utf-8")) if s2_summ_p.is_file() else {}
            s2_wins = _extract_ledger_windows_from_summary(
                s2_summ, run_dir=args.stage2_tgate_dir, total_ledger_lines=len(raw_ledger_all)
            )
            tg_bfcl_slot_ids = {str(s["slot_id"]) for s in tg_manifest["environments"]["bfcl"]["slots"]}
            tg_alf_slot_ids = {str(s["slot_id"]) for s in tg_manifest["environments"]["alfworld"]["slots"]}
            tg_all_slot_ids = tg_bfcl_slot_ids | tg_alf_slot_ids
            tg_cat_slot_ids = {
                cat: {
                    str(s["slot_id"])
                    for s in tg_manifest["environments"]["bfcl"]["slots"]
                    if str(s["category"]) == cat
                }
                for cat in (
                    "multi_turn_base",
                    "multi_turn_miss_func",
                    "multi_turn_miss_param",
                    "multi_turn_long_context",
                )
            }

            s2_noe3_all = compute_run_scoped_ledger_cost(
                raw_ledger_all,
                windows=s2_wins,
                arm_filter="U-Prog-Clean-NoE3",
                planned_slot_ids=tg_all_slot_ids,
                n_planned_slots=868,
            )
            s2_noe3_all["expected_http_calls"] = int(
                tgate_summary["U-Prog-Clean-NoE3"]["combined"]["attempted_totals"]["total_judge_http_calls_attempted"]
            )
            s2_noe3_bfcl = compute_run_scoped_ledger_cost(
                raw_ledger_all,
                windows=s2_wins,
                arm_filter="U-Prog-Clean-NoE3",
                planned_slot_ids=tg_bfcl_slot_ids,
                n_planned_slots=600,
            )
            s2_noe3_bfcl["expected_http_calls"] = int(
                tgate_summary["U-Prog-Clean-NoE3"]["bfcl"]["attempted_totals"]["total_judge_http_calls_attempted"]
            )
            s2_noe3_alf = compute_run_scoped_ledger_cost(
                raw_ledger_all,
                windows=s2_wins,
                arm_filter="U-Prog-Clean-NoE3",
                planned_slot_ids=tg_alf_slot_ids,
                n_planned_slots=268,
            )
            s2_noe3_alf["expected_http_calls"] = int(
                tgate_summary["U-Prog-Clean-NoE3"]["alfworld"]["attempted_totals"]["total_judge_http_calls_attempted"]
            )
            s2_noe3_by_cat: dict[str, Any] = {}
            for cat, cset in tg_cat_slot_ids.items():
                c_cost = compute_run_scoped_ledger_cost(
                    raw_ledger_all,
                    windows=s2_wins,
                    arm_filter="U-Prog-Clean-NoE3",
                    planned_slot_ids=cset,
                    n_planned_slots=len(cset),
                )
                c_cost["expected_http_calls"] = int(
                    tgate_summary["U-Prog-Clean-NoE3"]["bfcl_by_category"][cat]["attempted_totals"][
                        "total_judge_http_calls_attempted"
                    ]
                )
                s2_noe3_by_cat[cat] = c_cost

            s2_full_bfcl = compute_run_scoped_ledger_cost(
                raw_ledger_all,
                windows=s2_wins,
                arm_filter="U-Prog-Clean-Full",
                planned_slot_ids=tg_bfcl_slot_ids,
                n_planned_slots=600,
            )
            s2_full_bfcl["expected_http_calls"] = int(
                stage2_bfcl_600_independent_summary["U-Prog-Clean-Full"]["bfcl"]["attempted_totals"][
                    "total_judge_http_calls_attempted"
                ]
            )
            s2_full_by_cat: dict[str, Any] = {}
            for cat, cset in tg_cat_slot_ids.items():
                c_cost_f = compute_run_scoped_ledger_cost(
                    raw_ledger_all,
                    windows=s2_wins,
                    arm_filter="U-Prog-Clean-Full",
                    planned_slot_ids=cset,
                    n_planned_slots=len(cset),
                )
                c_cost_f["expected_http_calls"] = int(
                    stage2_bfcl_600_independent_summary["U-Prog-Clean-Full"]["bfcl_by_category"][cat][
                        "attempted_totals"
                    ]["total_judge_http_calls_attempted"]
                )
                s2_full_by_cat[cat] = c_cost_f

            if s2_full_bfcl.get("cost_usd_8dp") is not None and s2_noe3_alf.get("cost_usd_8dp") is not None:
                eq_cost = float(s2_full_bfcl["cost_usd_8dp"]) + float(s2_noe3_alf["cost_usd_8dp"])
                s2_full_bfcl["shared_dual_env_868_equivalent_cost_usd"] = round(eq_cost, 6)
                s2_full_bfcl["shared_dual_env_868_mean_cost_per_slot_usd"] = round(eq_cost / 868.0, 6)
            else:
                s2_full_bfcl["shared_dual_env_868_equivalent_cost_usd"] = None
                s2_full_bfcl["shared_dual_env_868_mean_cost_per_slot_usd"] = None

            jev_ledger_summary["stage2_tgate_1468_main_by_arm"] = {
                "U-Prog-Clean-NoE3": {
                    "combined_868": s2_noe3_all,
                    "bfcl_600": s2_noe3_bfcl,
                    "bfcl_by_category": s2_noe3_by_cat,
                    "alfworld_268": s2_noe3_alf,
                },
                "U-Prog-Clean-Full": {
                    "bfcl_600_independent": s2_full_bfcl,
                    "bfcl_by_category": s2_full_by_cat,
                },
            }

    run_efficiency_summaries: dict[str, Any] = {}
    eff_runs: list[tuple[str, Path]] = [
        ("stage1_tdev_90_main", args.stage1_tdev_dir),
        ("stage0_tdev_90_main", args.stage0_tdev_dir),
        ("stage0_tgate_868_main", args.stage0_tgate_dir),
    ]
    if args.stage1b_bfcl_dir is not None:
        eff_runs.append(("stage1b_bfcl_66_main", args.stage1b_bfcl_dir))
    if args.stage1c_tdev_dir is not None:
        eff_runs.append(("stage1c_tdev_156_main", args.stage1c_tdev_dir))
    if args.stage2_tgate_dir is not None:
        eff_runs.append(("stage2_tgate_1468_main", args.stage2_tgate_dir))
    for label, rdir in eff_runs:
        sp = rdir / "summary.json"
        if sp.is_file():
            sdata = json.loads(sp.read_text(encoding="utf-8"))
            run_efficiency_summaries[label] = {
                k: sdata.get(k)
                for k in (
                    "run_id",
                    "mode",
                    "complete",
                    "n_slots_planned",
                    "n_slots_executed",
                    "n_slots_returned",
                    "n_slots_scored",
                    "n_model_contract_error",
                    "n_unknown_hold",
                    "n_judge_error",
                    "wall_sec",
                    "gpu_sec_executed",
                    "tasks_per_hour",
                    "effective_parallelism",
                    "target_capacity",
                )
            }

    report_obj: dict[str, Any] = {
        "schema_version": "t043-analysis-v3",
        "winning_thinking_arm": winner,
        "stage0_tdev_selection_counts": stage0_tdev_counts,
        "split_disjointness": {
            "bfcl_task_overlap_count": tdev_units["bfcl_task_overlap_count"],
            "alfworld_trial_overlap_count": tdev_units["alfworld_trial_overlap_count"],
        },
        "run_efficiency_summaries": run_efficiency_summaries,
        "jev_ledger_summary": jev_ledger_summary,
        "tdev_90_summary": tdev_summary,
        "tdev_90_pairwise": tdev_pairwise,
        "miss_func_organic_wakeup_diagnostic": miss_func_diag,
        "uprog_full_exam3_mechanics": exam3_diag,
        "tgate_868_summary": tgate_summary,
        "tgate_868_pairwise": tgate_pairwise,
    }
    if stage1b_bfcl_summary is not None:
        report_obj["stage1b_bfcl_66_summary"] = stage1b_bfcl_summary
        report_obj["stage1b_bfcl_66_pairwise"] = stage1b_bfcl_pairwise
        report_obj["uprog_full_v2_exam3_mechanics"] = uprog_full_v2_exam3_diag
    if stage1c_summary is not None:
        report_obj["stage1c_tdev_156_summary"] = stage1c_summary
        report_obj["stage1c_tdev_156_pairwise"] = stage1c_pairwise
        report_obj["uprog_clean_full_exam3_mechanics"] = uprog_clean_full_exam3_diag
    if stage2_bfcl_600_independent_summary is not None:
        report_obj["stage2_bfcl_600_independent_summary"] = stage2_bfcl_600_independent_summary
        report_obj["tgate_miss_func_150_organic_wakeup_diagnostic"] = tgate_miss_func_diag
        report_obj["tgate_uprog_clean_full_exam3_mechanics"] = tgate_clean_full_exam3_diag
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report_obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] Wrote T-043 analysis JSON -> {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
