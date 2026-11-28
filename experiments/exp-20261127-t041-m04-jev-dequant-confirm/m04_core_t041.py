"""T-041 M04 Controller (`M04T041Controller`): identical to T-040 `M04AccelController` except Fix E2.

Strictly enforces S1.5 approved_design_spec.md §1, §2, §3 & §5:
- Zero mutation of frozen T-035 `state_renderer.py`, frozen T-036 `m04_core.py`, and frozen T-040 `m04_core_accel.py`.
- Preserves 100% of New M04 architecture (4-section `state_text` WITH `### Current 4B Draft (a_0)`,
  `A2+MT-Judge` / `A1+MT-Judge` / `A1-NoMT` / `N0`, `Q2-B` open, `M_max=3`, and frozen T-036 `scale_probs_temp`
  with its `eps=1e-12` numerical floor).
- Implements ONLY approved Fix E2 (`is_all_terminal_agreement`):
  When `action_a0["kind"] == "direct_message"` AND all active routed candidate actions are terminal
  no-tool replies (`COMPLETE` or `ASK`):
    1) `regime in ("2-3_force", "2-2_mt_m1_hard_soft")` with `top1_act in ("COMPLETE", "ASK")`, OR
    2) `regime == "2-2_mt_multi_elite"` with `all(e in ("COMPLETE", "ASK") for e in rt["elites"])`:
  short-circuits directly to `resp_a0` (`route_path = "action_terminal_agree_pass_a0"`, `intervened = False`),
  preserving 100% of routed tool elites while avoiding redundant `COMPLETE/ASK` regenerations and `MT-Judge`
  calls (note: under `tool_choice="auto"`, `T-041 vs T-040` evaluates the joint `E1 + E2` effect).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
import sys
import time
from typing import Any, Callable, Mapping, Sequence

EXP_DIR = Path(__file__).resolve().parent
WORKTREE_ROOT = EXP_DIR.parents[1]
T035_DIR = WORKTREE_ROOT / "experiments" / "exp-20261125-t035-local-decision-model-arena"
T036_DIR = WORKTREE_ROOT / "experiments" / "exp-20261125-t036-m04-online-harness"
T040_DIR = WORKTREE_ROOT / "experiments" / "exp-20261127-t040-m04-jev-confirm"
for _p in (str(T035_DIR), str(T036_DIR), str(T040_DIR), str(EXP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import state_renderer as sr  # type: ignore  # noqa: E402
from calibrate_m04_thresholds import (  # type: ignore  # noqa: E402
    compute_m_star,
    route_action_state,
    sorted_distribution,
)
from decision_client import DecisionRequest  # type: ignore  # noqa: E402
from m04_core import (  # type: ignore  # noqa: E402
    SandboxProbeOutcome,
    append_ephemeral_system_guidance,
    build_action_advisory_guidance,
    build_action_directive_guidance,
    build_mt_judge_request,
    build_param_advisory_guidance,
    build_param_directive_guidance,
    canonical_action_signature,
    extract_draft_action_from_response,
    is_same_action_as_draft,
    try_empty_param_direct_response,
)
from m04_core_accel import (  # type: ignore  # noqa: E402
    JudgeFatalAbort,
    M04AccelController,
    _accepts_kwarg,
)

TERMINAL_ACTIONS: frozenset[str] = frozenset({"COMPLETE", "ASK"})


def is_all_terminal_agreement(
    action_a0: Mapping[str, Any],
    top1_act: str,
    rt: Mapping[str, Any],
) -> bool:
    """Fix E2: True iff `a_0` is already `direct_message` AND every active routed action is in `{"COMPLETE", "ASK"}`."""
    if str(action_a0.get("kind") or "") != "direct_message" or action_a0.get("tool_name"):
        return False
    regime = str(rt.get("regime") or "")
    if regime in ("2-3_force", "2-2_mt_m1_hard_soft"):
        return str(top1_act).strip() in TERMINAL_ACTIONS
    if regime == "2-2_mt_multi_elite":
        elites = list(rt.get("elites") or [])
        return bool(elites) and all(str(e).strip() in TERMINAL_ACTIONS for e in elites)
    return False


class M04T041Controller(M04AccelController):
    """Subclasses frozen T-040 `M04AccelController` adding ONLY the 3-line Fix E2 terminal short-circuit."""

    def run_step(
        self,
        *,
        env: str,
        step_idx: int,
        system_instructions: str,
        tools: Sequence[Mapping[str, Any]],
        messages: Sequence[Mapping[str, Any]],
        allowed_actions: Sequence[str],
        action_descriptions: Mapping[str, str] | None,
        admissible_commands: Sequence[str] | None,
        executor_generate_fn: Callable[..., dict[str, Any]],
        sandbox_probe_fn: Callable[[dict[str, Any]], SandboxProbeOutcome],
        sandbox_probe_batch_fn: Callable[[Sequence[dict[str, Any]]], list[SandboxProbeOutcome]] | None = None,
        alfworld_cmd_renderer: Callable[[str, Mapping[str, Any]], str] | None = None,
    ) -> dict[str, Any]:
        base_messages = [deepcopy(dict(m)) for m in messages]
        exec_accepts_gen_idx = _accepts_kwarg(executor_generate_fn, "gen_idx")
        next_gen_idx = 0

        def _invoke_exec(req_msgs: list[dict[str, Any]], tag: str, g_idx: int) -> dict[str, Any]:
            if exec_accepts_gen_idx:
                return executor_generate_fn(req_msgs, tag, gen_idx=g_idx)
            return executor_generate_fn(req_msgs, tag)

        t_a0 = time.perf_counter()
        resp_a0 = _invoke_exec(base_messages, "draft_a0", next_gen_idx)
        draft_a0_wall_sec = time.perf_counter() - t_a0
        next_gen_idx += 1
        action_a0 = extract_draft_action_from_response(
            resp_a0, env=env, alfworld_cmd_renderer=alfworld_cmd_renderer
        )
        sig_a0 = canonical_action_signature(action_a0, env=env)

        trace: dict[str, Any] = {
            "arm": self.arm,
            "env": env,
            "step_idx": step_idx,
            "draft_a0_kind": action_a0["kind"],
            "draft_a0_tool": action_a0.get("tool_name"),
            "draft_a0_cmd": action_a0.get("command_text"),
            "draft_a0_sig": sig_a0,
            "draft_a0_wall_sec": round(draft_a0_wall_sec, 4),
            "regen_wall_sec": 0.0,
            "judge_calls": [],
            "regen_calls": [],
            "sandbox_probes": [],
            "intervened": False,
            "route_path": "N0_direct",
        }
        if self.capture_wire:
            trace["draft_a0_wire"] = {
                "messages_count": len(base_messages),
                "system_tail": str(base_messages[0].get("content") or "")[-300:] if base_messages else "",
                "draft_action": action_a0,
            }

        if self.arm == "N0":
            return {"chosen_response": resp_a0, "chosen_action": action_a0, "trace": trace}

        # Clean 4-section English state shared by ALL Judge stages (frozen state_renderer.py, draft a_0 preserved)
        state_text = sr.render_clean_state(
            system_instructions=system_instructions,
            tools=tools,
            messages=base_messages,
            draft_action=action_a0,
            admissible_commands=admissible_commands,
            env=env,
        )

        # ---- Branch A1: Level-1 Diagnosis -> L2A (P2 no-microtree fan-out) or L2B (Action routing) ----
        if self.arm in ("A1+MT-Judge", "A1-NoMT"):
            has_params = sr.draft_needs_param_review(action_a0, tools)
            q_l1 = sr.build_exam2_question(has_params_or_extra=has_params)
            req_l1 = DecisionRequest(
                state_text=state_text,
                instructions=q_l1["instructions"],
                criteria=q_l1["criteria"],
                metadata={"stage": "a1_l1", "env": env},
            )
            l1_probs, _ = self._call_judge(req_l1, level_key="l1", step_idx=step_idx, trace=trace)
            l1_ranked = sorted_distribution(l1_probs)
            l1_top, l1_p1 = l1_ranked[0]
            l1_d1 = l1_p1 - (l1_ranked[1][1] if len(l1_ranked) > 1 else 0.0)
            l1_k = len(l1_ranked)
            l1p_cfg = self.profile["l1_and_param_routing"]
            trace["a1_l1"] = {"top": l1_top, "p1": round(l1_p1, 6), "delta1": round(l1_d1, 6), "k": l1_k}

            if l1_top == "PASS" or not (l1_d1 >= float(l1p_cfg["tau_l1_cliff"]) and l1_p1 > 1.0 / l1_k):
                trace["route_path"] = "a1_l1_pass_or_no_cliff"
                return {"chosen_response": resp_a0, "chosen_action": action_a0, "trace": trace}

            if l1_top == "PARAM_ERROR":
                tname = str(action_a0.get("tool_name") or "")
                actual_args = sr._parse_tool_arguments(action_a0.get("arguments"))
                slots = sr.build_param_review_slots(tool_name=tname, tools=tools, actual_args=actual_args)
                reqs_l2a: list[DecisionRequest] = []
                for idx, slot in enumerate(slots):
                    q_slot = sr.build_exam3_slot_question(tool_name=tname, all_slots=slots, target_slot=slot)
                    reqs_l2a.append(
                        DecisionRequest(
                            state_text=state_text,
                            instructions=q_slot["instructions"],
                            criteria=q_slot["criteria"],
                            question_id=f"param_{idx}",
                            metadata={"stage": "a1_l2a_param", "param": slot["param_name"]},
                        )
                    )
                batch_results = self._call_judge_batch(
                    reqs_l2a, level_key="param", step_idx=step_idx, trace=trace
                )
                reasons_e: list[dict[str, Any]] = []
                any_slot_23 = False
                for slot, (sp_probs, _sp_log) in zip(slots, batch_results):
                    sp_ranked = sorted_distribution(sp_probs)
                    sp_top, sp_p1 = sp_ranked[0]
                    sp_d1 = sp_p1 - (sp_ranked[1][1] if len(sp_ranked) > 1 else 0.0)
                    if sp_top != "OK" and sp_d1 >= float(l1p_cfg["tau_param_cliff"]) and sp_p1 > 0.25:
                        reasons_e.append(
                            {
                                "param_name": slot["param_name"],
                                "reason": sp_top,
                                "p1": round(sp_p1, 6),
                                "delta1": round(sp_d1, 6),
                            }
                        )
                        if sp_p1 >= float(l1p_cfg["tau_abs_top1_param"]) and sp_d1 >= float(
                            l1p_cfg["tau_abs_gap_param"]
                        ):
                            any_slot_23 = True

                trace["a1_l2a_reasons"] = reasons_e
                if not reasons_e:
                    trace["route_path"] = "a1_l2a_p2_21_empty_E_pass"
                    return {"chosen_response": resp_a0, "chosen_action": action_a0, "trace": trace}

                l1_is_23 = l1_p1 >= float(l1p_cfg["tau_abs_top1_l1"]) and l1_d1 >= float(
                    l1p_cfg["tau_abs_gap_l1"]
                )
                if l1_is_23 and any_slot_23:
                    guidance = build_param_directive_guidance(tname, reasons_e)
                    tag = "p2_param_directive"
                    trace["route_path"] = "a1_l2a_p2_23_directive"
                else:
                    guidance = build_param_advisory_guidance(tname, reasons_e)
                    tag = "p2_param_advisory"
                    trace["route_path"] = "a1_l2a_p2_mid_advisory"

                regen_msgs = append_ephemeral_system_guidance(base_messages, guidance)
                t_rp = time.perf_counter()
                resp_p = _invoke_exec(regen_msgs, tag, next_gen_idx)
                trace["regen_wall_sec"] = round(trace["regen_wall_sec"] + (time.perf_counter() - t_rp), 4)
                next_gen_idx += 1
                act_p = extract_draft_action_from_response(
                    resp_p, env=env, alfworld_cmd_renderer=alfworld_cmd_renderer
                )
                sig_p = canonical_action_signature(act_p, env=env)
                regen_log: dict[str, Any] = {"tag": tag, "sig": sig_p, "changed": sig_p != sig_a0}
                if self.capture_wire:
                    regen_log["guidance"] = guidance
                    regen_log["injected_system_tail"] = str(regen_msgs[0].get("content") or "")[-500:]
                trace["regen_calls"].append(regen_log)
                trace["intervened"] = sig_p != sig_a0
                return {"chosen_response": resp_p, "chosen_action": act_p, "trace": trace}

        # ---- Shared Action Menu & §3 Mutually Exclusive 3-State Cliff Routing (A1 L2B and A2) ----
        q_act = sr.build_exam1_question(
            allowed_actions=allowed_actions,
            action_descriptions=action_descriptions,
            env=env,
        )
        req_act = DecisionRequest(
            state_text=state_text,
            instructions=q_act["instructions"],
            criteria=q_act["criteria"],
            metadata={"stage": "a2_action" if self.arm == "A2+MT-Judge" else "a1_l2b_action", "env": env},
        )
        act_probs, _ = self._call_judge(req_act, level_key="action", step_idx=step_idx, trace=trace)

        act_cfg = self.profile["action_routing"]
        ranked_act = sorted_distribution(act_probs)
        top1_act = ranked_act[0][0]
        rt = route_action_state(
            act_probs,
            tau_abs_top1=float(act_cfg["tau_abs_top1"]),
            tau_abs_gap=float(act_cfg["tau_abs_gap"]),
            tau_mass=float(act_cfg["tau_mass"]),
            tau_cliff=float(act_cfg["tau_cliff"]),
            m_max=self.m_max,
        )
        rt["counterfactual_m_star"] = {
            str(mm): compute_m_star(ranked_act, tau_cliff=float(act_cfg["tau_cliff"]), m_max=mm)
            for mm in (2, 3, 4)
        }
        trace["action_routing"] = rt

        if is_same_action_as_draft(action_a0, top1_act, env=env):
            trace["route_path"] = "action_agree_pass_a0"
            return {"chosen_response": resp_a0, "chosen_action": action_a0, "trace": trace}

        regime = rt["regime"]
        if regime == "2-1_pass":
            trace["route_path"] = "action_21_flat_pass_a0"
            return {"chosen_response": resp_a0, "chosen_action": action_a0, "trace": trace}

        # ---- Fix E2: Strict Outcome-Preserving Terminal-Action Equivalence Short-Circuit ----
        if is_all_terminal_agreement(action_a0, top1_act, rt):
            trace["route_path"] = "action_terminal_agree_pass_a0"
            return {"chosen_response": resp_a0, "chosen_action": action_a0, "trace": trace}

        def _prepare_guided_spec(
            target_act: str, mode: str, tag: str
        ) -> dict[str, Any]:
            nonlocal next_gen_idx
            if mode == "directive":
                empty_direct = try_empty_param_direct_response(target_act, tools)
                if empty_direct is not None:
                    act_d = extract_draft_action_from_response(
                        empty_direct, env=env, alfworld_cmd_renderer=alfworld_cmd_renderer
                    )
                    return {
                        "direct": True,
                        "tag": tag,
                        "mode": "empty_param_direct",
                        "target": target_act,
                        "response": empty_direct,
                        "action": act_d,
                        "rlog": {
                            "tag": tag,
                            "mode": "empty_param_direct",
                            "target": target_act,
                            "sig": canonical_action_signature(act_d, env=env),
                        },
                    }
                guidance = build_action_directive_guidance(target_act, env=env)
            else:
                guidance = build_action_advisory_guidance(target_act, env=env)
            regen_msgs = append_ephemeral_system_guidance(base_messages, guidance)
            assigned_gen_idx = next_gen_idx
            next_gen_idx += 1
            return {
                "direct": False,
                "tag": tag,
                "mode": mode,
                "target": target_act,
                "guidance": guidance,
                "regen_msgs": regen_msgs,
                "gen_idx": assigned_gen_idx,
            }

        def _run_prepared_spec(spec: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
            if spec["direct"]:
                return spec["response"], spec["action"], spec["rlog"]
            resp_g = _invoke_exec(spec["regen_msgs"], spec["tag"], spec["gen_idx"])
            act_g = extract_draft_action_from_response(
                resp_g, env=env, alfworld_cmd_renderer=alfworld_cmd_renderer
            )
            rlog: dict[str, Any] = {
                "tag": spec["tag"],
                "mode": spec["mode"],
                "target": spec["target"],
                "sig": canonical_action_signature(act_g, env=env),
            }
            if self.capture_wire:
                rlog["guidance"] = spec["guidance"]
                rlog["injected_system_tail"] = str(spec["regen_msgs"][0].get("content") or "")[-500:]
            return resp_g, act_g, rlog

        if regime == "2-3_force":
            spec = _prepare_guided_spec(top1_act, "directive", "action_23_directive")
            t_rd = time.perf_counter()
            resp_d, act_d, rlog_d = _run_prepared_spec(spec)
            if not spec["direct"]:
                trace["regen_wall_sec"] = round(trace["regen_wall_sec"] + (time.perf_counter() - t_rd), 4)
            trace["regen_calls"].append(rlog_d)
            trace["route_path"] = "action_23_direct_force"
            trace["intervened"] = canonical_action_signature(act_d, env=env) != sig_a0
            return {"chosen_response": resp_d, "chosen_action": act_d, "trace": trace}

        if self.arm == "A1-NoMT":
            trace["route_path"] = f"a1_nomt_skip_{regime}_pass_a0"
            return {"chosen_response": resp_a0, "chosen_action": action_a0, "trace": trace}

        branch_plan: list[tuple[str, str, dict[str, Any]]] = []
        if regime == "2-2_mt_m1_hard_soft":
            branch_plan.append(
                ("branch_adv_1", f"advisory({top1_act})", _prepare_guided_spec(top1_act, "advisory", "mt_adv_1"))
            )
            branch_plan.append(
                ("branch_dir_1", f"directive({top1_act})", _prepare_guided_spec(top1_act, "directive", "mt_dir_1"))
            )
        else:
            for idx, elite_act in enumerate(rt["elites"], start=1):
                branch_plan.append(
                    (
                        f"branch_dir_{idx}",
                        f"directive({elite_act})",
                        _prepare_guided_spec(elite_act, "directive", f"mt_dir_{idx}"),
                    )
                )

        llm_indices = [i for i, (_bid, _lbl, sp) in enumerate(branch_plan) if not sp["direct"]]
        results_by_idx: dict[int, tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = {}
        for i, (_bid, _lbl, sp) in enumerate(branch_plan):
            if sp["direct"]:
                results_by_idx[i] = _run_prepared_spec(sp)

        t_rg = time.perf_counter()
        if self.parallel_microtree_regen and len(llm_indices) > 1:
            with ThreadPoolExecutor(max_workers=len(llm_indices)) as pool:
                futs = {pool.submit(_run_prepared_spec, branch_plan[i][2]): i for i in llm_indices}
                for fut, i in ((f, idx) for f, idx in futs.items()):
                    results_by_idx[i] = fut.result()
        else:
            for i in llm_indices:
                results_by_idx[i] = _run_prepared_spec(branch_plan[i][2])
        if llm_indices:
            trace["regen_wall_sec"] = round(trace["regen_wall_sec"] + (time.perf_counter() - t_rg), 4)

        raw_branches: list[dict[str, Any]] = [
            {"branch_id": "branch_a0", "label": "draft_a0", "response": resp_a0, "action": action_a0, "sig": sig_a0}
        ]
        for i, (bid, lbl, _sp) in enumerate(branch_plan):
            resp_b, act_b, rlog_b = results_by_idx[i]
            trace["regen_calls"].append(rlog_b)
            raw_branches.append(
                {
                    "branch_id": bid,
                    "label": lbl,
                    "response": resp_b,
                    "action": act_b,
                    "sig": canonical_action_signature(act_b, env=env),
                }
            )

        dedup_by_sig: dict[str, dict[str, Any]] = {}
        dedup_branches: list[dict[str, Any]] = []
        for rb in raw_branches:
            s = rb["sig"]
            if s in dedup_by_sig:
                dedup_by_sig[s]["consensus_count"] += 1
                dedup_by_sig[s]["source_labels"].append(rb["label"])
            else:
                entry = {
                    "branch_id": rb["branch_id"],
                    "response": rb["response"],
                    "action": rb["action"],
                    "sig": s,
                    "consensus_count": 1,
                    "source_labels": [rb["label"]],
                }
                dedup_by_sig[s] = entry
                dedup_branches.append(entry)

        if len(dedup_branches) == 1:
            trace["route_path"] = f"{regime}_all_converged_to_a0"
            return {"chosen_response": resp_a0, "chosen_action": action_a0, "trace": trace}

        if sandbox_probe_batch_fn is not None and len(dedup_branches) > 1:
            probes = sandbox_probe_batch_fn([br["action"] for br in dedup_branches])
            if len(probes) != len(dedup_branches):
                raise RuntimeError(
                    f"SANDBOX_PROBE_BATCH_MISMATCH: expected {len(dedup_branches)}, got {len(probes)}"
                )
        else:
            probes = [sandbox_probe_fn(br["action"]) for br in dedup_branches]

        for br, probe in zip(dedup_branches, probes):
            br["probe"] = probe
            trace["sandbox_probes"].append(
                {
                    "branch_id": br["branch_id"],
                    "source_labels": list(br["source_labels"]),
                    "consensus_count": br["consensus_count"],
                    "action_sig": probe.action_sig,
                    "had_error": probe.had_error,
                    "won": probe.won,
                    "is_direct_reply": probe.is_direct_reply,
                    "obs_text_preview": probe.obs_text[:400],
                    "obs_text_chars": len(probe.obs_text),
                }
            )

        by_id = {b["branch_id"]: b for b in dedup_branches}

        req_mt = build_mt_judge_request(
            system_instructions=system_instructions,
            tools=tools,
            messages=base_messages,
            admissible_commands=admissible_commands,
            env=env,
            dedup_branches=dedup_branches,
        )
        mt_probs, _ = self._call_judge(req_mt, level_key="mt_judge", step_idx=step_idx, trace=trace)
        mt_ranked = sorted_distribution(mt_probs)
        top_bid, top_p = mt_ranked[0]
        second_p = mt_ranked[1][1] if len(mt_ranked) > 1 else 0.0
        if (top_p - second_p) < 1e-6:
            chosen_id = "branch_a0"
            mt_reason = "mt_judge_tie_fallback_a0"
        else:
            chosen_id = top_bid
            mt_reason = "mt_judge_selected"

        trace["mt_arbitrator"] = {
            "type": "MT-Judge",
            "chosen_branch_id": chosen_id,
            "reason": mt_reason,
            "calibrated_probabilities": mt_probs,
        }
        trace["route_path"] = f"{regime}__mt_judge__{mt_reason}"

        chosen_br = by_id.get(chosen_id, dedup_branches[0])
        trace["intervened"] = chosen_br["sig"] != sig_a0
        return {
            "chosen_response": chosen_br["response"],
            "chosen_action": chosen_br["action"],
            "trace": trace,
        }


__all__ = [
    "JudgeFatalAbort",
    "M04T041Controller",
    "TERMINAL_ACTIONS",
    "is_all_terminal_agreement",
]
