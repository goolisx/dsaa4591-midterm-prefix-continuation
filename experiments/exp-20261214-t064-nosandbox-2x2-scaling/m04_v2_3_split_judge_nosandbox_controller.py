"""Unified 2×2 Split-Judge `Clean-MT-NoSandbox` Controller for T-064.

Strictly implements S1.5 `approved_design_spec.md` (`c2c36b00...`) `WB-01`..`WB-06` & `WB-08`:
- Subclasses frozen `T-050` `M04V23SplitJudgeNoE3Controller` (`3c130c39...`) across ALL 4 judge-seat cells
  `(Stage-1 Blind Exam I, Stage-3 Anonymized MT-Judge) ∈ {Self, Jev}²`:
  1. `SelfExam1-SelfMT-NoSandbox`
  2. `SelfExam1-JevMT-NoSandbox`
  3. `JevExam1-SelfMT-NoSandbox`
  4. `JevExam1-JevMT-NoSandbox`
- Keeps Stage-1 concurrent `draft_a0 || Blind Exam I` (3-section draftless `base_state`), Confidence-Cliff Gate
  7-step routing (`m_max=3`), `v2.3` whitelist + `post_gt_zero_arg_guard`, zero-fake-`user` Stage-2 constrained
  generation (`pure_named_tool_choice` / `empty_param_direct` / `system_directive` + `"none"`), and canonical
  dedup `100%` identical to `T-050 / T-051 / T-052 / T-057 C2`.
- Single controlled change: Stage-3 `>= 2`-branch arbitration NEVER executes 1-step cloned sandbox probes
  (`len(trace["sandbox_probes"]) == 0`), calling frozen `T-057` `build_nosandbox_anonymized_mt_judge_request`
  (`uprog_mt_judge_nosandbox`, bare `slot_id` deterministic shuffle, zero sandbox fields, `< 1e-6` tie fallback
  to `contains_a0`).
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
T041_DIR = WORKTREE_ROOT / "experiments" / "exp-20261127-t041-m04-jev-dequant-confirm"
T043_DIR = WORKTREE_ROOT / "experiments" / "exp-20261128-t043-thinking-anchor-and-progressive-m04"
T050_DIR = WORKTREE_ROOT / "experiments" / "exp-20261130-t050-protocol-and-mt-ablation"
T057_DIR = WORKTREE_ROOT / "experiments" / "exp-20261204-t057-m04v23-component-ablation"
for _p in (
    str(EXP_DIR),
    str(T057_DIR),
    str(T050_DIR),
    str(T043_DIR),
    str(T041_DIR),
    str(T040_DIR),
    str(T036_DIR),
    str(T035_DIR),
):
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
    build_action_directive_guidance,
    canonical_action_signature,
    extract_draft_action_from_response,
    is_same_action_as_draft,
    try_empty_param_direct_response,
)
from m04_core_accel import JudgeFatalAbort, _accepts_kwarg  # type: ignore  # noqa: E402
from m04_core_t041 import TERMINAL_ACTIONS  # type: ignore  # noqa: E402
from m04_v2_3_component_ablation_controller import (  # type: ignore  # noqa: E402
    _assert_zero_fake_user_injection,
    build_nosandbox_anonymized_mt_judge_request,
)
from m04_v2_3_split_judge_controller import (  # type: ignore  # noqa: E402
    M04V23SplitJudgeNoE3Controller,
    _classify_judge_abort_status,
    _extract_usage_summary,
)
from m04_v2_renderer import render_base_state  # type: ignore  # noqa: E402
from t064_frozen_guard import (  # noqa: E402
    FROZEN_JEV_FAMILY,
    FROZEN_JEV_SLUG,
    FROZEN_M1A_FAMILY,
    FROZEN_M_MAX,
    get_executor_spec,
    validate_arm,
)


def _validate_judge_client(client: Any, *, kind: str, executor_slug: str, seat_label: str) -> None:
    if client is None:
        raise ValueError(f"{seat_label} requires non-None decision client")
    fam = getattr(client, "model_family", None)
    slug = getattr(client, "model_slug", None)
    if kind == "jev":
        if fam != FROZEN_JEV_FAMILY or slug != FROZEN_JEV_SLUG:
            raise ValueError(
                f"{seat_label} requires ({FROZEN_JEV_FAMILY!r}, {FROZEN_JEV_SLUG!r}), got ({fam!r}, {slug!r})"
            )
    elif kind == "self":
        if fam != FROZEN_M1A_FAMILY or slug != executor_slug:
            raise ValueError(
                f"{seat_label} requires ({FROZEN_M1A_FAMILY!r}, {executor_slug!r}), got ({fam!r}, {slug!r})"
            )
    else:
        raise ValueError(f"Unsupported judge kind={kind!r}")


class M04V23SplitJudgeNoSandboxController(M04V23SplitJudgeNoE3Controller):
    """Split-judge `Clean-MT-NoSandbox` controller covering all 4 `{Self, Jev}²` cells with zero sandbox probes."""

    def __init__(
        self,
        *,
        arm: str,
        executor_slug: str,
        action_judge_client: Any,
        action_calibration_profile: Mapping[str, Any],
        mt_judge_client: Any,
        mt_calibration_profile: Mapping[str, Any],
        m_max: int = FROZEN_M_MAX,
        capture_wire: bool = False,
        slot_id: str = "",
        ledger_slot_id: str = "none",
        parallel_microtree_regen: bool = True,
    ) -> None:
        arm_spec = validate_arm(arm)
        get_executor_spec(executor_slug)
        if not action_calibration_profile or not mt_calibration_profile:
            raise ValueError(f"arm={arm} requires non-empty action and mt calibration profiles")
        if int(m_max) != FROZEN_M_MAX:
            raise ValueError(f"m_max must be {FROZEN_M_MAX}, got {m_max}")

        _validate_judge_client(
            action_judge_client,
            kind=str(arm_spec["action_judge_kind"]),
            executor_slug=executor_slug,
            seat_label=f"{arm}.action_judge_client",
        )
        _validate_judge_client(
            mt_judge_client,
            kind=str(arm_spec["mt_judge_kind"]),
            executor_slug=executor_slug,
            seat_label=f"{arm}.mt_judge_client",
        )

        if arm_spec["uses_jev"]:
            if not ledger_slot_id or ledger_slot_id == "none":
                raise ValueError(f"{arm} requires a non-empty namespaced ledger_slot_id")
        else:
            if ledger_slot_id != "none":
                raise ValueError(f"{arm} ledger_slot_id must be 'none', got {ledger_slot_id!r}")

        self.arm = str(arm)
        self.arm_spec = arm_spec
        self.executor_slug = str(executor_slug)
        self.action_judge_client = action_judge_client
        self.action_profile = dict(action_calibration_profile)
        self.mt_judge_client = mt_judge_client
        self.mt_profile = dict(mt_calibration_profile)
        self.m_max = int(m_max)
        self.capture_wire = bool(capture_wire)
        self.slot_id = str(slot_id)
        self.ledger_slot_id = str(ledger_slot_id)
        self.parallel_microtree_regen = bool(parallel_microtree_regen)

    def _run_step_core(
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
        sandbox_probe_fn: Callable[[dict[str, Any]], SandboxProbeOutcome] | None = None,
        sandbox_probe_batch_fn: Callable[[Sequence[dict[str, Any]]], list[SandboxProbeOutcome]] | None = None,
        turn_has_prior_tool_success: bool = False,
    ) -> dict[str, Any]:
        # Intentionally unused: Clean-MT-NoSandbox executes zero 1-step cloned sandbox probes.
        _ = (sandbox_probe_fn, sandbox_probe_batch_fn)
        base_messages = [deepcopy(dict(m)) for m in messages]
        allowed_actions_set = {str(a) for a in allowed_actions}
        exec_accepts_gen_idx = _accepts_kwarg(executor_generate_fn, "gen_idx")
        exec_accepts_tc = _accepts_kwarg(executor_generate_fn, "tool_choice_override")
        next_gen_idx = 0

        def _invoke_exec(
            req_msgs: list[dict[str, Any]],
            tag: str,
            g_idx: int,
            tc_override: str | Mapping[str, Any] | None = None,
        ) -> dict[str, Any]:
            _assert_zero_fake_user_injection(base_messages, req_msgs)
            if isinstance(tc_override, Mapping) and tc_override.get("type") == "function":
                fn_name = str((tc_override.get("function") or {}).get("name") or "")
                if fn_name not in allowed_actions_set:
                    raise RuntimeError(
                        f"V23_WHITELIST_INVARIANT_BREACH: attempted named tool_choice={fn_name!r} "
                        f"not in allowed_actions={sorted(allowed_actions_set)}"
                    )
            kwargs: dict[str, Any] = {}
            if exec_accepts_gen_idx:
                kwargs["gen_idx"] = g_idx
            if exec_accepts_tc:
                kwargs["tool_choice_override"] = tc_override
            return executor_generate_fn(req_msgs, tag, **kwargs)

        # ---- Step Entry: 3-section draftless `base_state` + Concurrent `draft_a0` || `Blind Exam I` ----
        base_state = render_base_state(
            system_instructions=system_instructions,
            tools=tools,
            messages=base_messages,
            admissible_commands=admissible_commands,
            env=env,
        )
        if "### Current 4B Draft" in base_state or "### Current Draft" in base_state or "Δtools" in base_state:
            raise RuntimeError("BASE_STATE_DRAFT_LEAK")

        q_act = sr.build_exam1_question(
            allowed_actions=allowed_actions,
            action_descriptions=action_descriptions,
            env=env,
        )
        req_act = DecisionRequest(
            state_text=base_state,
            instructions=q_act["instructions"],
            criteria=q_act["criteria"],
            metadata={"stage": "uprog_blind_exam1", "env": env},
        )

        a0_gen_idx = next_gen_idx
        next_gen_idx += 1

        def _task_a0() -> tuple[dict[str, Any], float]:
            t0 = time.perf_counter()
            r = _invoke_exec(base_messages, "draft_a0", a0_gen_idx, None)
            return r, time.perf_counter() - t0

        t_entry0 = time.perf_counter()
        a0_exc: BaseException | None = None
        resp_a0: dict[str, Any] | None = None
        draft_a0_wall_sec = 0.0
        with ThreadPoolExecutor(max_workers=2) as entry_pool:
            fut_a0 = entry_pool.submit(_task_a0)
            fut_e1 = entry_pool.submit(
                self._call_judge_raw, req_act, level_key="action", step_idx=step_idx
            )
            try:
                resp_a0, draft_a0_wall_sec = fut_a0.result()
            except BaseException as exc:
                a0_exc = exc
            act_probs_opt, e1_log, e1_resp, e1_stage = fut_e1.result()
        entry_parallel_wall_sec = time.perf_counter() - t_entry0

        u_turn_cnt = sum(1 for m in base_messages if str(m.get("role") or "").lower() == "user")
        allowed_list = [str(a) for a in allowed_actions]
        action_a0: dict[str, Any] | None = None
        sig_a0: str | None = None
        if resp_a0 is not None:
            action_a0 = extract_draft_action_from_response(resp_a0, env=env)
            sig_a0 = canonical_action_signature(action_a0, env=env)

        trace: dict[str, Any] = {
            "arm": self.arm,
            "env": env,
            "step_idx": step_idx,
            "user_turn_count": u_turn_cnt,
            "allowed_actions": allowed_list,
            "turn_has_prior_tool_success": bool(turn_has_prior_tool_success),
            "draft_a0_kind": action_a0["kind"] if action_a0 is not None else None,
            "draft_a0_tool": action_a0.get("tool_name") if action_a0 is not None else None,
            "draft_a0_sig": sig_a0,
            "draft_a0_usage": _extract_usage_summary(resp_a0) if resp_a0 is not None else None,
            "draft_a0_wall_sec": round(draft_a0_wall_sec, 4),
            "entry_parallel_wall_sec": round(entry_parallel_wall_sec, 4),
            "regen_wall_sec": 0.0,
            "judge_calls": [e1_log],
            "regen_calls": [],
            "sandbox_probes": [],
            "intervened": False,
            "route_path": "pending",
        }
        if self.capture_wire and resp_a0 is not None and action_a0 is not None:
            trace["draft_a0_wire"] = {
                "messages_count": len(base_messages),
                "request_wire": resp_a0.get("_request_wire"),
                "draft_action": action_a0,
            }

        if act_probs_opt is None:
            abort_status = "unknown_hold" if e1_resp.status == "unknown_hold" else _classify_judge_abort_status(e1_resp.status)
            trace["route_path"] = f"{e1_stage}__{abort_status}_abort"
            raise JudgeFatalAbort(
                status=abort_status,
                error=str(e1_resp.error or f"judge_status_{e1_resp.status}"),
                stage=e1_stage,
                trace=trace,
            )
        if a0_exc is not None:
            setattr(a0_exc, "_partial_step_trace", trace)
            raise a0_exc
        if resp_a0 is None or action_a0 is None or sig_a0 is None:
            raise RuntimeError("CONTROLLER_INVARIANT_BREACH: draft_a0 missing after Exam I guard")

        act_probs = act_probs_opt
        act_cfg = self.action_profile["action_routing"]
        ranked_act = sorted_distribution(act_probs)
        top1_act = str(ranked_act[0][0]).strip()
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
        regime = str(rt["regime"])
        if regime in ("2-3_force", "2-2_mt_m1_hard_soft"):
            active_elites = [top1_act]
        elif regime == "2-2_mt_multi_elite":
            active_elites = [str(e).strip() for e in rt["elites"]]
        else:
            active_elites = []
        rt["active_elites"] = list(active_elites)
        trace["action_routing"] = rt

        # ---- Branch 1: Flat Blind Action Distribution (`2-1_pass`) ----
        if regime == "2-1_pass":
            trace["route_path"] = "action_21_flat_pass_a0"
            return {"chosen_response": resp_a0, "chosen_action": action_a0, "trace": trace}

        # ---- Branch 2: Terminal Equivalence Short-Circuit (`Fix E2`) ----
        if (
            action_a0["kind"] == "direct_message"
            and not action_a0.get("tool_name")
            and active_elites
            and all(e in TERMINAL_ACTIONS for e in active_elites)
        ):
            trace["route_path"] = "action_terminal_agree_pass_a0"
            return {"chosen_response": resp_a0, "chosen_action": action_a0, "trace": trace}

        # ---- Branch 3: Same-Action Direct Pass (`NoE3`: 0 Exam III calls) ----
        if is_same_action_as_draft(action_a0, top1_act, env=env):
            trace["route_path"] = "action_agree_pass_a0"
            return {"chosen_response": resp_a0, "chosen_action": action_a0, "trace": trace}

        # ---- Branch 4: Zero-Sandbox Static Anonymized Microtree (`Clean-MT-NoSandbox`) ----
        try:
            post_gt_zero_arg_guard = (
                action_a0["kind"] == "direct_message"
                and not action_a0.get("tool_name")
                and bool(turn_has_prior_tool_success)
                and top1_act in TERMINAL_ACTIONS
            )
            filtered_elites: list[str] = []
            skipped_zero_arg: list[str] = []
            skipped_non_allowed_elites: list[str] = []
            for elite_act in active_elites:
                if elite_act not in TERMINAL_ACTIONS and elite_act not in allowed_actions_set:
                    skipped_non_allowed_elites.append(elite_act)
                    continue
                if (
                    post_gt_zero_arg_guard
                    and elite_act not in TERMINAL_ACTIONS
                    and try_empty_param_direct_response(elite_act, tools) is not None
                ):
                    skipped_zero_arg.append(elite_act)
                    continue
                filtered_elites.append(elite_act)
            if skipped_non_allowed_elites:
                trace["skipped_non_allowed_elites"] = skipped_non_allowed_elites
            if skipped_zero_arg:
                trace["filtered_post_gt_zero_arg_elites"] = skipped_zero_arg

            if not filtered_elites or (
                action_a0["kind"] == "direct_message"
                and not action_a0.get("tool_name")
                and all(e in TERMINAL_ACTIONS for e in filtered_elites)
            ):
                trace["route_path"] = (
                    "action_non_allowed_elites_filtered_pass_a0"
                    if (skipped_non_allowed_elites and not skipped_zero_arg)
                    else "action_post_gt_zero_arg_guard_pass_a0"
                )
                return {"chosen_response": resp_a0, "chosen_action": action_a0, "trace": trace}

            guided_specs: list[dict[str, Any]] = []
            for idx, elite_act in enumerate(filtered_elites, start=1):
                tag = f"mt_init_{idx}"
                if elite_act in TERMINAL_ACTIONS:
                    guidance = build_action_directive_guidance(elite_act, env=env)
                    regen_msgs = append_ephemeral_system_guidance(base_messages, guidance)
                    g_idx = next_gen_idx
                    next_gen_idx += 1
                    guided_specs.append(
                        {
                            "direct": False,
                            "tag": tag,
                            "mode": "system_directive",
                            "target": elite_act,
                            "tool_choice": "none",
                            "guidance": guidance,
                            "regen_msgs": regen_msgs,
                            "gen_idx": g_idx,
                        }
                    )
                else:
                    empty_direct = try_empty_param_direct_response(elite_act, tools)
                    if empty_direct is not None:
                        act_ed = extract_draft_action_from_response(empty_direct, env=env)
                        guided_specs.append(
                            {
                                "direct": True,
                                "tag": tag,
                                "target": elite_act,
                                "response": empty_direct,
                                "action": act_ed,
                                "rlog": {
                                    "tag": tag,
                                    "mode": "empty_param_direct",
                                    "target": elite_act,
                                    "tool_choice": "empty_param_direct",
                                    "sig": canonical_action_signature(act_ed, env=env),
                                },
                            }
                        )
                    else:
                        tc_ov: dict[str, Any] = {"type": "function", "function": {"name": elite_act}}
                        regen_msgs = [deepcopy(dict(m)) for m in base_messages]
                        g_idx = next_gen_idx
                        next_gen_idx += 1
                        guided_specs.append(
                            {
                                "direct": False,
                                "tag": tag,
                                "mode": "pure_named_tool_choice",
                                "target": elite_act,
                                "tool_choice": tc_ov,
                                "guidance": "",
                                "regen_msgs": regen_msgs,
                                "gen_idx": g_idx,
                            }
                        )

            def _exec_guided_spec(sp: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
                if sp["direct"]:
                    return sp["response"], sp["action"], sp["rlog"]
                resp_g = _invoke_exec(sp["regen_msgs"], sp["tag"], sp["gen_idx"], sp["tool_choice"])
                act_g = extract_draft_action_from_response(resp_g, env=env)
                rlog: dict[str, Any] = {
                    "tag": sp["tag"],
                    "mode": sp["mode"],
                    "target": sp["target"],
                    "tool_choice": sp["tool_choice"],
                    "sig": canonical_action_signature(act_g, env=env),
                    "usage": _extract_usage_summary(resp_g),
                }
                if self.capture_wire:
                    rlog["guidance"] = sp["guidance"]
                    rlog["request_wire"] = resp_g.get("_request_wire")
                return resp_g, act_g, rlog

            llm_spec_indices = [i for i, sp in enumerate(guided_specs) if not sp["direct"]]
            init_results: dict[int, tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = {}
            for i, sp in enumerate(guided_specs):
                if sp["direct"]:
                    init_results[i] = _exec_guided_spec(sp)

            t_rg0 = time.perf_counter()
            if self.parallel_microtree_regen and len(llm_spec_indices) > 1:
                with ThreadPoolExecutor(max_workers=len(llm_spec_indices)) as pool:
                    futs_g = {pool.submit(_exec_guided_spec, guided_specs[i]): i for i in llm_spec_indices}
                    for fut, i in futs_g.items():
                        init_results[i] = fut.result()
            else:
                for i in llm_spec_indices:
                    init_results[i] = _exec_guided_spec(guided_specs[i])
            if llm_spec_indices:
                trace["regen_wall_sec"] = round(trace["regen_wall_sec"] + (time.perf_counter() - t_rg0), 4)

            dedup_final: list[dict[str, Any]] = []
            dedup_by_sig: dict[str, dict[str, Any]] = {}
            raw_init = [
                {
                    "internal_tag": "orig_a0",
                    "response": resp_a0,
                    "action": action_a0,
                    "sig": sig_a0,
                    "is_a0": True,
                }
            ]
            for i in range(len(guided_specs)):
                resp_b, act_b, rlog_b = init_results[i]
                trace["regen_calls"].append(rlog_b)
                raw_init.append(
                    {
                        "internal_tag": guided_specs[i]["tag"],
                        "response": resp_b,
                        "action": act_b,
                        "sig": canonical_action_signature(act_b, env=env),
                        "is_a0": False,
                    }
                )

            for rb in raw_init:
                s = rb["sig"]
                if s in dedup_by_sig:
                    if rb["is_a0"]:
                        dedup_by_sig[s]["contains_a0"] = True
                    dedup_by_sig[s]["merged_tags"].append(rb["internal_tag"])
                else:
                    ent = {
                        "internal_tag": rb["internal_tag"],
                        "merged_tags": [rb["internal_tag"]],
                        "response": rb["response"],
                        "action": rb["action"],
                        "sig": s,
                        "contains_a0": bool(rb["is_a0"]),
                    }
                    dedup_by_sig[s] = ent
                    dedup_final.append(ent)

            if len(dedup_final) == 1:
                only = dedup_final[0]
                trace["route_path"] = (
                    f"{regime}_all_converged_to_a0"
                    if only["sig"] == sig_a0
                    else f"{regime}_single_unique_branch_pass"
                )
                trace["intervened"] = only["sig"] != sig_a0
                return {"chosen_response": only["response"], "chosen_action": only["action"], "trace": trace}

            if trace["sandbox_probes"]:
                raise RuntimeError("NOSANDBOX_PROBE_LEAK: sandbox_probes must remain empty in Clean-MT-NoSandbox")

            req_mt, cand_map, perm_trace = build_nosandbox_anonymized_mt_judge_request(
                base_state=base_state,
                env=env,
                dedup_branches=dedup_final,
                slot_id=self.slot_id,
                step_idx=step_idx,
            )
            mt_probs, mt_log = self._call_judge(req_mt, level_key="mt_judge", step_idx=step_idx, trace=trace)
            mt_ranked = sorted_distribution(mt_probs)
            top_cid, top_p = mt_ranked[0]
            second_p = mt_ranked[1][1] if len(mt_ranked) > 1 else 0.0
            if (top_p - second_p) < 1e-6:
                a0_cids = [cid for cid, b in cand_map.items() if b.get("contains_a0")]
                chosen_cid = a0_cids[0] if a0_cids else top_cid
                mt_reason = "mt_judge_tie_fallback_a0"
            else:
                chosen_cid = top_cid
                mt_reason = "mt_judge_selected"

            chosen_br = cand_map[chosen_cid]
            trace["mt_arbitrator"] = {
                "type": "Anonymized-MT-Judge-NoSandbox",
                "judge_model_slug": mt_log["model_slug"],
                "judge_model_family": mt_log["model_family"],
                "permutation": perm_trace,
                "chosen_cand_id": chosen_cid,
                "chosen_internal_tag": chosen_br.get("internal_tag"),
                "reason": mt_reason,
                "calibrated_probabilities": mt_probs,
            }
            trace["route_path"] = f"{regime}__uprog_mt_judge_nosandbox__{mt_reason}"
            trace["intervened"] = chosen_br["sig"] != sig_a0
            return {
                "chosen_response": chosen_br["response"],
                "chosen_action": chosen_br["action"],
                "trace": trace,
            }
        except JudgeFatalAbort:
            raise
        except BaseException as post_exc:
            setattr(post_exc, "_partial_step_trace", trace)
            raise post_exc
