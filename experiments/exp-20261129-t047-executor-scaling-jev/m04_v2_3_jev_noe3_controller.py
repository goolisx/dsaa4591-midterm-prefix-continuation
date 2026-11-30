"""M04-v2.3 Zero-Impersonation Clean Progressive Controller (`U-Prog-Clean-NoE3` + `jev-1.14.0`) for T-047.

Strictly implements S1.5 approved_design_spec.md (`d2a54c94...`) §2 & §3:
- Locked to `U-Prog-Clean-NoE3` (`0` `Exam III` calls across all branches).
- Zero fake `role="user"` injection across all executor paths:
  1. Channel 1 (BFCL parameterized guided branch): untouched `base_messages` + named `tool_choice`
     (zero-arg BFCL tools use `selected-empty-direct-v1` with post-GT zero-arg guard).
  2. Channel 3 (BFCL `COMPLETE/ASK` terminal branch & ALFWorld command branch): ephemeral `messages[0]`
     `role="system"` guidance (`tool_choice="none"` on BFCL terminal, `"auto"` on ALFWorld).
- `v2.3` Whitelist Guard: checks `tool_name in allowed_actions_set` BEFORE constructing named
  `tool_choice` or zero-arg direct call, plus defensive assertion in `_invoke_exec`.
- Keeps bare `slot_id` for `MT-Judge` `sha256(f"{slot_id}:{step_idx}")` candidate shuffling
  (bit-for-bit identical to `T-043` / `T-046`), while passing `ledger_slot_id` (`<executor_slug>::<slot_id>`)
  in `context_meta["slot_id"]` so cross-tier step-0 Jev WAL entries & `unknown_hold` IDs never collide.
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
for _p in (str(EXP_DIR), str(T043_DIR), str(T041_DIR), str(T040_DIR), str(T036_DIR), str(T035_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import state_renderer as sr  # type: ignore  # noqa: E402
from calibrate_m04_thresholds import (  # type: ignore  # noqa: E402
    compute_m_star,
    route_action_state,
    scale_probs_temp,
    sorted_distribution,
)
from decision_client import DecisionRequest, DecisionResponse  # type: ignore  # noqa: E402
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
from m04_v2_renderer import (  # type: ignore  # noqa: E402
    build_anonymized_mt_judge_request,
    render_base_state,
)


def _extract_usage_summary(resp: Mapping[str, Any]) -> dict[str, int]:
    u = resp.get("usage") if isinstance(resp.get("usage"), Mapping) else {}
    return {
        "prompt_tokens": int(u.get("prompt_tokens") or 0),
        "completion_tokens": int(u.get("completion_tokens") or 0),
        "reasoning_tokens": int(resp.get("reasoning_tokens") or 0),
    }


class M04V23JevNoE3Controller:
    """M04-v2.3 Zero-Impersonation Clean Progressive Controller (`U-Prog-Clean-NoE3` + `jev-1.14.0`)."""

    def __init__(
        self,
        *,
        arm: str = "U-Prog-Clean-NoE3",
        decision_client: Any,
        calibration_profile: Mapping[str, Any],
        m_max: int = 3,
        capture_wire: bool = False,
        slot_id: str = "",
        ledger_slot_id: str | None = None,
        parallel_microtree_regen: bool = True,
    ) -> None:
        if arm != "U-Prog-Clean-NoE3":
            raise ValueError(f"M04V23JevNoE3Controller only supports arm='U-Prog-Clean-NoE3', got {arm!r}")
        if decision_client is None:
            raise ValueError("U-Prog-Clean-NoE3 requires a non-None decision_client")
        if not calibration_profile:
            raise ValueError("U-Prog-Clean-NoE3 requires a calibrated Jev-1.14 routing profile")
        self.arm = arm
        self.decision_client = decision_client
        self.profile = dict(calibration_profile)
        self.m_max = int(m_max)
        self.capture_wire = bool(capture_wire)
        self.slot_id = str(slot_id)
        self.ledger_slot_id = str(ledger_slot_id) if ledger_slot_id else str(slot_id)
        self.parallel_microtree_regen = bool(parallel_microtree_regen)

    def _format_judge_log(
        self,
        req: DecisionRequest,
        resp: DecisionResponse,
        *,
        level_key: str,
        temp: float,
    ) -> tuple[dict[str, float] | None, dict[str, Any]]:
        log_entry: dict[str, Any] = {
            "level": level_key,
            "stage": req.metadata.get("stage"),
            "question_id": req.question_id,
            "model_slug": resp.model_slug,
            "model_family": resp.model_family,
            "status": resp.status,
            "latency_ms": float(resp.latency_ms or 0.0),
            "batched_call_index": 0,
            "batched_call_size": 1,
            "temperature": temp,
            "raw_choice": resp.choice,
            "raw_probabilities": resp.probabilities,
            "error": resp.error,
        }
        if self.capture_wire:
            log_entry["request_wire"] = {
                "state_text_chars": len(req.state_text),
                "has_current_draft_section": ("### Current 4B Draft" in req.state_text)
                or ("### Current Draft" in req.state_text),
                "state_text_head": req.state_text[:700],
                "state_text_tail": req.state_text[-700:],
                "instructions": req.instructions,
                "criteria": dict(req.criteria),
                "question_id": req.question_id,
                "ledger_slot_id": self.ledger_slot_id,
            }
            if resp.native_wire is not None:
                log_entry["native_wire"] = dict(resp.native_wire)
        if resp.status != "ok" or not resp.probabilities:
            return None, log_entry
        cal_probs = scale_probs_temp(resp.probabilities, temp)
        log_entry["calibrated_probabilities"] = cal_probs
        log_entry["calibrated_choice"] = sorted_distribution(cal_probs)[0][0]
        return cal_probs, log_entry

    def _call_judge_raw(
        self,
        req: DecisionRequest,
        *,
        level_key: str,
        step_idx: int,
    ) -> tuple[dict[str, float] | None, dict[str, Any], DecisionResponse, str]:
        temp = float(self.profile["temperatures"][level_key])
        stage_name = str(req.metadata.get("stage") or level_key)
        ctx = {
            "slot_id": self.ledger_slot_id,
            "arm": self.arm,
            "step_idx": step_idx,
            "stage": stage_name,
        }
        if _accepts_kwarg(self.decision_client.decide, "context_meta"):
            resp = self.decision_client.decide(req, capture_wire=self.capture_wire, context_meta=ctx)
        else:
            resp = self.decision_client.decide(req, capture_wire=self.capture_wire)
        cal_probs, log_entry = self._format_judge_log(req, resp, level_key=level_key, temp=temp)
        return cal_probs, log_entry, resp, stage_name

    def _call_judge(
        self,
        req: DecisionRequest,
        *,
        level_key: str,
        step_idx: int,
        trace: dict[str, Any],
    ) -> tuple[dict[str, float], dict[str, Any]]:
        cal_probs, log_entry, resp, stage_name = self._call_judge_raw(
            req, level_key=level_key, step_idx=step_idx
        )
        trace["judge_calls"].append(log_entry)
        if cal_probs is None:
            abort_status = "unknown_hold" if resp.status == "unknown_hold" else "judge_error"
            trace["route_path"] = f"{stage_name}__{abort_status}_abort"
            raise JudgeFatalAbort(
                status=abort_status,
                error=str(resp.error or f"judge_status_{resp.status}"),
                stage=stage_name,
                trace=trace,
            )
        return cal_probs, log_entry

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
        turn_has_prior_tool_success: bool = False,
    ) -> dict[str, Any]:
        res = self._run_step_core(
            env=env,
            step_idx=step_idx,
            system_instructions=system_instructions,
            tools=tools,
            messages=messages,
            allowed_actions=allowed_actions,
            action_descriptions=action_descriptions,
            admissible_commands=admissible_commands,
            executor_generate_fn=executor_generate_fn,
            sandbox_probe_fn=sandbox_probe_fn,
            sandbox_probe_batch_fn=sandbox_probe_batch_fn,
            alfworld_cmd_renderer=alfworld_cmd_renderer,
            turn_has_prior_tool_success=turn_has_prior_tool_success,
        )
        tr = res["trace"]
        tr["user_turn_count"] = sum(1 for m in messages if str(m.get("role") or "").lower() == "user")
        tr["allowed_actions"] = [str(a) for a in allowed_actions]
        ca = res["chosen_action"]
        tr["chosen_kind"] = ca.get("kind")
        tr["chosen_tool"] = ca.get("tool_name")
        tr["chosen_cmd"] = ca.get("command_text")
        tr["chosen_sig"] = canonical_action_signature(ca, env=env)
        for rc in tr.get("regen_calls") or []:
            if "synthesized_empty_direct" not in rc:
                rc["synthesized_empty_direct"] = rc.get("mode") == "empty_param_direct"
        return res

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
        sandbox_probe_fn: Callable[[dict[str, Any]], SandboxProbeOutcome],
        sandbox_probe_batch_fn: Callable[[Sequence[dict[str, Any]]], list[SandboxProbeOutcome]] | None = None,
        alfworld_cmd_renderer: Callable[[str, Mapping[str, Any]], str] | None = None,
        turn_has_prior_tool_success: bool = False,
    ) -> dict[str, Any]:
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
            action_a0 = extract_draft_action_from_response(
                resp_a0, env=env, alfworld_cmd_renderer=alfworld_cmd_renderer
            )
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
            "draft_a0_cmd": action_a0.get("command_text") if action_a0 is not None else None,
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

        if act_probs_opt is None and e1_resp.status == "unknown_hold":
            trace["route_path"] = f"{e1_stage}__unknown_hold_abort"
            raise JudgeFatalAbort(
                status="unknown_hold",
                error=str(e1_resp.error or "judge_status_unknown_hold"),
                stage=e1_stage,
                trace=trace,
            )
        if a0_exc is not None:
            setattr(a0_exc, "_partial_step_trace", trace)
            raise a0_exc
        if act_probs_opt is None:
            abort_status = "unknown_hold" if e1_resp.status == "unknown_hold" else "judge_error"
            trace["route_path"] = f"{e1_stage}__{abort_status}_abort"
            raise JudgeFatalAbort(
                status=abort_status,
                error=str(e1_resp.error or f"judge_status_{e1_resp.status}"),
                stage=e1_stage,
                trace=trace,
            )
        if resp_a0 is None or action_a0 is None or sig_a0 is None:
            raise RuntimeError("CONTROLLER_INVARIANT_BREACH: draft_a0 missing after Exam I guard")

        act_probs = act_probs_opt
        act_cfg = self.profile["action_routing"]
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

        probe_cache: dict[str, SandboxProbeOutcome] = {}

        def _ensure_probed(actions_with_meta: Sequence[tuple[str, dict[str, Any], str]]) -> None:
            missing_sigs: list[str] = []
            missing_acts: list[dict[str, Any]] = []
            missing_tags: list[str] = []
            seen_req: set[str] = set()
            for sig, act, itag in actions_with_meta:
                if sig not in probe_cache and sig not in seen_req:
                    seen_req.add(sig)
                    missing_sigs.append(sig)
                    missing_acts.append(act)
                    missing_tags.append(itag)
            if not missing_acts:
                return
            if sandbox_probe_batch_fn is not None and len(missing_acts) > 1:
                probes = sandbox_probe_batch_fn(missing_acts)
                if len(probes) != len(missing_acts):
                    raise RuntimeError(
                        f"SANDBOX_PROBE_BATCH_MISMATCH: expected {len(missing_acts)}, got {len(probes)}"
                    )
            else:
                probes = [sandbox_probe_fn(a) for a in missing_acts]
            for sig, itag, p in zip(missing_sigs, missing_tags, probes):
                probe_cache[sig] = p
                trace["sandbox_probes"].append(
                    {
                        "internal_tag": itag,
                        "action_sig": p.action_sig,
                        "had_error": p.had_error,
                        "won": p.won,
                        "is_direct_reply": p.is_direct_reply,
                        "obs_text": p.obs_text,
                        "obs_text_preview": p.obs_text[:400],
                        "obs_text_chars": len(p.obs_text),
                    }
                )

        def _run_anonymized_mt_judge(
            dedup_final: list[dict[str, Any]],
            *,
            route_prefix: str,
        ) -> dict[str, Any]:
            req_mt, cand_map, perm_trace = build_anonymized_mt_judge_request(
                base_state=base_state,
                env=env,
                dedup_branches=dedup_final,
                slot_id=self.slot_id,
                step_idx=step_idx,
            )
            mt_probs, _ = self._call_judge(req_mt, level_key="mt_judge", step_idx=step_idx, trace=trace)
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
                "type": "Anonymized-MT-Judge",
                "permutation": perm_trace,
                "chosen_cand_id": chosen_cid,
                "chosen_internal_tag": chosen_br.get("internal_tag"),
                "reason": mt_reason,
                "calibrated_probabilities": mt_probs,
            }
            trace["route_path"] = f"{route_prefix}__{mt_reason}"
            trace["intervened"] = chosen_br["sig"] != sig_a0
            return {
                "chosen_response": chosen_br["response"],
                "chosen_action": chosen_br["action"],
                "trace": trace,
            }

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

        # ---- Branch 4: Unified Multi-Branch 1-Step Cloned-Sandbox Microtree ----
        post_gt_zero_arg_guard = (
            env == "bfcl"
            and action_a0["kind"] == "direct_message"
            and not action_a0.get("tool_name")
            and bool(turn_has_prior_tool_success)
            and top1_act in TERMINAL_ACTIONS
        )
        filtered_elites: list[str] = []
        skipped_zero_arg: list[str] = []
        skipped_non_allowed_elites: list[str] = []
        for elite_act in active_elites:
            if env == "bfcl" and elite_act not in TERMINAL_ACTIONS and elite_act not in allowed_actions_set:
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
                tc_ov: str | Mapping[str, Any] | None = "none" if env == "bfcl" else "auto"
                regen_msgs = append_ephemeral_system_guidance(base_messages, guidance)
                g_idx = next_gen_idx
                next_gen_idx += 1
                guided_specs.append(
                    {
                        "direct": False,
                        "tag": tag,
                        "mode": "system_directive",
                        "target": elite_act,
                        "tool_choice": tc_ov,
                        "guidance": guidance,
                        "regen_msgs": regen_msgs,
                        "gen_idx": g_idx,
                    }
                )
            elif env == "bfcl":
                empty_direct = try_empty_param_direct_response(elite_act, tools)
                if empty_direct is not None:
                    act_ed = extract_draft_action_from_response(
                        empty_direct, env=env, alfworld_cmd_renderer=alfworld_cmd_renderer
                    )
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
                    tc_ov = {"type": "function", "function": {"name": elite_act}}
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
            else:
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
                        "tool_choice": "auto",
                        "guidance": guidance,
                        "regen_msgs": regen_msgs,
                        "gen_idx": g_idx,
                    }
                )

        def _exec_guided_spec(sp: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
            if sp["direct"]:
                return sp["response"], sp["action"], sp["rlog"]
            resp_g = _invoke_exec(sp["regen_msgs"], sp["tag"], sp["gen_idx"], sp["tool_choice"])
            act_g = extract_draft_action_from_response(
                resp_g, env=env, alfworld_cmd_renderer=alfworld_cmd_renderer
            )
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
                for fut, i in ((f, idx) for f, idx in futs_g.items()):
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

        _ensure_probed([(b["sig"], b["action"], b["internal_tag"]) for b in dedup_final])
        for b in dedup_final:
            b["probe"] = probe_cache[b["sig"]]

        return _run_anonymized_mt_judge(dedup_final, route_prefix=f"{regime}__uprog_mt_judge")
