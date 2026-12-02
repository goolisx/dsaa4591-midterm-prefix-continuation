"""M04-v2.3 Clean Split-Judge Progressive Controller (`ExecJudge-NoE3` & `ExecJudge-JevMT-NoE3`) for T-050.

Strictly implements S1.5 `approved_design_spec.md` (`d6ab72ce...`) §2.1, §2.2 & §2.3:
- Locked to `NoE3` (`0` `Exam III` calls across all paths).
- Decouples Stage-1 `Blind Exam I` (`action_judge_client` + `action_profile`) from Stage-3
  `Anonymized MT-Judge` (`mt_judge_client` + `mt_profile`):
  1. `ExecJudge-NoE3`: both stages use `VLLMMethod1ADecisionClient(tier)` (`$0.00` Jev API).
  2. `ExecJudge-JevMT-NoE3`: Stage 1 uses `VLLMMethod1ADecisionClient(tier)` with the exact same
     per-tier `action_profile`, while Stage 3 (`uprog_mt_judge`, invoked ONLY when `>= 2` unique
     post-sandbox candidate branches exist) uses `jev-1.14.0` (`T050JevGatewayClient` + `t043_jev_profile`).
- Preserves 100% zero fake `role="user"` injection, `v2.3` `allowed_actions` whitelist guard,
  post-GT zero-arg secondary guard, bare `slot_id` deterministic `MT-Judge` shuffling, tie fallback to `a_0`,
  and `model_contract_error` / `unknown_hold` / `judge_error` fail-closed classification.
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
from t050_frozen_guard import (  # noqa: E402
    FROZEN_JEV_FAMILY,
    FROZEN_JEV_SLUG,
    FROZEN_M1A_FAMILY,
    T050_ARMS,
    validate_arm,
)


def _extract_usage_summary(resp: Mapping[str, Any]) -> dict[str, int]:
    u = resp.get("usage") if isinstance(resp.get("usage"), Mapping) else {}
    return {
        "prompt_tokens": int(u.get("prompt_tokens") or 0),
        "completion_tokens": int(u.get("completion_tokens") or 0),
        "reasoning_tokens": int(resp.get("reasoning_tokens") or 0),
    }


def _classify_judge_abort_status(resp_status: str) -> str:
    if resp_status == "unknown_hold":
        return "unknown_hold"
    if resp_status == "model_contract_error":
        return "model_contract_error"
    return "judge_error"


class M04V23SplitJudgeNoE3Controller:
    """Split-Judge `M04-v2.3 Clean` (`NoE3`) controller supporting `ExecJudge-NoE3` and `ExecJudge-JevMT-NoE3`."""

    def __init__(
        self,
        *,
        arm: str,
        executor_slug: str,
        action_judge_client: Any,
        action_calibration_profile: Mapping[str, Any],
        mt_judge_client: Any,
        mt_calibration_profile: Mapping[str, Any],
        m_max: int = 3,
        capture_wire: bool = False,
        slot_id: str = "",
        ledger_slot_id: str = "none",
        parallel_microtree_regen: bool = True,
    ) -> None:
        validate_arm(arm)
        if action_judge_client is None or mt_judge_client is None:
            raise ValueError(f"arm={arm} requires non-None action_judge_client and mt_judge_client")
        if not action_calibration_profile or not mt_calibration_profile:
            raise ValueError(f"arm={arm} requires non-empty action and mt calibration profiles")
        if getattr(action_judge_client, "model_family", None) != FROZEN_M1A_FAMILY:
            raise ValueError(
                f"action_judge_client must be {FROZEN_M1A_FAMILY!r}, got {getattr(action_judge_client, 'model_family', None)!r}"
            )
        if getattr(action_judge_client, "model_slug", None) != executor_slug:
            raise ValueError(
                f"action_judge_client.model_slug={getattr(action_judge_client, 'model_slug', None)!r} != {executor_slug!r}"
            )

        if arm == "ExecJudge-NoE3":
            if getattr(mt_judge_client, "model_family", None) != FROZEN_M1A_FAMILY:
                raise ValueError("ExecJudge-NoE3 requires mt_judge_client.model_family == 'vllm_method1a'")
            if getattr(mt_judge_client, "model_slug", None) != executor_slug:
                raise ValueError("ExecJudge-NoE3 requires mt_judge_client.model_slug == executor_slug")
            if ledger_slot_id != "none":
                raise ValueError(f"ExecJudge-NoE3 ledger_slot_id must be 'none', got {ledger_slot_id!r}")
        elif arm == "ExecJudge-JevMT-NoE3":
            if getattr(mt_judge_client, "model_family", None) != FROZEN_JEV_FAMILY:
                raise ValueError("ExecJudge-JevMT-NoE3 requires mt_judge_client.model_family == 'typesafe_jev'")
            if getattr(mt_judge_client, "model_slug", None) != FROZEN_JEV_SLUG:
                raise ValueError("ExecJudge-JevMT-NoE3 requires mt_judge_client.model_slug == 'jev-1.14.0'")
            if not ledger_slot_id or ledger_slot_id == "none":
                raise ValueError("ExecJudge-JevMT-NoE3 requires a non-empty namespaced ledger_slot_id")
        else:
            raise ValueError(f"Unsupported arm={arm!r}; valid={T050_ARMS}")

        self.arm = arm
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

    def _select_judge_pair(self, level_key: str) -> tuple[Any, float]:
        if level_key == "action":
            return self.action_judge_client, float(self.action_profile["temperatures"]["action"])
        if level_key == "mt_judge":
            return self.mt_judge_client, float(self.mt_profile["temperatures"]["mt_judge"])
        raise ValueError(f"Unsupported level_key={level_key!r} in NoE3 controller (only 'action' and 'mt_judge')")

    def _format_judge_log(
        self,
        req: DecisionRequest,
        resp: DecisionResponse,
        *,
        level_key: str,
        temp: float,
    ) -> tuple[dict[str, float] | None, dict[str, Any]]:
        nw = resp.native_wire if isinstance(resp.native_wire, Mapping) else {}
        http_calls = int(nw.get("http_calls") or 1)
        log_entry: dict[str, Any] = {
            "level": level_key,
            "stage": req.metadata.get("stage"),
            "question_id": req.question_id,
            "model_slug": resp.model_slug,
            "model_family": resp.model_family,
            "status": resp.status,
            "latency_ms": float(resp.latency_ms or 0.0),
            "http_calls": http_calls,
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
                "state_text": req.state_text,
                "state_text_head": req.state_text[:700],
                "state_text_tail": req.state_text[-700:],
                "instructions": req.instructions,
                "criteria": dict(req.criteria),
                "question_id": req.question_id,
                "ledger_slot_id": self.ledger_slot_id if resp.model_family == FROZEN_JEV_FAMILY else "none",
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
        client, temp = self._select_judge_pair(level_key)
        stage_name = str(req.metadata.get("stage") or level_key)
        ctx = {
            "slot_id": self.ledger_slot_id if getattr(client, "model_family", "") == FROZEN_JEV_FAMILY else self.slot_id,
            "arm": self.arm,
            "step_idx": step_idx,
            "stage": stage_name,
        }
        if _accepts_kwarg(client.decide, "context_meta"):
            resp = client.decide(req, capture_wire=self.capture_wire, context_meta=ctx)
        else:
            resp = client.decide(req, capture_wire=self.capture_wire)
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
            abort_status = _classify_judge_abort_status(resp.status)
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
        turn_has_prior_tool_success: bool = False,
    ) -> dict[str, Any]:
        if env != "bfcl":
            raise ValueError(f"T-050 controller is locked to env='bfcl', got {env!r}")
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
            turn_has_prior_tool_success=turn_has_prior_tool_success,
        )
        tr = res["trace"]
        tr["user_turn_count"] = sum(1 for m in messages if str(m.get("role") or "").lower() == "user")
        tr["allowed_actions"] = [str(a) for a in allowed_actions]
        ca = res["chosen_action"]
        tr["chosen_kind"] = ca.get("kind")
        tr["chosen_tool"] = ca.get("tool_name")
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
            abort_status = _classify_judge_abort_status(e1_resp.status)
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

        # ---- Branch 4: Unified Multi-Branch 1-Step Cloned-Sandbox Microtree ----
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

            probe_cache: dict[str, SandboxProbeOutcome] = {}
            missing_sigs: list[str] = []
            missing_acts: list[dict[str, Any]] = []
            missing_tags: list[str] = []
            for b in dedup_final:
                sig = b["sig"]
                if sig not in probe_cache:
                    missing_sigs.append(sig)
                    missing_acts.append(b["action"])
                    missing_tags.append(b["internal_tag"])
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
            for b in dedup_final:
                b["probe"] = probe_cache[b["sig"]]

            req_mt, cand_map, perm_trace = build_anonymized_mt_judge_request(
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
                "type": "Anonymized-MT-Judge",
                "judge_model_slug": mt_log["model_slug"],
                "judge_model_family": mt_log["model_family"],
                "permutation": perm_trace,
                "chosen_cand_id": chosen_cid,
                "chosen_internal_tag": chosen_br.get("internal_tag"),
                "reason": mt_reason,
                "calibrated_probabilities": mt_probs,
            }
            trace["route_path"] = f"{regime}__uprog_mt_judge__{mt_reason}"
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
