"""M04-v2 Unified Progressive Controller (`Action -> Parameter -> Pass`) for T-043.

Strictly implements S1.5 approved_design_spec.md (1326b857...) §2, §3 & §4 and
archived `project_meta/M04_V2_PROGRESSIVE_PROTOCOL_SPEC.md` (fae7bae0...):
- Supports Stage 1 arms:
  - `T041-A2-MT`: delegates 100% unchanged to frozen T-041 `M04T041Controller(arm="A2+MT-Judge")`.
  - `U-Prog-NoE3`: M04-v2 with draftless `Blind Exam I`, ephemeral tail `role="user"` guidance,
    controlled `tool_choice` (`"none"` / named function / `selected-empty-direct-v1`), post-GT
    secondary 0-arg guard, unified microtree for all disagreements, and source-stripped shuffled
    `cand_1..cand_K` `MT-Judge` — with Stage 2 (`Exam III`) disabled.
  - `U-Prog-Full`: `U-Prog-NoE3` + Stage 2 shared-`base_state` cross-branch single-request batched
    `Exam III` parameter slot classification and 1-round guarded parameter regeneration.
- Zero artificial `Δtools` diff hints; zero mutation of caller's persistent `messages`.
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
for _p in (str(EXP_DIR), str(T041_DIR), str(T040_DIR), str(T036_DIR), str(T035_DIR)):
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
    build_param_advisory_guidance,
    build_param_directive_guidance,
    canonical_action_signature,
    extract_draft_action_from_response,
    is_same_action_as_draft,
    try_empty_param_direct_response,
)
from m04_core_accel import JudgeFatalAbort, _accepts_kwarg  # type: ignore  # noqa: E402
from m04_core_t041 import M04T041Controller, TERMINAL_ACTIONS  # type: ignore  # noqa: E402
from m04_v2_renderer import (  # noqa: E402
    append_ephemeral_preexec_tool_feedback,
    append_ephemeral_tail_guidance,
    build_anonymized_mt_judge_request,
    build_joint_exam3_slot_question,
    build_param_v2_advisory_guidance,
    build_param_v2_directive_guidance,
    build_preexec_tool_advisory_feedback,
    build_preexec_tool_directive_feedback,
    render_base_state,
)

UPROG_CLEAN_ARMS: tuple[str, ...] = ("U-Prog-Clean-NoE3", "U-Prog-Clean-Full")

UPROG_CONTROLLER_ARMS: tuple[str, ...] = (
    "N0",
    "T041-A2-MT",
    "U-Prog-NoE3",
    "U-Prog-Full",
    "U-Prog-Full-v2",
    *UPROG_CLEAN_ARMS,
)


def _extract_usage_summary(resp: Mapping[str, Any]) -> dict[str, int]:
    u = resp.get("usage") if isinstance(resp.get("usage"), Mapping) else {}
    return {
        "prompt_tokens": int(u.get("prompt_tokens") or 0),
        "completion_tokens": int(u.get("completion_tokens") or 0),
        "reasoning_tokens": int(resp.get("reasoning_tokens") or 0),
    }


class M04V2ProgressiveController:
    """Unified M04-v2 controller implementing `Action -> Parameter -> Pass`."""

    def __init__(
        self,
        *,
        arm: str,
        decision_client: Any | None,
        calibration_profile: Mapping[str, Any] | None,
        m_max: int = 3,
        capture_wire: bool = False,
        slot_id: str = "",
        parallel_microtree_regen: bool = True,
    ) -> None:
        if arm not in UPROG_CONTROLLER_ARMS:
            raise ValueError(f"Unsupported M04-v2 controller arm={arm!r}; valid={UPROG_CONTROLLER_ARMS}")
        self.arm = arm
        self.decision_client = decision_client
        self.profile = dict(calibration_profile or {})
        self.m_max = int(m_max)
        self.capture_wire = bool(capture_wire)
        self.slot_id = str(slot_id)
        self.parallel_microtree_regen = bool(parallel_microtree_regen)
        self._t041_delegate: M04T041Controller | None = None

        if arm == "T041-A2-MT":
            self._t041_delegate = M04T041Controller(
                arm="A2+MT-Judge",
                decision_client=decision_client,
                calibration_profile=calibration_profile,
                m_max=m_max,
                capture_wire=capture_wire,
                slot_id=slot_id,
                parallel_microtree_regen=parallel_microtree_regen,
            )
        elif arm != "N0":
            if decision_client is None:
                raise ValueError(f"arm={arm} requires a non-None decision_client")
            if not self.profile:
                raise ValueError(f"arm={arm} requires a calibrated T-043 routing profile")

    def _format_judge_log(
        self,
        req: DecisionRequest,
        resp: DecisionResponse,
        *,
        level_key: str,
        temp: float,
        batched_call_index: int = 0,
        batched_call_size: int = 1,
    ) -> tuple[dict[str, float] | None, dict[str, Any]]:
        log_entry: dict[str, Any] = {
            "level": level_key,
            "stage": req.metadata.get("stage"),
            "param": req.metadata.get("param"),
            "cand_idx": req.metadata.get("cand_idx"),
            "question_id": req.question_id,
            "model_slug": resp.model_slug,
            "model_family": resp.model_family,
            "status": resp.status,
            "latency_ms": resp.latency_ms,
            "batched_call_index": batched_call_index,
            "batched_call_size": batched_call_size,
            "temperature": temp,
            "raw_choice": resp.choice,
            "raw_probabilities": resp.probabilities,
            "error": resp.error,
        }
        if self.capture_wire:
            log_entry["request_wire"] = {
                "state_text_chars": len(req.state_text),
                "has_current_4b_draft_section": "### Current 4B Draft" in req.state_text,
                "state_text_head": req.state_text[:700],
                "state_text_tail": req.state_text[-700:],
                "instructions": req.instructions,
                "criteria": dict(req.criteria),
                "question_id": req.question_id,
            }
            if resp.native_wire is not None:
                log_entry["native_wire"] = resp.native_wire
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
        assert self.decision_client is not None
        temp = float(self.profile["temperatures"][level_key])
        stage_name = str(req.metadata.get("stage") or level_key)
        ctx = {
            "slot_id": self.slot_id,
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

    def _call_judge_batch(
        self,
        reqs: Sequence[DecisionRequest],
        *,
        level_key: str,
        step_idx: int,
        trace: dict[str, Any],
    ) -> list[tuple[dict[str, float], dict[str, Any]]]:
        assert self.decision_client is not None
        if not reqs:
            return []
        temp = float(self.profile["temperatures"][level_key])
        stage_name = str(reqs[0].metadata.get("stage") or level_key)
        ctx = {
            "slot_id": self.slot_id,
            "arm": self.arm,
            "step_idx": step_idx,
            "stage": stage_name,
        }
        if hasattr(self.decision_client, "decide_batch"):
            if _accepts_kwarg(self.decision_client.decide_batch, "context_meta"):
                resps = self.decision_client.decide_batch(
                    reqs, capture_wire=self.capture_wire, context_meta=ctx
                )
            else:
                resps = self.decision_client.decide_batch(reqs, capture_wire=self.capture_wire)
        else:
            resps = [self.decision_client.decide(r, capture_wire=self.capture_wire) for r in reqs]

        batch_sz = len(reqs)
        if not isinstance(resps, Sequence) or len(resps) != batch_sz:
            got_len = len(resps) if isinstance(resps, Sequence) else -1
            err_msg = f"JUDGE_BATCH_LENGTH_MISMATCH: expected {batch_sz} responses, got {got_len}"
            trace["judge_calls"].append(
                {
                    "level": level_key,
                    "stage": stage_name,
                    "status": "judge_error",
                    "batched_call_index": 0,
                    "batched_call_size": batch_sz,
                    "error": err_msg,
                }
            )
            trace["route_path"] = f"{stage_name}__judge_error_abort"
            raise JudgeFatalAbort(status="judge_error", error=err_msg, stage=stage_name, trace=trace)

        results: list[tuple[dict[str, float], dict[str, Any]]] = []
        abort_info: tuple[str, str] | None = None
        for idx, (req, resp) in enumerate(zip(reqs, resps)):
            nw_qid = resp.native_wire.get("question_id") if isinstance(resp.native_wire, Mapping) else None
            resp_qid = getattr(resp, "question_id", None) or nw_qid
            if resp_qid not in (None, req.question_id):
                abort_info = ("judge_error", f"JUDGE_BATCH_QID_MISMATCH: {resp_qid!r} != {req.question_id!r}")
                break
            cal_probs, log_entry = self._format_judge_log(
                req,
                resp,
                level_key=level_key,
                temp=temp,
                batched_call_index=idx,
                batched_call_size=batch_sz,
            )
            trace["judge_calls"].append(log_entry)
            if cal_probs is None and abort_info is None:
                abort_status = "unknown_hold" if resp.status == "unknown_hold" else "judge_error"
                abort_info = (abort_status, str(resp.error or f"judge_status_{resp.status}"))
            elif cal_probs is not None:
                results.append((cal_probs, log_entry))

        if abort_info is not None:
            trace["route_path"] = f"{stage_name}__{abort_info[0]}_abort"
            raise JudgeFatalAbort(
                status=abort_info[0],
                error=abort_info[1],
                stage=stage_name,
                trace=trace,
            )
        return results

    def _classify_param_slots(
        self,
        slots: Sequence[Mapping[str, Any]],
        slot_results: Sequence[tuple[dict[str, float], dict[str, Any]]],
    ) -> tuple[list[dict[str, Any]], bool]:
        if len(slot_results) != len(slots):
            raise RuntimeError(
                f"PARAM_SLOT_RESULT_COUNT_MISMATCH: expected {len(slots)}, got {len(slot_results)}"
            )
        param_cfg = self.profile["param_routing"]
        tau_cliff = float(param_cfg["tau_param_cliff"])
        tau_top1 = float(param_cfg["tau_abs_top1_param"])
        tau_gap = float(param_cfg["tau_abs_gap_param"])

        reasons: list[dict[str, Any]] = []
        any_slot_23 = False
        for slot, (sp_probs, _sp_log) in zip(slots, slot_results):
            sp_ranked = sorted_distribution(sp_probs)
            sp_top, sp_p1 = sp_ranked[0]
            sp_d1 = sp_p1 - (sp_ranked[1][1] if len(sp_ranked) > 1 else 0.0)
            if sp_top != "OK" and sp_p1 > 0.25 and sp_d1 >= tau_cliff:
                reasons.append(
                    {
                        "param_name": slot["param_name"],
                        "reason": sp_top,
                        "p1": round(sp_p1, 6),
                        "delta1": round(sp_d1, 6),
                    }
                )
                if sp_p1 >= tau_top1 and sp_d1 >= tau_gap:
                    any_slot_23 = True
        return reasons, any_slot_23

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
        # Ensure T041-A2-MT delegate regen_calls also label synthesized_empty_direct explicitly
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
        if self._t041_delegate is not None:
            captured_obs: list[str] = []

            def _wrap_probe_one(act: dict[str, Any]) -> SandboxProbeOutcome:
                p = sandbox_probe_fn(act)
                captured_obs.append(p.obs_text)
                return p

            def _wrap_probe_batch(acts: Sequence[dict[str, Any]]) -> list[SandboxProbeOutcome]:
                assert sandbox_probe_batch_fn is not None
                ps = sandbox_probe_batch_fn(acts)
                captured_obs.extend(p.obs_text for p in ps)
                return ps

            out = self._t041_delegate.run_step(
                env=env,
                step_idx=step_idx,
                system_instructions=system_instructions,
                tools=tools,
                messages=messages,
                allowed_actions=allowed_actions,
                action_descriptions=action_descriptions,
                admissible_commands=admissible_commands,
                executor_generate_fn=executor_generate_fn,
                sandbox_probe_fn=_wrap_probe_one,
                sandbox_probe_batch_fn=_wrap_probe_batch if sandbox_probe_batch_fn is not None else None,
                alfworld_cmd_renderer=alfworld_cmd_renderer,
            )
            out["trace"]["arm"] = "T041-A2-MT"
            for sp_entry, full_txt in zip(out["trace"].get("sandbox_probes") or [], captured_obs):
                sp_entry["obs_text"] = full_txt
            return out

        base_messages = [deepcopy(dict(m)) for m in messages]
        exec_accepts_gen_idx = _accepts_kwarg(executor_generate_fn, "gen_idx")
        exec_accepts_tc = _accepts_kwarg(executor_generate_fn, "tool_choice_override")
        next_gen_idx = 0

        def _invoke_exec(
            req_msgs: list[dict[str, Any]],
            tag: str,
            g_idx: int,
            tc_override: str | Mapping[str, Any] | None = None,
        ) -> dict[str, Any]:
            kwargs: dict[str, Any] = {}
            if exec_accepts_gen_idx:
                kwargs["gen_idx"] = g_idx
            if exec_accepts_tc:
                kwargs["tool_choice_override"] = tc_override
            return executor_generate_fn(req_msgs, tag, **kwargs)

        if self.arm == "N0":
            t_a0 = time.perf_counter()
            resp_a0 = _invoke_exec(base_messages, "draft_a0", next_gen_idx, None)
            draft_a0_wall_sec = time.perf_counter() - t_a0
            action_a0 = extract_draft_action_from_response(
                resp_a0, env=env, alfworld_cmd_renderer=alfworld_cmd_renderer
            )
            sig_a0 = canonical_action_signature(action_a0, env=env)
            trace_n0: dict[str, Any] = {
                "arm": self.arm,
                "env": env,
                "step_idx": step_idx,
                "draft_a0_kind": action_a0["kind"],
                "draft_a0_tool": action_a0.get("tool_name"),
                "draft_a0_cmd": action_a0.get("command_text"),
                "draft_a0_sig": sig_a0,
                "draft_a0_usage": _extract_usage_summary(resp_a0),
                "draft_a0_latency_ms": float(resp_a0.get("latency_ms") or round(draft_a0_wall_sec * 1000.0, 2)),
                "draft_a0_wall_sec": round(draft_a0_wall_sec, 4),
                "entry_parallel_wall_sec": round(draft_a0_wall_sec, 4),
                "regen_wall_sec": 0.0,
                "judge_calls": [],
                "regen_calls": [],
                "sandbox_probes": [],
                "intervened": False,
                "route_path": "N0_direct",
            }
            if self.capture_wire:
                trace_n0["draft_a0_wire"] = {
                    "messages_count": len(base_messages),
                    "request_wire": resp_a0.get("_request_wire"),
                    "draft_action": action_a0,
                }
            return {"chosen_response": resp_a0, "chosen_action": action_a0, "trace": trace_n0}

        # ---- Step Entry: Render 3-section draftless `base_state` + Concurrent `draft_a0` & `Blind Exam I` ----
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
        with ThreadPoolExecutor(max_workers=2) as entry_pool:
            fut_a0 = entry_pool.submit(_task_a0)
            fut_e1 = entry_pool.submit(
                self._call_judge_raw, req_act, level_key="action", step_idx=step_idx
            )
            resp_a0, draft_a0_wall_sec = fut_a0.result()
            act_probs_opt, e1_log, e1_resp, e1_stage = fut_e1.result()
        entry_parallel_wall_sec = time.perf_counter() - t_entry0

        action_a0 = extract_draft_action_from_response(
            resp_a0, env=env, alfworld_cmd_renderer=alfworld_cmd_renderer
        )
        sig_a0 = canonical_action_signature(action_a0, env=env)

        trace: dict[str, Any] = {
            "arm": self.arm,
            "env": env,
            "step_idx": step_idx,
            "turn_has_prior_tool_success": bool(turn_has_prior_tool_success),
            "draft_a0_kind": action_a0["kind"],
            "draft_a0_tool": action_a0.get("tool_name"),
            "draft_a0_cmd": action_a0.get("command_text"),
            "draft_a0_sig": sig_a0,
            "draft_a0_usage": _extract_usage_summary(resp_a0),
            "draft_a0_wall_sec": round(draft_a0_wall_sec, 4),
            "entry_parallel_wall_sec": round(entry_parallel_wall_sec, 4),
            "regen_wall_sec": 0.0,
            "judge_calls": [e1_log],
            "regen_calls": [],
            "sandbox_probes": [],
            "intervened": False,
            "route_path": "pending",
        }
        if self.capture_wire:
            trace["draft_a0_wire"] = {
                "messages_count": len(base_messages),
                "request_wire": resp_a0.get("_request_wire"),
                "draft_action": action_a0,
            }

        if act_probs_opt is None:
            abort_status = "unknown_hold" if e1_resp.status == "unknown_hold" else "judge_error"
            trace["route_path"] = f"{e1_stage}__{abort_status}_abort"
            raise JudgeFatalAbort(
                status=abort_status,
                error=str(e1_resp.error or f"judge_status_{e1_resp.status}"),
                stage=e1_stage,
                trace=trace,
            )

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

        # Helper to probe a list of unique actions (cached by canonical signature within this step)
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

        # ---- §3.2.1 Branch 1: Flat Blind Action Distribution (`2-1_pass`) ----
        if regime == "2-1_pass":
            trace["route_path"] = "action_21_flat_pass_a0"
            return {"chosen_response": resp_a0, "chosen_action": action_a0, "trace": trace}

        # ---- §3.2.2 Branch 2: Terminal Equivalence Short-Circuit (`Fix E2`) ----
        if (
            action_a0["kind"] == "direct_message"
            and not action_a0.get("tool_name")
            and active_elites
            and all(e in TERMINAL_ACTIONS for e in active_elites)
        ):
            trace["route_path"] = "action_terminal_agree_pass_a0"
            return {"chosen_response": resp_a0, "chosen_action": action_a0, "trace": trace}

        # ---- §3.2.3 Branch 3: Single-Branch Same-Action Path (`is_same_action_as_draft`) ----
        if is_same_action_as_draft(action_a0, top1_act, env=env):
            if (
                self.arm in ("U-Prog-NoE3", "U-Prog-Clean-NoE3")
                or env != "bfcl"
                or not sr.draft_needs_param_review(action_a0, tools)
            ):
                trace["route_path"] = "action_agree_pass_a0"
                return {"chosen_response": resp_a0, "chosen_action": action_a0, "trace": trace}

            # U-Prog-Full / v2 / Clean-Full + BFCL + parameterized tool -> Single-branch batched Exam III
            tname = str(action_a0.get("tool_name") or "")
            actual_args = sr._parse_tool_arguments(action_a0.get("arguments"))
            slots = sr.build_param_review_slots(tool_name=tname, tools=tools, actual_args=actual_args)
            reqs_e3 = [
                DecisionRequest(
                    state_text=base_state,
                    instructions=q_s["instructions"],
                    criteria=q_s["criteria"],
                    question_id=f"cand_0_slot_{j_idx}",
                    metadata={
                        "stage": "uprog_single_exam3",
                        "env": env,
                        "cand_idx": 0,
                        "param": slot["param_name"],
                    },
                )
                for j_idx, (slot, q_s) in enumerate(
                    (
                        s,
                        build_joint_exam3_slot_question(tool_name=tname, all_slots=slots, target_slot=s),
                    )
                    for s in slots
                )
            ]
            slot_res = self._call_judge_batch(reqs_e3, level_key="param", step_idx=step_idx, trace=trace)
            reasons, any_23 = self._classify_param_slots(slots, slot_res)
            trace["exam3_diagnostics"] = [{"cand_idx": 0, "tool": tname, "reasons": reasons}]

            if not reasons:
                trace["route_path"] = "action_agree_exam3_ok_pass_a0"
                return {"chosen_response": resp_a0, "chosen_action": action_a0, "trace": trace}

            if self.arm == "U-Prog-Clean-Full":
                guidance = (
                    build_preexec_tool_directive_feedback(tname, actual_args, reasons)
                    if any_23
                    else build_preexec_tool_advisory_feedback(tname, actual_args, reasons)
                )
                regen_msgs = append_ephemeral_preexec_tool_feedback(
                    base_messages,
                    call_id=f"precheck_{step_idx}_0",
                    tool_name=tname,
                    candidate_args=actual_args,
                    feedback_text=guidance,
                )
            elif self.arm == "U-Prog-Full-v2":
                guidance = (
                    build_param_v2_directive_guidance(tname, actual_args, reasons)
                    if any_23
                    else build_param_v2_advisory_guidance(tname, actual_args, reasons)
                )
                regen_msgs = append_ephemeral_tail_guidance(base_messages, guidance)
            else:
                guidance = (
                    build_param_directive_guidance(tname, reasons)
                    if any_23
                    else build_param_advisory_guidance(tname, reasons)
                )
                regen_msgs = append_ephemeral_tail_guidance(base_messages, guidance)
            tc_named = {"type": "function", "function": {"name": tname}}
            g_idx = next_gen_idx
            next_gen_idx += 1
            t_rp = time.perf_counter()
            resp_fix = _invoke_exec(regen_msgs, "single_exam3_param_fix", g_idx, tc_named)
            trace["regen_wall_sec"] = round(trace["regen_wall_sec"] + (time.perf_counter() - t_rp), 4)
            act_fix = extract_draft_action_from_response(
                resp_fix, env=env, alfworld_cmd_renderer=alfworld_cmd_renderer
            )
            sig_fix = canonical_action_signature(act_fix, env=env)
            rlog_s: dict[str, Any] = {
                "tag": "single_exam3_param_fix",
                "target": tname,
                "tool_choice": tc_named,
                "sig": sig_fix,
                "changed": sig_fix != sig_a0,
                "usage": _extract_usage_summary(resp_fix),
            }
            if self.capture_wire:
                rlog_s["guidance"] = guidance
                rlog_s["request_wire"] = resp_fix.get("_request_wire")
            trace["regen_calls"].append(rlog_s)

            if sig_fix == sig_a0:
                trace["route_path"] = "action_agree_exam3_unchanged_pass_a0"
                return {"chosen_response": resp_a0, "chosen_action": action_a0, "trace": trace}

            _ensure_probed([(sig_a0, action_a0, "orig_a0"), (sig_fix, act_fix, "single_a0_fix")])
            dedup_pair = [
                {
                    "internal_tag": "orig_a0",
                    "response": resp_a0,
                    "action": action_a0,
                    "sig": sig_a0,
                    "contains_a0": True,
                    "probe": probe_cache[sig_a0],
                },
                {
                    "internal_tag": "single_a0_fix",
                    "response": resp_fix,
                    "action": act_fix,
                    "sig": sig_fix,
                    "contains_a0": False,
                    "probe": probe_cache[sig_fix],
                },
            ]
            return _run_anonymized_mt_judge(dedup_pair, route_prefix="action_agree_exam3_mt_judge")

        # ---- §3.2.4 Branch 4: Unified Multi-Branch Microtree Path ----
        post_gt_zero_arg_guard = (
            env == "bfcl"
            and action_a0["kind"] == "direct_message"
            and not action_a0.get("tool_name")
            and bool(turn_has_prior_tool_success)
            and top1_act in TERMINAL_ACTIONS
        )
        filtered_elites: list[str] = []
        skipped_zero_arg: list[str] = []
        for elite_act in active_elites:
            if (
                post_gt_zero_arg_guard
                and elite_act not in TERMINAL_ACTIONS
                and try_empty_param_direct_response(elite_act, tools) is not None
            ):
                skipped_zero_arg.append(elite_act)
                continue
            filtered_elites.append(elite_act)
        if skipped_zero_arg:
            trace["filtered_post_gt_zero_arg_elites"] = skipped_zero_arg

        if not filtered_elites or (
            action_a0["kind"] == "direct_message"
            and not action_a0.get("tool_name")
            and all(e in TERMINAL_ACTIONS for e in filtered_elites)
        ):
            trace["route_path"] = "action_post_gt_zero_arg_guard_pass_a0"
            return {"chosen_response": resp_a0, "chosen_action": action_a0, "trace": trace}

        # Prepare initial guided branch specs
        guided_specs: list[dict[str, Any]] = []
        for idx, elite_act in enumerate(filtered_elites, start=1):
            tag = f"mt_init_{idx}"
            if elite_act in TERMINAL_ACTIONS:
                guidance = build_action_directive_guidance(elite_act, env=env)
                if self.arm in UPROG_CLEAN_ARMS:
                    tc_ov: str | Mapping[str, Any] | None = "none" if env == "bfcl" else "auto"
                    regen_msgs = append_ephemeral_system_guidance(base_messages, guidance)
                    g_mode = "system_directive"
                else:
                    tc_ov = "none"
                    regen_msgs = append_ephemeral_tail_guidance(base_messages, guidance)
                    g_mode = "tail_directive"
                g_idx = next_gen_idx
                next_gen_idx += 1
                guided_specs.append(
                    {
                        "direct": False,
                        "tag": tag,
                        "mode": g_mode,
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
                    if self.arm in UPROG_CLEAN_ARMS:
                        guidance = ""
                        regen_msgs = [deepcopy(dict(m)) for m in base_messages]
                        g_mode = "pure_named_tool_choice"
                    else:
                        guidance = build_action_directive_guidance(elite_act, env=env)
                        regen_msgs = append_ephemeral_tail_guidance(base_messages, guidance)
                        g_mode = "tail_directive"
                    g_idx = next_gen_idx
                    next_gen_idx += 1
                    guided_specs.append(
                        {
                            "direct": False,
                            "tag": tag,
                            "mode": g_mode,
                            "target": elite_act,
                            "tool_choice": tc_ov,
                            "guidance": guidance,
                            "regen_msgs": regen_msgs,
                            "gen_idx": g_idx,
                        }
                    )
            else:
                # ALFWorld: single wrapper tool `alfworld_step`, keep `tool_choice="auto"`
                tc_ov = "auto"
                guidance = build_action_directive_guidance(elite_act, env=env)
                if self.arm in UPROG_CLEAN_ARMS:
                    regen_msgs = append_ephemeral_system_guidance(base_messages, guidance)
                    g_mode = "system_directive"
                else:
                    regen_msgs = append_ephemeral_tail_guidance(base_messages, guidance)
                    g_mode = "tail_directive"
                g_idx = next_gen_idx
                next_gen_idx += 1
                guided_specs.append(
                    {
                        "direct": False,
                        "tag": tag,
                        "mode": g_mode,
                        "target": elite_act,
                        "tool_choice": tc_ov,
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

        # Deduplicate `[a_0] + guided` by canonical_action_signature
        dedup_initial: list[dict[str, Any]] = []
        dedup_init_by_sig: dict[str, dict[str, Any]] = {}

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
            if s in dedup_init_by_sig:
                if rb["is_a0"]:
                    dedup_init_by_sig[s]["contains_a0"] = True
                dedup_init_by_sig[s]["merged_tags"].append(rb["internal_tag"])
            else:
                ent = {
                    "internal_tag": rb["internal_tag"],
                    "merged_tags": [rb["internal_tag"]],
                    "response": rb["response"],
                    "action": rb["action"],
                    "sig": s,
                    "contains_a0": bool(rb["is_a0"]),
                }
                dedup_init_by_sig[s] = ent
                dedup_initial.append(ent)

        # ---- Stage 2 (U-Prog-Full / v2 / Clean-Full & BFCL): Single Shared-`base_state` Cross-Branch Batched `Exam III` ----
        repaired_by_bidx: dict[int, dict[str, Any]] = {}
        if self.arm in ("U-Prog-Full", "U-Prog-Full-v2", "U-Prog-Clean-Full") and env == "bfcl":
            joint_reqs: list[DecisionRequest] = []
            slot_slices: list[tuple[int, str, dict[str, Any], list[dict[str, Any]], int, int]] = []
            for b_idx, br in enumerate(dedup_initial):
                if sr.draft_needs_param_review(br["action"], tools):
                    tname_b = str(br["action"].get("tool_name") or "")
                    args_b = sr._parse_tool_arguments(br["action"].get("arguments"))
                    slots_b = sr.build_param_review_slots(
                        tool_name=tname_b, tools=tools, actual_args=args_b
                    )
                    if slots_b:
                        start_pos = len(joint_reqs)
                        for j_idx, s_obj in enumerate(slots_b):
                            q_s = build_joint_exam3_slot_question(
                                tool_name=tname_b, all_slots=slots_b, target_slot=s_obj
                            )
                            joint_reqs.append(
                                DecisionRequest(
                                    state_text=base_state,
                                    instructions=q_s["instructions"],
                                    criteria=q_s["criteria"],
                                    question_id=f"cand_{b_idx}_slot_{j_idx}",
                                    metadata={
                                        "stage": "uprog_joint_exam3",
                                        "env": env,
                                        "cand_idx": b_idx,
                                        "param": s_obj["param_name"],
                                    },
                                )
                            )
                        slot_slices.append((b_idx, tname_b, args_b, slots_b, start_pos, len(joint_reqs)))

            if joint_reqs:
                joint_res = self._call_judge_batch(
                    joint_reqs, level_key="param", step_idx=step_idx, trace=trace
                )
                exam3_diags: list[dict[str, Any]] = []
                fix_specs: list[dict[str, Any]] = []
                for b_idx, tname_b, args_b, slots_b, s_pos, e_pos in slot_slices:
                    reasons_b, any_23_b = self._classify_param_slots(
                        slots_b, joint_res[s_pos:e_pos]
                    )
                    exam3_diags.append(
                        {
                            "cand_idx": b_idx,
                            "internal_tag": dedup_initial[b_idx]["internal_tag"],
                            "tool": tname_b,
                            "reasons": reasons_b,
                        }
                    )
                    if reasons_b:
                        if self.arm == "U-Prog-Clean-Full":
                            guidance_b = (
                                build_preexec_tool_directive_feedback(tname_b, args_b, reasons_b)
                                if any_23_b
                                else build_preexec_tool_advisory_feedback(tname_b, args_b, reasons_b)
                            )
                            regen_msgs_b = append_ephemeral_preexec_tool_feedback(
                                base_messages,
                                call_id=f"precheck_{step_idx}_{b_idx}",
                                tool_name=tname_b,
                                candidate_args=args_b,
                                feedback_text=guidance_b,
                            )
                        elif self.arm == "U-Prog-Full-v2":
                            guidance_b = (
                                build_param_v2_directive_guidance(tname_b, args_b, reasons_b)
                                if any_23_b
                                else build_param_v2_advisory_guidance(tname_b, args_b, reasons_b)
                            )
                            regen_msgs_b = append_ephemeral_tail_guidance(base_messages, guidance_b)
                        else:
                            guidance_b = (
                                build_param_directive_guidance(tname_b, reasons_b)
                                if any_23_b
                                else build_param_advisory_guidance(tname_b, reasons_b)
                            )
                            regen_msgs_b = append_ephemeral_tail_guidance(base_messages, guidance_b)
                        tc_b = {"type": "function", "function": {"name": tname_b}}
                        g_idx = next_gen_idx
                        next_gen_idx += 1
                        fix_specs.append(
                            {
                                "b_idx": b_idx,
                                "tag": f"mt_exam3_fix_{b_idx}",
                                "target": tname_b,
                                "tool_choice": tc_b,
                                "guidance": guidance_b,
                                "regen_msgs": regen_msgs_b,
                                "gen_idx": g_idx,
                            }
                        )
                trace["exam3_diagnostics"] = exam3_diags

                def _run_fix_spec(fsp: dict[str, Any]) -> tuple[int, dict[str, Any], dict[str, Any], dict[str, Any]]:
                    resp_f = _invoke_exec(
                        fsp["regen_msgs"], fsp["tag"], fsp["gen_idx"], fsp["tool_choice"]
                    )
                    act_f = extract_draft_action_from_response(
                        resp_f, env=env, alfworld_cmd_renderer=alfworld_cmd_renderer
                    )
                    sig_f = canonical_action_signature(act_f, env=env)
                    rlog_f: dict[str, Any] = {
                        "tag": fsp["tag"],
                        "mode": "exam3_param_fix",
                        "target": fsp["target"],
                        "tool_choice": fsp["tool_choice"],
                        "sig": sig_f,
                        "changed": sig_f != dedup_initial[fsp["b_idx"]]["sig"],
                        "usage": _extract_usage_summary(resp_f),
                    }
                    if self.capture_wire:
                        rlog_f["guidance"] = fsp["guidance"]
                        rlog_f["request_wire"] = resp_f.get("_request_wire")
                    return fsp["b_idx"], resp_f, act_f, rlog_f

                if fix_specs:
                    t_rf0 = time.perf_counter()
                    if self.parallel_microtree_regen and len(fix_specs) > 1:
                        with ThreadPoolExecutor(max_workers=len(fix_specs)) as fpool:
                            ffuts = [fpool.submit(_run_fix_spec, fsp) for fsp in fix_specs]
                            fix_outs = [f.result() for f in ffuts]
                    else:
                        fix_outs = [_run_fix_spec(fsp) for fsp in fix_specs]
                    trace["regen_wall_sec"] = round(
                        trace["regen_wall_sec"] + (time.perf_counter() - t_rf0), 4
                    )
                    fix_outs.sort(key=lambda x: x[0])
                    for b_idx, resp_f, act_f, rlog_f in fix_outs:
                        trace["regen_calls"].append(rlog_f)
                        sig_f = rlog_f["sig"]
                        if sig_f != dedup_initial[b_idx]["sig"]:
                            repaired_by_bidx[b_idx] = {
                                "internal_tag": rlog_f["tag"],
                                "response": resp_f,
                                "action": act_f,
                                "sig": sig_f,
                            }

        # Fast exit if all guided branches converged to a_0 AND no distinct Exam III repair was produced
        if len(dedup_initial) == 1 and not repaired_by_bidx:
            trace["route_path"] = f"{regime}_all_converged_to_a0"
            return {"chosen_response": resp_a0, "chosen_action": action_a0, "trace": trace}

        # Probe any candidates needed for repair representative selection
        repair_probe_reqs: list[tuple[str, dict[str, Any], str]] = []
        for b_idx, rep in repaired_by_bidx.items():
            orig_br = dedup_initial[b_idx]
            if not orig_br["contains_a0"]:
                repair_probe_reqs.append((orig_br["sig"], orig_br["action"], orig_br["internal_tag"]))
            repair_probe_reqs.append((rep["sig"], rep["action"], rep["internal_tag"]))
        _ensure_probed(repair_probe_reqs)

        # Build post-repair candidate list per §3.2.4:
        # - Guided branch: replace with `fix` iff `not probe_fix.had_error or probe_orig.had_error`; else keep orig.
        # - `a_0` branch: ALWAYS preserve original `a_0`; if `a_0_fix` has `not probe_fix.had_error`, append alongside.
        selected_candidates: list[dict[str, Any]] = []
        for b_idx, orig_br in enumerate(dedup_initial):
            rep = repaired_by_bidx.get(b_idx)
            if orig_br["contains_a0"]:
                selected_candidates.append(orig_br)
                if rep is not None and not probe_cache[rep["sig"]].had_error:
                    selected_candidates.append(
                        {
                            "internal_tag": rep["internal_tag"],
                            "response": rep["response"],
                            "action": rep["action"],
                            "sig": rep["sig"],
                            "contains_a0": False,
                        }
                    )
            else:
                if rep is not None:
                    p_orig = probe_cache[orig_br["sig"]]
                    p_fix = probe_cache[rep["sig"]]
                    if (not p_fix.had_error) or p_orig.had_error:
                        selected_candidates.append(
                            {
                                "internal_tag": rep["internal_tag"],
                                "response": rep["response"],
                                "action": rep["action"],
                                "sig": rep["sig"],
                                "contains_a0": False,
                            }
                        )
                    else:
                        selected_candidates.append(orig_br)
                else:
                    selected_candidates.append(orig_br)

        # Secondary deduplication by canonical_action_signature before MT-Judge
        dedup_final: list[dict[str, Any]] = []
        dedup_final_by_sig: dict[str, dict[str, Any]] = {}
        for cand in selected_candidates:
            s = cand["sig"]
            if s in dedup_final_by_sig:
                if cand["contains_a0"]:
                    dedup_final_by_sig[s]["contains_a0"] = True
            else:
                entry = {
                    "internal_tag": cand["internal_tag"],
                    "response": cand["response"],
                    "action": cand["action"],
                    "sig": s,
                    "contains_a0": bool(cand["contains_a0"]),
                }
                dedup_final_by_sig[s] = entry
                dedup_final.append(entry)

        if len(dedup_final) == 1:
            only = dedup_final[0]
            trace["route_path"] = f"{regime}_single_unique_branch_pass"
            trace["intervened"] = only["sig"] != sig_a0
            return {"chosen_response": only["response"], "chosen_action": only["action"], "trace": trace}

        # Ensure all final unique branches are sandbox-probed before Anonymized MT-Judge
        _ensure_probed([(b["sig"], b["action"], b["internal_tag"]) for b in dedup_final])
        for b in dedup_final:
            b["probe"] = probe_cache[b["sig"]]

        return _run_anonymized_mt_judge(dedup_final, route_prefix=f"{regime}__uprog_mt_judge")
