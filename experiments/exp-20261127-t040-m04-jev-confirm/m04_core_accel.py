"""Zero-behavior-drift accelerated M04 Harness Controller for T-040 (`jev-1.14.0`).

Strictly implements S1.5 approved_design_spec.md §2, §3 & §5 without mutating frozen T-036 `m04_core.py`:
- Imports ALL pure prompt builders, guidance templates, state renderer, routing formulas,
  deduplication/signature helpers, and temperature scaling directly from frozen T-036 `m04_core.py`
  and frozen T-035 `state_renderer.py`.
- Three execution-level accelerations (100% semantically & output-equivalent to serial T-036):
  1) `A1 L2A` multi-parameter single-request fan-out (`decide_batch` sharing one `state_text`);
  2) Microtree parallel `regen_calls` with synchronous empty-param-direct resolution and
     deterministic pre-assigned `gen_idx` seeds in canonical branch order;
  3) Parallel ALFWorld sandbox probes via `sandbox_probe_batch_fn` returning outcomes in
     canonical `dedup_branches` order (BFCL remains strictly serial to protect `HybridClockTape`).
- Strict `unknown_hold` & non-retryable `judge_error` isolation: raises `JudgeFatalAbort`
  carrying `status` (`"unknown_hold"` or `"judge_error"`), `error`, and partial `trace` so ONLY
  the affected slot aborts cleanly as `scored=False` instead of silently falling back to `a_0`.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import inspect
from pathlib import Path
import sys
import time
from typing import Any, Callable, Mapping, Sequence

EXP_DIR = Path(__file__).resolve().parent
WORKTREE_ROOT = EXP_DIR.parents[1]
T035_DIR = WORKTREE_ROOT / "experiments" / "exp-20261125-t035-local-decision-model-arena"
T036_DIR = WORKTREE_ROOT / "experiments" / "exp-20261125-t036-m04-online-harness"
for _p in (str(T035_DIR), str(T036_DIR), str(EXP_DIR)):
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

T040_ARMS: tuple[str, ...] = ("N0", "A2+MT-Judge", "A1+MT-Judge", "A1-NoMT")


class JudgeFatalAbort(RuntimeError):
    """Raised when a required external Jev call fails or enters unknown_hold (slot-level abort)."""

    def __init__(
        self,
        *,
        status: str,
        error: str,
        stage: str,
        trace: dict[str, Any],
    ) -> None:
        super().__init__(f"{status} at {stage}: {error}")
        self.status = status  # "unknown_hold" | "judge_error"
        self.error = error
        self.stage = stage
        self.trace = trace


def _accepts_kwarg(fn: Callable[..., Any], kw_name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD or param.name == kw_name:
            return True
    return False


class M04AccelController:
    """Zero-drift accelerated M04 controller for TypeSafe Jev 1.14 (`K1`)."""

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
        if arm not in T040_ARMS:
            raise ValueError(f"Unsupported T-040 arm={arm!r}; valid={T040_ARMS}")
        self.arm = arm
        self.decision_client = decision_client
        self.profile = dict(calibration_profile or {})
        self.m_max = int(m_max)
        self.capture_wire = bool(capture_wire)
        self.slot_id = str(slot_id)
        self.parallel_microtree_regen = bool(parallel_microtree_regen)
        if arm != "N0":
            if decision_client is None:
                raise ValueError(f"arm={arm} requires a non-None decision_client")
            if not self.profile:
                raise ValueError(f"arm={arm} requires a calibrated routing profile")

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

    def _call_judge(
        self,
        req: DecisionRequest,
        *,
        level_key: str,
        step_idx: int,
        trace: dict[str, Any],
    ) -> tuple[dict[str, float], dict[str, Any]]:
        assert self.decision_client is not None
        temp = float(self.profile["temperatures"][level_key])
        ctx = {
            "slot_id": self.slot_id,
            "arm": self.arm,
            "step_idx": step_idx,
            "stage": str(req.metadata.get("stage") or level_key),
        }
        if _accepts_kwarg(self.decision_client.decide, "context_meta"):
            resp = self.decision_client.decide(req, capture_wire=self.capture_wire, context_meta=ctx)
        else:
            resp = self.decision_client.decide(req, capture_wire=self.capture_wire)
        cal_probs, log_entry = self._format_judge_log(req, resp, level_key=level_key, temp=temp)
        trace["judge_calls"].append(log_entry)
        if cal_probs is None:
            abort_status = "unknown_hold" if resp.status == "unknown_hold" else "judge_error"
            trace["route_path"] = f"{ctx['stage']}__{abort_status}_abort"
            raise JudgeFatalAbort(
                status=abort_status,
                error=str(resp.error or f"judge_status_{resp.status}"),
                stage=ctx["stage"],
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
        ctx = {
            "slot_id": self.slot_id,
            "arm": self.arm,
            "step_idx": step_idx,
            "stage": str(reqs[0].metadata.get("stage") or level_key),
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

        if len(resps) != len(reqs):
            trace["route_path"] = f"{ctx['stage']}__judge_error_abort"
            raise JudgeFatalAbort(
                status="judge_error",
                error=f"BATCH_LEN_MISMATCH: expected {len(reqs)}, got {len(resps)}",
                stage=ctx["stage"],
                trace=trace,
            )

        out: list[tuple[dict[str, float], dict[str, Any]]] = []
        first_abort: tuple[str, str] | None = None
        for idx, (req, resp) in enumerate(zip(reqs, resps)):
            cal_probs, log_entry = self._format_judge_log(
                req,
                resp,
                level_key=level_key,
                temp=temp,
                batched_call_index=idx,
                batched_call_size=len(reqs),
            )
            trace["judge_calls"].append(log_entry)
            if cal_probs is None:
                if first_abort is None:
                    abort_status = "unknown_hold" if resp.status == "unknown_hold" else "judge_error"
                    first_abort = (abort_status, str(resp.error or f"judge_status_{resp.status}"))
            else:
                out.append((cal_probs, log_entry))

        if first_abort is not None:
            abort_status, err_msg = first_abort
            trace["route_path"] = f"{ctx['stage']}__{abort_status}_abort"
            raise JudgeFatalAbort(
                status=abort_status,
                error=err_msg,
                stage=ctx["stage"],
                trace=trace,
            )
        return out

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
        """Run one full M04 decision step with zero-drift K1 accelerations."""
        base_messages = [deepcopy(dict(m)) for m in messages]
        # Resolve callback signature ONCE before invocation (NEVER swallow runtime TypeError!)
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

        # Clean 4-section English state shared by ALL Judge stages (frozen state_renderer.py)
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

            # ---- Level-2A: PARAM_ERROR -> Single-Request Multi-Question Fan-Out + P2 NO-MICROTREE ----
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

            # Otherwise l1_top == "ACTION_ERROR": fall through into L2B action routing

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

        # Regime 2-3: single sharp peak -> direct Directive(c_1), NO microtree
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

        # Orthogonal ablation arm A1-NoMT: skip microtree directly to pass a_0
        if self.arm == "A1-NoMT":
            trace["route_path"] = f"a1_nomt_skip_{regime}_pass_a0"
            return {"chosen_response": resp_a0, "chosen_action": action_a0, "trace": trace}

        # ---- Regime 2-2 (Action-ONLY cloned-sandbox 1-step microtree with parallel regen) ----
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

        # Execute pending LLM regens in parallel (with pre-assigned deterministic seeds) and reassemble in canonical order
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

        # Deduplicate identical action signatures (keep branch_a0 first if matched!)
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

        # Execute 1-step cloned sandbox probes (parallel batch for ALFWorld, serial for BFCL)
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

        # Feedback Arbitrator: MT-Judge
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
