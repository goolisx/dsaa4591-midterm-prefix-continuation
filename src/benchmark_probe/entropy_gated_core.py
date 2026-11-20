"""Benchmark-agnostic Decoupled Monitoring & Normalized-Entropy-Gated Guidance Core (T-017).

Zero benchmark-name branches or dataset-specific heuristics exist in this module.
Core principles:
1. Decouples Disagreement Monitoring (dense k=1 or fixed-window k=3 + critical stop/error/stall
   events) from Uncertainty-Gated Intervention.
2. Evaluates normalized Shannon entropy H_norm = H_t / ln(K_t) in [0, 1] over the Passive Choice
   Judge's unprojected action distribution (AffordanceConfig() == BASE, SchemaGroundingProjector).
3. Fires non-binding Advisory Reflection (EG-ADV) and optional 1-step isolated counterfactual
   Disagreement Microtree arbitration (EG-MT) strictly when a disagreement occurs AND H_norm < tau,
   where tau = 0.37 is calibrated once offline on development receipts and globally frozen.
"""

from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path
import shutil
from typing import Any, Callable

from benchmark_probe.affordance_projector import (
    AffordanceConfig,
    ProjectedStateTypeSafe,
    SchemaGroundingProjector,
    TurnAffordanceProjector,
    check_public_argument_grounding,
    is_empty_object_parameters,
    verify_response_public_feasibility,
)
from benchmark_probe.goal_window import _calls
from benchmark_probe.goal_window_bridge import GoalWindowBridge
from benchmark_probe.hd_spectree_v21_core import (
    HDSpecTreeV21Core,
    default_tool_error_str,
    first_action_name,
)
from benchmark_probe.on_demand import ProtocolError, digest, public_state, require
from fyp_pilot.protocol import canonical_json

FROZEN_GLOBAL_TAU: float = 0.37
BLOCKING_TYPESAFE_STATUSES: frozenset[str] = frozenset({"unknown", "sent", "reserved"})
POSTERIOR_MASS_TOLERANCE: float = 1e-2


def seed_typesafe_cache_strict(shared_ts_dir: Path, source_dirs: list[Path]) -> int:
    """Seed settled HTTP-200 receipts and blocking holds across BOTH state-* and decision-* envelopes.

    Invariants:
    - Raises ProtocolError if any receipt JSON in source_dirs is unreadable/corrupted.
    - Blocking holds (unknown/sent/reserved) take strict precedence over settled receipts and
      materialize under original filename AND both state-<sha24>.json and decision-<sha24>.json.
    - Post-condition verifies every upstream blocking hold request_sha256 resolves to a blocking
      receipt in shared_ts_dir before any live transport is enabled.
    """
    shared_ts_dir.mkdir(parents=True, exist_ok=True)
    blocking_by_dest_name: dict[str, Path] = {}
    expected_hold_shas: set[str] = set()
    settled_by_dest_name: dict[str, Path] = {}

    for src in source_dirs:
        if not src.is_dir():
            continue
        for pat in ("state-*.json", "decision-*.json"):
            for jf in sorted(src.glob(pat)):
                try:
                    data = json.loads(jf.read_text(encoding="utf-8"))
                except Exception as exc:
                    raise ProtocolError(
                        "corrupted_typesafe_seed_receipt", f"Unreadable receipt {jf}: {exc}"
                    ) from exc
                if not isinstance(data, dict):
                    raise ProtocolError("corrupted_typesafe_seed_receipt", f"Non-dict receipt {jf}")
                st = str(data.get("status") or "")
                rsha = data.get("request_sha256")
                if st in BLOCKING_TYPESAFE_STATUSES:
                    require(
                        isinstance(rsha, str) and len(rsha) == 64,
                        f"blocking_hold_missing_valid_request_sha256:{jf}",
                    )
                    expected_hold_shas.add(rsha)
                    blocking_by_dest_name[jf.name] = jf
                    blocking_by_dest_name[f"state-{rsha[:24]}.json"] = jf
                    blocking_by_dest_name[f"decision-{rsha[:24]}.json"] = jf
                elif st == "settled" and data.get("http_status") == 200:
                    settled_by_dest_name.setdefault(jf.name, jf)

    copied = 0
    for name, src_jf in blocking_by_dest_name.items():
        src_rsha = json.loads(src_jf.read_text(encoding="utf-8"))["request_sha256"]
        dst = shared_ts_dir / name
        if dst.exists():
            try:
                dst_doc = json.loads(dst.read_text(encoding="utf-8"))
            except Exception as exc:
                raise ProtocolError(
                    "corrupted_destination_typesafe_receipt", f"Unreadable dest {dst}: {exc}"
                ) from exc
            if (
                str(dst_doc.get("status") or "") in BLOCKING_TYPESAFE_STATUSES
                and dst_doc.get("request_sha256") == src_rsha
            ):
                continue
        shutil.copy2(src_jf, dst)
        copied += 1

    for name, src_jf in settled_by_dest_name.items():
        if name in blocking_by_dest_name:
            continue
        dst = shared_ts_dir / name
        if dst.exists():
            continue
        shutil.copy2(src_jf, dst)
        copied += 1

    for rsha in sorted(expected_hold_shas):
        for prefix in ("state", "decision"):
            alias_p = shared_ts_dir / f"{prefix}-{rsha[:24]}.json"
            require(alias_p.is_file(), f"missing_hold_alias:{alias_p}")
            adoc = json.loads(alias_p.read_text(encoding="utf-8"))
            require(
                str(adoc.get("status") or "") in BLOCKING_TYPESAFE_STATUSES
                and adoc.get("request_sha256") == rsha,
                f"mismatched_hold_alias:{alias_p}",
            )

    return copied


def assert_no_ledger_unknown_hold(
    ledger_path: Path, payload_sha256: str, *, explicit_hold_shas: set[str] | None = None
) -> None:
    """Block replay of any request with an explicit pack hold or an unresolved (never-settled) ledger hold."""
    if explicit_hold_shas and payload_sha256 in explicit_hold_shas:
        raise ProtocolError(
            "prior_ledger_unknown_hold_not_replayed",
            f"Blocked replay of explicit upstream hold sha={payload_sha256}",
        )
    require(ledger_path.is_file(), f"missing_shared_cost_ledger:{ledger_path}")
    doc = json.loads(ledger_path.read_text(encoding="utf-8"))
    reservations = doc.get("reservations") or {}
    has_settled = False
    unknown_ids: list[str] = []
    for res_id, entry in reservations.items():
        if not isinstance(entry, dict) or entry.get("payload_sha256") != payload_sha256:
            continue
        if entry.get("status") == "settled":
            has_settled = True
        else:
            unknown_ids.append(str(res_id))
    if unknown_ids and not has_settled:
        raise ProtocolError(
            "prior_ledger_unknown_hold_not_replayed",
            f"Blocked replay of unresolved reservation(s) {unknown_ids} sha={payload_sha256}",
        )


def compute_validated_normalized_entropy(
    raw_probs: Any, id_to_act: dict[str, str], k_cands: int
) -> tuple[bool, float | None, float]:
    """Validate discrete posterior and compute exact (measured, h_raw, h_norm) in [0, 1].

    Rejects empty/non-dict posteriors, unknown candidate IDs, NaN/Inf/negative values,
    and incomplete probability mass (|sum(p) - 1.0| > POSTERIOR_MASS_TOLERANCE).
    """
    if k_cands < 2 or not isinstance(raw_probs, dict) or not raw_probs:
        return False, None, 1.0

    t_probs: dict[str, float] = {}
    total_p = 0.0
    for oid, pv in raw_probs.items():
        if oid not in id_to_act:
            return False, None, 1.0
        try:
            fv = float(pv)
        except (TypeError, ValueError):
            return False, None, 1.0
        if (not math.isfinite(fv)) or fv < 0.0:
            return False, None, 1.0
        total_p += fv
        if fv > 0.0:
            act = id_to_act[oid]
            t_probs[act] = t_probs.get(act, 0.0) + fv

    if (not t_probs) or abs(total_p - 1.0) > POSTERIOR_MASS_TOLERANCE:
        return False, None, 1.0

    norm_p = {a: v / total_p for a, v in t_probs.items() if v > 0.0}
    h_raw = -sum(p * math.log(p) for p in norm_p.values())
    h_norm = min(1.0, max(0.0, h_raw / math.log(k_cands)))
    return True, h_raw, h_norm


def canonical_calls_signature(msg: dict[str, Any]) -> str:
    """Canonicalize tool_calls ignoring random tool_call_id to preserve N0 prefix parity."""
    calls = _calls(msg)
    if not calls:
        return "STOP"
    norm: list[dict[str, Any]] = []
    for tc in calls:
        fn = tc.get("function") or {}
        name = str(fn.get("name") or "")
        raw_args = fn.get("arguments", "{}")
        try:
            parsed = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            arg_repr = canonical_json(parsed)
        except Exception:
            arg_repr = str(raw_args)
        norm.append({"name": name, "arguments": arg_repr})
    return digest(norm)


def extract_turn_clean_call_signatures(
    messages: list[dict[str, Any]], error_fn: Callable[[str], bool] = default_tool_error_str
) -> set[str]:
    """Return canonical signatures of tool_call batches that executed without error in the current user turn."""
    last_user_idx = -1
    for idx, msg in enumerate(messages):
        if msg.get("role") == "user":
            last_user_idx = idx
    if last_user_idx < 0:
        return set()

    pending_batches: list[tuple[str, set[str], list[bool]]] = []
    for msg in messages[last_user_idx + 1 :]:
        role = msg.get("role")
        if role == "assistant":
            calls = _calls(msg)
            if calls:
                sig = canonical_calls_signature(msg)
                cids = {str(tc.get("id")) for tc in calls if tc.get("id")}
                pending_batches.append((sig, cids, []))
        elif role == "tool" and pending_batches:
            cid = str(msg.get("tool_call_id") or "")
            is_err = bool(error_fn(str(msg.get("content") or "")))
            matched = False
            for _sig, cids, errs in reversed(pending_batches):
                if cid and cid in cids:
                    errs.append(is_err)
                    matched = True
                    break
            if not matched:
                pending_batches[-1][2].append(is_err)

    clean_sigs: set[str] = set()
    for sig, _cids, errs in pending_batches:
        if errs and not any(errs):
            clean_sigs.add(sig)
    return clean_sigs


def public_observation_digest(messages: list[dict[str, Any]]) -> str:
    """Compute digest of latest public user/tool observation content (zero private state usage)."""
    for msg in reversed(messages):
        if msg.get("role") in ("tool", "user"):
            return digest(str(msg.get("content") or ""))
    return "empty"


def build_base_schema_projector() -> SchemaGroundingProjector:
    """Construct benchmark-agnostic open-schema projector with zero menu enumeration."""
    return SchemaGroundingProjector(enforce_grounding=True)


class EntropyGatedStateTypeSafe(ProjectedStateTypeSafe):
    """Unprojected BASE Judge client computing exact IEEE-754 normalized entropy H_norm = H_t / ln(K_t)."""

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        require(
            self.config == AffordanceConfig(),
            "entropy_gated_typesafe_requires_unprojected_base_config",
        )

    def decide_state(self, request: dict[str, Any], case_id: str, ordinal_tag: str | int) -> dict[str, Any]:
        captured: dict[str, Any] = {}
        orig_invoke = self.client.invoke_with_recovery

        def _spy_invoke(wire_payload: dict[str, Any], identity: str) -> dict[str, Any]:
            resp = orig_invoke(wire_payload, identity)
            captured["wire"] = wire_payload
            captured["resp"] = resp
            return resp

        self.client.invoke_with_recovery = _spy_invoke  # type: ignore[method-assign]
        try:
            out = super().decide_state(request, case_id, ordinal_tag)
        finally:
            self.client.invoke_with_recovery = orig_invoke  # type: ignore[method-assign]

        out["posterior_measured"] = False
        out["h_raw_exact"] = None
        out["h_norm"] = 1.0
        out["k_candidates"] = int(out.get("candidate_count") or 0)

        if out.get("kind") == "jev_decided" and "resp" in captured:
            wire = captured["wire"]
            crit = (((wire.get("questions") or {}).get("decision") or {}).get("criteria")) or {}
            k_cands = len(crit)
            out["k_candidates"] = k_cands
            if k_cands >= 2:
                parsed = GoalWindowBridge._decision_result(captured["resp"], wire)
                ordinal_int = ordinal_tag if isinstance(ordinal_tag, int) else 9000
                st = public_state(request, case_id, ordinal_int, source_format_policy="preserve-v1")
                candidates, _ = self.build_candidates_for_state(st)
                id_to_act = {
                    c["id"]: ("RESPOND" if c["kind"] == "message" else c["tool_name"])
                    for c in candidates
                    if c["id"] in crit
                }
                raw_probs = ((parsed.get("decision_distribution") or {}).get("probabilities")) or {}
                measured, h_raw, h_norm = compute_validated_normalized_entropy(raw_probs, id_to_act, k_cands)
                out["posterior_measured"] = measured
                out["h_raw_exact"] = h_raw
                out["h_norm"] = h_norm
        return out


class EntropyGatedGuidanceCore(HDSpecTreeV21Core):
    """Unified Decoupled-Monitoring + Normalized-Entropy-Gated Guidance Core (EG-ADV & EG-MT)."""

    def __init__(
        self,
        *,
        tau: float = FROZEN_GLOBAL_TAU,
        monitor_stride_k: int = 1,
        use_microtree: bool = True,
        max_monitor_checks: int = 64,
        max_adv_attempts: int = 24,
        microtree_arbitrator: Callable[..., tuple[int, dict[str, Any]]] | None = None,
        **kwargs: Any,
    ):
        kwargs.setdefault("config", AffordanceConfig())
        kwargs.setdefault("projector", build_base_schema_projector())
        kwargs.setdefault("max_local_calls", 192)
        kwargs.setdefault("max_stop_checks", None)
        kwargs.setdefault("max_q3_checks", None)
        kwargs.setdefault("allow_repeat_stall_trigger", True)
        kwargs.setdefault("enforce_single_q3_per_turn", False)
        kwargs.setdefault("dedup_clean_tools_on_stop", True)

        require(
            kwargs.get("config") == AffordanceConfig(),
            "entropy_gated_core_requires_unprojected_base_config",
        )
        require(
            isinstance(kwargs.get("projector"), SchemaGroundingProjector),
            "entropy_gated_core_requires_schema_grounding_projector",
        )
        require(isinstance(monitor_stride_k, int) and monitor_stride_k >= 1, "invalid_monitor_stride_k")
        require(0.0 < float(tau) < 1.0, "invalid_entropy_tau")
        if use_microtree:
            require(microtree_arbitrator is not None, "eg_mt_requires_microtree_arbitrator")

        super().__init__(**kwargs)
        self.tau = float(tau)
        self.monitor_stride_k = int(monitor_stride_k)
        self.use_microtree = bool(use_microtree)
        self.max_monitor_checks = int(max_monitor_checks)
        self.max_adv_attempts = int(max_adv_attempts)
        self.microtree_arbitrator = microtree_arbitrator

        self.prev_public_obs_digest: str | None = None
        self.monitoring_checks_executed = 0
        self.adv_attempts_used = 0

        self.disagreements_monitored = 0
        self.q2a_disagreements_monitored = 0
        self.q3_disagreements_monitored = 0

        self.entropy_gated_suppressed = 0
        self.suppressed_high_entropy = 0
        self.suppressed_unmeasured_posterior = 0
        self.suppressed_adv_budget_exhausted = 0
        self.q2a_entropy_suppressed = 0
        self.q3_entropy_suppressed = 0

        self.entropy_gate_passed = 0
        self.q2a_entropy_passed = 0
        self.q3_entropy_passed = 0

        self.monitored_h_norm_sum = 0.0
        self.monitored_h_norm_count = 0
        self.disagreement_h_norm_sum = 0.0
        self.disagreement_h_norm_count = 0

        self.q3_microtrees_spawned = 0
        self.q3_same_call_kept = 0
        self.q3_degenerate_stop_rejected = 0
        self.q3_b0_kept_by_b1_error_or_fab = 0
        self.q3_b1_won_by_b0_error_or_fab = 0
        self.q3_both_error_kept_b0 = 0
        self.q3_public_win_resolved = 0
        self.q3_both_ok_b1_selected = 0

        self.q2a_adv_confirmed_stop = 0
        self.q2a_microtrees_spawned = 0
        self.q2a_b0_kept_by_b1_error_or_fab = 0
        self.q2a_b1_selected = 0

        self.sandbox_rollouts_count = 0
        self.sandbox_submitted_calls = 0
        self.sandbox_executed_steps = 0

    def _update_signals(self, request: dict[str, Any], cur_state_digest: str) -> None:
        """Update turn/error/stall signals strictly from PUBLIC message history."""
        msgs = request["messages"]
        user_cnt = sum(1 for m in msgs if m.get("role") == "user")
        new_msgs = msgs[self.prev_msg_len :]
        self.prev_msg_len = len(msgs)
        cur_pub_obs = public_observation_digest(msgs)
        # Never carry unmonitored prereq injections across steps in T-017
        self.pending_prereq_target = None

        if user_cnt > self.last_user_count:
            self.turn_index += 1
            self.last_user_count = user_cnt
            self.step_in_turn = 0
            self.last_step_had_tool_error = False
            self.repeat_stall_detected = False
            self.stop_checked_in_turn = False
            self.q3_intervened_in_turn = False
        else:
            tool_msgs = [m for m in new_msgs if m.get("role") == "tool"]
            self.last_step_had_tool_error = (
                any(self.error_fn(m.get("content", "")) for m in tool_msgs) if tool_msgs else False
            )
            self.repeat_stall_detected = False
            if self.allow_repeat_stall_trigger:
                last_user_idx = -1
                for idx, m in enumerate(msgs):
                    if m.get("role") == "user":
                        last_user_idx = idx
                turn_assistants = [
                    m for m in msgs[last_user_idx + 1 :] if m.get("role") == "assistant" and m.get("tool_calls")
                ]
                if len(turn_assistants) >= 2:
                    if (
                        canonical_calls_signature(turn_assistants[-1])
                        == canonical_calls_signature(turn_assistants[-2])
                        and self.prev_public_obs_digest == cur_pub_obs
                    ):
                        self.repeat_stall_detected = True

        self.prev_public_obs_digest = cur_pub_obs
        self.prev_state_digest = cur_state_digest

    def _should_check_boundary(self, is_stop: bool, ordinal: int) -> bool:
        """Stage I Monitoring Schedule: dense (k=1) or windowed (k=3) + critical stop/error/stall."""
        if self.is_n0:
            return False
        if self.monitoring_checks_executed >= self.max_monitor_checks:
            return False
        if is_stop:
            if self.max_stop_checks is not None and self.stop_checks_used >= self.max_stop_checks:
                return False
            return not self.stop_checked_in_turn
        if (self.step_in_turn % self.monitor_stride_k == 0) or self.last_step_had_tool_error or self.repeat_stall_detected:
            return True
        return False

    def _handle_boundary_decision(
        self,
        *,
        request: dict[str, Any],
        source_hash: str,
        resp_0: dict[str, Any],
        ordinal: int,
        clock_before: int | None,
        on_n0_prefix: bool,
    ) -> dict[str, Any]:
        a_4b = first_action_name(resp_0)
        is_stop = a_4b == "RESPOND"
        if is_stop:
            self.stop_checked_in_turn = True
            self.stop_checks_used += 1
        else:
            self.q3_checks_used += 1

        self.triggers_evaluated += 1
        self.monitoring_checks_executed += 1
        assert self.jev is not None
        decision = self.jev.decide_state(deepcopy(request), self.task_id, ordinal)
        c_jev = decision["jev_action"]
        measured = bool(decision.get("posterior_measured") is True)
        h_norm = float(decision.get("h_norm", 1.0))
        if measured:
            self.monitored_h_norm_sum += h_norm
            self.monitored_h_norm_count += 1

        if a_4b == c_jev:
            self.quadrant_1_consensus += 1
            return self._keep_prefix(resp_0, on_n0_prefix)

        if a_4b != "RESPOND" and c_jev == "RESPOND":
            self.quadrant_2b_asym_passthrough += 1
            return self._keep_prefix(resp_0, on_n0_prefix)

        # Disagreement detected (Q2-A or Q3)
        self.disagreements_monitored += 1
        if measured:
            self.disagreement_h_norm_sum += h_norm
            self.disagreement_h_norm_count += 1
        if is_stop:
            self.quadrant_2a_stop_conflicts += 1
            self.q2a_disagreements_monitored += 1
        else:
            self.quadrant_3_tool_conflicts += 1
            self.q3_disagreements_monitored += 1

        # Stage II Normalized-Entropy Gate with explicit attribution
        if (not measured) or (h_norm >= self.tau):
            self.entropy_gated_suppressed += 1
            if not measured:
                self.suppressed_unmeasured_posterior += 1
                sup_reason = "unmeasured_posterior"
            else:
                self.suppressed_high_entropy += 1
                sup_reason = "high_entropy"
            if is_stop:
                self.q2a_entropy_suppressed += 1
            else:
                self.q3_entropy_suppressed += 1
            self.record(
                "eg_entropy_gate_suppressed",
                {
                    "ordinal": ordinal,
                    "step_in_turn": self.step_in_turn,
                    "mode": "q2a" if is_stop else "q3",
                    "reason": sup_reason,
                    "a_4b": a_4b,
                    "c_jev": c_jev,
                    "posterior_measured": measured,
                    "h_norm": round(h_norm, 6),
                    "tau": self.tau,
                    "on_n0_prefix": on_n0_prefix,
                },
            )
            return self._keep_prefix(resp_0, on_n0_prefix)

        if self.adv_attempts_used >= self.max_adv_attempts:
            self.suppressed_adv_budget_exhausted += 1
            self.record(
                "eg_adv_budget_exhausted",
                {
                    "ordinal": ordinal,
                    "step_in_turn": self.step_in_turn,
                    "mode": "q2a" if is_stop else "q3",
                    "h_norm": round(h_norm, 6),
                    "max_adv_attempts": self.max_adv_attempts,
                },
            )
            return self._keep_prefix(resp_0, on_n0_prefix)

        self.entropy_gate_passed += 1
        self.adv_attempts_used += 1
        if is_stop:
            self.q2a_entropy_passed += 1
        else:
            self.q3_entropy_passed += 1

        # Q3 Disagreement Intervention
        if not is_stop:
            resp_adv = self._execute_adv(request, source_hash, c_jev, is_stop_conflict=False)
            a_adv = first_action_name(resp_adv)
            if a_adv == c_jev:
                self.post_advisory_consensus += 1
            else:
                self.q3_informed_refusals += 1

            if canonical_calls_signature(resp_adv["message"]) == canonical_calls_signature(resp_0["message"]):
                self.q3_same_call_kept += 1
                if on_n0_prefix:
                    self.q3_refusal_prefix_kept += 1
                return self._keep_prefix(resp_0, on_n0_prefix)

            if a_adv == "RESPOND":
                self.q3_degenerate_stop_rejected += 1
                return self._keep_prefix(resp_0, on_n0_prefix)

            if not self.use_microtree:
                f_0 = verify_response_public_feasibility(self.projector, request, resp_0, self.task_id, ordinal)
                f_adv = verify_response_public_feasibility(self.projector, request, resp_adv, self.task_id, ordinal)
                if f_0.feasible and (not f_adv.feasible):
                    self.feasibility_vetoes += 1
                    return self._keep_prefix(resp_0, on_n0_prefix)
                self.interventions_fired += 1
                self._diverge(ordinal, clock_before, on_n0_prefix)
                return resp_adv

            assert self.microtree_arbitrator is not None
            winner, tree_audit = self.microtree_arbitrator(
                mode="q3",
                request=request,
                source_hash=source_hash,
                resp_0=resp_0,
                resp_1=resp_adv,
                decision_root=decision,
                ordinal=ordinal,
                q2a_stage=None,
            )
            self.record(
                "eg_q3_microtree_resolved",
                {
                    "ordinal": ordinal,
                    "arm": self.arm,
                    "on_n0_prefix": on_n0_prefix,
                    "a_4b": a_4b,
                    "c_jev": c_jev,
                    "a_adv": a_adv,
                    "h_norm": round(h_norm, 6),
                    "tree_audit": tree_audit,
                },
            )
            if winner == 1:
                self.microtree_branch1_wins += 1
                self.interventions_fired += 1
                self._diverge(ordinal, clock_before, on_n0_prefix)
                return resp_adv
            self.microtree_branch0_wins += 1
            return self._keep_prefix(resp_0, on_n0_prefix)

        # Q2-A Stop Disagreement Intervention
        turn_clean_sigs = (
            extract_turn_clean_call_signatures(request["messages"], error_fn=self.error_fn)
            if self.dedup_clean_tools_on_stop
            else set()
        )
        resp_adv = self._execute_adv(request, source_hash, c_jev, is_stop_conflict=True)
        a_adv = first_action_name(resp_adv)
        f_adv_stop = verify_response_public_feasibility(self.projector, request, resp_adv, self.task_id, ordinal)

        if not self.use_microtree:
            if a_adv == "RESPOND":
                self.q2a_adv_confirmed_stop += 1
                return self._keep_prefix(resp_0, on_n0_prefix)
            if not f_adv_stop.feasible:
                self.feasibility_vetoes += 1
                return self._keep_prefix(resp_0, on_n0_prefix)
            if canonical_calls_signature(resp_adv["message"]) in turn_clean_sigs:
                self.stop_dedup_skipped += 1
                return self._keep_prefix(resp_0, on_n0_prefix)
            self.post_advisory_consensus += 1
            self.interventions_fired += 1
            self._diverge(ordinal, clock_before, on_n0_prefix)
            return resp_adv

        if (
            a_adv != "RESPOND"
            and f_adv_stop.feasible
            and canonical_calls_signature(resp_adv["message"]) not in turn_clean_sigs
        ):
            self.post_advisory_consensus += 1
            cand_1 = resp_adv
            q2a_stage = "q2a_adv"
        else:
            if a_adv != "RESPOND" and not f_adv_stop.feasible:
                self.feasibility_vetoes += 1
            tool_defs = [t["function"] for t in request.get("tools", []) if t["function"]["name"] == c_jev]
            if not tool_defs:
                return self._keep_prefix(resp_0, on_n0_prefix)
            if is_empty_object_parameters(tool_defs[0].get("parameters")):
                zero_sig = digest([{"name": c_jev, "arguments": "{}"}])
                if zero_sig in turn_clean_sigs:
                    self.stop_dedup_skipped += 1
                    return self._keep_prefix(resp_0, on_n0_prefix)
            cand_1 = self._generate_delegated_branch1(request, source_hash, c_jev)
            if first_action_name(cand_1) == "RESPOND":
                self.deleg_confirmed_stop += 1
                return self._keep_prefix(resp_0, on_n0_prefix)
            if canonical_calls_signature(cand_1["message"]) in turn_clean_sigs:
                self.stop_dedup_skipped += 1
                return self._keep_prefix(resp_0, on_n0_prefix)
            q2a_stage = "q2a_deleg"

        d_act = first_action_name(cand_1)
        assert self.microtree_arbitrator is not None
        winner, tree_audit = self.microtree_arbitrator(
            mode="q2a",
            request=request,
            source_hash=source_hash,
            resp_0=resp_0,
            resp_1=cand_1,
            decision_root=decision,
            ordinal=ordinal,
            q2a_stage=q2a_stage,
        )
        self.record(
            "eg_q2a_microtree_resolved",
            {
                "ordinal": ordinal,
                "arm": self.arm,
                "on_n0_prefix": on_n0_prefix,
                "a_4b": a_4b,
                "c_jev": c_jev,
                "d_act": d_act,
                "q2a_stage": q2a_stage,
                "h_norm": round(h_norm, 6),
                "tree_audit": tree_audit,
            },
        )
        if winner == 1:
            self.microtree_branch1_wins += 1
            self.interventions_fired += 1
            # Do NOT set pending_prereq_target: next step is independently monitored & entropy-gated
            self._diverge(ordinal, clock_before, on_n0_prefix)
            return cand_1
        self.microtree_branch0_wins += 1
        return self._keep_prefix(resp_0, on_n0_prefix)

    def summary_stats(self) -> dict[str, Any]:
        base = super().summary_stats()
        cov = self.monitoring_checks_executed / max(1, self.outer_ordinal)
        base.update(
            {
                "frozen_tau": self.tau,
                "monitor_stride_k": self.monitor_stride_k,
                "use_microtree": self.use_microtree,
                "monitoring_checks_executed": self.monitoring_checks_executed,
                "monitoring_step_coverage": round(cov, 6),
                "disagreements_monitored": self.disagreements_monitored,
                "q2a_disagreements_monitored": self.q2a_disagreements_monitored,
                "q3_disagreements_monitored": self.q3_disagreements_monitored,
                "entropy_gated_suppressed": self.entropy_gated_suppressed,
                "suppressed_high_entropy": self.suppressed_high_entropy,
                "suppressed_unmeasured_posterior": self.suppressed_unmeasured_posterior,
                "suppressed_adv_budget_exhausted": self.suppressed_adv_budget_exhausted,
                "q2a_entropy_suppressed": self.q2a_entropy_suppressed,
                "q3_entropy_suppressed": self.q3_entropy_suppressed,
                "entropy_gate_passed": self.entropy_gate_passed,
                "q2a_entropy_passed": self.q2a_entropy_passed,
                "q3_entropy_passed": self.q3_entropy_passed,
                "monitored_h_norm_sum": round(self.monitored_h_norm_sum, 6),
                "monitored_h_norm_count": self.monitored_h_norm_count,
                "monitored_h_norm_mean": (
                    round(self.monitored_h_norm_sum / self.monitored_h_norm_count, 6)
                    if self.monitored_h_norm_count > 0
                    else None
                ),
                "disagreement_h_norm_sum": round(self.disagreement_h_norm_sum, 6),
                "disagreement_h_norm_count": self.disagreement_h_norm_count,
                "disagreement_h_norm_mean": (
                    round(self.disagreement_h_norm_sum / self.disagreement_h_norm_count, 6)
                    if self.disagreement_h_norm_count > 0
                    else None
                ),
                "q3_microtrees_spawned": self.q3_microtrees_spawned,
                "q3_same_call_kept": self.q3_same_call_kept,
                "q3_degenerate_stop_rejected": self.q3_degenerate_stop_rejected,
                "q3_b0_kept_by_b1_error_or_fab": self.q3_b0_kept_by_b1_error_or_fab,
                "q3_b1_won_by_b0_error_or_fab": self.q3_b1_won_by_b0_error_or_fab,
                "q3_both_error_kept_b0": self.q3_both_error_kept_b0,
                "q3_public_win_resolved": self.q3_public_win_resolved,
                "q3_both_ok_b1_selected": self.q3_both_ok_b1_selected,
                "q2a_adv_confirmed_stop": self.q2a_adv_confirmed_stop,
                "q2a_microtrees_spawned": self.q2a_microtrees_spawned,
                "q2a_b0_kept_by_b1_error_or_fab": self.q2a_b0_kept_by_b1_error_or_fab,
                "q2a_b1_selected": self.q2a_b1_selected,
                "sandbox_rollouts_count": self.sandbox_rollouts_count,
                "sandbox_submitted_calls": self.sandbox_submitted_calls,
                "sandbox_executed_steps": self.sandbox_executed_steps,
            }
        )
        return base


def arbitrate_public_1step_microtree(
    *,
    mode: str,
    request: dict[str, Any],
    resp_0: dict[str, Any],
    resp_1: dict[str, Any],
    q2a_stage: str | None,
    probe_branch_fn: Callable[[dict[str, Any]], dict[str, Any]],
    core: EntropyGatedGuidanceCore,
    projector: TurnAffordanceProjector,
    ordinal: int,
) -> tuple[int, dict[str, Any]]:
    """Benchmark-agnostic 1-step public-error & grounding microtree arbitrator.

    probe_branch_fn(assistant_resp) executes 1 candidate step in an isolated environment clone/reset
    and returns strictly public fields: {"had_error": bool, "won": bool, "executed_steps": int}.
    Zero private simulator state is ever inspected here.
    Precedence rule: clean grounding + error-free execution (ok_i) is a hard prerequisite before
    any public completion signal (clean_won_i = ok_i and won_i) can claim victory.
    """
    tools = request.get("tools") or []
    msgs = request.get("messages") or []
    core.microtrees_spawned += 1
    core.microtrees_resolved_d1 += 1

    if mode == "q2a":
        core.q2a_microtrees_spawned += 1
        calls_1 = _calls(resp_1["message"])
        f_1 = verify_response_public_feasibility(projector, request, resp_1, core.task_id, ordinal)
        g_1, g1_reasons = check_public_argument_grounding(
            resp_1["message"], tools, msgs, forced_mode=(q2a_stage == "q2a_deleg")
        )
        if (not calls_1) or (not f_1.feasible) or (g_1 < 0.0):
            core.q2a_b0_kept_by_b1_error_or_fab += 1
            return 0, {
                "mode": "q2a",
                "q2a_stage": q2a_stage,
                "winner": 0,
                "reason": "q2a_b1_schema_or_grounding_infeasible",
                "reasons": list(f_1.reasons) + list(g1_reasons),
            }
        pub_1 = probe_branch_fn(resp_1)
        core.sandbox_rollouts_count += 1
        core.sandbox_submitted_calls += len(calls_1)
        core.sandbox_executed_steps += int(pub_1.get("executed_steps", len(calls_1)))
        if pub_1.get("had_error"):
            core.q2a_b0_kept_by_b1_error_or_fab += 1
            return 0, {"mode": "q2a", "q2a_stage": q2a_stage, "winner": 0, "reason": "q2a_b1_public_error"}
        core.q2a_b1_selected += 1
        return 1, {
            "mode": "q2a",
            "q2a_stage": q2a_stage,
            "winner": 1,
            "reason": "q2a_b1_public_won" if pub_1.get("won") else "q2a_b1_clean_accepted",
        }

    # mode == "q3": Independent sibling probes from identical root state
    core.q3_microtrees_spawned += 1
    calls_0 = _calls(resp_0["message"])
    calls_1 = _calls(resp_1["message"])
    f_0 = verify_response_public_feasibility(projector, request, resp_0, core.task_id, ordinal)
    f_1 = verify_response_public_feasibility(projector, request, resp_1, core.task_id, ordinal)
    g0, g0_reasons = check_public_argument_grounding(resp_0["message"], tools, msgs, forced_mode=True)
    g1, g1_reasons = check_public_argument_grounding(resp_1["message"], tools, msgs, forced_mode=True)
    fab_0 = (not calls_0) or (not f_0.feasible) or (g0 < 0.0)
    fab_1 = (not calls_1) or (not f_1.feasible) or (g1 < 0.0)

    pub_0 = probe_branch_fn(resp_0)
    pub_1 = probe_branch_fn(resp_1)
    core.sandbox_rollouts_count += 2
    core.sandbox_submitted_calls += len(calls_0) + len(calls_1)
    core.sandbox_executed_steps += int(pub_0.get("executed_steps", len(calls_0))) + int(
        pub_1.get("executed_steps", len(calls_1))
    )

    ok_0 = (not fab_0) and (not bool(pub_0.get("had_error")))
    ok_1 = (not fab_1) and (not bool(pub_1.get("had_error")))
    won_0 = bool(pub_0.get("won"))
    won_1 = bool(pub_1.get("won"))
    clean_won_0 = ok_0 and won_0
    clean_won_1 = ok_1 and won_1
    audit = {
        "mode": "q3",
        "ok_0": ok_0,
        "ok_1": ok_1,
        "fab_0": fab_0,
        "fab_1": fab_1,
        "had_error_0": bool(pub_0.get("had_error")),
        "had_error_1": bool(pub_1.get("had_error")),
        "won_0": won_0,
        "won_1": won_1,
        "clean_won_0": clean_won_0,
        "clean_won_1": clean_won_1,
        "g0_reasons": g0_reasons,
        "g1_reasons": g1_reasons,
    }

    if clean_won_1 and not clean_won_0:
        core.q3_public_win_resolved += 1
        return 1, {**audit, "winner": 1, "reason": "q3_b1_clean_public_won"}
    if clean_won_0:
        core.q3_public_win_resolved += 1
        return 0, {**audit, "winner": 0, "reason": "q3_b0_clean_public_won"}
    if ok_0 and not ok_1:
        core.q3_b0_kept_by_b1_error_or_fab += 1
        return 0, {**audit, "winner": 0, "reason": "q3_b1_error_or_fab_keep_b0"}
    if ok_1 and not ok_0:
        core.q3_b1_won_by_b0_error_or_fab += 1
        return 1, {**audit, "winner": 1, "reason": "q3_b0_error_or_fab_take_b1"}
    if not ok_0 and not ok_1:
        core.q3_both_error_kept_b0 += 1
        return 0, {**audit, "winner": 0, "reason": "q3_both_error_keep_b0"}

    core.q3_both_ok_b1_selected += 1
    return 1, {**audit, "winner": 1, "reason": "q3_both_ok_low_entropy_accept_b1"}
