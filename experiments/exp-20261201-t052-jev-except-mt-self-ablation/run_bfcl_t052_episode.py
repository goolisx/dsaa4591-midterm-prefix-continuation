#!/usr/bin/env python3
"""T-052 BFCL episode runner (`JevExam1-SelfMT-NoE3`) supporting both single-slot CLI and persistent `--worker-loop`.

Strictly enforces S1.5 `approved_design_spec.md` (`4444449f...`) §1.2 (SP-2) & §2.1–§2.5:
- Subclasses frozen `M04V23SplitJudgeNoE3Controller` via `M04V23JevExam1SelfMTNoE3Controller`:
  - Stage-1 `Blind Exam I`: commercial `jev-1.14.0` (`T052JevGatewayClient` + `t043_jev_calibrated_profile.json`).
  - Stage-3 `Anonymized MT-Judge`: frozen executor `VLLMMethod1ADecisionClient(tier)` + frozen per-tier `T_mt_judge`
    (`0` Jev HTTP calls inside `MT-Judge`!).
- Supports `--worker-loop` persistent warm subprocess execution: verifies frozen SHA-256 digests, Tier-H prescale
  receipt, `BFCL_UPSTREAM`, `/v1/models`, and loads BFCL tables ONCE at worker startup, redirecting fd 1 -> fd 2
  so sandbox `print()` statements can never corrupt the dedicated JSON-RPC `proto_out` pipe, while preserving 100%
  process-level isolation for `HybridClockTape` monkey-patches.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import http.client
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from typing import Any, Mapping, Sequence
import zlib

EXP_DIR = Path(__file__).resolve().parent
WORKTREE_ROOT = EXP_DIR.parents[1]
T036_DIR = WORKTREE_ROOT / "experiments" / "exp-20261125-t036-m04-online-harness"
T040_DIR = WORKTREE_ROOT / "experiments" / "exp-20261127-t040-m04-jev-confirm"
T043_DIR = WORKTREE_ROOT / "experiments" / "exp-20261128-t043-thinking-anchor-and-progressive-m04"
T050_DIR = WORKTREE_ROOT / "experiments" / "exp-20261130-t050-protocol-and-mt-ablation"
for _p in (
    str(WORKTREE_ROOT / "scripts" / "orchestrator"),
    str(WORKTREE_ROOT / "src"),
    str(EXP_DIR),
    str(T050_DIR),
    str(T043_DIR),
    str(T040_DIR),
    str(T036_DIR),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    import check_gates  # type: ignore  # noqa: E402
except ImportError:
    check_gates = None  # type: ignore
import run_bfcl_episode as t036_bfcl  # type: ignore  # noqa: E402
from m04_core import SandboxProbeOutcome  # type: ignore  # noqa: E402
from m04_core_accel import JudgeFatalAbort  # type: ignore  # noqa: E402
from m04_v2_3_jev_exam1_self_mt_controller import M04V23JevExam1SelfMTNoE3Controller  # noqa: E402
def parse_replica_groups_arg(vllm_urls_arg: str) -> list[list[str]]:
    groups: list[list[str]] = []
    for raw_grp in str(vllm_urls_arg).split(","):
        lanes = [u.strip().rstrip("/") for u in raw_grp.split("|") if u.strip()]
        if lanes:
            groups.append(lanes)
    if not groups:
        raise ValueError(f"Empty vllm_urls_arg={vllm_urls_arg!r}")
    return groups
from t052_frozen_guard import (  # noqa: E402
    FROZEN_ASSET_SHA256,
    FROZEN_JEV_FAMILY,
    FROZEN_M_MAX,
    T043_JEV_CALIBRATION_PATH,
    T052_ARM,
    T052_ARMS,
    T052_TIERS,
    build_ledger_slot_id,
    get_executor_spec,
    is_terminal_model_contract_error as _is_model_contract_error,
    load_tgate_bfcl_manifest,
    load_verified_self_judge_profile,
    load_verified_t043_jev_profile,
    load_verified_tdev_bfcl_66,
    parse_bfcl_task_key,
    validate_arm,
    verify_frozen_assets,
)
from t052_jev_gateway import T052JevGatewayClient  # noqa: E402
from vllm_method1a_client import VLLMMethod1ADecisionClient  # type: ignore  # noqa: E402
from vllm_t043_client import T043VLLMClient  # type: ignore  # noqa: E402

EXP_ID = "exp-20261201-t052-jev-except-mt-self-ablation"
BRANCH_NAME = "exp/20261201-t052-jev-except-mt-self-ablation"
TGATE_MANIFEST_REL = "experiments/exp-20261126-t037-m04-tgate-confirm/t037_tgate_manifest.json"
TGATE_MANIFEST_SHA256 = FROZEN_ASSET_SHA256["t037_tgate_manifest"][1]
PRESCALE_OPT_REL = f"experiments/{EXP_ID}/opt_state_t052_prescale_bfcl600.json"
PRESCALE_REC_REL = "project_meta/state/reviews/exp-20261201-t052-prescale-bfcl600.review.json"


def verify_tgate_prescale_release_inprocess() -> None:
    """Verify Tier-H prescale release receipt & efficiency saturation in-process for --allow-tgate."""
    if check_gates is None:
        return
    head_commit = subprocess.check_output(
        ["git", "-C", str(WORKTREE_ROOT), "rev-parse", "HEAD"], text=True, timeout=15
    ).strip()
    opt_abs = WORKTREE_ROOT / PRESCALE_OPT_REL
    if not opt_abs.is_file():
        raise RuntimeError(f"TGATE_EPISODE_PRESCALE_BLOCKED: missing {opt_abs}")
    failures: list[str] = []
    failures.extend(
        check_gates.check_optimization_saturation(
            opt_abs,
            12.0,
            expected_exp_id=EXP_ID,
            expected_total_tasks=600,
            expected_manifest_sha256=TGATE_MANIFEST_SHA256,
            require_efficiency_profile=True,
        )
    )
    failures.extend(
        check_gates.verify_review_receipt(
            WORKTREE_ROOT,
            PRESCALE_REC_REL,
            expected_exp_id=EXP_ID,
            expected_branch=BRANCH_NAME,
            expected_commit=head_commit,
            expected_manifest_sha256=TGATE_MANIFEST_SHA256,
            required_bound_files=[TGATE_MANIFEST_REL, PRESCALE_OPT_REL],
            required_risk_tier="H",
            require_rigor_for_prescale=True,
        )
    )
    if failures:
        raise RuntimeError("TGATE_EPISODE_PRESCALE_BLOCKED:\n" + "\n".join(failures))


def verify_pinned_vllm_model(
    vllm: T043VLLMClient,
    expected_model_name: str,
    expected_max_model_len: int,
) -> int:
    host, port, prefix = vllm._endpoint()
    data: dict[str, Any] = {}
    for attempt in range(8):
        conn = http.client.HTTPConnection(host, port, timeout=15.0)
        try:
            conn.request("GET", f"{prefix}/models")
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", errors="replace")
            if resp.status != 200:
                raise RuntimeError(f"vLLM /models HTTP {resp.status} ({host}:{port}): {raw[:300]}")
            data = json.loads(raw)
            break
        except RuntimeError:
            raise
        except Exception:
            if attempt == 7:
                raise
            time.sleep(min(4.0, 0.4 * (2 ** attempt)))
        finally:
            try:
                conn.close()
            except Exception:
                pass
    entries = [m for m in (data.get("data") or []) if isinstance(m, Mapping)]
    ids = [str(m.get("id") or "") for m in entries]
    matched = [m for m in entries if str(m.get("id") or "") == expected_model_name]
    if not matched:
        raise RuntimeError(
            f"VLLM_MODEL_IDENTITY_MISMATCH at {host}:{port}: expected {expected_model_name!r}, got {ids!r}"
        )
    srv_mml = matched[0].get("max_model_len")
    if not isinstance(srv_mml, int) or isinstance(srv_mml, bool) or srv_mml != expected_max_model_len:
        raise RuntimeError(
            f"VLLM_SERVER_MAX_MODEL_LEN_MISMATCH at {host}:{port}: expected {expected_max_model_len}, got {srv_mml!r}"
        )
    return int(srv_mml)


def compute_bfcl_turn_has_prior_tool_success(messages: Sequence[Mapping[str, Any]]) -> bool:
    last_user_idx = -1
    for idx, m in enumerate(messages):
        if str(m.get("role") or "").lower() == "user":
            last_user_idx = idx
    if last_user_idx < 0:
        return False
    for m in messages[last_user_idx + 1 :]:
        if str(m.get("role") or "").lower() == "tool":
            if not t036_bfcl.has_tool_error_str(str(m.get("content") or "")):
                return True
    return False


class WireCapturingT043VLLMClient(T043VLLMClient):
    """Subclasses frozen `T043VLLMClient` to record exact transmitted HTTP POST bytes when `capture_wire=True`."""

    def _get_conn(self, host: str, port: int) -> tuple[http.client.HTTPConnection, bool]:
        conn, was_reused = super()._get_conn(host, port)
        if not getattr(conn, "_t052_wire_tap", False):
            orig_req = conn.request

            def _tapped_request(method: str, url: str, body: Any = None, headers: Mapping[str, str] | None = None, **kw: Any) -> Any:
                if method == "POST" and isinstance(body, (bytes, bytearray)):
                    self._tls.last_post_bytes = bytes(body)
                return orig_req(method, url, body=body, headers=headers or {}, **kw)

            conn.request = _tapped_request  # type: ignore[method-assign]
            setattr(conn, "_t052_wire_tap", True)
        return conn, was_reused

    def generate(self, **kwargs: Any) -> dict[str, Any]:
        self._tls.last_post_bytes = None
        out = super().generate(**kwargs)
        if kwargs.get("capture_wire") and isinstance(out.get("_request_wire"), dict):
            raw_b: bytes | None = getattr(self._tls, "last_post_bytes", None)
            if raw_b is not None:
                out["_request_wire"]["http_payload_bytes"] = len(raw_b)
                out["_request_wire"]["http_payload_sha256"] = hashlib.sha256(raw_b).hexdigest()
                out["_request_wire"]["http_payload_utf8"] = raw_b.decode("utf-8")
        return out


def derive_slot_replica_idx(slot_id: str, n_replicas: int, override_idx: int | None = None) -> int:
    n_rep = max(1, int(n_replicas))
    expected = zlib.crc32(str(slot_id).encode("utf-8")) % n_rep
    if override_idx is not None and (int(override_idx) % n_rep) != expected:
        raise ValueError(
            f"REPLICA_PIN_ORTHOGONALITY_VIOLATION for {slot_id!r}: override={override_idx} "
            f"(mod {n_rep} = {int(override_idx) % n_rep}) != required crc32 pin {expected}"
        )
    return expected


class WarmBFCLRuntime:
    """Per-worker warm cache of verified BFCL tables and HTTP Keep-Alive clients (deep-copied per slot)."""

    def __init__(self) -> None:
        t036_bfcl.b.old.verify_upstream(t036_bfcl.BFCL_UPSTREAM)
        bfcl_pkg_root = str(t036_bfcl.b.old.root_path(t036_bfcl.BFCL_UPSTREAM))
        if bfcl_pkg_root not in sys.path:
            sys.path.insert(0, bfcl_pkg_root)
        self._load_entries, self._load_truth, self.serializable = t036_bfcl.b.prior.load_official_utils()
        self._entries_by_cat: dict[str, dict[str, dict[str, Any]]] = {}
        self._truths_by_cat: dict[str, dict[str, dict[str, Any]]] = {}
        self._verified_endpoints: dict[tuple[str, int, str, int], int] = {}

    def get_entry_and_truth(self, category: str, task_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
        if category not in self._entries_by_cat:
            self._entries_by_cat[category] = {str(e["id"]): e for e in self._load_entries(category)}
            self._truths_by_cat[category] = {str(e["id"]): e for e in self._load_truth(category)}
        return deepcopy(self._entries_by_cat[category][task_id]), deepcopy(self._truths_by_cat[category][task_id])

    def verify_endpoint_cached(
        self,
        vllm: T043VLLMClient,
        served_model_name: str,
        expected_max_len: int,
    ) -> int:
        host, port, _ = vllm._endpoint()
        key = (host, int(port), served_model_name, int(expected_max_len))
        if key not in self._verified_endpoints:
            self._verified_endpoints[key] = verify_pinned_vllm_model(vllm, served_model_name, expected_max_len)
        return self._verified_endpoints[key]


def run_bfcl_t052_slot(
    *,
    slot_id: str,
    executor_slug: str,
    arm: str,
    vllm: T043VLLMClient,
    self_judge_client: VLLMMethod1ADecisionClient,
    self_calibration_profile: Mapping[str, Any],
    self_calibration_sha256: str,
    jev_client: T052JevGatewayClient,
    jev_calibration_profile: Mapping[str, Any],
    jev_calibration_sha256: str,
    allowed_slots: set[str],
    forbidden_task_keys: set[tuple[str, str]] | None = None,
    m_max: int = FROZEN_M_MAX,
    capture_wire: bool = False,
    warm_runtime: WarmBFCLRuntime | None = None,
    check_health: bool = True,
) -> dict[str, Any]:
    exec_spec = get_executor_spec(executor_slug)
    validate_arm(arm)
    if slot_id not in allowed_slots:
        raise RuntimeError(f"SLOT_NOT_AUTHORIZED: bfcl slot_id={slot_id!r}")
    t_key = parse_bfcl_task_key(slot_id)
    if forbidden_task_keys is not None and t_key in forbidden_task_keys:
        raise RuntimeError(f"TGATE_TASK_LEAKAGE_DETECTED: bfcl task_key={t_key!r} is in opposite split")

    served_model_name = str(exec_spec["served_model_name"])
    expected_max_len = int(exec_spec["max_model_len"])
    if vllm.model != served_model_name or vllm.max_model_len != expected_max_len:
        raise RuntimeError(
            f"VLLM_CLIENT_SPEC_MISMATCH: model={vllm.model!r} max_len={vllm.max_model_len} "
            f"expected {served_model_name!r}/{expected_max_len}"
        )
    if self_judge_client.served_model_name != served_model_name or self_judge_client.model_slug != executor_slug:
        raise RuntimeError("SELF_JUDGE_CLIENT_SPEC_MISMATCH")
    if jev_client is None or jev_calibration_profile is None:
        raise ValueError(f"{arm} requires non-None jev_client and jev_calibration_profile")

    rt = warm_runtime or WarmBFCLRuntime()
    observed_server_max_model_len = rt.verify_endpoint_cached(vllm, served_model_name, expected_max_len)
    if check_health:
        jev_client.health()

    category, seed, task_id = t036_bfcl._parse_slot_id(slot_id)
    ledger_slot_id = build_ledger_slot_id(executor_slug, arm, slot_id)
    base_jev = jev_client.slot_stats(ledger_slot_id)
    start_ledger_line = int(base_jev.get("ledger_line_cursor") or 0)
    start_uhold_line = int(base_jev.get("uhold_line_cursor") or 0)
    has_pre_hold = int(base_jev.get("lifetime_unknown_holds") or base_jev.get("unknown_holds") or 0) > 0
    has_pre_jerr = int(base_jev.get("lifetime_judge_errors") or base_jev.get("judge_errors") or 0) > 0
    if has_pre_hold or has_pre_jerr:
        freeze_status = "unknown_hold" if has_pre_hold else "judge_error"
        freeze_err = (
            "PRE_DISPATCH_WAL_UNKNOWN_HOLD_FROZEN"
            if has_pre_hold
            else "PRE_DISPATCH_WAL_JUDGE_ERROR_FROZEN"
        )
        hold_stats = dict(base_jev)
        hold_stats.update(
            {
                "ok_calls": 0,
                "unknown_holds": 0,
                "judge_errors": 0,
                "long_context_calls": 0,
                "retry_429_529": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "cost_usd_str": "0.00000000",
                "cost_usd": 0.0,
                "attempt_start_ledger_line": start_ledger_line,
                "attempt_end_ledger_line": start_ledger_line,
            }
        )
        return {
            "env": "bfcl",
            "slot_id": slot_id,
            "ledger_slot_id": ledger_slot_id,
            "category": category,
            "task_id": task_id,
            "seed": seed,
            "executor_slug": executor_slug,
            "served_model_name": served_model_name,
            "max_model_len": expected_max_len,
            "observed_server_max_model_len": observed_server_max_model_len,
            "arm": arm,
            "enable_thinking": False,
            "action_judge_slug": jev_client.model_slug,
            "action_judge_family": jev_client.model_family,
            "action_calibration_sha256": jev_calibration_sha256,
            "mt_judge_slug": self_judge_client.model_slug,
            "mt_judge_family": self_judge_client.model_family,
            "mt_calibration_sha256": self_calibration_sha256,
            "external_api_cost_usd": 0.0,
            "external_api_cost_usd_str": "0.00000000",
            "jev_accounting": hold_stats,
            "pinned_vllm_endpoint": f"{vllm._endpoint()[0]}:{vllm._endpoint()[1]}",
            "pinned_action_judge_endpoint": f"{jev_client.host}:{jev_client.port}",
            "pinned_mt_judge_endpoint": f"{self_judge_client.host}:{self_judge_client.port}",
            "status": freeze_status,
            "scored": False,
            "task_success": False,
            "official_valid": None,
            "error": freeze_err,
            "steps": 0,
            "interventions": 0,
            "vllm_calls_total": 0,
            "judge_calls_total": 0,
            "action_judge_calls_total": 0,
            "action_judge_jev_http_calls_total": 0,
            "mt_judge_calls_total": 0,
            "mt_judge_jev_http_calls_total": 0,
            "judge_http_calls_total": 0,
            "sandbox_probes_total": 0,
            "v23_skipped_non_allowed_elites": 0,
            "tokens": {
                "vllm_prompt_tokens": 0,
                "vllm_completion_tokens": 0,
                "vllm_reasoning_tokens": 0,
                "jev_input_tokens": 0,
                "jev_output_tokens": 0,
            },
            "timing": {
                "wall_sec": 0.0,
                "vllm_exec_sec": 0.0,
                "vllm_sum_req_sec": 0.0,
                "local_judge_req_sec": 0.0,
                "jev_judge_req_sec": 0.0,
                "judge_unmasked_sec": 0.0,
                "sandbox_sec": 0.0,
            },
            "step_traces": [],
        }

    controller = M04V23JevExam1SelfMTNoE3Controller(
        arm=arm,
        executor_slug=executor_slug,
        action_judge_client=jev_client,
        action_calibration_profile=jev_calibration_profile,
        mt_judge_client=self_judge_client,
        mt_calibration_profile=self_calibration_profile,
        m_max=m_max,
        capture_wire=capture_wire,
        slot_id=slot_id,
        ledger_slot_id=ledger_slot_id,
        parallel_microtree_regen=True,
    )

    entry, truth = rt.get_entry_and_truth(category, task_id)
    serializable = rt.serializable

    tmp_dir = Path(tempfile.mkdtemp(prefix="t052_bfcl_"))
    t_start = time.perf_counter()
    step_traces: list[dict[str, Any]] = []
    outer_calls = 0
    vllm_sum_req_sec = 0.0
    vllm_wall_sec = 0.0
    vllm_prompt_tokens = 0
    vllm_completion_tokens = 0
    vllm_calls_total = 0
    vllm_lock = threading.Lock()
    local_judge_req_sec = 0.0
    jev_judge_req_sec = 0.0
    judge_unmasked_sec = 0.0
    sandbox_sec = 0.0

    class _NoopJournal:
        def __call__(self, *_a: Any, **_kw: Any) -> None:
            return

    clock_tape = t036_bfcl.HybridClockTape(None)
    scope_holder: dict[str, Any] = {"scope": None, "handler": None}

    def _accum_step_timing(tr: Mapping[str, Any]) -> None:
        nonlocal vllm_wall_sec, local_judge_req_sec, jev_judge_req_sec, judge_unmasked_sec
        a0_w = float(tr.get("draft_a0_wall_sec") or 0.0)
        rg_w = float(tr.get("regen_wall_sec") or 0.0)
        vllm_wall_sec += a0_w + rg_w
        http_jcs = [
            jc for jc in (tr.get("judge_calls") or []) if int(jc.get("batched_call_index") or 0) == 0
        ]
        for jc in http_jcs:
            lat_s = float(jc.get("latency_ms") or 0.0) / 1000.0
            if jc.get("model_family") == FROZEN_JEV_FAMILY:
                jev_judge_req_sec += lat_s
            else:
                local_judge_req_sec += lat_s
        if "entry_parallel_wall_sec" in tr and http_jcs:
            entry_unmasked = max(0.0, float(tr["entry_parallel_wall_sec"]) - a0_w)
            post_entry_sec = sum(float(jc.get("latency_ms") or 0.0) for jc in http_jcs[1:]) / 1000.0
            judge_unmasked_sec += entry_unmasked + post_entry_sec
        else:
            judge_unmasked_sec += sum(float(jc.get("latency_ms") or 0.0) for jc in http_jcs) / 1000.0

    class _T052BFCLProcessor:
        def generate(self, agent_req: dict[str, Any]) -> dict[str, Any]:
            nonlocal outer_calls, vllm_sum_req_sec, sandbox_sec
            nonlocal vllm_prompt_tokens, vllm_completion_tokens, vllm_calls_total
            step_idx = outer_calls
            outer_calls += 1
            msgs = agent_req["messages"]
            tools = agent_req.get("tools") or []
            sys_inst = "\n\n".join(
                str(m.get("content") or "") for m in msgs if str(m.get("role") or "").lower() == "system"
            )
            allowed_names, action_descs = t036_bfcl._extract_tool_names_and_descs(tools)
            allowed_set = set(allowed_names)
            prior_tool_ok = compute_bfcl_turn_has_prior_tool_success(msgs)

            def _exec_gen(
                req_msgs: list[dict[str, Any]],
                tag: str,
                *,
                gen_idx: int = 0,
                tool_choice_override: str | Mapping[str, Any] | None = None,
            ) -> dict[str, Any]:
                nonlocal vllm_sum_req_sec, vllm_prompt_tokens, vllm_completion_tokens, vllm_calls_total
                _ = tag
                step_seed = seed * 1009 + step_idx * 31 + gen_idx * 7
                t0 = time.perf_counter()
                out: dict[str, Any] | None = None
                try:
                    out = vllm.generate(
                        messages=req_msgs,
                        tools=tools,
                        seed=step_seed,
                        capture_wire=capture_wire,
                        tool_choice_override=tool_choice_override,
                    )
                    if capture_wire and isinstance(out, dict) and isinstance(out.get("_request_wire"), dict):
                        out["_request_wire"]["full_messages"] = deepcopy(req_msgs)
                        out["_request_wire"]["full_tools"] = deepcopy(list(tools))
                        out["_request_wire"]["full_messages_tools_sha256"] = hashlib.sha256(
                            json.dumps(
                                {
                                    "model": served_model_name,
                                    "max_model_len": expected_max_len,
                                    "seed": step_seed,
                                    "tool_choice": "auto" if tool_choice_override is None else tool_choice_override,
                                    "messages": req_msgs,
                                    "tools": list(tools),
                                },
                                sort_keys=False,
                                ensure_ascii=False,
                            ).encode("utf-8")
                        ).hexdigest()
                    return out
                finally:
                    dt = time.perf_counter() - t0
                    u = (out or {}).get("usage") or {}
                    with vllm_lock:
                        vllm_sum_req_sec += dt
                        vllm_calls_total += 1
                        vllm_prompt_tokens += int(u.get("prompt_tokens") or 0)
                        vllm_completion_tokens += int(u.get("completion_tokens") or 0)

            def _probe(act: dict[str, Any]) -> SandboxProbeOutcome:
                nonlocal sandbox_sec
                t0 = time.perf_counter()
                res = t036_bfcl._probe_bfcl_action_cloned(
                    action=act,
                    live_scope=scope_holder["scope"],
                    entry=entry,
                    model_name_underline=scope_holder["handler"].model_name_underline_replaced,
                    allowed_tools=allowed_set,
                    clock_tape=clock_tape,
                )
                sandbox_sec += time.perf_counter() - t0
                return res

            t_ctrl0 = time.perf_counter()
            try:
                step_out = controller.run_step(
                    env="bfcl",
                    step_idx=step_idx,
                    system_instructions=sys_inst,
                    tools=tools,
                    messages=msgs,
                    allowed_actions=allowed_names,
                    action_descriptions=action_descs,
                    admissible_commands=None,
                    executor_generate_fn=_exec_gen,
                    sandbox_probe_fn=_probe,
                    sandbox_probe_batch_fn=None,
                    turn_has_prior_tool_success=prior_tool_ok,
                )
            except JudgeFatalAbort as jfa:
                tr = jfa.trace
                tr["arm"] = arm
                tr["step_wall_sec"] = round(time.perf_counter() - t_ctrl0, 4)
                _accum_step_timing(tr)
                step_traces.append(tr)
                raise
            except Exception as step_exc:
                ptr = getattr(step_exc, "_partial_step_trace", None)
                if isinstance(ptr, dict):
                    ptr["arm"] = arm
                    ptr["step_wall_sec"] = round(time.perf_counter() - t_ctrl0, 4)
                    _accum_step_timing(ptr)
                    step_traces.append(ptr)
                raise

            tr = step_out["trace"]
            tr["arm"] = arm
            _accum_step_timing(tr)
            tr["step_wall_sec"] = round(time.perf_counter() - t_ctrl0, 4)
            step_traces.append(tr)
            return step_out["chosen_response"]

    plan_stub = {
        "protocol": "t052-m04v23-jev-exam1-self-mt-ablation-v1",
        "category": category,
        "ids": [task_id],
        "condition_id": f"{executor_slug}__{arm}",
        "execution_policy": "official-turns-durable-v1",
        "sampling": {**t036_bfcl.b.old.SAMPLING, "seed": seed},
        "limits": {**deepcopy(t036_bfcl.b.LIMITS), "max_outer_requests": None},
    }

    error_info = None
    slot_status = "error"
    scored = False
    task_success = False
    official_valid = None
    try:
        proc = _T052BFCLProcessor()
        journal = _NoopJournal()
        handler, scorer = t036_bfcl.b.stepwise.make_handler(
            t036_bfcl.BFCL_UPSTREAM, tmp_dir / "scratch", proc, journal, plan_stub
        )
        scope_holder["handler"] = handler
        with clock_tape.installed():
            scope, scorer = t036_bfcl.install_isolated_scope(
                handler, scorer, entry, tmp_dir, journal, serializable
            )
            scope_holder["scope"] = scope
            result, _metadata = handler.inference(
                deepcopy(entry), include_input_log=False, exclude_state_log=True
            )
        score = scorer(
            handler,
            entry["id"],
            result,
            truth["ground_truth"],
            deepcopy(entry),
            handler.model_name_underline_replaced,
            category,
        )
        official_valid = bool(score.get("valid"))
        task_success = official_valid
        scored = True
        slot_status = "ok"
    except JudgeFatalAbort as jfa:
        slot_status = jfa.status
        error_info = f"{jfa.status}@{jfa.stage}: {jfa.error}"
        scored = False
        task_success = False
    except Exception as exc:
        slot_status = "model_contract_error" if _is_model_contract_error(exc) else "error"
        error_info = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-800:]}"
        scored = False
        task_success = False
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    wall_sec = round(time.perf_counter() - t_start, 3)

    all_jcs = [jc for t in step_traces for jc in (t.get("judge_calls") or [])]
    action_jcs = [jc for jc in all_jcs if jc.get("level") == "action"]
    mt_jcs = [jc for jc in all_jcs if jc.get("level") == "mt_judge"]
    action_jev_http_calls = sum(
        int(jc.get("http_calls") or 1) for jc in action_jcs if jc.get("model_family") == FROZEN_JEV_FAMILY
    )
    mt_jev_http_calls = sum(
        int(jc.get("http_calls") or 1) for jc in mt_jcs if jc.get("model_family") == FROZEN_JEV_FAMILY
    )
    judge_http_calls_total = sum(int(jc.get("http_calls") or 1) for jc in all_jcs)

    jev_stats = dict(
        jev_client.slot_stats(
            ledger_slot_id,
            since_line=start_ledger_line,
            since_uhold_line=start_uhold_line,
        )
    )
    jev_stats["attempt_start_ledger_line"] = start_ledger_line
    jev_stats["attempt_end_ledger_line"] = int(jev_stats.get("ledger_line_cursor") or start_ledger_line)
    if int(jev_stats.get("lifetime_unknown_holds") or 0) > 0:
        slot_status = "unknown_hold"
        scored = False
        task_success = False
        if not error_info:
            error_info = "unknown_hold_detected_in_jev_ledger"
    elif int(jev_stats.get("lifetime_judge_errors") or jev_stats.get("judge_errors") or 0) > 0:
        slot_status = "judge_error"
        scored = False
        task_success = False
        if not error_info:
            error_info = "judge_error_detected_in_jev_ledger"

    return {
        "env": "bfcl",
        "slot_id": slot_id,
        "ledger_slot_id": ledger_slot_id,
        "category": category,
        "task_id": task_id,
        "seed": seed,
        "executor_slug": executor_slug,
        "served_model_name": served_model_name,
        "max_model_len": expected_max_len,
        "observed_server_max_model_len": observed_server_max_model_len,
        "arm": arm,
        "enable_thinking": False,
        "action_judge_slug": jev_client.model_slug,
        "action_judge_family": jev_client.model_family,
        "action_calibration_sha256": jev_calibration_sha256,
        "mt_judge_slug": self_judge_client.model_slug,
        "mt_judge_family": self_judge_client.model_family,
        "mt_calibration_sha256": self_calibration_sha256,
        "external_api_cost_usd": float(jev_stats["cost_usd"]),
        "external_api_cost_usd_str": str(jev_stats["cost_usd_str"]),
        "jev_accounting": jev_stats,
        "pinned_vllm_endpoint": f"{vllm._endpoint()[0]}:{vllm._endpoint()[1]}",
        "pinned_action_judge_endpoint": f"{jev_client.host}:{jev_client.port}",
        "pinned_mt_judge_endpoint": f"{self_judge_client.host}:{self_judge_client.port}",
        "status": slot_status,
        "scored": scored,
        "task_success": task_success,
        "official_valid": official_valid,
        "error": error_info,
        "steps": outer_calls,
        "interventions": sum(1 for t in step_traces if t.get("intervened")),
        "vllm_calls_total": vllm_calls_total,
        "judge_calls_total": len(all_jcs),
        "action_judge_calls_total": len(action_jcs),
        "action_judge_jev_http_calls_total": action_jev_http_calls,
        "mt_judge_calls_total": mt_jcs and len(mt_jcs) or 0,
        "mt_judge_jev_http_calls_total": mt_jev_http_calls,
        "judge_http_calls_total": judge_http_calls_total,
        "sandbox_probes_total": sum(len(t.get("sandbox_probes") or []) for t in step_traces),
        "v23_skipped_non_allowed_elites": sum(
            len(t.get("skipped_non_allowed_elites") or []) for t in step_traces
        ),
        "tokens": {
            "vllm_prompt_tokens": vllm_prompt_tokens,
            "vllm_completion_tokens": vllm_completion_tokens,
            "vllm_reasoning_tokens": 0,
            "jev_input_tokens": int(jev_stats["input_tokens"]),
            "jev_output_tokens": int(jev_stats["output_tokens"]),
        },
        "timing": {
            "wall_sec": wall_sec,
            "vllm_exec_sec": round(vllm_wall_sec, 3),
            "vllm_sum_req_sec": round(vllm_sum_req_sec, 3),
            "local_judge_req_sec": round(local_judge_req_sec, 3),
            "jev_judge_req_sec": round(jev_judge_req_sec, 3),
            "judge_unmasked_sec": round(judge_unmasked_sec, 3),
            "sandbox_sec": round(sandbox_sec, 3),
        },
        "step_traces": step_traces,
    }


def _run_worker_loop(
    *,
    executor_slug: str,
    served_name: str,
    expected_max_len: int,
    replica_groups: list[list[str]],
    lane_idx: int,
    judge_url: str,
    self_prof: Mapping[str, Any],
    self_sha: str,
    jev_prof: Mapping[str, Any],
    jev_sha: str,
    allowed: set[str],
    forbidden_tasks: set[tuple[str, str]],
    m_max: int,
) -> int:
    # Duplicate stdout fd strictly for JSON-RPC protocol frames and redirect fd 1 -> fd 2
    # so any print() inside BFCL sandbox tools cannot pollute protocol stdout.
    proto_fd = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    proto_out = os.fdopen(proto_fd, "w", encoding="utf-8", buffering=1)

    warm_rt = WarmBFCLRuntime()
    jev_cl = T052JevGatewayClient(judge_url)
    jev_cl.health()
    clients_by_replica: dict[tuple[int, int], tuple[T043VLLMClient, VLLMMethod1ADecisionClient]] = {}

    def _get_replica_clients(rep_idx: int, req_lane_idx: int) -> tuple[T043VLLMClient, VLLMMethod1ADecisionClient]:
        r_idx = int(rep_idx) % len(replica_groups)
        grp = replica_groups[r_idx]
        l_idx = int(req_lane_idx) % len(grp)
        key = (r_idx, l_idx)
        if key not in clients_by_replica:
            chosen_url = grp[l_idx]
            v_cl = WireCapturingT043VLLMClient(
                [chosen_url],
                pinned_endpoint_idx=0,
                model=served_name,
                max_model_len=expected_max_len,
            )
            sj_cl = VLLMMethod1ADecisionClient(
                [chosen_url],
                pinned_endpoint_idx=0,
                executor_slug=executor_slug,
                served_model_name=served_name,
            )
            clients_by_replica[key] = (v_cl, sj_cl)
        return clients_by_replica[key]

    proto_out.write(json.dumps({"event": "ready", "pid": os.getpid()}) + "\n")
    proto_out.flush()

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        cmd = json.loads(line)
        if cmd.get("op") == "shutdown":
            proto_out.write(json.dumps({"event": "bye"}) + "\n")
            proto_out.flush()
            break
        slot_id = str(cmd["slot_id"])
        arm = str(cmd["arm"])
        raw_pin = cmd.get("pinned_gpu_idx")
        eff_lane = int(cmd.get("lane_idx", lane_idx))
        rep_idx = derive_slot_replica_idx(slot_id, len(replica_groups), None if raw_pin is None else int(raw_pin))
        out_json = Path(str(cmd["out_json"]))
        cap_wire = bool(cmd.get("capture_wire"))
        v_cl, sj_cl = _get_replica_clients(rep_idx, eff_lane)
        res = run_bfcl_t052_slot(
            slot_id=slot_id,
            executor_slug=executor_slug,
            arm=arm,
            vllm=v_cl,
            self_judge_client=sj_cl,
            self_calibration_profile=self_prof,
            self_calibration_sha256=self_sha,
            jev_client=jev_cl,
            jev_calibration_profile=jev_prof,
            jev_calibration_sha256=jev_sha,
            allowed_slots=allowed,
            forbidden_task_keys=forbidden_tasks,
            m_max=m_max,
            capture_wire=cap_wire,
            warm_runtime=warm_rt,
            check_health=False,
        )
        out_json.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = out_json.with_suffix(".json.tmp")
        tmp_p.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_p, out_json)
        proto_out.write(
            json.dumps(
                {
                    "event": "done",
                    "slot_id": slot_id,
                    "status": res.get("status"),
                    "out_json": str(out_json),
                }
            )
            + "\n"
        )
        proto_out.flush()
    proto_out.close()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Run T-052 BFCL slot(s) under JevExam1-SelfMT-NoE3")
    ap.add_argument("--slot-id", default="")
    ap.add_argument("--worker-loop", action="store_true")
    ap.add_argument("--lane-idx", type=int, default=0)
    ap.add_argument("--executor-slug", required=True, choices=T052_TIERS)
    ap.add_argument("--arm", default=T052_ARM, choices=T052_ARMS)
    ap.add_argument("--vllm-urls", required=True)
    ap.add_argument("--pinned-gpu-idx", type=int, default=None)
    ap.add_argument("--judge-url", required=True)
    ap.add_argument("--jev-calibration-json", type=Path, default=T043_JEV_CALIBRATION_PATH)
    ap.add_argument("--m-max", type=int, default=FROZEN_M_MAX)
    ap.add_argument("--capture-wire", action="store_true")
    ap.add_argument("--allow-tgate", action="store_true")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    verify_frozen_assets()
    if int(args.m_max) != FROZEN_M_MAX:
        raise RuntimeError(f"FROZEN_M_MAX_VIOLATION: expected {FROZEN_M_MAX}, got {args.m_max}")
    exec_spec = get_executor_spec(args.executor_slug)
    served_name = str(exec_spec["served_model_name"])
    expected_max_len = int(exec_spec["max_model_len"])

    tdev_slots = set(load_verified_tdev_bfcl_66())
    tdev_tasks = {parse_bfcl_task_key(s) for s in tdev_slots}
    _, tg_list = load_tgate_bfcl_manifest()
    tgate_slots = {str(s["slot_id"]) for s in tg_list}
    tgate_tasks = {parse_bfcl_task_key(s) for s in tgate_slots}

    if args.allow_tgate:
        verify_tgate_prescale_release_inprocess()
        allowed = tgate_slots
        forbidden_tasks = tdev_tasks
    else:
        allowed = tdev_slots
        forbidden_tasks = tgate_tasks

    if not args.judge_url.strip():
        raise ValueError("--judge-url is required for JevExam1-SelfMT-NoE3")

    replica_groups = parse_replica_groups_arg(args.vllm_urls)
    self_prof, self_sha = load_verified_self_judge_profile(args.executor_slug)
    jev_prof, jev_sha = load_verified_t043_jev_profile(args.jev_calibration_json)

    if args.worker_loop:
        return _run_worker_loop(
            executor_slug=args.executor_slug,
            served_name=served_name,
            expected_max_len=expected_max_len,
            replica_groups=replica_groups,
            lane_idx=args.lane_idx,
            judge_url=args.judge_url.strip(),
            self_prof=self_prof,
            self_sha=self_sha,
            jev_prof=jev_prof,
            jev_sha=jev_sha,
            allowed=allowed,
            forbidden_tasks=forbidden_tasks,
            m_max=args.m_max,
        )

    if not args.slot_id or args.out_json is None:
        raise ValueError("--slot-id and --out-json are required unless --worker-loop is set")

    if args.out_json.is_file():
        try:
            prev_rec = json.loads(args.out_json.read_text(encoding="utf-8"))
        except Exception:
            prev_rec = None
        if isinstance(prev_rec, Mapping):
            prev_st = str(prev_rec.get("status") or "")
            prev_err = str(prev_rec.get("error") or "")
            if prev_st in ("unknown_hold", "judge_error") or "judge_error@" in prev_err:
                print(
                    f"[T052-EPISODE] Preserving frozen terminal {prev_st!r} at {args.out_json} (zero replay).",
                    file=sys.stderr,
                )
                return 0 if prev_st == "unknown_hold" else 1

    eff_gpu_idx = derive_slot_replica_idx(args.slot_id, len(replica_groups), args.pinned_gpu_idx)
    grp = replica_groups[eff_gpu_idx]
    chosen_url = grp[int(args.lane_idx) % len(grp)]
    vllm = WireCapturingT043VLLMClient(
        [chosen_url],
        pinned_endpoint_idx=0,
        model=served_name,
        max_model_len=expected_max_len,
    )
    self_judge = VLLMMethod1ADecisionClient(
        [chosen_url],
        pinned_endpoint_idx=0,
        executor_slug=args.executor_slug,
        served_model_name=served_name,
    )
    jev_cl = T052JevGatewayClient(args.judge_url.strip())

    res = run_bfcl_t052_slot(
        slot_id=args.slot_id,
        executor_slug=args.executor_slug,
        arm=args.arm,
        vllm=vllm,
        self_judge_client=self_judge,
        self_calibration_profile=self_prof,
        self_calibration_sha256=self_sha,
        jev_client=jev_cl,
        jev_calibration_profile=jev_prof,
        jev_calibration_sha256=jev_sha,
        allowed_slots=allowed,
        forbidden_task_keys=forbidden_tasks,
        m_max=args.m_max,
        capture_wire=args.capture_wire,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = args.out_json.with_suffix(".json.tmp")
    tmp_p.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_p, args.out_json)
    return 0 if res.get("status") in ("ok", "model_contract_error", "unknown_hold") else 1


if __name__ == "__main__":
    raise SystemExit(main())
