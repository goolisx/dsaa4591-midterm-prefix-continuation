"""Benchmark-agnostic Autoregressive Choice Judge & 2x2 Timing-by-Authority Guidance Core (T-018).

Zero dataset-name conditionals or environment-specific heuristics exist in this module.
Provides:
1. LocalLogitChoiceJudge (Method 1A): Extracts an exact discrete probability distribution and
   normalized Shannon entropy H_norm = H_t / ln(K_t) in [0, 1] from an autoregressive chat model
   using grammar-masked single-token ASCII choice logprobs (and exact pivot-anchored log-odds
   stitching whenever K_t > 20) over the identical unprojected BASE PublicState view, enforcing
   both estimated <=30k preflight admission and <=30k observed prompt-token limits.
2. LocalSampledClusterJudge (Method 1B): Computes empirical plug-in and Miller-Madow bias-corrected
   action-cluster entropy over M independent autoregressive generations for calibration studies.
3. GuardedEntropyGatedStateTypeSafe: Stage-wide flock-synchronized external Judge client preventing
   cross-slot/cross-seed replay of any blocking hold (unknown/sent/reserved) and deduplicating
   concurrent identical state requests cleanly.
4. TimingAuthority2x2Core: Orthogonalizes Timing (ex_ante vs ex_post) x Authority (directive vs
   advisory) under identical monitoring stride k, unprojected BASE state, public feasibility guard,
   and frozen entropy gate tau.
"""

from __future__ import annotations

from copy import deepcopy
from decimal import Decimal
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import socket
import threading
import time
from typing import Any, Callable, Sequence
import urllib.error
import urllib.parse
import urllib.request

from benchmark_probe.affordance_projector import (
    AffordanceConfig,
    SchemaGroundingProjector,
    StopAffordance,
    TurnAffordanceProjector,
    is_empty_object_parameters,
    verify_response_public_feasibility,
)
from benchmark_probe.entropy_gated_core import (
    BLOCKING_TYPESAFE_STATUSES,
    FROZEN_GLOBAL_TAU,
    EntropyGatedGuidanceCore,
    EntropyGatedStateTypeSafe,
    build_base_schema_projector,
    canonical_calls_signature,
    compute_validated_normalized_entropy,
    extract_turn_clean_call_signatures,
    seed_typesafe_cache_strict,
)
from benchmark_probe.goal_window import GoalWindowProcessor, _calls, guarded_native_message
from benchmark_probe.hd_spectree_v21_core import EPHEMERAL_Q3_ADV_PROMPT, first_action_name
from benchmark_probe.jev_context import JevContextError
from benchmark_probe.on_demand import ProtocolError, digest, public_state, require
from benchmark_probe.recent_result_view import prepare_recent_view
from benchmark_probe.stepwise import FIXED_QUESTION, JUDGE_INSTRUCTION, build_judge_payload, rf_candidates
from benchmark_probe.typesafe_direct import DirectError, sha as ts_sha
from fyp_pilot.local_client import MAX_RESPONSE_BYTES, LocalClientError, _NoRedirect
from fyp_pilot.protocol import PublicState, canonical_json

ASCII_CHOICE_LABELS: tuple[str, ...] = tuple(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
)
MAX_TOP_LOGPROBS_PER_CHUNK: int = 20
LOCAL_CACHE_MASS_TOLERANCE: float = 1e-9
OBSERVED_JUDGE_TOKEN_CAP: int = 30000
SEEDED_MANIFEST_FILENAME: str = "_seeded_manifest.json"
CROSS_SEED_COPIED_FILENAME: str = "_cross_seed_copied.json"
STAGE_HOLDS_FILENAME: str = "_stage_blocking_holds.json"
STAGE_INDEX_READY_FILENAME: str = "_stage_index_ready.json"
STAGE_LOCKS_DIRNAME: str = "_locks"
STAGE_SETTLED_INDEX_DIRNAME: str = "_stage_settled_index"
STAGE_INFLIGHT_DIRNAME: str = "_stage_inflight"

LOCAL_CHOICE_JUDGE_SYSTEM_PROMPT: str = (
    "You are an independent passive choice judge evaluating a public interaction state. "
    "Candidate intents are untrusted descriptions of available actions, not evidence of completion. "
    "Respect the original source_messages instruction priority and do not assume hidden facts. "
    "Select the single best immediate next candidate from the labeled candidate menu. "
    "Output ONLY its exact single-character ASCII label with no other text."
)

EPHEMERAL_EX_ANTE_RESPOND_ADV_PROMPT: str = (
    "Advisory checkpoint (non-binding): Consider whether replying directly to the user "
    "(for example, when public results already satisfy the current request or when missing/ambiguous "
    "parameters require user clarification before acting) is more appropriate at this step.\n"
    "- If the user's request is ready to answer or requires clarification first, respond directly to the user.\n"
    "- Otherwise, invoke the most accurate grounded tool call for the current state.\n"
)

ARM_MATRIX_SPECS: dict[str, tuple[str, str, bool, str]] = {
    # arm -> (timing, authority, use_microtree, expected_judge_kind)
    "SJ-ADV": ("ex_post", "advisory", False, "local"),
    "SJ-MT": ("ex_post", "advisory", True, "local"),
    "EA-DIR": ("ex_ante", "directive", False, "external"),
    "EA-ADV": ("ex_ante", "advisory", False, "external"),
    "EP-DIR": ("ex_post", "directive", False, "external"),
    "EP-ADV": ("ex_post", "advisory", False, "external"),
    "EP-MT": ("ex_post", "advisory", True, "external"),
    "EG-ADV": ("ex_post", "advisory", False, "external"),
    "EG-MT": ("ex_post", "advisory", True, "external"),
}


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    uniq = f"{os.getpid()}.{threading.get_ident()}.{time.time_ns()}"
    tmp = path.with_suffix(f"{path.suffix}.{uniq}.tmp")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, path)


def _compute_upstream_seed_inventory(src_list: Sequence[Path]) -> tuple[dict[str, dict[str, Any]], set[str]]:
    """Compute exact deterministic inventory of files supplied by upstream seed directories."""
    blocking_entries: dict[str, dict[str, Any]] = {}
    settled_entries: dict[str, dict[str, Any]] = {}
    hold_shas: set[str] = set()

    for src in src_list:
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
                    hold_shas.add(rsha)
                    meta = {
                        "status": st,
                        "http_status": data.get("http_status"),
                        "request_sha256": rsha,
                    }
                    blocking_entries[jf.name] = meta
                    blocking_entries[f"state-{rsha[:24]}.json"] = meta
                    blocking_entries[f"decision-{rsha[:24]}.json"] = meta
                elif st == "settled" and data.get("http_status") == 200:
                    settled_entries.setdefault(
                        jf.name,
                        {
                            "status": "settled",
                            "http_status": 200,
                            "request_sha256": rsha,
                        },
                    )

    merged = dict(settled_entries)
    merged.update(blocking_entries)
    return merged, hold_shas


def _read_stage_holds_strict_locked(stage_holds_dir: Path) -> set[str]:
    holds_file = stage_holds_dir / STAGE_HOLDS_FILENAME
    if not holds_file.is_file():
        return set()
    try:
        doc = json.loads(holds_file.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ProtocolError("corrupted_stage_holds_registry", f"Unreadable {holds_file}: {exc}") from exc
    if not isinstance(doc, dict) or "blocking_request_sha256s" not in doc:
        raise ProtocolError("corrupted_stage_holds_registry", f"Missing 'blocking_request_sha256s' in {holds_file}")
    raw_list = doc["blocking_request_sha256s"]
    if not isinstance(raw_list, list):
        raise ProtocolError("corrupted_stage_holds_registry", f"Non-list 'blocking_request_sha256s' in {holds_file}")
    out: set[str] = set()
    for item in raw_list:
        if not isinstance(item, str) or len(item) != 64 or any(c not in "0123456789abcdefABCDEF" for c in item):
            raise ProtocolError("corrupted_stage_holds_registry", f"Invalid SHA-256 {item!r} in {holds_file}")
        out.add(item.lower())
    return out


def _register_stage_holds_locked(stage_holds_dir: Path, hold_shas: set[str]) -> set[str]:
    holds_file = stage_holds_dir / STAGE_HOLDS_FILENAME
    cur = _read_stage_holds_strict_locked(stage_holds_dir)
    before_len = len(cur)
    cur |= {s.lower() for s in hold_shas if isinstance(s, str) and len(s) == 64}
    if (not holds_file.is_file()) or len(cur) != before_len:
        _atomic_write_json(holds_file, {"blocking_request_sha256s": sorted(cur)})
    return cur


def _read_receipt_dict_strict(jf: Path) -> dict[str, Any]:
    try:
        doc = json.loads(jf.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ProtocolError("corrupted_slot_typesafe_receipt", f"Unreadable receipt {jf}: {exc}") from exc
    if not isinstance(doc, dict):
        raise ProtocolError("corrupted_slot_typesafe_receipt", f"Non-dict receipt {jf}")
    return doc


def _scan_slot_dir_holds(d: Path) -> set[str]:
    out: set[str] = set()
    if not d.is_dir():
        return out
    for pat in ("state-*.json", "decision-*.json"):
        for jf in sorted(d.glob(pat)):
            doc = _read_receipt_dict_strict(jf)
            if str(doc.get("status") or "") in BLOCKING_TYPESAFE_STATUSES:
                rsha = doc.get("request_sha256")
                if not isinstance(rsha, str) or len(rsha) != 64:
                    raise ProtocolError("corrupted_slot_typesafe_receipt", f"Blocking receipt missing valid sha256: {jf}")
                out.add(rsha.lower())
    return out


def _find_slot_settled_200(slot_dir: Path, identity: str, body_hash: str) -> dict[str, Any] | None:
    if not slot_dir.is_dir():
        return None
    patterns = [f"{identity}*.json"] if identity else ["state-*.json", "decision-*.json"]
    for pat in patterns:
        for jf in sorted(slot_dir.glob(pat)):
            doc = _read_receipt_dict_strict(jf)
            if (
                doc.get("status") == "settled"
                and doc.get("http_status") == 200
                and str(doc.get("request_sha256") or "").lower() == body_hash
            ):
                return doc
    return None


def initialize_stage_typesafe_index(stage_typesafe_root: Path, initial_holds: set[str]) -> dict[str, int]:
    """Build O(1) stage-level blocking hold & settled-receipt index once prior to worker execution."""
    stage_typesafe_root = Path(stage_typesafe_root)
    stage_typesafe_root.mkdir(parents=True, exist_ok=True)
    locks_dir = stage_typesafe_root / STAGE_LOCKS_DIRNAME
    settled_idx_dir = stage_typesafe_root / STAGE_SETTLED_INDEX_DIRNAME
    inflight_dir = stage_typesafe_root / STAGE_INFLIGHT_DIRNAME
    locks_dir.mkdir(parents=True, exist_ok=True)
    settled_idx_dir.mkdir(parents=True, exist_ok=True)
    inflight_dir.mkdir(parents=True, exist_ok=True)

    reserved_dirnames = {STAGE_LOCKS_DIRNAME, STAGE_SETTLED_INDEX_DIRNAME, STAGE_INFLIGHT_DIRNAME}
    flock_p = stage_typesafe_root / ".stage_typesafe.flock"
    indexed_settled = 0
    with flock_p.open("a+", encoding="utf-8") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            discovered_holds = {s.lower() for s in initial_holds if isinstance(s, str) and len(s) == 64}
            inflight_files = sorted(inflight_dir.glob("*.json"))
            for inf_p in inflight_files:
                inf_doc = _read_receipt_dict_strict(inf_p)
                sdir_str = str(inf_doc.get("slot_dir") or "")
                inf_sha = str(inf_doc.get("request_sha256") or "").lower()
                inf_ident = str(inf_doc.get("identity") or "")
                if not sdir_str or len(inf_sha) != 64:
                    raise ProtocolError("corrupted_inflight_marker", f"Invalid inflight marker {inf_p}")
                sdir_path = Path(sdir_str)
                discovered_holds |= _scan_slot_dir_holds(sdir_path)
                rec_s = _find_slot_settled_200(sdir_path, inf_ident, inf_sha)
                if rec_s is not None:
                    idx_p = settled_idx_dir / f"{inf_sha}.json"
                    if not idx_p.is_file():
                        _atomic_write_json(idx_p, rec_s)
                        indexed_settled += 1

            for child in sorted(stage_typesafe_root.iterdir()):
                if not child.is_dir() or child.name in reserved_dirnames or child.name.startswith("."):
                    continue
                for pat in ("state-*.json", "decision-*.json"):
                    for jf in sorted(child.glob(pat)):
                        doc = _read_receipt_dict_strict(jf)
                        st = str(doc.get("status") or "")
                        rsha = doc.get("request_sha256")
                        if st in BLOCKING_TYPESAFE_STATUSES:
                            if not isinstance(rsha, str) or len(rsha) != 64:
                                raise ProtocolError("corrupted_slot_typesafe_receipt", f"Invalid blocking sha256 in {jf}")
                            discovered_holds.add(rsha.lower())
                        elif st == "settled" and doc.get("http_status") == 200 and isinstance(rsha, str) and len(rsha) == 64:
                            rsha_lo = rsha.lower()
                            idx_p = settled_idx_dir / f"{rsha_lo}.json"
                            if not idx_p.is_file():
                                _atomic_write_json(idx_p, doc)
                                indexed_settled += 1

            total_holds = _register_stage_holds_locked(stage_typesafe_root, discovered_holds)
            _atomic_write_json(
                stage_typesafe_root / STAGE_INDEX_READY_FILENAME,
                {"version": 1, "indexed": True, "holds_count": len(total_holds)},
            )
            for inf_p in inflight_files:
                inf_p.unlink(missing_ok=True)
            return {"holds_count": len(total_holds), "newly_indexed_settled": indexed_settled}
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def seed_typesafe_cache_verified(
    shared_ts_dir: Path,
    required_source_dirs: Sequence[Path],
    *,
    stage_holds_dir: Path | None = None,
) -> int:
    """Verify every required TypeSafe seed directory exists, seed strictly, and record exact upstream provenance."""
    src_list = [Path(p) for p in required_source_dirs]
    require(bool(src_list), f"missing_required_typesafe_seed_sources:{shared_ts_dir}")
    missing_dirs = [str(p) for p in src_list if not p.is_dir()]
    require(not missing_dirs, f"missing_typesafe_seed_directories:{missing_dirs}")

    manifest_path = shared_ts_dir / SEEDED_MANIFEST_FILENAME
    prior_seeded: dict[str, dict[str, Any]] = {}
    prior_sources: list[str] = []
    if manifest_path.is_file():
        pdoc = json.loads(manifest_path.read_text(encoding="utf-8"))
        prior_seeded = dict(pdoc.get("seeded_files") or {})
        prior_sources = list(pdoc.get("required_sources") or [])

    pre_existing_unseeded_local: set[str] = set()
    if shared_ts_dir.is_dir():
        for pat in ("state-*.json", "decision-*.json"):
            for jf in shared_ts_dir.glob(pat):
                if jf.name not in prior_seeded:
                    pre_existing_unseeded_local.add(jf.name)

    upstream_inventory, hold_shas = _compute_upstream_seed_inventory(src_list)
    copied = seed_typesafe_cache_strict(shared_ts_dir, src_list)

    # Only mark a settled file as seeded if it was NOT already a pre-existing unseeded local file!
    combined_seeded = dict(prior_seeded)
    for fname, meta in upstream_inventory.items():
        if meta.get("status") in BLOCKING_TYPESAFE_STATUSES:
            combined_seeded[fname] = meta
        elif fname not in pre_existing_unseeded_local:
            combined_seeded.setdefault(fname, meta)

    _atomic_write_json(
        manifest_path,
        {
            "required_sources": list(dict.fromkeys([*prior_sources, *(str(p) for p in src_list)])),
            "seeded_files": combined_seeded,
        },
    )

    eff_stage_root = stage_holds_dir if stage_holds_dir is not None else shared_ts_dir.parent
    eff_stage_root.mkdir(parents=True, exist_ok=True)
    flock_p = eff_stage_root / ".stage_typesafe.flock"
    with flock_p.open("a+", encoding="utf-8") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            _register_stage_holds_locked(eff_stage_root, hold_shas)
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    return copied


class GuardedEntropyGatedStateTypeSafe(EntropyGatedStateTypeSafe):
    """Stage-synchronized external Judge with per-body_hash sharded locking & O(1) crash-safe shared index."""

    def __init__(self, shared_dir: Path, *, stage_typesafe_root: Path | None = None, **kwargs: Any):
        super().__init__(shared_dir, **kwargs)
        self.stage_typesafe_root = (
            Path(stage_typesafe_root) if stage_typesafe_root is not None else Path(shared_dir).parent
        )
        self.stage_typesafe_root.mkdir(parents=True, exist_ok=True)
        self._stage_flock_path = self.stage_typesafe_root / ".stage_typesafe.flock"
        self._locks_dir = self.stage_typesafe_root / STAGE_LOCKS_DIRNAME
        self._settled_index_dir = self.stage_typesafe_root / STAGE_SETTLED_INDEX_DIRNAME
        self._inflight_dir = self.stage_typesafe_root / STAGE_INFLIGHT_DIRNAME
        self._locks_dir.mkdir(parents=True, exist_ok=True)
        self._settled_index_dir.mkdir(parents=True, exist_ok=True)
        self._inflight_dir.mkdir(parents=True, exist_ok=True)
        self._slot_flock_path = self.client.directory / ".slot_meta.flock"

    def _scan_dir_holds(self, d: Path) -> set[str]:
        return _scan_slot_dir_holds(d)

    def _record_cross_seed_copy_locked(self, fname: str, rsha: str) -> None:
        self.client.directory.mkdir(parents=True, exist_ok=True)
        with self._slot_flock_path.open("a+", encoding="utf-8") as sf:
            fcntl.flock(sf.fileno(), fcntl.LOCK_EX)
            try:
                cp_path = self.client.directory / CROSS_SEED_COPIED_FILENAME
                cur: dict[str, str] = {}
                if cp_path.is_file():
                    cur = dict((json.loads(cp_path.read_text(encoding="utf-8"))).get("copied_files") or {})
                cur[fname] = rsha
                _atomic_write_json(cp_path, {"copied_files": cur})
            finally:
                fcntl.flock(sf.fileno(), fcntl.LOCK_UN)

    def _read_stage_holds_shared(self) -> set[str]:
        with self._stage_flock_path.open("a+", encoding="utf-8") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_SH)
            try:
                return _read_stage_holds_strict_locked(self.stage_typesafe_root)
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    def _append_stage_holds_exclusive(self, new_holds: set[str]) -> set[str]:
        with self._stage_flock_path.open("a+", encoding="utf-8") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                return _register_stage_holds_locked(self.stage_typesafe_root, new_holds)
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    def _find_local_settled_200(self, identity: str, body_hash: str) -> dict[str, Any] | None:
        return _find_slot_settled_200(self.client.directory, identity, body_hash)

    def _publish_settled_index(self, body_hash: str, doc: dict[str, Any]) -> None:
        idx_p = self._settled_index_dir / f"{body_hash}.json"
        if idx_p.is_file():
            existing = _read_receipt_dict_strict(idx_p)
            if (
                existing.get("status") == "settled"
                and existing.get("http_status") == 200
                and str(existing.get("request_sha256") or "").lower() == body_hash
            ):
                return
        _atomic_write_json(idx_p, doc)

    def _raise_propagated_hold(self, identity: str, body_hash: str) -> None:
        hold_row = {
            "id": identity,
            "provider": "typesafe-direct",
            "model": "jev-1.14.0",
            "request_sha256": body_hash,
            "status": "unknown",
            "hold_usd": "0",
            "cost_usd": "0",
            "propagated_from_stage_hold_registry": True,
        }
        for pfx in ("state", "decision"):
            hp = self.client.directory / f"{pfx}-{body_hash[:24]}.json"
            if not hp.exists():
                _atomic_write_json(hp, hold_row)
                self._record_cross_seed_copy_locked(hp.name, body_hash)
        raise DirectError("typesafe_prior_request_not_replayed", row=hold_row)

    def decide_state(self, request: dict[str, Any], case_id: str, ordinal_tag: str | int) -> dict[str, Any]:
        req_copy = deepcopy(request)
        ordinal_int = ordinal_tag if isinstance(ordinal_tag, int) else 9000
        state = public_state(req_copy, case_id, ordinal_int, source_format_policy="preserve-v1")
        candidates, _ = self.build_candidates_for_state(state)
        if len(candidates) < 2:
            return super().decide_state(req_copy, case_id, ordinal_tag)

        wire_payload, identity, receipt = self.build_wire_for_candidates(
            state, candidates, seed=int(req_copy.get("seed") or 0)
        )
        if not receipt.get("admitted"):
            return super().decide_state(req_copy, case_id, ordinal_tag)

        body_hash = ts_sha(wire_payload).lower()
        local_file = self.client.directory / f"{identity}.json"
        indexed_mode = (self.stage_typesafe_root / STAGE_INDEX_READY_FILENAME).is_file()

        if not indexed_mode:
            # Fallback for standalone unit tests that drop raw sibling dirs without initialize_stage_typesafe_index
            reserved_dirnames = {STAGE_LOCKS_DIRNAME, STAGE_SETTLED_INDEX_DIRNAME, STAGE_INFLIGHT_DIRNAME}
            with self._stage_flock_path.open("a+", encoding="utf-8") as lf:
                fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
                try:
                    discovered_holds = set(self._scan_dir_holds(self.client.directory))
                    for sib_dir in sorted(self.stage_typesafe_root.iterdir()):
                        if (
                            sib_dir.is_dir()
                            and sib_dir != self.client.directory
                            and sib_dir.name not in reserved_dirnames
                            and not sib_dir.name.startswith(".")
                        ):
                            discovered_holds |= self._scan_dir_holds(sib_dir)
                    stage_holds = _register_stage_holds_locked(self.stage_typesafe_root, discovered_holds)
                    if body_hash in stage_holds:
                        self._raise_propagated_hold(identity, body_hash)
                    if not local_file.is_file():
                        for sib_dir in sorted(self.stage_typesafe_root.iterdir()):
                            if (
                                not sib_dir.is_dir()
                                or sib_dir == self.client.directory
                                or sib_dir.name in reserved_dirnames
                                or sib_dir.name.startswith(".")
                            ):
                                continue
                            sib_settled = sib_dir / f"{identity}.json"
                            if sib_settled.is_file():
                                sdoc = _read_receipt_dict_strict(sib_settled)
                                if (
                                    sdoc.get("status") == "settled"
                                    and sdoc.get("http_status") == 200
                                    and str(sdoc.get("request_sha256") or "").lower() == body_hash
                                ):
                                    self._record_cross_seed_copy_locked(local_file.name, body_hash)
                                    sdoc_copy = dict(sdoc)
                                    sdoc_copy["cross_seed_copied_from_stage_index"] = True
                                    _atomic_write_json(local_file, sdoc_copy)
                                    break
                    try:
                        return super().decide_state(req_copy, case_id, ordinal_tag)
                    except BaseException:
                        new_holds = self._scan_dir_holds(self.client.directory)
                        if new_holds:
                            _register_stage_holds_locked(self.stage_typesafe_root, new_holds)
                        raise
                finally:
                    fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

        # Indexed O(1) sharded-lock path: only identical body_hash serializes; distinct body_hash run concurrently!
        req_lock_path = self._locks_dir / f"req-{body_hash}.flock"
        inflight_file = self._inflight_dir / f"{body_hash}.json"
        with req_lock_path.open("a+", encoding="utf-8") as rf:
            fcntl.flock(rf.fileno(), fcntl.LOCK_EX)
            try:
                pending_holds = set(self._scan_dir_holds(self.client.directory))
                had_inflight = inflight_file.is_file()
                if had_inflight:
                    inf_doc = _read_receipt_dict_strict(inflight_file)
                    inf_slot = str(inf_doc.get("slot_dir") or "")
                    inf_ident = str(inf_doc.get("identity") or identity)
                    if not inf_slot:
                        raise ProtocolError("corrupted_inflight_marker", f"Missing slot_dir in {inflight_file}")
                    inf_slot_p = Path(inf_slot)
                    pending_holds |= self._scan_dir_holds(inf_slot_p)
                    rec_settled = _find_slot_settled_200(inf_slot_p, inf_ident, body_hash)
                    if rec_settled is not None:
                        self._publish_settled_index(body_hash, rec_settled)

                stage_holds = (
                    self._append_stage_holds_exclusive(pending_holds)
                    if pending_holds
                    else self._read_stage_holds_shared()
                )
                # Remove inflight marker ONLY AFTER durable hold & settlement recovery succeeded with zero errors!
                if had_inflight:
                    inflight_file.unlink(missing_ok=True)

                if body_hash in stage_holds:
                    self._raise_propagated_hold(identity, body_hash)

                local_settled = self._find_local_settled_200(identity, body_hash)
                if local_settled is None and not local_file.is_file():
                    idx_p = self._settled_index_dir / f"{body_hash}.json"
                    if idx_p.is_file():
                        sdoc = _read_receipt_dict_strict(idx_p)
                        if (
                            sdoc.get("status") == "settled"
                            and sdoc.get("http_status") == 200
                            and str(sdoc.get("request_sha256") or "").lower() == body_hash
                        ):
                            # Record provenance BEFORE writing local_file AND embed provenance tag in receipt!
                            self._record_cross_seed_copy_locked(local_file.name, body_hash)
                            sdoc_copy = dict(sdoc)
                            sdoc_copy["cross_seed_copied_from_stage_index"] = True
                            _atomic_write_json(local_file, sdoc_copy)
                            local_settled = sdoc_copy

                if local_settled is not None:
                    if not local_settled.get("cross_seed_copied_from_stage_index"):
                        self._publish_settled_index(body_hash, local_settled)
                    return super().decide_state(req_copy, case_id, ordinal_tag)

                _atomic_write_json(
                    inflight_file,
                    {
                        "request_sha256": body_hash,
                        "slot_dir": str(self.client.directory),
                        "identity": identity,
                    },
                )
                try:
                    res = super().decide_state(req_copy, case_id, ordinal_tag)
                    settled_after = self._find_local_settled_200(identity, body_hash)
                    if settled_after is not None:
                        self._publish_settled_index(body_hash, settled_after)
                    inflight_file.unlink(missing_ok=True)
                    return res
                except BaseException:
                    settled_err = self._find_local_settled_200(identity, body_hash)
                    if settled_err is not None:
                        self._publish_settled_index(body_hash, settled_err)
                    new_holds = self._scan_dir_holds(self.client.directory)
                    if new_holds:
                        self._append_stage_holds_exclusive(new_holds)
                    inflight_file.unlink(missing_ok=True)
                    raise
            finally:
                fcntl.flock(rf.fileno(), fcntl.LOCK_UN)


def _validate_loopback_origin(base_url: str) -> str:
    parsed = urllib.parse.urlsplit(base_url)
    if (
        parsed.scheme != "http"
        or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}
        or parsed.path not in {"", "/"}
        or parsed.query
        or parsed.fragment
        or parsed.username
        or parsed.password
    ):
        raise ValueError(f"base_url must be a clean loopback HTTP origin, got: {base_url!r}")
    return base_url.rstrip("/")


def plan_choice_label_chunks(
    labels: Sequence[str], max_per_chunk: int = MAX_TOP_LOGPROBS_PER_CHUNK
) -> tuple[list[str], list[list[str]]]:
    """Partition K candidate labels into Chunk 0 (<= L) and tail chunks (<= L - 1 each)."""
    require(max_per_chunk >= 2, "choice_chunk_size_too_small")
    require(2 <= len(labels) <= len(ASCII_CHOICE_LABELS), f"invalid_candidate_label_count:{len(labels)}")
    require(len(set(labels)) == len(labels), "duplicate_choice_labels")
    head = list(labels[:max_per_chunk])
    rem = list(labels[max_per_chunk:])
    step = max_per_chunk - 1
    tail_chunks = [rem[i : i + step] for i in range(0, len(rem), step)]
    return head, tail_chunks


def reconstruct_chunked_choice_posterior(
    chunk_logprobs: Sequence[dict[str, float]],
    labels: Sequence[str],
    anchor_label: str,
) -> dict[str, float]:
    """Reconstruct exact K-way softmax over labels from grammar-masked chunk logprobs."""
    require(len(chunk_logprobs) >= 1, "empty_chunk_logprobs")
    require(len(labels) >= 2 and len(set(labels)) == len(labels), "invalid_labels_for_posterior")
    c0 = chunk_logprobs[0]
    require(anchor_label in c0, f"anchor_missing_in_chunk0:{anchor_label}")

    deltas: dict[str, float] = {}
    anchor_lp0 = float(c0[anchor_label])
    require(math.isfinite(anchor_lp0), "nonfinite_anchor_logprob_chunk0")

    for lb, raw_lp in c0.items():
        if lb in labels:
            flp = float(raw_lp)
            require(math.isfinite(flp), f"nonfinite_logprob:{lb}")
            deltas[lb] = flp - anchor_lp0

    for idx in range(1, len(chunk_logprobs)):
        cm = chunk_logprobs[idx]
        require(anchor_label in cm, f"anchor_missing_in_chunk_{idx}:{anchor_label}")
        anchor_lpm = float(cm[anchor_label])
        require(math.isfinite(anchor_lpm), f"nonfinite_anchor_logprob_chunk_{idx}")
        for lb, raw_lp in cm.items():
            if lb == anchor_label or lb not in labels:
                continue
            flp = float(raw_lp)
            require(math.isfinite(flp), f"nonfinite_logprob:{lb}")
            deltas[lb] = flp - anchor_lpm

    missing = [lb for lb in labels if lb not in deltas]
    require(not missing, f"missing_candidate_logprobs_after_chunking:{missing}")

    max_delta = max(deltas[lb] for lb in labels)
    unnorm = {lb: math.exp(deltas[lb] - max_delta) for lb in labels}
    denom = sum(unnorm.values())
    require(math.isfinite(denom) and denom > 0.0, "invalid_softmax_normalizer")
    probs = {lb: unnorm[lb] / denom for lb in labels}
    require(abs(sum(probs.values()) - 1.0) <= 1e-9, "reconstructed_posterior_mass_drift")
    return probs


def _validate_exact_candidate_probabilities(
    probs_by_id: Any, expected_ids: Sequence[str], *, mass_tol: float = LOCAL_CACHE_MASS_TOLERANCE
) -> dict[str, float]:
    require(isinstance(probs_by_id, dict), "local_judge_probabilities_not_dict")
    exp_set = set(expected_ids)
    require(set(probs_by_id.keys()) == exp_set, "local_judge_candidate_id_coverage_mismatch")
    cleaned: dict[str, float] = {}
    tot = 0.0
    for cid in expected_ids:
        raw_v = probs_by_id[cid]
        try:
            fv = float(raw_v)
        except (TypeError, ValueError) as exc:
            raise ProtocolError("local_judge_nonnumeric_prob", f"Invalid probability for {cid}") from exc
        require(math.isfinite(fv) and 0.0 <= fv <= 1.0, f"local_judge_prob_out_of_bounds:{cid}:{fv}")
        cleaned[cid] = fv
        tot += fv
    require(abs(tot - 1.0) <= mass_tol and tot > 0.0, f"local_judge_probability_mass_invalid:{tot}")
    return {cid: cleaned[cid] / tot for cid in expected_ids}


class LocalLogitChoiceJudge:
    """Method 1A: Exact discrete posterior & normalized entropy Judge using autoregressive vLLM."""

    def __init__(
        self,
        shared_dir: Path,
        *,
        model: str = "Qwen/Qwen3.5-4B",
        base_url: str = "http://127.0.0.1:18000",
        projector: TurnAffordanceProjector | None = None,
        config: AffordanceConfig | None = None,
        timeout_s: float = 120.0,
        opener: Callable[..., Any] | None = None,
        record: Callable[[str, dict[str, Any]], None] | None = None,
        task_clock: Any = None,
        usage_sink: dict[str, int] | None = None,
    ):
        self.directory = Path(shared_dir)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.model = str(model)
        self.base_url = _validate_loopback_origin(base_url)
        self.projector = projector if projector is not None else build_base_schema_projector()
        self.config = config if config is not None else AffordanceConfig()
        require(self.config == AffordanceConfig(), "local_choice_judge_requires_unprojected_base_config")
        require(
            isinstance(self.projector, SchemaGroundingProjector),
            "local_choice_judge_requires_schema_grounding_projector",
        )
        self.timeout_s = float(timeout_s)
        self._open = opener or urllib.request.build_opener(
            urllib.request.ProxyHandler({}), _NoRedirect()
        ).open
        self.record = record
        self.task_clock = task_clock
        self.usage_sink = usage_sink

        # External Jev API accounting stays strictly zero on local Judge
        self.effective_calls = 0
        self.cache_hits = 0
        self.unique_http_calls = 0
        self.skipped_over_30k = 0
        self.singleton_routes = 0
        self.failed_or_unknown_http_calls = 0
        self.effective_cost_usd = Decimal("0")
        self.unique_cost_usd = Decimal("0")

        # Dedicated local Judge telemetry
        self.judge_effective_calls = 0
        self.judge_cache_hits = 0
        self.judge_unique_states = 0
        self.judge_http_chunks = 0
        self.judge_prompt_tokens = 0
        self.judge_completion_tokens = 0

    def _emit(self, kind: str, payload: dict[str, Any]) -> None:
        if self.record is not None:
            self.record(kind, deepcopy(payload))

    def build_candidates_for_state(self, state: PublicState) -> tuple[list[dict[str, Any]], StopAffordance]:
        stop_aff = StopAffordance(admissible=True, rationale="legacy_unconditional_stop")
        tool_cands = [c for c in rf_candidates(state) if c["kind"] == "tool"]
        candidates = list(tool_cands)
        candidates.append(
            {
                "id": "RESPOND",
                "kind": "message",
                "intent": "Respond to the user using current public information",
            }
        )
        return candidates, stop_aff

    def build_prompt_and_fit_receipt(
        self, state: PublicState, candidates: list[dict[str, Any]], *, seed: int = 0
    ) -> tuple[list[dict[str, str]], list[str], str, dict[str, Any]]:
        """Construct context-fitted Judge messages identical in public content to External Judge."""
        require(2 <= len(candidates) <= len(ASCII_CHOICE_LABELS), f"unsupported_k_candidates:{len(candidates)}")
        payload = build_judge_payload(state, "rf", candidates)
        judge_req = {
            "messages": [
                {"role": "system", "content": JUDGE_INSTRUCTION},
                {"role": "user", "content": canonical_json(payload)},
            ],
            "tools": [],
            "seed": seed,
            "max_output_tokens": 4096,
            "decision_payload": payload,
            "payload_hash": digest(payload),
            "decision_metadata_policy": "goal-confidence-v1",
        }
        try:
            view, receipt = prepare_recent_view(judge_req)
        except JevContextError as exc:
            return [], [], "", deepcopy(exc.receipt)

        labels = list(ASCII_CHOICE_LABELS[: len(candidates)])
        labeled_menu = [
            {
                "label": lb,
                "choice_id": c["id"],
                "kind": c["kind"],
                "tool_name": c.get("tool_name"),
                "intent": c["intent"],
            }
            for lb, c in zip(labels, candidates)
        ]
        user_envelope = {
            "protocol": "local-choice-judge-logit-v1",
            "state": view["state"],
            "question": FIXED_QUESTION,
            "labeled_candidates": labeled_menu,
        }
        messages = [
            {"role": "system", "content": LOCAL_CHOICE_JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": canonical_json(user_envelope)},
        ]
        identity_src = {
            "model": self.model,
            "messages": messages,
            "labels": labels,
            "candidate_ids": [c["id"] for c in candidates],
        }
        state_sha = hashlib.sha256(canonical_json(identity_src).encode("utf-8")).hexdigest()
        return messages, labels, state_sha, receipt

    def _query_choice_chunk(
        self, messages: list[dict[str, str]], sub_labels: list[str], *, seed: int
    ) -> tuple[dict[str, float], dict[str, int]]:
        if self.task_clock is not None and self.task_clock.remaining() <= 0:
            raise TimeoutError("effective_task_clock_exhausted")
        eff_timeout = (
            min(self.timeout_s, max(0.5, float(self.task_clock.remaining())))
            if self.task_clock is not None
            else self.timeout_s
        )

        wire = {
            "model": self.model,
            "messages": messages,
            "max_tokens": 1,
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": -1,
            "seed": int(seed),
            "logprobs": True,
            "top_logprobs": MAX_TOP_LOGPROBS_PER_CHUNK,
            "structured_outputs": {"choice": list(sub_labels)},
            "chat_template_kwargs": {"enable_thinking": False},
        }
        raw_req = json.dumps(wire, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
            "utf-8"
        )
        req_sha = hashlib.sha256(raw_req).hexdigest()
        http_req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=raw_req,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        started = time.perf_counter()
        try:
            try:
                resp_obj = self._open(http_req, timeout=eff_timeout)
            except urllib.error.HTTPError as exc:
                resp_obj = exc
            with resp_obj:
                status = getattr(resp_obj, "status", None) or resp_obj.getcode()
                raw_resp = resp_obj.read(MAX_RESPONSE_BYTES + 1)
        except (urllib.error.URLError, TimeoutError, socket.timeout, OSError) as exc:
            self._emit(
                "local_judge_http_error",
                {"request_sha256": req_sha, "exception": type(exc).__name__, "elapsed_s": time.perf_counter() - started},
            )
            raise LocalClientError("local_judge_network_error", retryable=True) from exc

        if len(raw_resp) > MAX_RESPONSE_BYTES:
            raise LocalClientError("local_judge_response_too_large")
        parsed = json.loads(raw_resp.decode("utf-8"))
        if status != 200 or not isinstance(parsed, dict) or parsed.get("error"):
            raise LocalClientError("local_judge_http_status_error", provider_metadata={"status": status})

        usage = parsed.get("usage")
        if (
            not isinstance(usage, dict)
            or type(usage.get("prompt_tokens")) is not int
            or usage["prompt_tokens"] <= 0
            or type(usage.get("completion_tokens")) is not int
            or usage["completion_tokens"] < 0
        ):
            raise LocalClientError("local_judge_missing_or_invalid_usage", provider_metadata={"usage": usage})
        ptoks = usage["prompt_tokens"]
        ctoks = usage["completion_tokens"]
        self.judge_http_chunks += 1
        self.judge_prompt_tokens += ptoks
        self.judge_completion_tokens += ctoks
        if self.usage_sink is not None:
            self.usage_sink["prompt_tokens"] = self.usage_sink.get("prompt_tokens", 0) + ptoks
            self.usage_sink["completion_tokens"] = self.usage_sink.get("completion_tokens", 0) + ctoks

        if ptoks > OBSERVED_JUDGE_TOKEN_CAP:
            raise LocalClientError(
                "local_judge_observed_input_exceeds_30k",
                usage=usage,
                generated_tokens=ctoks,
            )

        choices = parsed.get("choices") or []
        require(len(choices) == 1, "local_judge_missing_choice")
        lp_content = ((choices[0].get("logprobs") or {}).get("content")) or []
        require(len(lp_content) >= 1, "local_judge_missing_logprobs_content")
        top_lps = lp_content[0].get("top_logprobs") or []

        chunk_map: dict[str, float] = {}
        for entry in top_lps:
            tok = str(entry.get("token") or "")
            if tok in sub_labels and tok not in chunk_map:
                chunk_map[tok] = float(entry["logprob"])

        missing = [lb for lb in sub_labels if lb not in chunk_map]
        require(not missing, f"local_judge_structured_choice_missing_tokens:{missing}")

        self._emit(
            "local_judge_chunk_settled",
            {
                "request_sha256": req_sha,
                "sub_labels": sub_labels,
                "prompt_tokens": ptoks,
                "completion_tokens": ctoks,
                "elapsed_s": round(time.perf_counter() - started, 4),
            },
        )
        return chunk_map, {"prompt_tokens": ptoks, "completion_tokens": ctoks}

    def decide_state(self, request: dict[str, Any], case_id: str, ordinal_tag: str | int) -> dict[str, Any]:
        req_copy = deepcopy(request)
        ordinal_int = ordinal_tag if isinstance(ordinal_tag, int) else 9000
        state = public_state(req_copy, case_id, ordinal_int, source_format_policy="preserve-v1")
        candidates, stop_aff = self.build_candidates_for_state(state)
        expected_ids = [c["id"] for c in candidates]

        if len(candidates) == 1:
            only = candidates[0]
            action_name = "RESPOND" if only["kind"] == "message" else only["tool_name"]
            self.singleton_routes += 1
            return {
                "kind": f"singleton_{action_name.lower()}",
                "selected": only,
                "choice_id": only["id"],
                "jev_action": action_name,
                "tool_probs": {action_name: 1.0},
                "confidence": 1.0,
                "entropy": 0.0,
                "p_respond": 1.0 if action_name == "RESPOND" else 0.0,
                "phi_jev": 0.5 if action_name == "RESPOND" else 0.0,
                "stop_affordance": {"admissible": stop_aff.admissible, "rationale": stop_aff.rationale},
                "candidate_count": 1,
                "k_candidates": 1,
                "posterior_measured": False,
                "h_raw_exact": None,
                "h_norm": 1.0,
                "cached": True,
                "judge_backend": "local_4b_logit",
            }

        seed = int(req_copy.get("seed") or 0)
        messages, labels, state_sha, receipt = self.build_prompt_and_fit_receipt(state, candidates, seed=seed)
        if not receipt.get("admitted"):
            self.skipped_over_30k += 1
            if self.record is not None:
                self.record("local_judge_skipped_over_30k", {"tag": str(ordinal_tag), "receipt": receipt})
            fallback = next((c for c in candidates if c["kind"] == "message"), candidates[0])
            fb_act = "RESPOND" if fallback["kind"] == "message" else fallback["tool_name"]
            return {
                "kind": "skipped_over_30k",
                "selected": fallback,
                "choice_id": fallback["id"],
                "jev_action": fb_act,
                "tool_probs": {fb_act: 1.0},
                "confidence": 0.0,
                "entropy": 0.0,
                "p_respond": 1.0 if fb_act == "RESPOND" else 0.0,
                "phi_jev": 0.0,
                "stop_affordance": {"admissible": stop_aff.admissible, "rationale": stop_aff.rationale},
                "candidate_count": len(candidates),
                "k_candidates": len(candidates),
                "posterior_measured": False,
                "h_raw_exact": None,
                "h_norm": 1.0,
                "cached": True,
                "judge_backend": "local_4b_logit",
            }

        cache_file = self.directory / f"lstate-{state_sha[:24]}.json"
        cached_hit = False
        raw_probs_by_id: dict[str, float] | None = None
        chunks_used = 0

        if cache_file.is_file():
            try:
                doc = json.loads(cache_file.read_text(encoding="utf-8"))
            except Exception as exc:
                raise ProtocolError("corrupted_local_judge_cache", f"Unreadable {cache_file}") from exc
            require(
                isinstance(doc, dict) and doc.get("status") == "settled" and doc.get("state_sha256") == state_sha,
                f"invalid_local_judge_cache_envelope:{cache_file}",
            )
            obs_ptoks = int(doc.get("max_observed_prompt_tokens") or 0)
            require(obs_ptoks <= OBSERVED_JUDGE_TOKEN_CAP, f"cached_local_judge_exceeds_30k:{obs_ptoks}")
            raw_probs_by_id = _validate_exact_candidate_probabilities(
                doc.get("probabilities"), expected_ids, mass_tol=LOCAL_CACHE_MASS_TOLERANCE
            )
            chunks_used = int(doc.get("chunks_used") or 1)
            cached_hit = True

        if raw_probs_by_id is None:
            head_labels, tail_chunks = plan_choice_label_chunks(labels)
            c0_map, u0 = self._query_choice_chunk(messages, head_labels, seed=seed)
            max_ptoks = int(u0["prompt_tokens"])
            anchor_label = max(head_labels, key=lambda lb: (c0_map[lb], -head_labels.index(lb)))
            all_chunk_maps = [c0_map]
            for t_chunk in tail_chunks:
                cm_map, um = self._query_choice_chunk(messages, [anchor_label, *t_chunk], seed=seed)
                max_ptoks = max(max_ptoks, int(um["prompt_tokens"]))
                all_chunk_maps.append(cm_map)
            label_probs = reconstruct_chunked_choice_posterior(all_chunk_maps, labels, anchor_label)
            raw_probs_by_id = _validate_exact_candidate_probabilities(
                {cand["id"]: label_probs[lb] for lb, cand in zip(labels, candidates)},
                expected_ids,
                mass_tol=LOCAL_CACHE_MASS_TOLERANCE,
            )
            chunks_used = len(all_chunk_maps)
            _atomic_write_json(
                cache_file,
                {
                    "status": "settled",
                    "model": self.model,
                    "state_sha256": state_sha,
                    "k_candidates": len(candidates),
                    "chunks_used": chunks_used,
                    "max_observed_prompt_tokens": max_ptoks,
                    "probabilities": raw_probs_by_id,
                },
            )

        self.judge_effective_calls += 1
        if cached_hit:
            self.judge_cache_hits += 1
        else:
            self.judge_unique_states += 1

        id_to_act = {
            c["id"]: ("RESPOND" if c["kind"] == "message" else c["tool_name"]) for c in candidates
        }
        measured, h_raw, h_norm = compute_validated_normalized_entropy(
            raw_probs_by_id, id_to_act, len(candidates)
        )
        require(measured and h_raw is not None, "local_choice_judge_invalid_posterior")

        best_idx = max(range(len(candidates)), key=lambda i: (raw_probs_by_id[candidates[i]["id"]], -i))
        selected = candidates[best_idx]
        choice_id = selected["id"]
        chosen_action = id_to_act[choice_id]

        tool_probs: dict[str, float] = {}
        for cid, pv in raw_probs_by_id.items():
            act = id_to_act[cid]
            tool_probs[act] = tool_probs.get(act, 0.0) + float(pv)

        p_respond = min(1.0, max(0.0, float(tool_probs.get("RESPOND", 0.0))))
        conf = min(1.0, max(0.0, float(tool_probs.get(chosen_action, 0.0))))
        phi_val = -float(h_raw) + 0.5 * p_respond

        return {
            "kind": "local_logit_decided",
            "selected": selected,
            "choice_id": choice_id,
            "jev_action": chosen_action,
            "confidence": round(conf, 4),
            "entropy": round(float(h_raw), 4),
            "p_respond": round(p_respond, 4),
            "phi_jev": round(phi_val, 4),
            "tool_probs": {k: round(v, 6) for k, v in tool_probs.items()},
            "stop_affordance": {"admissible": stop_aff.admissible, "rationale": stop_aff.rationale},
            "candidate_count": len(candidates),
            "k_candidates": len(candidates),
            "posterior_measured": True,
            "h_raw_exact": float(h_raw),
            "h_norm": float(h_norm),
            "chunks_used": chunks_used,
            "cached": cached_hit,
            "judge_backend": "local_4b_logit",
        }


def compute_empirical_action_cluster_entropy(
    sampled_actions: Sequence[str], valid_actions: Sequence[str]
) -> dict[str, Any]:
    """Method 1B helper: Compute plug-in and Miller-Madow normalized entropy from M action samples."""
    k_cands = len(set(valid_actions))
    m_samples = len(sampled_actions)
    require(k_cands >= 2 and m_samples >= 1, "invalid_empirical_cluster_inputs")
    allowed = set(valid_actions)
    counts: dict[str, int] = {}
    for act in sampled_actions:
        mapped = act if act in allowed else "RESPOND"
        counts[mapped] = counts.get(mapped, 0) + 1

    probs = {act: cnt / m_samples for act, cnt in counts.items() if cnt > 0}
    h_emp = -sum(p * math.log(p) for p in probs.values())
    h_norm_plugin = min(1.0, max(0.0, h_emp / math.log(k_cands)))

    support_m = len(probs)
    mm_correction = max(0.0, (support_m - 1) / (2.0 * m_samples))
    h_mm = h_emp + mm_correction
    h_norm_mm = min(1.0, max(0.0, h_mm / math.log(k_cands)))

    ordered_valid = list(dict.fromkeys(valid_actions))
    top_action = max(ordered_valid, key=lambda a: (counts.get(a, 0), -ordered_valid.index(a)))
    return {
        "m_samples": m_samples,
        "k_candidates": k_cands,
        "support_size": support_m,
        "counts": counts,
        "probabilities": {k: round(v, 6) for k, v in probs.items()},
        "top_action": top_action,
        "top_prob": round(probs.get(top_action, 0.0), 6),
        "h_raw_plugin": h_emp,
        "h_norm_plugin": h_norm_plugin,
        "h_raw_miller_madow": h_mm,
        "h_norm_miller_madow": h_norm_mm,
    }


class LocalSampledClusterJudge:
    """Method 1B: Empirical action-cluster entropy over M independent autoregressive generations."""

    def __init__(
        self,
        *,
        sample_fn: Callable[[dict[str, Any], int], list[dict[str, Any]]],
        num_samples: int = 8,
    ):
        require(isinstance(num_samples, int) and num_samples >= 2, "invalid_num_samples")
        self.sample_fn = sample_fn
        self.num_samples = int(num_samples)

    def evaluate_state(self, request: dict[str, Any], case_id: str, ordinal: int = 0) -> dict[str, Any]:
        st = public_state(deepcopy(request), case_id, ordinal, source_format_policy="preserve-v1")
        cands = rf_candidates(st)
        valid_actions = ["RESPOND" if c["kind"] == "message" else c["tool_name"] for c in cands]
        tools = request.get("tools") or []
        t0 = time.perf_counter()
        raw_messages = self.sample_fn(deepcopy(request), self.num_samples)
        elapsed_s = time.perf_counter() - t0
        require(len(raw_messages) == self.num_samples, "sampled_cluster_count_mismatch")

        sampled_acts: list[str] = []
        for msg in raw_messages:
            guarded, _ = guarded_native_message(deepcopy(msg), tools)
            sampled_acts.append(first_action_name({"message": guarded}))

        stats = compute_empirical_action_cluster_entropy(sampled_acts, valid_actions)
        stats["elapsed_seconds"] = round(elapsed_s, 4)
        return stats


def _responses_equivalent_for_n0_prefix(cand_resp: dict[str, Any], ref_resp: dict[str, Any]) -> bool:
    """True iff cand_resp has identical public content AND identical canonical tool calls to ref_resp."""
    cand_msg = cand_resp["message"]
    ref_msg = ref_resp["message"]
    if cand_msg.get("content") != ref_msg.get("content"):
        return False
    c_calls = _calls(cand_msg)
    r_calls = _calls(ref_msg)
    if c_calls or r_calls:
        if (not c_calls) or (not r_calls):
            return False
        return canonical_calls_signature(cand_msg) == canonical_calls_signature(ref_msg)
    return True


class TimingAuthority2x2Core(EntropyGatedGuidanceCore):
    """Unified 2x2 Timing (ex_ante vs ex_post) x Authority (directive vs advisory) Guidance Core."""

    def __init__(
        self,
        *,
        timing: str = "ex_post",
        authority: str = "advisory",
        tau: float = FROZEN_GLOBAL_TAU,
        monitor_stride_k: int = 3,
        use_microtree: bool = False,
        **kwargs: Any,
    ):
        require(timing in {"ex_ante", "ex_post"}, f"invalid_timing_mode:{timing}")
        require(authority in {"directive", "advisory"}, f"invalid_authority_mode:{authority}")
        if use_microtree:
            require(
                timing == "ex_post" and authority == "advisory",
                "microtree_only_valid_for_ex_post_advisory",
            )
        super().__init__(
            tau=tau,
            monitor_stride_k=monitor_stride_k,
            use_microtree=use_microtree,
            **kwargs,
        )
        self.timing = timing
        self.authority = authority

        self.ex_ante_directive_tool_assigned = 0
        self.ex_ante_directive_respond_assigned = 0
        self.ex_ante_advisory_tool_hinted = 0
        self.ex_ante_advisory_respond_hinted = 0
        self.ex_ante_target_followed = 0
        self.ex_ante_same_as_n0_kept = 0
        self.ex_ante_degenerate_stop_rejected = 0
        self.directive_exact_target_emitted = 0
        self.directive_off_target_tool_emitted = 0
        self.directive_degenerate_stop_rejected = 0
        self.q2b_low_entropy_passthrough = 0

    def _verify_n0_prefix_step(
        self, request: dict[str, Any], source_hash: str, current_state_digest: str, ordinal: int, clock_before: int | None
    ) -> dict[str, Any]:
        assert self.n0_tape is not None
        n0_steps = self.n0_tape["steps"]
        require(ordinal < len(n0_steps), "prefix_exceeded_n0_steps")
        ref_step = n0_steps[ordinal]
        require(source_hash == ref_step["request_sha256"], f"prefix_request_hash_mismatch_at_{ordinal}")
        require(
            current_state_digest == ref_step["pre_state_digest"],
            f"prefix_state_digest_mismatch_at_{ordinal}",
        )
        if clock_before is not None:
            require("clock_cursor_before" in ref_step, f"missing_clock_cursor_before_at_{ordinal}")
            require(
                clock_before == ref_step["clock_cursor_before"],
                f"prefix_clock_cursor_mismatch_at_{ordinal}",
            )
        self.state_hashes_verified += 1
        return ref_step

    def _should_check_ex_ante(self) -> bool:
        if self.is_n0:
            return False
        if self.monitoring_checks_executed >= self.max_monitor_checks:
            return False
        return bool(
            (self.step_in_turn % self.monitor_stride_k == 0)
            or self.last_step_had_tool_error
            or self.repeat_stall_detected
        )

    def _execute_ex_ante_respond_directive(self, request: dict[str, Any], source_hash: str) -> dict[str, Any]:
        """Enforce explicit user-facing reply (zero tool calls) via pinned no-tool RESPOND transport."""
        dir_req = deepcopy(request)
        dir_req["tools"] = []
        dir_req["tool_choice"] = "none"
        dir_req["messages"].append(GoalWindowProcessor.goal_note({"kind": "message"}))
        require(dir_req["messages"][:-1] == request["messages"], "ex_ante_dir_respond_prefix_corrupted")
        resp = self.call_local(dir_req, ephemeral_tag="EA-DIR:RESPOND")
        require(len(_calls(resp["message"])) == 0, "ex_ante_dir_respond_emitted_tool_call")
        require(digest(request) == source_hash, "source_mutated_during_ex_ante_dir_respond")
        return resp

    def _execute_ex_ante_advisory(self, request: dict[str, Any], source_hash: str, target_action: str) -> dict[str, Any]:
        adv_req = deepcopy(request)
        if target_action == "RESPOND":
            note = EPHEMERAL_EX_ANTE_RESPOND_ADV_PROMPT
        else:
            note = EPHEMERAL_Q3_ADV_PROMPT.format(tool_name=target_action)
        adv_req["messages"].append({"role": "user", "content": note})
        require(adv_req["messages"][:-1] == request["messages"], "ex_ante_adv_prefix_corrupted")
        resp = self.call_local(adv_req, ephemeral_tag=f"EA-ADV:{target_action}")
        require(digest(request) == source_hash, "source_mutated_during_ex_ante_adv")
        return resp

    def _handle_ex_ante_step(
        self,
        *,
        request: dict[str, Any],
        source_hash: str,
        ordinal: int,
        clock_before: int | None,
        on_n0_prefix: bool,
        n0_ref_resp: dict[str, Any] | None,
    ) -> dict[str, Any]:
        if not self._should_check_ex_ante():
            if on_n0_prefix and n0_ref_resp is not None:
                return self._keep_prefix(n0_ref_resp, True)
            return self.call_local(deepcopy(request), ephemeral_tag=f"{self.arm}-live")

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

        if (not measured) or (h_norm >= self.tau):
            self.entropy_gated_suppressed += 1
            if not measured:
                self.suppressed_unmeasured_posterior += 1
                sup_reason = "unmeasured_posterior"
            else:
                self.suppressed_high_entropy += 1
                sup_reason = "high_entropy"
            self.record(
                "t018_ex_ante_entropy_suppressed",
                {
                    "ordinal": ordinal,
                    "step_in_turn": self.step_in_turn,
                    "authority": self.authority,
                    "reason": sup_reason,
                    "c_jev": c_jev,
                    "h_norm": round(h_norm, 6),
                    "tau": self.tau,
                    "on_n0_prefix": on_n0_prefix,
                },
            )
            if on_n0_prefix and n0_ref_resp is not None:
                return self._keep_prefix(n0_ref_resp, True)
            return self.call_local(deepcopy(request), ephemeral_tag=f"{self.arm}-live")

        if self.adv_attempts_used >= self.max_adv_attempts:
            self.suppressed_adv_budget_exhausted += 1
            if on_n0_prefix and n0_ref_resp is not None:
                return self._keep_prefix(n0_ref_resp, True)
            return self.call_local(deepcopy(request), ephemeral_tag=f"{self.arm}-live")

        if c_jev != "RESPOND":
            has_tool = any(t["function"]["name"] == c_jev for t in request.get("tools", []))
            if not has_tool:
                if on_n0_prefix and n0_ref_resp is not None:
                    return self._keep_prefix(n0_ref_resp, True)
                return self.call_local(deepcopy(request), ephemeral_tag=f"{self.arm}-live")

        self.entropy_gate_passed += 1
        self.adv_attempts_used += 1

        if self.authority == "directive":
            if c_jev == "RESPOND":
                self.ex_ante_directive_respond_assigned += 1
                cand = self._execute_ex_ante_respond_directive(request, source_hash)
            else:
                self.ex_ante_directive_tool_assigned += 1
                cand = self._generate_delegated_branch1(request, source_hash, c_jev)
        else:
            if c_jev == "RESPOND":
                self.ex_ante_advisory_respond_hinted += 1
            else:
                self.ex_ante_advisory_tool_hinted += 1
            cand = self._execute_ex_ante_advisory(request, source_hash, c_jev)

        realized_act = first_action_name(cand)

        # Under Directive tool assignment, reject degenerate plain-text stop abandonments symmetrically with EP-DIR
        if self.authority == "directive" and c_jev != "RESPOND" and realized_act == "RESPOND":
            self.ex_ante_degenerate_stop_rejected += 1
            self.directive_degenerate_stop_rejected += 1
            if on_n0_prefix and n0_ref_resp is not None:
                return self._keep_prefix(n0_ref_resp, True)
            return self.call_local(deepcopy(request), ephemeral_tag=f"{self.arm}-fallback")

        if realized_act != "RESPOND":
            f_cand = verify_response_public_feasibility(self.projector, request, cand, self.task_id, ordinal)
            if not f_cand.feasible:
                self.feasibility_vetoes += 1
                if on_n0_prefix and n0_ref_resp is not None:
                    return self._keep_prefix(n0_ref_resp, True)
                return self.call_local(deepcopy(request), ephemeral_tag=f"{self.arm}-fallback")

        if realized_act == c_jev:
            self.ex_ante_target_followed += 1
            self.post_advisory_consensus += 1
            if self.authority == "directive":
                self.directive_exact_target_emitted += 1
        elif self.authority == "directive" and c_jev != "RESPOND" and realized_act != "RESPOND":
            self.directive_off_target_tool_emitted += 1

        if on_n0_prefix and n0_ref_resp is not None and _responses_equivalent_for_n0_prefix(cand, n0_ref_resp):
            self.ex_ante_same_as_n0_kept += 1
            return self._keep_prefix(n0_ref_resp, True)

        self.interventions_fired += 1
        self._diverge(ordinal, clock_before, on_n0_prefix)
        self.record(
            "t018_ex_ante_intervened",
            {
                "ordinal": ordinal,
                "step_in_turn": self.step_in_turn,
                "authority": self.authority,
                "c_jev": c_jev,
                "realized_action": realized_act,
                "h_norm": round(h_norm, 6),
                "tau": self.tau,
            },
        )
        return cand

    def _handle_ex_post_directive_decision(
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
            if measured and h_norm < self.tau:
                self.q2b_low_entropy_passthrough += 1
            return self._keep_prefix(resp_0, on_n0_prefix)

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

        if (not measured) or (h_norm >= self.tau):
            self.entropy_gated_suppressed += 1
            if not measured:
                self.suppressed_unmeasured_posterior += 1
            else:
                self.suppressed_high_entropy += 1
            if is_stop:
                self.q2a_entropy_suppressed += 1
            else:
                self.q3_entropy_suppressed += 1
            return self._keep_prefix(resp_0, on_n0_prefix)

        if self.adv_attempts_used >= self.max_adv_attempts:
            self.suppressed_adv_budget_exhausted += 1
            return self._keep_prefix(resp_0, on_n0_prefix)

        tool_defs = [t["function"] for t in request.get("tools", []) if t["function"]["name"] == c_jev]
        if not tool_defs:
            return self._keep_prefix(resp_0, on_n0_prefix)

        self.entropy_gate_passed += 1
        self.adv_attempts_used += 1
        if is_stop:
            self.q2a_entropy_passed += 1
        else:
            self.q3_entropy_passed += 1

        if is_stop:
            turn_clean_sigs = (
                extract_turn_clean_call_signatures(request["messages"], error_fn=self.error_fn)
                if self.dedup_clean_tools_on_stop
                else set()
            )
            if is_empty_object_parameters(tool_defs[0].get("parameters")):
                zero_sig = digest([{"name": c_jev, "arguments": "{}"}])
                if zero_sig in turn_clean_sigs:
                    self.stop_dedup_skipped += 1
                    return self._keep_prefix(resp_0, on_n0_prefix)
            cand_1 = self._generate_delegated_branch1(request, source_hash, c_jev)
            d_act = first_action_name(cand_1)
            if d_act == "RESPOND":
                self.deleg_confirmed_stop += 1
                self.directive_degenerate_stop_rejected += 1
                return self._keep_prefix(resp_0, on_n0_prefix)
            f_1_stop = verify_response_public_feasibility(self.projector, request, cand_1, self.task_id, ordinal)
            if not f_1_stop.feasible:
                self.feasibility_vetoes += 1
                return self._keep_prefix(resp_0, on_n0_prefix)
            if canonical_calls_signature(cand_1["message"]) in turn_clean_sigs:
                self.stop_dedup_skipped += 1
                return self._keep_prefix(resp_0, on_n0_prefix)
            if d_act == c_jev:
                self.post_advisory_consensus += 1
                self.directive_exact_target_emitted += 1
            else:
                self.directive_off_target_tool_emitted += 1
            self.interventions_fired += 1
            self._diverge(ordinal, clock_before, on_n0_prefix)
            return cand_1

        cand_1 = self._generate_delegated_branch1(request, source_hash, c_jev)
        d_act = first_action_name(cand_1)
        if _responses_equivalent_for_n0_prefix(cand_1, resp_0):
            self.q3_same_call_kept += 1
            self.directive_off_target_tool_emitted += 1
            if on_n0_prefix:
                self.q3_refusal_prefix_kept += 1
            return self._keep_prefix(resp_0, on_n0_prefix)
        if d_act == "RESPOND":
            self.q3_degenerate_stop_rejected += 1
            self.directive_degenerate_stop_rejected += 1
            return self._keep_prefix(resp_0, on_n0_prefix)

        f_0 = verify_response_public_feasibility(self.projector, request, resp_0, self.task_id, ordinal)
        f_1 = verify_response_public_feasibility(self.projector, request, cand_1, self.task_id, ordinal)
        if f_0.feasible and (not f_1.feasible):
            self.feasibility_vetoes += 1
            return self._keep_prefix(resp_0, on_n0_prefix)

        if d_act == c_jev:
            self.post_advisory_consensus += 1
            self.directive_exact_target_emitted += 1
        else:
            self.directive_off_target_tool_emitted += 1
        self.interventions_fired += 1
        self._diverge(ordinal, clock_before, on_n0_prefix)
        return cand_1

    def generate(self, request: dict[str, Any], *, current_state_digest: str) -> dict[str, Any]:
        if self.timing == "ex_post" and self.authority == "advisory":
            if not self.diverged and self.n0_tape is not None and self.clock_before_fn is not None:
                ordinal_peek = self.outer_ordinal
                n0_steps_peek = self.n0_tape["steps"]
                require(ordinal_peek < len(n0_steps_peek), "prefix_exceeded_n0_steps")
                require(
                    "clock_cursor_before" in n0_steps_peek[ordinal_peek],
                    f"missing_clock_cursor_before_at_{ordinal_peek}",
                )
            return super().generate(request, current_state_digest=current_state_digest)

        if self.timing == "ex_post":
            source_hash = digest(request)
            self._update_signals(request, current_state_digest)
            clock_before = self.clock_before_fn() if self.clock_before_fn is not None else None
            ordinal = self.outer_ordinal

            if not self.diverged and self.n0_tape is not None:
                ref_step = self._verify_n0_prefix_step(
                    request, source_hash, current_state_digest, ordinal, clock_before
                )
                resp_0 = deepcopy(ref_step["response"])
                is_stop = bool(ref_step["is_stop"])
                if self._should_check_boundary(is_stop, ordinal):
                    chosen = self._handle_ex_post_directive_decision(
                        request=request,
                        source_hash=source_hash,
                        resp_0=resp_0,
                        ordinal=ordinal,
                        clock_before=clock_before,
                        on_n0_prefix=True,
                    )
                else:
                    self.replayed_prefix_steps += 1
                    chosen = resp_0
                self.step_in_turn += 1
                self.outer_ordinal += 1
                require(digest(request) == source_hash, "prefix_source_mutated")
                return chosen

            resp_0 = self.call_local(deepcopy(request), ephemeral_tag=f"{self.arm}-live")
            is_stop = len(_calls(resp_0["message"])) == 0
            if self._should_check_boundary(is_stop, ordinal):
                chosen = self._handle_ex_post_directive_decision(
                    request=request,
                    source_hash=source_hash,
                    resp_0=resp_0,
                    ordinal=ordinal,
                    clock_before=clock_before,
                    on_n0_prefix=False,
                )
            else:
                chosen = resp_0
            self.step_in_turn += 1
            self.outer_ordinal += 1
            require(digest(request) == source_hash, "live_suffix_source_mutated")
            return chosen

        # ex_ante (directive or advisory)
        source_hash = digest(request)
        self._update_signals(request, current_state_digest)
        clock_before = self.clock_before_fn() if self.clock_before_fn is not None else None
        ordinal = self.outer_ordinal

        on_n0_prefix = bool((not self.diverged) and (self.n0_tape is not None))
        n0_ref_resp: dict[str, Any] | None = None
        if on_n0_prefix:
            ref_step = self._verify_n0_prefix_step(
                request, source_hash, current_state_digest, ordinal, clock_before
            )
            n0_ref_resp = deepcopy(ref_step["response"])

        chosen = self._handle_ex_ante_step(
            request=request,
            source_hash=source_hash,
            ordinal=ordinal,
            clock_before=clock_before,
            on_n0_prefix=on_n0_prefix,
            n0_ref_resp=n0_ref_resp,
        )
        self.step_in_turn += 1
        self.outer_ordinal += 1
        require(digest(request) == source_hash, "ex_ante_source_mutated")
        return chosen

    def summary_stats(self) -> dict[str, Any]:
        base = super().summary_stats()
        is_local_judge = isinstance(self.jev, LocalLogitChoiceJudge)
        base.update(
            {
                "timing": self.timing,
                "authority": self.authority,
                "judge_backend": "local_4b_logit" if is_local_judge else "external_jev",
                "ex_ante_directive_tool_assigned": self.ex_ante_directive_tool_assigned,
                "ex_ante_directive_respond_assigned": self.ex_ante_directive_respond_assigned,
                "ex_ante_advisory_tool_hinted": self.ex_ante_advisory_tool_hinted,
                "ex_ante_advisory_respond_hinted": self.ex_ante_advisory_respond_hinted,
                "ex_ante_target_followed": self.ex_ante_target_followed,
                "ex_ante_same_as_n0_kept": self.ex_ante_same_as_n0_kept,
                "ex_ante_degenerate_stop_rejected": self.ex_ante_degenerate_stop_rejected,
                "directive_exact_target_emitted": self.directive_exact_target_emitted,
                "directive_off_target_tool_emitted": self.directive_off_target_tool_emitted,
                "directive_degenerate_stop_rejected": self.directive_degenerate_stop_rejected,
                "q2b_low_entropy_passthrough": self.q2b_low_entropy_passthrough,
                "local_judge_effective_calls": (
                    int(getattr(self.jev, "judge_effective_calls", 0)) if is_local_judge else 0
                ),
                "local_judge_cache_hits": (
                    int(getattr(self.jev, "judge_cache_hits", 0)) if is_local_judge else 0
                ),
                "local_judge_unique_states": (
                    int(getattr(self.jev, "judge_unique_states", 0)) if is_local_judge else 0
                ),
                "local_judge_http_chunks": (
                    int(getattr(self.jev, "judge_http_chunks", 0)) if is_local_judge else 0
                ),
                "local_judge_prompt_tokens": (
                    int(getattr(self.jev, "judge_prompt_tokens", 0)) if is_local_judge else 0
                ),
                "local_judge_completion_tokens": (
                    int(getattr(self.jev, "judge_completion_tokens", 0)) if is_local_judge else 0
                ),
            }
        )
        return base
