#!/usr/bin/env python3
"""Persistent Local GPU HTTP Decision Server for T-045 (`Cloudflare/clef` 27B Native Joint-Schema).

Strictly implements S1.5 approved_design_spec.md (`4556d4b0...`) §2.2:
- Reuses frozen T-036 `Clef27BNativeServerAdapter` (lossless BF16 across 2x RTX 5090, `FLA_CACHE_MODE=full`,
  `joint_schema_model.encode_record(..., max_length=16384)`).
- Exposes:
  - `GET /health`: server metadata, precision, GPU memory, request counters
  - `POST /v1/decide`: single-question native Clef forward pass (100% identical to T-036)
  - `POST /v1/decide_batch`: multi-question native Clef `JointSchemaHead` single forward pass over a
    single shared `state_text` (`base_state`), evaluating all `Exam III` parameter slots in one GPU pass.
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
import threading
import time
import traceback
from typing import Any, Mapping, Sequence

import torch

EXP_DIR = Path(__file__).resolve().parent
WORKTREE_ROOT = EXP_DIR.parents[1] if len(EXP_DIR.parents) > 1 else EXP_DIR
T036_DIR = WORKTREE_ROOT / "experiments" / "exp-20261125-t036-m04-online-harness"
for _p in (str(EXP_DIR), str(T036_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from local_decision_server import (  # type: ignore  # noqa: E402
    DEFAULT_MODEL_DIRS,
    Clef27BNativeServerAdapter,
    _gpu_mem_gb,
)


def clef_decide_batch(
    adapter: Clef27BNativeServerAdapter,
    *,
    state_text: str,
    questions: Sequence[Mapping[str, Any]],
    capture_wire: bool = False,
) -> dict[str, Any]:
    """Run one native Clef `JointSchemaHead` forward pass over N questions sharing `state_text`."""
    if not questions:
        raise ValueError("decide_batch requires >= 1 question")
    q_dict: dict[str, dict[str, Any]] = {}
    ordered_qids: list[str] = []
    for q in questions:
        qid = str(q.get("question_id") or "").strip()
        if not qid:
            raise ValueError("Every batched question must have a non-empty question_id")
        if qid in q_dict:
            raise ValueError(f"Duplicate question_id in decide_batch: {qid!r}")
        q_type = str(q.get("question_type") or q.get("type") or "choice")
        if q_type != "choice":
            raise ValueError(f"Unsupported question_type={q_type!r} for {qid!r}")
        crit = dict(q["criteria"])
        if len(crit) < 2:
            raise ValueError(f"Question {qid!r} must have >= 2 criteria options")
        q_dict[qid] = {
            "type": "choice",
            "instructions": str(q["instructions"]),
            "criteria": crit,
        }
        ordered_qids.append(qid)

    rec = {"state": str(state_text), "questions": q_dict}
    encoded = adapter.encode_record(
        adapter.processor.tokenizer, rec, max_length=16384, processor=adapter.processor
    )
    batch = adapter.collate_records(
        [encoded], adapter.processor.tokenizer.pad_token_id, adapter.input_device
    )
    with torch.inference_mode():
        logits_list = adapter.model(batch)[0]

    if len(encoded.questions) != len(ordered_qids) or len(logits_list) != len(ordered_qids):
        raise RuntimeError(
            f"CLEF_BATCH_OUTPUT_MISMATCH: expected {len(ordered_qids)}, "
            f"encoded={len(encoded.questions)}, logits={len(logits_list)}"
        )

    decoded_full = None
    if capture_wire:
        decoded_full = adapter.processor.tokenizer.decode(
            list(encoded.input_ids), skip_special_tokens=False
        )

    results: list[dict[str, Any]] = []
    for expected_qid, q_enc, q_logits_raw in zip(ordered_qids, encoded.questions, logits_list):
        if str(q_enc.question_id) != expected_qid:
            raise RuntimeError(
                f"CLEF_BATCH_QID_ORDER_MISMATCH: expected {expected_qid!r}, got {q_enc.question_id!r}"
            )
        q_logits = q_logits_raw.float()
        probs = q_logits.softmax(-1).cpu().tolist()
        prob_map = {str(oid): float(p) for oid, p in zip(q_enc.option_ids, probs)}
        raw_logits = {str(oid): float(v) for oid, v in zip(q_enc.option_ids, q_logits.cpu().tolist())}
        keys = list(q_dict[expected_qid]["criteria"].keys())
        best_k = max(range(len(keys)), key=lambda i: (float(prob_map[keys[i]]), -i))
        native_wire = None
        if capture_wire and decoded_full is not None:
            native_wire = {
                "native_format_version": adapter.native_format_version,
                "native_batch_mode": "joint_schema_single_forward",
                "native_batch_size": len(ordered_qids),
                "question_id": expected_qid,
                "native_input_tokens": len(encoded.input_ids),
                "native_option_order": list(q_enc.option_ids),
                "native_wire_head": decoded_full[:900],
                "native_wire_tail": decoded_full[-900:],
                "fla_cache_mode": os.environ.get("FLA_CACHE_MODE"),
            }
        results.append(
            {
                "question_id": expected_qid,
                "choice": keys[best_k],
                "probabilities": prob_map,
                "raw_logits": raw_logits,
                "native_wire": native_wire,
            }
        )

    return {
        "results": results,
        "native_input_tokens": len(encoded.input_ids),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="T-045 Local Cloudflare/clef-27B Native Joint-Schema HTTP Server")
    ap.add_argument("--model-dir", default=DEFAULT_MODEL_DIRS["cloudflare-clef-27b"])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18100)
    args = ap.parse_args()

    t_load0 = time.perf_counter()
    print(f"[T045-CLEF-SERVER] Loading cloudflare-clef-27b from {args.model_dir} ...", flush=True)
    adapter = Clef27BNativeServerAdapter(args.model_dir)
    load_s = round(time.perf_counter() - t_load0, 2)
    print(
        f"[T045-CLEF-SERVER] Ready in {load_s}s | mem_gb={_gpu_mem_gb()} | "
        f"listening on http://{args.host}:{args.port}",
        flush=True,
    )

    infer_lock = threading.Lock()
    stats = {
        "requests_ok": 0,
        "requests_batch_ok": 0,
        "questions_batch_ok": 0,
        "requests_err": 0,
        "total_infer_ms": 0.0,
    }

    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *msg_args: Any) -> None:
            return

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            if self.path.rstrip("/") == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "server_version": "t045-clef-joint-schema-v1",
                        "model_slug": adapter.model_slug,
                        "model_family": adapter.model_family,
                        "native_format_version": adapter.native_format_version,
                        "supports_decide_batch": True,
                        "precision": adapter.precision,
                        "gpu_mem_gb": _gpu_mem_gb(),
                        "load_seconds": load_s,
                        "stats": dict(stats),
                    },
                )
                return
            self._send_json(404, {"status": "error", "error": "not_found"})

        def do_POST(self) -> None:
            path = self.path.rstrip("/")
            if path not in ("/v1/decide", "/v1/decide_batch"):
                self._send_json(404, {"status": "error", "error": "not_found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                req_slug = body.get("model_slug")
                if req_slug and req_slug != adapter.model_slug:
                    self._send_json(
                        400,
                        {
                            "status": "error",
                            "error": f"model_slug_mismatch: server={adapter.model_slug} req={req_slug}",
                        },
                    )
                    return

                if path == "/v1/decide":
                    t_arrive = time.perf_counter()
                    with infer_lock:
                        queue_wait_ms = round((time.perf_counter() - t_arrive) * 1000.0, 2)
                        t0 = time.perf_counter()
                        out = adapter.decide(
                            state_text=str(body["state_text"]),
                            question_id=str(body.get("question_id") or "decision"),
                            instructions=str(body["instructions"]),
                            criteria=body["criteria"],
                            capture_wire=bool(body.get("capture_wire", False)),
                        )
                        lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    probs = out["probabilities"]
                    keys = list(body["criteria"].keys())
                    best_k = max(range(len(keys)), key=lambda i: (float(probs[keys[i]]), -i))
                    stats["requests_ok"] += 1
                    stats["total_infer_ms"] += lat_ms
                    self._send_json(
                        200,
                        {
                            "status": "ok",
                            "model_slug": adapter.model_slug,
                            "model_family": adapter.model_family,
                            "question_id": str(body.get("question_id") or "decision"),
                            "choice": keys[best_k],
                            "probabilities": probs,
                            "raw_logits": out.get("raw_logits"),
                            "native_wire": out.get("native_wire"),
                            "latency_ms": lat_ms,
                            "queue_wait_ms": queue_wait_ms,
                        },
                    )
                    return

                # /v1/decide_batch
                t_arrive = time.perf_counter()
                with infer_lock:
                    queue_wait_ms = round((time.perf_counter() - t_arrive) * 1000.0, 2)
                    t0 = time.perf_counter()
                    bout = clef_decide_batch(
                        adapter,
                        state_text=str(body["state_text"]),
                        questions=body["questions"],
                        capture_wire=bool(body.get("capture_wire", False)),
                    )
                    lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                stats["requests_batch_ok"] += 1
                stats["questions_batch_ok"] += len(bout["results"])
                stats["total_infer_ms"] += lat_ms
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "model_slug": adapter.model_slug,
                        "model_family": adapter.model_family,
                        "native_input_tokens": bout["native_input_tokens"],
                        "results": bout["results"],
                        "latency_ms": lat_ms,
                        "queue_wait_ms": queue_wait_ms,
                    },
                )
            except Exception as exc:
                stats["requests_err"] += 1
                self._send_json(
                    500,
                    {
                        "status": "error",
                        "error": f"{type(exc).__name__}: {exc}",
                        "traceback": traceback.format_exc()[-1000:],
                    },
                )

    server = ThreadingHTTPServer((args.host, args.port), _Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
