"""vLLM Method 1A baseline runner for T-035 (QuantTrio/Qwen3.5-27B-AWQ & Qwen/Qwen3.5-4B).

Strictly implements approved_design_spec.md §2.1 & §2.2:
- Feeds the exact same clean-formatted `state`, `instructions`, and `criteria` as all
  native Decision Models.
- Uses Method 1A single-token logprob readout (`K <= 20` single call; `K > 20` shared-anchor
  chunked relative logprobs across chunks of 19, matching m05_vllm_client.py).
- Zero silent fallback: any HTTP, schema, or non-finite error returns `status="error"`.
- Deterministic tie-breaking by first option index.
- Supports concurrent worker pool + `--dump-wire` for S2.5 whitebox runtime capture.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import math
import string
import sys
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any, Mapping, Sequence

# 62 single-char ASCII option labels: A..Z (26), a..z (26), 0..9 (10)
ASCII_OPTION_LABELS: tuple[str, ...] = tuple(string.ascii_uppercase + string.ascii_lowercase + string.digits)


def softmax_logits(logits: Sequence[float]) -> list[float]:
    if len(logits) < 2:
        raise ValueError(f"Need >= 2 logits, got {len(logits)}")
    vals = [float(x) for x in logits]
    if not all(math.isfinite(x) for x in vals):
        raise ValueError("Non-finite logit detected")
    m = max(vals)
    exps = [math.exp(x - m) for x in vals]
    z = sum(exps)
    if not (math.isfinite(z) and z > 0.0):
        raise ValueError("Invalid softmax normalizer")
    return [e / z for e in exps]


def build_method1a_prompt(state: str, question: Mapping[str, Any]) -> tuple[str, list[str], list[str]]:
    """Build exact Method 1A prompt from clean `state` and `question`."""
    criteria: Mapping[str, str] = question["criteria"]
    keys = list(criteria.keys())
    k = len(keys)
    if k < 2 or k > len(ASCII_OPTION_LABELS):
        raise ValueError(f"Unsupported option count K={k} (must be 2..{len(ASCII_OPTION_LABELS)})")
    labels = list(ASCII_OPTION_LABELS[:k])
    menu_lines = []
    for lbl, key in zip(labels, keys):
        desc = str(criteria[key] or "").strip()
        if desc:
            menu_lines.append(f"[{lbl}] {key}: {desc}")
        else:
            menu_lines.append(f"[{lbl}] {key}")
    prompt = (
        f"{state}\n\n"
        f"### Decision Question\n"
        f"{str(question['instructions']).strip()}\n\n"
        f"### Allowed Options\n"
        + "\n".join(menu_lines)
        + f"\n\nSelect the single best option label ({labels[0]}..{labels[-1]}). "
        f"Output ONLY the single option label character:"
    )
    return prompt, keys, labels


class ThreadLocalVLLMClient:
    """Thread-safe HTTP keep-alive client pool for vLLM OpenAI endpoints."""

    def __init__(self, endpoints: Sequence[str], model_id: str, timeout_s: float = 120.0) -> None:
        self.endpoints = [e.rstrip("/") for e in endpoints]
        self.model_id = model_id
        self.timeout_s = timeout_s
        self._local = threading.local()
        self._rr_lock = threading.Lock()
        self._rr = 0

    def _pick_endpoint(self) -> str:
        with self._rr_lock:
            ep = self.endpoints[self._rr % len(self.endpoints)]
            self._rr += 1
            return ep

    def _post_chat(self, ep: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        parsed = urllib.parse.urlparse(ep)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json", "Connection": "keep-alive"}
        conns: dict[str, http.client.HTTPConnection] = getattr(self._local, "conns", None)
        if conns is None:
            conns = {}
            self._local.conns = conns
        for attempt in range(2):
            conn = conns.get(ep)
            if conn is None:
                conn = http.client.HTTPConnection(host, port, timeout=self.timeout_s)
                conns[ep] = conn
            try:
                conn.request("POST", "/v1/chat/completions", body=body, headers=headers)
                resp = conn.getresponse()
                raw = resp.read()
                if resp.status != 200:
                    raise RuntimeError(f"HTTP {resp.status}: {raw[:300].decode('utf-8', errors='replace')}")
                return json.loads(raw.decode("utf-8"))
            except Exception:
                try:
                    conn.close()
                except Exception:
                    pass
                conns.pop(ep, None)
                if attempt == 1:
                    raise
        raise RuntimeError("unreachable")

    def score_item(
        self,
        item: Mapping[str, Any],
        *,
        capture_wire: bool = False,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        ep = self._pick_endpoint()
        wire_requests: list[dict[str, Any]] = []
        try:
            prompt, keys, labels = build_method1a_prompt(item["state"], item["question"])

            def _score_subset(subset: list[str]) -> dict[str, float]:
                payload = {
                    "model": self.model_id,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 1,
                    "temperature": 0.0,
                    "logprobs": True,
                    "top_logprobs": len(subset),
                    "chat_template_kwargs": {"enable_thinking": False},
                    "structured_outputs": {"choice": subset},
                }
                if capture_wire:
                    wire_requests.append(payload)
                resp = self._post_chat(ep, payload)
                lp_items = (
                    ((resp["choices"][0].get("logprobs") or {}).get("content") or [{}])[0].get("top_logprobs")
                    or []
                )
                found: dict[str, float] = {}
                for entry in lp_items:
                    tk = str(entry.get("token") or "")
                    if tk in subset and tk not in found:
                        val = float(entry["logprob"])
                        if math.isfinite(val):
                            found[tk] = val
                if not found:
                    raise RuntimeError("EMPTY_TOP_LOGPROBS")
                floor_lp = min(found.values()) - 12.0
                return {s: found.get(s, floor_lp) for s in subset}

            if len(labels) <= 20:
                raw_lp = _score_subset(labels)
            else:
                anchor = labels[0]
                raw_lp = {anchor: 0.0}
                rest = labels[1:]
                for pos in range(0, len(rest), 19):
                    chunk = [anchor, *rest[pos : pos + 19]]
                    sub_lp = _score_subset(chunk)
                    base_lp = sub_lp[anchor]
                    for tk in chunk[1:]:
                        raw_lp[tk] = sub_lp[tk] - base_lp

            logit_vec = [raw_lp[lbl] for lbl in labels]
            probs_vec = softmax_logits(logit_vec)
            probs_map = {k: p for k, p in zip(keys, probs_vec)}
            # Deterministic tie-break: first index reaching max probability
            best_idx = max(range(len(keys)), key=lambda i: (probs_vec[i], -i))
            latency_ms = (time.perf_counter() - t0) * 1000.0
            rec: dict[str, Any] = {
                "item_id": item["item_id"],
                "exam": item["exam"],
                "env": item["env"],
                "status": "ok",
                "choice": keys[best_idx],
                "probabilities": probs_map,
                "raw_logits": {k: float(v) for k, v in zip(keys, logit_vec)},
                "latency_ms": round(latency_ms, 3),
                "endpoint": ep,
            }
            if capture_wire:
                rec["wire_requests"] = wire_requests
            return rec
        except Exception as exc:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            rec = {
                "item_id": item["item_id"],
                "exam": item["exam"],
                "env": item["env"],
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
                "latency_ms": round(latency_ms, 3),
                "endpoint": ep,
            }
            if capture_wire:
                rec["wire_requests"] = wire_requests
            return rec


def run_eval(args: argparse.Namespace) -> dict[str, Any]:
    dataset_path = Path(args.dataset)
    items = [json.loads(l) for l in dataset_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.item_ids:
        want = set(args.item_ids.split(","))
        items = [x for x in items if x["item_id"] in want]
    if args.limit > 0:
        items = items[: args.limit]

    endpoints = [e.strip() for e in args.endpoints.split(",") if e.strip()]
    client = ThreadLocalVLLMClient(endpoints=endpoints, model_id=args.model_id, timeout_s=args.timeout_s)

    t_start = time.perf_counter()
    results: list[dict[str, Any]] = [None] * len(items)  # type: ignore[list-item]
    capture_wire = bool(args.dump_wire)

    if args.concurrency <= 1:
        for i, it in enumerate(items):
            results[i] = client.score_item(it, capture_wire=capture_wire)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futs = {
                pool.submit(client.score_item, it, capture_wire=capture_wire): i
                for i, it in enumerate(items)
            }
            done_cnt = 0
            for fut in concurrent.futures.as_completed(futs):
                i = futs[fut]
                results[i] = fut.result()
                done_cnt += 1
                if done_cnt % 100 == 0 or done_cnt == len(items):
                    el = time.perf_counter() - t_start
                    print(
                        f"[{args.slug}] {done_cnt}/{len(items)} done in {el:.1f}s "
                        f"({done_cnt / max(el, 1e-6):.1f} items/s)",
                        flush=True,
                    )

    wall_s = time.perf_counter() - t_start
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wire_dump: list[dict[str, Any]] = []
    with out_path.open("w", encoding="utf-8") as f:
        for r in results:
            if capture_wire and "wire_requests" in r:
                wire_dump.append({"item_id": r["item_id"], "wire_requests": r.pop("wire_requests"), "result": r})
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    if args.dump_wire:
        Path(args.dump_wire).parent.mkdir(parents=True, exist_ok=True)
        Path(args.dump_wire).write_text(json.dumps(wire_dump, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    ok_n = sum(1 for r in results if r["status"] == "ok")
    err_n = len(results) - ok_n
    lats = sorted(r["latency_ms"] for r in results if r["status"] == "ok")
    meta = {
        "slug": args.slug,
        "model_id": args.model_id,
        "backend": "vllm_method1a",
        "precision": args.precision,
        "endpoints": endpoints,
        "concurrency": args.concurrency,
        "total_items": len(results),
        "ok_items": ok_n,
        "error_items": err_n,
        "wall_seconds": round(wall_s, 3),
        "items_per_sec": round(len(results) / max(wall_s, 1e-6), 3),
        "latency_ms_p50": round(lats[len(lats) // 2], 2) if lats else None,
        "latency_ms_p95": round(lats[int(len(lats) * 0.95)], 2) if lats else None,
        "peak_vram_gib": None,
        "output_jsonl": str(out_path),
    }
    meta_path = out_path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description="T-035 vLLM Method 1A baseline runner")
    ap.add_argument("--slug", required=True)
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--endpoints", required=True, help="Comma-separated base URLs")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--precision", default="awq_int4")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--timeout-s", type=float, default=120.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--item-ids", default="")
    ap.add_argument("--dump-wire", default="")
    args = ap.parse_args()
    meta = run_eval(args)
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
