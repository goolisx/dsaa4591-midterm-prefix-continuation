"""Persistent local GPU HTTP Decision Server for Stage 2 (T-036).

Hosts one of the three user-selected native open-weight Decision Models using its
EXACT official native package, lossless BF16 precision, and native input formatter:
1. `cloudflare-clef-27b` (Primary, Host B 2x RTX 5090, `FLA_CACHE_MODE=full`):
   Uses `joint_schema_model.encode_record` + `ClefModel` + `JointSchemaHead`.
2. `pplx-decider-flash-v1.3` (Fast/Lightweight, Host B GPU 0, BF16):
   Uses `pplx_decider.Decider.from_pretrained(..., mode="separate", locate=False)`.
3. `torchcast-decision-31b` (Secondary Cross-Arch, Host A 2x RTX 5090, BF16 + CPU embed_tokens):
   Uses `torchcast_decision` `TorchcastDecision` (`hybrid_bidir_global` + `torchcast_gemma4_v1`).

Exposes:
- `GET /health` -> model metadata, precision, GPU memory stats
- `POST /v1/decide` -> native forward pass returning `{status, choice, probabilities, raw_logits, latency_ms, native_wire?}`
"""

from __future__ import annotations

import argparse
import gc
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


DEFAULT_MODEL_DIRS: dict[str, str] = {
    "cloudflare-clef-27b": "./models/models_t035/Cloudflare__clef",
    "pplx-decider-flash-v1.3": "./models/models_t035/perplexity-ai__pplx-decider-flash-v1.3",
    "torchcast-decision-31b": "./models/models_t035/torchcast-ai__torchcast-decision-31b",
}


def _move_tree(obj: Any, device: torch.device) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj if obj.device == device else obj.to(device)
    if isinstance(obj, tuple):
        return tuple(_move_tree(x, device) for x in obj)
    if isinstance(obj, list):
        return [_move_tree(x, device) for x in obj]
    if isinstance(obj, dict):
        return {k: _move_tree(v, device) for k, v in obj.items()}
    return obj


def _attach_layer_device_hooks(
    layers: Sequence[torch.nn.Module],
    split_idx: int,
    dev1: torch.device,
) -> None:
    def _pre_hook(_mod: torch.nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]):
        return _move_tree(args, dev1), _move_tree(kwargs, dev1)

    for layer in layers[split_idx:]:
        layer.register_forward_pre_hook(_pre_hook, with_kwargs=True)


def _gpu_mem_gb() -> list[float]:
    if not torch.cuda.is_available():
        return []
    return [round(torch.cuda.memory_allocated(i) / (1024**3), 2) for i in range(torch.cuda.device_count())]


class Clef27BNativeServerAdapter:
    model_slug = "cloudflare-clef-27b"
    model_family = "clef"
    native_format_version = "cloudflare_clef_joint_schema_v1"
    precision = "bf16"

    def __init__(self, model_dir: str) -> None:
        if os.environ.get("FLA_CACHE_MODE", "").lower() != "full":
            os.environ["FLA_CACHE_MODE"] = "full"
        sys.path.insert(0, model_dir)
        from joint_schema_model import ClefModel, JointSchemaHead, collate_records, encode_record  # type: ignore
        from safetensors.torch import load_file
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

        self.encode_record = encode_record
        self.collate_records = collate_records
        dev0, dev1 = torch.device("cuda:0"), torch.device("cuda:1")
        backbone = Qwen3_5ForConditionalGeneration.from_pretrained(
            model_dir, dtype=torch.bfloat16, device_map={"": "cpu"}
        )
        backbone.config.use_cache = False
        if hasattr(backbone.model, "visual"):
            backbone.model.visual = None
        lm = backbone.model.language_model
        split = len(lm.layers) // 2
        lm.embed_tokens.to(dev0)
        lm.rotary_emb.to(dev0)
        for i, layer in enumerate(lm.layers):
            layer.to(dev0 if i < split else dev1)
        lm.norm.to(dev1)
        backbone.lm_head.to(dev1)
        _attach_layer_device_hooks(lm.layers, split, dev1)

        head_cfg = json.loads((Path(model_dir) / "joint_head_config.json").read_text(encoding="utf-8"))
        head = JointSchemaHead(**head_cfg)
        head.load_state_dict(load_file(str(Path(model_dir) / "joint_head.safetensors")), strict=True)
        head = head.to(device=dev1, dtype=torch.bfloat16)
        self.processor = AutoProcessor.from_pretrained(model_dir)

        model = ClefModel(backbone, head).eval()

        def _sharded_forward(batch: dict[str, Any]):
            base_model = model.language_model.get_base_model() if hasattr(model.language_model, "get_base_model") else model.language_model
            text_model = base_model.model.language_model
            outputs = text_model(
                input_ids=batch["input_ids"].to(dev0),
                attention_mask=batch["attention_mask"].to(dev0),
                use_cache=False,
                return_dict=True,
            )
            return model.head(
                outputs.last_hidden_state,
                batch["input_ids"].to(dev1),
                batch["attention_mask"].to(dev1),
                batch["records"],
                base_model.get_output_embeddings().weight,
            )

        model.forward = _sharded_forward  # type: ignore[method-assign]
        gc.collect()
        torch.cuda.empty_cache()
        self.model = model
        self.input_device = dev0

    def decide(
        self,
        *,
        state_text: str,
        question_id: str,
        instructions: str,
        criteria: Mapping[str, str],
        capture_wire: bool = False,
    ) -> dict[str, Any]:
        rec = {
            "state": state_text,
            "questions": {
                question_id: {
                    "type": "choice",
                    "instructions": instructions,
                    "criteria": dict(criteria),
                }
            },
        }
        encoded = self.encode_record(self.processor.tokenizer, rec, max_length=16384, processor=self.processor)
        batch = self.collate_records([encoded], self.processor.tokenizer.pad_token_id, self.input_device)
        with torch.inference_mode():
            logits_list = self.model(batch)[0]
        q_enc = encoded.questions[0]
        q_logits = logits_list[0].float()
        probs = q_logits.softmax(-1).cpu().tolist()
        prob_map = {str(oid): float(p) for oid, p in zip(q_enc.option_ids, probs)}
        raw_logits = {str(oid): float(v) for oid, v in zip(q_enc.option_ids, q_logits.cpu().tolist())}
        native_wire = None
        if capture_wire:
            decoded_full = self.processor.tokenizer.decode(list(encoded.input_ids), skip_special_tokens=False)
            native_wire = {
                "native_format_version": self.native_format_version,
                "native_input_tokens": len(encoded.input_ids),
                "native_option_order": list(q_enc.option_ids),
                "native_wire_head": decoded_full[:900],
                "native_wire_tail": decoded_full[-900:],
                "fla_cache_mode": os.environ.get("FLA_CACHE_MODE"),
            }
        return {"probabilities": prob_map, "raw_logits": raw_logits, "native_wire": native_wire}


class PplxFlashNativeServerAdapter:
    model_slug = "pplx-decider-flash-v1.3"
    model_family = "pplx"
    native_format_version = "pplx_decider_separate_v1.3"
    precision = "bf16"

    def __init__(self, model_dir: str, gpu_index: int = 0) -> None:
        src_path = str(Path(model_dir) / "source" / "src")
        sys.path.insert(0, src_path)
        from pplx_decider import Decider  # type: ignore

        self.decider = Decider.from_pretrained(model_dir, device=f"cuda:{gpu_index}", mode="separate", locate=False)

    def decide(
        self,
        *,
        state_text: str,
        question_id: str,
        instructions: str,
        criteria: Mapping[str, str],
        capture_wire: bool = False,
    ) -> dict[str, Any]:
        req = {
            "state": state_text,
            "questions": {
                question_id: {
                    "type": "choice",
                    "instructions": instructions,
                    "criteria": dict(criteria),
                }
            },
        }
        resp = self.decider.decide(req)
        ans = resp["answers"][question_id]
        prob_map = {str(k): float(v) for k, v in ans["probabilities"].items()}
        native_wire = None
        if capture_wire:
            chunks = self.decider.encoder.plan(req, getattr(self.decider, "max_length", None), mode="separate")
            tok_len = sum(int(c.length) for c in chunks)
            tok_obj = getattr(self.decider.encoder, "tokenizer", None) or self.decider.encoder.processor.tokenizer
            decoded_first = tok_obj.decode(chunks[0].input_ids.tolist(), skip_special_tokens=False) if chunks else ""
            native_wire = {
                "native_format_version": self.native_format_version,
                "native_input_tokens": tok_len,
                "native_chunks": len(chunks),
                "native_option_order": list(criteria.keys()),
                "native_wire_head": decoded_first[:900],
                "native_wire_tail": decoded_first[-900:],
            }
        return {"probabilities": prob_map, "raw_logits": None, "native_wire": native_wire}


class Torchcast31BNativeServerAdapter:
    model_slug = "torchcast-decision-31b"
    model_family = "torchcast"
    native_format_version = "torchcast_gemma4_v1"
    precision = "bf16"

    def __init__(self, model_dir: str) -> None:
        sys.path.insert(0, model_dir)
        import transformers
        from torchcast_decision import attention as A, prompt as P, request as R  # type: ignore
        from torchcast_decision.model import ATTENTION_MODE, TorchcastDecision, padded_length  # type: ignore

        self._P = P
        self._R = R
        dev0, dev1 = torch.device("cuda:0"), torch.device("cuda:1")
        cfg = json.loads((Path(model_dir) / "decision_config.json").read_text(encoding="utf-8"))
        if cfg.get("attention_mode") != ATTENTION_MODE:
            raise ValueError(f"Unexpected attention_mode: {cfg.get('attention_mode')}")

        tc = object.__new__(TorchcastDecision)
        tc.tok = transformers.AutoTokenizer.from_pretrained(model_dir)
        tc.letters = P.check_tokenizer(tc.tok)
        if tc.letters != cfg["letter_token_ids"]:
            raise ValueError("tokenizer letter ids differ from decision_config.json")
        tc.temperature = {k: float(v) for k, v in cfg["temperature_by_type"].items()}
        tc.noul_floor = float(cfg.get("noul_floor", 0.0))
        wide = cfg.get("wide_choice", {})
        tc.group, tc.keep, tc.residual = wide.get("group", 25), wide.get("keep", 3), wide.get("residual", 1e-3)
        tc.release_date = cfg.get("release_date")
        tc.device = dev0

        mcfg = transformers.AutoConfig.from_pretrained(model_dir)
        full = getattr(transformers, mcfg.architectures[0]).from_pretrained(
            model_dir, dtype=torch.bfloat16, device_map={"": "cpu"}
        )
        body = getattr(full.model, "language_model", full.model).eval()
        out_rows = full.get_output_embeddings().weight.detach()
        letter_rows = out_rows.index_select(0, torch.tensor(tc.letters, device=out_rows.device)).float().to(dev1)
        tc.softcap = getattr(mcfg.get_text_config(), "final_logit_softcapping", None)
        del full, out_rows
        gc.collect()

        A.enable(body)
        n_layers = len(body.layers)
        split = n_layers // 2
        body.embed_tokens.to(torch.device("cpu"))
        if hasattr(body, "rotary_emb"):
            body.rotary_emb.to(dev0)
        if hasattr(body, "rotary_emb_local"):
            body.rotary_emb_local.to(dev0)
        for i, layer in enumerate(body.layers):
            layer.to(dev0 if i < split else dev1)
        body.norm.to(dev1)
        _attach_layer_device_hooks(body.layers, split, dev1)

        tc.body = body.requires_grad_(False).eval()
        tc.letter_rows = letter_rows
        tc.pad = tc.tok.pad_token_id if tc.tok.pad_token_id is not None else 0
        tc.max_length = P.CUT_LEN
        tc.max_batch_tokens = 16384
        tc.sliding_kernel = "sdpa"
        tc.graphs, tc._graph_pool, tc.force_eager = {}, None, True

        @torch.no_grad()
        def _sharded_letter_logits(questions):
            prompts = [P.render_ids(q, tc.tok, max_length=tc.max_length) for q in questions]
            result, total = [None] * len(questions), 0
            for i, p_ids in enumerate(prompts):
                L = padded_length(len(p_ids))
                ids = torch.full((1, L), tc.pad, dtype=torch.long)
                ids[0, : len(p_ids)] = torch.tensor(p_ids)
                total += len(p_ids)
                masks = A.mask_mapping([len(p_ids)], L, dev0)
                emb = tc.body.embed_tokens(ids).to(dev0)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    hidden = tc.body(inputs_embeds=emb, attention_mask=masks, use_cache=False).last_hidden_state
                last = hidden[0, len(p_ids) - 1]
                z = last.float() @ tc.letter_rows.T
                if tc.softcap:
                    z = tc.softcap * torch.tanh(z / tc.softcap)
                result[i] = z[: len(questions[i].options)].cpu()
            return result, total

        tc.letter_logits = _sharded_letter_logits  # type: ignore[method-assign]
        torch.cuda.empty_cache()
        self.tc = tc

    def decide(
        self,
        *,
        state_text: str,
        question_id: str,
        instructions: str,
        criteria: Mapping[str, str],
        capture_wire: bool = False,
    ) -> dict[str, Any]:
        req_q = {
            question_id: {
                "type": "choice",
                "instructions": instructions,
                "criteria": dict(criteria),
            }
        }
        answers, usage = self.tc.decide(state_text, req_q)
        ans = answers[question_id]
        prob_map = {str(k): float(v) for k, v in ans["probabilities"].items()}
        native_wire = None
        if capture_wire:
            parsed_q = self._R.parse(state_text, req_q[question_id])
            rendered_txt = self._P.text(parsed_q)
            native_wire = {
                "native_format_version": self.native_format_version,
                "native_input_tokens": int(usage.get("input_tokens", 0)) if isinstance(usage, dict) else 0,
                "native_option_order": list(criteria.keys()),
                "native_option_lines_sample": self._P.option_lines(parsed_q)[:6],
                "native_wire_head": rendered_txt[:900],
                "native_wire_tail": rendered_txt[-900:],
            }
        return {"probabilities": prob_map, "raw_logits": None, "native_wire": native_wire}


def load_server_adapter(model_slug: str, model_dir: str, gpu_index: int = 0) -> Any:
    if model_slug == "cloudflare-clef-27b":
        return Clef27BNativeServerAdapter(model_dir)
    if model_slug == "pplx-decider-flash-v1.3":
        return PplxFlashNativeServerAdapter(model_dir, gpu_index=gpu_index)
    if model_slug == "torchcast-decision-31b":
        return Torchcast31BNativeServerAdapter(model_dir)
    raise ValueError(f"Unsupported model_slug: {model_slug!r}")


def main() -> int:
    ap = argparse.ArgumentParser(description="T-036 Local Native Decision Model HTTP Server")
    ap.add_argument("--model-slug", required=True, choices=sorted(DEFAULT_MODEL_DIRS.keys()))
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18100)
    ap.add_argument("--gpu-index", type=int, default=0, help="GPU index for single-GPU models (pplx-flash)")
    args = ap.parse_args()

    model_dir = args.model_dir or DEFAULT_MODEL_DIRS[args.model_slug]
    t_load0 = time.perf_counter()
    print(f"[T036-SERVER] Loading {args.model_slug} from {model_dir} ...", flush=True)
    adapter = load_server_adapter(args.model_slug, model_dir, gpu_index=args.gpu_index)
    load_s = round(time.perf_counter() - t_load0, 2)
    print(f"[T036-SERVER] Ready in {load_s}s | mem_gb={_gpu_mem_gb()} | listening on http://{args.host}:{args.port}", flush=True)

    infer_lock = threading.Lock()
    stats = {"requests_ok": 0, "requests_err": 0, "total_infer_ms": 0.0}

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
                        "model_slug": adapter.model_slug,
                        "model_family": adapter.model_family,
                        "native_format_version": adapter.native_format_version,
                        "precision": adapter.precision,
                        "gpu_mem_gb": _gpu_mem_gb(),
                        "load_seconds": load_s,
                        "stats": dict(stats),
                    },
                )
                return
            self._send_json(404, {"status": "error", "error": "not_found"})

        def do_POST(self) -> None:
            if self.path.rstrip("/") != "/v1/decide":
                self._send_json(404, {"status": "error", "error": "not_found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                req_slug = body.get("model_slug")
                if req_slug and req_slug != adapter.model_slug:
                    self._send_json(
                        400,
                        {"status": "error", "error": f"model_slug_mismatch: server={adapter.model_slug} req={req_slug}"},
                    )
                    return
                t0 = time.perf_counter()
                with infer_lock:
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
                        "choice": keys[best_k],
                        "probabilities": probs,
                        "raw_logits": out.get("raw_logits"),
                        "native_wire": out.get("native_wire"),
                        "latency_ms": lat_ms,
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
