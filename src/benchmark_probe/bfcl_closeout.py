"""Durable observation and scoring of the pinned BFCL loop, without replay.

Instrumentation only inserts observation calls. The upstream turn/step budget,
model outputs, executor and official checker are unchanged. Reference answers
are opened only after inference has returned or raised.
"""
from __future__ import annotations
import ast
from copy import deepcopy
import hashlib
import os
from pathlib import Path
from types import MethodType

from benchmark_probe import bfcl_probe as old

POLICY = "official-turns-durable-v1"
BASE_SHA256 = "5ac4bdd139a7fe15cb9ee6cd75735ec27f9b25478ff3d82d2ea5208d832969e4"


def checkpoint_statement(phase):
    return ast.parse(f'self._capture_fc(locals(), {phase!r})').body[0]


def instrument(original, path):
    """Keep every upstream statement; add checkpoints at verified boundaries."""
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != BASE_SHA256:
        raise ValueError("bfcl_closeout_unrecognized_upstream")
    cls = next(n for n in ast.parse(raw).body if isinstance(n, ast.ClassDef) and n.name == "BaseHandler")
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "inference_multi_turn_FC")
    fn.decorator_list = []
    class Observe(ast.NodeTransformer):
        queries = feedback = 0
        def visit_Assign(self, node):
            if isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Attribute) and node.value.func.attr == "_query_FC":
                self.queries += 1
                return [checkpoint_statement("before_query"), node]
            return self.generic_visit(node)
        def visit_AugAssign(self, node):
            if isinstance(node.target, ast.Name) and node.target.id == "count":
                self.feedback += 1
                return [node, checkpoint_statement("after_tool")]
            return node
    observe = Observe()
    fn = observe.visit(fn)
    if (observe.queries, observe.feedback) != (1, 1):
        raise ValueError("bfcl_closeout_boundaries_changed")
    fn.body = [ast.Try(body=fn.body, handlers=[], orelse=[], finalbody=[checkpoint_statement("final")])]
    module = ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[]))
    ns = dict(original.__globals__)
    exec(compile(module, str(path), "exec"), ns)
    return ns[fn.name]


def snapshot(values, phase):
    """Copy actual outputs and current state, never invent a missing action."""
    if "all_model_response" not in values:
        return None
    result = deepcopy(values["all_model_response"])
    metadata = {"inference_log": deepcopy(values["all_inference_log"])}
    incomplete = values.get("turn_idx", -1) >= len(result)
    if incomplete:
        result.append(deepcopy(values.get("current_turn_response", [])))
        metadata["inference_log"].append(deepcopy(values.get("current_turn_inference_log", {})))
    for target, total, current in (
        ("input_token_count", "total_input_token_count", "current_turn_input_token_count"),
        ("output_token_count", "total_output_token_count", "current_turn_output_token_count"),
        ("latency", "total_latency", "current_turn_latency"),
        ("reasoning_content", "all_reasoning_content", "current_turn_reasoning_content"),
    ):
        rows = deepcopy(values.get(total, []))
        if incomplete:
            rows.append(deepcopy(values.get(current, [])))
        metadata[target] = rows
    state = {name: {k: deepcopy(v) for k, v in vars(instance).items() if not k.startswith("_")}
             for name, instance in values.get("involved_instances", {}).items()}
    return dict(policy=POLICY, phase=phase, id=values.get("test_entry_id"),
                result=result, metadata=metadata, state=state,
                messages=deepcopy(values.get("inference_data", {}).get("message", [])),
                turn_index=values.get("turn_idx"), completed_turns=len(values["all_model_response"]),
                force_quit=values.get("force_quit", False), reference_opened=False,
                upstream_base_sha256=BASE_SHA256)


def install(handler, upstream, output, record):
    from bfcl_eval.utils import make_json_serializable
    path = old.root_path(upstream) / "bfcl_eval/model_handler/base_handler.py"
    original = handler.inference_multi_turn_FC
    function = instrument(original, path)
    handler.closeout = None
    handler.closeout_errors = []

    def capture(self, values, phase):
        try:
            packet = snapshot(values, phase)
            if packet is None:
                return
            # Bind immediate feedback with the same position/message identity as
            # the next-query observer. The latter then becomes a dedup fallback.
            for position, message in enumerate(packet["messages"]):
                if message.get("role") == "tool":
                    from benchmark_probe.on_demand import digest
                    identity = digest({"position": position, "message": message})
                    if identity not in self.tool_feedback:
                        record("bfcl_tool_feedback", dict(outer_request_index=self.calls,
                            message=deepcopy(message), message_sha256=digest(message),
                            capture_phase=phase))
                        self.tool_feedback.add(identity)
            packet["outer_requests"] = self.calls
            self.closeout = make_json_serializable(packet)
            old.save(Path(output) / "checkpoint.private.json", self.closeout, sort_keys=False)
            fd = os.open(output, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        except Exception as exc:
            # Preserve the original model/transport exception on the final path.
            # An observer failure at an active boundary stops only this task.
            self.closeout_errors.append(type(exc).__name__)
            if phase != "final":
                raise
    handler._capture_fc = MethodType(capture, handler)
    handler.inference_multi_turn_FC = MethodType(function, handler)


def score_interrupted(handler, scorer, entry, load_truth, serializable, output,
                      summary, evidence, record):
    """Supplemental official score; interruption can never become task success."""
    packet = getattr(handler, "closeout", None)
    summary["closeout_errors"] = list(getattr(handler, "closeout_errors", []))
    if not packet or entry is None or summary["closeout_errors"]:
        summary["unscored_reason"] = "incomplete_closeout_evidence"
        return
    try:
        result, metadata = packet["result"], packet["metadata"]
        old.save(Path(output) / "inference.private.json", serializable(dict(
            id=entry["id"], result=result, **metadata, execution_complete=False,
            termination_reason=summary["termination_reason"])), sort_keys=False)
        evidence.official_metadata(metadata)
        # No inferred response, request retry or live tool replay. The official
        # checker evaluates the saved partial output in its own fresh state.
        truth = next(e for e in load_truth(old.CATEGORY) if e["id"] == entry["id"])
        score = scorer(handler, entry["id"], result, truth["ground_truth"], deepcopy(entry),
                       handler.model_name_underline_replaced, old.CATEGORY)
        if not isinstance(score, dict) or type(score.get("valid")) is not bool:
            raise ValueError("bfcl_closeout_official_score_not_boolean")
        old.save(Path(output) / "score.private.json", serializable(score), sort_keys=False)
        summary.update(status="interrupted_scored", official_scored=True,
                       official_valid=score["valid"], score_scope="partial_output_supplemental",
                       task_success=False, execution_complete=False)
        record("bfcl_interrupted_official_score", dict(valid=score["valid"],
            termination_reason=summary["termination_reason"], task_success=False))
    except Exception as exc:
        summary["unscored_reason"] = "official_closeout_failed"
        summary["closeout_score_error"] = type(exc).__name__
        old.save(Path(output) / "closeout-error.private.json", dict(type=type(exc).__name__))
