"""SWE opt-in for client-managed context and the pinned Miles session-v2 hooks.

A records session holds one growing root-to-leaf token stream. A fork copies
only the parent's prefix. Nodes store (session, end) instead of duplicate token
snapshots at every turn. We only call the Miles tree's message-based attachment
and commit methods. The picker reads token IDs from the completed leaf samples.
"""
from __future__ import annotations

import asyncio
import copy
import json
import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from yeto.rl.agentic import HarnessConfigError, TokenAlignmentError
from yeto.rl.agentic.finish import CompactionSegment
from yeto.rl.engine.sampler_engine import returns_routed_experts
from yeto.rl.harness.chat_templates import TemplateError

from .core import TrajectoryInvalid
from .proxy import (
    CURRENT_TRAJECTORY,
    KEEPALIVE_S,
    RecordsProxy,
    TrajectoryForbidden,
    chat_tools,
)
from .recorder import ProxyTokenRecorder, _sample_turns
from .records import RecordsMismatch
from .translate import (
    UnsupportedShape,
    chat_to_messages,
    messages_to_messages,
    responses_to_messages,
)


def _hooks():
    from miles.rollout.session.v2.picker_hub import drop_same_prompt_retries
    from miles.rollout.session.v2.postprocessor_hub import default_postprocess
    from miles.rollout.session.v2.tree_trajectory import SessionTree
    from miles.utils.chat_template_utils.message_matcher_hub import (
        loose_tool_call_message_matches,
    )

    return SimpleNamespace(tree=SessionTree, pick=drop_same_prompt_retries, post=default_postprocess,
                           match=loose_tool_call_message_matches)


def _tito(template):
    """Use Miles' incremental renderer even for a tokenizer-only SWE directory."""
    from miles.utils.chat_template_utils.deepseek import V41
    from miles.utils.chat_template_utils.template import normalize_tool_arguments
    from miles.utils.chat_template_utils.tito_tokenizer.deepseek import (
        DeepSeekV41TITOTokenizer,
    )

    class SweTito(DeepSeekV41TITOTokenizer):
        def apply_chat_template(self, messages, *, add_generation_prompt, tokenize=False, template_args=None):
            # Miles normally dispatches by config.json. Our staged tokenizer
            # directory need not include the model's architecture config.
            args = dict(self.chat_template_kwargs if template_args is None else template_args)
            return V41.apply_chat_template(
                normalize_tool_arguments(messages, "json"), self.tokenizer,
                tools=args.pop("tools", None), tokenize=tokenize,
                add_generation_prompt=add_generation_prompt, **args)

    kwargs = template.spec.template_kwargs
    return SweTito(template.tokenizer, chat_template_kwargs={
        "thinking": kwargs["thinking"], "reasoning_effort": kwargs["reasoning_effort"]})


def register_native_sampler(spec, incarnation):
    """Associate one physical route with a distinct buffer shard, before claiming."""
    import os
    import tempfile

    shard = spec.get("sampler_id")
    section = spec.get("agentic", {})
    plan = spec.get("prompts", {}).get("dispense", {}).get("swe_additions")
    if (not isinstance(shard, str) or not re.fullmatch(r"swe-r-(0|[1-9][0-9]*)", shard)
            or not isinstance(incarnation, str) or not re.fullmatch(r"[0-9a-f]{8}", incarnation)
            or not plan or not Path(plan).is_absolute() or Path(plan).name != "plan.json"):
        raise HarnessConfigError("Miles session v2 needs a SWE shard, incarnation and absolute harness plan")
    if "swe_route_slot" in section or "swe_route_slots" in section:
        slot, slots = section.get("swe_route_slot"), section.get("swe_route_slots")
        if (type(slot) is not int or not isinstance(slots, list) or slot not in slots
                or any(type(s) is not int or s < 0 or 30000+s > 65535 or 30000+s == 31005 for s in slots)
                or len(set(slots)) != len(slots)):
            raise HarnessConfigError("SWE route slot must have a distinct allocated relay port")
        binding = dict(schema=2, sampler_id=shard, slot=slot, incarnation=incarnation)
        expected = json.dumps(binding, sort_keys=True, separators=(",", ":")).encode("ascii")
    else:
        # Legacy rendered specs never carry a separate physical slot.
        if not re.fullmatch(r"swe-r-[0-4]", shard):
            raise HarnessConfigError("A new SWE shard requires an explicit route slot")
        expected = shard.encode("ascii")
    directory = Path(plan).parent / "native"
    directory.mkdir(exist_ok=True)
    marker = directory / incarnation
    # Atomically publish the complete marker. Never overwrite a different
    # incarnation binding, including a stale attempt at the same slot.
    with tempfile.NamedTemporaryFile(dir=directory, prefix=".pending-") as staging:
        staging.write(expected + b"\n")
        staging.flush()
        os.fsync(staging.fileno())
        try:
            os.link(staging.name, marker)
        except FileExistsError:
            if marker.is_symlink() or not marker.is_file() or marker.read_bytes() not in (expected, expected + b"\n"):
                raise HarnessConfigError("conflicting native sampler marker") from None


def _is_compaction(entry, body, call_class):
    if call_class == "compaction":
        return True
    if entry != "responses":
        return False
    metadata = body.get("client_metadata")
    raw = metadata.get("x-codex-turn-metadata") if isinstance(metadata, dict) else None
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            return False
    return isinstance(raw, dict) and raw.get("request_kind") == "compaction"


@dataclass
class _Trial:
    tree: Any
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    routes: list = field(default_factory=list)
    summaries: set[int] = field(default_factory=set)


@dataclass(frozen=True)
class MilesLeaf(CompactionSegment):
    node_id: int = -1
    path_node_ids: tuple[int, ...] = ()
    native_summary_nodes: tuple[int, ...] = ()


def _additional_routes(turn, parent_end, end, required):
    rows = turn.routed_experts
    if rows is None and not required:
        return None
    if rows is None or turn.routed_experts_cut or len(rows) != end - 1:
        raise RecordsMismatch("incomplete R3 rows on a Miles generation")
    # Never overwrite the prefix's decode-time routes after a re-prefill.
    return rows[max(parent_end - 1, 0):].copy() if parent_end else rows


class MilesTreeProxy(RecordsProxy):
    def __init__(self, *args, **kwargs):
        if kwargs.get("compaction") is not None or kwargs.get("wal") is not None:
            raise HarnessConfigError("Miles session v2 cannot use proxy summaries or linear session WAL")
        super().__init__(*args, **kwargs)
        self.hooks = _hooks()
        if self.backend.template.spec.name == "deepseek_v41":
            self.backend.miles_tito = _tito(self.backend.template)
        self.trials: dict[str, _Trial] = {}
        self.keepalive_s = KEEPALIVE_S

    async def _branch(self, tid, parent):
        if parent is not None and not parent.children:
            return parent.record
        sid = await self.backend.create_session(tid)
        if parent is None:
            return sid
        source = self.backend.sessions[parent.record].segments[0]
        session = self.backend.sessions[sid]
        segment = session.segments[0]
        end = parent.completion_span[1]
        segment.token_ids = source.token_ids[:end]
        segment.loss_mask = source.loss_mask[:end]
        segment.logprobs = source.logprobs[:end]
        session.turns = len(parent.path_nodes())
        segment.turns = [copy.copy(t) for t in source.turns[:session.turns]]
        segment.turns[-1].stop_added = ()
        segment.last_stop = self.backend.template.stop_text(segment.token_ids[-1])
        segment.last_finish = segment.turns[-1].finish_reason
        segment.n_context = len(parent.path_messages())
        return sid

    def _check_active(self, tid):
        with self._tokens_lock:
            if tid in self._forgotten:
                raise TrajectoryForbidden("trajectory was forgotten")
        if tid in self.gateway.invalidated:
            raise TrajectoryInvalid(self.gateway.invalidated[tid])

    async def handle(self, entry, body, *, trajectory_id, call_class=None, stream_sink=None):
        tid = trajectory_id
        self._check_active(tid)
        if call_class not in (None, "compaction"):
            return await super().handle(entry, body, trajectory_id=tid, call_class=call_class)
        convert = {"responses": responses_to_messages, "messages": messages_to_messages,
                   "chat": chat_to_messages}.get(entry)
        if convert is None:
            raise UnsupportedShape("unknown Miles entry")
        sampling = self.gateway._check_sampling(body)
        custom = frozenset()
        if self.backend.miles_tito is not None and entry in {"responses", "messages"}:
            from .miles_wire import claude_request, codex_request

            if entry == "responses":
                messages, tools, custom = await self.backend._run_render(codex_request, body)
            else:
                messages, tools, custom = await self.backend._run_render(
                    claude_request, body, sampling.get("max_tokens", self.backend.engine.max_model_len))
        else:
            messages = convert(body)
            tools = chat_tools(entry, body)
        if not messages:
            raise UnsupportedShape("empty message history")
        trial = self.trials.setdefault(tid, _Trial(self.hooks.tree()))
        async with trial.lock:
            self._check_active(tid)
            summary = _is_compaction(entry, body, call_class)
            token = CURRENT_TRAJECTORY.set(tid)
            try:
                return await self._record(trial, tid, entry, messages, sampling, summary, stream_sink,
                                          tools, custom, bool(body.get("stream")))
            finally:
                CURRENT_TRAJECTORY.reset(token)

    async def _record(self, trial, tid, entry, messages, sampling, summary, stream_sink, tools, custom, stream):
        attach = trial.tree.find_attach_point(messages, message_matcher=self.hooks.match)
        parent = attach.node
        delta = messages[attach.matched_messages:]
        tito = self.backend.miles_tito
        allowed = tito.allowed_append_roles if tito is not None else self.gateway.config.allowed_append_roles
        if parent and any(m.get("role") not in allowed for m in delta):
            raise RecordsMismatch("invalid role appended to a committed assistant response")
        context = parent.path_messages() + delta if parent else delta
        if tito is not None:
            # Use the parent branch's schema when an agent omits it, including
            # on summary calls. A fresh root may have different tools.
            inherited = parent.turn_args if parent else None
            if inherited and (not tools or tools == inherited.get("tools")):
                # The SWE gateway only passes tools to this resolver. Avoid a
                # retained deep copy of a full CLI schema on every turn.
                args = inherited
                if not tools:
                    custom = args["custom_names"]
                elif custom != args["custom_names"]:
                    raise UnsupportedShape("tool wire type changed on a continued turn")
            else:
                try:
                    args = tito.resolve_request_args({"tools": tools}, turn_args=inherited)
                except (ValueError, TypeError, KeyError) as exc:
                    raise UnsupportedShape(f"Miles rejected tool history: {exc}") from exc
                args["custom_names"] = custom
            self.backend.tools[tid] = args.get("tools") or []
        else:
            args = {}
            self.backend.tools[tid] = tools
        sid = await self._branch(tid, parent)
        segment = self.backend.sessions[sid].segments[0]
        before = len(segment.turns)
        try:
            reply = await self.gateway._ended(tid, self.backend.chat(sid, context, sampling, stream_sink=stream_sink))
        except TemplateError:
            # A malformed sampled answer is still a policy failure with its own tokens.
            if len(segment.turns) == before or not segment.turns[-1].parse_error:
                raise
            self._commit(trial, tid, sid, parent, delta, {"role": "assistant", "content": None}, "", summary, args)
            raise
        self._check_active(tid)
        choice = reply["choices"][0]
        assistant = choice["message"]
        if tito is not None:
            # Miles stores the whitespace the API parser removed only on the
            # server. Never expose extra keys in a client's replayed messages.
            assistant = await self.backend._run_render(
                tito.postprocess_completion, choice=choice, assistant_message=assistant,
                completion_token_ids=list(segment.turns[-1].completion))
            self._check_active(tid)
            reply["id"] = ("resp_" if entry == "responses" else "chatcmpl-") + uuid.uuid4().hex
        self._commit(trial, tid, sid, parent, delta, assistant, reply["id"], summary, args)
        if tito is not None:
            from .miles_wire import client_reply

            return await self.backend._run_render(client_reply, entry, reply, self.gateway.config.model, custom, stream)
        return self.gateway._reply(entry, reply)

    def _commit(self, trial, tid, sid, parent, delta, assistant, response_id, summary, args):
        segment = self.backend.sessions[sid].segments[0]
        turn = segment.turns[-1]
        end = len(segment.token_ids)
        parent_end = parent.completion_span[1] if parent else 0
        try:
            if not turn.completion:
                raise RecordsMismatch("empty completion")
            routes = _additional_routes(turn, parent_end, end, returns_routed_experts(self.backend.engine))
            node = trial.tree.create_node(
                parent=parent, delta_messages=[*delta, assistant], token_ids=[],
                completion_span=(end - len(turn.completion), end), record=sid, committed_at=time.time(),
                response_id=response_id, finish_reason=turn.finish_reason)
            node.turn_args = args
            trial.routes.append(routes)
            turn.routed_experts = None
            if summary:
                trial.summaries.add(node.seq)
        except Exception as exc:
            self.gateway.invalidated[tid] = f"Miles commit failed: {exc}"
            raise TrajectoryInvalid(self.gateway.invalidated[tid]) from exc

    def records(self, trajectory_id):
        records = super().records(trajectory_id)
        trial = self.trials.get(trajectory_id)
        if trial is None:
            return records
        tree = trial.tree
        nodes = [dict(id=n.seq, parent=n.parent.seq if n.parent else None, committed_at=n.committed_at,
                      completion_span=n.completion_span, num_tokens=n.completion_span[1]) for n in tree.nodes]
        leaves = [dict(node_id=n.seq, parent=nodes[n.seq]["parent"], response_id=n.response_id,
                       path_node_ids=[p.seq for p in n.path_nodes()], session_id=n.record) for n in tree.leaves()]
        records["tree"] = dict(nodes=nodes, leaves=leaves)
        records["gateway"]["chains_total"] = len(leaves)
        records["native_summary_nodes"] = sorted(trial.summaries)
        records["route_deltas"] = list(trial.routes)
        return records

    def forget(self, trajectory_id):
        self.trials.pop(trajectory_id, None)
        super().forget(trajectory_id)


def _leaf_parts(records, hooks, budget):
    tree = records.get("tree")
    if not tree:
        return []
    raw = {s["session_id"]: s["samples"][0] for s in records["sessions"]}
    leaves = []
    for descriptor in tree["leaves"]:
        sample = raw[descriptor["session_id"]]
        start = len(sample["turns"][0]["prompt_added"])
        ids = sample["token_ids"]
        leaves.append(SimpleNamespace(tokens=ids, response_length=len(ids)-start,
                                      loss_mask=sample["loss_mask"][start:], reward=None,
                                      metadata=dict(leaf=descriptor, accumulated_token_ids=ids)))
    metadata = dict(tree=tree)
    # The picker may reorder paths. Let Miles assign shared ownership
    # first, then restore commit order so the last kept action decides
    # the trial's finish reason and the buffer's truncation flag.
    kept = sorted(hooks.post(hooks.pick(leaves, metadata), metadata),
                  key=lambda leaf: leaf.metadata["leaf"]["node_id"])
    parts = []
    for i, leaf in enumerate(kept):
        descriptor = leaf.metadata["leaf"]
        path = descriptor["path_node_ids"]
        sample = raw[descriptor["session_id"]]
        turns = _sample_turns(sample, share_prefixes=True)
        if len(turns) != len(path):
            raise TokenAlignmentError("uncommitted turn on a Miles path")
        # Shared calls always form a prefix. Fold only that prefix into the
        # first owned call's exact prompt, leaving one owner for each token.
        offset = len(leaf.tokens) - leaf.response_length
        first = None
        for j, (node_id, turn) in enumerate(zip(path, turns)):
            lo, hi = tree["nodes"][node_id]["completion_span"]
            mask = leaf.loss_mask[lo-offset:hi-offset]
            if len(turn.prompt_ids) != lo or len(turn.completion_ids) != hi-lo or not mask:
                raise TokenAlignmentError("Miles completion span drift")
            if all(mask):
                if first is None:
                    first = j
            elif any(mask) or first is not None:
                raise TokenAlignmentError("non-prefix ownership mask from Miles")
        if first is None:
            raise TokenAlignmentError("Miles leaf owns no completion")
        turns = turns[first:]
        routes = [records["route_deltas"][n] for n in path]
        if any(rows is not None for rows in routes):
            from dataclasses import replace

            import numpy

            if any(rows is None for rows in routes):
                raise TokenAlignmentError("partial Miles path routes")
            rows = routes[0] if len(routes) == 1 else numpy.concatenate(routes)
            if len(rows) != len(leaf.tokens) - 1:
                raise TokenAlignmentError("incorrect assembled Miles route count")
            turns[-1] = replace(turns[-1], routed_experts=rows)
        parts.append(MilesLeaf(turns=tuple(turns), context_budget=budget,
                               summary_ok=False if i+1 < len(kept) else None, kept_steps=0 if i else None,
                               node_id=descriptor["node_id"], path_node_ids=tuple(path),
                               native_summary_nodes=tuple(n for n in path[first:] if n in records["native_summary_nodes"])))
    return parts


class MilesTreeRecorder(ProxyTokenRecorder):
    async def close_segments(self, trajectory_id):
        records = self._close_records(trajectory_id)
        try:
            return await asyncio.get_running_loop().run_in_executor(
                self.proxy.render_executor, _leaf_parts, records, self.proxy.hooks,
                int(self.proxy.backend.engine.max_model_len))
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise TokenAlignmentError(f"invalid Miles leaf records: {exc}") from exc

    async def close(self, trajectory_id):
        parts = await self.close_segments(trajectory_id)
        if len(parts) > 1:
            raise TokenAlignmentError("Miles branches require segmented recording")
        return parts[0].turns if parts else ()
