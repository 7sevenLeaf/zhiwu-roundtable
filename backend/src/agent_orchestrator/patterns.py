"""Reusable multi-agent orchestration topology builders built on StateGraph.

Provides 4 battle-tested inter-agent topologies modeled after top GitHub frameworks:
  1. `build_supervisor_graph`        — LangGraph-Supervisor / CrewAI Hierarchical manager routing
  2. `build_selector_groupchat_graph` — AutoGen SelectorGroupChat dynamic speaker selection
  3. `build_parallel_fanout_graph`   — LangGraph Send map-reduce / ChatEval Simultaneous-Talk
  4. `build_swarm_handoff_graph`     — LangGraph-Swarm / OpenAI Agents SDK decentralized handoffs
"""
from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from .channels import (
    BaseChannel,
    LastValue,
    ReducerChannel,
    add_int,
    append_list,
    merge_dict,
)
from .checkpoint import CheckpointStore
from .errors import GraphValidationError
from .graph import StateGraph
from .runtime import CompiledGraph
from .types import END, START, BudgetPolicy, Command, Overwrite, RetryPolicy, Send


def _last_writer(_current: Any, incoming: Any) -> Any:
    """Deterministic last-writer reducer allowing parallel agent delegation without conflict."""
    return incoming


def _format_target_label(goto: Any) -> Any:
    if isinstance(goto, Send):
        return goto.node
    if isinstance(goto, str):
        return goto
    if isinstance(goto, Sequence):
        return [item.node if isinstance(item, Send) else str(item) for item in goto]
    return str(goto)


def _base_multi_agent_channels(
    extra_channels: Mapping[str, BaseChannel] | None = None,
) -> dict[str, BaseChannel]:
    channels: dict[str, BaseChannel] = {
        "messages": ReducerChannel(append_list, list),
        "context": ReducerChannel(merge_dict, dict),
        "routing_log": ReducerChannel(append_list, list),
        "round": ReducerChannel(add_int, lambda: 0),
        "active_agent": ReducerChannel(_last_writer, lambda: ""),
        "converged": ReducerChannel(_last_writer, lambda: False),
        "end_reason": ReducerChannel(_last_writer, lambda: None),
    }
    if extra_channels:
        for k, ch in extra_channels.items():
            channels[k] = ch.copy()
    return channels


def _wrap_agent_for_return(
    agent_name: str,
    fn: Callable[[dict[str, Any]], Any],
    default_next: str,
) -> Callable[[dict[str, Any]], Any]:
    """Wrap an agent callable (sync or async) so dicts automatically route to `default_next`."""

    def _normalize(out: Any) -> Command:
        if isinstance(out, Command):
            update = dict(out.update or {})
            update.setdefault("active_agent", agent_name)
            goto = out.goto if out.goto is not None else default_next
            return Command(update=update, goto=goto, rationale=out.rationale)
        update = dict(out or {})
        update.setdefault("active_agent", agent_name)
        return Command(update=update, goto=default_next)

    if inspect.iscoroutinefunction(fn):
        async def _async_node(state: dict[str, Any]) -> Command:
            return _normalize(await fn(state))
        return _async_node

    def _sync_node(state: dict[str, Any]) -> Command:
        return _normalize(fn(state))
    return _sync_node


# ---------------------------------------------------------------------------
# 1. Supervisor / Hierarchical Manager Topology
# ---------------------------------------------------------------------------

def build_supervisor_graph(
    supervisor_fn: Callable[[dict[str, Any], list[str]], Any],
    agents: Mapping[str, Callable[[dict[str, Any]], Any]],
    *,
    extra_channels: Mapping[str, BaseChannel] | None = None,
    max_rounds: int = 8,
    retry: RetryPolicy | None = None,
    checkpointer: CheckpointStore | None = None,
    interrupt_before: Sequence[str] = (),
    interrupt_after: Sequence[str] = (),
    budget: BudgetPolicy | None = None,
    hooks: Any | None = None,
) -> CompiledGraph:
    """Central supervisor dynamically delegates to specialist agents until done or `max_rounds`."""
    if not agents:
        raise GraphValidationError("build_supervisor_graph requires at least one agent")
    agent_names = list(agents.keys())
    graph = StateGraph(_base_multi_agent_channels(extra_channels))

    def _interpret_supervisor(state: dict[str, Any], raw: Any) -> Command:
        cur_round = int(state.get("round", 0))
        if isinstance(raw, Command):
            goto = raw.goto if raw.goto is not None else END
            update = dict(raw.update or {})
            rationale = raw.rationale
        elif isinstance(raw, tuple) and len(raw) == 2:
            goto, rationale = raw[0], str(raw[1])
            update = {}
        elif isinstance(raw, (str, Send)):
            goto, rationale, update = raw, "", {}
        else:
            goto, rationale, update = END, "supervisor returned None", {}

        if goto == END:
            update.setdefault("end_reason", "supervisor_done")
            update["routing_log"] = [
                {"round": cur_round, "supervisor": "END", "rationale": rationale}
            ]
            return Command(update=update, goto=END, rationale=rationale)

        update["round"] = 1
        target_label = _format_target_label(goto)
        update["routing_log"] = [
            {"round": cur_round + 1, "supervisor": target_label, "rationale": rationale}
        ]
        return Command(update=update, goto=goto, rationale=rationale)

    if inspect.iscoroutinefunction(supervisor_fn):
        async def supervisor_node(state: dict[str, Any]) -> Command:
            if int(state.get("round", 0)) >= max_rounds:
                return Command(
                    update={"end_reason": "round_limit"},
                    goto=END,
                    rationale=f"Reached max_rounds={max_rounds}",
                )
            return _interpret_supervisor(state, await supervisor_fn(state, agent_names))
    else:
        def supervisor_node(state: dict[str, Any]) -> Command:
            if int(state.get("round", 0)) >= max_rounds:
                return Command(
                    update={"end_reason": "round_limit"},
                    goto=END,
                    rationale=f"Reached max_rounds={max_rounds}",
                )
            return _interpret_supervisor(state, supervisor_fn(state, agent_names))

    graph.add_node("supervisor", supervisor_node, retry=retry)
    graph.set_entry_point("supervisor")
    for name, fn in agents.items():
        graph.add_node(name, _wrap_agent_for_return(name, fn, default_next="supervisor"), retry=retry)

    eff_budget = budget or BudgetPolicy(max_steps=max(20, max_rounds * 3 + 4))
    return graph.compile(
        checkpointer=checkpointer,
        interrupt_before=interrupt_before,
        interrupt_after=interrupt_after,
        budget=eff_budget,
        hooks=hooks,
    )


# ---------------------------------------------------------------------------
# 2. Selector GroupChat Topology (AutoGen SelectorGroupChat pattern)
# ---------------------------------------------------------------------------

def build_selector_groupchat_graph(
    selector_fn: Callable[[dict[str, Any], list[str]], Any],
    agents: Mapping[str, Callable[[dict[str, Any]], Any]],
    *,
    termination_fn: Callable[[dict[str, Any]], bool] | None = None,
    extra_channels: Mapping[str, BaseChannel] | None = None,
    max_rounds: int = 8,
    allow_consecutive_repeat: bool = False,
    retry: RetryPolicy | None = None,
    checkpointer: CheckpointStore | None = None,
    interrupt_before: Sequence[str] = (),
    interrupt_after: Sequence[str] = (),
    budget: BudgetPolicy | None = None,
    hooks: Any | None = None,
) -> CompiledGraph:
    """Dynamic group-chat speaker selector with optional anti-repeat filter and early termination."""
    if not agents:
        raise GraphValidationError("build_selector_groupchat_graph requires at least one agent")
    agent_names = list(agents.keys())
    graph = StateGraph(_base_multi_agent_channels(extra_channels))

    def _candidates(state: dict[str, Any]) -> list[str]:
        last = state.get("active_agent") or ""
        if not allow_consecutive_repeat and len(agent_names) > 1 and last in agent_names:
            return [n for n in agent_names if n != last]
        return list(agent_names)

    def _finalize_selection(state: dict[str, Any], raw: Any) -> Command:
        cur_round = int(state.get("round", 0))
        if isinstance(raw, Command):
            goto = raw.goto if raw.goto is not None else END
            update = dict(raw.update or {})
            rationale = raw.rationale
        elif isinstance(raw, tuple) and len(raw) == 2:
            goto, rationale = raw[0], str(raw[1])
            update = {}
        elif isinstance(raw, str):
            goto, rationale, update = raw, "", {}
        else:
            goto, rationale, update = END, "selector returned None", {}

        if goto == END:
            update.setdefault("converged", True)
            update.setdefault("end_reason", "selector_stop")
            update["routing_log"] = [{"round": cur_round, "selected": "END", "rationale": rationale}]
            return Command(update=update, goto=END, rationale=rationale)

        update["round"] = 1
        update["routing_log"] = [
            {"round": cur_round + 1, "selected": str(goto), "rationale": rationale}
        ]
        return Command(update=update, goto=goto, rationale=rationale)

    if inspect.iscoroutinefunction(selector_fn) or (
        termination_fn is not None and inspect.iscoroutinefunction(termination_fn)
    ):
        async def selector_node(state: dict[str, Any]) -> Command:
            if termination_fn is not None:
                stop = termination_fn(state)
                if inspect.isawaitable(stop):
                    stop = await stop
                if stop:
                    return Command(
                        update={"converged": True, "end_reason": "converged"},
                        goto=END,
                        rationale="Termination predicate satisfied",
                    )
            if int(state.get("round", 0)) >= max_rounds:
                return Command(
                    update={"end_reason": "round_limit"},
                    goto=END,
                    rationale=f"Reached max_rounds={max_rounds}",
                )
            raw = selector_fn(state, _candidates(state))
            if inspect.isawaitable(raw):
                raw = await raw
            return _finalize_selection(state, raw)
    else:
        def selector_node(state: dict[str, Any]) -> Command:
            if termination_fn is not None and termination_fn(state):
                return Command(
                    update={"converged": True, "end_reason": "converged"},
                    goto=END,
                    rationale="Termination predicate satisfied",
                )
            if int(state.get("round", 0)) >= max_rounds:
                return Command(
                    update={"end_reason": "round_limit"},
                    goto=END,
                    rationale=f"Reached max_rounds={max_rounds}",
                )
            return _finalize_selection(state, selector_fn(state, _candidates(state)))

    graph.add_node("selector", selector_node, retry=retry)
    graph.set_entry_point("selector")
    for name, fn in agents.items():
        graph.add_node(name, _wrap_agent_for_return(name, fn, default_next="selector"), retry=retry)

    eff_budget = budget or BudgetPolicy(max_steps=max(20, max_rounds * 3 + 4))
    return graph.compile(
        checkpointer=checkpointer,
        interrupt_before=interrupt_before,
        interrupt_after=interrupt_after,
        budget=eff_budget,
        hooks=hooks,
    )


# ---------------------------------------------------------------------------
# 3. Parallel Fan-Out + Consensus Barrier Topology (LangGraph Send / ChatEval)
# ---------------------------------------------------------------------------

def build_parallel_fanout_graph(
    planner_fn: Callable[[dict[str, Any]], Any],
    worker_fn: Callable[[dict[str, Any]], Any],
    aggregator_fn: Callable[[dict[str, Any]], Any],
    *,
    extra_channels: Mapping[str, BaseChannel] | None = None,
    max_rounds: int = 4,
    max_concurrency: int = 8,
    retry: RetryPolicy | None = None,
    checkpointer: CheckpointStore | None = None,
    interrupt_before: Sequence[str] = (),
    interrupt_after: Sequence[str] = (),
    budget: BudgetPolicy | None = None,
    hooks: Any | None = None,
) -> CompiledGraph:
    """Simultaneous-Talk BSP fan-out (`Send`) -> deterministic Reducer -> Consensus Aggregator."""
    channels = _base_multi_agent_channels(extra_channels)
    channels.setdefault("parallel_outputs", ReducerChannel(append_list, list))
    channels.setdefault("consensus", LastValue(default=None))
    graph = StateGraph(channels)

    def _wrap_plan(state: dict[str, Any], raw: Any) -> Command:
        cur_round = int(state.get("round", 0))
        if isinstance(raw, Command):
            return raw
        if not raw:
            return Command(
                update={"end_reason": "no_fanout_tasks"},
                goto=END,
                rationale="Planner emitted zero tasks",
            )
        sends = [
            item if isinstance(item, Send) else Send("worker", dict(item))
            for item in raw
        ]
        return Command(
            update={
                "round": 1,
                "parallel_outputs": Overwrite([]),
                "routing_log": [{"round": cur_round + 1, "fanout_count": len(sends)}],
            },
            goto=sends,
            rationale=f"Dispatched {len(sends)} parallel isolated workers",
        )

    if inspect.iscoroutinefunction(planner_fn):
        async def planner_node(state: dict[str, Any]) -> Command:
            if int(state.get("round", 0)) >= max_rounds:
                return Command(update={"end_reason": "round_limit"}, goto=END)
            return _wrap_plan(state, await planner_fn(state))
    else:
        def planner_node(state: dict[str, Any]) -> Command:
            if int(state.get("round", 0)) >= max_rounds:
                return Command(update={"end_reason": "round_limit"}, goto=END)
            return _wrap_plan(state, planner_fn(state))

    def _wrap_worker_out(out: Any) -> dict[str, Any] | Command:
        if isinstance(out, Command):
            return out
        if isinstance(out, dict) and "parallel_outputs" in out:
            return out
        return {"parallel_outputs": [out]}

    if inspect.iscoroutinefunction(worker_fn):
        async def worker_node(payload: dict[str, Any]) -> dict[str, Any]:
            return _wrap_worker_out(await worker_fn(payload))
    else:
        def worker_node(payload: dict[str, Any]) -> dict[str, Any]:
            return _wrap_worker_out(worker_fn(payload))

    def _wrap_agg_out(state: dict[str, Any], out: Any) -> Command:
        if isinstance(out, Command):
            return out
        update = dict(out or {})
        converged = bool(update.get("converged", True))
        if converged or int(state.get("round", 0)) >= max_rounds:
            update.setdefault("end_reason", "converged" if converged else "round_limit")
            return Command(update=update, goto=END, rationale="Fanout aggregation finalized")
        return Command(update=update, goto="planner", rationale="Continue to next parallel round")

    if inspect.iscoroutinefunction(aggregator_fn):
        async def aggregator_node(state: dict[str, Any]) -> Command:
            return _wrap_agg_out(state, await aggregator_fn(state))
    else:
        def aggregator_node(state: dict[str, Any]) -> Command:
            return _wrap_agg_out(state, aggregator_fn(state))

    graph.add_node("planner", planner_node, retry=retry)
    graph.add_node("worker", worker_node, retry=retry)
    graph.add_node("aggregator", aggregator_node, retry=retry)
    graph.set_entry_point("planner")
    graph.add_edge("worker", "aggregator")

    eff_budget = budget or BudgetPolicy(
        max_steps=max(20, max_rounds * 4 + 4),
        max_node_executions=max(60, max_rounds * (max_concurrency + 4)),
    )
    return graph.compile(
        checkpointer=checkpointer,
        interrupt_before=interrupt_before,
        interrupt_after=interrupt_after,
        budget=eff_budget,
        max_concurrency=max_concurrency,
        hooks=hooks,
    )


# ---------------------------------------------------------------------------
# 4. Decentralized Swarm Handoff Topology (LangGraph-Swarm / OpenAI Agents SDK)
# ---------------------------------------------------------------------------

def build_swarm_handoff_graph(
    agents: Mapping[str, Callable[[dict[str, Any]], Any]],
    entry_agent: str,
    *,
    extra_channels: Mapping[str, BaseChannel] | None = None,
    max_handoffs: int = 10,
    retry: RetryPolicy | None = None,
    checkpointer: CheckpointStore | None = None,
    interrupt_before: Sequence[str] = (),
    interrupt_after: Sequence[str] = (),
    budget: BudgetPolicy | None = None,
    hooks: Any | None = None,
) -> CompiledGraph:
    """Decentralized peer-to-peer handoffs via `Command(goto=peer)` with sticky active_agent."""
    if not agents:
        raise GraphValidationError("build_swarm_handoff_graph requires at least one agent")
    if entry_agent not in agents:
        raise GraphValidationError(f"entry_agent '{entry_agent}' not found in agents")

    graph = StateGraph(_base_multi_agent_channels(extra_channels))

    def _entry_router(state: dict[str, Any]) -> str:
        active = state.get("active_agent") or ""
        return active if active in agents else entry_agent

    graph.add_conditional_edges(START, _entry_router)

    def _wrap_peer(name: str, fn: Callable[[dict[str, Any]], Any]) -> Callable[[dict[str, Any]], Any]:
        def _finish(state: dict[str, Any], raw: Any) -> Command:
            cur_round = int(state.get("round", 0))
            if isinstance(raw, Command):
                update = dict(raw.update or {})
                goto = raw.goto if raw.goto is not None else END
                rationale = raw.rationale
            else:
                update = dict(raw or {})
                goto = END
                rationale = ""

            next_round = cur_round + 1
            update["round"] = 1
            if goto != END and next_round >= max_handoffs:
                update["active_agent"] = name
                update["end_reason"] = "handoff_limit"
                update["routing_log"] = [
                    {"round": next_round, "from": name, "to": "END", "rationale": "handoff_limit"}
                ]
                return Command(update=update, goto=END, rationale="Reached max_handoffs")

            if goto == END:
                update["active_agent"] = name
                update.setdefault("end_reason", "swarm_done")
                update["routing_log"] = [
                    {"round": next_round, "from": name, "to": "END", "rationale": rationale}
                ]
                return Command(update=update, goto=END, rationale=rationale)

            target_name = _format_target_label(goto)
            update["active_agent"] = target_name[-1] if isinstance(target_name, list) and target_name else str(target_name)
            update["routing_log"] = [
                {"round": next_round, "from": name, "to": target_name, "rationale": rationale}
            ]
            return Command(update=update, goto=goto, rationale=rationale)

        if inspect.iscoroutinefunction(fn):
            async def _async_peer(state: dict[str, Any]) -> Command:
                return _finish(state, await fn(state))
            return _async_peer

        def _sync_peer(state: dict[str, Any]) -> Command:
            return _finish(state, fn(state))
        return _sync_peer

    for name, fn in agents.items():
        graph.add_node(name, _wrap_peer(name, fn), retry=retry)

    eff_budget = budget or BudgetPolicy(max_steps=max(20, max_handoffs + 5))
    return graph.compile(
        checkpointer=checkpointer,
        interrupt_before=interrupt_before,
        interrupt_after=interrupt_after,
        budget=eff_budget,
        hooks=hooks,
    )
