"""Comprehensive standalone test suite for the zero-dependency `agent_orchestrator` package."""
from __future__ import annotations

import ast
import asyncio
import copy
import sqlite3
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

import agent_orchestrator
from agent_orchestrator import (
    END,
    MISSING,
    RESUME_KEY,
    START,
    BarrierChannel,
    BudgetExceededError,
    BudgetPolicy,
    CheckpointNotFoundError,
    Command,
    EphemeralChannel,
    FunctionTopologyPlugin,
    GraphValidationError,
    InMemoryCheckpointStore,
    InvalidUpdateError,
    LastValue,
    OrchestratorHooks,
    OrchestratorHostFacade,
    Overwrite,
    PluginNotFoundError,
    RecursionLimitError,
    ReducerChannel,
    RetryPolicy,
    Send,
    SQLiteCheckpointStore,
    StateGraph,
    add_int,
    append_list,
    build_parallel_fanout_graph,
    build_selector_groupchat_graph,
    build_supervisor_graph,
    build_swarm_handoff_graph,
    create_default_registry,
    interrupt,
    merge_dict,
)

PKG_DIR = Path(agent_orchestrator.__file__).resolve().parent


# ===========================================================================
# 1. Strict Zero-Coupling AST Isolation Guard
# ===========================================================================

def test_ast_zero_coupling_stdlib_only():
    """Every module in agent_orchestrator MUST import ONLY Python stdlib or relative modules."""
    forbidden = {
        "collab_mas", "roundtable", "fastapi", "starlette", "uvicorn",
        "torch", "transformers", "openai", "langchain", "langchain_core",
        "langgraph", "pydantic", "requests", "httpx", "numpy", "yaml",
    }
    stdlib = set(sys.stdlib_module_names)
    py_files = sorted(PKG_DIR.rglob("*.py"))
    assert len(py_files) >= 9

    violations: list[str] = []
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in forbidden or top not in stdlib:
                        violations.append(f"{path.name}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    continue  # relative intra-package import
                if node.module:
                    top = node.module.split(".")[0]
                    if top != "agent_orchestrator" and (top in forbidden or top not in stdlib):
                        violations.append(f"{path.name}: from {node.module} import ...")
    assert not violations, f"Non-stdlib / coupled imports detected: {violations}"


# ===========================================================================
# 2. Graph Validation & Mermaid Rendering
# ===========================================================================

def test_graph_validation_and_mermaid():
    # Empty channels rejected
    with pytest.raises(GraphValidationError):
        StateGraph({})

    # Missing START edge rejected
    g = StateGraph({"x": LastValue(default=0)})
    g.add_node("a", lambda s: {"x": 1})
    with pytest.raises(GraphValidationError, match="START"):
        g.validate()

    # Duplicate / reserved node names rejected
    with pytest.raises(GraphValidationError):
        g.add_node("a", lambda s: {"x": 2})
    with pytest.raises(GraphValidationError):
        g.add_node(START, lambda s: {"x": 2})
    with pytest.raises(GraphValidationError):
        g.add_node(END, lambda s: {"x": 2})

    # Dangling target edge rejected
    g.set_entry_point("a")
    g.add_edge("a", "ghost")
    with pytest.raises(GraphValidationError, match="ghost"):
        g.validate()

    # Valid graph with barrier + conditional edges exports Mermaid cleanly
    g2 = StateGraph({"x": LastValue(default=0), "log": ReducerChannel(append_list, list)})
    g2.add_node("left", lambda s: {"log": ["L"]})
    g2.add_node("right", lambda s: {"log": ["R"]})
    g2.add_node("join", lambda s: {"x": 1})
    g2.add_edge(START, "left")
    g2.add_edge(START, "right")
    g2.add_edge(["left", "right"], "join")
    g2.add_conditional_edges("join", lambda s: "done", {"done": END})
    mermaid = g2.to_mermaid()
    assert "flowchart TD" in mermaid
    assert "left -- barrier --> join" in mermaid
    assert "right -- barrier --> join" in mermaid
    assert "join -. done .-> __end__" in mermaid


# ===========================================================================
# 3. Channels: LastValue Conflict, EphemeralChannel, BarrierChannel, Overwrite
# ===========================================================================

def test_last_value_concurrent_write_conflict():
    g = StateGraph({"shared": LastValue(default=0)})
    g.add_node("w1", lambda s: {"shared": 1})
    g.add_node("w2", lambda s: {"shared": 2})
    g.add_edge(START, "w1")
    g.add_edge(START, "w2")
    compiled = g.compile()

    with pytest.raises(InvalidUpdateError, match="shared"):
        compiled.invoke({})


def test_ephemeral_channel_clears_after_single_superstep():
    seen_ephemeral: list[Any] = []

    g = StateGraph({
        "flash": EphemeralChannel(),
        "log": ReducerChannel(append_list, list),
    })

    def step1(s):
        return {"flash": "one-shot-signal", "log": ["s1"]}

    def step2(s):
        seen_ephemeral.append(s.get("flash"))
        return {"log": ["s2"]}  # does not rewrite flash

    def step3(s):
        seen_ephemeral.append(s.get("flash"))
        return {"log": ["s3"]}

    g.add_node("step1", step1)
    g.add_node("step2", step2)
    g.add_node("step3", step3)
    g.set_entry_point("step1")
    g.add_edge("step1", "step2")
    g.add_edge("step2", "step3")
    g.set_finish_point("step3")

    res = g.compile().invoke({})
    assert res.status == "completed"
    assert seen_ephemeral == ["one-shot-signal", None]
    assert "flash" not in res.values


def test_asymmetric_barrier_fan_in_and_overwrite():
    join_runs = []

    g = StateGraph({
        "items": ReducerChannel(append_list, list),
        "ready_gate": BarrierChannel(["fast", "slow_2"]),
        "summary": LastValue(default=""),
    })
    g.add_node("fast", lambda s: {"items": ["fast"], "ready_gate": "fast"})
    g.add_node("slow_1", lambda s: {"items": ["slow_1"]})
    g.add_node("slow_2", lambda s: {"items": ["slow_2"], "ready_gate": "slow_2"})

    def join_node(s):
        join_runs.append(list(s["items"]))
        # Verify Overwrite replaces ReducerChannel cleanly
        return {"summary": "+".join(sorted(s["items"])), "items": Overwrite(["merged"])}

    g.add_node("join", join_node)
    g.add_edge(START, "fast")
    g.add_edge(START, "slow_1")
    g.add_edge("slow_1", "slow_2")
    g.add_edge(["fast", "slow_2"], "join")
    g.set_finish_point("join")

    res = g.compile().invoke({})
    assert res.status == "completed"
    assert len(join_runs) == 1
    assert set(join_runs[0]) == {"fast", "slow_1", "slow_2"}
    assert res.values["summary"] == "fast+slow_1+slow_2"
    assert res.values["items"] == ["merged"]


# ===========================================================================
# 4. True Parallel `Send` Map-Reduce (Sync ThreadPool & Async asyncio.gather)
# ===========================================================================

def test_parallel_send_map_reduce_sync_concurrent_and_deterministic():
    thread_ids: set[int] = set()
    lock = threading.Lock()

    g = StateGraph({
        "tasks": LastValue(default=[]),
        "results": ReducerChannel(append_list, list),
        "final": LastValue(default=""),
    })

    def fanout(s):
        return Command(
            goto=[Send("worker", {"idx": i, "val": v}) for i, v in enumerate(s["tasks"])],
            rationale="parallel fanout",
        )

    def worker(payload):
        # Sleep differently to prove result reduction stays deterministically ordered by Send index!
        time.sleep(0.06 if payload["idx"] % 2 == 0 else 0.04)
        with lock:
            thread_ids.add(threading.get_ident())
        return {"results": [f"item-{payload['idx']}:{payload['val'] * 10}"]}

    def aggregate(s):
        return {"final": "|".join(s["results"])}

    g.add_node("fanout", fanout)
    g.add_node("worker", worker)
    g.add_node("aggregate", aggregate)
    g.set_entry_point("fanout")
    g.add_edge("worker", "aggregate")
    g.set_finish_point("aggregate")

    compiled = g.compile(max_concurrency=4)
    t0 = time.perf_counter()
    res = compiled.invoke({"tasks": [1, 2, 3, 4]})
    elapsed = time.perf_counter() - t0

    assert res.status == "completed"
    assert res.values["results"] == ["item-0:10", "item-1:20", "item-2:30", "item-3:40"]
    assert res.values["final"] == "item-0:10|item-1:20|item-2:30|item-3:40"
    assert len(thread_ids) >= 2, "Expected true multi-threaded parallel Send execution"
    assert elapsed < 0.22, f"Expected parallel execution (<0.22s), took {elapsed:.3f}s"


def test_parallel_send_map_reduce_async():
    async def _run():
        g = StateGraph({
            "tasks": LastValue(default=[]),
            "results": ReducerChannel(append_list, list),
        })

        async def fanout(s):
            return Command(goto=[Send("worker", {"idx": i}) for i in s["tasks"]])

        async def worker(payload):
            await asyncio.sleep(0.05)
            return {"results": [payload["idx"] * 2]}

        g.add_node("fanout", fanout)
        g.add_node("worker", worker)
        g.set_entry_point("fanout")
        g.set_finish_point("worker")

        compiled = g.compile(max_concurrency=4)
        t0 = time.perf_counter()
        events = []
        async for ev in compiled.astream({"tasks": [1, 2, 3, 4]}, thread_id="async-fanout"):
            events.append(ev)
        elapsed = time.perf_counter() - t0
        state = compiled.get_state("async-fanout")
        return state, events, elapsed

    state, events, elapsed = asyncio.run(_run())
    assert state is not None
    assert state.values["results"] == [2, 4, 6, 8]
    assert any(e.event_type == "completed" for e in events)
    assert elapsed < 0.18, f"Expected concurrent asyncio.gather (<0.18s), took {elapsed:.3f}s"


# ===========================================================================
# 5. Cyclic Routing + Early Convergence (`Command(goto=END)`) + Telemetry
# ===========================================================================

def test_cyclic_routing_early_convergence_and_trace():
    g = StateGraph({
        "round": ReducerChannel(add_int, lambda: 0),
        "agreement": LastValue(default=0.0),
        "messages": ReducerChannel(append_list, list),
        "end_reason": LastValue(default=None),
    })

    def propose(s):
        nxt = s["round"] + 1
        agree = 0.60 if nxt == 1 else 0.92
        return {"round": 1, "agreement": agree, "messages": [f"proposal-r{nxt}"]}

    def judge(s):
        if s["agreement"] >= 0.88:
            return Command(
                update={"end_reason": "converged"},
                goto=END,
                rationale=f"agreement={s['agreement']} >= 0.88",
            )
        return Command(goto="propose", rationale="need another round")

    g.add_node("propose", propose)
    g.add_node("judge", judge)
    g.set_entry_point("propose")
    g.add_edge("propose", "judge")

    compiled = g.compile()
    res = compiled.invoke({}, thread_id="conv-1")
    assert res.status == "completed"
    assert res.values["round"] == 2
    assert res.values["end_reason"] == "converged"
    assert res.values["messages"] == ["proposal-r1", "proposal-r2"]
    assert res.trace is not None
    assert res.trace.status == "completed"
    assert res.trace.total_steps == 4
    assert res.trace.total_node_executions == 4
    assert res.trace.records[-1].rationale == "agreement=0.92 >= 0.88"
    assert res.trace.records[-1].routed_to == [END]


# ===========================================================================
# 6. SQLite WAL Checkpointing & Crash Recovery (Zero Duplicate Execution)
# ===========================================================================

def test_sqlite_wal_crash_recovery_without_reexecuting_committed_steps(tmp_path: Path):
    db_path = tmp_path / "orchestrator_state.sqlite3"
    calls = {"step_a": 0, "step_b": 0, "step_c": 0}
    should_crash = {"flag": True}

    def build_graph() -> Any:
        store = SQLiteCheckpointStore(db_path)
        g = StateGraph({
            "log": ReducerChannel(append_list, list),
            "val": LastValue(default=0),
        })

        def step_a(s):
            calls["step_a"] += 1
            return {"log": ["A"], "val": s["val"] + 10}

        def step_b(s):
            calls["step_b"] += 1
            if should_crash["flag"]:
                raise RuntimeError("simulated process crash on step_b")
            return {"log": ["B"], "val": s["val"] + 20}

        def step_c(s):
            calls["step_c"] += 1
            return {"log": ["C"], "val": s["val"] + 30}

        g.add_node("step_a", step_a)
        g.add_node("step_b", step_b)
        g.add_node("step_c", step_c)
        g.set_entry_point("step_a")
        g.add_edge("step_a", "step_b")
        g.add_edge("step_b", "step_c")
        g.set_finish_point("step_c")
        return g.compile(checkpointer=store)

    # Run 1: crashes during step_b after step_a was durably committed
    g1 = build_graph()
    with pytest.raises(RuntimeError, match="simulated process crash"):
        g1.invoke({"val": 5}, thread_id="crash-thread")
    assert calls == {"step_a": 1, "step_b": 1, "step_c": 0}

    # Verify SQLite WAL mode is enabled on disk
    conn = sqlite3.connect(db_path)
    try:
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        assert str(mode).lower() == "wal"
    finally:
        conn.close()

    # Run 2: brand-new CompiledGraph + fresh SQLiteCheckpointStore resumes from checkpoint step 1
    should_crash["flag"] = False
    g2 = build_graph()
    snap_before = g2.get_state("crash-thread")
    assert snap_before is not None
    assert snap_before.step == 1
    assert snap_before.values == {"log": ["A"], "val": 15}
    assert [t.node for t in snap_before.next_tasks] == ["step_b"]

    res = g2.invoke(None, thread_id="crash-thread")
    assert res.status == "completed"
    assert res.values == {"log": ["A", "B", "C"], "val": 65}
    # CRITICAL: step_a was NEVER re-executed!
    assert calls == {"step_a": 1, "step_b": 2, "step_c": 1}
    history = g2.get_history("crash-thread")
    assert [h.step for h in history] == [0, 1, 2, 3]

    # Resuming unknown thread fails cleanly
    with pytest.raises(CheckpointNotFoundError):
        g2.invoke(None, thread_id="does-not-exist")


# ===========================================================================
# 7. Human-in-the-Loop `Interrupt` (before, after, dynamic) & `Command(resume=...)`
# ===========================================================================

def test_hitl_interrupt_before_and_speaker_override():
    store = InMemoryCheckpointStore()
    g = StateGraph({
        "messages": ReducerChannel(append_list, list),
        "context": ReducerChannel(merge_dict, dict),
    })
    g.add_node("student", lambda s: {"messages": ["student: question"]})
    g.add_node("teacher_a", lambda s: {"messages": [f"teacher_a(resume={s.get(RESUME_KEY)})"]})
    g.add_node("teacher_b", lambda s: {"messages": [f"teacher_b(note={s['context'].get('note')})"]})
    g.set_entry_point("student")
    g.add_edge("student", "teacher_a")
    g.set_finish_point("teacher_a")
    g.set_finish_point("teacher_b")

    compiled = g.compile(checkpointer=store, interrupt_before=["teacher_a"])

    # Pauses cleanly BEFORE teacher_a
    r1 = compiled.invoke({}, thread_id="hitl-1")
    assert r1.status == "interrupted"
    assert len(r1.interrupts) == 1
    assert r1.interrupts[0].node == "teacher_a"
    assert r1.interrupts[0].when == "before"
    assert r1.values["messages"] == ["student: question"]

    # Resume with manual speaker override -> route to teacher_b + inject user update!
    r2 = compiled.invoke(
        Command(resume="override", update={"context": {"note": "focus on 408"}}, goto="teacher_b"),
        thread_id="hitl-1",
    )
    assert r2.status == "completed"
    assert r2.values["messages"] == ["student: question", "teacher_b(note=focus on 408)"]


def test_hitl_interrupt_after_and_dynamic_interrupt_sync_and_async():
    store = InMemoryCheckpointStore()
    g = StateGraph({
        "messages": ReducerChannel(append_list, list),
        "approved": LastValue(default=False),
    })

    def draft(s):
        return {"messages": ["draft-v1"]}

    def human_gate(s):
        answer = interrupt({"prompt": "Approve draft?"})
        return {"approved": answer == "yes", "messages": [f"human:{answer}"]}

    g.add_node("draft", draft)
    g.add_node("human_gate", human_gate)
    g.set_entry_point("draft")
    g.add_edge("draft", "human_gate")
    g.set_finish_point("human_gate")

    compiled = g.compile(checkpointer=store, interrupt_after=["draft"])

    # 1. Pause via interrupt_after on draft
    p1 = compiled.invoke({}, thread_id="dyn-sync")
    assert p1.status == "interrupted"
    assert p1.interrupts[0].when == "after"

    # 2. Resume -> enters human_gate -> pauses on dynamic interrupt()
    p2 = compiled.invoke(Command(resume="continue"), thread_id="dyn-sync")
    assert p2.status == "interrupted"
    assert p2.interrupts[0].when == "dynamic"
    assert p2.interrupts[0].value == {"prompt": "Approve draft?"}

    # 3. Resume with human decision -> completes cleanly
    p3 = compiled.invoke(Command(resume="yes"), thread_id="dyn-sync")
    assert p3.status == "completed"
    assert p3.values["approved"] is True
    assert p3.values["messages"] == ["draft-v1", "human:yes"]

    # Verify identical dynamic interrupt/resume over async ainvoke
    async def _run_async():
        c2 = g.compile(checkpointer=InMemoryCheckpointStore())
        a1 = await c2.ainvoke({}, thread_id="dyn-async")
        assert a1.status == "interrupted"
        assert a1.interrupts[0].when == "dynamic"
        a2 = await c2.ainvoke(Command(resume="no"), thread_id="dyn-async")
        return a2

    res_async = asyncio.run(_run_async())
    assert res_async.status == "completed"
    assert res_async.values["approved"] is False
    assert res_async.values["messages"] == ["draft-v1", "human:no"]


# ===========================================================================
# 8. RetryPolicy Exponential Backoff & BudgetPolicy Circuit Breakers
# ===========================================================================

def test_retry_policy_recovers_transient_failure():
    attempts_seen = {"n": 0}

    def flaky(s):
        attempts_seen["n"] += 1
        if attempts_seen["n"] < 3:
            raise TimeoutError("transient timeout")
        return {"ok": True}

    g = StateGraph({"ok": LastValue(default=False)})
    g.add_node(
        "flaky",
        flaky,
        retry=RetryPolicy(max_attempts=3, initial_backoff_s=0.005, backoff_factor=2.0),
    )
    g.set_entry_point("flaky")
    g.set_finish_point("flaky")

    res = g.compile().invoke({})
    assert res.status == "completed"
    assert res.values["ok"] is True
    assert res.trace is not None
    assert res.trace.records[0].attempts == 3


def test_budget_policy_recursion_node_exec_and_wall_time():
    # Infinite cycle -> RecursionLimitError
    g_loop = StateGraph({"n": ReducerChannel(add_int, lambda: 0)})
    g_loop.add_node("a", lambda s: {"n": 1})
    g_loop.add_node("b", lambda s: {"n": 1})
    g_loop.set_entry_point("a")
    g_loop.add_edge("a", "b")
    g_loop.add_edge("b", "a")

    with pytest.raises(RecursionLimitError):
        g_loop.compile(budget=BudgetPolicy(max_steps=4)).invoke({})

    # Excess node executions -> BudgetExceededError
    with pytest.raises(BudgetExceededError):
        g_loop.compile(budget=BudgetPolicy(max_steps=50, max_node_executions=3)).invoke({})

    # Wall time budget -> BudgetExceededError
    g_slow = StateGraph({"n": ReducerChannel(add_int, lambda: 0)})
    g_slow.add_node("slow", lambda s: (time.sleep(0.03), {"n": 1})[1])
    g_slow.set_entry_point("slow")
    g_slow.add_edge("slow", "slow")
    with pytest.raises(BudgetExceededError):
        g_slow.compile(budget=BudgetPolicy(max_steps=50, max_wall_time_s=0.04)).invoke({})


# ===========================================================================
# 9. All 4 Built-In Multi-Agent Topologies (Supervisor, Selector, Fanout, Swarm)
# ===========================================================================

def test_topology_supervisor():
    def supervisor(state, agents):
        msgs = state["messages"]
        if not msgs:
            return Command(goto="researcher", rationale="start with research perspective")
        if len(msgs) == 1:
            return Command(goto="engineer", rationale="add engineering perspective")
        return Command(goto=END, update={"converged": True}, rationale="both perspectives collected")

    graph = build_supervisor_graph(
        supervisor_fn=supervisor,
        agents={
            "researcher": lambda s: {"messages": ["researcher: replicate 1 baseline paper"]},
            "engineer": lambda s: {"messages": ["engineer: ship 1 deployable project"]},
        },
        max_rounds=5,
    )
    res = graph.invoke({}, thread_id="sup-1")
    assert res.status == "completed"
    assert res.values["converged"] is True
    assert res.values["messages"] == [
        "researcher: replicate 1 baseline paper",
        "engineer: ship 1 deployable project",
    ]
    assert len(res.values["routing_log"]) == 3


def test_topology_selector_groupchat_anti_repeat_and_early_stop():
    seen_candidates: list[list[str]] = []

    def selector(state, candidates):
        seen_candidates.append(list(candidates))
        return candidates[0], f"picked {candidates[0]}"

    graph = build_selector_groupchat_graph(
        selector_fn=selector,
        agents={
            "t_positioning": lambda s: {"messages": ["pos: tier list"]},
            "t_exam": lambda s: {"messages": ["exam: 408 schedule"]},
        },
        termination_fn=lambda s: len(s["messages"]) >= 2,
        allow_consecutive_repeat=False,
        max_rounds=6,
    )
    res = graph.invoke({}, thread_id="sel-1")
    assert res.status == "completed"
    assert res.values["converged"] is True
    assert res.values["end_reason"] == "converged"
    assert res.values["messages"] == ["pos: tier list", "exam: 408 schedule"]
    # Second round candidate list excluded t_positioning (anti-repeat)
    assert seen_candidates == [["t_positioning", "t_exam"], ["t_exam"]]


def test_topology_parallel_fanout_multi_round():
    def planner(state):
        r = state["round"] + 1
        return [
            {"teacher": "T01", "round": r, "topic": state["context"]["topic"]},
            {"teacher": "T05", "round": r, "topic": state["context"]["topic"]},
            {"teacher": "T09", "round": r, "topic": state["context"]["topic"]},
        ]

    def worker(payload):
        return {"teacher": payload["teacher"], "round": payload["round"], "point": f"{payload['teacher']}-r{payload['round']}"}

    def aggregator(state):
        outs = state["parallel_outputs"]
        cur_round = state["round"]
        summary = ",".join(item["point"] for item in outs)
        return {
            "messages": [f"round{cur_round}:{summary}"],
            "consensus": summary,
            "converged": cur_round >= 2,
        }

    graph = build_parallel_fanout_graph(
        planner_fn=planner,
        worker_fn=worker,
        aggregator_fn=aggregator,
        max_rounds=4,
    )
    res = graph.invoke({"context": {"topic": "research_vs_engineering"}}, thread_id="fan-1")
    assert res.status == "completed"
    assert res.values["round"] == 2
    assert res.values["converged"] is True
    assert res.values["messages"] == [
        "round1:T01-r1,T05-r1,T09-r1",
        "round2:T01-r2,T05-r2,T09-r2",
    ]


def test_topology_swarm_handoff_async():
    async def triage(s):
        return Command(
            update={"messages": ["triage->positioning"]},
            goto="positioning",
            rationale="student asked school tiers",
        )

    async def positioning(s):
        return Command(
            update={"messages": ["positioning->career"]},
            goto="career",
            rationale="need job ROI check",
        )

    async def career(s):
        return Command(
            update={"messages": ["career: final advice"], "converged": True},
            goto=END,
            rationale="complete",
        )

    graph = build_swarm_handoff_graph(
        agents={"triage": triage, "positioning": positioning, "career": career},
        entry_agent="triage",
        max_handoffs=6,
    )
    res = asyncio.run(graph.ainvoke({}, thread_id="swarm-1"))
    assert res.status == "completed"
    assert res.values["active_agent"] == "career"
    assert res.values["messages"] == [
        "triage->positioning",
        "positioning->career",
        "career: final advice",
    ]
    assert [e["to"] for e in res.values["routing_log"]] == ["positioning", "career", "END"]


# ===========================================================================
# 10. Plugin Registry, Lifecycle Hooks & Host Facade Hot-Swap / Disable Parity
# ===========================================================================

def test_plugin_registry_hooks_and_facade_hot_swap_disable_parity():
    hook_events: list[str] = []

    class RecordingHooks(OrchestratorHooks):
        def on_step_start(self, step, tasks, state):
            hook_events.append(f"start:{step}:{[t.node for t in tasks]}")

        def on_step_end(self, step, records, state, checkpoint):
            hook_events.append(f"end:{step}:{[r.node for r in records]}")

        def on_interrupt(self, step, interrupts, state):
            hook_events.append(f"interrupt:{step}:{interrupts[0].node}")

    reg = create_default_registry()
    names = {p["name"] for p in reg.list_plugins()}
    assert names == {"supervisor", "selector", "parallel_fanout", "swarm"}

    with pytest.raises(PluginNotFoundError):
        reg.get("nonexistent")

    # Register & unregister custom plugin
    custom = FunctionTopologyPlugin(
        name="custom_sup", topology="supervisor", factory=build_supervisor_graph, description="custom"
    )
    reg.register(custom)
    assert "custom_sup" in reg
    assert reg.unregister("custom_sup") is True
    assert "custom_sup" not in reg

    # Host facade: enabled -> hot_swap -> disable -> detach
    legacy_calls: list[str] = []

    def legacy_roundtable(topic: str) -> dict[str, Any]:
        legacy_calls.append(topic)
        return {"mode": "legacy", "topic": topic}

    facade = OrchestratorHostFacade(
        registry=reg,
        active_plugin="supervisor",
        enabled=True,
        fallback_fn=legacy_roundtable,
    )

    # 1. Run via supervisor plugin with hooks
    mode1, out1 = facade.execute(
        inputs={},
        build_kwargs={
            "supervisor_fn": lambda s, a: END if s["messages"] else "t1",
            "agents": {"t1": lambda s: {"messages": ["sup-t1"]}},
            "hooks": RecordingHooks(),
        },
        thread_id="fac-1",
    )
    assert mode1 == "supervisor"
    assert out1.values["messages"] == ["sup-t1"]
    assert any(e.startswith("start:1:") for e in hook_events)
    assert any(e.startswith("end:1:") for e in hook_events)

    # 2. Hot-swap to swarm at runtime without recreating facade
    prev = facade.hot_swap("swarm")
    assert prev == "supervisor"
    assert facade.active_plugin_name == "swarm"
    mode2, out2 = facade.execute(
        inputs={},
        build_kwargs={
            "agents": {"a": lambda s: Command(update={"messages": ["swarm-a"]}, goto=END)},
            "entry_agent": "a",
        },
        thread_id="fac-2",
    )
    assert mode2 == "swarm"
    assert out2.values["messages"] == ["swarm-a"]

    # 3. Disable orchestrator -> transparent fallback to host legacy function
    facade.disable()
    assert facade.enabled is False
    mode3, out3 = facade.execute(
        inputs={}, build_kwargs={}, fallback_args=("postgrad-vs-job",)
    )
    assert mode3 == "legacy_fallback"
    assert out3 == {"mode": "legacy", "topic": "postgrad-vs-job"}
    assert legacy_calls == ["postgrad-vs-job"]

    # 4. Detach completely -> async aexecute also falls back cleanly
    facade.detach()
    assert facade.active_plugin_name is None
    mode4, out4 = asyncio.run(
        facade.aexecute(inputs={}, build_kwargs={}, fallback_args=("async-legacy",))
    )
    assert mode4 == "legacy_fallback"
    assert out4 == {"mode": "legacy", "topic": "async-legacy"}


def test_async_sqlite_crash_recovery_hooks_and_time_travel(tmp_path: Path):
    db_path = tmp_path / "async_ckpt.sqlite3"
    err_log: list[tuple[int, str, str]] = []
    calls = {"a": 0, "b": 0}
    boom = {"on": True}

    class ErrHooks(OrchestratorHooks):
        def on_error(self, step, node, error):
            err_log.append((step, node, type(error).__name__))

    def make():
        g = StateGraph({"log": ReducerChannel(append_list, list)})

        async def a(s):
            calls["a"] += 1
            return {"log": ["a"]}

        async def b(s):
            calls["b"] += 1
            if boom["on"]:
                raise ValueError("async boom")
            return {"log": ["b"]}

        g.add_node("a", a)
        g.add_node("b", b)
        g.set_entry_point("a")
        g.add_edge("a", "b")
        g.set_finish_point("b")
        return g.compile(checkpointer=SQLiteCheckpointStore(db_path), hooks=ErrHooks())

    async def _run():
        g1 = make()
        with pytest.raises(ValueError, match="async boom"):
            await g1.ainvoke({}, thread_id="async-crash")
        boom["on"] = False
        g2 = make()
        res = await g2.ainvoke(None, thread_id="async-crash")
        hist = g2.get_history("async-crash")
        step1_snap = g2.get_state("async-crash", checkpoint_id=hist[1].checkpoint_id)
        return res, hist, step1_snap

    res, hist, step1_snap = asyncio.run(_run())
    assert len(hist) == 3
    assert res.status == "completed"
    assert res.values["log"] == ["a", "b"]
    assert calls == {"a": 1, "b": 2}
    assert err_log == [(2, "b", "ValueError")]
    assert step1_snap is not None and step1_snap.values["log"] == ["a"]


def test_sync_stream_events_and_installable_metadata():
    g = StateGraph({"log": ReducerChannel(append_list, list)})
    g.add_node("n1", lambda s: {"log": ["1"]})
    g.add_node("n2", lambda s: {"log": ["2"]})
    g.set_entry_point("n1")
    g.add_edge("n1", "n2")
    g.set_finish_point("n2")
    events = list(g.compile().stream({}, thread_id="stream-1"))
    types = [e.event_type for e in events]
    assert types == [
        "step_start", "task_end", "step_end",
        "step_start", "task_end", "step_end",
        "completed",
    ]
    assert events[-1].state_values["log"] == ["1", "2"]


# ===========================================================================
# 11. Verifier Regression Tests (Defects #1 - #7)
# ===========================================================================

def test_reg1_missing_sentinel_deepcopy_sqlite_and_inmemory(tmp_path: Path):
    assert copy.copy(MISSING) is MISSING
    assert copy.deepcopy(MISSING) is MISSING

    seen_keys: list[set[str]] = []

    def build_graph(store):
        g = StateGraph({
            "unset": LastValue(),
            "flash": EphemeralChannel(),
            "done": LastValue(default=False),
        })

        def step1(s):
            seen_keys.append(set(s.keys()))
            assert "unset" not in s and "flash" not in s
            return {"flash": "ping"}

        def step2(s):
            assert "unset" not in s
            assert s["flash"] == "ping"
            return {"done": True}

        g.add_node("step1", step1)
        g.add_node("step2", step2)
        g.set_entry_point("step1")
        g.add_edge("step1", "step2")
        g.set_finish_point("step2")
        return g.compile(checkpointer=store)

    # Both SQLiteCheckpointStore and InMemoryCheckpointStore preserve MISSING cleanly
    for label, store in (
        ("sqlite", SQLiteCheckpointStore(tmp_path / "missing.sqlite3")),
        ("mem", InMemoryCheckpointStore()),
    ):
        c = build_graph(store)
        res = c.invoke({}, thread_id=f"missing-{label}")
        assert res.status == "completed"
        assert res.values == {"done": True}
        snap = c.get_state(f"missing-{label}")
        assert snap is not None
        assert "unset" not in snap.values and "flash" not in snap.values


def test_reg2_dynamic_interrupt_in_parallel_superstep_sync_and_async():
    def make_parallel_graph():
        g = StateGraph({"log": ReducerChannel(append_list, list)})
        g.add_node("node_a", lambda s: {"log": ["a_ok"]})

        def node_b(s):
            ans = interrupt({"who": "node_b"})
            return {"log": [f"b:{ans}"]}

        g.add_node("node_b", node_b)
        g.add_edge(START, "node_a")
        g.add_edge(START, "node_b")
        g.set_finish_point("node_a")
        g.set_finish_point("node_b")
        return g.compile(checkpointer=InMemoryCheckpointStore())

    # Sync: node_b (second task in parallel superstep) interrupts and resumes cleanly
    c_sync = make_parallel_graph()
    r1 = c_sync.invoke({}, thread_id="par-sync")
    assert r1.status == "interrupted"
    assert [i.node for i in r1.interrupts] == ["node_b"]
    r2 = c_sync.invoke(Command(resume="approved"), thread_id="par-sync")
    assert r2.status == "completed"
    assert r2.values["log"] == ["a_ok", "b:approved"]

    # Async: identical behavior + multi-node simultaneous dynamic interrupt
    async def _run_async():
        c_async = make_parallel_graph()
        a1 = await c_async.ainvoke({}, thread_id="par-async")
        assert a1.status == "interrupted"
        assert [i.node for i in a1.interrupts] == ["node_b"]
        a2 = await c_async.ainvoke(Command(resume="yes_async"), thread_id="par-async")
        assert a2.status == "completed"
        assert a2.values["log"] == ["a_ok", "b:yes_async"]

        # Both parallel nodes dynamically interrupt simultaneously
        g_both = StateGraph({"log": ReducerChannel(append_list, list)})
        g_both.add_node("p1", lambda s: {"log": [f"p1:{interrupt('q1')}"]})
        g_both.add_node("p2", lambda s: {"log": [f"p2:{interrupt('q2')}"]})
        g_both.add_edge(START, "p1")
        g_both.add_edge(START, "p2")
        g_both.set_finish_point("p1")
        g_both.set_finish_point("p2")
        cb = g_both.compile(checkpointer=InMemoryCheckpointStore())
        b1 = await cb.ainvoke({}, thread_id="par-both")
        assert b1.status == "interrupted"
        assert {i.node for i in b1.interrupts} == {"p1", "p2"}
        b2 = await cb.ainvoke(Command(resume={"p1": "r1", "p2": "r2"}), thread_id="par-both")
        assert b2.status == "completed"
        assert b2.values["log"] == ["p1:r1", "p2:r2"]

    asyncio.run(_run_async())


def test_reg3_hitl_resume_none_and_terminal_checkpoint_persistence(tmp_path: Path):
    db_path = tmp_path / "hitl_term.sqlite3"

    def make(interrupt_before=(), interrupt_after=()):
        g = StateGraph({"val": LastValue(default=0), "log": ReducerChannel(append_list, list)})
        g.add_node("a", lambda s: {"val": 1, "log": ["a"]})
        g.add_node("b", lambda s: {"val": 2, "log": ["b"]})
        g.set_entry_point("a")
        g.add_edge("a", "b")
        g.set_finish_point("b")
        return g.compile(
            checkpointer=SQLiteCheckpointStore(db_path),
            interrupt_before=interrupt_before,
            interrupt_after=interrupt_after,
        )

    # 3a: resume interrupt_before with invoke(None) proceeds cleanly without re-interrupting
    c1 = make(interrupt_before=["b"])
    p1 = c1.invoke({}, thread_id="t-none")
    assert p1.status == "interrupted"
    p2 = c1.invoke(None, thread_id="t-none")
    assert p2.status == "completed"
    assert p2.values == {"val": 2, "log": ["a", "b"]}

    # 3b: resume interrupt_before with Command(update=..., goto=END) persists terminal checkpoint
    c2 = make(interrupt_before=["b"])
    q1 = c2.invoke({}, thread_id="t-end")
    assert q1.status == "interrupted"
    q2 = c2.invoke(Command(update={"val": 99}, goto=END), thread_id="t-end")
    assert q2.status == "completed"
    assert q2.values["val"] == 99
    reloaded = make(interrupt_before=["b"]).get_state("t-end")
    assert reloaded is not None
    assert reloaded.values["val"] == 99
    assert reloaded.pending_interrupts == ()
    assert reloaded.next_tasks == ()

    # 3c: resume interrupt_after on terminal node persists cleared pending_interrupts
    c3 = make(interrupt_after=["b"])
    z1 = c3.invoke({}, thread_id="t-after-term")
    assert z1.status == "interrupted"
    assert z1.interrupts[0].when == "after"
    z2 = c3.invoke(Command(resume="ack"), thread_id="t-after-term")
    assert z2.status == "completed"
    reloaded3 = make(interrupt_after=["b"]).get_state("t-after-term")
    assert reloaded3 is not None
    assert reloaded3.pending_interrupts == ()
    assert reloaded3.next_tasks == ()


def test_reg4_patterns_parallel_delegation_and_fanout_worker_command(tmp_path: Path):
    # 4a: supervisor delegating in parallel to ["a", "b"] must not raise LastValue conflict
    def sup(state, agents):
        if not state["messages"]:
            return Command(goto=["a", "b"], rationale="parallel specialist review")
        return Command(goto=END, update={"converged": True})

    g_sup = build_supervisor_graph(
        supervisor_fn=sup,
        agents={
            "a": lambda s: {"messages": ["from_a"]},
            "b": lambda s: {"messages": ["from_b"]},
        },
        checkpointer=SQLiteCheckpointStore(tmp_path / "sup_par.sqlite3"),
    )
    res_sup = g_sup.invoke({}, thread_id="sup-par")
    assert res_sup.status == "completed"
    assert res_sup.values["messages"] == ["from_a", "from_b"]
    assert res_sup.values["active_agent"] == "b"

    # 4b: fanout worker returning Command must preserve Command & serialize cleanly in SQLite
    g_fan = build_parallel_fanout_graph(
        planner_fn=lambda s: [{"k": 1}, {"k": 2}],
        worker_fn=lambda p: Command(
            update={"parallel_outputs": [f"cmd-{p['k']}"]},
            goto="aggregator",
            rationale="direct worker command",
        ),
        aggregator_fn=lambda s: {"messages": [",".join(s["parallel_outputs"])], "converged": True},
        checkpointer=SQLiteCheckpointStore(tmp_path / "fan_cmd.sqlite3"),
    )
    res_fan = g_fan.invoke({}, thread_id="fan-cmd")
    assert res_fan.status == "completed"
    assert res_fan.values["messages"] == ["cmd-1,cmd-2"]


def test_reg5_stream_and_astream_zero_memory_leak():
    g = StateGraph({"x": LastValue(default=0)})
    g.add_node("inc", lambda s: {"x": s["x"] + 1})
    g.set_entry_point("inc")
    g.set_finish_point("inc")
    compiled = g.compile()

    for i in range(30):
        events = list(compiled.stream({"x": i}, thread_id=f"s-{i}"))
        assert events[-1].state_values["x"] == i + 1

    async def _run():
        for i in range(30):
            events = [ev async for ev in compiled.astream({"x": i}, thread_id=f"a-{i}")]
            assert events[-1].state_values["x"] == i + 1

    asyncio.run(_run())
    assert not hasattr(compiled, "_last_result_by_thread")


def test_reg6_public_barrier_channel_auto_consumes_in_cycles():
    gate_seen_in_p1: list[bool] = []
    gate_seen_in_join: list[list[str] | None] = []

    g = StateGraph({
        "round": ReducerChannel(add_int, lambda: 0),
        "gate": BarrierChannel(["p1", "p2"]),
    })

    def p1(s):
        gate_seen_in_p1.append("gate" in s)
        return {"gate": "p1"}

    def p2(s):
        return {"gate": "p2"}

    def join(s):
        gate_seen_in_join.append(s.get("gate"))
        if s["round"] + 1 >= 2:
            return Command(update={"round": 1}, goto=END)
        return Command(update={"round": 1}, goto=["p1", "p2"])

    g.add_node("p1", p1)
    g.add_node("p2", p2)
    g.add_node("join", join)
    g.add_edge(START, "p1")
    g.add_edge(START, "p2")
    g.add_edge(["p1", "p2"], "join")

    res = g.compile().invoke({})
    assert res.status == "completed"
    assert res.values["round"] == 2
    # In BOTH rounds, p1 never sees a stale ready barrier, while join sees ["p1", "p2"]!
    assert gate_seen_in_p1 == [False, False]
    assert gate_seen_in_join == [["p1", "p2"], ["p1", "p2"]]
    assert "gate" not in res.values


def test_reg7_facade_enable_checks_registry_after_unregister():
    reg = create_default_registry()
    facade = OrchestratorHostFacade(registry=reg, active_plugin="supervisor", enabled=True)
    facade.disable()
    assert reg.unregister("supervisor") is True
    with pytest.raises(PluginNotFoundError):
        facade.enable()


