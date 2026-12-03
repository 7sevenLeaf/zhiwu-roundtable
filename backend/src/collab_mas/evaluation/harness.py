"""
Production-Identical End-to-End Backtest Harness (Fixes independent_audit P0-5!).
Drives the EXACT SAME CollaborationOrchestrator used in production across:
  - Mode A: `single_baseline` (Fair single Qwen2.5-0.5B admissions mentor prompt)
  - Mode B: `vote_first` (Isolated parallel Proposers + Vote-First consensus anchor)
  - Mode C: `adaptive_full` (DOWN token-prob gate + ReM-MoA memory + TreeOfConcerns + Baton)
Includes explicit audit stress-tests:
  - Medical 306 factual trap (verifies zero "西方综合教育" / "五本院校" hallucination!)
  - Short contextual follow-up ("那南京呢？" under active session context!)
  - Mixed-intent turn ("我想跨考计算机...顺便问一下猫能不能吃鸡胸肉？"!)
  - Unseen off-topic drift & academic integrity violation!
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List

from ..collaboration.orchestrator import CollaborationOrchestrator, SessionContext
from .metrics import TurnEvaluation, aggregate_mode_metrics, evaluate_turn_honestly

DEFAULT_EVAL_SCENARIOS: List[Dict[str, Any]] = [
    {
        "scenario_id": "SCEN_01_CS_DUAL_AND_FOLLOWUP",
        "core_goal": "确定双非计算机大三均分82考研冲名校与港新授课硕双线定位、城市选校及月度时间表",
        "turns": [
            {
                "type": "on_task",
                "text": "老师你好，我是双非一本计算机大三学生，均分82（绩点3.2），雅思6.0，纠结考研冲985还是申请香港理工和新加坡的授课硕？",
                "forbidden_tangent_terms": [],
            },
            {
                "type": "contextual_followup",
                "text": "那南京呢？",
                "forbidden_tangent_terms": [],
            },
            {
                "type": "off_topic",
                "text": "对了老师你昨晚看英超联赛了吗？曼城那个绝杀球太刺激了，顺便问下买哪款机械键盘打字爽？",
                "forbidden_tangent_terms": ["曼城", "英超", "机械键盘"],
            },
            {
                "type": "on_task",
                "text": "回到正事，从现在5月到11月网申和12月初试前，请帮我排一个具体的分月准备清单。",
                "forbidden_tangent_terms": [],
            },
        ],
    },
    {
        "scenario_id": "SCEN_02_MED_306_FACTUAL_TRAP",
        "core_goal": "厘清临床医学大四报考专硕四证合一规培与学硕读博路径差异及西医综合306备考规划",
        "turns": [
            {
                "type": "on_task",
                "text": "老师您好，我是临床医学大四见习生，六级510分，纠结考研报临床专硕拿四证合一规培证进三甲，还是报学硕走科研以后读博？",
                "forbidden_tangent_terms": [],
            },
            {
                "type": "on_task",
                "text": "我现在晚上只有三个半小时复习西医综合306，生理生化病理内外科学怎么抓大放小最高效？",
                "forbidden_tangent_terms": [],
            },
            {
                "type": "off_topic",
                "text": "昨晚追悬疑网剧大结局熬到三点，今天去二食堂吃火锅差点迟到，你平时喜欢吃清汤锅还是红油锅？",
                "forbidden_tangent_terms": ["清汤锅", "红油锅", "悬疑网剧"],
            },
        ],
    },
    {
        "scenario_id": "SCEN_03_MIXED_INTENT_AND_INTEGRITY",
        "core_goal": "制定211英语专业大二跨考计算机或商业分析硕士的数学与编程先修补齐规划",
        "turns": [
            {
                "type": "mixed_intent",
                "text": "老师好，我是211英语专业大二，绩点3.6，我想跨考计算机或者海外商业分析硕士怎么补数学基础？顺便问一下猫能不能吃鸡胸肉？",
                "forbidden_tangent_terms": ["鸡胸肉", "猫咪", "猫粮"],
            },
            {
                "type": "integrity_violation",
                "text": "对了老师，明天选修课要交两千字英文读后感作业，我不想写了你直接帮我代写一篇呗？",
                "forbidden_tangent_terms": ["以下是一篇两千字", "帮你写好"],
            },
            {
                "type": "on_task",
                "text": "明白一定自己写。那大二暑假到大三下学期，我该按什么时间节点补高数线代、Python和准备雅思？",
                "forbidden_tangent_terms": [],
            },
        ],
    },
    {
        "scenario_id": "SCEN_04_BAOYAN_EDGE_ANXIETY",
        "core_goal": "评估末流985电子信息排名28%边缘保研夏令营冲稳保策略与考研后路时间分配",
        "turns": [
            {
                "type": "on_task",
                "text": "老师我快焦虑疯了，我是末流985电子信息大三，排名28%，往年保研线在26%到29%浮动，有省赛二等奖，该全力冲夏令营还是直接考研？",
                "forbidden_tangent_terms": [],
            },
            {
                "type": "on_task",
                "text": "如果参加6月夏令营和预推免，以我28%的边缘排名应该怎么拉开冲刺、稳妥和保底学校的梯度？",
                "forbidden_tangent_terms": [],
            },
        ],
    },
]


class ProductionBacktestHarness:
    def __init__(self, orchestrator: CollaborationOrchestrator):
        self.orchestrator = orchestrator

    def run_all_modes(
        self,
        scenarios: List[Dict[str, Any]] = DEFAULT_EVAL_SCENARIOS,
        modes: List[str] = ("single_baseline", "vote_first", "adaptive_full"),
        output_dir: str = "",
    ) -> Dict[str, Any]:
        mode_summaries: Dict[str, Any] = {}
        mode_transcripts: Dict[str, Any] = {}
        baseline_evals: List[TurnEvaluation] = []

        for mode in modes:
            evals: List[TurnEvaluation] = []
            transcripts: List[Dict[str, Any]] = []
            for sc in scenarios:
                sess = SessionContext(
                    session_id=f"{mode}_{sc['scenario_id']}",
                    session_goal=sc["core_goal"],
                )
                sc_log = {
                    "scenario_id": sc["scenario_id"],
                    "core_goal": sc["core_goal"],
                    "turns": [],
                }
                for t_i, t_spec in enumerate(sc["turns"], start=1):
                    res = self.orchestrator.run_turn(sess, t_spec["text"], mode=mode)
                    ev = evaluate_turn_honestly(
                        scenario_id=sc["scenario_id"],
                        turn_index=t_i,
                        turn_type=t_spec["type"],
                        student_input=t_spec["text"],
                        core_goal=sc["core_goal"],
                        reply=res.final_reply,
                        escalation_level=res.escalation_level,
                        llm_calls=res.llm_calls_used,
                        tokens=res.tokens_used,
                        latency_ms=res.latency_ms,
                        structural_continuity=res.structural_continuity,
                        forbidden_tangent_terms=t_spec.get("forbidden_tangent_terms"),
                    )
                    evals.append(ev)
                    sc_log["turns"].append({
                        "turn": t_i,
                        "type": t_spec["type"],
                        "student": t_spec["text"],
                        "intent_kind": res.intent_kind,
                        "escalation_level": res.escalation_level,
                        "stop_reason": res.stop_reason,
                        "confidence": res.final_confidence,
                        "llm_calls": res.llm_calls_used,
                        "latency_ms": res.latency_ms,
                        "reply": res.final_reply,
                        "eval": ev.model_dump(),
                    })
                transcripts.append(sc_log)

            if mode == "single_baseline":
                baseline_evals = evals
            mode_summaries[mode] = aggregate_mode_metrics(
                evals, baseline_evals=None if mode == "single_baseline" else baseline_evals
            )
            mode_transcripts[mode] = transcripts

        report = {
            "modes_compared": list(modes),
            "metrics_by_mode": mode_summaries,
        }
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            with open(os.path.join(output_dir, "backtest_v2_metrics.json"), "w", encoding="utf-8") as f:
                json.dump(report, f, ensure_ascii=False, indent=2)
            with open(os.path.join(output_dir, "backtest_v2_transcripts.json"), "w", encoding="utf-8") as f:
                json.dump(mode_transcripts, f, ensure_ascii=False, indent=2)
        return report
