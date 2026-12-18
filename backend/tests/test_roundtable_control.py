import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from roundtable.engine import (
    MemoryBot,
    RoundtableEngine,
    bigram_jaccard,
    detect_role_flip,
    factscore_verify,
    to_third_person,
)


def test_student_input_is_never_blocked_or_scolded(monkeypatch):
    """Supervisor 监督的是小模型老师的输出，绝不拦截或教育学生的输入。"""
    engine = RoundtableEngine()
    monkeypatch.setattr(
        engine,
        "generate",
        lambda system, user, max_new_tokens=130, temperature=0.0: (
            "先不用给自己太大压力，你可以先把每天备考和生活的时间分开安排，留出固定放松时段。",
            0.88,
        ),
    )
    session = engine.create_session("我想考研，计算机专业，担心408复习时间不够。", ["T03_exam", "T10_wellbeing"])
    list(engine.chat(session, "我想考研，计算机专业，担心408复习时间不够。"))
    events = list(engine.chat(session, "顺便问下，本科期间要不要谈恋爱？", teacher_rounds=1, speakers_per_round=1))

    assert not any(e["type"] == "notice" for e in events)
    replies = [e for e in events if e["type"] == "reply"]
    assert len(replies) == 1
    assert "顺便问下，本科期间要不要谈恋爱？" in session.facts


def test_supervisor_audits_and_rewrites_repetitive_teacher(monkeypatch):
    """Supervisor 检测到后发言老师与前位老师高度复读或反串时，必须触发重写。"""
    engine = RoundtableEngine()
    calls = {"n": 0}

    def fake_generate(system, user, max_new_tokens=130, temperature=0.0):
        calls["n"] += 1
        if calls["n"] == 1:
            return "你目前成绩排名中等，建议先把院校按冲稳保分成三档，逐一核对招生专业目录。", 0.9
        if calls["n"] == 2:
            # 模拟小模型老师照抄前一位老师
            return "你目前成绩排名中等，建议先把院校按冲稳保分成三档，逐一核对招生专业目录。", 0.9
        return "在初试复习节奏上，建议把每天六小时拆成数学三小时和专业课三小时，先刷核心考点。", 0.85

    monkeypatch.setattr(engine, "generate", fake_generate)
    session = engine.create_session("计算机大三排名中等想考研。", ["T01_positioning", "T03_exam"])
    events = list(engine.chat(session, "计算机大三排名中等想考研。", teacher_rounds=1, speakers_per_round=2))
    replies = [e for e in events if e["type"] == "reply"]
    assert len(replies) == 2
    assert replies[1]["rewritten"] is True
    assert bigram_jaccard(replies[0]["text"], replies[1]["text"]) < 0.25


def test_teacher_rounds_and_speakers_control(monkeypatch):
    """验证开关参数：每次学生输入时可精确控制老师输出轮数和每轮人数。"""
    engine = RoundtableEngine()
    idx = {"i": 0}
    distinct_replies = [
        "院校梯度上，你先按冲稳保各列两所目标校，核对专业目录是否考统考科目。",
        "复习节奏上，建议先把数学和数据结构放上午高效时段，每周日复盘一次错题。",
        "补充一个风险点，如果冲刺档院校专业课自命题难度大，务必十月前做完真题评估。",
        "另外要注意时间止损，每天保证连续整块学习时间，避免频繁切换科目拉低效率。",
    ]

    def fake_generate(system, user, max_new_tokens=130, temperature=0.0):
        txt = distinct_replies[idx["i"] % len(distinct_replies)]
        idx["i"] += 1
        return txt, 0.9

    monkeypatch.setattr(engine, "generate", fake_generate)
    session = engine.create_session("计算机大三想考研。", ["T01_positioning", "T03_exam"])

    # 单轮单人：把话语权留给学生
    ev1 = list(engine.chat(session, "每天只有五小时够吗？", teacher_rounds=1, speakers_per_round=1))
    assert len([e for e in ev1 if e["type"] == "reply"]) == 1
    assert not any(e["type"] == "subround" for e in ev1)

    # 多轮多人：2 轮 × 2 位老师 = 4 条发言 + 2 次轮次分隔
    ev2 = list(engine.chat(session, "那选校和复习怎么平衡？", teacher_rounds=2, speakers_per_round=2))
    assert len([e for e in ev2 if e["type"] == "subround"]) == 2
    assert len([e for e in ev2 if e["type"] == "reply"]) == 4


def test_memory_bot_extracts_and_updates_student_facts():
    bot = MemoryBot()
    first = bot.extract("我是计算机专业大三，每天能学6小时，准备考研。", 1)
    assert {item["key"] for item in first} >= {"专业与年级", "可用时间", "升学目标"}

    merged = bot.merge([], first)
    second = bot.extract("我排名前20%，更想留在本地。", 2)
    merged = bot.merge(merged, second)
    assert any(item["key"] == "成绩与排名" for item in merged)
    assert all(item["source"] == "student" for item in merged)


def test_camel_third_person_and_role_flip_guard():
    assert "该学生" in to_third_person("我是电子信息研一，我在犹豫要不要读博。")
    assert detect_role_flip("郑老师，您好！我是电子信息研一，我在犹豫要不要申请读博。")
    assert not detect_role_flip("从读博路径看，建议你先确认目标课题组的论文要求。")


def test_selfrag_grade_filter_and_factscore_verify():
    engine = RoundtableEngine()
    hits = engine._retrieve("计算机专业大三考研怎么准备", student_grades={"大三"})
    assert all("大一" not in (h["question"] + h["answer"]) for h in hits)

    cleaned, flags, score = factscore_verify(
        "建议你先梳理专业课短板。大一阶段可以慢慢来。推荐报考清华大学。",
        context="计算机专业大三想考研",
        student_grades={"大三"},
    )
    assert "清华大学" not in cleaned and "大一" not in cleaned
    assert score < 0.5 and len(flags) == 2
