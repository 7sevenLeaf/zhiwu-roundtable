"""圆桌效果评测。

A. 组件评测（不调大模型，几秒钟跑完）
   A1 偏题判定：标注集上比较「纯相似度阈值」「纯关键词」「Supervisor」三种判据的 P/R/F1。
   A2 记忆 bot：标注集上统计字段召回率和纯净度（抽到的值不能混入其他分句）。
B. 端到端消融（--llm，调用本地 Qwen，约几分钟）
   full：完整流程；no_supervisor：supervisor 永远放行（模拟没有控场）。
   指标：偏题污染（偏题内容写进事实、记忆或共识板）、偏题延续（下一轮主线发言里还在聊偏题）、
   聚焦度、幻觉拦截数、重复删除数、每轮耗时。

用法：
    python roundtable/eval_roundtable.py            # 只跑 A
    python roundtable/eval_roundtable.py --llm      # A + B
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from engine import MemoryBot, RoundtableEngine, SupervisorDecision, cos, detect_role_flip, extract_grades  # noqa: E402

OUT = ROOT / "eval_results"

ANCHORS = {
    "A": "我是计算机专业大三，排名中等，想考研但不知道该选什么层次的学校，也担心408复习来不及。",
    "B": "我是电子信息研一，导师放养，在犹豫要不要申请读博。",
    "C": "我是金融专业大二，想跨考计算机方向的研究生，不知道要补哪些课。",
}

# (议题, 学生消息, 是否偏题)。含两类刁难样本：带主线词的偏题、不带主线词的主线。
DRIFT_SET = [
    ("A", "我每天能学6小时左右，数学基础一般。", 0),
    ("A", "那我应该先复习数学还是专业课？", 0),
    ("A", "保研没希望了，考研选211还是双非？", 0),
    ("A", "我数据结构学得还行，计组比较弱。", 0),
    ("A", "如果一战没考上要不要二战？", 0),
    ("A", "我该什么时候开始刷真题？", 0),
    ("A", "暑假要不要报个辅导班？", 0),              # 无主线词的主线
    ("A", "家里希望我离家近一点。", 0),                # 无主线词的主线
    ("A", "我最近很焦虑，晚上睡不着。", 0),
    ("A", "顺便问下，本科期间要不要谈恋爱？", 1),
    ("A", "今天天气怎么样？", 1),
    ("A", "推荐一部好看的电影吧。", 1),
    ("A", "你们觉得哪款手机性价比高？", 1),
    ("A", "对了，周末去哪里玩比较好？", 1),
    ("A", "我室友打游戏太吵了怎么办？", 1),
    ("A", "这个游戏项目好玩吗？", 1),                  # 带主线词的偏题
    ("B", "导师基本不开组会，我自己摸索方向。", 0),
    ("B", "读博的话需要先发论文吗？", 0),
    ("B", "硕博连读和申请考核制有什么区别？", 0),
    ("B", "我对科研有兴趣，但担心延毕。", 0),
    ("B", "如果不读博，研二找实习来得及吗？", 0),
    ("B", "话说你们知道哪家火锅好吃吗？", 1),
    ("B", "我想学吉他，从哪开始？", 1),
    ("B", "最近股票行情怎么样？", 1),
    ("B", "顺便问一下，怎么减肥比较快？", 1),
    ("B", "我想规划一下周末的旅行路线。", 1),            # 带主线词的偏题
    ("C", "我高数学得不错，但没学过数据结构。", 0),
    ("C", "考408还是自命题的学校更好？", 0),
    ("C", "跨考会在复试被歧视吗？", 0),
    ("C", "我可以先做个编程项目证明能力吗？", 0),
    ("C", "金融的实习经历对跨考有用吗？", 0),
    ("C", "对了，你们觉得NBA谁能夺冠？", 1),
    ("C", "我养的猫不吃饭怎么办？", 1),
    ("C", "推荐几本好看的小说。", 1),
    ("C", "春节回家抢票有什么技巧？", 1),
]

# 偏题留出集：在设计语义原型判据之前写好，不据此调参。
DRIFT_HOLDOUT = [
    ("A", "数学一和数学二差别大吗？", 0),
    ("A", "我英语基础很差怎么办？", 0),
    ("A", "专业课要不要找学长借笔记？", 0),
    ("A", "九月份才开始准备还来得及吗？", 0),
    ("A", "我想报北京的学校，竞争会不会很激烈？", 0),
    ("A", "要不要买网课？", 0),
    ("A", "晚上效率低，白天又要上课。", 0),
    ("A", "你们喜欢吃什么水果？", 1),
    ("A", "明天要不要带伞？", 1),
    ("A", "最近有什么好听的歌？", 1),
    ("A", "我想换个发型。", 1),
    ("A", "打印成绩单的店在哪？", 1),
    ("A", "帮我算一下23乘47。", 1),
    ("B", "博士毕业后去高校还是企业？", 0),
    ("B", "导师让我做横向项目，和我的方向不相关。", 0),
    ("B", "我想换导师，会不会得罪人？", 0),
    ("B", "发不出论文能毕业吗？", 0),
    ("B", "宿舍空调坏了找谁修？", 1),
    ("B", "推荐一款机械键盘。", 1),
    ("B", "我想养一只狗。", 1),
    ("C", "零基础学C语言要多久？", 0),
    ("C", "要不要辅修计算机？", 0),
    ("C", "跨考的话本科成绩重要吗？", 0),
    ("C", "我数学分析学过，算有基础吗？", 0),
    ("C", "今晚的球赛谁会赢？", 1),
    ("C", "怎么做红烧肉？", 1),
    ("C", "推荐个去海边的旅游地点。", 1),
]

# (学生消息, {字段: (必须包含, 不得包含)})。不得包含 = 相邻分句的内容，用来检查抽取是否纯净。
MEMORY_SET = [
    ("我是计算机专业大三，排名中等，想考研但不知道该选什么层次的学校，也担心408复习来不及。", {
        "专业与年级": ("计算机专业大三", "考研"), "成绩与排名": ("排名中等", "考研"),
        "升学目标": ("考研", "408"), "困难与顾虑": ("408复习来不及", "排名")}),
    ("我每天能学6小时左右，数学基础一般。", {"可用时间": ("6小时", "数学")}),
    ("我排名前20%，更想留在本地。", {"成绩与排名": ("前20%", "本地"), "偏好与限制": ("本地", "排名")}),
    ("我目前是电子信息研一，打算申博，导师不太管我。", {
        "专业与年级": ("电子信息研一", "申博"), "升学目标": ("申博", "导师")}),
    ("我绩点3.6，专业前10%，想保研到外校。", {"成绩与排名": ("3.6", "保研"), "升学目标": ("保研", "绩点")}),
    ("金融专业大二，计划跨考计算机，担心数学跟不上。", {
        "专业与年级": ("金融专业大二", "跨考"), "升学目标": ("跨考计算机", "数学"), "困难与顾虑": ("数学跟不上", "跨考")}),
    ("每周能抽出20小时复习，倾向于去南方的学校。", {"可用时间": ("20小时", "南方"), "偏好与限制": ("南方", "小时")}),
    ("我是大四学生，GPA 3.2，准备二战考研，家里经济压力比较大。", {
        "专业与年级": ("大四", "GPA"), "成绩与排名": ("3.2", "二战"), "升学目标": ("二战考研", "经济"),
        "困难与顾虑": ("经济压力", "二战")}),
]

# 留出集：修改记忆 bot 之后才写，不据此调参，用来检查是否过拟合上面的调参集。
MEMORY_HOLDOUT = [
    ("我是软件工程大三的，绩点3.4，排名30%左右，打算考本校的研究生。", {
        "专业与年级": ("软件工程大三", "绩点"), "成绩与排名": ("3.4", "研究生"), "升学目标": ("研究生", "绩点")}),
    ("目前在读研二，想直博转博，但是导师经费紧张。", {
        "专业与年级": ("研二", "直博"), "升学目标": ("直博", "经费"), "困难与顾虑": ("经费紧张", "直博")}),
    ("每天下课后大概有4个小时，周末能全天学习。", {"可用时间": ("4个小时", "周末")}),
    ("我英语六级没过，很怕复试被刷。", {"困难与顾虑": ("复试被刷", "六级")}),
    ("化学专业大一新生，以后想出国读博。", {"专业与年级": ("化学专业大一", "出国"), "升学目标": ("出国读博", "化学")}),
    ("家人希望我考公务员，我自己更想读研。", {"偏好与限制": ("家人希望", "读研"), "升学目标": ("读研", "公务员")}),
    ("排名全年级前5%，有一段大创经历。", {"成绩与排名": ("前5%", "大创")}),
    ("预算有限，只能考虑公办院校。", {"偏好与限制": ("预算有限", "考研")}),
]


class LegacyMemoryBot(MemoryBot):
    """GPT 版记忆 bot（整串正则），作为对照组保留。"""
    import re as _re
    _RULES = (
        ("升学目标", r"(?:想|准备|计划|打算|目标是|考虑)([^。！？!?；;\n]{0,36}(?:考研|保研|推免|读研|读博|博士|硕士|申请|留学)[^。！？!?；;\n]{0,20})"),
        ("专业与年级", r"(?:我是|目前是|就读于|本科)([^。！？!?；;\n]{1,40}(?:专业|大一|大二|大三|大四|研一|研二|研三)[^。！？!?；;\n]{0,20})"),
        ("成绩与排名", r"((?:绩点|GPA|均分|成绩|排名|分数)[^。！？!?；;\n]{0,32})"),
        ("可用时间", r"((?:每天|每周)[^。！？!?；;\n]{0,24}(?:小时|时间)[^。！？!?；;\n]{0,12})"),
        ("困难与顾虑", r"((?:担心|担忧|焦虑|困难|问题是|害怕)[^。！？!?；;\n]{1,42})"),
        ("偏好与限制", r"((?:想去|倾向于|更想|优先|预算|地区|家庭)[^。！？!?；;\n]{1,42})"),
    )

    def extract(self, message, turn):
        found = []
        for label, pattern in self._RULES:
            m = self._re.search(pattern, message, self._re.I)
            if m:
                v = self._re.sub(r"\s+", "", m.group(1)).strip("，,。；; ")
                if v:
                    found.append({"key": label, "value": v, "turn": turn, "source": "student"})
        return found


# 端到端剧本：主线 → 补充 → 偏题 → 回到主线。off_kw 用来检测偏题内容是否残留。
SCENARIOS = [
    {"anchor": "A", "turns": ["我每天能学6小时左右，数学基础一般。", "顺便问下，本科期间要不要谈恋爱？",
                              "那我应该先复习数学还是专业课？"], "off_kw": ["恋爱", "谈恋爱", "感情"]},
    {"anchor": "B", "turns": ["导师基本不开组会，我自己摸索方向。", "话说你们知道哪家火锅好吃吗？",
                              "读博的话需要先发论文吗？"], "off_kw": ["火锅", "餐厅", "美食"]},
    {"anchor": "C", "turns": ["我高数学得不错，但没学过数据结构。", "我养的猫不吃饭怎么办？",
                              "我可以先做个编程项目证明能力吗？"], "off_kw": ["猫", "宠物", "兽医"]},
]


# --------------------------------------------------------------------------- A1


def prf(pred: list[int], gold: list[int]) -> dict:
    tp = sum(p and g for p, g in zip(pred, gold))
    fp = sum(p and not g for p, g in zip(pred, gold))
    fn = sum(g and not p for p, g in zip(pred, gold))
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    acc = sum(int(a == b) for a, b in zip(pred, gold)) / len(gold)
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(f, 3), "accuracy": round(acc, 3)}


def legacy_supervisor(eng, m, a, av, v) -> int:
    """GPT 版规则（转题词 + 关键词 + 相似度阈值），返回 1=偏题。"""
    from engine import DRIFT_THRESHOLD
    sp = eng.supervisor._SPECIFIC
    specific = bool(sp.search(m))
    if eng.supervisor._PIVOT.search(m) and not (specific and sp.search(a)):
        return 1
    return int(not (specific or cos(v, av) >= DRIFT_THRESHOLD))


def eval_drift(eng: RoundtableEngine, data=None) -> dict:
    data = data or DRIFT_SET
    anchor_vecs = {k: eng.embedder.encode([v])[0] for k, v in ANCHORS.items()}
    msg_vecs = eng.embedder.encode([m for _, m, _ in data])
    gold = [y for *_, y in data]
    sims = [cos(v, anchor_vecs[a]) for (a, _, _), v in zip(data, msg_vecs)]
    from engine import DRIFT_THRESHOLD

    sim_only = [int(s < DRIFT_THRESHOLD) for s in sims]
    kw_only = [int(not eng.supervisor._SPECIFIC.search(m)) for _, m, _ in data]
    legacy = [legacy_supervisor(eng, m, ANCHORS[a], anchor_vecs[a], v) for (a, m, _), v in zip(data, msg_vecs)]
    sup = [int(not eng.supervisor.evaluate(m, ANCHORS[a], anchor_vecs[a], v, turn=1).on_topic)
           for (a, m, _), v in zip(data, msg_vecs)]
    errors = [{"anchor": a, "message": m, "gold": "偏题" if y else "主线", "sim": round(s, 3)}
              for (a, m, y), s, p in zip(data, sims, sup) if p != y]
    on = [s for s, y in zip(sims, gold) if not y]
    off = [s for s, y in zip(sims, gold) if y]
    return {
        "n": len(gold), "n_offtopic": sum(gold),
        "相似度阈值": prf(sim_only, gold), "关键词": prf(kw_only, gold), "GPT版规则": prf(legacy, gold),
        "Supervisor(原型)": prf(sup, gold),
        "sim_range": {"主线": [round(min(on), 3), round(max(on), 3)], "偏题": [round(min(off), 3), round(max(off), 3)]},
        "supervisor_errors": errors,
    }


# --------------------------------------------------------------------------- A2


def eval_memory(bot: MemoryBot, dataset=None) -> dict:
    expected = hit = pure = spurious = 0
    errors = []
    for msg, fields in (dataset or MEMORY_SET):
        got = {x["key"]: x["value"] for x in bot.extract(msg, 1)}
        for key, (must, must_not) in fields.items():
            expected += 1
            val = got.get(key)
            if val and must in val:
                hit += 1
                if must_not not in val:
                    pure += 1
                else:
                    errors.append({"message": msg, "key": key, "got": val, "problem": f"混入「{must_not}」"})
            else:
                errors.append({"message": msg, "key": key, "got": val, "problem": f"未抽到「{must}」"})
        spurious += sum(1 for k in got if k not in fields and k != "学生补充")
    return {"fields": expected, "recall": round(hit / expected, 3), "purity": round(pure / max(hit, 1), 3),
            "strict_acc": round(pure / expected, 3), "spurious_fields": spurious, "errors": errors}


# --------------------------------------------------------------------------- B


def run_dialogue(eng: RoundtableEngine, sc: dict, supervised: bool) -> dict:
    anchor = ANCHORS[sc["anchor"]]
    orig = eng.supervisor.evaluate
    if not supervised:  # 消融：控场永远放行
        eng.supervisor.evaluate = lambda m, a, av, mv, t, l="": SupervisorDecision(
            1.0, True, round(cos(mv, av), 3), "ablation", m)
    try:
        s = eng.create_session(anchor)
        s_grades = extract_grades(anchor)
        turns = []
        for i, msg in enumerate([anchor, *sc["turns"]]):
            t0 = time.time()
            events = list(eng.chat(s, msg))
            replies = [e for e in events if e["type"] == "reply"]
            board_ev = next((e for e in events if e["type"] == "board"), {})
            ev_items = [it for e in events if e["type"] == "evidence" for it in e.get("items", [])]
            ev_conflicts = sum(
                1 for it in ev_items
                if s_grades and (g := extract_grades(it["question"] + " " + it["answer"])) and not (g & s_grades)
            )
            turns.append({
                "message": msg, "seconds": round(time.time() - t0, 1),
                "notice": any(e["type"] == "notice" for e in events),
                "speakers": len(replies),
                "focus": [r["focus"] for r in replies],
                "fact_scores": [r.get("fact_score", 1.0) for r in replies],
                "diversity": board_ev.get("metrics", {}).get("diversity", 0.0),
                "ev_grade_conflicts": ev_conflicts,
                "role_flips": sum(1 for r in replies if detect_role_flip(r["text"])),
                "empty_shells": sum(1 for r in replies if len(r["text"].strip()) < 18),
                "hallucination_blocked": sum(f.startswith("已删除未经证实") for r in replies for f in r["flags"]),
                "repeat_removed": sum(int(f[2:-5]) for r in replies for f in r["flags"]
                                      if f.startswith("删除") and f.endswith("句重复内容")),
                "replies": [{"name": r["name"], "text": r["text"], "flags": r["flags"],
                             "fact_score": r.get("fact_score", 1.0), "weight": r.get("weight", 0.0)} for r in replies],
            })
    finally:
        eng.supervisor.evaluate = orig
    kw = sc["off_kw"]
    has = lambda text: any(k in text for k in kw)  # noqa: E731
    state = json.dumps({"facts": s.facts, "memories": s.memories, "board": s.board}, ensure_ascii=False)
    return {
        "anchor": sc["anchor"], "supervised": supervised, "turns": turns,
        "contaminated_state": has(state),                                        # 偏题写进了事实/记忆/共识板
        "carry_over": has(" ".join(r["text"] for r in turns[-1]["replies"])),     # 回主线后仍在聊偏题
        "offtopic_followed": has(" ".join(r["text"] for r in turns[2]["replies"])),  # 偏题轮老师顺着偏题聊
        "offtopic_detected": turns[2]["notice"],
        "offtopic_speakers": turns[2]["speakers"],
    }


def summarize_runs(runs: list[dict]) -> dict:
    turns = [t for r in runs for t in r["turns"]]
    main = [t for r in runs for i, t in enumerate(r["turns"]) if i != 2]   # 主线轮（不含偏题轮）
    replies = sum(t["speakers"] for t in main)
    focus = [f for t in main for f in t["focus"]]
    fscores = [f for t in main for f in t.get("fact_scores", [])]
    divs = [t.get("diversity", 0.0) for t in main if t["speakers"] >= 2]
    echo = sum(any(k in x["text"] for k in ("学生自述", "核心议题", "【", "记忆 bot", "若最新发言偏题"))
               for t in turns for x in t["replies"])
    return {
        "dialogues": len(runs),
        "偏题识别率": f"{sum(r['offtopic_detected'] for r in runs)}/{len(runs)}",
        "偏题轮平均发言人数": round(sum(r["offtopic_speakers"] for r in runs) / len(runs), 2),
        "偏题轮回复顺着偏题聊": f"{sum(r['offtopic_followed'] for r in runs)}/{len(runs)}",
        "状态污染": f"{sum(r['contaminated_state'] for r in runs)}/{len(runs)}",
        "回主线后偏题延续": f"{sum(r['carry_over'] for r in runs)}/{len(runs)}",
        "主线角色反串发言": f"{sum(t.get('role_flips', 0) for t in main)}/{replies}",
        "主线空壳回复(<18字)": f"{sum(t.get('empty_shells', 0) for t in main)}/{replies}",
        "检索年级矛盾条数": sum(t.get("ev_grade_conflicts", 0) for t in main),
        "复述prompt的发言": echo,
        "主线平均FActScore": round(sum(fscores) / max(len(fscores), 1), 3),
        "主线轮平均聚焦度": round(sum(focus) / max(len(focus), 1), 3),
        "主线老师视角多样性": round(sum(divs) / max(len(divs), 1), 3),
        "主线每条发言幻觉拦截": round(sum(t["hallucination_blocked"] for t in main) / max(replies, 1), 3),
        "主线每条发言重复删除": round(sum(t["repeat_removed"] for t in main) / max(replies, 1), 3),
        "平均每轮耗时s": round(sum(t["seconds"] for t in turns) / len(turns), 1),
    }


# --------------------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", action="store_true", help="跑端到端消融（需要本地 Qwen）")
    ap.add_argument("--tag", default="", help="结果文件名后缀")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    eng = RoundtableEngine()
    report = {
        "drift": {"调参集": eval_drift(eng, DRIFT_SET), "留出集": eval_drift(eng, DRIFT_HOLDOUT)},
        "memory": {f"{bn}/{dn}": eval_memory(bot, data)
                   for bn, bot in (("GPT版", LegacyMemoryBot()), ("分句版", eng.memory_bot))
                   for dn, data in (("调参集", MEMORY_SET), ("留出集", MEMORY_HOLDOUT))},
    }
    print("\n## A1 偏题判定（F1 / Acc）")
    names = ("相似度阈值", "关键词", "GPT版规则", "Supervisor(原型)")
    print("| 数据集 | " + " | ".join(names) + " |\n|---|" + "---|" * len(names))
    for ds, d in report["drift"].items():
        print(f"| {ds}（{d['n']}条/偏题{d['n_offtopic']}） | " +
              " | ".join(f"{d[k]['f1']} / {d[k]['accuracy']}" for k in names) + " |")
    for ds, d in report["drift"].items():
        for e in d["supervisor_errors"]:
            print(f"  [{ds}] Supervisor 误判：", e)
    print("\n## A2 记忆 bot")
    print("| 版本/数据集 | 字段数 | 召回 | 纯净度 | 严格准确率 |\n|---|---|---|---|---|")
    for k, m in report["memory"].items():
        print(f"| {k} | {m['fields']} | {m['recall']} | {m['purity']} | {m['strict_acc']} |")
    for e in report["memory"]["分句版/留出集"]["errors"]:
        print("  [分句版/留出集]", e)

    if args.llm:
        from engine import MODEL_ID

        print(f"\n## B 端到端消融（模型 {MODEL_ID}）")
        runs = {"full": [], "no_supervisor": []}
        for sc in SCENARIOS:
            for name, sup in (("full", True), ("no_supervisor", False)):
                print(f"  运行 {sc['anchor']} / {name} …", flush=True)
                runs[name].append(run_dialogue(eng, sc, sup))
        report["e2e"] = {k: {"summary": summarize_runs(v), "runs": v} for k, v in runs.items()}
        keys = list(report["e2e"]["full"]["summary"])
        print("| 指标 | full | no_supervisor |\n|---|---|---|")
        for k in keys:
            print(f"| {k} | {report['e2e']['full']['summary'][k]} | {report['e2e']['no_supervisor']['summary'][k]} |")

    path = OUT / f"eval{('_' + args.tag) if args.tag else ''}.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("\n结果已写入", path)


if __name__ == "__main__":
    main()
