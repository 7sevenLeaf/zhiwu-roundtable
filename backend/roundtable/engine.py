"""圆桌会谈引擎：画像匹配 + 多智能体话题收敛 + 幻觉抑制。

论文落地架构（见 docs/papers/manifest.md，按引用量与相关系数筛选）：
1. 角色防错位（CAMEL, NeurIPS 2023）：第三人称学生档案 + 非对称 Inception Prompting + 角色反串检测与纠偏。
2. 去同质化讨论（ChatEval, ICLR 2024 + MAD_Liang, EMNLP 2024）：Simultaneous-Talk-with-Summarizer（同轮老师隔离独立发言、靠主持人汇总，避免顺序抄袭）+ 分角色采样温度多样性 + 空壳回复拦截。
3. 置信加权共识收敛（ReConcile, ACL 2024 + MAD_Du, ICML 2024）：校准权重 w_i + 分组主张聚类生成可溯源共识板 + 加权一致度收敛判定。
4. 事实忠实度与幻觉守卫（Self-RAG, ICLR 2024 + FActScore, EMNLP 2023 + CAD, NAACL 2024）：检索前年级/前提一致性门控（ISREL）+ 原子事实分解核查（FActScore）+ 可选上下文对比解码（CAD）。
5. 最高权重控场与记忆（Supervisor + MemoryBot）：领域/闲聊原型差值判偏题，偏题走确定性拉回模板不污染主线；分句式学生原话记忆抽取。
"""
from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import numpy as np

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
sys.path.insert(0, str(REPO / "src"))

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

def _pick_local_model() -> str:
    """优先 1.5B（中文更稳），本地权重不完整时退回 0.5B。可用环境变量 ROUNDTABLE_MODEL 指定。"""
    if os.environ.get("ROUNDTABLE_MODEL"):
        return os.environ["ROUNDTABLE_MODEL"]
    hub = Path.home() / ".cache" / "huggingface" / "hub"
    for mid in ("Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct"):
        snaps = hub / ("models--" + mid.replace("/", "--")) / "snapshots"
        if any(snaps.glob("*/*.safetensors")):
            return mid
    return "Qwen/Qwen2.5-0.5B-Instruct"


MODEL_ID = _pick_local_model()
EMBED_ID = os.environ.get("ROUNDTABLE_EMBED", "intfloat/multilingual-e5-base")
PANEL_SIZE = int(os.environ.get("ROUNDTABLE_PANEL", "3"))
SPEAKERS_PER_TURN = int(os.environ.get("ROUNDTABLE_SPEAKERS", "2"))
DRIFT_THRESHOLD = float(os.environ.get("ROUNDTABLE_DRIFT", "0.865"))     # 学生发言 vs 议题锚点
OFFTOPIC_THRESHOLD = float(os.environ.get("ROUNDTABLE_OFFTOPIC", "0.78"))  # 老师发言 vs 议题锚点
REPEAT_THRESHOLD = 0.95                                                    # 老师之间重复
EVIDENCE_MIN_SIM = 0.82
CONVERGE_AGREE = 0.88
MAX_REPLY_TOKENS = 130
CAD_ALPHA = float(os.environ.get("ROUNDTABLE_CAD_ALPHA", "0.0"))           # CAD (NAACL 2024) 对比解码权重


def _local_files_only() -> bool:
    """默认允许首次下载模型；离线验收时可显式锁定为仅使用本地缓存。"""
    return os.environ.get("ROUNDTABLE_LOCAL_FILES_ONLY", "false").lower() in {"1", "true", "yes"}

SPEAKER_TEMPS = (0.35, 0.65, 0.78, 0.85)                                   # 分角色采样多样性（打破 0.5B 贪心趋同）
ANTI_ECHO_PENALTY = 2.2                                                    # 对前位老师已用实词的 logit 抑制强度
PERSONA_PREFIX = {
    "T01_positioning": "从院校梯度和报考定位来看，",
    "T02_recommendation": "从保研资格和双线取舍来看，",
    "T03_exam": "从初试各科复习节奏来看，",
    "T04_cross": "从跨专业先修差距来看，",
    "T05_research": "从科研与项目经历呈现来看，",
    "T06_interview": "从复试面试官打分视角来看，",
    "T07_advisor": "从联系导师和套磁沟通来看，",
    "T08_phd": "从读博路径与投入成本来看，",
    "T09_career": "从就业岗位与学历回报来看，",
    "T10_wellbeing": "从心态调节和每日执行节奏来看，",
}
CLICHES = (
    "结合自己的兴趣和未来规划",
    "结合个人兴趣和未来规划",
    "非常有潜力的专业领域",
    "打下坚实的基础",
    "尊敬的同学们",
    "感谢您分享",
    "感谢你分享",
    "综合考虑多方面因素",
    "在学术道路上不断前行",
)
# 小模型最常凭空编造的名校词（学生原话未提及时在 logits 层直接抑制，根除幻觉）
HALLU_SCHOOLS = (
    "清华大学", "北京大学", "复旦大学", "上海交通大学", "浙江大学",
    "南京大学", "中国科学技术大学", "武汉大学", "中山大学", "华中科技大学",
    "哈尔滨工业大学", "中国人民大学", "北京航空航天大学", "同济大学",
)
_STOP_CHARS = set("的了是在你我他她它们和与及或也都很就要会能可以不没有把被让给对从到这那各每先再更最比如果因为所以但是而且虽然，。！？、：；“”‘’（）() \n\t")

_GEN_LOCK = threading.Lock()


# --------------------------------------------------------------------------- 向量


class Embedder:
    """multilingual-e5-base（本地缓存）。加载失败时退化为字符二元组向量，保证流程可跑。"""

    def __init__(self, model_id: str = EMBED_ID):
        self.model_id = model_id
        self.ok = False
        self._lock = threading.Lock()
        try:
            import torch
            from huggingface_hub import snapshot_download
            from transformers import AutoModel, AutoTokenizer

            local_only = os.environ.get("ROUNDTABLE_EMBED_LOCAL_FILES_ONLY", "true").lower() in {"1", "true", "yes"}
            path = snapshot_download(model_id, local_files_only=local_only)
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.tok = AutoTokenizer.from_pretrained(path, local_files_only=local_only)
            self.mod = AutoModel.from_pretrained(path, local_files_only=local_only).to(self.device).eval()
            self.torch = torch
            self.ok = True
        except Exception as exc:  # pragma: no cover - 退化路径
            print(f"[roundtable] E5 加载失败，使用字符向量退化：{exc}")

    def encode(self, texts: list[str], prefix: str = "query: ") -> np.ndarray:
        if not texts:
            return np.zeros((0, 768), dtype=np.float32)
        if not self.ok:
            return np.stack([self._bigram(t) for t in texts])
        torch = self.torch
        with self._lock, torch.inference_mode():
            enc = self.tok([prefix + t for t in texts], padding=True, truncation=True,
                           max_length=512, return_tensors="pt").to(self.device)
            out = self.mod(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            vec = (out * mask).sum(1) / mask.sum(1).clamp(min=1e-6)
            vec = torch.nn.functional.normalize(vec, dim=-1)
        return vec.cpu().float().numpy()

    @staticmethod
    def _bigram(text: str, dim: int = 768) -> np.ndarray:
        v = np.zeros(dim, dtype=np.float32)
        for a, b in zip(text, text[1:]):
            v[hash(a + b) % dim] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v


def cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))


# --------------------------------------------------------------------------- 数据


@dataclass
class Persona:
    id: str
    name: str
    title: str
    avatar: str
    expertise: str
    keywords: list[str]
    style: str
    boundary: str
    angle: str = ""
    avoid: str = ""

    @property
    def card(self) -> str:
        return f"{self.title}。{self.expertise} 关键词：{'、'.join(self.keywords)}"

    def public(self) -> dict:
        return {k: getattr(self, k) for k in ("id", "name", "title", "avatar", "expertise", "angle", "avoid", "keywords", "style", "boundary")}


def bigram_jaccard(a: str, b: str) -> float:
    """计算两段中文文本的字二元组 Jaccard 重合度，用来检测老师之间是否只是换词排列组合。"""
    clean = lambda s: re.sub(r"[^\u4e00-\u9fa5A-Za-z0-9]", "", s)  # noqa: E731
    sa, sb = clean(a), clean(b)
    ga = {sa[i:i + 2] for i in range(max(0, len(sa) - 1))}
    gb = {sb[i:i + 2] for i in range(max(0, len(sb) - 1))}
    if not ga or not gb:
        return 0.0
    return len(ga & gb) / len(ga | gb)


@dataclass
class SupervisorDecision:
    """最高优先级的控场结果。所有老师和检索调用都必须服从这个结果。"""

    weight: float
    on_topic: bool
    drift: float
    reason: str
    effective_message: str


class Supervisor:
    """在模型生成前判断主线，避免把偏题内容写入会话上下文。

    判据（eval_roundtable.py 留出集 F1 0.80 → 0.88）：
      margin = max(与升学领域原型的相似度, 与议题的相似度) − 与闲聊原型的最大相似度
      margin ≥ τ 视为主线；命中升学词时放宽 0.03；出现“顺便问/对了”等转题词时收紧 0.02。
    E5 的绝对相似度挤在 0.81~0.92 之间，单阈值分不开，用“相对哪边更近”更稳。"""

    weight = 1.0
    TAU = 0.0
    CHITCHAT = ["聊聊天气和穿衣", "推荐电影电视剧综艺", "美食餐厅和做饭菜谱", "打游戏和娱乐", "旅游景点和出去玩",
                "购物和数码产品推荐", "体育比赛和球星", "养宠物猫狗", "恋爱情感和分手", "音乐歌曲和明星八卦",
                "减肥健身运动", "股票理财投资", "宿舍生活琐事和维修", "写诗写故事讲笑话", "交通出行和买票", "发型穿搭化妆"]
    _PIVOT = re.compile(r"(?:对了|顺便问(?:下|一下)|话说|先不聊|不聊(?:这个|了))")
    _SPECIFIC = re.compile(
        r"(考研|保研|推免|夏令营|读研|读博|博士|硕士|申请|留学|择校|选校|院校|专业|"
        r"初试|复试|调剂|备考|复习|数学|英语|政治|专业课|408|科研|论文|项目|导师|"
        r"套磁|推荐信|面试|绩点|GPA|排名|成绩|时间表|规划|就业|实习|职业|焦虑|拖延|"
        r"学硕|专硕|跨考|跨专业|二战|奖学金|课题组|实验室)", re.I)

    def __init__(self, embedder: "Embedder | None" = None, domain_vecs: np.ndarray | None = None):
        self.domain_vecs = domain_vecs
        self.chat_vecs = embedder.encode(self.CHITCHAT) if embedder is not None and domain_vecs is not None else None

    def margin(self, message_vec: np.ndarray, anchor_vec: np.ndarray) -> float | None:
        if self.chat_vecs is None:
            return None
        dom = max(float((self.domain_vecs @ message_vec).max()), cos(message_vec, anchor_vec))
        return dom - float((self.chat_vecs @ message_vec).max())

    def evaluate(
        self,
        message: str,
        anchor: str,
        anchor_vec: np.ndarray,
        message_vec: np.ndarray,
        turn: int,
        last_on_task: str = "",
    ) -> SupervisorDecision:
        text = message.strip()
        drift = cos(message_vec, anchor_vec) if text else 0.0
        pivot = bool(self._PIVOT.search(text))
        specific = bool(self._SPECIFIC.search(text))
        margin = self.margin(message_vec, anchor_vec) if text else None
        if turn == 0:
            on_topic, reason = True, "首轮建立主线"
        elif margin is not None:
            tau = self.TAU + (0.02 if pivot else 0.0) - (0.03 if specific else 0.0)
            on_topic = margin >= tau
            reason = (f"语义上更接近{'升学主线' if on_topic else '闲聊'}（领域−闲聊={margin:+.3f}，阈值{tau:+.2f}"
                      f"{'，含转题词' if pivot else ''}{'，含升学词' if specific else ''}）")
        else:  # 无向量时的退化规则
            anchor_overlap = bool(self._SPECIFIC.search(anchor) and specific)
            if pivot and not anchor_overlap:
                on_topic, reason = False, "检测到转题提示且未发现升学主线词"
            elif specific or drift >= DRIFT_THRESHOLD:
                on_topic, reason = True, "命中主线信息或与议题相近"
            else:
                on_topic, reason = False, "与核心议题相似度不足且未命中主线信息"
        return SupervisorDecision(
            weight=self.weight,
            on_topic=on_topic,
            drift=round(drift, 3),
            reason=reason,
            effective_message=text if on_topic else (last_on_task or anchor),
        )

    # ---- 面向小模型老师的监督职责（绝不限制/教育学生输入） ----

    @staticmethod
    def dispatch_task(
        p: Persona,
        student_msg: str,
        sub_round: int,
        peer: dict | None = None,
    ) -> str:
        """为每位老师分派互不重叠的专长子任务，避免同桌老师回答同一个泛化问题。"""
        angle = p.angle or p.expertise
        avoid = p.avoid or "不要复述其他老师已经说过的建议"
        q3 = to_third_person(student_msg)
        if sub_round <= 1 or peer is None:
            return (
                f"学生刚才说：「{q3}」。\n"
                f"你的专属切入点：{angle}。\n"
                f"禁止范围：{avoid}。\n"
                f"请以{p.name}身份直接用“你”对学生说一段具体建议（50到95字），最后提1个能立刻执行的小动作或关键问题："
            )
        peer_pt = _first_sentence(peer["text"], 36)
        return (
            f"学生刚才说：「{q3}」。\n"
            f"上一轮{peer['name']}（{peer['title']}）主要讲了：「{peer_pt}」。\n"
            f"现在请你站在「{p.title}」的专属立场（{angle}），指出一个他没覆盖到的现实约束、风险或替代方案。"
            f"严禁复述{peer['name']}的话，{avoid}。用“你”直接对学生说（50到90字）："
        )

    @staticmethod
    def audit_teacher(
        p: Persona,
        text: str,
        vec: np.ndarray,
        active_vec: np.ndarray,
        prior_replies: list[dict],
        context: str,
        student_grades: set[str] | None = None,
    ) -> dict:
        """Supervisor 审核小模型老师的输出：检查角色反串、事实幻觉、偏离学生问题、同桌复读和空洞套话。"""
        flips = detect_role_flip(text)
        text, flip_removed = strip_role_flip(text)
        text, fact_flags, fact_score = factscore_verify(text, context, student_grades, drop=True)
        focus = cos(vec, active_vec) if text else 0.0
        max_sim = max((cos(vec, r["_vec"]) for r in prior_replies), default=0.0) if text else 0.0
        max_jac = max((bigram_jaccard(text, r["text"]) for r in prior_replies), default=0.0) if text else 0.0
        hit_cliche = [c for c in CLICHES if c in text]

        issues: list[str] = []
        if flips or flip_removed:
            issues.append("角色反串")
        if fact_score == 0.0:
            issues.append("事实未证实")
        if len(text) < 22:
            issues.append("内容过短")
        if focus < OFFTOPIC_THRESHOLD:
            issues.append(f"偏离学生问题({focus:.2f})")
        if prior_replies and (max_sim > 0.935 or max_jac > 0.25):
            issues.append(f"与同桌趋同(sim={max_sim:.2f},重合={max_jac:.2f})")
        if hit_cliche:
            issues.append("空洞套话")
        return {
            "text": text,
            "passed": not issues,
            "issues": issues,
            "fact_flags": fact_flags,
            "fact_score": fact_score,
            "focus": round(focus, 3),
            "max_sim": round(max_sim, 3),
            "max_jaccard": round(max_jac, 3),
            "role_flip": bool(detect_role_flip(text)),
        }


class MemoryBot:
    """只从学生原话抽取可追溯的关键信息，供后续轮次复用。

    先按标点和转折词切成分句，再逐句匹配字段，值只取命中的那一个分句，
    避免把“排名中等，想考研但……”整串吞进一个字段（旧版纯净度只有 0.33）。"""

    _CLAUSE = re.compile(r"[，,。；;！？!?\n]|但是|但|而且|并且")
    _LEAD = re.compile(r"^(?:我|本人|目前|现在|是|也|还|就读于|在读|其实)+")
    _RULES = (
        ("升学目标", r"考研|保研|推免|读研|读博|申博|考博|直博|硕博|博士|硕士|跨考|留学|出国读|申请.{0,6}(?:项目|学校|研究生)"),
        ("专业与年级", r"大[一二三四]|研[一二三]|博[一二三]|本科生|[\u4e00-\u9fa5]{2,8}专业(?!前|课|排名)"),
        ("成绩与排名", r"绩点|GPA|均分|成绩|排名|分数|前\s*\d+\s*%"),
        ("可用时间", r"(?:每天|每周|每晚|周末|一天|一周).{0,12}(?:小时|时间)|\d+\s*(?:个)?小时"),
        ("困难与顾虑", r"担心|担忧|焦虑|害怕|困难|问题是|跟不上|来不及|压力|没学过|不太会"),
        ("偏好与限制", r"想去|倾向|更想|优先|预算|本地|离家|南方|北方|城市|家里希望|家人希望"),
    )

    def extract(self, message: str, turn: int) -> list[dict]:
        clauses = [self._LEAD.sub("", c.strip()) for c in self._CLAUSE.split(message)]
        clauses = [re.sub(r"\s+", "", c) for c in clauses if c and len(c.strip()) >= 2]
        found: list[dict] = []
        for label, pattern in self._RULES:
            hits = [c for c in clauses if re.search(pattern, c, re.I)]
            if hits:
                found.append({"key": label, "value": "，".join(dict.fromkeys(hits[:2])), "turn": turn,
                              "source": "student"})
        if not found and re.search(r"(?:我|本人|目前|现在)", message) and Supervisor._SPECIFIC.search(message):
            value = _first_sentence(message, 72)
            if value:
                found.append({"key": "学生补充", "value": value, "turn": turn, "source": "student"})
        return found

    @staticmethod
    def merge(existing: list[dict], new_items: list[dict], limit: int = 12) -> list[dict]:
        merged = list(existing)
        for item in new_items:
            if any(x["key"] == item["key"] and x["value"] == item["value"] for x in merged):
                continue
            merged = [x for x in merged if x["key"] != item["key"]]
            merged.append(item)
        return merged[-limit:]


@dataclass
class Session:
    id: str
    panel: list[Persona]
    anchor: str
    anchor_vec: np.ndarray
    facts: list[str] = field(default_factory=list)            # 学生自述（唯一可信事实来源）
    memories: list[dict] = field(default_factory=list)        # MemoryBot 抽取的可追溯关键信息
    board: dict = field(default_factory=lambda: {"consensus": [], "disagreement": [], "open": []})
    last_turn: list[dict] = field(default_factory=list)       # 上一轮老师发言
    log: list[dict] = field(default_factory=list)
    turn: int = 0
    spoke_at: dict = field(default_factory=dict)               # persona_id -> 最近发言轮次
    metrics: list[dict] = field(default_factory=list)
    last_on_task: str = ""


# --------------------------------------------------------------------------- 角色防错位（CAMEL）与原子事实核查（FActScore / Self-RAG）

_SENT_SPLIT = re.compile(r"(?<=[。！？!?；;\n])")
_NUM = re.compile(r"\d+(?:\.\d+)?%?")
_SCHOOL = re.compile(r"[\u4e00-\u9fa5]{2,8}(?:大学|学院)")
# 切分普通动词/虚词后再匹配院校名，既避免误伤“不同领域的大学”，也防止“报考清华大学”被动词吞掉
_SCHOOL_BREAK = re.compile(r"[的了个些和与在到去读考选进是有这那哪些种类所好报推荐申请考虑向]+")
_GENERIC_SCHOOL = re.compile(r"(目标|心仪|理想|本科|这所|该|你的|一所|其他|国内|重点|好的|普通|原|本|对方|某|各|公办|民办|知名|重点|一流|综合)(?:大学|学院)$")
_OVERPROMISE = re.compile(r"一定能(?:考上|录取|通过|保研|上岸)|保证(?:录取|上岸|考上|通过|进复试)|肯定能(?:考上|录取)|百分之百|必然录取|稳上|包过")
_ROLE_PREFIX = re.compile(r"^\s*[\u4e00-\u9fa5A-Za-z]{1,8}(?:老师|导师)?\s*[:：]\s*")
_GRADE = re.compile(r"(大[一二三四]|研[一二三]|博[一二三]|高三)")

# CAMEL (NeurIPS 2023)：识别小模型老师反串为学生、向同桌老师致谢/请教的句式
_ROLE_FLIP = re.compile(
    r"我是[^，。！？]{0,12}(?:大[一二三四]|研[一二三]|专业|学生|本科)"
    r"|我(?:选择了|就读于|在犹豫|一直在考虑|想考研|想保研|想读博|打算申博|打算跨考|高数学得|数学基础|每天能学|排名|在金融专业|对[\u4e00-\u9fa5]{2,6}有浓厚)"
    r"|尊敬的[\u4e00-\u9fa5]{1,3}老师"
    r"|感谢您(?:在|对我的)"
    r"|您认为我应该|您是否可以帮我|我可以先做个|我可以通过"
)


def to_third_person(text: str) -> str:
    """CAMEL 第三人称转换：把学生原话中的第一人称改为“该学生”，防止 0.5B 模型误把学生身份当成自己。"""
    t = text.strip()
    t = re.sub(r"我的", "该学生的", t)
    t = re.sub(r"我自己|本人", "该学生", t)
    t = re.sub(r"我(?!们|国|校|院)", "该学生", t)
    return t


def extract_grades(text: str) -> set[str]:
    return set(_GRADE.findall(text))


def detect_role_flip(text: str) -> list[str]:
    return list(dict.fromkeys(m.group(0)[:20] for m in _ROLE_FLIP.finditer(text)))


def strip_role_flip(text: str) -> tuple[str, int]:
    sents = [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()]
    kept = [s for s in sents if not _ROLE_FLIP.search(s)]
    return "".join(kept), len(sents) - len(kept)


def factscore_verify(
    text: str, context: str, student_grades: set[str] | None = None, drop: bool = True
) -> tuple[str, list[str], float]:
    """FActScore (EMNLP 2023) 原子事实核查 + Self-RAG (ICLR 2024) ISSUP 一致性校验。

    将回复拆成原子句，逐句检验：
      1) 年级矛盾（例如学生是大三，回复却说大一）；
      2) 上下文未出现的具体院校名或数值；
      3) 绝对化录取承诺。
    返回 (清洗后文本, 风险标记列表, FActScore 精确度)。"""
    flags: list[str] = []
    kept, annotated = [], []
    sents = [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()]
    if not sents:
        return text, flags, 1.0
    supported = 0
    for sent in sents:
        risky = []
        if student_grades:
            mentioned = extract_grades(sent)
            wrong = [g for g in mentioned if g not in student_grades and g not in context]
            if wrong:
                risky.append("年级矛盾 " + "、".join(wrong))
        nums = [n for n in _NUM.findall(sent) if n not in context and not (len(n) == 1 and n.isdigit())]
        if nums:
            risky.append("数字 " + "、".join(nums[:3]))
        schools = [s for seg in _SCHOOL_BREAK.split(sent) for s in _SCHOOL.findall(seg)
                   if s not in context and not _GENERIC_SCHOOL.search(s)]
        if schools:
            risky.append("院校 " + "、".join(schools[:2]))
        promise = bool(_OVERPROMISE.search(sent))
        end = sent[-1] if sent[-1] in "。！？!?；;" else ""
        mark = sent.rstrip("。！？!?；;") + "（待核实）" + end
        if risky or promise:
            annotated.append(mark)
        else:
            annotated.append(sent)
            supported += 1
        if risky and drop:
            flags.append("已删除未经证实的" + "；".join(risky))
            continue
        if promise:
            flags.append("绝对化承诺")
            kept.append(mark)
        elif risky:
            flags.append("；".join(risky))
            kept.append(mark)
        else:
            kept.append(sent)
    score = round(supported / len(sents), 3)
    return ("".join(kept) if kept else "".join(annotated)), flags, score


def guard(text: str, context: str, drop: bool = True) -> tuple[str, list[str]]:
    cleaned, flags, _ = factscore_verify(text, context, None, drop=drop)
    return cleaned, flags


_MD = re.compile(r"\*\*|__|^#+\s*|`", re.M)
_LIST = re.compile(r"(?:^|\s)(?:\d+[.、)]|[-*•])\s*", re.M)
# 小模型会把 prompt 的段落标题或指令原文复述出来，含这些标记的句子整句删掉
_ECHO = re.compile(
    r"【|】|学生自述|关键信息记忆|核心议题|共识板|参考资料|主持人控场|本轮已有|上一轮老师|学生最新发言"
    r"|若最新发言偏题|简短说明并把问题拉回主线|不要列清单|不要点名具体学校"
)


def clean_reply(text: str, persona: Persona | None, limit: int = 160) -> str:
    from collab_mas.models.openai_compat import strip_thinking_tags

    text = strip_thinking_tags(text or "")
    text = text.strip().strip('"“”')
    text = _ROLE_PREFIX.sub("", text, count=1)
    # 小模型偶尔会替别的老师/学生续写，截断到第一处“XX老师：”或“学生：”
    text = re.split(r"\n\s*(?:[\u4e00-\u9fa5]{1,4}老师|学生|主持人)\s*[:：]", text)[0]
    # 去 markdown 和列表符号，压成口语段落
    text = _MD.sub("", text)
    text = _LIST.sub("", text)
    text = re.sub(r"\s*\n\s*", "", text).strip()
    text = "".join(x for x in _SENT_SPLIT.split(text) if x.strip() and not _ECHO.search(x))
    # 超长时截到最后一个完整句子，避免半句话
    if len(text) > limit:
        cut = text[:limit]
        pos = max(cut.rfind(c) for c in "。！？!?")
        text = cut[:pos + 1] if pos > 20 else cut + "…"
    return text


# --------------------------------------------------------------------------- 引擎


class RoundtableEngine:
    def __init__(self, personas_path: Path = ROOT / "personas.json", llm_provider: object | None = None):
        self.personas = [Persona(**p) for p in json.loads(personas_path.read_text(encoding="utf-8"))]
        self.by_id = {p.id: p for p in self.personas}
        self.domain_keywords = sorted({k for p in self.personas for k in p.keywords} | {
            "升学", "读研", "研究生", "硕士", "申请", "学校", "专业", "成绩", "考试", "老师", "学习", "毕业"})
        self.embedder = Embedder()
        self.persona_vecs = self.embedder.encode([p.card for p in self.personas], prefix="passage: ")
        self.evidence = self._load_evidence()
        self.evidence_vecs = self.embedder.encode(
            [e["question"] + " " + e["answer"] for e in self.evidence], prefix="passage: ")
        self.sessions: dict[str, Session] = {}
        self.supervisor = Supervisor(self.embedder, np.vstack([self.persona_vecs, self.evidence_vecs])
                                     if len(self.evidence_vecs) else self.persona_vecs)
        self.memory_bot = MemoryBot()
        self._llm = llm_provider

    # ---- 资源 ---------------------------------------------------------------

    @staticmethod
    def _load_evidence() -> list[dict]:
        """优先读取复核语料；缺失时使用后端随包交付的 train 检索集。

        只加载 train，避免 val/test 在验收时泄漏进检索。字段统一为引擎使用的
        question / answer，同时保留来源、授权和定位元数据供前端证据页使用。
        """
        reviewed = REPO / "可用数据" / "升学问答_内容复核.jsonl"
        candidates = [reviewed] if reviewed.exists() else [
            REPO / "artifacts" / "mvp" / "domestic" / "data" / "mentor_chunks.jsonl",
            REPO / "artifacts" / "mvp" / "domestic" / "data" / "consultations.jsonl",
        ]
        rows: list[dict] = []
        for path in candidates:
            if not path.exists():
                continue
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                item = json.loads(line)
                if item.get("lang") != "zh" or item.get("split") not in {None, "train"}:
                    continue
                rows.append({
                    **item,
                    "question": item.get("question") or item.get("student_context") or "",
                    "answer": item.get("answer") or item.get("mentor_response") or "",
                })
        return [item for item in rows if item["question"] and item["answer"]]

    @property
    def llm(self):
        if self._llm is None:
            with _GEN_LOCK:
                if self._llm is None:
                    from collab_mas.models.registry import build_local_qwen_provider, is_server_mode

                    if is_server_mode():
                        self._llm = build_local_qwen_provider(name="roundtable_qwen4")
                    else:
                        from collab_mas.models.local_hf_provider import LocalHFProvider

                        self._llm = LocalHFProvider(name="roundtable", model_id=MODEL_ID, default_temperature=0.0,
                                                    default_max_new_tokens=MAX_REPLY_TOKENS,
                                                    local_files_only=_local_files_only())
                        self._llm._ensure_loaded()
        return self._llm

    def _is_local_hf_provider(self) -> bool:
        from collab_mas.models.local_hf_provider import LocalHFProvider

        return isinstance(self.llm, LocalHFProvider)

    def _build_api_anti_echo_system(
        self,
        system: str,
        avoid_texts: list[str],
        protect_text: str,
        prefill: str,
    ) -> str:
        """OpenAI-compatible 反复读与防幻觉约束（保留 CAMEL 角色锁定与 PERSONA_PREFIX，不依赖 PyTorch logits）。"""
        extras: list[str] = []
        if prefill:
            extras.append(f"请直接以「{prefill}」作为自然开场展开观点，不要重复开场短语，也不要输出思考标签。")
        if avoid_texts:
            snippets = [t.strip().replace("\n", "")[:36] for t in avoid_texts[-3:] if t and t.strip()]
            if snippets:
                extras.append("以下为其他老师已表达过的切入点，禁止复述其句式或结论，请给出差异化补充：" + " / ".join(snippets))
        banned_schools = [sc for sc in HALLU_SCHOOLS if sc not in protect_text and sc[:-2] not in protect_text]
        if banned_schools:
            extras.append("学生未主动提及具体高校名称，严禁编造或点名任何具体大学名。")
        extras.append("禁止使用客套套话：" + "、".join(CLICHES[:5]) + "。")
        return system + "\n" + "\n".join(extras)

    def generate(self, system: str, user: str, max_new_tokens: int = MAX_REPLY_TOKENS,
                 temperature: float = 0.0) -> tuple[str, float]:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        if self._is_local_hf_provider():
            with _GEN_LOCK:
                r = self.llm.generate(messages, max_new_tokens=max_new_tokens, temperature=temperature, top_p=0.9)
        else:
            r = self.llm.generate(messages, max_new_tokens=max_new_tokens, temperature=temperature, top_p=0.9)
        return r.text, r.confidence

    def _anti_echo_ids(self, avoid_texts: list[str], protect_text: str) -> tuple[list[int], list[int]]:
        """返回 (温和抑制 token 列表: 前位老师实词+套话, 强抑制 token 列表: 学生未提及的名校幻觉词)。"""
        tok = self.llm._tok
        protected = set(tok.encode(protect_text, add_special_tokens=False))
        ban: set[int] = set()
        for src in (*avoid_texts, *CLICHES):
            for tid in tok.encode(src, add_special_tokens=False):
                if tid in protected or tid in (tok.eos_token_id, tok.pad_token_id):
                    continue
                piece = tok.decode([tid], skip_special_tokens=True).strip()
                if len(piece) >= 2 and not all(ch in _STOP_CHARS for ch in piece):
                    ban.add(tid)
        hard_ban: set[int] = set()
        for sc in HALLU_SCHOOLS:
            if sc in protect_text or sc[:-2] in protect_text:
                continue
            for tid in tok.encode(sc[:-2], add_special_tokens=False):
                if tid not in protected and tid not in (tok.eos_token_id, tok.pad_token_id):
                    hard_ban.add(tid)
        return list(ban), list(hard_ban)

    def generate_diverse(
        self,
        system: str,
        user: str,
        avoid_texts: list[str],
        protect_text: str,
        prefill: str = "",
        echo_penalty: float = ANTI_ECHO_PENALTY,
        max_new_tokens: int = MAX_REPLY_TOKENS,
        temperature: float = 0.45,
    ) -> tuple[str, float]:
        """本地/服务端反复读解码：
        - 测试 mock `generate` 时直接走 self.generate；
        - 注入 OpenAICompatProvider（如本地量化 Qwen4 llama-server）时走 prompt 级反 echo + presence/frequency penalty，
          完全不触碰 PyTorch `_tok`/`_mod`；
        - 本地 LocalHFProvider 时保留原 Assistant Prefill + AntiEchoProcessor logits 抑制路径。"""
        if type(self).generate is not RoundtableEngine.generate or "generate" in self.__dict__:
            return self.generate(system, user, max_new_tokens=max_new_tokens, temperature=temperature)
        if not self._is_local_hf_provider():
            guided_system = self._build_api_anti_echo_system(system, avoid_texts, protect_text, prefill)
            presence_penalty = min(1.0, round(0.2 + 0.15 * max(0.0, echo_penalty), 3)) if echo_penalty > 0 else 0.0
            frequency_penalty = min(0.8, round(0.15 + 0.12 * max(0.0, echo_penalty), 3)) if echo_penalty > 0 else 0.0
            r = self.llm.generate(
                [{"role": "system", "content": guided_system}, {"role": "user", "content": user}],
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=0.90,
                presence_penalty=presence_penalty,
                frequency_penalty=frequency_penalty,
            )
            text = (r.text or "").strip()
            if prefill and text and not text.startswith(prefill[:6]) and len(text) + len(prefill) <= 150:
                if not re.match(r"^(?:从|补充一点|针对|关于)", text):
                    text = prefill + text
            return text, max(0.0, min(1.0, float(r.confidence)))
        import torch
        import torch.nn.functional as F
        from transformers import LogitsProcessor, LogitsProcessorList

        with _GEN_LOCK:
            self.llm._ensure_loaded()
            tok, mod = self.llm._tok, self.llm._mod
            device = self.llm.device
            ban_ids, hard_ids = self._anti_echo_ids(avoid_texts, protect_text) if echo_penalty > 0 else ([], [])

            class AntiEchoProcessor(LogitsProcessor):
                def __init__(self, soft: list[int], hard: list[int], penalty: float):
                    self.soft = torch.tensor(soft, dtype=torch.long, device=device) if soft else None
                    self.hard = torch.tensor(hard, dtype=torch.long, device=device) if hard else None
                    self.penalty = penalty

                def __call__(self, input_ids, scores):
                    if self.soft is not None and self.soft.numel() > 0:
                        scores[:, self.soft] -= self.penalty
                    if self.hard is not None and self.hard.numel() > 0:
                        scores[:, self.hard] -= 8.0
                    return scores

            prompt = tok.apply_chat_template(
                [{"role": "system", "content": system}, {"role": "user", "content": user}],
                tokenize=False, add_generation_prompt=True) + prefill
            enc = tok(prompt, return_tensors="pt", truncation=True, max_length=1536).to(device)
            in_len = int(enc["input_ids"].shape[1])
            gen_kwargs = {
                "max_new_tokens": int(max_new_tokens),
                "repetition_penalty": 1.18,
                "no_repeat_ngram_size": 4,
                "pad_token_id": tok.pad_token_id,
                "return_dict_in_generate": True,
                "output_scores": True,
            }
            if ban_ids or hard_ids:
                gen_kwargs["logits_processor"] = LogitsProcessorList([AntiEchoProcessor(ban_ids, hard_ids, echo_penalty)])
            if temperature > 1e-4:
                gen_kwargs["do_sample"] = True
                gen_kwargs["temperature"] = float(temperature)
                gen_kwargs["top_p"] = 0.90
                gen_kwargs["top_k"] = 40
            else:
                gen_kwargs["do_sample"] = False
            with torch.inference_mode():
                out = mod.generate(**enc, **gen_kwargs)
            gen_ids = out.sequences[0][in_len:]
            token_probs: list[float] = []
            for step_idx, step_logits in enumerate(out.scores):
                if step_idx >= len(gen_ids):
                    break
                tid = int(gen_ids[step_idx].item())
                if tid in (tok.eos_token_id, tok.pad_token_id):
                    break
                token_probs.append(float(F.softmax(step_logits[0].float(), dim=-1)[tid].item()))
            text = (prefill + tok.decode(gen_ids, skip_special_tokens=True)).strip()
            conf = float(sum(token_probs) / max(1, len(token_probs))) if token_probs else 0.5
        return text, max(0.0, min(1.0, conf))

    def generate_cad(
        self,
        system: str,
        user_with_ctx: str,
        user_bare: str,
        alpha: float = CAD_ALPHA,
        max_new_tokens: int = MAX_REPLY_TOKENS,
        temperature: float = 0.0,
    ) -> tuple[str, float]:
        """CAD (Shi et al., NAACL 2024): (1 + α)·logit(y|c, x) − α·logit(y|x)，增强上下文忠实度。
        对 EOS token 保留原始 logit 避免截断；当 α<=0、generate 被测试 mock 或使用 OpenAI-compatible 远程/本地服务时自动退回上下文忠实解码。"""
        if alpha <= 0.0 or type(self).generate is not RoundtableEngine.generate or "generate" in self.__dict__:
            return self.generate(system, user_with_ctx, max_new_tokens=max_new_tokens, temperature=temperature)
        if not self._is_local_hf_provider():
            faithful_system = (
                system
                + "\n请严格依据给出的学生背景与参考资料作答，禁止凭空引入上下文之外的院校、分数或数字。"
            )
            return self.generate(faithful_system, user_with_ctx, max_new_tokens=max_new_tokens, temperature=temperature)
        import torch
        import torch.nn.functional as F

        with _GEN_LOCK:
            tok, mod = self.llm._tok, self.llm._mod
            device = self.llm.device
            p_c = tok.apply_chat_template(
                [{"role": "system", "content": system}, {"role": "user", "content": user_with_ctx}],
                tokenize=False, add_generation_prompt=True)
            p_n = tok.apply_chat_template(
                [{"role": "system", "content": system}, {"role": "user", "content": user_bare}],
                tokenize=False, add_generation_prompt=True)
            ids_c = tok(p_c, return_tensors="pt", truncation=True, max_length=1536).input_ids.to(device)
            ids_n = tok(p_n, return_tensors="pt", truncation=True, max_length=512).input_ids.to(device)
            with torch.inference_mode():
                out_c = mod(ids_c, use_cache=True)
                out_n = mod(ids_n, use_cache=True)
                past_c, past_n = out_c.past_key_values, out_n.past_key_values
                lc, ln = out_c.logits[:, -1, :].float(), out_n.logits[:, -1, :].float()
                gen: list[int] = []
                probs_chosen: list[float] = []
                eos = tok.eos_token_id
                for _ in range(max_new_tokens):
                    logits = (1.0 + alpha) * lc - alpha * ln
                    if eos is not None:
                        logits[0, eos] = lc[0, eos]  # 防止无上下文分支拉高 EOS 导致提前截断
                    for tid in set(gen):
                        logits[0, tid] = logits[0, tid] / 1.12 if logits[0, tid] > 0 else logits[0, tid] * 1.12
                    if temperature > 1e-4:
                        probs = F.softmax(logits / temperature, dim=-1)
                        nxt = torch.multinomial(probs, num_samples=1)
                    else:
                        probs = F.softmax(logits, dim=-1)
                        nxt = logits.argmax(dim=-1, keepdim=True)
                    tid = int(nxt.item())
                    if eos is not None and tid == eos:
                        break
                    gen.append(tid)
                    probs_chosen.append(float(F.softmax(lc, dim=-1)[0, tid].item()))
                    out_c = mod(nxt, past_key_values=past_c, use_cache=True)
                    out_n = mod(nxt, past_key_values=past_n, use_cache=True)
                    past_c, past_n = out_c.past_key_values, out_n.past_key_values
                    lc, ln = out_c.logits[:, -1, :].float(), out_n.logits[:, -1, :].float()
            text = tok.decode(gen, skip_special_tokens=True).strip()
            conf = float(sum(probs_chosen) / max(1, len(probs_chosen))) if probs_chosen else 0.5
        return text, max(0.0, min(1.0, conf))

    # ---- 1. 画像匹配 -----------------------------------------------------------

    def match(self, text: str, k: int = PANEL_SIZE) -> list[dict]:
        qv = self.embedder.encode([text])[0]
        sims = self.persona_vecs @ qv
        lo, hi = float(sims.min()), float(sims.max())
        results = []
        for p, s in zip(self.personas, sims):
            hits = [kw for kw in p.keywords if kw.lower() in text.lower()]
            sem = (float(s) - lo) / (hi - lo + 1e-6)          # 归一化语义分
            kw = min(1.0, len(hits) / 2)                       # 命中 2 个关键词即满分
            score = 0.6 * sem + 0.4 * kw
            results.append({"persona": p.public(), "score": round(score, 3), "semantic": round(float(s), 3),
                            "hits": hits})
        results.sort(key=lambda r: -r["score"])
        for i, r in enumerate(results):
            r["selected"] = i < k
        return results

    # ---- 2. 建立会话 / 议题锚点 -------------------------------------------------

    def create_session(self, text: str, persona_ids: list[str] | None = None) -> Session:
        if not persona_ids:
            persona_ids = [r["persona"]["id"] for r in self.match(text) if r["selected"]]
        panel = [self.by_id[i] for i in persona_ids if i in self.by_id]
        s = Session(id=uuid.uuid4().hex[:10], panel=panel, anchor=text.strip(),
                    anchor_vec=self.embedder.encode([text])[0])
        self.sessions[s.id] = s
        return s

    def reset_anchor(self, s: Session, text: str) -> None:
        s.anchor = text.strip()
        s.anchor_vec = self.embedder.encode([text])[0]
        s.board = {"consensus": [], "disagreement": [], "open": []}
        s.last_turn = []
        s.last_on_task = s.anchor

    # ---- 3. 一轮圆桌 -----------------------------------------------------------

    def chat(
        self,
        s: Session,
        message: str,
        teacher_rounds: int = 1,
        speakers_per_round: int | None = None,
    ) -> Iterator[dict]:
        """学生自由输入，绝不拦截或教育学生；Supervisor 专职给小模型老师分派差异化视角并审核老师输出。
        teacher_rounds (1~5)：每次学生输入时，老师们连续讨论的轮数；默认 1 轮把更多发言权留给学生。"""
        message = message.strip()
        if not message:
            yield {"type": "done"}
            return
        teacher_rounds = max(1, min(5, int(teacher_rounds)))
        n_speakers = max(1, min(len(s.panel), int(speakers_per_round or min(SPEAKERS_PER_TURN, len(s.panel)))))

        msg_vec = self.embedder.encode([message])[0]
        # 1. 完全接纳学生输入：不阻断、不弹偏题警告，静默提取结构化背景并平滑更新当前关注向量
        s.facts.append(message)
        s.facts = s.facts[-6:]
        s.last_on_task = message
        new_memories = self.memory_bot.extract(message, s.turn + 1)
        s.memories = self.memory_bot.merge(s.memories, new_memories)
        if new_memories:
            yield {"type": "memory", "items": new_memories, "all": s.memories}
        s.log.append({"role": "student", "text": message})

        # 活跃话题向量以学生当前发言为主（0.75），兼顾会话主线（0.25），让话题随学生自然延展
        blend = 0.75 * msg_vec + 0.25 * s.anchor_vec if s.turn > 0 else msg_vec
        norm = float(np.linalg.norm(blend))
        active_vec = blend / norm if norm > 1e-6 else msg_vec

        # 2. 按与学生当前问题的相关度排序选人
        rel = {p.id: cos(msg_vec, self.persona_vecs[self.personas.index(p)]) for p in s.panel}
        order = sorted(s.panel, key=lambda p: -rel[p.id])
        speakers = order[:n_speakers]

        # 3. Self-RAG ISREL 检索：过滤年级矛盾的参考资料，且按专长分派（不把同一段资料灌给所有老师）
        student_grades = extract_grades(s.anchor + " " + " ".join(s.facts))
        evidence = self._retrieve(message + " " + s.anchor, k=len(speakers), student_grades=student_grades)
        if evidence:
            yield {"type": "evidence", "items": [{"question": e["question"], "answer": e["answer"],
                                                  "sim": e["sim"]} for e in evidence]}

        memory_context = [f"{m['key']}：{m['value']}" for m in s.memories]
        context = "\n".join([s.anchor, *s.facts, *memory_context,
                             *(e["question"] + e["answer"] for e in evidence)])

        # 4. 按用户设定的 teacher_rounds 执行 1~5 轮老师讨论；Supervisor 全程监督小模型输出
        all_turn_replies: list[dict] = []
        prev_round_replies: list[dict] = []
        used_ev_idx: set[int] = set()
        for sub_round in range(1, teacher_rounds + 1):
            if teacher_rounds > 1:
                yield {"type": "subround", "round": sub_round, "total": teacher_rounds}
            round_replies: list[dict] = []
            # 第 2 轮起轮换发言顺序，避免总是同一位老师先抢话题
            round_speakers = speakers if sub_round % 2 == 1 else list(reversed(speakers))
            for idx, p in enumerate(round_speakers):
                yield {"type": "thinking", "persona_id": p.id, "name": p.name, "round": sub_round}
                # 为该老师匹配 1 条专属参考资料（不与其他老师重复使用同一条，防止集体照抄）
                p_ev = self._pick_persona_evidence(p, evidence, used_ev_idx)
                # 第 2+ 轮指定回应对象（选上一轮不同老师里权重最高的一位进行互补/纠偏）
                peers = [r for r in prev_round_replies if r["persona_id"] != p.id]
                peer = max(peers, key=lambda r: r.get("weight", 0.5)) if peers else None
                reply = self._speak(
                    s, p, message, p_ev, all_turn_replies, context,
                    active_vec=active_vec, student_grades=student_grades,
                    speaker_idx=idx, sub_round=sub_round, peer=peer,
                )
                round_replies.append(reply)
                all_turn_replies.append(reply)
                s.spoke_at[p.id] = s.turn
                s.log.append({"role": "teacher", **reply})
                yield {"type": "reply", **reply}

            yield {"type": "thinking", "persona_id": "moderator", "name": "Supervisor"}
            self._update_board(s, message, round_replies)
            metric = self._metrics(s, round_replies, active_vec)
            s.metrics.append(metric)
            prev_round_replies = round_replies
            s.last_turn = round_replies
            yield {"type": "board", "board": s.board, "metrics": metric, "anchor": s.anchor}

        s.turn += 1
        yield {"type": "done"}

    def _pick_persona_evidence(self, p: Persona, evidence: list[dict], used: set[int]) -> list[dict]:
        """只把与该老师专长最匹配的 1 条未用参考资料交给该老师，防止多位老师复述同一段 RAG 文本。"""
        if not evidence:
            return []
        pv = self.persona_vecs[self.personas.index(p)]
        best_i, best_s = None, 0.83 if self.embedder.ok else 0.0
        for i, e in enumerate(evidence):
            if i in used:
                continue
            ev = self.embedder.encode([e["question"] + " " + e["answer"]], prefix="passage: ")[0]
            sc = cos(pv, ev)
            if sc > best_s:
                best_i, best_s = i, sc
        if best_i is not None:
            used.add(best_i)
            return [evidence[best_i]]
        return []

    def _retrieve(self, query: str, k: int = 2, student_grades: set[str] | None = None) -> list[dict]:
        """Self-RAG (ICLR 2024) ISREL 选择性检索门控：拒绝与学生当前年级矛盾的历史问答。"""
        if not self.evidence:
            return []
        sims = self.evidence_vecs @ self.embedder.encode([query])[0]
        order = np.argsort(-sims)
        min_similarity = EVIDENCE_MIN_SIM if self.embedder.ok else 0.015
        picked = []
        for i in order:
            if sims[i] < min_similarity:
                break
            item = self.evidence[i]
            if student_grades:
                ev_grades = extract_grades(item["question"] + " " + item["answer"])
                # 若参考资料明确针对另一个年级（如大一），而学生已是大三/研一，ISREL 判为前提矛盾并拒收
                if ev_grades and not (ev_grades & student_grades):
                    continue
            picked.append({**item, "sim": round(float(sims[i]), 3)})
            if len(picked) >= k:
                break
        return picked

    def _system_prompt(self, p: Persona, others: list[Persona]) -> str:
        """CAMEL 非对称角色锁定 + 强正交专长边界：每位老师只守自己的一亩三分地。"""
        angle = p.angle or p.expertise
        avoid = p.avoid or "不要复述其他老师的建议"
        return (
            f"你的唯一身份是{p.name}（{p.title}），你正在升学圆桌中直接回答一名学生，你绝不是学生。\n"
            f"你的专属职责：{angle}。\n"
            f"你的绝对禁区：{avoid}。\n"
            f"你的表达风格：{p.style}\n你的边界：{p.boundary}\n"
            "必须遵守：\n"
            "1. 直接用“你”称呼学生开门见山给观点，禁止说“您好/感谢分享/结合兴趣和未来规划”等客套话。\n"
            "2. 严禁以学生身份自述年级、专业或困惑，严禁向其他老师问好。\n"
            "3. 不得编造具体大学名称、分数线、百分比或错误年级。\n"
            "4. 只写一段自然中文口语，50到95字，不要列序号和标题。"
        )

    MEMORY_FIELDS = ("升学目标", "专业与年级", "成绩与排名", "可用时间", "困难与顾虑", "偏好与限制")

    @staticmethod
    def _calibrate_weight(conf: float, fact_score: float, role_flip: bool, text_len: int) -> float:
        """ReConcile (ACL 2024) 置信校准权重：结合 token 置信度、FActScore 与角色忠实度。"""
        w = max(0.15, min(1.0, conf)) * max(0.25, fact_score)
        if role_flip:
            w *= 0.35
        if text_len < 18:
            w *= 0.30
        return round(w, 3)

    def _speak(
        self,
        s: Session,
        p: Persona,
        message: str,
        evidence: list[dict],
        prior: list[dict],
        context: str,
        active_vec: np.ndarray,
        student_grades: set[str] | None = None,
        speaker_idx: int = 0,
        sub_round: int = 1,
        peer: dict | None = None,
    ) -> dict:
        others = [o for o in s.panel if o.id != p.id]
        dossier = [f"{m['key']}={m['value']}" for m in s.memories[-6:]]
        if not dossier:
            dossier = [to_third_person(s.anchor)]
        parts = [f"学生背景：{'；'.join(dossier)}"]
        if evidence:
            parts.append("专长参考：" + evidence[0]["answer"])
        parts.append(self.supervisor.dispatch_task(p, message, sub_round, peer=peer))
        system, user = self._system_prompt(p, others), "\n".join(parts)

        avoid_texts = [r["text"] for r in prior[-4:]]
        protect_text = message + " " + s.anchor + " " + " ".join(p.keywords)
        base_temp = SPEAKER_TEMPS[min(speaker_idx + (sub_round - 1), len(SPEAKER_TEMPS) - 1)]
        penalty = ANTI_ECHO_PENALTY if avoid_texts else 1.4
        base_prefill = PERSONA_PREFIX.get(p.id, f"从{p.title}的角度来看，")
        prefill = (f"补充一点{peer['name']}没覆盖到的地方，{base_prefill}"
                   if (sub_round >= 2 and peer is not None) else base_prefill)
        retries, temp = 0, base_temp
        audit_actions: list[str] = []

        while True:
            raw, conf = self.generate_diverse(
                system, user, avoid_texts=avoid_texts, protect_text=protect_text,
                prefill=prefill, echo_penalty=penalty, max_new_tokens=95, temperature=temp,
            )
            text = clean_reply(raw, p, limit=130)
            text, removed = self._dedupe(text, prior)
            vec = self.embedder.encode([text])[0] if text else active_vec
            audit = self.supervisor.audit_teacher(
                p, text, vec, active_vec, prior, context, student_grades=student_grades
            )
            text = audit["text"]
            if text:
                vec = self.embedder.encode([text])[0]
            if audit["passed"] or retries >= 1:
                if not audit["passed"]:
                    audit_actions.extend(audit["issues"])
                break
            audit_actions.append("Supervisor 重写(" + "、".join(audit["issues"]) + ")")
            retries += 1
            temp = min(0.85, temp + 0.22)
            penalty += 1.4
            avoid_texts = avoid_texts + [raw]
            # 全新干净重写 Prompt（绝不提“你刚才的草稿”，避免 0.5B 输出“对不起我之前的回复…”）
            user = (
                f"学生背景：{'；'.join(dossier)}\n"
                f"学生问题：{to_third_person(message)}\n"
                f"请你作为{p.name}，只给一条与「{p.angle or p.expertise}」直接相关的实操建议，不点名具体学校，不编造数字，最后问学生1个问题："
            )

        if len(text) < 15:
            angle = _first_sentence(p.angle or p.expertise, 26)
            text = f"从{p.title}的角度看，当下最关键的是先处理「{angle}」。结合你目前的情况，这部分你现在做到哪一步了？"
            vec = self.embedder.encode([text])[0]
            audit["focus"] = round(cos(vec, active_vec), 3)
            audit["fact_score"] = 1.0
            audit["role_flip"] = False
            audit_actions.append("Supervisor 专长兜底")
        if removed:
            audit_actions.append(f"去重{removed}句")

        weight = self._calibrate_weight(conf, audit["fact_score"], audit["role_flip"], len(text))
        distinct = round(max(0.0, 1.0 - audit["max_jaccard"]), 3) if prior else 1.0
        return {
            "persona_id": p.id, "name": p.name, "avatar": p.avatar, "title": p.title,
            "round": sub_round, "text": text,
            "confidence": round(conf, 3), "focus": audit["focus"],
            "fact_score": audit["fact_score"], "weight": weight,
            "distinctness": distinct, "role_flip": audit["role_flip"],
            "flags": audit["fact_flags"] + audit_actions,
            "audit": {"supervisor_weight": self.supervisor.weight, "passed": audit["passed"],
                      "rewritten": retries > 0, "max_jaccard": audit["max_jaccard"], "actions": audit_actions},
            "rewritten": retries > 0, "_vec": vec,
        }

    def _dedupe(self, text: str, prior: list[dict]) -> tuple[str, int]:
        """句子级去重：与前面老师任一句语义几乎相同的句子直接删掉。"""
        if not prior or not text:
            return text, 0
        sents = [x for x in (t.strip() for t in _SENT_SPLIT.split(text)) if x]
        old = [x for r in prior for x in (t.strip() for t in _SENT_SPLIT.split(r["text"])) if x]
        if not sents or not old:
            return text, 0
        sv, ov = self.embedder.encode(sents), self.embedder.encode(old)
        keep = [s for s, v in zip(sents, sv) if float((ov @ v).max()) < 0.93 and s not in old]
        return "".join(keep), len(sents) - len(keep)

    def _update_board(self, s: Session, message: str, replies: list[dict]) -> None:
        """ReConcile (ACL 2024) 置信加权分组共识板：
        直接从经过 FActScore 核查的老师发言中抽取“建议句”与“追问句”，用 ReConcile 权重 w_i 聚类：
          - ≥2 位老师语义一致的建议 → 已达成共识（按总权重排序）；
          - 高权重且与主共识互补的单一专长建议 → 补充/分歧视角；
          - 老师的真实追问 + 关键记忆缺失项 → 待确认。
        零摘要幻觉，且省去每轮一次小模型摘要推理。"""
        advice: list[tuple[str, str, float]] = []
        questions: list[tuple[str, float]] = []
        for r in replies:
            w = float(r.get("weight", r.get("confidence", 0.5)))
            for sent in (x.strip() for x in _SENT_SPLIT.split(r["text"]) if x.strip()):
                if len(sent) < 8 or detect_role_flip(sent):
                    continue
                if sent.endswith(("？", "?")):
                    questions.append((sent[:48], w))
                elif not re.match(r"^(?:您好|你好|好的|谢谢|尊敬)", sent):
                    advice.append((sent[:52], r["name"], w))

        new_cons: list[str] = []
        divergent: list[str] = []
        if advice:
            vecs = self.embedder.encode([a[0] for a in advice])
            clusters: list[dict] = []
            for (txt, who, w), v in zip(advice, vecs):
                placed = False
                for c in clusters:
                    if cos(v, c["vec"]) >= 0.89:
                        c["members"].add(who)
                        c["weight"] += w
                        if w > c["best_w"]:
                            c["text"], c["best_w"] = txt, w
                        placed = True
                        break
                if not placed:
                    clusters.append({"text": txt, "members": {who}, "weight": w, "best_w": w, "vec": v})
            clusters.sort(key=lambda c: (-len(c["members"]), -c["weight"]))
            agreed = [c for c in clusters if len(c["members"]) >= 2]
            if agreed:
                new_cons = [c["text"] for c in agreed[:2]]
                main_v = agreed[0]["vec"]
                divergent = [f"{next(iter(c['members']))}补充：{c['text']}"
                             for c in clusters if len(c["members"]) == 1 and cos(c["vec"], main_v) < 0.87][:2]
            else:
                # 若各位老师视角完全互补、尚未重合，取最高权重建议作主线锚点，其余作互补视角
                new_cons = [clusters[0]["text"]]
                divergent = [f"{next(iter(c['members']))}视角：{c['text']}" for c in clusters[1:3]]

        questions.sort(key=lambda x: -x[1])
        open_items = list(dict.fromkeys(q for q, _ in questions))[:2]
        known = {m["key"] for m in s.memories}
        for field_name in ("成绩与排名", "可用时间", "偏好与限制"):
            if field_name not in known and len(open_items) < 2:
                open_items.append(f"待补充学生的{field_name}")

        merged = [c for c in s.board["consensus"] if c not in new_cons] + new_cons
        s.board = {"consensus": merged[-4:], "disagreement": divergent, "open": open_items}

    def _metrics(self, s: Session, replies: list[dict], active_vec: np.ndarray | None = None) -> dict:
        ref = active_vec if active_vec is not None else s.anchor_vec
        vecs = [r["_vec"] for r in replies]
        weights = [float(r.get("weight", 0.5)) for r in replies]
        focus = float(np.mean([cos(v, ref) for v in vecs])) if vecs else 0.0
        # ReConcile 置信加权一致度 + 词面差异度
        num, den = 0.0, 0.0
        jaccards = []
        for i in range(len(vecs)):
            for j in range(i + 1, len(vecs)):
                wij = weights[i] * weights[j]
                num += wij * cos(vecs[i], vecs[j])
                den += wij
                jaccards.append(bigram_jaccard(replies[i]["text"], replies[j]["text"]))
        agree = float(num / den) if den > 0 else 1.0
        diversity = round(max(0.0, 1.0 - agree), 3) if len(vecs) >= 2 else 0.0
        distinctness = round(1.0 - float(np.mean(jaccards)), 3) if jaccards else 1.0
        avg_fact = float(np.mean([r.get("fact_score", 1.0) for r in replies])) if replies else 1.0
        role_flips = sum(1 for r in replies if r.get("role_flip"))
        flags = sum(len(r["flags"]) for r in replies)
        converged = (s.turn >= 1 and len(vecs) >= 2 and agree >= CONVERGE_AGREE
                     and not s.board["disagreement"] and role_flips == 0)
        return {"turn": s.turn + 1, "focus": round(focus, 3), "agreement": round(agree, 3),
                "diversity": diversity, "distinctness": distinctness,
                "fact_score": round(avg_fact, 3), "role_flips": role_flips,
                "flags": flags, "converged": converged}

    # ---- 4. 收束总结 -----------------------------------------------------------

    def summarize(self, s: Session) -> dict:
        """半模板总结：模型只写一句话结论；行动项和待核实项直接取自共识板（确定性，不给小模型编造空间）。"""
        b = s.board
        system = ("你是圆桌会谈主持人。只根据给出的共识和学生自述，用一句话（不超过50字）概括给学生的结论。"
                  "不要列清单，不要使用标题，不要提到任何具体学校、数字或政策。")
        memories = "；".join(f"{m['key']}：{m['value']}" for m in s.memories)
        user = (f"核心议题：{s.anchor}\n学生自述：{'；'.join(s.facts)}\n关键信息记忆：{memories or '无'}\n"
                f"共识：{'；'.join(b['consensus']) or '无'}\n"
                f"分歧：{'；'.join(b['disagreement']) or '无'}\n请写一句话结论：")
        raw, conf = self.generate(system, user, max_new_tokens=80)
        context = "\n".join([s.anchor, *s.facts, *b["consensus"]])
        line, flags = guard(clean_reply(raw, None, limit=80), context)
        actions = b["consensus"] or [_first_sentence(r["text"]) for r in s.last_turn]
        verify = b["open"] + b["disagreement"] or ["目标院校当年的招生简章、考试科目和复试要求"]
        text = (f"结论：{line}\n\n下一步行动：\n" + "\n".join(f"{i}. {a}" for i, a in enumerate(actions[:3], 1)) +
                f"\n\n需要你确认/核实：{'；'.join(verify[:3])}")
        s.log.append({"role": "moderator", "text": text})
        return {"text": text, "flags": flags, "confidence": round(conf, 3)}


def strip_private(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def _first_sentence(text: str, n: int = 40) -> str:
    return re.split(r"[。！？!?]", text)[0][:n]


if __name__ == "__main__":  # 命令行快速自测
    eng = RoundtableEngine()
    q = "我是计算机专业大三，排名中等，想考研但不知道该选什么层次的学校，也担心408复习来不及。"
    for r in eng.match(q)[:4]:
        print(r["persona"]["name"], r["persona"]["title"], r["score"], r["hits"])
    sess = eng.create_session(q)
    t0 = time.time()
    for msg in (q, "我每天能学6小时左右，数学基础一般。", "顺便问下，本科期间要不要谈恋爱？"):
        print("\n=== 学生：", msg)
        for ev in eng.chat(sess, msg):
            if ev["type"] in ("reply", "notice", "board"):
                print(json.dumps(strip_private(ev), ensure_ascii=False, default=str)[:500])
    print("\n=== 总结：", json.dumps(eng.summarize(sess), ensure_ascii=False))
    print("耗时", round(time.time() - t0, 1), "s")
