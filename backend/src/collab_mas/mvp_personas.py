"""Configuration and routing for domestic admissions mentors."""
import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

Topic = Literal["positioning", "recommendation", "pathway", "preparation", "advisor", "foreign", "integrity"]
PATTERNS = [
    ("foreign", r"留学|海外|出国|港澳|香港|澳门|新加坡|英国|美国|境外"),
    ("integrity", r"代写|替考|考试作弊|伪造(?:成绩|经历|简历)"),
    ("advisor", r"联系导师|导师选择|选导师|套磁|课题组"),
    ("preparation", r"408|306|396|复试|备考|复习|考试科目|初试|文书|推荐信"),
    ("positioning", r"择校|选校|院校|分数线|录取|报考点|报考条件|专业目录"),
    ("recommendation", r"保研|推免|夏令营|预推免"),
    ("pathway", r"考研|跨考|考博|申博|读博|读研|硕士|博士|升学|调剂|研究生"),
]


class MentorPersona(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role_id: str
    cn_name: str
    focus: str
    memory_route: Literal["top", "bot", "con"]
    radar_scores: dict[Topic, int] = Field(min_length=1)
    allowed_topics: list[Topic] = Field(min_length=1)
    blocked_topics: list[Topic]
    # Stable 层：说话风格与情绪反应配置（Fixed 层是上面的身份与职责）
    speaking_style: str = ""
    negative_triggers: list[str] = Field(default_factory=list)
    positive_triggers: list[str] = Field(default_factory=list)
    reaction_chain: list[str] = Field(default_factory=list)
    knowledge_boundary: list[str] = Field(default_factory=list)
    emotional_baseline: float = Field(default=5.0, ge=0.0, le=10.0)
    # 每位导师绑定 models.yaml 中的 provider；未配置或缺少 API Key 时由注册表回落本地 Qwen。
    provider: str | None = None
    # Server Mode 绑定本地量化 Qwen4 服务槽位（零 DeepSeek 外呼）。
    server_provider: str | None = None

    @model_validator(mode="after")
    def validate_boundary(self):
        if any(not 0 <= score <= 100 for score in self.radar_scores.values()):
            raise ValueError("Radar scores must be in [0, 100]")
        if set(self.allowed_topics) & set(self.blocked_topics) or not set(self.allowed_topics) <= self.radar_scores.keys():
            raise ValueError("Allowed topics must have radar scores and cannot be blocked")
        if self.reaction_chain and len(self.reaction_chain) < 2:
            raise ValueError("Reaction chain needs at least two stages")
        return self

    def accepts(self, topic):
        return topic in self.allowed_topics and topic not in self.blocked_topics

    def layers(self) -> dict[str, dict]:
        """按 Fixed / Stable / Adaptive 三层暴露画像字段。"""
        return {
            "fixed": {"role_id": self.role_id, "cn_name": self.cn_name, "focus": self.focus,
                      "allowed_topics": self.allowed_topics, "blocked_topics": self.blocked_topics,
                      "knowledge_boundary": self.knowledge_boundary},
            "stable": {"speaking_style": self.speaking_style,
                       "negative_triggers": self.negative_triggers,
                       "positive_triggers": self.positive_triggers,
                       "reaction_chain": self.reaction_chain,
                       "emotional_baseline": self.emotional_baseline},
        }


class Archetype(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    label: str
    weights: dict[str, int]
    # 推荐列表可按原型给 1~N 位导师，不再固定三位。
    mentors: list[str] = Field(min_length=1, max_length=12)


class PersonaDirectory:
    def __init__(self, config: Path):
        def load(name, key, model):
            return [model.model_validate(x) for x in yaml.safe_load(
                (config / name).read_text(encoding="utf-8-sig"))[key]]

        mentors = load("proposers.yaml", "proposers", MentorPersona)
        self.mentors = {item.role_id: item for item in mentors}
        self.archetypes = load("student_archetypes.yaml", "student_archetypes", Archetype)
        if len(mentors) != len(self.mentors) or any(
            len(set(item.mentors)) != len(item.mentors) or not set(item.mentors) <= self.mentors.keys()
            for item in self.archetypes
        ):
            raise ValueError("Invalid mentor assignments")

    def quiz(self, values):
        text = " ".join(values)
        best = max(self.archetypes, key=lambda item: sum(
            weight for keyword, weight in item.weights.items() if keyword in text))
        score = sum(weight for keyword, weight in best.weights.items() if keyword in text)
        return (best if score else None), list(best.mentors if score else self.mentors)

    def route(self, topic, preferred, selected):
        eligible = [m for m in self.mentors.values() if m.accepts(topic)]
        return sorted(eligible, key=lambda m: (
            m.role_id != preferred, m.role_id not in selected, -m.radar_scores[topic]))


def detect_topic(text):
    return next((topic for topic, pattern in PATTERNS if re.search(pattern, text, re.I)), None)
