"""分层记忆联合检索（创新点②：生成前联合检索）。

score = 0.5 * 语义相似 + 0.3 * 时间衰减 + 0.2 * 任务匹配。
语义相似支持注入向量；未注入或注入失败时回退字面二元组相似度，
这样测试环境无需加载真实 E5 模型。
"""
from __future__ import annotations

import math
import re
import time
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from .layered_persona import MemoryUnit

EmbedFn = Callable[[List[str]], List[List[float]]]
Hit = Tuple[float, MemoryUnit]


def _normalize(text: str) -> str:
    return re.sub(r"[\s，。；：、！？!?;,.:（）()\[\]“”\"'《》<>]", "", text or "")


def _bigrams(text: str) -> set[str]:
    norm = _normalize(text)
    return {norm[i:i + 2] for i in range(len(norm) - 1)}


class MemoryRetriever:
    """短期会话记忆与长期分身记忆的联合排序，返回带分数的记忆单元。"""

    def __init__(self, weights: Sequence[float] = (0.5, 0.3, 0.2), half_life_s: float = 7 * 24 * 3600):
        total = sum(weights) or 1.0
        self.weights = tuple(weight / total for weight in weights)
        self.half_life_s = max(1.0, half_life_s)

    def score(self, query: str, unit: MemoryUnit, *, task_topic: Optional[str] = None,
              now: Optional[float] = None, semantic: Optional[float] = None) -> float:
        now = time.time() if now is None else now
        decay = 0.5 ** (max(0.0, now - unit.created_at) / self.half_life_s)
        task = 1.0 if task_topic and (task_topic in unit.text or task_topic == unit.kind) else 0.0
        sim = self._jaccard(query, unit.text) if semantic is None else semantic
        return round(self.weights[0] * sim + self.weights[1] * decay + self.weights[2] * task, 4)

    def search(self, query: str, units: Iterable[MemoryUnit], *, task_topic: Optional[str] = None,
               embed: Optional[EmbedFn] = None, now: Optional[float] = None,
               top_k: int = 5) -> List[Hit]:
        units = list(units)
        if not units or not (query or "").strip():
            return []
        now = time.time() if now is None else now
        semantics = self._semantics(query, units, embed)
        ranked = sorted(
            ((self.score(query, unit, task_topic=task_topic, now=now, semantic=sim), unit)
             for unit, sim in zip(units, semantics)),
            key=lambda item: item[0], reverse=True,
        )
        hits = ranked[:max(1, top_k)]
        for _, unit in hits:
            unit.mark_used(now)
        return hits

    def _semantics(self, query: str, units: List[MemoryUnit], embed: Optional[EmbedFn]) -> List[float]:
        if embed is not None:
            try:
                vectors = embed([query, *(unit.text for unit in units)])
                return [self._cosine(vectors[0], vector) for vector in vectors[1:1 + len(units)]]
            except (RuntimeError, ValueError, OSError, IndexError, TypeError):
                pass
        return [self._jaccard(query, unit.text) for unit in units]

    @staticmethod
    def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
        size = min(len(left), len(right))
        if not size:
            return 0.0
        dot = sum(left[i] * right[i] for i in range(size))
        lnorm = math.sqrt(sum(left[i] * left[i] for i in range(size)))
        rnorm = math.sqrt(sum(right[i] * right[i] for i in range(size)))
        return 0.0 if not lnorm or not rnorm else max(0.0, dot / (lnorm * rnorm))

    @staticmethod
    def _jaccard(query: str, text: str) -> float:
        left, right = _bigrams(query), _bigrams(text)
        if not left or not right:
            return 0.0
        return len(left & right) / len(left | right)


def dedupe_units(units: Iterable[MemoryUnit]) -> List[MemoryUnit]:
    """按 id 去重，保留首次出现顺序，避免短期层与长期层重复计分。"""
    seen: Dict[str, MemoryUnit] = {}
    for unit in units:
        seen.setdefault(unit.id, unit)
    return list(seen.values())
