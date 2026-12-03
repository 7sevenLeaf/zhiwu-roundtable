"""S5 球面 K-Means（Spherical K-means）、稀疏样本核查、簇数选择与数据驱动簇命名。

严格复现方案第 2.7 节公式：
- x_i ∈ {0, 1}^{2T}
- e_i = Normalize(x_i)
- g(i) = arg max_g e_i^T c_g
- c_g = Normalize(Σ_{i: g(i)=g} e_i)
- 零向量或证据明显不足者不强行入簇，单独列出供复核；
- 不预设“家庭型/通勤型”等标签，聚类完成后根据簇内显著特征数据驱动概括名称。
"""
from __future__ import annotations

import itertools
import math

import numpy as np


def l2_normalize(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """按行 L2 归一化，返回 (单位向量矩阵, 非零有效行掩码)。"""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    mask = norms[:, 0] > 0
    normalized = np.zeros_like(matrix, dtype=float)
    normalized[mask] = matrix[mask] / norms[mask]
    return normalized, mask


def identify_sparse_persons(
    matrix: np.ndarray,
    person_ids: list[str],
    min_active_themes: int = 1,
) -> tuple[list[str], list[dict[str, object]]]:
    """区分可聚类真人与零向量/特征不足需单独复核的真人。"""
    retained: list[str] = []
    flagged: list[dict[str, object]] = []
    active_counts = (matrix > 0).sum(axis=1) if len(matrix) else np.zeros(0, dtype=int)
    for person_id, count in zip(person_ids, active_counts.tolist()):
        if count < min_active_themes:
            flagged.append({
                "person_id": person_id,
                "active_theme_bits": int(count),
                "reason": "零向量" if count == 0 else f"特征明显不足（仅 {count} 维）",
            })
        else:
            retained.append(person_id)
    return retained, flagged


def _init_centers(vectors: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """k-means++ 余弦距离初始化。"""
    n = vectors.shape[0]
    centers = [vectors[rng.integers(n)]]
    for _ in range(1, k):
        sims = np.max(np.stack([vectors @ c for c in centers]), axis=0)
        distance = np.clip(1.0 - sims, 0.0, None) ** 2
        total = distance.sum()
        if total <= 0:
            centers.append(vectors[rng.integers(n)])
        else:
            centers.append(vectors[rng.choice(n, p=distance / total)])
    return np.stack(centers)


def spherical_kmeans(
    vectors: np.ndarray,
    k: int,
    seed: int = 0,
    max_iter: int = 100,
    tol: float = 1e-6,
    n_init: int = 8,
) -> tuple[np.ndarray, np.ndarray, float]:
    """在单位向量上执行球面 K-Means，返回 (labels, centers, inertia)。"""
    if vectors.shape[0] == 0 or k <= 0:
        return np.zeros(0, dtype=int), np.zeros((0, vectors.shape[1])), 0.0
    k = min(k, vectors.shape[0])
    best: tuple[np.ndarray, np.ndarray, float] | None = None
    rng = np.random.default_rng(seed)
    for _ in range(max(1, n_init)):
        centers = _init_centers(vectors, k, rng)
        labels = np.zeros(vectors.shape[0], dtype=int)
        for _ in range(max_iter):
            sims = vectors @ centers.T
            new_labels = np.argmax(sims, axis=1)
            new_centers = np.zeros_like(centers)
            for index in range(k):
                members = vectors[new_labels == index]
                if len(members):
                    new_centers[index] = members.sum(axis=0)
                else:
                    worst = int(np.argmin(sims[np.arange(len(sims)), new_labels]))
                    new_centers[index] = vectors[worst]
            norms = np.linalg.norm(new_centers, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            new_centers = new_centers / norms
            shift = float(np.max(1.0 - np.sum(centers * new_centers, axis=1)))
            centers, labels = new_centers, new_labels
            if shift <= tol:
                break
        inertia = float(np.sum(1.0 - np.max(vectors @ centers.T, axis=1)))
        if best is None or inertia < best[2] - 1e-12:
            best = (labels.copy(), centers.copy(), inertia)
    assert best is not None
    return best


def cosine_silhouette(vectors: np.ndarray, labels: np.ndarray) -> float:
    """余弦距离下的轮廓系数；簇数不足或存在单点簇时返回 0。"""
    unique = set(labels.tolist())
    if len(unique) < 2 or len(unique) >= len(labels):
        return 0.0
    sims = vectors @ vectors.T
    scores: list[float] = []
    for i, label in enumerate(labels):
        own = np.where(labels == label)[0]
        own = own[own != i]
        if len(own) == 0:
            return 0.0
        a = 1.0 - float(sims[i, own].mean())
        other_means = []
        for other in unique:
            if other == label:
                continue
            members = np.where(labels == other)[0]
            if len(members):
                other_means.append(1.0 - float(sims[i, members].mean()))
        if not other_means:
            return 0.0
        b = min(other_means)
        scores.append((b - a) / max(a, b) if max(a, b) > 0 else 0.0)
    return float(np.mean(scores))


def adjusted_rand_index(left: np.ndarray, right: np.ndarray) -> float:
    """调整兰德指数（ARI），用于评估不同随机初始化下的聚类稳定性。"""

    def comb2(value: int) -> float:
        return value * (value - 1) / 2.0

    n = len(left)
    if n < 2:
        return 1.0
    contingency: dict[tuple[int, int], int] = {}
    for a, b in zip(left.tolist(), right.tolist()):
        contingency[(a, b)] = contingency.get((a, b), 0) + 1
    sum_comb = sum(comb2(v) for v in contingency.values())
    rows: dict[int, int] = {}
    cols: dict[int, int] = {}
    for (a, b), value in contingency.items():
        rows[a] = rows.get(a, 0) + value
        cols[b] = cols.get(b, 0) + value
    sum_rows = sum(comb2(v) for v in rows.values())
    sum_cols = sum(comb2(v) for v in cols.values())
    expected = sum_rows * sum_cols / comb2(n)
    maximum = 0.5 * (sum_rows + sum_cols)
    if math.isclose(maximum, expected):
        return 0.0
    return (sum_comb - expected) / (maximum - expected)


def cluster_stability(vectors: np.ndarray, k: int, seeds: list[int]) -> float:
    """多次随机初始化下聚类结果的平均 ARI。"""
    runs = [spherical_kmeans(vectors, k, seed=seed, n_init=2)[0] for seed in seeds]
    pairs = list(itertools.combinations(runs, 2))
    if not pairs:
        return 1.0
    return float(np.mean([adjusted_rand_index(a, b) for a, b in pairs]))


def choose_k(
    vectors: np.ndarray,
    candidates: range | list[int] = range(2, 6),
    seed: int = 0,
    min_size: int = 2,
) -> tuple[int, dict[int, dict[str, float]]]:
    """综合余弦轮廓系数、最小簇人数与多初始化稳定性（ARI）确定簇数 k。"""
    scores: dict[int, dict[str, float]] = {}
    best_k, best_score = 1, -2.0
    for k in candidates:
        if k < 2 or k >= vectors.shape[0]:
            continue
        labels, _, inertia = spherical_kmeans(vectors, k, seed=seed)
        sizes = np.bincount(labels, minlength=k)
        if sizes.min() < min_size:
            silhouette = -1.0
            stability = 0.0
        else:
            silhouette = cosine_silhouette(vectors, labels)
            stability = cluster_stability(vectors, k, [seed, seed + 1, seed + 2, seed + 3])
        composite = silhouette + 0.05 * stability
        scores[k] = {
            "silhouette": round(silhouette, 4),
            "stability": round(stability, 4),
            "inertia": round(inertia, 4),
            "score": round(composite, 4),
            "min_size": int(sizes.min()),
        }
        if composite > best_score:
            best_k, best_score = k, composite
    if not scores:
        return 1, scores
    return best_k, scores


def name_clusters_from_themes(stats_list: list, themes: list) -> dict[int, str]:
    """数据驱动的簇命名：聚类完成后依据各簇最具区分度与高支持率的主题概括名称。"""
    theme_map = {t.theme_id: t for t in themes}
    if not stats_list:
        return {}
    # 计算每个主题在全局的平均支持率，寻找对当前簇提升度（lift）最高的主题
    global_avg: dict[str, float] = {}
    for t in themes:
        rates = [s.support_rates.get(t.theme_id, 0.0) for s in stats_list]
        global_avg[t.theme_id] = sum(rates) / max(1, len(rates))

    names: dict[int, str] = {}
    for s in stats_list:
        scored: list[tuple[float, float, str]] = []
        for tid, rate in s.support_rates.items():
            if rate <= 0.15 or tid not in theme_map:
                continue
            lift = rate - global_avg.get(tid, 0.0)
            scored.append((lift * 0.7 + rate * 0.3, rate, theme_map[tid].name))
        scored.sort(key=lambda x: (-x[0], -x[1], x[2]))
        top_labels = list(dict.fromkeys(label for _, _, label in scored))[:2]
        cluster_name = "·".join(top_labels) if top_labels else f"群体簇{s.cluster_id}"
        names[s.cluster_id] = cluster_name
        s.cluster_name = cluster_name
    return names
