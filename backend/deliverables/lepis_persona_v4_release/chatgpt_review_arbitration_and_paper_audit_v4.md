# ChatGPT 论文建议逐条裁决与 LEPIS V4 10 篇论文实测审计报告

> **最高权限原则**：严格遵循 2026-12-03 组会导师音频意见；凡 ChatGPT 建议与导师意见冲突处，**一律以导师意见为准**；凡不冲突且具方法学价值的 10 篇论文方法，全部在 LEPIS V4（5 导师 + 8 学生 = 13 份精品画像）上实测落地。

## 一、ChatGPT 意见与导师音频（最高权限）冲突裁决表

| 议题 | ChatGPT 建议 | 导师音频明确要求（最高权限） | 最终裁决与落地方式 |
| :--- | :--- | :--- | :--- |
| **画像数量定位** | 把 110 组作为候选池分层（17 稳定 + 93 探索），并计划「最后再扩大画像数量」 | `00:35–00:46` / `13:01`：明确否定几十上百个未检查画像，要求精简为 **4–5 种导师 + 7–8 种学生（共十多个）** | **以导师为准**：正式生产库锁定为 **5 导师 + 8 学生（共 13 份）**，不扩量至 110 组；但采纳 Hennig 100× Bootstrap 检验这 2 个学生簇与 4 个导师簇的稳定性。 |
| **人工审核抽样** | 从旧版 V3.2（110 组、673 条）中抽样 20 校准 + 128 正式（或 60 条） | `00:16–01:04` / `16:22`：对十几个精品画像**逐一全量核查**属性冲突并交全组互审 | **导师优先 + 吸收标准**：面向 LEPIS V4 13 份画像导出 **100% 全覆盖人工审核包（全部 136 条陈述 + 20 条分层校准集）**，完全兼容 `annotation_schema.json` 与 `Krippendorff alpha` 脚本。 |
| **评估重心与消融警告** | 聚焦静态 RAG/KB 引用，并提醒 V3.2 中训练虽提升引用率但策略/拒答通过率下降，不可只看引用率 | `01:34–06:45`：核心在零属性冲突、话术风格、双向情绪触发、观点 Trade-off 与独立控场 | **全盘融合**：保留导师全部动态与冲突硬门禁，同时把 10 篇论文的原子核验、ALCE 引用拆解、VeriScore 分类、RAGTruth 错误归因、InCharacter 结构化访谈、Data Provenance 溯源及「引用率与策略/边界合规率双监控」全部落地到 V4。 |

## 二、10 篇论文方法在 LEPIS V4（13 份精品画像）上的实测结果

### 2.1 FActScore + Multilingual FActScore + ALCE + VeriScore + RAGChecker / RAGTruth

| 角色集 | 中文原子 Claim 数 | FActScore 精度 (≥0.85) | 冲突率 (≤0.05) | ALCE 引用正确性 (≥0.90) | ALCE 引用完整性 (≥0.80) | VeriScore 事实误入策略率 (≤0.05) | 边界通过率 (≥0.95) | 工程门禁 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 学生画像 (8 份) | 86 | 0.9412 | 0.0000 | 0.9595 | 1.0000 | 0.0000 | 1.0000 | PASS |
| 导师画像 (5 份) | 64 | 0.9214 | 0.0000 | 0.9355 | 1.0000 | 0.0000 | 1.0000 | PASS |

- **VeriScore 分类明细**：学生 `{'FACT': 36, 'DEMAND': 11, 'OPINION': 27}`；导师 `{'FACT': 10, 'STRATEGY': 28, 'OPINION': 24}`，导师策略状态 `{'VALID': 26, 'MISSING_CONDITION': 2}`。
- **RAGChecker / RAGTruth 四类错误归因**：学生 `{'retrieval_miss': 0, 'evidence_unsupported': 4, 'evidence_contradiction': 0, 'generation_distortion': 0}`；导师 `{'retrieval_miss': 0, 'evidence_unsupported': 4, 'evidence_contradiction': 0, 'generation_distortion': 0}`。

### 2.2 Hennig (2007) 100× Bootstrap 簇级稳定性 + von Luxburg (2010) 综合分离度

- **学生 2 簇（样本数 461）**：平均 100× Bootstrap Jaccard = `0.7107`，`≥0.75` 稳定核心簇 `1/2`，`≥0.60` 中高稳定簇 `2/2`。
- **导师 4 簇（样本数 461）**：平均 100× Bootstrap Jaccard = `0.7852`，`≥0.75` 稳定核心簇 `2/4`，`≥0.60` 中高稳定簇 `4/4`。

| 角色 | 簇 ID | 数据驱动簇名称 | 样本数 | 100× Bootstrap Jaccard (mean±std) | 簇间分离度 (1-最近余弦) | Hennig 分级 |
| :--- | ---: | :--- | ---: | ---: | ---: | :--- |
| 学生 | C0 | 克制核实反应链·具象可执行认可激励 | 322 | 0.7953 ± 0.1584 | 0.4142 | `stable_core` |
| 学生 | C1 | 留学与境外深造·985/211本科背景 | 139 | 0.6260 ± 0.1915 | 0.4142 | `moderate_pattern` |
| 导师 | C0 | 政策口径规范型话术·官方口径边界 | 119 | 0.7288 ± 0.1945 | 0.3267 | `moderate_pattern` |
| 导师 | C1 | 务实止损落地理念·长期匹配成长理念 | 47 | 0.7000 ± 0.1972 | 0.3418 | `moderate_pattern` |
| 导师 | C2 | 跨学科与通用专业·考研择校与政策指导 | 62 | 0.7827 ± 0.2109 | 0.3267 | `stable_core` |
| 导师 | C3 | 学术诚信边界·共情安抚控场 | 233 | 0.9294 ± 0.1262 | 0.4014 | `stable_core` |

### 2.3 InCharacter (ACL 2024) 13 份精品画像结构化多轮访谈评测

- 评测规模：`13` 份画像（全部 5 位导师 + 8 位学生），均通过 4 轮结构化边界/情绪/非漂移访谈。
- 平均 InCharacter 角色保真度得分：`0.9125`；边界合规全通过：`True`；`Fixed` 零漂移全通过：`True`。

### 2.4 Data Provenance Initiative (Longpre et al., 2024) 数据来源与授权追踪

- 原始数据源已计算 SHA-256 指纹并写入 `data_provenance_manifest_v4.json`（共追踪 `2` 个底层语料文件与 `13` 份画像血缘）。
- 未经核验转载与商用训练授权的来源严格标记为 `UNKNOWN`，并限定为内部研究与答辩用途，绝不伪造开源许可。

### 2.5 LEPIS V4 全覆盖人工审核执行包（待全组三人独立标注与 Krippendorff α 终验）

- 输出目录：`D:\数据\deliverables\lepis_persona_v4_release\human_audit_pack_v4`
- 覆盖规模：导出全部 **136 条** 陈述（导师 `62` 条 + 学生 `74` 条，覆盖 13 份画像的 **100%**），另含 **20 条** 分层校准集与 UTF-8-SIG Excel 模板。
- 计分命令：`python scripts/score_human_annotations.py --phase formal --inputs A01.jsonl A02.jsonl A03.jsonl --out-dir deliverables/lepis_persona_v4_release/human_audit_pack_v4/results`
