# collab-mas 升学规划（当前最新 SemVer 版本：`v3.6.1`）

当前默认发布为国内大学生升学规划多智能体 RAG 与师生画像系统（遵循 **SemVer 2.0.0 `a.b.c`** 行业标准版本序列：**`v1.0.0` → `v3.0.0`**；`a` 为架构级重大更新，`b` 为功能模块中更新，`c` 为缺陷修复与微调小更新）。后端提供内置响应式可交互演示原型（`GET /`）、三种画像入口模式（模式一主动选卡 `/api/v1/personas/cards`、模式二只读 Top-K 匹配 `/api/v1/personas/match`、模式三硬限 ≤3 人旁观者多师生圆桌 `/api/v1/roundtable/bystander`）、跨年/学业阶段成长快照（`/api/v1/personas/growth`）、S9 五维质量门与零硬编码模板 F（`/api/v1/personas/quality-audit`）、**`v3.0.0` 彻底去模板化 + 中国高校 7 档等级知识引擎 + Self-Refine 自检重写 + 真逐词 SSE 流式与 Nucleus Sampling 多样性**、**`v2.10.0` 跨 Bot 动态记忆更新（Mem0 CRUD + Zep 边废止 + A-MEM 联动演化）+ CRAG 零命中跳过 + 真实大学校历规划**、**`v2.9.0` 统一多智能体共享记忆总线（`SharedMemoryBus` + SSE `shared_memory_sync`，根治多轮隐式续问失忆，560 万+ 公开语料实测回测）**、**`v2.8.0` 强化上下文记忆 Bot（`ContextMemoryBot` + SSE `context_memory`）与全导师联网检索耦合机制**、**`v2.7.0` 主动澄清前置门控（`ActiveClarificationGate` & SSE `clarification_gate`）**、**`v2.6.0` 多智能体复合提问拆解与排除过滤（`/api/v1/query/decompose` & SSE `query_decomposition`，复现 MA-RAG / Exclusion-RAG / ReAgent）**、**`v2.5.0` 喜/怒/哀/惧四维情绪触发引擎（`/api/v1/emotion/score-4d` & 实时 SSE `emotion_4d`，基于 6,303 条原始招生对话先量化再反向训练词权重）**、同步联网检索与原文摘录总结（`WebSearchAgent`）、静默上下文追问建议（`FollowUpSuggestionBot`）、学生 Quiz、导师推荐与转接、覆盖率补问、双层检索、主体/时态/虚拟模态感知的三态条件门控、P2 年度刷新强制降级门控、ALCE 短数字索引 + FRONT/VeriScore 原子事实与建议分离校验 + CiteFix 后处理引文核验、双指标逐句引文审计、否定/状态/主体/年份引文忠实度守卫、生成前 StruQ 注入隔离 + ConflictBank 时间冲突覆盖 + Power-of-Noise 跨校实体与学生前提过滤 + RankRAG `bge-reranker-base` 跨编码精排 + AbstentionBench/Sufficient Context 选择性拒答、三阶段认知评估双向情绪与第三人称痛苦归属过滤、个体化阈值观点权衡演化（`OpinionEvolutionEngine`）、四角色多智能体批推理循环圆桌（`/api/v1/roundtable/loop` & 实时 SSE `/api/v1/roundtable/loop/stream`，含 Adaptive-RAG `CNG_/KB_/FACT_` 单轮早停）、MultiChallenge/Mem0 跨轮档案与目标信念修订、FreshLLMs 旧年份幻觉守卫、SSE 打断和 SQLite 成长档案。

- **统一 SemVer 版本注册表（`v1.0.0` → `v3.6.1`）**：[VERSION_REGISTRY.json](VERSION_REGISTRY.json) · [历史技术报告](VERSION_ITERATION_REPORT.md)
- **最新 `v3.6.1`（Patch）前后端联调审计 13 项整改全量修复（P0×3 / P1×4 / P2×6）**：根除 0.5B 模型照抄「可执行建议正文」占位符（[v1_15_formal_json_contract.py](src/collab_mas/persona_lab/v1_15_formal_json_contract.py) & [v1_16_fine_grained_attribution.py](src/collab_mas/persona_lab/v1_16_fine_grained_attribution.py)）；如实标注本地 0.5B/3B 真实运行状态与权重可用性（[models/registry.py](src/collab_mas/models/registry.py)）；修复旁听 `use_llm=true` 跑题独白、单导师 `speaker=null`、SSE 中断缺终端 `done`、9 导师 900s 预算过高、未知会话 `GET` 自动创建而非 404 及 `/export` 契约；275/275 测试通过。详见 [13 项回归回测](tests/test_v3_6_1_leadership_audit.py)
- **最新 `v3.6.0`（Minor）新建项目结构化记忆预抓取 + 动态澄清滚轮/输入协议 + 步骤空行格式化 + 空插件接口 + API Key 永久删除 + 全模块高内聚重构**：移除仿真模块（`SimulatedStudent` 与 `/api/v1/simulate`）；新增 `POST /api/v1/session/bootstrap`、`POST /api/v1/session/memory`、`GET /api/v1/session/intake-catalog` 与 `GET /api/v1/plugins`（[plugins/registry.py](src/collab_mas/plugins/registry.py)）；新增 [reply_formatter.py](src/collab_mas/collaboration/reply_formatter.py) 强制导师 1/2/3 分点间夹空行；修复 API Key 删除墓碑持久化防复活、修复「材料清单/数学模考」污染专业与 Mode-2 监管者覆写自然收敛，并按高内聚/低耦合/易扩展/易维护完成核心模块去重重构。详见 [单测](tests/test_v3_5_0_goal_features.py)
- **最新 `v3.4.0`（Minor）导师角色边界硬隔离引擎 + 全模型 LINE 等待/瞬间输出协议 + 长对话防饿死修复**：新增 [role_boundary_engine.py](src/collab_mas/collaboration/role_boundary_engine.py)（复现 CAMEL NeurIPS 2023 + MetaGPT ICLR 2024 + Estornell NeurIPS 2024），为每位导师锁定唯一专属领地、必交付指标与越界禁区并接入 Self-Refine 实时去套话/去越界重写；统一本地与外部云端 API 推送 `mentor_typing_start` → `mentor_reply_ready` 支撑前端 LINE 风格三点跳动等待气泡与瞬间整体呈现；修复长对话 `4×` 上下文 UTF-8 字节估算 3 倍放大导致末位导师饿死的问题。详见 [单测](tests/test_v3_4_0_role_boundary_and_typing.py)
- **`v3.3.0`（Minor）无上限动态收敛圆桌 + 1×–4× 回复权重上下文引擎（TALE）+ 共情指标门控与情感连续性/逻辑性引擎（EPITOME + CEM + Affective Inertia）**：① 取消 `max_rounds <= 50` 硬上限，支持 `max_rounds=None/0` 无上限自适应收敛讨论（含信息增量饱和 `novelty < 0.14` 与顽固分歧终裁守卫）；② 复现 TALE (`Findings of ACL 2025`, `arXiv:2412.18547`) 新增 [response_weight.py](src/collab_mas/collaboration/response_weight.py)，按 5 维 `response_weight` 将每位导师动态映射至 `1×/2×/3×/4×` 上下文上限（`2048 → 4096 → 6144 → 8192 tokens`）、生成上限（`240 → 960`）、路由证据（`3 → 10`）与多轮历史（`2 → 10`），高权重（`>= 0.75`）或关键冲突裁决自动 `4×` 拉满，并解除 `LocalHFProvider` 硬编码 `2048` 截断；③ 复现 EPITOME (`EMNLP 2020`) + CEM (`AAAI 2022`) + Affective Inertia，新增 [empathy_engine.py](src/collab_mas/persona_lab/empathy_engine.py) 在 4D `[喜/怒/哀/惧]` 之外建立显式共情指标与因果评估链（未触发共情时情感词同比压缩，触发共情时强化跨轮连续性与跨导师因果承接）；上线 `POST /api/v1/emotion/empathy-eval` 与 `POST /api/v1/budget/weight`。详见 [论文复现笔记](docs/papers/v3_3_0_unbounded_budget_empathy/PAPER_NOTES.md) · [4 轨实证 A/B 回测报告](deliverables/zhiwu_v3_3_0_unbounded_weight_empathy/BACKTEST_REPORT.md) · [汇总 JSON](deliverables/zhiwu_v3_3_0_unbounded_weight_empathy/backtest_summary.json) · [单测](tests/test_v3_3_0_unbounded_weight_empathy.py)
- **`v3.0.0`（Major）彻底去模板化 + 7 档中国高校等级知识引擎 + Self-Refine + 真逐词流式多样性**：永久删除全部 16,904 字符预写导师回复模板，复现 Holtzman Nucleus Sampling (ICLR 2020) + Self-Refine (NeurIPS 2023) + LLM-Augmenter（[论文笔记](docs/papers/v1_22_7_anti_template_hierarchy_self_refine/PAPER_NOTES.md)）；新增 [admissions_hierarchy.py](src/collab_mas/collaboration/admissions_hierarchy.py) 覆盖 7 档高校分层、教育部推免资格、硕士点有无、同等学力/专升本壁垒、夏令营 Bar 与套磁时机；打通 `TextIteratorStreamer` 真逐词 SSE 流式输出（`mentor_token_start`/`mentor_token`/`mentor_token_reset`），RTX 5070 真机相同输入两次输出 Bigram Jaccard 仅 `0.087–0.112`（零模板、零荒谬吹捧）。详见 [回测报告](deliverables/zhiwu_v1_22_7_anti_template_hierarchy/v1_22_7_backtest_report.md) · [汇总 JSON](deliverables/zhiwu_v1_22_7_anti_template_hierarchy/summary_v1_22_7_backtest.json) · [单测](tests/test_v1_22_7_anti_template_hierarchy_streaming.py)
- **`v2.10.0` 跨 Bot 动态记忆更新 + CRAG 零命中静默跳过 + 真实大学校历规划**：复现 Mem0 (`arXiv:2504.19413`) + Zep Bi-Temporal Edge Invalidation (`arXiv:2501.13956`) + A-MEM (`NeurIPS 2025`, `arXiv:2502.12110`) + CRAG (`arXiv:2401.15884`) + Holtzman 神经退化复读阻断（[论文笔记](docs/papers/v1_22_6_memory_update_crag_and_planning/PAPER_NOTES.md)），在 **2,029 条本地真实中文招生语句 + 120 条跨 Bot 对抗改口用例（共 2,149 条）** 上回测通过率 **`100.00%`**（`2,149/2,149`）。详见 [本地回测报告](deliverables/zhiwu_v1_22_6_bot_coordination_backtest/v1_22_6_backtest_report.md) · [汇总 JSON](deliverables/zhiwu_v1_22_6_bot_coordination_backtest/summary_local_backtest.json) · [明细 CSV](deliverables/zhiwu_v1_22_6_bot_coordination_backtest/backtest_case_log.csv) · [单测](tests/test_v1_22_6_memory_update_crag_planning.py)
- **`v2.9.0`–`v2.9.1` 统一多智能体共享记忆总线（`SharedMemoryBus`）与 560 万+ 公开语料回测**：复现 Governed Shared Memory (arXiv:2606.24535) + Transactive Memory (arXiv:2606.19911) + LoCoMo + LongMemEval + Mem0/MIRIX（[论文笔记](docs/papers/v1_22_5_shared_memory_amnesia/PAPER_NOTES.md)），在 **`5,606,397` 条真实公开语料**上并行回测：隐式规划续问防失忆召回率由 **`5.37% → 98.57%`（`+93.20 pp`）**，**`688,767` 条**开放域硬域外提示拒答准确率 **`100.00%`**。详见 [shared_memory_bus.py](src/collab_mas/collaboration/shared_memory_bus.py) · [500 万+ 回测报告](deliverables/zhiwu_v1_22_5_shared_memory_5m_backtest/v1_22_5_5m_backtest_report.md) · [汇总指标 JSON](deliverables/zhiwu_v1_22_5_shared_memory_5m_backtest/summary_5m_public_corpus_backtest.json) · [单测](tests/test_v1_22_5_shared_memory_bus.py)
- **`v1.22.4` 强化上下文记忆 Bot + 全导师联网检索耦合防套话**：新增 `ContextMemoryBot`（自动识别 985/211 院校层次、学院→专业、细粒度年级/绩点、华五/清北/C9 等目标院校群展开，并清空过期 `StudentTwin` 污染）；修复「出国 vs 国内考研」混合提问被误判 `foreign` 拦截的问题；升级 `WebSearchAgent` 支持短追问上下文检索与 3 路并发角色定向查询，强制每位导师结合上下文档案与专属实时 `WEB_*` 网页证据并拦截“报辅导班/保持良好心态/复述画像”等通用套话。详见 [context_memory_bot.py](src/collab_mas/collaboration/context_memory_bot.py) · [单测](tests/test_v1_22_4_context_memory_and_search_coupling.py)
- **`v1.22.3` 不确定提问主动澄清前置门控（`ActiveClarificationGate`）**：面对缺失关键信息的规划提问（如「大三专业排名前 12%，有一段科研项目经历，想规划夏令营与考研保底节奏」），在盲目联网检索和泛泛回答之前第一时间主动追问确认学校、专业、科研项目方向与产出、夏令营意向及推免资格、考研保底目标院校/专业与学位类型（学硕/专硕/直博），并提供一键快捷补充模板；下一轮补充后自动合并原规划目标无缝进入联网检索与多导师圆桌。详见 [active_clarification.py](src/collab_mas/collaboration/active_clarification.py) · [单测](tests/test_v1_22_3_active_clarification.py)
- **`v1.22.2` 多智能体复合提问拆解、排除过滤与 50,400 条全唯一对话压测**：复现 MA-RAG (arXiv:2505.20096) + Exclusion-RAG (arXiv:2510.18633) + ReAgent (EMNLP 2025) + Stage-Aware Decomposition (ACL 2025)（[论文笔记](docs/papers/v1_22_2_compound_query_decomposition/PAPER_NOTES.md)），彻底修复否定院校误提目标、子串碰撞（`东北大学→北大`/`集成电路→成电`）、指定导师与研究方向漏拆及排除校毒化回复问题；在 **50,400 条严格唯一、覆盖 196 所高校 × 12 类偏门/复合逻辑**的压测集上全链路通过率由 **`1.82% → 100.00%`**（`50,400/50,400` 零失败）。详见 [v1.22.2 回测报告](deliverables/zhiwu_v1_22_2_compound_query_decomposition/v1_22_2_backtest_report.md) · [汇总指标 JSON](deliverables/zhiwu_v1_22_2_compound_query_decomposition/summary_50400_backtest.json) · [50,400 条对话日志归档](deliverables/zhiwu_v1_22_2_compound_query_decomposition/dialogue_stress_test_50400_log.csv.gz)
- **`v1.22.1` 喜怒哀惧四维情绪触发机制 + 联网检索与静默追问**：彻底移除导师固定套话开场白（`先把节奏稳住`/`思路展开` 等），改由基于 6,303 条原始招生对话“先四维量化再反向岭回归训练”的 `FourDimEmotionEngine`（138 个带正负号加减权重的四维情绪词 + 实证 Q→A 响应策略映射，留出测试集主导情绪准确率 **`96.06%`**，四维 Pearson r **`0.9808–0.9971`**）动态触发导师语气，并上线 `POST /api/v1/emotion/score-4d` 与 SSE `emotion_4d`；同步接入联网检索 `WebSearchAgent`（网页原文摘录总结）与静默追问 `FollowUpSuggestionBot`，保持既有画像与模型架构零改动。详见 [四维情绪模型资产](configs/emotion/v1_22_1_four_dim_emotion_model.json) · [训练脚本](pipelines/43_v1_22_1_train_4d_emotion_trigger.py)
- **`v1.22` 组会录音与三份 LEPIS 方案全项合规补齐**：对照 29 分钟组会录音与三份方案文档补齐全部 6 项缺口——上线 5 个生产接口与内置手机/电脑端可交互原型 `GET /`（同步导出 [独立演示页](deliverables/zhiwu_v1_22_spec_compliance/zhiwu_interactive_demo.html)）、将个体化阈值观点演化与导师话术风格接入正式循环圆桌、彻底清除模板 F 全部硬编码基线常数并修复调度器安抚提权。RTX 5070 实测模板 F **`2/4 → 4/4 (+50.0 pp)`**、实时观点演化 `考研 → 就业`。详见 [v1.22 合规报告](deliverables/zhiwu_v1_22_spec_compliance/v1_22_spec_compliance_report.md)
- **`v1.21` 真实 E5 实体对齐、噪声清洗、Cross-Encoder 精排与自适应拒答**：下载复现 4 篇 2024–2025 顶会 PDF（[论文笔记](docs/papers/v1_21_entity_aligned_rag_and_rerank/PAPER_NOTES.md)），22 条未见真实咨询跨校漂移 **`86.36% → 0.00%`**、前提错配 **`68.18% → 0.00%`**、8 条 `test` 均耗时 **`10.55s → 4.23s`（`2.50×`）**。详见 [v1.21 报告](deliverables/zhiwu_v1_21_entity_aligned_rag_and_rerank/v1_21_report.md)
- **`v1.20` 对抗检索防御、多轮信念修订、极限 OOD 情绪与实时 SSE 圆桌**：下载复现 4 篇顶会 PDF（[论文笔记](docs/papers/v1_20_robustness_and_belief_revision/PAPER_NOTES.md)），80 例情绪 **`80/80`**、32 例 GPU 语义评估 **`32/32`**、对抗防御 **`3/3`**、MultiChallenge 信念修订 **`5/5`** 并上线 `/api/v1/roundtable/loop/stream`。详见 [v1.20 报告](deliverables/zhiwu_v1_20_robustness_and_belief_revision/v1_20_report.md)
- **`v1.19` 两轮极限闭环优化（原子引文 + 去回音路由 + 双向情绪护栏 + Mem0/FreshLLMs + GPU 批推理）**：新增下载复现 6 篇顶会 PDF（[论文笔记](docs/papers/v1_19_ceiling_optimization/PAPER_NOTES.md)），12 场景 `[KB_*]` 引文 **`37.5% → 100.0%`**、平均耗时 **`22.59s → 6.26s`**（提速 **`3.61×`**）。详见 [v1.19 报告](deliverables/zhiwu_v1_19_ceiling_optimization/v1_19_report.md)
- **`v1.18` 认知评估情绪优化与四角色多智能体循环圆桌架构**：下载复现 6 篇 2024–2025 顶会论文（[论文笔记](docs/papers/v1_18_emotion_and_mas/PAPER_NOTES.md)），落地四角色架构与 `/api/v1/roundtable/loop` 接口。详见 [v1.18 报告](deliverables/zhiwu_v1_18_emotion_and_mas_loop/v1_18_report.md)
- **`v1.17` 引文忠实度守卫**：下载并引用 5 篇论文（[论文笔记](docs/papers/v1_17_citation_faithfulness/PAPER_NOTES.md)），新增 `claim_evidence.py` 子句级矛盾守卫，36 例准确率与矛盾检出率均达 **`1.0000`**。详见 [v1.17 报告](deliverables/zhiwu_v1_17_citation_faithfulness/v1_17_report.md)
- **`v1.16` 细粒度证据归因与 OOD 模态门控**：复现 ALCE / FRONT / SelfCite / CiteFix（[论文笔记](docs/papers/v1_16_fine_grained_attribution/PAPER_NOTES.md)），206 例 CheckList 全过 **`206/206`**，资产随 `Dockerfile` 构建期校验入镜。详见 [v1.16 报告](deliverables/zhiwu_v1_16_fine_grained_attribution/v1_16_report.md)
- **自动化测试与入口验收**：**202 项自动化测试全部离线通过**（含三模式/成长/质量门生产 API 与演示原型、个体化观点演化、零硬编码模板 F、Power-of-Noise 跨校实体与前提过滤、RankRAG 跨编码精排、Adaptive-RAG `CNG_` R1 收敛、AbstentionBench/Sufficient Context 拒答、StruQ/ConflictBank 对抗防御、MultiChallenge 信念修订、80 例情绪认知评估、四角色循环圆桌与 SSE 流式接口、引文矛盾阻断、206 例规则 CheckList 及 `Quiz → /api/v1/chat/stream` 验证），每次推送由 GitHub Actions 执行 `ruff` 与 `pytest`。[后端接入及验收](docs/architecture/domestic_mvp_backend.md)
- **国内 MVP 冻结数据（`v1.0`）**：包含 **101 组有来源的中文招生咨询**，Train / Val / Test 为 **79 / 11 / 11**。[数据统计](artifacts/mvp/domestic/summary.json) · [冻结清单](artifacts/mvp/domestic/manifest.json)
- **`v1.2` 全链路数据与 3B 评测资产**：[v1.2 交付包](deliverables/zhiwu_v1_2_release/README.md) · [画像质量审核与复现规范](deliverables/persona_quality_reproduction/annotation_guide.md)
- **独立英文海外语料（已在 `v1.8`+ 中文画像中 100% 隔离）**：包含 101 组英文学生与高校教师问答。[英文语料和画像](可用数据/大学生升学师生画像/README.md)

## 本地启动

```powershell
python -m pip install -e '.[dev]'
python -m pytest
```

首次使用需预取冻结清单中的 E5 权重。本地离线回测还需要 Qwen 权重。

```powershell
python -c "import json; from pathlib import Path; from huggingface_hub import snapshot_download; m=json.loads(Path('artifacts/mvp/domestic/manifest.json').read_text(encoding='utf-8')); snapshot_download(m['embedding_model'], revision=m['embedding_revision']); snapshot_download('Qwen/Qwen2.5-0.5B-Instruct')"
$env:COLLAB_MAS_OFFLINE_ONLY="true"
python -m uvicorn collab_mas.api:create_app --factory --host 127.0.0.1 --port 8000 --workers 1
```

手机端部署的网关、云端模型环境变量和事件字段见接入文档。[接入约定](docs/architecture/domestic_mvp_backend.md#接口约定) · [模型变量模板](.env.example)

## Docker 部署

单机 SQLite 形态，镜像内置 E5 与 Qwen 0.5B 权重，可离线启动。

```powershell
docker compose up -d --build
Invoke-RestMethod http://127.0.0.1:8000/healthz
```

- 数据保存在具名卷 `mvp-data`（容器内 `/data/runtime.sqlite3`），重建容器不丢档案。
- 统一错误体（`code` / `detail` / `request_id`），请求体默认上限 1 MiB、普通接口 60 秒超时；SSE 与多轮仿真由回合截止时间控制。错误码与运维约定见 [运维与错误码](docs/architecture/domestic_mvp_backend.md#运维与错误码)。
- 收到 SIGTERM 时优雅停机，启动及后台任务会清理过期幂等键与超出保留期的旧记录。
- 身份密钥、限流和云端模型变量通过 `.env` 注入，变量含义见 [.env.example](.env.example)。
- 不需要内置权重时用 `$env:PRELOAD_MODELS="false"; docker compose up -d --build`，并把 HuggingFace 缓存挂载到 `/models`。
- 镜像按单进程运行（`--workers 1`）：SQLite 与进程内限流器不跨进程共享，横向扩容需先替换存储与限流实现。

## 复现与来源

```powershell
python pipelines/10_build_domestic_mvp.py
python pipelines/29_v1_2_step5_kb_clean_persona_inject_and_release_gate.py
```

- `src/collab_mas/`、`configs/`、`roundtable/` 和 `pipelines/` 包含后端服务、圆桌交互引擎、v1.2 数据与评测流水线。[逐文件改动清单](docs/architecture/domestic_mvp_change_log.md) · [架构与文献笔记](docs/papers/design_takeaways.md)
- 国内数据的答复主体可追溯到公开招生单位账号。个人教师身份和转载、训练授权仍待核验。原始采集与超大权重/向量保存在本地工作区（已通过 `.gitignore` 隔离）。
