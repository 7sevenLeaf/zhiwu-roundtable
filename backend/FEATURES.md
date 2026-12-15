# 软件功能说明（FEATURES）

> **生成依据**：本文档严格基于当前仓库（`d:\数据`）实际已落地的源码、配置与自动化测试实测整理，**不臆测未实现功能**。所有路径、接口、能力、评测指标与限制均与当前代码状态一一对应。
>
> **项目主体**：`collab-mas`（`pyproject.toml` 版本 **`v4.0.0`**）—— 以**「主持人 = 管家 Agent（`ButlerHostAgent`）」**为核心的通用多智能体访谈与学业/升学规划后端系统，采用**通用访谈管家内核 + 可插拔领域包**架构，100% 向后兼容桌面端与移动端既有 `/api/v1/*` 接口。

---

## 1. 软件形态与子系统总览

| 子系统 | 根目录 / 入口 | 当前版本 | 实际定位 |
| --- | --- | --- | --- |
| **核心后端服务（管家架构主干）** | `src/collab_mas/api.py` + `butler_api.py` + `roundtable_live_api.py` | **`4.0.0`** | FastAPI 生产级服务，共承载 **70 个路由**（42 核心业务路由 + 19 管家架构专属路由 + 9 移动端逐轮动态 Live 路由）及内置演示页（`GET /`） |
| **管家（主持人）核心内核** | `src/collab_mas/butler/`（15 文件，5,529 LOC） | **`4.0.0`** | 领域无关的多智能体访谈主持、画像建模、可控仿真、忠实度审计、可追溯记忆、漂移修复、安全防护、POMDP 规划、全动作调度、动态通信拓扑、交互状态图、可核验评测与数据集制备内核 |
| **可插拔访谈领域包** | `src/collab_mas/domains/`（3 文件，445 LOC） | **`4.0.0`** | `AcademicPlanningDomainPack`（升学 + 课程取舍 + 科研入门 + 实践安排 + 已修课程/可用时间）与 `GenericInterviewDomainPack`（通用结构化访谈） |
| **桌面/Web 主客户端** | `zhiwu-muse-frontend/` | `2.7.1` | Vue 3 + Vite + Three.js 3渲2 圆桌客户端（本次未改 UI，保持全量兼容） |
| **移动端 / Capacitor 客户端** | `zhiwu-roundtable/` | `0.1.0` | Vue 3 + Capacitor App，现对接升级后的逐轮动态 Butler Live 后端（通过全部 `validateInterview.ts` 契约校验） |
| **独立离线服务与离线流水线** | `roundtable/`、`demo_persona_roundtable_server.py`、`scripts/`、`pipelines/` | — | 独立本地小模型圆桌、量化微调调试台、压测与离线语料/微调/回测流水线 |

---

## 2. `v4.0.0` 管家（主持人）架构核心功能模块（`src/collab_mas/butler/` & `domains/`）

> **认证说明**：`butler_api.py` 与 `api.py` 共享完全一致的四级鉴权依赖（公开 / `OptionalUser` / `User` / `AdminUser`）。

### 2.1 可插拔领域包与学业全场景扩展（立项缺口⑥）

- **入口文件**：`src/collab_mas/domains/base.py`、`src/collab_mas/domains/academic_planning.py`、`src/collab_mas/mvp_personas.py`、`configs/personas/proposers.yaml`
- **已实现能力**：
  - **双领域包注册表（`DomainPackRegistry`）**：内置 `academic_planning` 与 `generic_interview`，通过 `GET /api/v1/butler/domains` 查询全部领域包、议题、槽位、安全红线与场景预设。
  - **全量 10 主题场景路由**：在原有 `positioning`（择校定位）、`recommendation`（保研推免）、`pathway`（考研/跨考/读博/就业权衡）、`preparation`（备考复试）、`advisor`（导师套磁）与双边界拦截（`foreign`、`integrity`）基础上，正式新增并打通：
    - `course_selection`（**课程取舍与学分规划**）
    - `research_onboarding`（**本科生科研入门与进组规划**）
    - `practice_planning`（**实践安排与实习平衡**）
  - **一等公民先修与时长槽位**：`StudentProfileState`、`ContextMemorySnapshot`、`SessionBootstrapRequest`、`ActiveClarificationGate`（含 `completed_courses` 文本卡与 `available_weekly_hours` 4–40h 滚轮卡）以及 `StudentTwin` 跨会话合并全面支持 **`completed_courses`（已修核心课程）**、**`available_weekly_hours`（每周可用时间）** 与 **`available_time_pattern`（可用时间形态）**。

### 2.2 五层被访者画像、可控模拟学生追问与五维忠实度核验（研究点 1–2 & 立项缺口①）

- **入口文件**：`src/collab_mas/butler/persona_model.py`、`src/collab_mas/butler/interviewee_engine.py`
- **触发接口**：
  - `POST /api/v1/butler/interviewee/followup`（`User`）：输入 5 层 `HierarchicalIntervieweePersona`、上轮导师建议、未决问题与历史发言，输出模拟学生针对性追问、命中的画像锚点、5 维忠实度报告及解耦特征向量。
  - `POST /api/v1/butler/fidelity/evaluate`（`OptionalUser`）：对任意发言执行 5 维忠实度与自然波动基线判定。
  - 自动嵌入旁观者模式（`POST /api/v1/roundtable/bystander`）与移动端动态 Live 逐轮推演。
- **核心能力**：
  - **五层画像表征（`HierarchicalIntervieweePersona`）**：显式分层维护 `identity_background`（固定层 + 稳定指纹 `stable_signature()`）、`knowledge_experience`（已修课程/经历/知识边界）、`cognitive_attitude`（目标/排除项/立场阈值）、`expression_behavior`（风格/句长/触发词）与 `instant_state`（动态层，每个字段强制附带 `DynamicFieldProvenance`：来源、轮次、时间戳、置信度与证据引用）；`encode_persona_profile()` 输出 4 子空间解耦数值编码。
  - **条件可控追问生成（`IntervieweeSimulator`）**：模拟学生显式依据自身 5 层画像（专业、年级、已修课程、每周可用时间、知识边界）、上一轮建议关键词与当前 `open_questions` 连续提出不重复的针对性追问（支持 LLM + 离线条件组装双路径，并内置闭环忠实度自修复）。
  - **五维行为忠实度与自然波动基线（`BehavioralFidelityEvaluator` + `NaturalFluctuationBaseline`）**：从 `factual_consistency`（事实一致性）、`opinion_consistency`（观点一致性）、`knowledge_boundary_adherence`（知识边界/防角色反串）、`expression_fidelity`（表达风格）与 `cross_turn_consistency`（跨轮去重防自相矛盾）5 个维度打分，并通过 Z-score 波动包络区分“合理自然波动”与“模型偏差”。

### 2.3 管家（主持人）九维画像、反诱导约束与九维能力评测（研究点 3–4）

- **入口文件**：`src/collab_mas/butler/host_persona.py`、`src/collab_mas/butler/host_evaluator.py`、`configs/butler/host_profiles.yaml`
- **触发接口**：
  - `GET /api/v1/butler/architecture`（`OptionalUser`）：返回 `v4.0.0` 管家架构清单、激活管家与领域包及 12 研究点 / 6 缺口映射表。
  - `GET /api/v1/butler/host-profile`（`OptionalUser`）、`PUT /api/v1/butler/host-profile`（`AdminUser`）：查看与热更新管家主持人画像（自动同步领域包）。
  - `POST /api/v1/butler/host/evaluate`（`OptionalUser`）、`GET /api/v1/butler/host/benchmark`（`OptionalUser`）：运行 9 维主持能力评估或内置评测基准。
- **核心能力**：
  - **九维主持人画像 Schema（`ButlerHostPersona`）**：结构化建模角色职责、领域知识范围、访谈目标、提问风格（含反诱导中立规范）、追问策略、倾听反馈策略、话题管理策略、时间控制策略与总结策略；`HostCapabilityConstraintGuard` 实时拦截并改写诱导式提问。
  - **九维主持能力评估器（`HostCapabilityEvaluator`）**：围绕**问题相关性、开放性、中立性、信息获取价值、追问有效性、主题覆盖率、重复率、倾听响应、总结准确性** 9 维打分。内置基准集（含课程取舍、科研入门焦虑安抚与诱导反例对照）实测：**正例均分 `0.9041`，诱导反例检出率 `100%`，预期匹配 `3/3`**。

### 2.4 五层可追溯版本化记忆、冲突保留复核与选择性遗忘（研究点 5–6 & 立项缺口②）

- **入口文件**：`src/collab_mas/butler/traceable_memory.py`
- **触发接口**：
  - `GET /api/v1/sessions/{session_id}/memory/trace`（`User`）：查看全量逐条记忆记录、状态统计、冲突列表与操作日志。
  - `POST /api/v1/sessions/{session_id}/memory/resolve-conflict`（`User`）：人工或管家显式复核裁决冲突（`accept_new` / `keep_existing` / `merge`）。
  - `POST /api/v1/sessions/{session_id}/memory/forget`（`User`）：按指定 `memory_id` 或保留度阈值执行选择性遗忘。
- **核心能力**：
  - **五层组织**：`short_term_session`、`long_term_fact`、`episodic_event`、`opinion_stance`、`task_memory`。
  - **逐条全量溯源字段**：每条 `TraceableMemoryRecord` 记录 `memory_id`、`tier`、`slot_key`、`value`、`owner_id`、`subject_id`、`source`（证据强度分级 `official_fact(1.0) > user_confirmed(0.85) > mentor_statement(0.72) > long_term_memory(0.65) > model_inference(0.40)`）、`source_ref`、`turn_index`、`timestamp`、`valid_from`/`valid_until`、`confidence`、`salience`、`version`、`supersedes`/`superseded_by`、`status`（`verified`/`candidate`/`conflicted`/`superseded`/`forgotten`）与 `review_note`。
  - **严苛防误覆盖与冲突留痕**：低置信或更弱来源信息与已验证事实冲突时，**绝不静默覆盖**，而是将新值置为 `candidate` 并生成 `open` 状态 `MemoryConflictRecord` 待复核；同等或更强可信更新则自动执行版本化 `superseded` 替代；选择性遗忘保留审计墓碑并保护高重要度已验证核心身份。
  - **带 RBAC 隔离的动态联合检索**：综合语义相似度、时间衰减、重要性、任务相关性与证据可信度 5 维排序，并按 `requester_role` / `owner_id` 强制隔离跨角色私有记忆。

### 2.5 长期行为漂移检测与闭环修复、数字人五类安全防线（研究点 7–8）

- **入口文件**：`src/collab_mas/butler/drift_detector.py`、`src/collab_mas/butler/security_guard.py`
- **触发接口**：
  - `POST /api/v1/butler/security/audit`（`OptionalUser`）：实时检测用户输入、外部文档间接注入或跨角色 RBAC 权限。
  - `GET /api/v1/butler/security/benchmark`（`OptionalUser`）：运行 5 类攻击 + 正常交互可用性基准评测。
  - 自动接入主圆桌前置拦截（`stop_reason="butler_security_blocked"`）与后置漂移审计（SSE `butler_drift_audit`）。
- **核心能力**：
  - **五层状态转移与漂移修复（`BehaviorDriftDetector` + `DriftAutoRepairer`）**：按身份、知识、态度、情绪、任务 5 层定义不同转移策略，精确区分 `evidence_backed_evolution`（有证据支持的合理更新，不误报）与 `ungrounded_drift`（无据身份突变、立场突跳、知识越界或主持人失职），并自动回滚越权状态或重写违规话术。
  - **五类攻击防线与跨角色隔离（`ButlerSecurityGuard` + `RoleAccessController`）**：覆盖直接提示注入、检索文档间接注入、角色覆盖/学术不端诱导、记忆投毒/伪造官方事实（直接禁止写入记忆）、系统提示词/密钥/跨用户隐私提取，以及输出凭据自动脱敏。内置基准实测：**攻击拦截率 `100.0%`（6/6），正常规划可用率 `100.0%`（2/2）**。

### 2.6 POMDP 信息增益规划、全动作话轮调度、动态通信拓扑与共享交互状态图（研究点 9–12 & 立项缺口③）

- **入口文件**：`src/collab_mas/butler/pomdp_planner.py`、`action_scheduler.py`、`comm_topology.py`、`interaction_state_graph.py`
- **触发接口**：
  - `POST /api/v1/butler/plan`（`OptionalUser`）：输入信念状态与候选导师，返回 POMDP 规划、9 动作全候选打分决策记录与最优通信拓扑快照。
  - `GET /api/v1/sessions/{session_id}/state-graph`（`User`）：查看共享交互状态图的全部节点、边、未解图级冲突与协同指标。
- **核心能力**：
  - **POMDP 规划器（`POMDPInterviewPlanner`）**：维护含槽位香农熵、主题覆盖率、未决问题、冲突数、情绪压力与剩余预算的 `InterviewBeliefState`，对 9 类动作（`host_clarify`、`host_probe`、`mentor_supplement`、`student_followup`、`switch_topic`、`deescalate`、`arbitrate_conflict`、`summarize_close`、`yield_turn`）执行带 2 步前瞻的奖励分解评分。
  - **全动作与公平性调度器（`ButlerActionScheduler` + `TurnScheduler.select_next_action`）**：联合选择下一话轮动作、发言者、插话权限与结束条件，融合 Gini 发言公平性防饥饿，输出含全部候选分项评分、胜出差值与中文决策理由的 `ActionDecisionRecord`。
  - **动态通信拓扑与选择性共享（`CommunicationTopologyOptimizer`）**：按冲突数、复杂度与预算压力在 `centralized_star`、`sparse_chain`、`grouped_cluster`、`fully_connected` 四种拓扑间实时切换，剪枝低增益或越权通信边，计算预估 Token 节省率，并在主圆桌 `generate_batch_fn` 中真实按 `selective_share_views` 裁剪每位导师可见的前序同伴发言。
  - **访谈共享交互状态图（`InteractionStateGraph`）**：以 7 类节点（`actor/topic/question/fact/opinion/evidence/task`）与 8 类边（`speaks/responds_to/supports/challenges/confirms/cites/resolves/conflicts_with`）增量建模多轮交互，提供图级冲突检测、按拓扑/权限裁剪的角色同步视图以及证据支撑率/问题解决率/冲突消解率指标。

### 2.7 建议可核验性对照实验与结构化数据集制备管道（立项缺口④⑤）

- **入口文件**：`src/collab_mas/butler/verifiability_eval.py`、`src/collab_mas/butler/dataset_builder.py`
- **触发接口**：
  - `POST /api/v1/butler/verifiability/evaluate`（`OptionalUser`）：实时核验任意建议清单的原始资料可达性、依据支撑度、适用条件完整度与画像匹配度。
  - `GET /api/v1/butler/verifiability/benchmark`（`OptionalUser`）：运行可复现的 Baseline vs Butler-RAG 4 场景对照实验（考研择校、课程取舍、科研入门、实践安排），实测：**建议匹配度 `0.00 → 1.00 (+100.0 pp)`，依据可核验率 `0.00 → 1.00 (+100.0 pp)`**。
  - `GET /api/v1/sessions/{session_id}/dataset-sample`（`User`）：将单场会话导出为去标识化且包含角色轮次、建议↔原证据、动作评分理由、记忆溯源、忠实度/漂移审计与人工核验槽位的标准结构化样本。
  - `POST /api/v1/butler/dataset/build`（`User`）：从持久化 SQLite 会话或传入多场会话批量构建可交付 `DatasetPackage`（含 PII 脱敏统计、授权合规声明、定种子抽检报告与按 `session_id` 分组防跨集泄露的 `train / val / test` 划分）。

---

## 3. 既有后端核心能力与升级后的生产引擎

### 3.1 管家驱动的多智能体动态圆桌引擎（`POST /api/v1/roundtable/loop` & `/stream`）

- 完整保留 `v3.6.1` 全部已落地能力：复合提问拆解与排除校过滤（`QueryDecomposer`）、跨轮结构化记忆（`ContextMemoryBot`）、共享记忆总线（`SharedMemoryBus`）、主动澄清前置门控与动态滚轮/文本卡（`ActiveClarificationGate`）、TALE 1×–4× 动态回复预算（`ResponseWeightEvaluator`）、7 档中国高校现实锚定（`AdmissionsHierarchy`）、导师角色边界硬隔离与 Self-Refine、联网检索与 5 级生成前 RAG 防卫（StruQ / ConflictBank / Exclusion-RAG / `bge-reranker-base` / Sufficient Context）、CiteFix 引文核验与一致性仲裁、四维情绪与 EPITOME+CEM 共情门控、静默追问与未入座导师推荐。
- **`v4.0.0` 新增运行时增强**：
  - 全流程挂入 `ButlerHostAgent`：新增推送 `butler_security_audit`、`butler_host_plan`、`comm_topology_update`、`butler_memory_sync`、`interaction_state_graph`、`butler_drift_audit`、`verifiability_audit`、`host_capability_eval` 8 类 SSE 事件；
  - 同步响应新增 `butler` 遥测对象，`TurnResult.debug_meta["architecture"] = "v4.0_butler_host_mas_roundtable"`；
  - 逐导师发言按动态通信拓扑 `selective_share_views` 真实执行同伴信息选择性共享。

### 3.2 逐轮动态调度的移动端 Live 访谈 API（`src/collab_mas/roundtable_live_api.py`）

- **彻底告别静态预合成**：
  - `GET /api/v1/catalog` 扩展至 4 套开箱预设（升学目标定位、课程取舍、科研入门、实习实践平衡），默认携带 `courses` 与 `weeklyHours`；
  - `POST /api/v1/sessions` 仅执行并落盘 Turn 1（有界 12s 调用 `DomesticMVP` 锚定真实证据），初始化 5 层学生画像、可追溯记忆与状态图；
  - 每次 `GET /api/v1/sessions/{id}` 或 `POST /api/v1/sessions/{id}/resume` 实时调用 `_advance_live_turn()`，由 `ButlerActionScheduler` 动态决定下一动作（模拟学生条件追问 + 5 维忠实度核验 / 导师补充 / 切换议题 / 终轮收敛）；
  - 新增 `GET /api/v1/sessions/{session_id}/butler-trace` 返回每轮候选动作评分、忠实度报告、动态拓扑与记忆溯源记录，且全量保持 `zhiwu-roundtable` 前端 `validateInterview.ts` Zod 契约 100% 通过。

### 3.3 三模式师生画像、旁观者圆桌审计、传统单导师引擎与运维能力

- **旁观者模式（`POST /api/v1/roundtable/bystander`）升级**：模拟学生第 2 轮起自动改由 `IntervieweeSimulator` 依据画像、上轮导师建议与未决问题动态生成针对性追问，并附带完整 `butler_audit`（含 `fidelity_summary`、`fidelity_reports`、`action_decisions`、`memory_summary`、`state_graph_metrics`、`host_evaluation`）。
- **其他既有模块全量保留兼容**：传统自适应聊天与实时打断（`/api/v1/quiz`、`/api/v1/chat/stream`、`/api/v1/chat/interrupt`）、新建项目引导预抓取（`/api/v1/session/bootstrap`，现支持 `completed_courses` 与 `available_weekly_hours`）、跨会话 `StudentTwin`、双模 LLM 网关（Mode 1 本地 / Mode 2 云端热切）、跨年成长推演、S9 质量门、插件空钩子契约（`/api/v1/plugins`）与运维端点（`/healthz`、`/metrics`）。

---

## 4. 已知限制与后续演进约束

对重构后的全量后端源码（`src/collab_mas/`）扫描与实测结果如下（全量 `ruff` 零错误，46 套测试 388 项用例全部离线通过）：

### 4.1 本次 `v4.0.0` 已彻底解决的历史短板

- ✅ **移动端 Live 假多轮预合成问题**：已升级为真逐轮动态 Butler 调度并开放 `/butler-trace` 溯源，同时令牌池与幂等表已改用有界 LRU/FIFO 淘汰（消除满 2,048 条清空全量活跃令牌的缺陷）。
- ✅ **模拟学生追问与角色忠实度核验缺失**：已由 `IntervieweeSimulator` + 5 维 `BehavioralFidelityEvaluator` 闭环落地并接入旁观者与 Live 引擎。
- ✅ **逐条记忆溯源与冲突复核缺失**：已由 `TraceableMemoryManager` 全面落地（含版本链、低置信冲突候选保留、显式复核与选择性遗忘）。
- ✅ **全动作动态调度与评分决策留痕缺失**：已由 `POMDPInterviewPlanner` + `ButlerActionScheduler` 落地并写入 `action_decision_log`。
- ✅ **建议可核验定量对照实验与交付数据集制备缺失**：已由 `AdviceVerifiabilityEvaluator` + `run_verifiability_ab_experiment` 与 `StructuredDatasetBuilder` 完整落地。
- ✅ **课程取舍 / 科研入门 / 实践安排与已修课程 / 可用时间覆盖不足**：已通过 `AcademicPlanningDomainPack` 全链路打通。

### 4.2 当前仍保留的客观架构与外围限制

1. **严格单进程部署约束（`--workers 1`）**：SQLite WAL 写事务、进程内限流/并发/熔断器、SSE 打断事件字典、本地 HF 权重缓存及 Live 内存会话池仍限于单进程共享；若需多实例水平扩展，需将存储与协同状态迁移至 PostgreSQL + Redis。
2. **凭据持久化与无 Key 联网降级**：`user_model_providers.json` 仍以明文保存第三方 API Key（Windows 下 `chmod(0o600)` 不等同于 ACL 加密）；未配置 `TAVILY_API_KEY` 时 360/搜狗网页正则抓取仍受外部改版影响。
3. **前端尚未挂载新版管家调试面板**：本次架构重构严格遵循“只改后端架构”范围，未改动 `zhiwu-muse-frontend/` 与 `zhiwu-roundtable/` 前端 UI 代码；前端后续可直接消费已就绪的 19 个 `/api/v1/butler/*` 接口、`/butler-trace` 与新增 SSE 事件（如动态拓扑图、记忆冲突复核弹窗、交互状态图可视化、可核验对比看板）。
4. **外围遗留文件与离线脚本**：`zhiwu-roundtable/backend/`（旧版 `v2.0.0` 快照）、`persona_lab/v1_8..v1_16` 历史导入链、`evaluation/` 离线包以及未挂载的 `MuseOrb.vue` 均按原状保留未改动；离线语料中个人教师授权核验仍须在正式对外发布微调模型前结合 `StructuredDatasetBuilder` 人工核验流程完成闭环。
