# 软件架构文档（ARCHITECTURE）

> **生成依据**：本文档严格基于当前代码库（`d:\数据`）实际源码、Python AST 依赖扫描、YAML/JSON 配置与自动化测试实测梳理而成，与 [FEATURES.md](FEATURES.md) 保持单一事实来源一致，不臆测未实现架构。
>
> **架构版本**：`collab-mas v4.0.0` —— **以「主持人 = 管家 Agent（`ButlerHostAgent`）」为核心的通用多智能体访谈后端内核 + 可插拔学业/升学规划领域包架构**（100% 向后兼容现有桌面端与移动端 `/api/v1/*` 契约，完整覆盖 12 项计算机理论研究点与立项审查 6 大架构缺口）。

---

## 1. 架构升级总览：管家（主持人）内核与立项闭环矩阵

### 1.1 核心范式：通用访谈管家内核 + 可插拔领域包

`v4.0.0` 将原本分散在 `RoundtableSupervisor`、`AdminSecretary`、`TurnScheduler` 与 `StudentInputHub` 中的控场能力统一收敛升级为**领域无关的管家（主持人）多智能体内核（`src/collab_mas/butler/`，15 个模块，5,529 LOC，经 AST 扫描实现零反向循环依赖）**，并将垂直业务配置抽离为**可插拔领域包（`src/collab_mas/domains/`，3 个模块，445 LOC）**：

- **主持人即管家（Host = Butler）**：由 `ButlerHostPersona`（9 维能力画像）与 `ButlerHostAgent` 总控全流程——前置安全与权限门控、可追溯版本化记忆治理、POMDP 信息增益规划、全动作动态话轮调度、动态通信拓扑优化与选择性共享、模拟被访者条件追问与 5 维忠实度核验、访谈共享交互状态图维护、长期行为漂移检测与闭环修复、建议可核验性审计、9 维主持能力自评与结构化数据集制备。
- **领域解耦与完整场景覆盖**：内置 `academic_planning`（国内大学生学业与升学规划领域包，在原有考研/保研/推免/择校/复试/套磁基础上补齐**课程取舍 `course_selection`、科研入门 `research_onboarding`、实践安排 `practice_planning`** 及**已修课程 `completed_courses`、每周可用时间 `available_weekly_hours` / `available_time_pattern`**）与 `generic_interview`（通用结构化访谈领域包），支持按需热切换。

### 1.2 12 项理论研究点 ↔ 源码模块与接口追溯矩阵

| 研究主题 | 研究点 | 落地源码模块与核心类/函数 | 运行时挂载与对外接口 |
| --- | --- | --- | --- |
| **一、被访者与主持人（管家）构建** | 1. 被访者画像分层表征与个体特征建模 | `src/collab_mas/butler/persona_model.py`（`HierarchicalIntervieweePersona` 五层模型、`DynamicFieldProvenance`、`encode_persona_profile`） | `ButlerHostAgent.pre_turn_process`、`POST /api/v1/butler/interviewee/followup` |
| | 2. 被访者可控生成与行为忠实度评价 | `src/collab_mas/butler/interviewee_engine.py`（`IntervieweeSimulator`、`BehavioralFidelityEvaluator`、`NaturalFluctuationBaseline`） | 旁观者模式、移动端动态 Live 逐轮推演、`POST /api/v1/butler/interviewee/followup`、`POST /api/v1/butler/fidelity/evaluate` |
| | 3. 主持人（管家）画像与角色能力建模 | `src/collab_mas/butler/host_persona.py`（`ButlerHostPersona` 9 维 Schema、`HostCapabilityConstraintGuard`）+ `configs/butler/host_profiles.yaml` | `GET /api/v1/butler/host-profile`、`PUT /api/v1/butler/host-profile` |
| | 4. 主持人（管家）访谈能力评价与策略生成 | `src/collab_mas/butler/host_evaluator.py`（`HostCapabilityEvaluator` 9 维评分、`HostActionType`、`run_host_capability_benchmark`） | 主圆桌后置自评（SSE `host_capability_eval`）、`POST /api/v1/butler/host/evaluate`、`GET /api/v1/butler/host/benchmark` |
| **二、记忆、安全与长期一致性** | 5. 长短期记忆分层组织与动态检索 | `src/collab_mas/butler/traceable_memory.py`（5 层 `MemoryTier`、`TraceableMemoryManager.retrieve` 联合检索） | `SharedWorldModel.traceable_memory`、`GET /api/v1/sessions/{id}/memory/trace` |
| | 6. 记忆写入、更新、遗忘与冲突消解 | `src/collab_mas/butler/traceable_memory.py`（`write`/`update`/`merge`/`forget`/`detect_conflicts`/`resolve_conflict`、低置信 `candidate` 防覆盖） | 主圆桌 & Bootstrap 同步、`POST /api/v1/sessions/{id}/memory/resolve-conflict`、`POST /api/v1/sessions/{id}/memory/forget` |
| | 7. 角色一致性与长期行为漂移检测及修复 | `src/collab_mas/butler/drift_detector.py`（5 层 `LayeredTransitionRule`、`BehaviorDriftDetector`、`DriftAutoRepairer`） | 主圆桌后置审计（SSE `butler_drift_audit`）、`SharedWorldModel.drift_audit_log` |
| | 8. 数字人安全防护与角色边界保持 | `src/collab_mas/butler/security_guard.py`（`ButlerSecurityGuard` 5 类攻击防护、`RoleAccessController` RBAC、`run_security_benchmark`） | 主圆桌前置拦截（`butler_security_blocked` / SSE `butler_security_audit`）、`POST /api/v1/butler/security/audit`、`GET /api/v1/butler/security/benchmark` |
| **三、多智能体协同交互调度** | 9. 信息增益驱动的自适应提问与访谈规划 | `src/collab_mas/butler/pomdp_planner.py`（`InterviewBeliefState` 香农熵、`POMDPInterviewPlanner` 含 2 步前瞻与奖励拆解） | `ButlerActionScheduler`、`POST /api/v1/butler/plan` |
| | 10. 多智能体动态发言调度与话轮控制 | `src/collab_mas/butler/action_scheduler.py`（`ButlerActionScheduler` 9 类动作 + Gini 公平性 + 完整 `ActionDecisionRecord`）+ `collaboration/turn_scheduler.py` | 主圆桌（SSE `butler_host_plan`）、旁观者模式、移动端逐轮 Live、`POST /api/v1/butler/plan` |
| | 11. 多智能体通信拓扑优化与选择性共享 | `src/collab_mas/butler/comm_topology.py`（`CommunicationTopologyOptimizer` 4 种拓扑动态切换 + 剪枝 + `selective_share_views`） | 主圆桌逐轮动态过滤 `running_peers`（SSE `comm_topology_update`）、`POST /api/v1/butler/plan` |
| | 12. 多智能体交互状态建模与协同过程控制 | `src/collab_mas/butler/interaction_state_graph.py`（`InteractionStateGraph` 7 类节点 / 8 类边、图冲突检测、角色同步视图、协同指标） | 主圆桌增量入图（SSE `interaction_state_graph`）、`GET /api/v1/sessions/{id}/state-graph` |

### 1.3 原立项审查 6 大架构缺口闭环对照

| 立项方向 | 审查指出的缺口 | `v4.0.0` 架构级闭环实现 |
| --- | --- | --- |
| **1. 师生画像与角色仿真** | 未展示模拟学生能否依据自身画像、上轮建议与未决问题连续针对性追问并接受忠实度核验 | `IntervieweeSimulator` 基于 5 层画像（含已修课程、每周可用时间、知识边界）、上轮建议与未决问题生成多轮针对性追问；每轮强制经 `BehavioralFidelityEvaluator`（5 维 + 自然波动基线）核验，已接入旁观者模式、移动端动态 Live 与 `/api/v1/butler/interviewee/followup` |
| **2. 长期记忆与一致性** | 缺少逐条记忆的来源、轮次、置信度、主体归属及冲突保留/复核/修正规则 | `TraceableMemoryRecord` 逐条记录 `source`/`source_ref`/`turn_index`/`timestamp`/`valid_from`/`valid_until`/`confidence`/`owner_id`/`subject_id`/`version`/`supersedes`/`status`；低置信冲突自动滞留 `candidate` + 生成 `MemoryConflictRecord` 禁止静默覆盖已验证事实，支持 API 显式复核与选择性遗忘 |
| **3. 动态话轮调度** | 仅证明导师发言排序，缺少「学生追问/教师补充/切换议题」全动作选择与完整评分决策记录 | `ButlerActionScheduler` + `POMDPInterviewPlanner` 联合评估 9 类话轮动作与发言者公平性，每轮落盘完整 `ActionDecisionRecord`（全候选得分明细、胜出差值、熵与覆盖率、中文理由）至 `world.action_decision_log` 与 SSE `butler_host_plan` |
| **4. 建议可核验** | 缺少量化回答建议匹配度与依据可核验率提升幅度的对照实验 | `AdviceVerifiabilityEvaluator` 逐条校验原始资料可达性、依据支撑度与适用条件完整度；内置可复现基线对照实验 `run_verifiability_ab_experiment()` 与 `/api/v1/butler/verifiability/benchmark`，实测 4 场景均实现可量化正向提升 |
| **5. 结构化数据制备** | 裸会话 JSONL 导出距交付数据集缺少证据/调度理由/人工核验对应及授权/去标识化/抽检/划分 | `StructuredDatasetBuilder` 与 `POST /api/v1/butler/dataset/build` 将角色轮次、建议↔原证据、动作评分理由、记忆溯源、忠实度/漂移审计与人工核验槽位对齐，内置正则 PII 自动脱敏、授权清单、定种子抽检报告与按 `session_id` 分组防泄露 `train/val/test` 划分 |
| **6. 应用原型与场景覆盖** | 缺少课程取舍、科研入门、实践安排及已修课程/可用时间；移动端 Live 后续轮次为预合成 | `AcademicPlanningDomainPack` + `StudentProfileState` + `ContextMemoryBot` + `ActiveClarificationGate` + `proposers.yaml` 全面支持 3 大新场景及 `completed_courses`/`available_weekly_hours`；`roundtable_live_api.py` 彻底重构为**逐轮懒执行动态 Butler 调度**并提供 `/butler-trace` 实案溯源 |

---

## 2. 技术栈、核心依赖与运行环境

### 2.1 后端技术栈（`collab-mas v4.0.0`，`pyproject.toml`）

| 层次 | 技术 / 依赖 | 版本约束 | 实际用途 |
| --- | --- | --- | --- |
| **语言与构建** | Python + `setuptools` | `Python >= 3.10`（CI 与 Docker 使用 `3.12`） | `src/` 布局包管理，PEP 621 `pyproject.toml` |
| **Web / ASGI** | `fastapi`、`uvicorn` | `fastapi >= 0.133`、`uvicorn >= 0.30` | 应用工厂 `collab_mas.api:create_app`，挂载 `butler_api` 与 `roundtable_live_api`，单进程 ASGI（`--workers 1`） |
| **数据校验与配置** | `pydantic`、`pyyaml` | `pydantic >= 2.5`、`pyyaml >= 6.0` | 严格 `extra="forbid"` 契约、`SharedWorldModel`/Butler 状态序列化、`host_profiles.yaml`/`models.yaml`/`collaboration.yaml`/`proposers.yaml` |
| **本地推理与向量** | `torch`、`transformers`、`numpy`、`scikit-learn`、`pyarrow` | `torch >= 2.1`、`transformers >= 4.45`、`numpy >= 1.24` | 本地 Qwen LLM 流式推理、`multilingual-e5-base` 句向量、`bge-reranker-base` 跨编码精排、岭回归情绪模型 |
| **中文检索与抓取** | `jieba`、`rank-bm25`、`requests`、`beautifulsoup4` | `jieba >= 0.42.1`、`rank-bm25 >= 0.2.2`、`requests >= 2.31`、`beautifulsoup4 >= 4.12` | OpenAI 兼容 HTTP 客户端、联网检索（Tavily / 360 / 搜狗）与网页正文抓取 |
| **持久化与鉴权** | Python 标准库 `sqlite3`、`hmac`、`hashlib` | 标准库内置 | WAL 模式 SQLite 事务存储与零外部依赖 HS256 JWT 签验 |
| **质量保障** | `pytest`、`httpx`、`ruff`（dev extras） | `pytest >= 8.0`、`httpx >= 0.27`、`ruff >= 0.6` | 46 个后端测试文件共 **388 项自动化用例**（14,818 LOC），全量离线通过且 `ruff` 零警告 |

### 2.2 前端与客户端（本次架构重构保持契约 100% 兼容，未改 UI）

| 客户端 | 根目录 | 接入协议与兼容性 |
| --- | --- | --- |
| **`zhiwu-muse-frontend` (`v2.7.1`)** | `zhiwu-muse-frontend/` | Vue 3 + Three.js 3渲2 桌面/Web 客户端，通过 `POST /api/v1/roundtable/loop/stream` 等既有 SSE/REST 接口无缝接入，新增 `butler_*` SSE 事件与 `butler` 遥测字段向下兼容 |
| **`zhiwu-roundtable` (`v0.1.0`)** | `zhiwu-roundtable/` | Vue 3 + Capacitor 移动端 App，通过 `roundtable_live_api.py` 9 个路由接入，完全通过 `validateInterview.ts` Zod 契约校验，现由后端逐轮实时动态管家调度驱动 |
| **内置 Demo UI** | `src/collab_mas/demo_ui.py` | `GET /` 响应式单页演示原型 |

---

## 3. 仓库目录结构与代码规模（实盘扫描）

```text
d:\数据\
├── src/collab_mas/                      # 核心后端 Python 包（110 文件，49,547 LOC）
│   ├── api.py                           # FastAPI 应用工厂、42 核心路由、鉴权、并发租约与异常管理
│   ├── butler_api.py                    # [v4.0 NEW] 管家架构专属 19 个 REST 路由（评测/规划/记忆/图/数据集）
│   ├── roundtable_live_api.py           # [v4.0 UPGRADED] 移动端逐轮动态 Butler 调度 9 路由（含 /butler-trace）
│   ├── mvp.py                           # DomesticMVP 核心服务（挂载 ButlerHostAgent，支持拓扑选择性共享）
│   ├── mvp_personas.py                  # PersonaDirectory、10 主题路由（含选课/科研入门/实践安排）与自定义导师
│   ├── ops.py                           # RequestGuardMiddleware、HS256 JWT、限流/并发/熔断/Prometheus
│   ├── storage.py                       # SQLiteSessionStore（WAL + v1→v4 迁移 + 会话列表查询）
│   ├── demo_ui.py                       # 内置单页响应式 HTML 原型（GET /）
│   ├── student_admissions_backend.py    # 英文师生证据检索门面（独立未挂载）
│   ├── butler/                          # [v4.0 NEW] 领域无关管家（主持人）核心引擎（15 文件，5,529 LOC，零循环依赖）
│   │   ├── host_engine.py               # ButlerHostAgent 总控内核（pre_turn / post_turn / followup / manifest）
│   │   ├── persona_model.py             # RP1: 五层被访者画像 Schema、动态溯源与解耦特征编码
│   │   ├── interviewee_engine.py        # RP2+Gap1: 条件可控模拟学生追问 + 五维忠实度 + 自然波动基线
│   │   ├── host_persona.py              # RP3: 九维管家（主持人）画像与反诱导能力约束门控
│   │   ├── host_evaluator.py            # RP4: 九维主持能力评估器与内置基准集
│   │   ├── traceable_memory.py          # RP5-6+Gap2: 五层可追溯版本化记忆、write/update/merge/forget 与冲突复核
│   │   ├── drift_detector.py            # RP7: 五层状态转移、证据演进 vs 无据漂移判别与闭环自修复
│   │   ├── security_guard.py            # RP8: 五类攻击防护、RBAC 跨角色隔离、输出校验与安全基准
│   │   ├── pomdp_planner.py             # RP9: 香农熵信念状态、EVPI 信息增益与 2 步前瞻 POMDP 规划器
│   │   ├── action_scheduler.py          # RP10+Gap3: 九类话轮动作 + 发言公平性联合调度与完整决策记录
│   │   ├── comm_topology.py             # RP11: 四模式动态有向通信拓扑优化、冗余剪枝与选择性共享视图
│   │   ├── interaction_state_graph.py   # RP12: 7 节点 / 8 边访谈共享交互状态图、冲突检测与协同指标
│   │   ├── verifiability_eval.py        # Gap4: 建议可核验性三维审计与 Baseline vs Butler-RAG 对照实验
│   │   └── dataset_builder.py           # Gap5: PII 去标识化、授权声明、定种子抽检与防泄露 train/val/test 制备
│   ├── domains/                         # [v4.0 NEW] 可插拔访谈领域包（3 文件，445 LOC）
│   │   ├── base.py                      # DomainPack 抽象、GenericInterviewDomainPack 与注册表
│   │   └── academic_planning.py         # Gap6: 国内学业升学领域包（含课程取舍/科研入门/实践安排与先修/时长槽位）
│   ├── collaboration/                   # 多智能体圆桌、上下文记忆、拆解、澄清、TALE预算、边界与核验（22 文件，11,549 LOC）
│   ├── persona_lab/                     # LEPIS 画像目录、四维情绪、共情、观点演化与 v1.8–v1.17 门控（32 文件，18,242 LOC）
│   ├── retrieval/                       # 冻结 E5 向量库、bge-reranker 精排与联网搜索 Agent（6 文件，1,826 LOC）
│   ├── models/                          # 模型注册表、本地 HF 推理与 OpenAI 兼容云端客户端（5 文件，1,742 LOC）
│   ├── substrate/                       # SharedWorldModel（含管家持久化状态）、StudentTwin、能量池、因果图（8 文件，1,116 LOC）
│   ├── gating/                          # ConfidenceGate、IntentGuard、ConsensusDetector（4 文件，447 LOC）
│   ├── evaluation/                      # 独立离线评估框架（3 文件，387 LOC）
│   └── plugins/                         # 插件注册表与 4 钩子协议（2 文件，161 LOC）
├── configs/
│   ├── butler/host_profiles.yaml        # [v4.0 NEW] 管家（主持人）画像配置（学业管家 + 通用访谈管家）
│   ├── personas/proposers.yaml          # [v4.0 UPGRADED] 扩展课程取舍/科研入门/实践安排雷达分与主题权限
│   └── ...                              # models.yaml、collaboration.yaml、mvp_facts.json、emotion 与 v1.11–v1.22 画像
├── tests/                               # 46 个自动化测试套件（14,818 LOC，含 test_v4_0_0_butler_host_architecture.py）
├── zhiwu-muse-frontend/                 # 桌面/Web 3渲2 主前端（保持契约兼容，未改）
├── zhiwu-roundtable/                    # Capacitor Web/Android/iOS 客户端（保持契约兼容，未改）
└── roundtable/ & demo_persona_roundtable_server.py & pipelines/
```

---

## 4. 系统总体架构与分层设计

系统升级为**单进程七层分层架构**，将「管家（主持人）认知调度内核」与「可插拔领域包」作为独立中枢，统筹安全防线、可追溯记忆、多智能体协同调度、混合 RAG 防卫与持久化层：

```mermaid
flowchart TB
    subgraph L1["1. 客户端与接入层"]
        C1["zhiwu-muse-frontend (Vue3 + Three.js)"]
        C2["zhiwu-roundtable (Capacitor Web/Android/iOS)"]
        C3["内置 Demo UI (GET /) & 评测/数据集调用方"]
    end

    subgraph L2["2. 网关与运行保护层 (ops.py)"]
        M1["CORSMiddleware + RequestGuardMiddleware (RequestID / 限流 / 并发 / 1MiB / 超时 / Prometheus)"]
        M2["多轨鉴权 (Proxy Token / HS256 JWT / Admin Token / rt-live Token)"]
    end

    subgraph L3["3. 接口路由层 (70 路由)"]
        R1["api.py (42 路由: 主圆桌 / 会话 / 档案 / 画像 / 情绪 / 模型 / 运维)"]
        R2["butler_api.py (19 路由: 管家画像 / 领域包 / 模拟追问 / 忠实度 / 主持评测 / 安全 / POMDP规划 / 可核验 / 记忆复核 / 状态图 / 数据集制备)"]
        R3["roundtable_live_api.py (9 路由: 逐轮动态 Live 调度 + /butler-trace)"]
    end

    subgraph L4["4. 业务编排与领域包层 (mvp.py + domains/)"]
        B1["DomesticMVP (挂载 ButlerHostAgent 与 MultiAgentDiscussionLoop)"]
        B2["DomainPackRegistry (AcademicPlanningDomainPack / GenericInterviewDomainPack)"]
        B3["CuratedPersonaCatalog & PersonaDirectory (三模式画像 + 10 场景路由)"]
    end

    subgraph L5["5. 管家（主持人）核心内核 (src/collab_mas/butler/)"]
        H1["画像与仿真 (HierarchicalIntervieweePersona / IntervieweeSimulator / 5维 Fidelity / ButlerHostPersona / 9维 HostEvaluator)"]
        H2["记忆与可信治理 (TraceableMemoryManager 5层版本化 / BehaviorDriftDetector + AutoRepair / ButlerSecurityGuard + RBAC)"]
        H3["协同调度中枢 (POMDPInterviewPlanner / ButlerActionScheduler 9动作 / CommunicationTopologyOptimizer 4拓扑 / InteractionStateGraph)"]
        H4["核验与数据交付 (AdviceVerifiabilityEvaluator + A/B对照 / StructuredDatasetBuilder PII脱敏+划分)"]
    end

    subgraph L6["6. 协作圆桌与 RAG 引擎层 (collaboration/ + persona_lab/ + retrieval/)"]
        E1["MultiAgentDiscussionLoop (StudentInputHub / RoundtableSupervisor / AdminSecretary / TurnScheduler)"]
        E2["记忆与控制 (ContextMemoryBot / SharedMemoryBus / QueryDecomposer / ActiveClarification / TALE 1x-4x)"]
        E3["质量与情绪 (RoleBoundary / AdmissionsHierarchy / CiteFix / ClaimEvidence / 4D情绪 + EPITOME共情)"]
        E4["混合检索防卫 (E5 冻结库 / WebSearchAgent / StruQ / ConflictBank / Exclusion-RAG / bge-reranker / SufficientContext)"]
    end

    subgraph L7["7. 持久化与模型基础设施层 (storage.py + models/ + substrate/)"]
        I1["SQLiteSessionStore (runtime.sqlite3 WAL 模式, 持久化 SharedWorldModel 全量管家状态)"]
        I2["ModelRegistry (Mode 1 本地 Qwen / Mode 2 云端 OpenAI 兼容 + 熔断/重试)"]
        I3["原子 JSON 配置 (user_model_providers.json / custom_personas.json) & YAML 资产"]
    end

    C1 & C2 & C3 --> M1 --> M2
    M2 --> R1 & R2 & R3
    R1 --> B1 & B3 & I1
    R2 --> H1 & H2 & H3 & H4 & B2 & I1
    R3 --> B1 & H1 & H3
    B1 --> H1 & H2 & H3 & H4 & E1 & E4 & I2
    B3 --> H1 & H3
    H1 & H2 & H3 --> B2
    E1 --> H1 & H2 & H3 & E2 & E3 & E4
    B1 --> I1
    E4 --> I2
    I2 --> I3
```

---

## 5. 模块依赖关系图（基于 Python AST 全量扫描）

以下包级依赖图直接提取自 `src/collab_mas/` 全部 110 个 `.py` 文件的 AST `ImportFrom` 解析结果。可见新增的 **`butler` → `domains` 严格单向无环**，未引入任何新的循环依赖：

```mermaid
flowchart LR
    subgraph ProdKernel["生产主干与管家内核"]
        root["root (api / butler_api / roundtable_live_api / mvp / mvp_personas / ops / storage / demo_ui)"]
        butler["butler (v4.0 管家主持人内核: 15 文件, 零反向依赖)"]
        domains["domains (可插拔领域包: 3 文件, 零内部依赖)"]
        collab["collaboration (圆桌循环 / 记忆 / 拆解 / 澄清 / 预算 / 核验)"]
        persona["persona_lab (LEPIS 画像 / 4D 情绪 / 共情 / 观点演化 / v1.8..v1.17)"]
        retrieval["retrieval (E5 向量库 / bge-reranker / WebSearchAgent)"]
        models["models (ModelRegistry / LocalHF / OpenAICompat)"]
        substrate["substrate (SharedWorldModel / StudentTwin / EnergyPool / CausalGraph)"]
        gating["gating (ConfidenceGate / IntentGuard)"]
        plugins["plugins (PluginManager)"]
    end

    subgraph OfflineResearch["独立未挂载评估模块"]
        evalpkg["evaluation (harness / metrics)"]
    end

    root --> butler & domains & collab & persona & retrieval & models & substrate & gating & plugins
    butler --> domains
    collab --> butler & persona & retrieval & models & substrate & gating
    persona --> butler
    persona -. "读写共享目录锁" .-> models
    retrieval -. "历史反向依赖" .-> collab
    retrieval --> models & substrate
    substrate --> persona
    gating --> substrate
    evalpkg --> collab & substrate
```

> **依赖卫生核验**：
> - `butler/` 仅依赖标准库、`pydantic`、`pyyaml` 与 `domains/`，可脱离升学垂直业务独立作为通用访谈管家内核复用或测试。
> - 历史遗留双向依赖 `retrieval <-> collaboration`（`web_search_bot.py` 与 `evidence_packer.py` 引用 `collaboration.protocols` 等）保持原状未扩大。

---

## 6. 核心业务与认知数据流转图

### 6.1 管家（主持人）主导的主圆桌全生命周期时序图（`POST /api/v1/roundtable/loop/stream`）

```mermaid
sequenceDiagram
    autonumber
    actor User as 客户端
    participant API as FastAPI (api.py)
    participant DB as SQLiteSessionStore
    participant Butler as ButlerHostAgent (主持人=管家)
    participant Loop as MultiAgentDiscussionLoop
    participant RAG as E5 + WebSearch + 5级防卫
    participant Mentors as 专家导师群 (LLM)

    User->>API: POST /api/v1/roundtable/loop/stream
    API->>DB: BEGIN IMMEDIATE claim() 抢占回合租约
    API-->>User: SSE started

    API->>Loop: 执行多智能体圆桌推演
    Loop->>Loop: Step 1 StudentInputHub (意图/拆解/ContextMemory/4D情绪/共情门控)
    Loop->>Butler: Step 1a ButlerSecurityGuard.inspect_input() 提示注入/角色覆盖/记忆投毒/隐私检测
    Butler-->>User: SSE butler_security_audit
    alt 检测到高危安全攻击
        Butler-->>User: 早退 stop_reason=butler_security_blocked
    else 安全放行
        Loop->>Butler: Step 2 pre_turn_process(): 同步 TraceableMemory -> POMDP规划 -> ButlerActionScheduler -> CommunicationTopologyOptimizer
        Butler-->>User: SSE butler_host_plan / comm_topology_update / butler_memory_sync / supervisor_plan

        Loop->>RAG: Step 3 本地E5 + 并发联网检索 + 5级防卫 (StruQ/ConflictBank/Exclusion/Reranker/SufficientContext)
        RAG-->>User: SSE evidence_guard / secretary_init

        loop Step 5 多轮协作推演 (支持动态拓扑重算)
            Loop->>Butler: 遇冲突或进入新轮次时动态切换拓扑 (sparse_chain / grouped_cluster / fully_connected / centralized_star)
            Loop->>Mentors: 按 selective_share_views 选择性注入前序导师发言 + TALE 1x-4x 预算 + 角色边界
            Mentors-->>User: SSE mentor_typing_start -> mentor_token* -> mentor_reply_ready
            Loop->>Loop: AdminSecretary 纪要/冲突追踪 -> RoundtableSupervisor 收敛/仲裁决策
        end

        Loop->>Butler: Step 7c post_turn_process(): 增量写入 InteractionStateGraph -> 长期漂移检测/修复 -> 建议可核验审计 -> 9维主持能力自评
        Butler-->>User: SSE interaction_state_graph / butler_drift_audit / verifiability_audit / host_capability_eval
        API->>DB: commit_result() 落库 SharedWorldModel (含全量管家状态) & mvp_results
        API-->>User: SSE segment* -> done
    end
```

### 6.2 逐轮动态调度的移动端 Live 访谈时序图（`roundtable_live_api.py`）

彻底取代旧版“首轮调引擎、后续预合成静态模板”机制，实现**每轮真实动态动作调度与模拟学生条件追问**：

```mermaid
sequenceDiagram
    autonumber
    actor App as zhiwu-roundtable 客户端
    participant Live as roundtable_live_api.py
    participant Butler as ButlerHostAgent
    participant MVP as DomesticMVP

    App->>Live: GET /api/v1/catalog (含升学定位/课程取舍/科研入门/实践安排4预设)
    App->>Live: POST /api/v1/access-sessions -> rt-live-* 令牌
    App->>Live: POST /api/v1/sessions (major/grade/courses/weeklyHours/goal)
    Live->>MVP: Turn 1 实调 run_roundtable_loop(deadline=+12s, max_rounds=1) 获取真实证据
    Live->>Butler: 初始化 5层学生画像 / TraceableMemory / InteractionStateGraph
    Live-->>App: 仅返回 Turn 1 快照 (status=running, version=1, 无预合成未来轮次)

    loop 逐轮推进 (GET /sessions/{id} 或 POST /sessions/{id}/resume)
        App->>Live: 请求推进下一话轮 (携带 expectedVersion 乐观锁)
        Live->>Butler: POMDP + ButlerActionScheduler 动态评分选择动作 (student_followup / mentor_supplement / switch_topic)
        alt 选中 student_followup
            Butler->>Butler: IntervieweeSimulator 结合画像(已修课程/可用时间)+上轮建议+未决问题生成追问 -> 5维 Fidelity 核验
            Butler->>Butler: 写入 TraceableMemory 并生成带 confidence 的 stateChanges
        else 选中 mentor_supplement / switch_topic / 终轮收敛
            Butler->>Butler: 调度最匹配导师生成带真实 evidenceIds 与适用条件建议 -> 更新 InteractionStateGraph
        end
        Live-->>App: 返回单调递增快照 (turns 仅追加不可变, version += 1)
    end

    App->>Live: GET /butler-trace (查看完整逐轮动作评分、忠实度报告、拓扑与记忆溯源)
    App->>Live: GET /result & /evidence/{eid} & /export (全量通过 validateInterview.ts 校验)
```

### 6.3 可追溯版本化记忆生命周期状态机（`traceable_memory.py`）

```mermaid
stateDiagram-v2
    [*] --> verified: write() 高可信来源 (official_fact / user_confirmed / mentor_statement)
    [*] --> candidate: write() 低置信/模型推断 (model_inference)

    verified --> verified: merge() 多源佐证强化置信度 (version += 1)
    candidate --> verified: merge() 置信度达标 (>=0.72) 或 resolve_conflict(accept_new)

    verified --> superseded: update() 同等/更强可信来源新值 (记录 supersedes 链与 valid_until)
    verified --> verified: 遇更弱来源冲突 -> 保持 verified 不覆盖, 新值入 candidate 并登记 open MemoryConflictRecord

    candidate --> forgotten: resolve_conflict(keep_existing) 或 forget() 衰减淘汰
    verified --> forgotten: 显式 forget(memory_id) 或超过 valid_until (非高重要核心身份受保护)
    superseded --> [*]
    forgotten --> [*]
```

---

## 7. 状态管理与数据持久化方案

### 7.1 后端 SQLite 关系型持久化（`src/collab_mas/storage.py`）

- 沿用单文件 WAL 模式 SQLite（默认 `artifacts/mvp/runtime.sqlite3`，`PRAGMA journal_mode=WAL`、`busy_timeout=5000`、`BEGIN IMMEDIATE` 写事务），`v1 → v4` 幂等迁移，新增 `list_user_sessions()` 支撑多会话结构化数据集批量制备。
- `SharedWorldModel`（JSON 持久化于 `mvp_sessions.world`）以**全字段向后兼容默认值**新增持久化了 10 项管家状态字段：`butler_host_id`、`domain_pack_id`、`traceable_memory`、`interaction_graph`、`action_decision_log`、`topology_history`、`drift_audit_log`、`security_events`、`fidelity_reports`、`host_eval_history`；同时 `StudentProfileState` 新增 `completed_courses`、`available_weekly_hours`、`available_time_pattern`（并同步随 `StudentTwin.merge()` 跨会话累积）。

```mermaid
erDiagram
    mvp_sessions {
        TEXT user_id PK
        TEXT session_id PK
        TEXT world "SharedWorldModel JSON (含 traceable_memory / interaction_graph / action_decision_log / topology / drift / security)"
        TEXT graph "SharedCausalGraph JSON"
        TEXT generation "活跃回合租约 ID"
        REAL generation_at "租约时间戳"
    }
    mvp_utterances {
        TEXT id PK "UTT_uuid"
        TEXT user_id
        TEXT session_id
        TEXT kind
        TEXT text
        TEXT timestamp
    }
    mvp_results {
        TEXT id PK "generation ID"
        TEXT user_id
        TEXT session_id
        TEXT result "TurnResult JSON (含 debug_meta.butler)"
        REAL created_at
    }
    mvp_twins {
        TEXT user_id PK
        TEXT twin "StudentTwin 跨会话档案 (含 completed_courses & available_weekly_hours)"
        REAL updated_at
    }
    mvp_idempotency {
        TEXT user_id PK
        TEXT key PK
        TEXT endpoint
        TEXT request_hash
        TEXT body
        REAL created_at
    }
    mvp_twins ||--o{ mvp_sessions : "user_id 跨会话聚合"
    mvp_sessions ||--o{ mvp_utterances : "user_id + session_id"
    mvp_sessions ||--o{ mvp_results : "user_id + session_id"
    mvp_twins ||--o{ mvp_idempotency : "user_id 作用域"
```

### 7.2 进程内易失状态与配置文件

- **`configs/butler/host_profiles.yaml`**：管家主持人画像配置源（默认 `academic_steward_host` 与 `generic_research_host`）。
- **`user_model_providers.json` / `custom_personas.json`**：沿用原子临时文件替换写入（`mkstemp` + `os.replace`）。
- **`roundtable_live_api.py` 内存表升级**：令牌池（上限 2,048）、会话池（上限 512）与幂等映射表（上限 1,024）均已由无界 `set/dict` 升级为 `OrderedDict` LRU/FIFO 有界淘汰，消除原有“满额一次性清空全部活跃令牌”与幂等表内存泄漏隐患。

---

## 8. 外部接口调用与纵深安全防护矩阵

| 防护层 | 落地位置 | 防护能力 |
| --- | --- | --- |
| **网络与网关护栏** | `ops.py`、`models/openai_compat.py`、`retrieval/web_search_bot.py` | 令牌桶限流（429）、单用户并发上限（429）、1 MiB 请求体流式截断（413）、全局超时（504）、SSRF 私有/元数据 IP 黑名单 + 逐跳重定向校验、熔断器与指数退避重试 |
| **多轨身份鉴权** | `api.py`、`butler_api.py`、`roundtable_live_api.py` | `X-MVP-Proxy-Token` 常量时间比对、HS256 JWT 验签、`X-Admin-Token` 管理员鉴权、移动端 `rt-live-*` 独立令牌（`butler_api.py` 全面复用 `User`/`OptionalUser`/`AdminUser` 依赖） |
| **管家五类智能体安全防线** | `butler/security_guard.py` + `mas_roundtable_v1_17.py` | ① 直接提示注入拦截；② 检索文档间接注入隔离（联动 `StruQ`）；③ 角色覆盖/学术不端诱导拦截；④ 记忆投毒/伪造官方事实写入阻断（`memory_write_allowed=False`）；⑤ 系统提示/密钥/跨用户隐私提取拦截；⑥ `RoleAccessController` 跨角色记忆读写 RBAC 隔离；⑦ 输出敏感凭据自动脱敏 |
| **长期一致性与防漂移护栏** | `butler/drift_detector.py`、`collaboration/consistency.py` | 5 层状态转移策略区分“证据驱动合理演进”与“无据漂移”，对未授权身份漂移与越界承诺执行自动回滚与话术修复 |

---

## 9. 剩余架构演进约束（诚实披露）

在本次 `v4.0.0` 完成全部 12 项理论研究点与立项 6 项缺口的后端架构落地后，以下部署与外围基础设施约束仍客观存在（详见 [FEATURES.md 第 4 节](FEATURES.md#4-已知限制与后续演进约束)）：

1. **单进程部署边界（`--workers 1`）**：SQLite 写事务、进程内限流/熔断/打断信号与移动端 Live 内存会话池暂不支持直接多进程水平扩容；横向扩容时需将上述状态外置至 PostgreSQL + Redis，并独立部署推理服务（如 vLLM）。
2. **模型 API 凭据与无 Key 联网降级**：`user_model_providers.json` 仍为明文 JSON；未配置 `TAVILY_API_KEY` 时的 360/搜狗正则抓取受外部页面改版影响。
3. **前端 UI 与历史目录清理**：本次遵循“只改后端架构”边界未改动 `zhiwu-muse-frontend/` 与 `zhiwu-roundtable/` 前端 UI（新增的 19 个 `/api/v1/butler/*` 端点与 `/butler-trace` 已就绪待前端按需挂载展示），`zhiwu-roundtable/backend/` 旧版快照与 `persona_lab/v1_8..v1_16` 历史导入链亦保持未删以防影响历史离线脚本。
