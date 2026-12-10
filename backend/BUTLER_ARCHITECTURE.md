# 管家（主持人）多智能体访谈后端架构文档（BUTLER ARCHITECTURE）

> **文档定位**：本文档定义**彻底剥离历史旧后端包袱**后的纯净版 **管家（主持人）多智能体后端架构（`butler-mas`）**。
>
> 架构以**「主持人 = 管家 Agent（`ButlerHostAgent`）」**为唯一核心中枢，彻底摒弃旧版双引擎分裂（`DomesticMVP.run` vs `run_roundtable_loop`）、多层版本链（`v1_8`–`v1_16`）、碎片化辅助 Bot（`RoundtableSupervisor` / `AdminSecretary` / `ContextMemoryBot` / `SharedMemoryBus` 职责重叠）、独立离线旧服务与静态预合成轮询机制，面向**通用访谈场景**提供领域解耦内核，并通过**可插拔领域包（`DomainPack`）**承载国内高校学业与升学全场景。

---

## 1. 架构设计原则与立项需求全覆盖矩阵

### 1.1 五大核心设计原则

1. **单一中枢（Host = Butler）**：取消分散的协调者与记录员拼装，所有感知、安全校验、记忆治理、POMDP 规划、动作与发言调度、通信拓扑优化、交互状态图同步、漂移修复与可核验总结均由 `ButlerHostAgent` 统一编排。
2. **内核与领域彻底解耦（Kernel + DomainPack）**：`butler/` 内核零业务硬编码、零循环依赖；垂直领域（学业升学、用户研究、咨询访谈等）通过 `DomainPack` 声明议题、槽位、适用条件模板、安全红线与预设场景热插拔接入。
3. **契约先行与全链路可追溯**：每次记忆写入、冲突裁决、话轮动作选择、通信边剪枝、角色忠实度核验与建议引用均产出强类型 Pydantic 审计记录，天然支撑可复现评测与结构化数据集交付。
4. **双传输协议同核驱动**：同一套 `ButlerHostAgent` 同时驱动 **SSE 实时流式圆桌**与 **HTTP 乐观锁逐轮推进（移动端/旁观仿真）**，杜绝静态模板预合成。
5. **存储与推理接口抽象**：通过 `SessionRepository`、`MemoryRepository`、`LLMGateway` 与 `EvidenceRetriever` 协议接口隔离底层设施，单机开发零外部依赖（SQLite WAL + 本地模型），生产横向扩容无缝切换 PostgreSQL + Redis + 独立推理集群（vLLM/云端 API）。

### 1.2 12 项计算机理论研究点 × 6 项立项验收方向映射表

| 研究主题 | 研究点 / 立项方向 | 架构归属子系统 | 核心算法与数据结构 |
| --- | --- | --- | --- |
| **一、被访者与管家（主持人）建模** | 1. 被访者画像分层表征与个体特征建模 | `butler.persona_model` | 五层 Schema（身份背景/知识经验/认知态度/表达行为/即时状态）+ 稳定层 SHA-256 指纹 + 动态层逐字段 `DynamicFieldProvenance` + 四子空间解耦编码 |
| | 2. 被访者可控生成与行为忠实度评价（立项①） | `butler.interviewee_engine` | 画像×上轮建议×未决问题条件可控生成 + 5 维忠实度审计（事实/观点/知识边界/表达/跨轮）+ `NaturalFluctuationBaseline` Z-score 自然波动判别 |
| | 3. 主持人（管家）画像与角色能力建模 | `butler.host_persona` | 9 维 `ButlerHostPersona` Schema（职责/领域边界/目标/提问风格/追问/倾听/话题/时间/总结）+ `HostCapabilityConstraintGuard` 反诱导门控 |
| | 4. 主持人（管家）访谈能力评价与策略生成 | `butler.host_evaluator` | 9 维主持能力评估器（相关性/开放性/中立性/信息价值/追问有效性/覆盖率/重复率/倾听响应/总结准确性）+ `HostActionType` 策略空间 + 内置基准 |
| **二、记忆、安全与长期一致性** | 5. 长短期记忆分层组织与动态检索 | `butler.traceable_memory` | 5 层记忆（短期会话/长期事实/历史事件/观点立场/任务记忆）+ 5 维联合检索（语义 × 时间衰减 × 重要性 × 任务相关 × 证据可信度） |
| | 6. 记忆写入/更新/遗忘与冲突消解（立项②） | `butler.traceable_memory` | `write/update/merge/forget` 全生命周期 + 证据强度分级 + 低置信冲突滞留 `candidate` 防覆盖 + `MemoryConflictRecord` 显式复核修正 |
| | 7. 角色一致性与长期行为漂移检测及修复 | `butler.drift_detector` | 5 层 `LayeredTransitionRule` 区分“证据驱动演化”与“无据漂移” + 闭环自修复（同时审计被访者忠实度与管家主持职责） |
| | 8. 数字人安全防护与角色边界保持 | `butler.security_guard` | 5 类攻击防线（直接/间接提示注入、角色覆盖、记忆投毒、隐私提取、跨角色 RBAC 记忆隔离）+ 输入可信度门控 + 输出脱敏校验 |
| **三、多智能体协同交互调度** | 9. 信息增益驱动的自适应提问与访谈规划 | `butler.pomdp_planner` | `InterviewBeliefState`（槽位香农熵/覆盖率/未决问题/冲突数/情绪压力/剩余预算）+ 2 步前瞻 POMDP 奖励拆解 |
| | 10. 多智能体动态发言调度与话轮控制（立项③） | `butler.action_scheduler` | 9 类话轮动作 + 发言者联合选择 + Gini 发言公平性 + 插话/结束条件 + 完整候选评分 `ActionDecisionRecord` |
| | 11. 多智能体通信拓扑优化与选择性共享 | `butler.comm_topology` | 有向带权通信图 + 4 拓扑动态切换（星型/稀疏链/分组/全连接）+ 冗余/越权边剪枝 + 按角色裁剪 `selective_share_views` |
| | 12. 多智能体交互状态建模与协同过程控制 | `butler.interaction_state_graph` | 7 类节点 × 8 类边共享状态图 + 增量入图 + 图级冲突检测 + 按拓扑/权限裁剪的同步视图 + 协同指标 |
| **四、核验、数据制备与场景** | 建议可核验性与定量对照实验（立项④） | `butler.verifiability_eval` | 原始资料可达性 + 依据支撑度 + 适用条件完整度三维审计 + Baseline vs Butler-RAG 可复现 A/B 实验 |
| | 结构化可交付数据集制备（立项⑤） | `butler.dataset_builder` | 角色轮次↔建议原证据↔调度评分↔记忆溯源↔人工核验对齐 + PII 自动脱敏 + 授权声明 + 定种子抽检 + 防泄露 `train/val/test` 划分 |
| | 全学业场景与真逐轮动态原型（立项⑥） | `domains.academic_planning` + `api.sessions` | 升学规划 + 课程取舍/科研入门/实践安排 + 已修课程/每周可用时间槽位 + SSE/轮询双协议同核逐轮动态执行 |

---

## 2. 纯净后端六层总体架构

抛除所有历史遗留服务与多版本包袱后，后端收敛为**清晰、对称、单向依赖的六层架构**：

```mermaid
flowchart TB
    subgraph L1["1. 接入与传输层 (API Gateway)"]
        G1["FastAPI App Factory + CORSMiddleware"]
        G2["RequestGuardMiddleware (RequestID / 限流 / 并发 / 限体 / 超时 / Prometheus)"]
        G3["统一鉴权 (HS256 JWT / Proxy Token / Admin Token / Session Token)"]
    end

    subgraph L2["2. 统一接口路由层 (REST + SSE)"]
        R1["访谈会话与逐轮执行 (/sessions, /sessions/{id}/turn, /stream, /step, /interrupt)"]
        R2["管家配置与领域包 (/butler/architecture, /butler/domains, /butler/host-profile)"]
        R3["画像与仿真 (/personas/*, /butler/interviewee/followup, /butler/fidelity/evaluate)"]
        R4["记忆与状态图治理 (/sessions/{id}/memory/*, /sessions/{id}/state-graph)"]
        R5["规划/安全/核验/数据集 (/butler/plan, /butler/host/*, /butler/security/*, /butler/verifiability/*, /butler/dataset/*)"]
    end

    subgraph L3["3. 管家（主持人）核心内核 (butler/)"]
        K0["ButlerHostAgent (唯一总控编排器)"]
        K1["画像与仿真域 (persona_model / interviewee_engine / host_persona / host_evaluator)"]
        K2["记忆与可信域 (traceable_memory / drift_detector / security_guard)"]
        K3["协同调度域 (pomdp_planner / action_scheduler / comm_topology / interaction_state_graph)"]
        K4["核验与数据域 (verifiability_eval / dataset_builder)"]
    end

    subgraph L4["4. 可插拔领域包层 (domains/)"]
        D1["DomainPackRegistry (领域契约注册表)"]
        D2["AcademicPlanningDomainPack (升学 + 课程取舍 + 科研入门 + 实践安排 + 先修/时长槽位)"]
        D3["GenericInterviewDomainPack (通用结构化访谈领域包)"]
    end

    subgraph L5["5. 认知支撑与证据检索层 (engines/)"]
        E1["HybridEvidenceEngine (向量检索 + 官网联网检索 + 5级防卫 StruQ/冲突/排除/精排/充分性拒答)"]
        E2["AffectiveEngine (四维情绪 + EPITOME 共情门控 + 个体化观点演化)"]
        E3["GenerationGuard (TALE 1x-4x 动态预算 + 角色边界隔离 + 引文核验 + 适用条件校验)"]
    end

    subgraph L6["6. 基础设施抽象层 (infra/)"]
        I1["SessionRepository & MemoryRepository (开发: SQLite WAL / 生产: PostgreSQL + Redis)"]
        I2["LLMGateway (统一模型路由: 本地 HF/vLLM + 云端 OpenAI-Compatible + 熔断/重试)"]
        I3["Secret & Config Store (YAML 配置 + 环境变量/KMS 凭据托管)"]
    end

    G1 --> G2 --> G3 --> R1 & R2 & R3 & R4 & R5
    R1 & R2 & R3 & R4 & R5 --> K0
    K0 --> K1 & K2 & K3 & K4
    K0 & K1 & K2 & K3 --> D1
    D1 --> D2 & D3
    K0 --> E1 & E2 & E3
    K0 & E1 --> I1 & I2 & I3
```

---

## 3. 目标目录结构与零循环依赖拓扑

### 3.1 纯净后端目录树

```text
butler_backend/
├── pyproject.toml                       # 包元数据、依赖与 ruff/pytest 配置
├── configs/
│   ├── butler/host_profiles.yaml        # 管家（主持人）九维画像配置（学业管家 / 通用访谈管家）
│   ├── domains/academic_planning.yaml   # 学业升学领域包与专家角色雷达配置
│   ├── models.yaml                      # LLMGateway 路由与预算配置
│   └── emotion_weights.json             # 四维情绪词权重模型资产
├── src/butler_mas/
│   ├── app.py                           # FastAPI 应用工厂与生命周期管理
│   ├── gateway/                         # 网关防护、鉴权、限流、熔断与 Prometheus 指标
│   ├── api/                             # 分域路由（sessions / butler / personas / memory / eval_dataset）
│   ├── butler/                          # 管家（主持人）核心内核（15 模块，零领域硬编码，零循环依赖）
│   │   ├── host_engine.py               # ButlerHostAgent 总控编排器
│   │   ├── persona_model.py             # 五层被访者画像与解耦编码
│   │   ├── interviewee_engine.py        # 模拟被访者可控追问 + 五维忠实度 + 自然波动基线
│   │   ├── host_persona.py              # 九维管家画像与反诱导能力门控
│   │   ├── host_evaluator.py            # 九维主持能力评估器与基准集
│   │   ├── traceable_memory.py          # 五层可追溯版本化记忆、冲突保留复核与选择性遗忘
│   │   ├── drift_detector.py            # 五层状态转移、漂移检测与闭环修复
│   │   ├── security_guard.py            # 五类安全防线、RBAC 跨角色隔离与安全基准
│   │   ├── pomdp_planner.py             # 香农熵信念状态 + EVPI + 2 步前瞻 POMDP 规划
│   │   ├── action_scheduler.py          # 九类动作 + Gini 公平性调度与决策记录
│   │   ├── comm_topology.py             # 四模式动态有向通信拓扑优化与选择性共享
│   │   ├── interaction_state_graph.py   # 7 节点 / 8 边共享交互状态图与协同指标
│   │   ├── verifiability_eval.py        # 建议可核验性三维审计与 A/B 对照实验
│   │   └── dataset_builder.py           # PII 去标识化、授权、抽检与防泄露数据集制备
│   ├── domains/                         # 可插拔领域包（DomainPack 协议 + 学业规划包 + 通用访谈包）
│   ├── engines/                         # 混合证据检索与5级防卫、四维情绪/共情/观点演化、TALE预算与引文核验
│   └── infra/                           # Repository 持久层抽象（SQLite/PG/Redis）+ 统一 LLMGateway + 凭据管理
└── tests/                               # 12 研究点 + 6 立项方向单元测试、契约测试与基准回归
```

### 3.2 严格单向包级依赖图（DAG，零循环依赖）

```mermaid
flowchart LR
    API["api/ + gateway/"] --> KERNEL["butler/ (管家内核)"]
    API --> DOMAINS["domains/ (领域包)"]
    API --> INFRA["infra/ (存储与模型网关)"]

    KERNEL --> DOMAINS
    KERNEL --> ENGINES["engines/ (RAG防卫 / 情绪 / 引文核验)"]
    KERNEL --> INFRA

    ENGINES --> INFRA
    ENGINES --> DOMAINS
```

> **架构清洁度保证**：所有依赖边严格构成有向无环图（DAG）；`butler/` 通过协议接口消费 `engines/` 与 `infra/`，可脱离数据库、网络与真实大模型权重进行 100% 确定性离线单测与消融实验。

---

## 4. 核心运行时数据流与协同控制时序

### 4.1 管家主导的单回合全生命周期（兼容真实用户与模拟被访者）

```mermaid
sequenceDiagram
    autonumber
    actor Client as 客户端 (Web / App / 评测器)
    participant API as Gateway & API
    participant Butler as ButlerHostAgent (主持人=管家)
    participant Mem as TraceableMemory + RBAC
    participant Sched as POMDP + ActionScheduler + Topology
    participant RAG as HybridEvidenceEngine (5级防卫)
    participant Actors as 被访者模拟器 / 专家智能体群
    participant Graph as InteractionStateGraph + Drift + Verifier

    Client->>API: POST /sessions/{id}/turn (或 /stream、/step)
    API->>Butler: 1. SecurityGuard.inspect_input() 拦截注入/投毒/越权/隐私探测
    alt 触发高危安全阻断
        Butler-->>Client: 安全拒答 + SecurityEvent 留痕 (memory_write_allowed=false)
    else 安全放行
        Butler->>Mem: 2. 抽取槽位(含已修课程/可用时间) -> write/update/merge (弱冲突滞留 candidate)
        Butler->>Sched: 3. 构建 InterviewBeliefState(香农熵/覆盖率/冲突/情绪/预算) -> POMDP 规划
        Sched->>Sched: 4. ActionScheduler 选出最优动作与发言者 + Gini 公平性 -> 落盘 ActionDecisionRecord
        Sched->>Sched: 5. CommunicationTopologyOptimizer 选定拓扑(star/chain/cluster/full)并生成 selective_share_views
        Butler-->>Client: 推送 butler_host_plan / comm_topology_update / butler_memory_sync

        alt 选中 student_followup (模拟学生追问)
            Butler->>Actors: 6a. IntervieweeSimulator 结合 5层画像 + 上轮建议 + 未决问题生成追问
            Actors->>Graph: 5维 BehavioralFidelityEvaluator + NaturalFluctuationBaseline 核验(不通过则闭环重写)
        else 选中 mentor_supplement / arbitrate_conflict / switch_topic / summarize_close
            Butler->>RAG: 6b. 混合检索(本地向量 + 官网抓取) + 5级防卫(StruQ/ConflictBank/排除过滤/精排/充分性拒答)
            Butler->>Actors: 按拓扑 selective_share_views 选择性注入同伴观点 + TALE 预算 + 角色边界生成
            Actors->>Graph: CiteFix 引文核验 + 适用条件核查 + 事实/观点/推断标注
        end

        Butler->>Graph: 7. 增量更新 InteractionStateGraph -> 图级冲突检测 -> 5层漂移检测与闭环修复
        Butler->>Graph: 8. 建议可核验三维审计 + 9维 HostCapabilityEvaluator 自评 + OutputPolicy 脱敏
        Butler->>API: 9. 事务提交 Session/Memory/Graph/DecisionLog 至 Repository
        API-->>Client: 返回结构化响应 / SSE 完整遥测流
    end
```

### 4.2 动态通信拓扑四模式自适应策略

```mermaid
flowchart LR
    STATE["当前交互状态 (冲突数 / 议题复杂度 / 专家数 / 预算压力)"] --> C1{"存在未解冲突且预算充足?"}
    C1 -- 是 --> FULL["fully_connected (全连接辩论拓扑: 交叉审校与冲突仲裁)"]
    C1 -- 否 --> C2{"预算压力 >= 0.65 或单专家?"}
    C2 -- 是 --> STAR["centralized_star (中心化星型: 管家汇总, 剪枝专家直连)"]
    C2 -- 否 --> C3{"复杂度 >= 0.68 且专家 >= 3?"}
    C3 -- 是 --> CLUSTER["grouped_cluster (专长分组拓扑: 隔离无关领域噪声)"]
    C3 -- 否 --> CHAIN["sparse_chain (稀疏链式拓扑: 前序精选接力去重)"]

    FULL & STAR & CLUSTER & CHAIN --> PRUNE["边权评分 + RBAC 权限过滤 -> 剪枝低增益/越权边 -> 生成 selective_share_views"]
```

### 4.3 可追溯版本化记忆生命周期状态机

```mermaid
stateDiagram-v2
    [*] --> verified: write() 高可信来源 (official_fact / user_confirmed / mentor_statement)
    [*] --> candidate: write() 低置信/模型推断 (model_inference)

    verified --> verified: merge() 多源强化置信度 (version += 1)
    candidate --> verified: merge() 达标 (>=0.72) 或 resolve_conflict(accept_new)

    verified --> superseded: update() 同等/更强可信来源新值 (写入 supersedes 链与 valid_until)
    verified --> verified: 弱来源冲突 -> 保持 verified 不覆盖, 新值置 candidate 并生成 open 冲突

    candidate --> forgotten: resolve_conflict(keep_existing) 或 forget() 衰减淘汰
    verified --> forgotten: 显式 forget() 或超过 valid_until (高重要度核心身份受保护)
    superseded --> [*]
    forgotten --> [*]
```

---

## 5. 统一数据模型与持久化设计

抛除旧版单一大 JSON 堆砌与内存会话孤岛，新架构将数据拆分为强关联、可独立索引的 8 张核心逻辑表（单机模式映射 SQLite WAL，集群模式无缝迁移 PostgreSQL + Redis）：

```mermaid
erDiagram
    sessions {
        TEXT session_id PK
        TEXT user_id
        TEXT domain_pack_id
        TEXT butler_host_id
        TEXT status "running | completed | interrupted"
        INT version "乐观锁版本号"
        JSON profile_5layer "五层被访者画像快照"
        TIMESTAMP updated_at
    }
    turns {
        TEXT turn_id PK
        TEXT session_id FK
        INT seq
        TEXT speaker_id
        TEXT speaker_role "host_butler | student | mentor"
        TEXT action_type
        TEXT topic
        TEXT content
        TEXT source_type "fact | opinion | inference"
        JSON fidelity_report
        TIMESTAMP created_at
    }
    action_decisions {
        TEXT decision_id PK
        TEXT session_id FK
        INT turn_seq
        TEXT chosen_action
        TEXT chosen_speaker_id
        TEXT topology_mode
        FLOAT belief_entropy
        FLOAT fairness_gini
        JSON candidates_scores "全候选动作评分明细"
        TEXT rationale
    }
    memory_records {
        TEXT memory_id PK
        TEXT session_id FK
        TEXT tier "5层记忆分类"
        TEXT owner_id
        TEXT subject_id
        TEXT slot_key
        JSON value
        TEXT source "证据来源等级"
        TEXT source_ref
        INT turn_index
        FLOAT confidence
        INT version
        TEXT status "verified|candidate|conflicted|superseded|forgotten"
        JSON supersedes
    }
    memory_conflicts {
        TEXT conflict_id PK
        TEXT session_id FK
        TEXT existing_memory_id FK
        TEXT incoming_memory_id FK
        TEXT status "open | resolved"
        TEXT resolution_policy
        TEXT winning_memory_id
        TEXT review_note
    }
    state_graphs {
        TEXT session_id PK
        INT version
        JSON nodes "7类节点"
        JSON edges "8类边"
        JSON coordination_metrics
    }
    evidence_items {
        TEXT evidence_id PK
        TEXT session_id FK
        TEXT source
        TEXT source_url
        TEXT locator
        TEXT excerpt
        INT policy_year
        JSON verifiability_audit
    }
    dataset_packages {
        TEXT package_id PK
        TEXT version
        JSON authorization_manifest
        JSON deidentification_report
        JSON spot_check_report
        JSON split_counts "train/val/test"
        TIMESTAMP built_at
    }

    sessions ||--o{ turns : "包含话轮"
    sessions ||--o{ action_decisions : "调度决策轨迹"
    sessions ||--o{ memory_records : "可追溯记忆"
    sessions ||--o{ memory_conflicts : "记忆冲突记录"
    sessions ||--|| state_graphs : "共享交互状态图"
    sessions ||--o{ evidence_items : "原始证据库"
```

---

## 6. 部署拓扑与演进扩展路径

| 形态 | 存储与状态 | 推理与检索 | 适用场景 |
| --- | --- | --- | --- |
| **单机离线/演示模式** | SQLite WAL + 进程内限流 | 本地 Qwen + 本地冻结向量 + 规则回退 | 实验室离线评测、答辩演示、零外部 API Key 复现 |
| **标准生产集群模式** | PostgreSQL（会话/记忆/状态图/数据集）+ Redis（限流/并发锁/SSE 打断 Pub-Sub/会话租约） | vLLM/TGI 本地集群 + OpenAI-Compatible 云端网关（带熔断与 KMS 凭据托管）+ 独立检索服务 | 多 Worker 水平扩容、高并发多终端接入 |
