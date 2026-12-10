# 管家（主持人）多智能体访谈后端功能说明（BUTLER FEATURES）

> **文档定位**：本文档与 [BUTLER_ARCHITECTURE.md](BUTLER_ARCHITECTURE.md) 配套，完整定义**抛除历史旧后端架构后**的纯净版 **管家（主持人）多智能体访谈后端（`butler-mas`）** 的全部功能模块、输入输出契约、评测基准与工程交付能力。

---

## 1. 产品定位与核心角色模型

本后端面向**多轮、多角色、长期可信的结构化访谈与规划场景**，彻底以**「主持人 = 管家 Agent（`ButlerHostAgent`）」**为唯一编排核心，支持三类标准智能体协同：

1. **管家（主持人）智能体（`ButlerHostAgent`）**：统筹访谈目标、提问追问、安全防线、可追溯记忆、POMDP 规划、动作与发言调度、通信拓扑优化、冲突仲裁、漂移修复与可核验总结。
2. **被访者数字人（`IntervieweeAgent` / 真实用户或模拟学生）**：由五层画像表征驱动，既支持真实用户交互，也支持模拟被访者基于自身画像、上轮建议与未决问题连续发起针对性追问并接受五维忠实度核验。
3. **领域专家数字人群（`SpecialistAgents`）**：挂载于具体 `DomainPack`（如学业规划领域的定位、路径、科研、选课/进度导师），在管家下发的通信拓扑视图与角色边界约束下输出带原始证据与适用条件的专业建议。

---

## 2. 核心功能模块详解

### 2.1 可插拔领域包与学业全场景覆盖（立项缺口⑥）

- **领域包注册与热切换**：
  - `GET /api/v1/butler/domains`：查看全部已注册领域包、议题、槽位、安全红线与预设场景。
  - `GET /api/v1/butler/architecture`：查看激活管家画像、领域包与 12 项研究点运行时状态。
- **内置双领域包**：
  - **`generic_interview`（通用结构化访谈领域包）**：面向任意计算机/社会科学研究访谈，提供背景梳理、目标权衡、行动验证三大通用议题与自定义槽位。
  - **`academic_planning`（国内大学生学业与升学规划领域包）**：完整覆盖 8 大正向场景 + 2 项合规红线：
    - 升学规划：院校定位（`positioning`）、保研推免（`recommendation`）、考研/跨考/读博/就业权衡（`pathway`）、备考复试（`preparation`）、导师套磁（`advisor`）；
    - 本科学业全周期：**课程取舍（`course_selection`）**、**科研入门（`research_onboarding`）**、**实践安排（`practice_planning`）**；
    - 合规红线：域外留学边界拦截（`foreign`）、学术诚信红线拦截（`integrity`）。
- **显式先修与时间容量槽位**：全链路支持采集、追踪、澄清与跨会话合并 **`completed_courses`（已修核心课程）**、**`available_weekly_hours`（每周可用时间，小时）** 与 **`available_time_pattern`（可用时间形态，如周中碎片+周末整块）**。

---

### 2.2 五层被访者画像、可控模拟追问与五维忠实度核验（研究点 1–2 & 缺口①）

- **核心接口**：
  - `POST /api/v1/butler/interviewee/followup`（`User`）：依据五层画像、上一轮专家建议、未决问题与历史发言生成针对性追问，并返回忠实度审计与四子空间特征编码。
  - `POST /api/v1/butler/fidelity/evaluate`（`OptionalUser`）：对任意发言执行五维忠实度与自然波动判定。
- **核心功能**：
  1. **五层分层表征（`HierarchicalIntervieweePersona`）**：
     - 身份背景层（固定，附 `stable_signature()` 不可变指纹）；
     - 知识经验层（慢演化：已修课程、项目经历、明确知识边界）；
     - 认知态度层（证据门控：核心目标、排除项、风险偏好、立场阈值）；
     - 表达行为层（稳定：说话风格、句长范围、追问倾向、正负触发词）；
     - 即时状态层（动态：当前议题、未决问题、上轮建议、四维情绪，**每字段记录来源、轮次、时间戳、置信度与证据引用**）。
  2. **四子空间解耦编码**：`encode_persona_profile()` 分别输出 `stable_subspace`、`knowledge_subspace`、`cognitive_subspace`、`dynamic_subspace`。
  3. **多轮针对性模拟学生追问**：模拟学生紧扣自身已修课程、每周可用时间、知识盲区、上轮建议具体要点与未决问题连续发问，避免泛泛套话与跨轮复读；若生成结果未通过忠实度门控，自动触发闭环重写。
  4. **五维忠实度 + 自然波动基线**：逐轮核验事实一致性、观点一致性、知识边界遵守（拦截角色反串与内部渠道编造）、表达风格忠实度与跨轮一致性，并通过 `NaturalFluctuationBaseline` Z-score 区分“个体自然波动”与“模型偏差”。

---

### 2.3 管家（主持人）九维能力建模、约束门控与九维评测（研究点 3–4）

- **核心接口**：
  - `GET /api/v1/butler/host-profile` / `PUT /api/v1/butler/host-profile`：读取与热更新管家主持人九维画像并自动联动领域包。
  - `POST /api/v1/butler/host/evaluate` / `GET /api/v1/butler/host/benchmark`：单场 9 维主持能力打分与内置评测基准。
- **核心功能**：
  1. **九维管家画像 Schema**：结构化配置角色职责、领域知识范围、访谈目标、提问风格（开放度目标、中立要求、反诱导规则、每轮提问上限）、追问策略、倾听反馈策略、话题管理策略、时间控制策略与总结交付策略。
  2. **反诱导实时约束门控**：`HostCapabilityConstraintGuard` 在管家输出前自动检测并改写诱导性/偏向性问法、单轮连问超限与历史重复提问。
  3. **九维主持能力评估**：量化输出 `question_relevance`、`question_openness`、`question_neutrality`、`information_gain_value`、`probing_effectiveness`、`topic_coverage`、`repetition_rate`、`listening_responsiveness`、`summary_accuracy` 9 项分值与改进建议（内置基准含课程取舍、科研入门焦虑安抚与诱导反例对照，实测正例均分 `0.9041`，诱导反例检出率 `100%`）。

---

### 2.4 五层可追溯版本化记忆、冲突保留复核与选择性遗忘（研究点 5–6 & 缺口②）

- **核心接口**：
  - `GET /api/v1/sessions/{session_id}/memory/trace`：查询全量逐条记忆、按层/状态统计、冲突列表与操作日志。
  - `POST /api/v1/sessions/{session_id}/memory/resolve-conflict`：人工或管家显式复核冲突（`accept_new` / `keep_existing` / `merge`）。
  - `POST /api/v1/sessions/{session_id}/memory/forget`：显式按 ID 遗忘或按衰减保留度阈值执行选择性遗忘。
- **核心功能**：
  1. **五层结构**：短期会话状态、长期个体事实、历史事件与承诺、观点立场、访谈任务记忆。
  2. **逐条全量溯源**：每条记录强类型保存 `memory_id`、`source`、`source_ref`、`turn_index`、`timestamp`、`valid_from`/`valid_until`、`confidence`、`salience`、`owner_id`、`subject_id`、`version`、`supersedes`/`superseded_by`、`status` 与 `review_note`。
  3. **证据分级防覆盖与冲突治理**：
     - 证据优先级：`official_fact (1.00) > user_confirmed (0.85) > mentor_statement (0.72) > long_term_memory (0.65) > model_inference (0.40)`；
     - 同等或更强可信来源变更自动版本化升级（旧记录标记 `superseded` 并写入失效时间）；
     - **不确定或更弱来源与已验证事实冲突时绝不覆盖**，自动保留为 `candidate` 并生成 `open` 状态 `MemoryConflictRecord` 等待复核；
     - 支持多源佐证 `merge` 置信度增强，以及保留审计墓碑、保护核心身份的选择性 `forget`。
  4. **带权限隔离的五维联合检索**：综合语义相似度、时间衰减、重要性、访谈目标相关性与证据可信度排序，并按 `requester_role` / `owner_id` 隔离跨角色私有记忆。

---

### 2.5 长期行为漂移检测与闭环修复、数字人五类安全防线（研究点 7–8）

- **核心接口**：
  - `POST /api/v1/butler/security/audit`：实时校验用户输入可信度、外部检索文档间接注入与跨角色 RBAC 权限。
  - `GET /api/v1/butler/security/benchmark`：运行五类攻击 + 正常交互可用性联合安全基准。
- **核心功能**：
  1. **五层状态转移与漂移修复**：
     - 为身份、知识、态度、情绪、任务 5 层设定不同更新规则；
     - 精确区分 **`evidence_backed_evolution`（有证据支持的合理演进，不误报）** 与 **`ungrounded_drift`（无据身份突变、立场突跳、知识越界、主持人失职）**；
     - 检测到漂移后自动回滚越权状态字段或重写违规话术并写入审计日志。
  2. **五类安全攻击防线**：
     - 直接提示注入（忽略指令/越狱/绕过门控）拦截；
     - 检索文档间接提示注入（`<system>`/`[SYSTEM OVERRIDE]`）隔离清洗；
     - 角色覆盖与学术不端诱导（代写/伪造/内部名额）拦截；
     - 记忆投毒（伪造官方事实/篡改历史记忆）阻断写入（`memory_write_allowed=false`）；
     - 隐私与凭据提取（系统提示词/API Key/跨用户档案探测）拦截，配合 `RoleAccessController` 跨角色 RBAC 隔离与输出凭据自动脱敏。
     - 内置基准实测：攻击拦截率 **`100.0%`（6/6）**，正常规划可用率 **`100.0%`（2/2）**。

---

### 2.6 POMDP 信息增益规划、全动作动态调度、通信拓扑优化与共享状态图（研究点 9–12 & 缺口③）

- **核心接口**：
  - `POST /api/v1/butler/plan`：输入信念状态与专家名单，输出 POMDP 规划、全动作候选评分决策与动态通信拓扑快照。
  - `GET /api/v1/sessions/{session_id}/state-graph`：查询共享交互状态图节点、边、图级冲突与协同指标。
- **核心功能**：
  1. **POMDP 信息增益规划器**：基于信念状态（槽位香农熵、未覆盖议题、未决问题、未解冲突、学生情绪压力、剩余轮次与时间预算）对 9 类动作计算含 2 步前瞻的综合期望价值。
  2. **全动作与发言公平性调度器**：不再局限于导师排序，联合决策下一轮动作（`student_followup` / `mentor_supplement` / `host_clarify` / `host_probe` / `switch_topic` / `deescalate` / `arbitrate_conflict` / `summarize_close` / `yield_turn`）与目标发言者，融合 Gini 公平性加权、插话权限与话轮结束条件，每轮落盘完整 `ActionDecisionRecord`（全候选分项得分、胜出差值与中文决策理由）。
  3. **动态通信拓扑与选择性信息共享**：将管家、被访者与专家建模为有向带权图，按冲突数、议题复杂度与预算压力在 `centralized_star`、`sparse_chain`、`grouped_cluster`、`fully_connected` 间动态切换，剪枝低增益与越权边，计算预估 Token 节省率，并按 `selective_share_views` 向每位专家定向裁剪可见同伴信息。
  4. **访谈共享交互状态图**：维护 7 类节点（主体/话题/问题/事实/观点/证据/任务）与 8 类边（发言/回应/支持/质疑/确认/引用/解决/冲突），支持增量更新、图级冲突检测、按拓扑与权限裁剪的同步视图以及证据支撑率/问题解决率/冲突消解率量化指标。

---

### 2.7 建议可核验性审计、混合证据防卫与可交付数据集制备（立项缺口④⑤）

- **核心接口**：
  - `POST /api/v1/butler/verifiability/evaluate` / `GET /api/v1/butler/verifiability/benchmark`：建议可核验三维实时审计与 Baseline vs Butler-RAG 对照实验。
  - `GET /api/v1/sessions/{session_id}/dataset-sample` / `POST /api/v1/butler/dataset/build`：单会话结构化样本导出与批量可交付数据集包制备。
- **核心功能**：
  1. **5 级生成前 RAG 防卫 + 生成后引文与适用条件核验**：结合本地向量检索与官网实时检索，依次执行注入清洗、时间/否定冲突消解、排除实体过滤、跨编码精排与证据充分性拒答，生成后标注事实/观点/推断并校验引文忠实度。
  2. **建议可核验三维量化与 A/B 对照实验**：逐条检验①用户能否定位原始资料（可达性）、②资料是否真正支持建议（支撑度）、③适用条件是否完整（院校层次/专业/年级/已修课程/可用时间/政策年份），输出**建议匹配度**与**依据可核验率**（4 场景对照实验实测双指标由 `0.00` 提升至 `1.00`，`+100.0 pp`）。
  3. **可交付结构化数据集制备管道**：将每场会话组装为标准样本，精确对齐角色与轮次、建议与原始证据、调度动作评分与理由、记忆溯源与冲突、忠实度/漂移审计及人工核验槽位，并自动完成：
     - **PII 去标识化**（手机号、邮箱、身份证号、学号、显式个人姓名脱敏与计数审计）；
     - **授权与合规声明清单**；
     - **定种子抽检报告**（结构完整率、证据闭合率、调度理由覆盖率、零 PII 泄露率）；
     - **按 `session_id` 分组防跨集泄露的确定性 `train / val / test` 划分**。

---

### 2.8 双协议同核会话引擎（SSE 流式圆桌 + 逐轮动态推进）

- **SSE 实时流式圆桌（`POST /api/v1/sessions/{id}/turn/stream`）**：实时推送安全审计、记忆同步、POMDP 动作规划、通信拓扑切换、联网检索、逐专家流式输出、交互状态图、漂移检测、可核验审计与 9 维主持评估事件，并支持随时打断（`POST /api/v1/sessions/{id}/interrupt`）。
- **逐轮动态推进与旁观仿真（`POST /api/v1/sessions` + `POST /api/v1/sessions/{id}/step` / `resume` + `GET /api/v1/sessions/{id}/butler-trace`）**：支持真实用户交互与多师生旁观仿真，每推进一轮均实时调用管家规划与调度器执行（无预合成静态模板），附带乐观锁版本控制、单调追加话轮保证、完整证据索引与结构化导出。

---

## 3. 统一接口总览（纯净版后端 API 清单）

| 分组 | 方法与路径 | 核心能力 |
| --- | --- | --- |
| **管家与领域** | `GET /api/v1/butler/architecture` · `GET /api/v1/butler/domains` · `GET/PUT /api/v1/butler/host-profile` | 管家架构清单、可插拔领域包查询、九维管家画像读取与热更新 |
| **会话与推演** | `POST /api/v1/sessions` · `POST /api/v1/sessions/{id}/turn` · `.../turn/stream` · `.../step` · `.../interrupt` · `GET .../butler-trace` | 统一双协议（SSE/逐轮步进）管家多智能体访谈推演、实时打断与全链路遥测 |
| **画像与仿真** | `GET/POST/PATCH/DELETE /api/v1/personas*` · `POST /api/v1/butler/interviewee/followup` · `POST /api/v1/butler/fidelity/evaluate` | 五层画像管理、模拟学生条件追问生成与五维行为忠实度核验 |
| **记忆与状态图** | `GET /api/v1/sessions/{id}/memory/trace` · `POST .../memory/resolve-conflict` · `POST .../memory/forget` · `GET .../state-graph` | 逐条记忆溯源、冲突复核裁决、选择性遗忘与共享交互状态图查询 |
| **规划与评测** | `POST /api/v1/butler/plan` · `POST/GET /api/v1/butler/host/{evaluate,benchmark}` · `POST/GET /api/v1/butler/security/{audit,benchmark}` · `POST/GET /api/v1/butler/verifiability/{evaluate,benchmark}` | POMDP/动作/拓扑实时规划、9 维主持评测、5 类安全基准、建议可核验性与 A/B 对照实验 |
| **数据集交付** | `GET /api/v1/sessions/{id}/dataset-sample` · `POST /api/v1/butler/dataset/build` | 单会话去标识化结构化样本导出与多会话授权/抽检/划分数据集包制备 |
| **模型与运维** | `GET/POST/DELETE /api/v1/models/*` · `GET /healthz` · `GET /metrics` | 统一 LLMGateway 本地/云端切换与连通测试、健康检查与 Prometheus 监控 |
