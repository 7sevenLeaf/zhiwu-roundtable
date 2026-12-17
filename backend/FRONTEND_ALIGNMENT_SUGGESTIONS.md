# 智晤圆桌 · 后端逐项落实清单 & 前端对接修改意见（给 `@7sevenLeaf`）

> **定位**：本次改动**仅修改最新版 v4.0.0 管家 Agent 后端（`backend/`）**，**未改动任何前端 `src/` 代码**，并经 4 轮本地验证（含上游 `zhiwu-roundtable@861a3f3` 真实 Zod v4 契约校验、`uvicorn` 实测重启恢复、391 项全量单测），确保现有前端零破坏直接运行。
>
> 下文包含两部分：
> 1. **会议录音 & 截图需求逐项落实情况（含落实困难与边界说明）**
> 2. **面向前端（`zhiwu-roundtable/src/`）的可落地修改意见与字段契约**

---

## 一、需求逐项落实与困难说明

| # | 来源 | 老师 / 团队需求 | 后端落实状态 | 后端实现接口 / 字段与困难说明 |
| --- | --- | --- | --- | --- |
| 1 | 截图 1 | **每轮记录存云服务器，而非仅存手机本地** | **已落实（代码与云端表结构就绪）** | 新增规范化逐轮落库表 `live_session_turns` + `live_sessions`（SQLite WAL 挂载云盘持久），提供 `GET /api/v1/sessions`、`GET /api/v1/sessions/{id}/turns`、`PATCH/DELETE /api/v1/sessions/{id}`、`DELETE /api/v1/sessions`，并预留 `COLLAB_MAS_CLOUD_SYNC_URL` 异步云端镜像同步。<br>**困难/前置说明**：真实公网云服务器（阿里云/腾讯云主机、HTTPS 域名证书、PostgreSQL 托管实例）需团队部署时在云主机运行 Docker 并挂载持久化卷；单机代码层面已做到重启零丢失、逐轮落盘。 |
| 2 | 截图 3 | **手机端语音转文字（ASR）功能** | **已落实（后端统一转发接口就绪）** | 新增 `GET /api/v1/speech/status`、`POST /api/v1/speech/transcribe`（同时支持 `multipart/form-data`、原始 `audio/*` 二进制、JSON `audioBase64`，零额外依赖，最大 15 MB），对接任意 OpenAI-Compatible `/audio/transcriptions`（Whisper / SiliconFlow SenseVoice / 阿里云 DashScope）。<br>**困难/前置说明**：真实云端转写依赖团队在服务器配置 `COLLAB_MAS_ASR_API_KEY`（或 `OPENAI_API_KEY`）并关闭离线模式；未配置或离线时返回明确 `503`（`ASR_NOT_CONFIGURED` / `ASR_OFFLINE_MODE`）及 `clientFallback: "web_speech_or_native"` 引导前端回退手机原生语音输入。 |
| 3 | 录音 `00:00–00:41` | **「我的」个人中心：记录管理、隐私/安全设置、轻量账户、商业化套餐预留** | **已落实** | 新增 `POST /api/v1/auth/register`（PBKDF2-HMAC-SHA256 哈希，自动无感迁移匿名访客已建云端记录）、`POST /api/v1/auth/login`、`GET/PATCH /api/v1/me`（支持匿名访客与登录账号，返回 `privacySettings`、`securitySettings`、`planTier`、`quota`、`cloudRecordCount`）。<br>**困难/前置说明**：真实第三方支付/充值计费（微信/支付宝商户号、对公资质）不在当前科研原型范围内，后端已预留 `planTier` 与 `quota` 数据模型供后续接入。 |
| 4 | 录音 `00:43–01:24` | **3D 圆桌人物交互细线（谁回复谁）与动作驱动** | **已落实（后端语义字段）** | 每条 `Turn` 新增向后兼容字段 `replyToRoleId`、`replyToTurnId`、`interactionEdge: { fromRoleId, toRoleId, relation }`、`suggestedGesture`。<br>**困难/前置说明**：3D 镜头飞入轨迹、角色白模骨骼动作、连线光效渲染属于前端 Three.js 侧工作，后端已把关系边与动作语义下发到位。 |
| 5 | 录音 `01:25–03:05` | **情绪变化展示：前端极简左右极性条（积极/消极），后端保留四维情绪驱动** | **已落实** | 后端继续使用原有 `FourDimEmotionEngine`（`[喜, 怒, 哀, 惧]`）跨轮演化，并在每条 `Turn` 输出 `emotion: { polarity (-1..1), barPosition (0..1), level ("positive"|"neutral"|"negative"), label ("积极"|"平稳"|"消极"), dominantDim, scores4d }`，在 `SessionSnapshot` 输出 `emotionSummary: { current, trajectory }`，前端无需绘制复杂 VA 四象限图。 |
| 6 | 录音 `03:06–03:36` | **结果页（分析报告）调用后端高亮有效信息** | **已落实** | `Turn`、`SessionResult` 与每条 `Recommendation` 均新增 `headline`、`highlights: string[]`、`highlightSpans: [{ text, start, end, kind }]`（`action`/`condition`/`metric`/`warning`）及 `reportSummary`。 |
| 7 | 录音 `03:37–05:18` | **RAG 可控知识库为主 + 权威官网为辅，结果页拿出规章/政策类文档证据可点击直达** | **已落实** | Live 初始化优先检索本地可控 `VerifiedVectorStore`（官方升学知识库）并标记 `sourceCategory: "rag_kb" | "policy_doc" | "official_web"`、`authorityLevel`、`isPolicyDoc`；`SessionResult` 新增 `documentEvidence` 文档证据聚合数组，全部与 `evidenceIndex` 严格闭合可点开查看。<br>**困难/前置说明**：若要覆盖特定高校/特定院系（如东北大学具体比赛分级文件或本院细则），需团队持续往知识库补充对应官方文档原文与官方 HTTPS 链接。 |
| 8 | 录音 `05:44–07:22` | **自动讨论中途“先暂停，再人工介入插话，最后继续”防跑偏与上下文错位** | **已落实** | 新增 `POST /api/v1/sessions/{id}/pause`（原子冻结 `paused=true, version += 1`，暂停期间 `GET /sessions/{id}` 严格只读绝不推进下一轮）；`POST /api/v1/sessions/{id}/followup` 支持暂停/运行/完成后接入，校验 `expectedVersion` 防错位并同步更新管家追踪记忆与画像后自动解除暂停回应；`POST /api/v1/sessions/{id}/resume` 支持解除暂停继续推进。 |
| 9 | 录音 `07:25–08:37` | **三创赛/商业模式包装讨论** | **产品规划项（非纯代码项）** | 后端已在 `/api/v1/me` 预留 `planTier`（`free`/`pro`）与 `quota` 权益结构，其余商业计划书与赛题包装需团队结合实际场景设计。 |

---

## 二、前端（`zhiwu-roundtable/src/`）对接修改意见

以下修改均为**渐进增强**（当前前端不做任何修改也能 100% 跑通新版后端），建议 `@7sevenLeaf` 按优先级逐项接入：

### P0 · 讨论中「暂停 -> 人工介入插话 -> 继续」闭环（对应老师强要求）
- **涉及文件**：`src/domain/interview.ts`、`src/services/live.ts`、`src/features/interview/useLiveInterview.ts`、`src/features/interview/InterviewPage.vue`
- **建议改动**：
  1. 在 `sessionSchema` 中新增可选字段：`paused: z.boolean().optional()`、`pausedAt: z.string().nullable().optional()`、`title: z.string().optional()`、`storageMode: z.string().optional()`。
  2. 在 `live.ts` 新增：
     - `pauseLive(id: string, expectedVersion?: number)` -> `POST /api/v1/sessions/{id}/pause`
     - `followupLive(id: string, body: { message: string; expectedVersion?: number; nextRoleId?: string })` -> `POST /api/v1/sessions/{id}/followup`
  3. 在 `useLiveInterview.ts` 中：当 `snapshot.value?.paused === true` 时**停止自动轮询定时器**（省流量、避免闪烁）；点击「继续」时调用 `resumeLive(id, snapshot.version)` 并恢复轮询。
  4. 在 `InterviewPage.vue` 中：**放开 `mode === 'live'` 的底部 `LiquidComposer` 输入框**（目前仅 `mode === 'local'` 可用），并在输入框旁新增 **「暂停 / 我来补充」** 按钮：
     - 点击「暂停」或聚焦输入框时先调 `pauseLive`，展示“已暂停讨论，可补充你的真实情况或指定老师回应”；
     - 用户发送后调 `followupLive`（可选附带当前选中的教师 `nextRoleId`），返回新快照后自动恢复圆桌推进。

### P0 · 手机端语音转文字（麦克风输入按钮）
- **涉及文件**：`src/components/LiquidComposer.vue`、`src/features/setup/SetupPage.vue`、`src/services/live.ts`
- **建议改动**：
  1. 在 `LiquidComposer.vue` 与 `SetupPage.vue` 诉求输入框右侧新增麦克风图标按钮（按住说话 / 点击录停）。
  2. 启动时调 `GET /api/v1/speech/status` 判断服务端 ASR 是否就绪：
     - 若 `configured === true`：用 Capacitor 录音插件或 `MediaRecorder` 录成 `.m4a`/`.webm`，上传至 `POST /api/v1/speech/transcribe`（支持 `FormData`、原始 `audio/*` 或 JSON `audioBase64`），拿到 `{ text }` 直接回填输入框；
     - 若 `configured === false`（或返回 `503`）：自动降级调用手机系统原生语音识别（Capacitor SpeechRecognition / Web Speech API）或提示用户使用系统输入法语音键。

### P0 · 云端每轮记录列表与「我的」管理页
- **涉及文件**：`src/services/projects.ts`、`src/features/projects/ProjectsPage.vue`、`src/services/live.ts`、`src/router.ts`（可选新增 `/me` 页或抽屉）
- **建议改动**：
  1. **云端记录同步**：当 `liveAvailable` 时，`ProjectsPage.vue` 优先拉取 `GET /api/v1/sessions` 合并展示云端记录（标记 `云端已存 · N/M 轮`），重命名调 `PATCH /api/v1/sessions/{id}`，删除调 `DELETE /api/v1/sessions/{id}`，避免卸载 App 或换设备丢记录。
  2. **新增轻量「我的」入口**（底部导航或顶部图标）：
     - 调用 `GET /api/v1/me` 展示访客/账号信息、当前云端记录数、套餐与额度（`planTier` / `quota`）；
     - 提供「登录 / 注册升级账号」（调 `POST /api/v1/auth/register` 时务必带上当前 `Authorization: Bearer <guestToken>`，后端会自动把访客历史云端记录无缝迁移到新账号！）；
     - 提供「隐私与安全设置」开关（`PATCH /api/v1/me`）与「一键清空云端记录」（`DELETE /api/v1/sessions`）。

### P1 · 结果页（分析报告）：后端高亮 Span + 规章制度文档证据专区
- **涉及文件**：`src/domain/interview.ts`、`src/components/HighlightText.vue`、`src/features/result/ResultPage.vue`
- **建议改动**：
  1. **接入后端高亮**：`Turn` 与 `Recommendation` 现已返回 `highlightSpans: [{ text, start, end, kind }]` 和 `headline`/`highlights`。让 `HighlightText.vue` 优先接收可选 `:spans="item.highlightSpans"` 按精确区间渲染浅蓝高亮（无 spans 时回退原本地正则规则）。
  2. **新增「参考规章与政策证据」区块**：在 `ResultPage.vue` 渲染 `result.documentEvidence`（含 `title`、`sourceCategory` 标签如「官方知识库 / 规章政策 / 官方网页」、`locator`、`excerpt` 及外链 `sourceUrl`），点击卡片直接复用 `EvidenceDialog` 弹出原文或跳转官方链接，回应老师“结果页要把规章制度证据摆出来可点击查看”的重点要求。

### P1 · 3D 圆桌：极简情绪左右进度条 & 人物连线语义驱动
- **涉及文件**：`src/features/interview/InterviewPage.vue`、`src/components/RoundtableScene.vue`、`src/components/PersistentRoundtable.vue`
- **建议改动**：
  1. **极简情绪条（不要做复杂 VA 四象限图）**：读取 `snapshot.emotionSummary.current`（或当前轮 `turn.emotion`），在学生角色卡片/头像下方放置一根简洁的左右极性进度条：
     - 进度位置直接绑定 `barPosition * 100 + '%'`（左偏消极、中为平稳、右偏积极），配小标签 `label`（`积极` / `平稳` / `消极`）。
  2. **人物间交互细线与动作**：读取每条 `turn.replyToRoleId`（替代硬编码的 `previousTurn?.roleId`）驱动 3D 人物间细线 `linkFromRoleId -> roleId`，读取 `turn.interactionEdge?.relation` 区分连线颜色（回应/支持/追问澄清/总结），读取 `turn.suggestedGesture` 直接驱动 3D 角色动作状态。

### P2 · 会前智能推荐与画像匹配接口打通
- **涉及文件**：`src/features/setup/SetupPage.vue`、`src/services/personas.ts`
- **建议改动**：当 `liveAvailable` 为真时，可将本地规则平滑切换为后端接口（失败自动回退本地）：
  - 刷新相似学生画像：`POST /api/v1/personas/match`（已兼容 `grade: number`、`weeklyHours`、`text`、`courses`、`topK`）
  - 按画像推荐导师：`POST /api/v1/recommendations/teachers`
  - 自动生成开场问题：`POST /api/v1/recommendations/questions`
