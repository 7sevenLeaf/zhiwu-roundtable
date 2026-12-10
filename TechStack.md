# 智晤圆桌 · 移动端 App 技术设计

v0.3 移动端修订稿 · 2026-11-30 · 实现与验收以[产品需求](PRD.md)中的 FR-01 至 FR-08、AT-01 至 AT-06 为索引。本稿描述待实现的原型，接口路径、字段名和枚举作为联调基线。

## 1. 架构与接入边界

| 组件 | 首版选型 | 职责与运行边界 |
| --- | --- | --- |
| 手机 App | Vue 3、TypeScript、Vite、Vue Router、Capacitor | 将界面和回放资源打包至 Android／iOS App。配置、圆桌、逐轮详情和结果复用数据接口；通过移动平台适配层处理 HTTP、生命周期和文件分享。 |
| 应用 API | FastAPI、Pydantic、OpenAPI | 服务端校验、匿名访问凭据、创建幂等、场次归属、快照查询、资料权限、结果与附件。App 通过 HTTPS 访问 `/api/v1`。 |
| 生成工作进程 | 独立 Python 进程、模型适配器 | 多智能体协同：主智能体负责调度（发言者、动作、主题与理由），学生／教师子智能体按角色生成发言，监督智能体校验约束、归属与引用。领取任务后执行记忆检索、生成、校验和收尾。模型地址与凭据由服务端配置。 |
| 持久化 | SQLite、单机本地持久卷 | 保存场次、幂等记录、任务及租约、话轮与进度、结果、证据索引。API 和工作进程访问同一数据库。 |
| 内置回放包 | 版本化、经脱敏的静态 JSON | 随安装包交付固定配置、角色、按版本排序的完整快照、最终结果、可公开分发的证据及案例 ID 和版本。首次启动无需联网即可回放。 |

现有 `fidelity_check/run_pilot.py` 用本地 Ollama 生成 TRIPLE 研究者画像和回答，`fidelity_check/analyze_pilot.py` 分析实验缓存。可借鉴模型调用与评测方法；研究数据位于 `data/pilot/`，竞赛素材单独审核。当前 `backend/src/collab_mas/frontend_api.py` 已实现本节所述前端 API 契约，并将真实圆桌引擎、Supervisor、逐轮持久化和结果导出接入 Vue；后端原有研究与其他产品接口保持独立可用。

Capacitor 复用 Vue 界面，首版先产出签名的 Android APK 并完成真机安装验证。iOS 使用同一前端代码与接口契约，通过 macOS 和 Xcode 构建签名版本并完成真机验证。用 Vite 构建 `dist` 后同步到对应平台工程，将界面、样式、图标和案例资源一并打包。最低系统版本和可用分发渠道在真机联调时确定。[Vue 集成](https://capacitorjs.com/solution/vue) · [Android 构建](https://capacitorjs.com/docs/android) · [iOS 构建](https://capacitorjs.com/docs/ios)

## 2. 页面、状态与同步

| 页面 | 数据来源与交互 |
| --- | --- |
| `/setup` | 提供实时配置、继续最近一次访谈、打开固定回放。编辑实时预设时读取服务端目录；固定回放直接读包内配置和案例版本，入口不依赖实时目录。 |
| `/interviews/:mode/:id` | 展示角色、仿真标识、进度和话轮。默认展示最新进度；选中第 n 轮时读取该轮的 `progressAfter`、决策和状态变化。保留阅读位置，提供回到最新发言的入口。 |
| `/interviews/:mode/:id/result` | 按教师及原话轮整理建议，呈现适用条件、待核实项和证据。支持从建议或证据面板回跳原话轮；完成后可导出并调用系统分享面板。 |

建议将三页分别放在 `src/features/setup`、`interview`、`result`（后两项同属 `src/features/`）。`src/domain` 定义共享 DTO 与校验，`src/services` 实现实时与回放数据访问，平台适配层封装网络、安全存储、生命周期和文件操作。这些路由用于 App 内部导航。实时 ID 指向服务端场次，回放 ID 指向案例包内固定场次；回放可从头重播，结束后进入结果和分享流程。

- 草稿、创建中为表单状态。场次使用 `queued → running → completed`；执行失败进入 `failed`。可恢复的失败经显式继续进入 `queued`，保留原阶段。阶段为 `turn`（生成）、`finalize`（整理）、`done`（完成）。创建从 `queued/turn` 开始；完成态为 `completed/done`。
- 实时轮询完整快照，初始建议间隔约 2 秒，上次请求完成后再安排下一次。首个有效快照可直接载入，之后只接收匹配当前模式、场次且版本更高的响应。同版本恢复连接提示但不重复渲染。按话轮 ID 去重、按序号排序；同序号不同 ID 或结构无效时保留最后有效快照，提示数据异常并重新读取。
- 网络状态独立于场次状态。用 Capacitor App 和 Network 监听前后台及连接变化。切页或进后台时停止定时器，并通过请求代次忽略旧读取响应。回前台或联网时合并重复唤醒信号，先查一次原场次，排队或运行时继续轮询，失败或完成态停止自动轮询。服务端任务独立推进；仅收到服务端失败状态才提供任务恢复。断网时保留内存中的已确认画面。[应用生命周期](https://capacitorjs.com/docs/apis/app) · [网络状态](https://capacitorjs.com/docs/apis/network)
- 使用 App 私有存储记录最近场次 ID，以及尚未确认的创建请求体和幂等键。发出创建前持久化，拿到场次后用场次 ID 替换待确认记录。冷启动联网时允许继续查询原 ID，或按原请求体和幂等键找回超时提交。当前访谈全文、证据和结果仅按需加载到内存，冷启动离线时提供内置回放。P0 只恢复最近一次实时访谈。
- 竖屏适配系统安全区、软键盘和大字号。圆桌在用户阅读旧轮时保留位置。Android 系统返回和页面返回均优先关闭详情，关闭后恢复焦点；选择“回到发言”则滚动并聚焦相应话轮。关键控件提供可读名称及文字反馈，分别用 TalkBack 和 VoiceOver 检查通过读屏走完整流程。

## 3. HTTP 契约

路径均相对于 `/api/v1`。实时数据访问层使用 CapacitorHttp 访问配置中的固定 HTTPS API 地址。受保护请求携带 `Authorization: Bearer <accessToken>`，禁用自动重定向。匿名凭据存入通过 Android Keystore／iOS Keychain 保护的本机存储，待确认请求体使用加密的 App 私有存储。排除凭据和待确认请求的云备份，服务端日志省略凭据。凭据丢失、过期或撤销时提示用户重新开始，已失去归属的场次无法找回。所有场次接口先校验归属。回放在本地提供等价的读取与导出。[Capacitor HTTP](https://capacitorjs.com/docs/apis/http)

| 方法与路径 | 请求、成功响应与关键约束 |
| --- | --- |
| `GET /catalog` | 200 返回实时预设、候选角色和各字段的必填性／范围。角色卡含类型、专长或基础、知识边界。离线案例目录在安装包内。 |
| `POST /access-sessions` | 201 创建匿名访问主体，返回 `accessToken`。首次实时创建前完成发行和本机持久化；同一安装继续使用该凭据，服务端保存其摘要并支持撤销。 |
| `POST /sessions` | 请求头 `Idempotency-Key`，正文含可选 `caseId`、`config`、`roleIds`。首次成功 202 返回快照，同主体同键同内容重试 200 返回原场当前快照；同键异内容 409。 |
| `GET /sessions/{id}` | 200 返回一次一致性读取的完整 SessionSnapshot，包括已确认话轮。失败场次也允许查询。 |
| `POST /sessions/{id}/resume` | 提交整数 `expectedVersion`。仅当前版本且可恢复的失败可进入队列，202 返回新快照；并发或重复恢复遇到冲突后重新读取，按当前状态继续。 |
| `GET /sessions/{id}/result` | 200 返回 SessionResult；未完成返回 409。前端回到进度页。 |
| `GET /sessions/{id}/evidence/{evidenceId}` | 200 返回当前查看渠道允许的详情。对本场已知且可公开标识的受限条目，只回允许的元数据；条目不存在或场次无权访问均为 404。 |
| `GET /sessions/{id}/export` | 仅已完成返回 200，`application/json; charset=utf-8`，以 Content-Disposition 提供服务端生成的附件名；未完成返回 409。 |

**创建与重试。** App 为一次提交保存请求体和幂等键，超时或暂时故障原样重发。用户改值或主动重跑才换键。数据库对“主体＋幂等键”建唯一约束，比较规范化后的请求内容。创建记录、场次快照与首个任务在一笔事务中提交。教师角色应为不同 ID，并按目录声明各自专长与知识边界；学生目标和时间从配置取值，冻结角色后对话、结果和导出均读该快照。

例如，从预设发起实时访谈时，随幂等键提交以下正文。caseId 记录预设来源，config 与 roleIds 记录本次实际提交值。

```json
{
  "caseId": "plan-01",
  "config": {"major": "软件工程", "grade": 2, "goal": "比较科研入门和工程实践", "weeklyHours": 8, "maxTurns": 4},
  "roleIds": ["stu", "res", "eng"]
}
```

**错误。** 错误体形如 `{"error":{"code":"VALIDATION_ERROR","message":"请检查输入","fieldErrors":{"weeklyHours":"超出范围"},"requestId":"req_demo"}}`。400 表示无效请求，401 表示凭据缺失或失效，422 返回字段级错误，404 表示不存在或不可访问，409 表示状态、版本或幂等冲突，429／503 提示稍后重试。模型超时和校验重试耗尽写入场次的 `failure`，由 `retryable` 控制继续按钮。

## 4. 数据对象与跨对象约束

字段使用 camelCase。ID 为字符串，在场次内稳定；时间为 ISO 8601。快照和导出携带 `schemaVersion`。`version` 是从 1 递增的场次状态版本，`caseVersion` 是固定案例内容版本，三者分别校验。

| 对象 | 字段与语义 |
| --- | --- |
| Config | 必填 `major`、`goal` 为非空文本，`grade`、`maxTurns` 为正整数，`weeklyHours` 为正数；具体范围由目录下发。可选 `courses: string[]`、`background: string`、`constraints: string[]`。 |
| SessionSnapshot | `schemaVersion, id, mode, status, version, stage, config, roles, progress, turns, endReason, failure`。mode 取 live／replay。未完成时 endReason 为空；失败时 failure 含 code、message、stage、retryable，其余状态为空。 |
| RoleSnapshot | `id, type, name, expertise, knowledgeBoundary`。type 为 student 或 teacher，expertise 对学生表示基础。学生提交了背景时用本次配置更新基础。 |
| Progress | `currentTopic` 为文本（首轮前可空），`coveredTopics, openQuestions` 为文本数组，`remainingTurns = config.maxTurns − 已确认轮数`。场次进度与末轮 progressAfter 一致；首轮前剩余预算为上限。 |
| Turn | `id, seq, roleId, topic, text, decision, progressAfter, stateChanges`。seq 自 1 连续递增。decision 含 action（open／ask／supplement／switch_topic）、简明 reason、evidenceIds。所选角色、主题和发生轮次取同一 Turn。 |
| StateChange | `roleId, field, before, after, basisTurnId, evidenceIds`。归属可与说话人不同；basisTurnId 指向支持变化的本轮或更早已确认发言，发生轮次取承载此记录的 Turn。无变化时数组为空；有可靠来源时可附置信度。 |
| SessionResult | `sessionId, recommendations, openQuestions, evidenceIndex`。openQuestions 取最终未决问题。每条建议含 `id, roleId, turnId, text, conditions, kind, evidenceIds, pendingChecks`，其中 conditions、pendingChecks 均为文本数组。教师角色、建议归属、原话轮说话人必须一致。 |
| Evidence | `id, status` 必有，label、locator、excerpt、sourceUrl 按权限返回。status 为当前渠道的 available／pending／restricted。查看接口与用于 App 展示的索引另带 exportStatus，表示导出渠道的状态。available 详情应给出名称、定位和可核验的原文或链接。pending 表示资料尚待核实，restricted 表示该渠道受限。 |

建议 kind 只取 `fact`、`role_opinion`、`model_inference`；同一句中不同性质的结论应拆为多条。零引用时 evidenceIds 为空，界面标记待核实；有多条时逐条列状态。标为事实的说法缺乏可核验材料时须列入 pendingChecks，待项目组核验后才能作为已核验事实发布。

引用校验覆盖决策、变化与建议：所有 roleId、turnId、basisTurnId 及 evidenceIds 必须在同场对应集合内解析。结果的 evidenceIndex 是去重的证据摘要列表；导出的 evidence 是同渠道的详情，ID 集合与摘要相等。逐轮生成期间可凭话轮里的 ID 读取证据详情，无需等待最终结果。

## 5. 实时生成、结束与恢复

1. **领取与读取。** 工作进程领取带期限和令牌的任务，续约后读取当前场次状态、阶段与版本。读取短期上下文（当前议题、近期发言、待澄清问题）及按角色保存的长期事实、观点、状态变化和来源。
2. **决策（主智能体）。** 按议题与角色专长筛候选动作，综合主题缺口、预期信息增益和重复惩罚选择角色与动作。为尚未发言的教师预留预算；预置案例还须留出一次学生追问及相应回应。为本轮保存人可读的理由，例如“学生尚未说明每周能否安排连续时间”。检索与评分权重留待算法联调。
3. **生成（角色子智能体）与校验（监督智能体）。** 在事务外调用模型，以学生、教师子智能体分别生成发言，只允许引用分配给本场的资料 ID。监督智能体比对学生约束、教师知识边界、已确认事实和发言归属，有冲突时依据原文修正并有限重试。无依据的状态变化暂不写入。
4. **确认。** 在同一事务验证有效租约令牌、所读场次版本与预期 seq；写入话轮、决策、变化、当轮进度，更新当前进度和版本。数据库对 (sessionId, seq) 及 (sessionId, turnId) 建唯一约束。已确认轮次不可重复写入。API 在同一读事务中返回快照。
5. **收尾。** 达预算进入 finalize，提前收敛仅在案例需要的主要议题已有回应、两位教师已覆盖各自方向、且无须继续追问时触发。留给用户线下核实的问题可保留。预算和提前收敛同时满足时记 turn_limit。工作进程整理真实发言中的建议，校验引用与归属后，原子保存结果、结束原因（turn_limit／topics_resolved）和 completed/done，递增版本。预算耗尽仍有缺口时在结果中列出。
6. **恢复。** 租约过期可重新领取；旧令牌的生成结果提交时丢弃。记录每阶段尝试次数，超限进入 failed，保存失败阶段和能否继续。恢复事务比较 expectedVersion，重新排队并递增版本；turn 从下一未确认序号执行，finalize 仅读取已确认话轮重做整理。失败尝试不占预算。

每次可见状态变化均递增版本，含排队、开始执行、确认、进入整理、失败与恢复。若在最后一轮提交时已达结束条件，应在同一事务切换到 finalize，以免重启后额外生成一轮。

## 6. 证据投影与导出

项目组发布前为每项资料核定可公开元数据、查看、导出和静态分发范围。服务端先校验场次归属，再按渠道从同一授权记录生成摘要与详情，导出时重新投影全部字段。只可在线看的资料在 App 显示“可查看／导出受限”，文件中保留允许公开的 ID 与 restricted，仅提供该渠道获授权的字段。无权公开名称时只返回通用描述。发言、建议、理由、配置和变化中的引文及个人识别信息一并处理。公开 HTTPS 来源链接交由系统浏览器打开，在线受控原文通过证据接口在 App 内显示。

回放包和所用原文、字体等资源随安装包发布，纳入的资料均须允许静态分发。回放按固定版本完整快照逐步播放，完成后按相同 DTO 和关系规则生成 JSON。实时模式读取 API 返回的已授权导出内容。两者共用文件写入与分享流程，并输出下列结构。source.synthetic 为 true，mode 与场次一致，回放须含 caseId 和 caseVersion。session 保存完成态的场次字段，roles 和 turns 单列，decision 嵌入话轮。

App 校验导出结构，用 Capacitor Filesystem 将 JSON 写入 App 缓存目录，调用 Share 插件分享实际文件。文件名使用安全的场次标识和 `.json` 后缀。保存位置及分享目标由用户在系统面板选择。取消后可重试，写入或分享失败显示对应提示。缓存文件保留到接收方有机会读取，过期后在下次启动清理。Android 分享 URI 限定至导出缓存目录。[文件系统](https://capacitorjs.com/docs/apis/filesystem) · [系统分享](https://capacitorjs.com/docs/apis/share)

### 完整导出示例

以下为虚构的四轮回放契约样例。两位教师、一条可定位的自拟引文和一条零引用建议用于检验关联与权限状态。样例中的引文仅说明该测试案例的任务条件。真实竞赛资料与版本由项目组发布前确认。

```json
{
  "schemaVersion": "1.0",
  "exportedAt": "2026-11-30T12:00:00Z",
  "source": {
    "synthetic": true,
    "mode": "replay",
    "caseId": "plan-01",
    "caseVersion": "example-1"
  },
  "session": {
    "id": "demo01",
    "mode": "replay",
    "status": "completed",
    "stage": "done",
    "version": 8,
    "config": {
      "major": "软件工程",
      "grade": 2,
      "goal": "比较科研入门和工程实践",
      "weeklyHours": 8,
      "maxTurns": 4
    },
    "progress": {
      "currentTopic": "工程实践",
      "coveredTopics": ["方向选择", "科研训练", "工程实践"],
      "openQuestions": ["需向课程负责人确认验收方式。"],
      "remainingTurns": 0
    },
    "endReason": "turn_limit",
    "failure": null
  },
  "roles": [
    {
      "id": "stu",
      "type": "student",
      "name": "模拟学生",
      "expertise": "已学程序设计",
      "knowledgeBoundary": "本人课程基础与时间安排"
    },
    {
      "id": "res",
      "type": "teacher",
      "name": "科研训练教师",
      "expertise": "科研入门",
      "knowledgeBoundary": "入门实验与复现训练"
    },
    {
      "id": "eng",
      "type": "teacher",
      "name": "工程实践教师",
      "expertise": "工程实践",
      "knowledgeBoundary": "小型软件项目与验收"
    }
  ],
  "turns": [
    {
      "id": "t1",
      "seq": 1,
      "roleId": "stu",
      "topic": "方向选择",
      "text": "我每周有八小时，但时间比较零散。我想比较科研入门和工程实践。",
      "decision": {
        "action": "open",
        "reason": "先由学生明确目标和时间约束。",
        "evidenceIds": []
      },
      "progressAfter": {
        "currentTopic": "方向选择",
        "coveredTopics": ["方向选择"],
        "openQuestions": ["科研入门需要多长的连续时间？"],
        "remainingTurns": 3
      },
      "stateChanges": []
    },
    {
      "id": "t2",
      "seq": 2,
      "roleId": "res",
      "topic": "科研训练",
      "text": "本案例的复现实验需要连续两小时。能留出这段时间时，可以先做一次复现。",
      "decision": {
        "action": "supplement",
        "reason": "学生未明确能否留出连续时间，科研教师先说明实验要求。",
        "evidenceIds": ["e1"]
      },
      "progressAfter": {
        "currentTopic": "科研训练",
        "coveredTopics": ["方向选择", "科研训练"],
        "openQuestions": [],
        "remainingTurns": 2
      },
      "stateChanges": []
    },
    {
      "id": "t3",
      "seq": 3,
      "roleId": "stu",
      "topic": "工程实践",
      "text": "如果每次只能安排一小时，工程实践能拆开做吗？",
      "decision": {
        "action": "ask",
        "reason": "科研方案有连续时段要求，需要继续比较另一方向。",
        "evidenceIds": []
      },
      "progressAfter": {
        "currentTopic": "工程实践",
        "coveredTopics": ["方向选择", "科研训练", "工程实践"],
        "openQuestions": ["工程实践能否拆成小时任务？"],
        "remainingTurns": 1
      },
      "stateChanges": [
        {
          "roleId": "stu",
          "field": "当前关注点",
          "before": "方向选择",
          "after": "任务能否分段",
          "basisTurnId": "t3",
          "evidenceIds": []
        }
      ]
    },
    {
      "id": "t4",
      "seq": 4,
      "roleId": "eng",
      "topic": "工程实践",
      "text": "如果每次只有一小时，可以先试做一个小功能。选题前再向课程负责人确认验收方式。",
      "decision": {
        "action": "supplement",
        "reason": "请工程教师回应学生刚提出的分段安排问题。",
        "evidenceIds": []
      },
      "progressAfter": {
        "currentTopic": "工程实践",
        "coveredTopics": ["方向选择", "科研训练", "工程实践"],
        "openQuestions": ["需向课程负责人确认验收方式。"],
        "remainingTurns": 0
      },
      "stateChanges": []
    }
  ],
  "result": {
    "sessionId": "demo01",
    "recommendations": [
      {
        "id": "a1",
        "roleId": "res",
        "turnId": "t2",
        "text": "先尝试一次复现实验。",
        "conditions": ["能留出连续两小时"],
        "kind": "role_opinion",
        "evidenceIds": ["e1"],
        "pendingChecks": []
      },
      {
        "id": "a2",
        "roleId": "eng",
        "turnId": "t4",
        "text": "先试做一个小功能。",
        "conditions": ["每次约一小时"],
        "kind": "role_opinion",
        "evidenceIds": [],
        "pendingChecks": ["需向课程负责人确认验收方式。"]
      }
    ],
    "openQuestions": ["需向课程负责人确认验收方式。"],
    "evidenceIndex": [
      {
        "id": "e1",
        "status": "available",
        "label": "自拟科研体验任务卡",
        "locator": "任务一，第 1 段"
      }
    ]
  },
  "evidence": [
    {
      "id": "e1",
      "status": "available",
      "label": "自拟科研体验任务卡",
      "locator": "任务一，第 1 段",
      "excerpt": "本案例的复现实验需要连续两小时。"
    }
  ]
}
```

## 7. 实施与验证

| 阶段 | 联调动作 | 验收依据 |
| --- | --- | --- |
| 目录、契约与固定案例 | 用目录约束验证字段及角色替换，验证快照与导出样例。真机以飞行模式首次启动，完成回放、查看内置证据、重播与离线导出。测试软键盘、返回、屏幕阅读器、焦点和大字号。 | AT-01、AT-02、AT-04、AT-06 |
| 实时服务与工作进程 | 部署真机可访问的 HTTPS API、SQLite 与工作进程，对同一学业规划案例运行实时流程。模拟并发创建、同键异请求、丢失创建响应后重启、延迟和重复响应、切后台与断线重连，核对版本与场次 ID。 | AT-01 至 AT-03 |
| 阶段故障 | 在模型调用后、提交前中断工作进程，验证旧租约返回的结果被丢弃。注入逐轮失败、收尾失败和不可恢复失败，核对场次 ID、已确认话轮和预算，收尾恢复前后话轮完全一致。 | AT-03 |
| 来源与导出 | 测试零引用、混合来源、受限元数据、可看不可导、跨主体访问及未完成导出。测试文件写入失败、取消分享及重试、由系统面板保存后可读取。解析两个模式的文件，核对角色、发言、引用与来源版本，并人工比对至少一条建议与原文。 | AT-04、AT-05 |
| 安装包交付 | 提供签名 Android APK、安装与服务部署说明、经核验的回放及样本、真机记录。具备 macOS、Xcode、签名与真机条件后产出 iOS 候选包，复用全部验收用例。 | AT-01 至 AT-06 |

日志记录 requestId、场次 ID、轮次、阶段、耗时和错误码，默认省略原始文本和凭据。模型超时、重试次数、角色候选清单、数值范围、收敛判据细节、最低系统版本、真机矩阵、授权资料及分发渠道在联调时冻结。目录的最小可用话轮预算须容纳案例约定的师生参与及追问。上例使用四轮和每周八小时。

设计依据为两份 v0.1 软件文档、《智晤圆桌大学生创新训练项目申请书》第 3–8 页、FGI 画像流程第 6 节及现有忠实度实验脚本。修订差异及产品侧决定见 [PRD 第 6 节](PRD.md#6-交叉验证中修正的问题)。
