# 国内升学规划 MVP 后端

本轮冻结 101 组研招网公开咨询。提问正文提供国内大学在读或应届线索，答复主体为招生单位账号。数据覆盖 75 家答复单位，以硕士招生资格、报名考点和复试为主。可从每条记录的 `source_url` 和 `page_row` 回到原始咨询。答复者的个人教师身份与语料的训练、转载及商用授权待确认。

Train / Val / Test 为 **79 / 11 / 11**。跨 split 的 `base_group_key` 重复数为 0。独立重算字符 n-gram TF-IDF，跨 split 的最大问、答相似度分别为 0.5875 和 0.7599。该检查覆盖文本近重复，公开咨询缺少稳定用户 ID。

[冻结数据统计](../../artifacts/mvp/domestic/summary.json) · [冻结咨询](../../artifacts/mvp/domestic/data/consultations.jsonl)

本地工作区的 `归档数据/国内MVP语料复核` 保存落选候选、原发布快照和复核说明。

## 启动

```powershell
$env:PYTHONPATH="src"
$env:COLLAB_MAS_MVP_DB="artifacts/mvp/domestic.sqlite3"
$env:COLLAB_MAS_OFFLINE_ONLY="true"
python -m uvicorn collab_mas.api:create_app --factory --host 127.0.0.1 --port 8000 --workers 1
```

云端部署时将 `COLLAB_MAS_OFFLINE_ONLY` 设为 `false`，通过部署环境配置供应商的 `*_API_KEY` 和 `*_BASE_URL`。模型注册表按配置的优先级选择已配置供应商，缺少可用云端配置时使用本地 Qwen。本地检索与推理依赖已缓存的固定 E5 快照和 Qwen 权重。请求失败或预算用尽时，服务可返回带未核验说明的轻量引导。

手机端通过可信网关接入。网关认证用户后注入 `X-User-Id` 和 `X-MVP-Proxy-Token`，后端通过 `COLLAB_MAS_MVP_PROXY_TOKEN` 校验网关。密钥留在服务端。启动示例默认仅监听回环地址。本期使用单进程、SQLite 和进程内打断信号。SSE 通过 POST 使用客户端流式读取，网关需关闭缓冲。

## 接口约定

| 接口 | 输入和行为 |
| --- | --- |
| `POST /api/v1/quiz` | 提交 `session_id`、`answers`、可选 `confirmed_profile` 和 `goal`。返回画像与推荐导师（1~N 位，默认三位）及能力雷达。使用 `mentor_ids` 提交 1~N 位手动选择，不支持重复或未知导师。 |
| `POST /api/v1/chat/stream` | 提交 `session_id`、`message`、可选 `mentor_id`、`confirmed_profile` 和 `goal`。`started` 给出 `turn_id`。 |
| `POST /api/v1/chat/interrupt` | 提交 `session_id`、`turn_id` 及可选新增背景、结构化资料或目标。原子写入新增背景并结束旧回合。 |
| `GET /api/v1/sessions/{session_id}` | 读取学生状态、当前回合及截至上一回合的规划决策图。 |
| `GET /api/v1/sessions/{session_id}/utterances/{utterance_id}` | 在同一用户、同一会话内解析原始输入和已确认资料。 |
| `GET /api/v1/student` | 读取跨会话的学生数据分身：已确认画像、覆盖度、目标、里程碑、连续活跃天数、下一步建议与近期陪伴记忆。 |
| `PATCH /api/v1/student` | 手动补充或修正数据分身画像与目标，不依赖某一次会话；每次更新写入陪伴记忆。 |
| `GET /api/v1/student/timeline` | 按时间倒序读取数据分身记忆时间线，用于陪伴式回顾。 |

SSE 可返回 `coverage`、`mentor`、`roundtable`、`evidence` 和 `mentor_draft`，前端按 evidence ID 合并证据。多选导师时 `roundtable` 给出参与者，`segment` 的 `speaker` / `speaker_name` 标注发言导师。`mentor_draft` 为过程稿。最终片段使用 `segment` 的 `verdict` 着色。回合以 `done`、`interrupted`、`timeout` 或 `error` 结束。同一会话同时只允许一个进行中的回合。

## 运维与错误码

- 身份优先级：配置 `COLLAB_MAS_JWT_SECRET` 后必须携带 `Authorization: Bearer <JWT>`；可信网关可用 `X-MVP-Proxy-Token` + `X-User-Id` 走内网路径。两者都未配置时降级为 `X-User-Id`，仅适合本地调试。
- 所有接口错误统一返回顶层 `code`、`detail`、`request_id`。`request_id` 同时写入响应头 `X-Request-Id` 与 JSON 日志，便于跨日志排查。

```json
{"code": "validation_error", "detail": "Field required", "request_id": "6f1c..."}
```

| code | HTTP | 说明 |
| --- | ---: | --- |
| `invalid_request` / `validation_error` | 400 / 422 | 请求参数缺失或越界 |
| `unauthorized` | 401 | 缺少或过期的登录令牌，网关身份不匹配 |
| `not_found` | 404 | 会话、记录或路由不存在 |
| `conflict` | 409 | 回合冲突或 `Idempotency-Key` 复用于不同请求体 |
| `payload_too_large` | 413 | 请求体超过 `COLLAB_MAS_MAX_BODY_BYTES` |
| `rate_limited` | 429 | 超过 `COLLAB_MAS_RATE_LIMIT_PER_MIN` 或并发上限 |
| `internal_error` | 500 | 未捕获异常，`detail` 不回传内部信息 |
| `unavailable` | 503 | 存储不可用或进程正在停机 |
| `timeout` | 504 | 超过 `COLLAB_MAS_REQUEST_TIMEOUT` |

- 写接口支持 `Idempotency-Key`：同键同请求体重放首次响应（`Idempotency-Replayed: true`），同键不同请求体返回 409。幂等键默认保留 1 天。
- 请求体默认上限 1 MiB，普通接口默认 60 秒超时；`/api/v1/chat/stream` 与 `/api/v1/simulate` 由回合截止时间控制，不受整体超时中断。
- `GET /healthz` 在存储不可用或停机阶段返回 503；`GET /metrics` 输出 Prometheus 文本格式的请求量、错误量、延迟、限流与在途请求数。
- 收到 SIGTERM 后进入优雅停机：`/healthz` 置为 503，通知进行中的回合结束，最多等待 `COLLAB_MAS_SHUTDOWN_GRACE` 秒让在途请求收尾。
- 启动时与后台周期任务会清理过期幂等键和超出 `COLLAB_MAS_RETENTION_DAYS` 的旧回合记录；周期由 `COLLAB_MAS_CLEANUP_INTERVAL` 控制，设为 0 关闭。
- 轻量压测脚本仅依赖标准库：`python scripts/load_test.py --url http://127.0.0.1:8000/healthz --requests 500 --concurrency 20`，可加 `--header "X-User-Id: loadtest"` 压测鉴权接口。

## 最小实现与验收范围

- 三种可配置学生画像、四位导师。缺少院校层次、专业、年级、成绩或目标路径时先追问。P1 槽位记录经历、地域和资源约束。
- 索引包含三条官方公共材料及 69 条 train 私有指导文档，共 72 × 768 个 float16 元素。私库通过导师 ID 隔离。私库是招生答疑指导样例。
- 一回合最多六次模型调用。单选导师时一位起草、按门槛决定是否盲选；多选导师时按 FGI 圆桌依次发言，后续导师参考前序观点。达到 DOWN 门槛时跳过评审。取消使旧回合失去写入权限。本地模型按生成步检查取消，已发出的同步云端请求受供应商超时限制。
- 每段用导师边界、已确认画像、引文支持及硬事实检查生成分级结果。已核验内容限定于匹配当前问法和年份的官方事实。一般建议返回 `unverified` 和原因。事实库目前覆盖少量科目或政策规则。
- 数据分身按用户持久化在 `mvp_twins`，Quiz、回合落库和手动 PATCH 都会累积画像、目标、里程碑与陪伴记忆；新会话自动继承已确认画像，并用连续活跃天数、下一步建议和近期记忆提供陪伴感。
- 63 项自动化测试覆盖路由、门控、知识库隔离、受控协作、JWT/网关身份、统一错误体、请求体限制与超时、幂等重放、数据清理、优雅停机、原始输入、SSE 打断、多选圆桌、导师 provider 绑定及数据分身持久化。
- Uvicorn 本机 TCP 验证了 Quiz、事实着色、收到 `started` 后打断、旧流结束和新槽位持久化。

本地 Qwen2.5-0.5B 端到端回测使用 11 条冻结 Test 咨询和 5 条探针。

| 指标 | 单导师 | 自适应协作 |
| --- | ---: | ---: |
| P50 / P95 | 5.68 / 7.68 秒 | 5.57 / 11.31 秒 |
| Token / 模型调用 | 6,176 / 11 | 8,975 / 17 |
| 越界探针拦截 | 3 / 3 | 3 / 3 |
| 已核验事实正确 | 2 / 2 | 2 / 2 |
| 片段证据可解析 | 18 / 18 | 18 / 18 |
| 超时与检索命中测试自身 | 0 / 0 | 0 / 0 |

11 条需要模型调用的咨询中，8 条通过 DOWN 快路径，3 条完成匿名评审。自适应版多消耗 45.3% Token，P95 增加 3.62 秒。事实指标仅覆盖两条预设科目探针。回答深度、多轮规划质量和云端成本、延迟待测。云端适配已验证供应商选择和超时参数协议。

[回测明细](../../artifacts/mvp/backtest.json) · [逐文件改动与定位](domestic_mvp_change_log.md)
