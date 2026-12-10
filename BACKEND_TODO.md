# 智晤圆桌 · 后端待办清单（前端已预留对接位）

> 当前前端已通过本地规则与现有 `/api/v1` 契约跑通全部交互；以下能力待后端/模型侧补齐后可直接无感替换前端本地逻辑。

## P0 · 对话质量与核心引擎

1. **自适应轮次收敛与提前终止**
   - **现状**：`POST /api/v1/sessions` 目前严格按 `maxTurns`（2～8 轮）跑满才结束；`roundtable/engine.py` 内部已有 `CONVERGE_AGREE = 0.88` 一致度收敛判定，但尚未接入 `frontend_api.py`。
   - **目标**：支持前端传入「简短 / 标准 / 深入」软上限，当各老师观点收敛且学生核心疑问已覆盖时自动提前收敛结束，并在快照 `endReason` 返回 `converged` 及收敛说明。

2. **升级底层生成模型与可选深度思考（Thinking）**
   - **现状**：`frontend_api.py -> RoundtableEngine` 当前全角色共用本地 `Qwen2.5-1.5B/0.5B-Instruct`（`MAX_REPLY_TOKENS = 130`），无思维链推理；`configs/models.yaml` 中的云端模型槽位未接通。
   - **目标**：接通更强的中文推理/云端模型路由（如 DeepSeek / Qwen-Plus / 本地更大尺寸模型），并支持可选思考摘要字段（`thinkingSummary`），供前端在老师头顶融球加载态下方展示一句思考状态。

3. **修复 `multilingual-e5-base` 向量模型加载**
   - **现状**：当前启动日志提示本地 HuggingFace 缓存缺失，退化为字符二元组向量，影响偏题检测、去重与证据检索精度。
   - **目标**：补齐本地缓存或配置可靠的镜像拉取策略，恢复真实语义向量检索。

## P1 · 会前智能推荐与画像数据打通

4. **接入真实学生画像库与语义相似度匹配接口**
   - **现状**：前端使用内置 6 位学生画像 + 本地关键词打分（右上角展示匹配百分比）。
   - **目标**：将 `backend/deliverables/lepis_persona_v4_release/student_personas_8_v4.json` 与前端画像目录打通，新增 `POST /api/v1/personas/match` 接口，根据用户背景与专业/年级/时间返回真实语义相似度与排序。

5. **按学生画像推荐老师 & 自动生成推荐问题接口**
   - **现状**：前端通过 `src/services/personas.ts` 本地规则即时排序与出题。
   - **目标**：新增 `POST /api/v1/recommendations/teachers` 与 `POST /api/v1/recommendations/questions`，返回按画像匹配排序的老师列表、推荐理由及 3～4 个个性化开场问题。

## P2 · 结构化阅读增强与实时交互

6. **发言重点句与结果行动清单结构化输出**
   - **现状**：前端通过轻量规则自动高亮时间/数字与核心行动短语。
   - **目标**：在每条 `Turn` 和 `SessionResult` 中增加可选 `highlights: string[]` 与 `headline: string` 字段，由模型直接输出精准结论句与关键动作，前端直接渲染。

7. **会议中途实时追问与人工调度接口**
   - **现状**：本地模式已支持中途追问，但实时 `live` 模式尚无追问与指定下一位发言人的接口。
   - **目标**：新增 `POST /api/v1/sessions/{id}/followup` 与可选 `nextRoleId` 参数，支持用户在真实多智能体讨论中随时插话或指定某位老师回应。
