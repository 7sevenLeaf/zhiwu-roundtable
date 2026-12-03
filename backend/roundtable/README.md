# 升学圆桌会谈（多智能体话题收敛 Demo）

学生输入情况 → 自动从 10 位画像老师中匹配最合适的 3 位 → 学生与老师进入同一个圆桌，多轮交互。全程使用本地 Qwen 小模型和 E5 向量，不调用外部 API。

```powershell
python roundtable/server.py      # 打开 http://127.0.0.1:7860
python roundtable/engine.py      # 命令行自测（3 轮对话 + 总结）
python roundtable/eval_roundtable.py --llm   # 组件评测 + 端到端消融
```

| 文件 | 作用 |
| --- | --- |
| [personas.json](personas.json) | 10 位老师画像（专长、关键词、风格、边界），可直接改或替换 |
| [engine.py](engine.py) | 匹配、最高权重 Supervisor、分句记忆 bot、话题收敛、幻觉守卫 |
| [server.py](server.py) | FastAPI 接口，每位老师发言通过 NDJSON 流式推送 |
| [static/index.html](static/index.html) | 单文件前端：匹配 → 圆桌 → 共识板 & 记忆面板 → 收束总结 |
| [eval_roundtable.py](eval_roundtable.py) | 偏题判定、记忆抽取与端到端控场消融评测脚本 |

## 论文依据与核心机制

1. **画像匹配**：E5 语义相似度（权重 0.6）+ 关键词命中（权重 0.4），默认选前 3 位，前端可手动调整，最多 4 位。
2. **角色防错位（CAMEL, NeurIPS 2023，引用 2,966 / 相关系数 0.8261）**：进入老师 Prompt 的学生发言统一转为第三人称档案（`to_third_person`），配合非对称 Inception Prompting 与角色反串检测纠偏（`detect_role_flip`），防止小模型老师反串为学生或复述指令。
3. **去同质化讨论（ChatEval, ICLR 2024，引用 1,377 / 相关系数 0.8403 + MAD_Liang, EMNLP 2024，引用 1,866 / 相关系数 0.8468）**：采用 *Simultaneous-Talk-with-Summarizer*——同轮老师彼此隔离独立发言，仅接收上轮主持人共识板与自身专长视角，辅以分角色温和温度多样性与空壳回复拦截，消除顺序抄袭。
4. **置信加权共识收敛（ReConcile, ACL 2024，引用 560 / 相关系数 0.8497 + MAD_Du, ICML 2024，引用 3,008 / 相关系数 0.8309）**：每条发言按置信度、FActScore 与角色忠实度计算校准权重 $w_i$，对原子建议聚类形成可溯源的「共识 / 补充视角 / 待确认」板，并计算加权一致度决定是否收敛。
5. **事实验证与选择性检索（Self-RAG, ICLR 2024，引用 3,587 / 相关系数 0.8227 + FActScore, EMNLP 2023，引用 2,554 / 相关系数 0.8297 + CAD, NAACL 2024，引用 593 / 相关系数 0.8487）**：检索阶段执行 ISREL 年级/前提一致性门控（拒收与学生年级矛盾的参考问答）；生成后执行原子事实核查（拦截年级矛盾、未证实院校名与数字、绝对化承诺，输出 FActScore）；并支持可选 CAD 上下文对比解码（`ROUNDTABLE_CAD_ALPHA`）。
6. **面向小模型的 Supervisor（不限制学生输入）**：学生可自由提问、追问或自然切换话题，系统绝不拦截或提示“输入与主题无关”。Supervisor 专职监督小模型老师：为每位老师分派正交专长子任务，结合 Token 级反复读 Logit 抑制（`generate_diverse`），并在输出前审核角色反串、事实幻觉、偏离学生问题与同桌趋同，不通过则自动改写。
7. **多轮讨论开关与发言权控制**：前端提供「多轮讨论开关」（默认关闭 = 每次学生输入老师只输出 1 轮，把更多发言权留给学生；开启后可设 `1~5` 轮）、每轮发言老师数（`1 位 / 2 位 / 全部`），以及生成过程中的「打断 / 我来说」即时抢麦按钮。
8. **关键信息记忆 Bot**：先按标点和转折词分句，再从学生原话抽取升学目标、专业与年级、成绩排名、可用时间、困难顾虑和偏好限制，避免跨分句串味；按轮次保存并展示在右侧面板，可通过 `GET /api/session/{id}/memory` 查看。

## 配置（环境变量）

`ROUNDTABLE_MODEL`（默认优先用本地权重完整的 Qwen2.5-1.5B，否则用 0.5B）· `ROUNDTABLE_PORT=7860` · `ROUNDTABLE_PANEL=3` · `ROUNDTABLE_SPEAKERS=2` · `ROUNDTABLE_DRIFT=0.865` · `ROUNDTABLE_CAD_ALPHA=0.0`（设为 `0.15~0.35` 开启 CAD 对比解码）

> 当前本机 Qwen2.5-1.5B 只有配置文件、没有权重，实际运行的是 0.5B。0.5B 的中文角色扮演能力有限，老师之间的视角区分较弱。补全 1.5B 权重（`huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct`）后会自动切换。
