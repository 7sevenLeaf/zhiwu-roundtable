# 智晤圆桌 · 后端服务与 LEPIS V4 精品师生画像引擎 (`backend/`)

本目录独立承载「智晤圆桌」的后端 API、多智能体圆桌控场引擎、LEPIS V4 人物画像全链路（S1–S9）、10 篇论文实测审计套件及全覆盖人工审核包，与仓库根目录的 Vue/Capacitor 前端工程完全解耦。

## 目录结构

- `src/collab_mas/`：FastAPI 服务（`api.py`）、国内升学 MVP 引擎（`mvp.py`）、多智能体协同与调度（`collaboration/`）、分层记忆（`substrate/`）与 LEPIS V4 画像实验室（`persona_lab/`，完整复现 S1–S9、双向情绪、个体化观点 Trade-off、跨期成长、三交互模式与 10 篇论文评估）。
- `roundtable/`：独立圆桌控场引擎、Supervisor 偏题检测与分句 MemoryBot 回测脚本（`eval_roundtable.py`）。
- `configs/`：导师配置、学生原型、协同与模型注册配置。
- `deliverables/lepis_persona_v4_release/`：
  - `student_personas_8_v4.json` / `teacher_personas_5_v4.json`：按 2026-12-03 组会结论精简并逐人核查的 **5 位导师 + 8 位学生（共 13 份，0 冲突，100% 证据链可溯源）**；
  - `persona_cards_ui_v4.json`：前端直接可用的模式一角色卡片、模式二 Top-K 匹配示例与模式三 `3+3` 上限配置；
  - `per_persona_manual_audit_and_reproduction_report.md` & `chatgpt_review_arbitration_and_paper_audit_v4.md`：逐人核查、真实 E5 非重叠校准、模板 F 消融与 10 篇论文实测报告；
  - `human_audit_pack_v4/`：**已保留全部 136 条空白待标记录 + 20 条分层校准集**（含 Excel UTF-8-SIG 模板），供组内三人独立盲标后用 `scripts/score_human_annotations.py` 计算 `Krippendorff alpha`。
- `docs/`：[2026-12-03 组会画像纪要与优化指引](docs/persona_meeting_summary_and_optimization_guide_2026-12-03.md) 与 [后端接入与验收文档](docs/architecture/domestic_mvp_backend.md)。
- `tests/`：79 项离线自动化测试（覆盖核心 API、圆桌控场、LEPIS S1–S9、10 篇论文审计与人工计分脚本）。

## 快速启动与回测

```powershell
cd backend
python -m pip install -e ".[dev]"

# 1. 运行全量离线测试（79/79 通过）
$env:PYTHONPATH="src"
python -m pytest -q

# 2. 运行圆桌控场与记忆回测
python roundtable/eval_roundtable.py

# 3. 启动 FastAPI 后端服务
$env:COLLAB_MAS_OFFLINE_ONLY="true"
python -m uvicorn collab_mas.api:create_app --factory --host 127.0.0.1 --port 8000 --workers 1
```

## 人工审核计分（待三人盲标完成后执行）

```powershell
cd backend
python scripts/score_human_annotations.py --phase calibration `
  --inputs A01_cal.jsonl A02_cal.jsonl A03_cal.jsonl `
  --out-dir deliverables/lepis_persona_v4_release/human_audit_pack_v4/results_cal
```
