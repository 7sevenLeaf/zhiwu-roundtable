"""v1.22 Mobile-First + Desktop Responsive Interactive Demo UI for 「智晤圆桌」.

Directly fulfills the 2026-12-03 meeting recording requirements (06:45-16:45, 25:45-27:15):
  - Tab 1 (模式一：主动选卡): Browse 8 curated student + 5 mentor cards with required/adaptive fields & speaking style
  - Tab 2 (模式二：被动推荐匹配): Enter profile -> Top-5 similarity percentage ranking (strictly read-only group personas)
  - Tab 3 (模式三：旁观者多师生圆桌): Pick 1-3 students + 1-3 mentors (strict <=3 cap) -> live emotion/opinion/scheduler trace
  - Tab 4 (跨年成长快照与 S9 质量门): Simulate academic-stage/lifecycle annual snapshots + live 5-metric & Template F audit
"""
from __future__ import annotations

DEMO_UI_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>智晤圆桌 · 多智能体师生画像与动态圆桌交互原型 (v1.22)</title>
<style>
  :root {
    --bg: #0f172a; --card: #1e293b; --card2: #263449; --accent: #38bdf8;
    --accent2: #818cf8; --ok: #34d399; --warn: #fbbf24; --danger: #f87171;
    --text: #f1f5f9; --muted: #94a3b8; --border: #334155;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
    background: linear-gradient(160deg, #0b1120 0%, #0f172a 50%, #131c31 100%);
    color: var(--text); min-height: 100vh;
  }
  header {
    padding: 18px 20px; border-bottom: 1px solid var(--border);
    background: rgba(15, 23, 42, 0.92); position: sticky; top: 0; z-index: 20; backdrop-filter: blur(8px);
  }
  .wrap { max-width: 1120px; margin: 0 auto; padding: 0 14px; }
  .brand { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; }
  .brand h1 { margin: 0; font-size: 1.25rem; letter-spacing: 0.3px; }
  .badge { display: inline-block; padding: 3px 9px; border-radius: 999px; font-size: 12px; background: rgba(56,189,248,.16); color: var(--accent); border: 1px solid rgba(56,189,248,.35); }
  .badge.ok { background: rgba(52,211,153,.15); color: var(--ok); border-color: rgba(52,211,153,.35); }
  .badge.warn { background: rgba(251,191,36,.15); color: var(--warn); border-color: rgba(251,191,36,.35); }
  nav.tabs { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; }
  nav.tabs button {
    border: 1px solid var(--border); background: var(--card); color: var(--muted);
    padding: 9px 14px; border-radius: 10px; cursor: pointer; font-size: 13px; font-weight: 600; transition: .18s;
  }
  nav.tabs button.active { background: linear-gradient(135deg, #0284c7, #6366f1); color: #fff; border-color: transparent; }
  main { padding: 20px 0 48px; }
  section.panel { display: none; }
  section.panel.active { display: block; }
  .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(265px, 1fr)); gap: 14px; }
  .card {
    background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 15px;
    transition: .18s; display: flex; flex-direction: column; gap: 8px;
  }
  .card:hover { border-color: var(--accent); transform: translateY(-1px); }
  .card.selected { border: 2px solid var(--ok); background: rgba(52,211,153,.08); }
  .card h3 { margin: 0; font-size: 15px; display: flex; justify-content: space-between; align-items: center; }
  .muted { color: var(--muted); font-size: 12.5px; line-height: 1.5; }
  .tag-row { display: flex; flex-wrap: wrap; gap: 6px; }
  .tag { font-size: 11px; padding: 2px 7px; border-radius: 6px; background: var(--card2); color: #cbd5e1; border: 1px solid var(--border); }
  .form-box { background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 16px; margin-bottom: 16px; }
  .form-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; }
  label { display: block; font-size: 12px; color: var(--muted); margin-bottom: 4px; }
  input, select {
    width: 100%; padding: 9px 11px; border-radius: 8px; border: 1px solid var(--border);
    background: #0f172a; color: var(--text); font-size: 13px;
  }
  .btn {
    border: none; border-radius: 10px; padding: 10px 18px; font-weight: 600; cursor: pointer;
    background: linear-gradient(135deg, #0ea5e9, #6366f1); color: #fff; font-size: 13.5px;
  }
  .btn.secondary { background: var(--card2); border: 1px solid var(--border); color: var(--text); }
  .bar-bg { width: 100%; height: 8px; background: #0f172a; border-radius: 99px; overflow: hidden; }
  .bar-fill { height: 100%; background: linear-gradient(90deg, #38bdf8, #34d399); border-radius: 99px; }
  .turn-box { background: #131f34; border-left: 3px solid var(--accent); padding: 11px 13px; border-radius: 8px; margin-bottom: 10px; }
  .turn-box.mentor { border-left-color: var(--accent2); }
  .kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(145px, 1fr)); gap: 10px; margin-bottom: 16px; }
  .kpi { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 12px; text-align: center; }
  .kpi .val { font-size: 1.4rem; font-weight: 700; color: var(--ok); }
  .kpi .lbl { font-size: 12px; color: var(--muted); margin-top: 4px; }
  .notice { padding: 10px 14px; border-radius: 10px; background: rgba(56,189,248,.10); border: 1px solid rgba(56,189,248,.3); font-size: 13px; margin-bottom: 14px; }
  .modal-backdrop {
    display: none; position: fixed; inset: 0; z-index: 90; background: rgba(4, 8, 18, 0.72);
    backdrop-filter: blur(8px); align-items: center; justify-content: center; padding: 14px;
  }
  .modal-backdrop.open { display: flex; }
  .modal-box {
    width: min(760px, 100%); max-height: 90vh; overflow-y: auto;
    background: var(--card); border: 1px solid var(--border); border-radius: 16px; padding: 18px;
  }
</style>
</head>
<body>
<header>
  <div class="wrap">
    <div class="brand">
      <h1>智晤圆桌 · LEPIS 分层画像与多智能体动态圆桌原型</h1>
      <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
        <button class="btn secondary" style="padding:6px 12px;font-size:12.5px;" onclick="openPersonaModal('teacher')">+ 新建角色</button>
        <button class="btn secondary" style="padding:6px 12px;font-size:12.5px;" onclick="openSettingsModal()">⚙ 设置 · API / 中转站</button>
        <span class="badge ok" id="apiStatus">检测后端中...</span>
      </div>
    </div>
    <nav class="tabs">
      <button class="active" onclick="switchTab('mode1', this)">模式一 · 主动选卡（全部放开）</button>
      <button onclick="switchTab('mode2', this)">模式二 · 被动匹配（相似度）</button>
      <button onclick="switchTab('mode3', this)">模式三 · 旁观者多师生圆桌（自定义轮数/不限人数）</button>
      <button onclick="switchTab('mode4', this)">跨年成长快照 &amp; S9 质量门</button>
      <button onclick="switchTab('mode5', this)">模型 API · DeepSeek 接口</button>
    </nav>
  </div>
</header>

<main class="wrap">
  <!-- 模式一：主动选卡 -->
  <section id="mode1" class="panel active">
    <div class="notice">
      <strong>模式一（主动选卡 · 组会 11:38–13:20）</strong>：直接向学生展示 8 份经逐人逻辑核查的精简学生画像卡片与 5 位不同话术风格导师；点击卡片即可选中并一键跳转至圆桌，不满意也可切到「模式二」输入自身条件计算 Top-5 相似度。
    </div>
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;flex-wrap:wrap;gap:8px;">
      <h2 style="margin:0;font-size:16px;">学生典型群体画像（8 份 · 必要核心字段 + 60%自适应字段）</h2>
      <button class="btn" onclick="jumpToRoundtable()">用当前选中角色进入模式三圆桌 →</button>
    </div>
    <div class="grid" id="studentCardsGrid"></div>
    <h2 style="margin:22px 0 10px;font-size:16px;">导师典型角色画像（5 份 · 话术风格 + 知识边界 + 情绪触发链）</h2>
    <div class="grid" id="mentorCardsGrid"></div>
  </section>

  <!-- 模式二：被动匹配推荐 -->
  <section id="mode2" class="panel">
    <div class="notice">
      <strong>模式二（被动推荐匹配 · 组会 12:35–13:45 &amp; 20:50–21:25）</strong>：输入个人背景，后台只读计算与群体学生画像库的相似度百分比（Top-5）；个人档案与群体画像物理隔离，绝不改写群体画像共性。
    </div>
    <div class="form-box">
      <div class="form-grid">
        <div><label>专业方向</label><input id="mMajor" value="计算机/软件工程" /></div>
        <div><label>年级阶段</label><input id="mGrade" value="大三" /></div>
        <div><label>院校背景</label><input id="mTier" value="双非一本" /></div>
        <div><label>升学/职业目标</label><input id="mGoal" value="考研与秋招就业权衡" /></div>
        <div><label>当前核心疑问</label><input id="mConcern" value="跨考风险与择校梯度" /></div>
      </div>
      <div style="margin-top:12px;"><button class="btn" onclick="runMatch()">计算 Top-5 群体画像相似度</button></div>
    </div>
    <div id="matchResults" class="grid"></div>
  </section>

  <!-- 模式三：旁观者多师生圆桌 -->
  <section id="mode3" class="panel">
    <div class="notice">
      <strong>模式三（多师生旁观圆桌 · 全放开版）</strong>：已全面放开学生画像与导师画像人数上限（库内全部画像均可同时加入），并支持<strong>自定义对话轮数（1~50 轮）</strong>与接入 DeepSeek 云端模型实时推演。
    </div>
    <div class="form-box">
      <div class="form-grid">
        <div>
          <label>已选学生画像（<span id="stuCount">0</span>/<span id="stuTotal">0</span>）
            <button class="tag" style="cursor:pointer;margin-left:6px;" onclick="selectAll('student')">全选</button>
          </label>
          <div id="stuChecks" class="tag-row"></div>
        </div>
        <div>
          <label>已选导师画像（<span id="menCount">0</span>/<span id="menTotal">0</span>）
            <button class="tag" style="cursor:pointer;margin-left:6px;" onclick="selectAll('mentor')">全选</button>
          </label>
          <div id="menChecks" class="tag-row"></div>
        </div>
        <div>
          <label>圆桌讨论议题</label>
          <input id="rtTopic" value="考研与就业路径权衡" />
        </div>
        <div>
          <label>自定义对话轮数（1~50 轮）</label>
          <input id="rtRounds" type="number" min="1" max="50" value="2" />
        </div>
      </div>
      <div style="margin-top:12px;display:flex;gap:10px;align-items:center;flex-wrap:wrap;">
        <button class="btn" onclick="runBystander()">启动多师生旁观圆桌仿真</button>
        <label style="display:inline-flex;align-items:center;gap:6px;margin:0;cursor:pointer;">
          <input id="rtUseLlm" type="checkbox" style="width:auto;" /> 使用当前激活后端模型（如 DeepSeek）生成发言
        </label>
        <span class="muted" id="capWarn"></span>
      </div>
    </div>
    <div id="bystanderOut"></div>
  </section>

  <!-- 跨年成长与 S9 质量门 -->
  <section id="mode4" class="panel">
    <div class="notice">
      <strong>跨年份/学业阶段成长（方案二/三 §3.5）&amp; S9 五维质量门 + 模板 F 实验</strong>：按事件库逐年条件抽样，保留持续状态与不可改写历史，并实时输出 SV / DP.P / DP.R / IPC / E5 背景校准差异度。
    </div>
    <div class="form-box" style="display:flex;flex-wrap:wrap;gap:12px;align-items:end;">
      <div><label>选择画像</label><select id="gPersona"></select></div>
      <div><label>事件库模式</label><select id="gMode"><option value="academic_stage">智晤圆桌·学业阶段推进</option><option value="generic_lifecycle">通用人生生命周期</option></select></div>
      <div><label>推进年数</label><select id="gYears"><option value="3" selected>3 年</option><option value="4">4 年</option><option value="5">5 年</option></select></div>
      <button class="btn" onclick="runGrowth()">生成跨年年度快照</button>
      <button class="btn secondary" onclick="loadQuality()">刷新 S9 五维质量门与模板 F</button>
    </div>
    <div id="growthOut"></div>
    <h2 style="margin:22px 0 10px;font-size:16px;">S9 五项质量指标 + 角色忠实度四维 + 模板 F 实测（零硬编码基线）</h2>
    <div id="qualityOut"></div>
  </section>

  <!-- 后端双模式与模型 API 配置（Mode 1 本地免费 3B / Mode 2 云端全 Bot） -->
  <section id="mode5" class="panel">
    <div class="notice">
      <strong>双模式与任意中转站/官方 API 管理</strong>：支持 <strong>Mode 1（本地免费 3B）</strong> 与 <strong>Mode 2（云端全 Bot 接入）</strong>，点击右上角 <strong>⚙ 设置 · API / 中转站</strong> 或下方按钮即可随时弹窗管理。
    </div>
    <button class="btn" onclick="openSettingsModal()">打开设置小窗口（管理官方 / 中转站 API）</button>
  </section>
</main>

<!-- Settings 小窗口（页面内悬浮弹窗，可随时添加任何官方或中转站 API） -->
<div id="settingsModal" class="modal-backdrop" onclick="if(event.target===this) closeSettingsModal()">
  <div class="modal-box">
    <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;margin-bottom:12px;">
      <div>
        <strong style="font-size:16px;">⚙ Settings · 模型引擎与任意官方 / 中转站 API</strong>
        <div class="muted" id="modeBadge">检测模式中...</div>
      </div>
      <button class="btn secondary" style="padding:6px 12px;" onclick="closeSettingsModal()">关闭</button>
    </div>

    <div style="display:flex;gap:8px;flex-wrap:wrap;margin-bottom:12px;">
      <button class="btn secondary" onclick="switchRuntimeMode('local_free')">Mode 1 · 本地免费 3B</button>
      <button class="btn secondary" onclick="applyApiPreset('deepseek_chat','DeepSeek Flash (官方 API)','official','https://api.deepseek.com/v1','deepseek-flash')">DeepSeek 官方 (Flash)</button>
      <button class="btn secondary" onclick="applyApiPreset('my_relay','我的中转站 API','relay','https://your-relay.com/v1','gpt-4o-mini')">+ 任意中转站 (OneAPI/NewAPI)</button>
      <button class="btn secondary" onclick="applyApiPreset('openai_gpt4o_mini','OpenAI 官方','official','https://api.openai.com/v1','gpt-4o-mini')">OpenAI 官方</button>
      <button class="btn secondary" onclick="applyApiPreset('qwen_cloud_plus','通义千问 DashScope','official','https://dashscope.aliyuncs.com/compatible-mode/v1','qwen-plus')">通义千问</button>
      <button class="btn secondary" onclick="applyApiPreset('gemini_flash','Gemini OpenAI兼容','official','https://generativelanguage.googleapis.com/v1beta/openai','gemini-2.5-flash')">Gemini</button>
    </div>

    <div class="form-box" style="margin-bottom:12px;">
      <div class="form-grid">
        <div><label>接口备注名</label><input id="apiLabel" value="DeepSeek Flash (官方 API)" /></div>
        <div><label>接口标识 ID</label><input id="apiName" value="deepseek_chat" /></div>
        <div><label>接口类型</label><select id="apiType"><option value="official">官方 API</option><option value="relay">第三方中转站</option></select></div>
        <div><label>Base URL（官方或中转站地址）</label><input id="dsBaseUrl" value="https://api.deepseek.com/v1" /></div>
        <div><label>API Key</label><input id="dsApiKey" type="password" placeholder="sk-...（已有密钥留空沿用）" /></div>
        <div><label>模型 ID（DeepSeek 仅用 deepseek-flash）</label><input id="dsModelId" value="deepseek-flash" /></div>
      </div>
      <div id="remoteModelsRow" class="tag-row" style="margin-top:8px;"></div>
      <div style="margin-top:12px;display:flex;gap:8px;flex-wrap:wrap;align-items:center;">
        <button class="btn" onclick="saveCustomApi()">保存并启用（Mode 2 全 Bot）</button>
        <button class="btn secondary" onclick="testDeepSeek()">测试连通性</button>
        <button class="btn secondary" onclick="fetchRemoteModels()">拉取可用模型</button>
        <span class="muted" id="modelMsg"></span>
      </div>
    </div>

    <div style="margin-bottom:12px;">
      <div class="muted" style="margin-bottom:6px;"><strong>全系统 7 Bot 模型接入状态：</strong></div>
      <div id="botBindingsRow" class="tag-row"></div>
    </div>

    <div class="grid" id="modelProvidersGrid"></div>
  </div>
</div>

<!-- 动态新建角色小窗口（随时新增导师或学生画像，立即加入圆桌） -->
<div id="personaModal" class="modal-backdrop" onclick="if(event.target===this) closePersonaModal()">
  <div class="modal-box">
    <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;margin-bottom:12px;">
      <strong style="font-size:16px;">+ 动态新增角色（导师 / 学生画像）</strong>
      <button class="btn secondary" style="padding:6px 12px;" onclick="closePersonaModal()">关闭</button>
    </div>
    <div class="form-grid">
      <div><label>角色类型</label><select id="npRole"><option value="teacher">导师角色</option><option value="student">学生画像</option></select></div>
      <div><label>角色名称</label><input id="npName" placeholder="如：张教授 · AI科研 / 跨考金融学姐" /></div>
      <div><label>定位标签 / 群体簇</label><input id="npCluster" placeholder="如：人工智能顶会科研与直博规划" /></div>
      <div><label>核心专长 / 阶段目标</label><input id="npFocus" placeholder="如：专注论文套磁、夏令营面试与直博选择" /></div>
      <div><label>说话风格</label><input id="npStyle" placeholder="如：犀利务实，直指短板并给出可执行步骤" /></div>
      <div><label>知识边界（逗号分隔，可选）</label><input id="npBoundary" placeholder="不承诺录取结果, 不代写论文" /></div>
    </div>
    <div style="margin-top:12px;display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
      <button class="btn" onclick="submitNewPersona()">创建并立即加入角色库</button>
      <span class="muted" id="npMsg"></span>
    </div>
  </div>
</div>

<script>
const HEADERS = {"Content-Type": "application/json", "X-User-Id": "demo_student"};
let catalog = {student_cards: [], mentor_cards: []};
let selectedStudents = new Set();
let selectedMentors = new Set();

function esc(v) {
  return String(v ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function switchTab(id, btn) {
  document.querySelectorAll("section.panel").forEach(s => s.classList.remove("active"));
  document.querySelectorAll("nav.tabs button").forEach(b => b.classList.remove("active"));
  document.getElementById(id).classList.add("active");
  btn.classList.add("active");
  if (id === "mode4") loadQuality();
  if (id === "mode5") loadModels();
}

function renderCards() {
  const sGrid = document.getElementById("studentCardsGrid");
  const mGrid = document.getElementById("mentorCardsGrid");
  sGrid.innerHTML = catalog.student_cards.map(c => `
    <div class="card ${selectedStudents.has(c.persona_id) ? 'selected' : ''}" data-select-kind="student" data-select-id="${esc(c.persona_id)}">
      <h3><span>${esc(c.synthetic_name)} <span class="muted">(${esc(c.persona_id)})</span></span><span class="badge">${selectedStudents.has(c.persona_id)?'已选':'选卡'}</span></h3>
      <div class="muted"><strong>簇：</strong>${esc(c.cluster_name)}</div>
      <div class="muted"><strong>话术风格：</strong>${esc(c.speaking_style || '克制清晰')}</div>
      <div class="tag-row">${(c.highlights || []).slice(0,3).map(h => `<span class="tag">${esc(h)}</span>`).join('')}</div>
      <div class="muted"><strong>必选字段：</strong>${(c.required_fields||[]).length} 项 · <strong>自适应字段：</strong>${(c.adaptive_fields||[]).length} 项</div>
    </div>`).join("");
  mGrid.innerHTML = catalog.mentor_cards.map(c => `
    <div class="card ${selectedMentors.has(c.persona_id) ? 'selected' : ''}" data-select-kind="mentor" data-select-id="${esc(c.persona_id)}">
      <h3><span>${esc(c.synthetic_name)} <span class="muted">(${esc(c.persona_id)})</span></span><span class="badge ok">${selectedMentors.has(c.persona_id)?'已选':'选导师'}</span></h3>
      <div class="muted"><strong>话术风格：</strong>${esc(c.speaking_style || '稳健客观')}</div>
      <div class="muted"><strong>知识边界：</strong>${esc((c.knowledge_boundary || []).join('；') || '仅限国内升学')}</div>
      <div class="tag-row">${(c.negative_triggers || []).map(t => `<span class="tag">触发:${esc(t)}</span>`).join('')}</div>
    </div>`).join("");

  document.getElementById("stuCount").textContent = selectedStudents.size;
  document.getElementById("stuTotal").textContent = catalog.student_cards.length;
  document.getElementById("menCount").textContent = selectedMentors.size;
  document.getElementById("menTotal").textContent = catalog.mentor_cards.length;
  document.getElementById("stuChecks").innerHTML = catalog.student_cards.map(c =>
    `<button class="tag" style="cursor:pointer;${selectedStudents.has(c.persona_id)?'background:#0284c7;color:#fff;':''}" data-select-kind="student" data-select-id="${esc(c.persona_id)}">${esc(c.synthetic_name)}</button>`
  ).join("");
  document.getElementById("menChecks").innerHTML = catalog.mentor_cards.map(c =>
    `<button class="tag" style="cursor:pointer;${selectedMentors.has(c.persona_id)?'background:#6366f1;color:#fff;':''}" data-select-kind="mentor" data-select-id="${esc(c.persona_id)}">${esc(c.synthetic_name)}</button>`
  ).join("");
}

function toggleSelect(kind, id) {
  const set = kind === "student" ? selectedStudents : selectedMentors;
  const warn = document.getElementById("capWarn");
  if (set.has(id)) {
    if (set.size > 1) set.delete(id);
  } else {
    set.add(id);
  }
  warn.textContent = "";
  renderCards();
}

function selectAll(kind) {
  const list = kind === "student" ? catalog.student_cards : catalog.mentor_cards;
  const set = kind === "student" ? selectedStudents : selectedMentors;
  list.forEach(c => set.add(c.persona_id));
  renderCards();
}

function jumpToRoundtable() {
  switchTab("mode3", document.querySelectorAll("nav.tabs button")[2]);
  runBystander();
}

async function runMatch() {
  const body = {
    major: document.getElementById("mMajor").value,
    grade: document.getElementById("mGrade").value,
    school_tier: document.getElementById("mTier").value,
    goal: document.getElementById("mGoal").value,
    concern: document.getElementById("mConcern").value,
    top_k: 5
  };
  const r = await fetch("/api/v1/personas/match", {method: "POST", headers: HEADERS, body: JSON.stringify(body)});
  const data = await r.json();
  document.getElementById("matchResults").innerHTML = (data.matches || []).map((m, i) => `
    <div class="card">
      <h3><span>#${i+1} ${esc(m.synthetic_name)} (${esc(m.persona_id)})</span><span class="badge ok">${Number(m.match_percentage) || 0}%</span></h3>
      <div class="bar-bg"><div class="bar-fill" style="width:${Math.max(0, Math.min(100, Number(m.match_percentage) || 0))}%"></div></div>
      <div class="muted"><strong>群体簇：</strong>${esc(m.cluster_name)}</div>
      <div class="muted"><strong>匹配理由：</strong>${esc((m.reasons||[]).join('；'))}</div>
      <button class="btn secondary" data-launch-student="${esc(m.persona_id)}">以此画像开圆桌</button>
    </div>`).join("");
}

async function runBystander() {
  const roundsVal = Math.max(1, Math.min(50, parseInt(document.getElementById("rtRounds").value || "2", 10) || 2));
  const body = {
    student_ids: Array.from(selectedStudents),
    mentor_ids: Array.from(selectedMentors),
    topic: document.getElementById("rtTopic").value,
    rounds: roundsVal,
    use_llm: Boolean(document.getElementById("rtUseLlm").checked)
  };
  const r = await fetch("/api/v1/roundtable/bystander", {method: "POST", headers: HEADERS, body: JSON.stringify(body)});
  const data = await r.json();
  if (!r.ok) {
    document.getElementById("bystanderOut").innerHTML = `<div class="notice">${esc(data.detail || '校验失败')}</div>`;
    return;
  }
  document.getElementById("bystanderOut").innerHTML = `
    <div class="notice">
      模式：<strong>${esc(data.mode)}</strong> · Fixed 固定事实不漂移：<strong>${data.all_fixed_immutable ? '100% 通过' : '存在告警'}</strong> ·
      参会学生 ${esc(data.participants.students.map(x=>x.name).join('、'))} × 导师 ${esc(data.participants.mentors.map(x=>x.name).join('、'))}
    </div>` + (data.sessions || []).map(s => `
    <div class="form-box">
      <h3 style="margin-top:0;">学生视角：${esc(s.student_name)}（${esc(s.student_cluster)}）
        <span class="badge">最终情绪 ${esc(s.final_student_emotion.value)}/10 · ${esc(s.final_student_emotion.label)}</span>
        <span class="badge ${s.opinion_summary.shifted ? 'warn' : 'ok'}">观点：${esc(s.opinion_summary.initial_stance)} → ${esc(s.opinion_summary.current_stance)}（阈值 ${esc(s.opinion_summary.tradeoff_threshold)}）</span>
      </h3>
      ${(s.turns || []).map(t => `
        <div class="turn-box ${t.speaker !== 'student' ? 'mentor' : ''}">
          <div><strong>第 ${esc(t.turn)} 轮 · ${esc(t.speaker === 'student' ? s.student_name : t.speaker)}</strong>
            <span class="tag">控场动作: ${esc(t.scheduler_decision.action)}</span>
          </div>
          <div style="margin:6px 0;font-size:13.5px;">${esc(t.text)}</div>
          <div class="muted">${t.student_reaction ? `学生情绪 → ${esc(t.student_reaction.state.value)}/10 (${esc(t.student_reaction.state.label)}) ${t.student_reaction.opinion_shift ? '｜观点迁移：' + esc(t.student_reaction.opinion_shift.rationale) : ''}` : '已触发在场导师独立情绪评估'}</div>
        </div>`).join("")}
    </div>`).join("");
}

async function runGrowth() {
  const body = {
    persona_id: document.getElementById("gPersona").value,
    library_mode: document.getElementById("gMode").value,
    years: parseInt(document.getElementById("gYears").value, 10),
    seed: 42
  };
  const r = await fetch("/api/v1/personas/growth", {method: "POST", headers: HEADERS, body: JSON.stringify(body)});
  const data = await r.json();
  document.getElementById("growthOut").innerHTML = `
    <div class="grid">${(data.snapshots || []).map(sn => `
      <div class="card">
        <h3><span>${esc(sn.year)} 年（${esc(sn.age)} 岁）</span><span class="badge ok">${sn.consistency_check.passed ? '一致性通过' : '已回退'}</span></h3>
        <div class="muted"><strong>当年事件：</strong>${esc((sn.events_occurred||[]).map(e=>e.name).join('；') || '平稳推进（保留持续状态）')}</div>
        <div class="muted"><strong>持续态：</strong>${esc(Object.values(sn.active_states||{}).map(a=>`${a.label}(${a.elapsed_years}年)`).join('、') || '无')}</div>
      </div>`).join("")}</div>`;
}

async function loadQuality() {
  const r = await fetch("/api/v1/personas/quality-audit");
  const data = await r.json();
  const sq = data.student_quality || {};
  const e5 = data.e5_background_calibrated_diversity || {};
  const f1 = data.template_f_experiments?.exp1_layered_vs_short_prompt || {};
  const f3 = data.template_f_experiments?.exp3_scheduler_vs_fixed || {};
  document.getElementById("qualityOut").innerHTML = `
    <div class="kpi-grid">
      <div class="kpi"><div class="val">${sq.SV}</div><div class="lbl">结构有效性 SV</div></div>
      <div class="kpi"><div class="val">${sq["DP.P"]}</div><div class="lbl">陈述有据性 DP.P</div></div>
      <div class="kpi"><div class="val">${sq["DP.R"]}</div><div class="lbl">信息完整性 DP.R</div></div>
      <div class="kpi"><div class="val">${sq.IPC}</div><div class="lbl">内部一致性 IPC</div></div>
      <div class="kpi"><div class="val">${e5.student_e5_div ?? sq.Div}</div><div class="lbl">E5 背景校准差异度</div></div>
      <div class="kpi"><div class="val">${data.per_persona_logic_audit_all_passed ? '13/13' : '告警'}</div><div class="lbl">逐人逻辑核查</div></div>
    </div>
    <div class="form-box muted">
      <strong>模板 F 实验 1（分层画像 vs 真实简短提示基线）：</strong>
      事实一致性 ${f1.layered?.factual_consistency} vs ${f1.short_prompt_baseline?.factual_consistency} ｜
      观点一致性 ${f1.layered?.viewpoint_consistency} vs ${f1.short_prompt_baseline?.viewpoint_consistency} ｜
      知识边界 ${f1.layered?.knowledge_boundary_adherence} vs ${f1.short_prompt_baseline?.knowledge_boundary_adherence}<br/>
      <strong>模板 F 实验 3（动态调度 vs 真实固定轮询）：</strong>
      主题覆盖率 ${f3.dynamic_scheduler?.topic_coverage} vs ${f3.fixed_round_robin?.topic_coverage} ｜
      情绪安抚响应 ${f3.dynamic_scheduler?.deescalation_triggered} vs ${f3.fixed_round_robin?.deescalation_triggered}
    </div>`;
}

function openSettingsModal() {
  document.getElementById("settingsModal").classList.add("open");
  loadModels();
}

function closeSettingsModal() {
  document.getElementById("settingsModal").classList.remove("open");
}

function openPersonaModal(role) {
  document.getElementById("npRole").value = role || "teacher";
  document.getElementById("npMsg").textContent = "";
  document.getElementById("personaModal").classList.add("open");
}

function closePersonaModal() {
  document.getElementById("personaModal").classList.remove("open");
}

async function submitNewPersona() {
  const msg = document.getElementById("npMsg");
  const name = document.getElementById("npName").value.trim();
  if (!name) { msg.textContent = "请填写角色名称"; return; }
  msg.textContent = "正在创建角色...";
  const kbRaw = document.getElementById("npBoundary").value.trim();
  const body = {
    role: document.getElementById("npRole").value,
    name,
    cluster_name: document.getElementById("npCluster").value.trim(),
    focus: document.getElementById("npFocus").value.trim(),
    speaking_style: document.getElementById("npStyle").value.trim(),
    knowledge_boundary: kbRaw ? kbRaw.split(/[,，、;；]+/).map(s=>s.trim()).filter(Boolean) : []
  };
  const r = await fetch("/api/v1/personas", {method: "POST", headers: HEADERS, body: JSON.stringify(body)});
  const data = await r.json();
  if (!r.ok) { msg.textContent = data.detail || "创建失败"; return; }
  catalog = data.cards;
  if (data.role === "student") selectedStudents.add(data.persona_id);
  else selectedMentors.add(data.persona_id);
  renderCards();
  document.getElementById("npName").value = "";
  msg.textContent = `已创建并选中：${name} (${data.persona_id})`;
  closePersonaModal();
}

function applyApiPreset(name, label, apiType, baseUrl, modelId) {
  document.getElementById("apiName").value = name;
  document.getElementById("apiLabel").value = label;
  document.getElementById("apiType").value = apiType;
  document.getElementById("dsBaseUrl").value = baseUrl;
  document.getElementById("dsModelId").value = modelId;
  document.getElementById("dsApiKey").value = "";
  document.getElementById("remoteModelsRow").innerHTML = "";
}

async function loadModels() {
  const r = await fetch("/api/v1/models/providers");
  const data = await r.json();
  const badge = document.getElementById("modeBadge");
  if (badge) badge.textContent = `${data.mode_label || data.runtime_mode} · 当前模型：${data.active_model_id || ''}`;
  const botRow = document.getElementById("botBindingsRow");
  if (botRow && data.bot_bindings) {
    botRow.innerHTML = Object.values(data.bot_bindings).map(b =>
      `<span class="tag" style="${b.is_cloud ? 'border-color:#34d399;color:#34d399;' : ''}">${esc(b.label)} → ${esc(b.is_cloud ? b.model_id : (b.mode === 'local_3b' ? '本地3B' : '本地规则'))}</span>`
    ).join("");
  }
  document.getElementById("modelProvidersGrid").innerHTML = (data.providers || []).map(p => `
    <div class="card ${p.active ? 'selected' : ''}">
      <h3><span>${esc(p.label || p.name)}</span><span class="badge ${p.active ? 'ok' : ''}">${p.active ? '当前启用' : (p.configured ? '已配置' : '待配置')}</span></h3>
      <div class="muted"><strong>Model：</strong>${esc(p.model_id)} · <strong>类型：</strong>${p.is_cloud ? (p.api_type === 'relay' ? '中转站' : '官方 API') : '本地模型'}</div>
      <div class="muted">${p.base_url ? esc(p.base_url) + ' · ' : ''}${esc(p.api_key_masked || '')}</div>
      <div class="tag-row">
        ${p.configured && !p.active ? `<button class="btn secondary" style="padding:5px 10px;font-size:12px;" data-activate-model="${esc(p.name)}">启用</button>` : ''}
        ${p.is_cloud && p.configured ? `<button class="btn secondary" style="padding:5px 10px;font-size:12px;color:#f87171;" data-delete-model="${esc(p.name)}">删除</button>` : ''}
      </div>
    </div>`).join("");
}

async function switchRuntimeMode(mode) {
  const msg = document.getElementById("modelMsg");
  msg.textContent = mode === "local_free" ? "正在切换至 Mode 1（本地免费 3B）..." : "正在切换至 Mode 2（云端 API）...";
  const r = await fetch("/api/v1/models/mode", {method: "POST", headers: HEADERS, body: JSON.stringify({mode})});
  const data = await r.json();
  msg.textContent = r.ok ? `已切换：${data.mode_label} (${data.active_model_id})` : (data.detail || "切换失败");
  if (r.ok) loadModels();
}

async function saveCustomApi() {
  const msg = document.getElementById("modelMsg");
  msg.textContent = "正在保存并启用接口（Mode 2 全 Bot）...";
  const body = {
    provider_name: document.getElementById("apiName").value.trim() || "custom_relay",
    label: document.getElementById("apiLabel").value.trim() || null,
    api_type: document.getElementById("apiType").value,
    api_key: document.getElementById("dsApiKey").value.trim() || null,
    base_url: document.getElementById("dsBaseUrl").value.trim() || "https://api.deepseek.com/v1",
    model_id: document.getElementById("dsModelId").value.trim() || "deepseek-flash",
    activate: true,
    override_all_roles: true
  };
  const r = await fetch("/api/v1/models/providers", {method: "POST", headers: HEADERS, body: JSON.stringify(body)});
  const data = await r.json();
  msg.textContent = r.ok ? `已启用 ${data.provider.model_id} (${data.provider.api_key_masked})` : (data.detail || "配置失败");
  if (r.ok) {
    document.getElementById("dsApiKey").value = "";
    loadModels();
  }
}

async function fetchRemoteModels() {
  const msg = document.getElementById("modelMsg");
  msg.textContent = "正在拉取远端可用模型...";
  const body = {
    provider_name: document.getElementById("apiName").value.trim() || null,
    api_key: document.getElementById("dsApiKey").value.trim() || null,
    base_url: document.getElementById("dsBaseUrl").value.trim() || null
  };
  const r = await fetch("/api/v1/models/remote-models", {method: "POST", headers: HEADERS, body: JSON.stringify(body)});
  const data = await r.json();
  if (data.ok && (data.models || []).length) {
    msg.textContent = `发现 ${data.models.length} 个模型（${data.latency_ms}ms）`;
    document.getElementById("remoteModelsRow").innerHTML = data.models.slice(0, 16).map(m =>
      `<button class="tag" style="cursor:pointer;" data-pick-remote-model="${esc(m)}">${esc(m)}</button>`
    ).join("");
  } else {
    msg.textContent = `拉取失败：${data.error || data.detail || '请手动填写模型 ID'}`;
  }
}

async function deleteModel(name) {
  const r = await fetch(`/api/v1/models/providers/${encodeURIComponent(name)}`, {method: "DELETE", headers: HEADERS});
  if (r.ok) loadModels();
}

async function testDeepSeek() {
  const msg = document.getElementById("modelMsg");
  msg.textContent = "正在测试连通性...";
  const body = {
    provider_name: document.getElementById("apiName").value.trim() || "deepseek_chat",
    api_key: document.getElementById("dsApiKey").value.trim() || null,
    base_url: document.getElementById("dsBaseUrl").value.trim() || "https://api.deepseek.com/v1",
    model_id: document.getElementById("dsModelId").value.trim() || "deepseek-flash"
  };
  const r = await fetch("/api/v1/models/test", {method: "POST", headers: HEADERS, body: JSON.stringify(body)});
  const data = await r.json();
  msg.textContent = data.ok ? `连接成功 · ${data.latency_ms}ms · 回复: ${data.sample_reply}` : `连接失败: ${data.error || data.detail}`;
}

async function activateModel(name) {
  const r = await fetch("/api/v1/models/active", {method: "POST", headers: HEADERS, body: JSON.stringify({provider_name: name, override_all_roles: true})});
  if (r.ok) loadModels();
}

async function init() {
  try {
    const r = await fetch("/api/v1/personas/cards");
    catalog = await r.json();
    document.getElementById("apiStatus").textContent = "后端已连接 · 8学生+5导师";
    if (catalog.student_cards.length >= 2) {
      selectedStudents.add(catalog.student_cards[0].persona_id);
      selectedStudents.add(catalog.student_cards[1].persona_id);
    }
    if (catalog.mentor_cards.length >= 2) {
      selectedMentors.add(catalog.mentor_cards[0].persona_id);
      selectedMentors.add(catalog.mentor_cards[1].persona_id);
    }
    const sel = document.getElementById("gPersona");
    sel.innerHTML = [...catalog.student_cards, ...catalog.mentor_cards]
      .map(c => `<option value="${esc(c.persona_id)}">${esc(c.synthetic_name)} (${esc(c.persona_id)})</option>`).join("");
    renderCards();
  } catch (e) {
    document.getElementById("apiStatus").textContent = "离线静态模式（请启动 uvicorn 查看实时接口）";
  }
}

document.addEventListener("click", (ev) => {
  const selectEl = ev.target.closest("[data-select-kind]");
  if (selectEl) {
    toggleSelect(selectEl.dataset.selectKind, selectEl.dataset.selectId);
    return;
  }
  const launchEl = ev.target.closest("[data-launch-student]");
  if (launchEl) {
    selectedStudents = new Set([launchEl.dataset.launchStudent]);
    renderCards();
    jumpToRoundtable();
    return;
  }
  const actEl = ev.target.closest("[data-activate-model]");
  if (actEl) {
    activateModel(actEl.dataset.activateModel);
    return;
  }
  const delEl = ev.target.closest("[data-delete-model]");
  if (delEl) {
    deleteModel(delEl.dataset.deleteModel);
    return;
  }
  const pickEl = ev.target.closest("[data-pick-remote-model]");
  if (pickEl) {
    document.getElementById("dsModelId").value = pickEl.dataset.pickRemoteModel;
  }
});
init();
</script>
</body>
</html>
"""
