import {
  esc,
  fmtSec,
  renderCommentaryPanel,
  renderDossierPanel,
  renderFighterStrip,
  renderInspectionPanel,
  renderPerceptionPanel,
  renderRoundMeta,
} from "/static/panels.js";

const STAGE_LABELS = {
  script: "脚本",
  facts: "事实",
  lint: "Lint",
  tts: "配音",
  plan: "排轴",
  render: "渲染",
  audit: "审计",
  review: "审核",
};

const STATUS_LABELS = {
  ok: "通过",
  warn: "告警",
  stale: "过期",
  blocked: "阻断",
  waiting: "等待",
  missing: "缺失",
};

const KIND_LABELS = {
  live: "伴随",
  beat: "节拍",
  moment: "精讲",
  intro: "开场",
  outro: "片尾",
};

const CHAIN_ORDER = ["facts", "tts", "render", "audit"];

const MODE_OPTIONS = [
  ["step", "step 点刹"],
  ["slow", "slow 慢放"],
  ["freeze", "freeze 定格"],
  ["normal", "normal 原速"],
];

const HAND_OPTIONS = [
  ["", "手别:未标"],
  ["left", "left 左手"],
  ["right", "right 右手"],
  ["both", "both 双手"],
  ["none", "none 无出拳"],
  ["unknown", "unknown 未知"],
];

const POWER_OPTIONS = [
  ["", "发力:未标"],
  ["feint_post", "feint_post 虚晃顶架"],
  ["light_probe", "light_probe 轻刺点控"],
  ["crisp_snap", "crisp_snap 冷脆快拳"],
  ["heavy_power", "heavy_power 蹬转重拳"],
  ["defense_move", "defense_move 防守移动"],
];

const TORSO_OPTIONS = [
  ["unknown", "躯干:未知"],
  ["chest_visible", "chest_visible 露胸"],
  ["back_visible", "back_visible 露背"],
  ["side_profile", "side_profile 侧身"],
];

const GUARD_OPTIONS = [
  ["unknown", "护头手:未知"],
  ["left", "护头:左手"],
  ["right", "护头:右手"],
  ["neither", "护头:无"],
];

const HAND_VERIFIED_OPTIONS = [
  ["", "手核:未标"],
  ["true", "手核:已核验"],
  ["false", "手核:未通过"],
];

const state = {
  fights: [],
  slug: null,
  round: null,
  layout: "landscape",
  dossier: null,
  dossierSlug: null,
  commentary: null,
  inspection: null,
  perception: null,
  perceptionDirty: false,
  perceptionFilter: "all",
  detail: null,
  draftAnalysis: null,
  loadedSha: null,
  dirty: false,

  selectedStage: null,
  activeTab: "lines",
  lineFilter: "all",
  galleryTab: "audit_frames",
  metaOpen: false,

  // Panel sub-states
  activeRefPath: null,
  activeRefContent: "",
  activeRefLoading: false,
  activeRefError: null,
  vttQuery: "",
  activeFrameGroup: null,

  // Media
  videoMode: "source",
  slow8xUrl: null,
  slow8xLabel: "",
  playingKey: null,

  // Lightbox
  modalItems: [],
  modalIndex: 0,

  // Issue keyboard nav cursor
  issueCursorKey: null,

  // Jobs
  activeJob: null,
  jobOffset: 0,
  jobLogText: "",
  jobPollTimer: null,

  // Async guards
  previewTimer: null,
  loadSeq: 0,
  previewSeq: 0,
  dossierSeq: 0,
  refLoadSeq: 0,
};

const $ = (id) => document.getElementById(id);

function showBanner(type, html) {
  const el = $("banner");
  el.className = `banner show ${type}`;
  el.innerHTML = html;
}

function clearBanner() {
  const el = $("banner");
  el.className = "banner";
  el.innerHTML = "";
}

function setDirty(flag) {
  state.dirty = flag;
  $("dirtyPill").classList.toggle("show", flag);
  $("saveBtn").disabled = !flag || !state.draftAnalysis;
  updateTabBadges();
}

async function apiJson(url, opts = {}) {
  try {
    const res = await fetch(url, {
      headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
      ...opts,
    });
    const data = await res.json().catch(() => ({}));
    return { ok: res.ok, status: res.status, data };
  } catch (err) {
    return {
      ok: false,
      status: 0,
      data: {
        error: "network_error",
        message: `无法连接 Boxing Studio 服务（${err?.message || "连接已断开"}），请重新启动 studio 服务后再刷新。`,
      },
    };
  }
}

function computeSmartChainStages() {
  const stages = (state.detail && state.detail.stages) || [];
  if (!stages.length) return [...CHAIN_ORDER];
  const byId = Object.fromEntries(stages.map((s) => [s.stage, s]));
  const needed = CHAIN_ORDER.filter((id) => byId[id] && byId[id].status !== "ok");
  return needed.length ? needed : [...CHAIN_ORDER];
}

function updateTabBadges() {
  const bDossier = $("badge-dossier");
  const bComm = $("badge-commentary");
  const bInsp = $("badge-inspection");
  const bLines = $("badge-lines");
  const bJson = $("badge-json");

  if (bDossier) {
    const fCnt = state.dossier?.fighters?.length || 0;
    const rCnt = state.dossier?.references?.length || 0;
    bDossier.textContent = fCnt || rCnt ? `${fCnt}${rCnt ? `+${rCnt}` : ""}` : "";
  }
  if (bComm) {
    const nCnt = state.commentary?.notes?.length || 0;
    bComm.textContent = nCnt ? String(nCnt) : "";
  }
  if (bInsp) {
    const moments = state.inspection?.moments || [];
    const conflicts = moments.reduce(
      (acc, m) => acc + (m.beats || []).filter((b) => b.physics && (b.physics.dwell_conflict || b.physics.hand_conflict)).length,
      0
    );
    bInsp.textContent = conflicts ? `${moments.length}·${conflicts}⚠` : (moments.length ? String(moments.length) : "");
    bInsp.classList.toggle("has-alert", conflicts > 0);
  }
  if (bLines) {
    const lines = state.detail?.lines || [];
    const issueCnt = lines.filter((lv) => (lv.issues && lv.issues.length > 0) || !lv.tts_fresh).length;
    bLines.textContent = lines.length ? (issueCnt ? `${issueCnt}/${lines.length}` : String(lines.length)) : "";
    bLines.classList.toggle("has-alert", issueCnt > 0);
  }
  if (bJson) {
    bJson.textContent = state.dirty ? "●" : "";
  }
}

/* ---------- Fight & Scoped Data Loading ---------- */

async function loadFights(preserveSelection = true, forceDossier = false) {
  const { ok, data } = await apiJson(`/api/fights?layout=${encodeURIComponent(state.layout)}`);
  if (!ok) {
    showBanner("error", `加载比赛列表失败：${esc(data.message || data.error)}`);
    return;
  }
  state.fights = data.fights || [];
  renderFightPicker();
  if (!state.fights.length) {
    showBanner("info", "当前根目录下未找到任何比赛（fights/<slug>）。");
    return;
  }
  const prevSlug = state.slug;
  if (!preserveSelection || !state.slug || !state.fights.some((f) => f.slug === state.slug)) {
    state.slug = state.fights[0].slug;
  }
  $("fightSelect").value = state.slug;

  const fight = state.fights.find((f) => f.slug === state.slug);
  const rounds = (fight && fight.rounds) || [];
  if (!preserveSelection || state.round == null || !rounds.some((r) => r.round === state.round)) {
    state.round = rounds.length ? rounds[rounds.length - 1].round : null;
  }
  renderRoundMatrix();

  // Fetch fight-level dossier once per fight change (or on explicit refresh)
  if (forceDossier || !preserveSelection || state.dossierSlug !== state.slug || prevSlug !== state.slug || !state.dossier) {
    loadDossier(state.slug);
  }

  if (state.round != null) {
    await loadRound(state.slug, state.round);
  } else {
    state.detail = null;
    state.draftAnalysis = null;
    state.commentary = null;
    state.inspection = null;
    state.perception = null;
    state.perceptionDirty = false;
    setDirty(false);
    renderStageBar();
    renderStageDrawer();
    renderTimeline();
    renderLines();
    renderCommentary();
    renderInspection();
    renderPerception();
    renderVideo(false);
    renderGallery();
    renderReview();
    updateTabBadges();
  }
}

async function loadDossier(slug) {
  const seq = ++state.dossierSeq;
  state.activeRefPath = null;
  state.activeRefContent = "";
  state.activeRefLoading = false;
  state.activeRefError = null;
  const { ok, data } = await apiJson(`/api/fights/${encodeURIComponent(slug)}/dossier`);
  if (seq !== state.dossierSeq) return;
  if (!ok) {
    state.dossier = null;
    state.dossierSlug = null;
    $("fighterStrip").innerHTML = "";
    $("dossierPanel").innerHTML = `<div class="empty-state">加载比赛背景失败：${esc(data.message || data.error)}</div>`;
    updateTabBadges();
    return;
  }
  state.dossier = data;
  state.dossierSlug = slug;
  $("fighterStrip").innerHTML = renderFighterStrip(data);
  renderDossier();
  updateTabBadges();
}

function renderDossier() {
  $("dossierPanel").innerHTML = renderDossierPanel(state.dossier, {
    activeRefPath: state.activeRefPath,
    activeRefContent: state.activeRefContent,
    activeRefLoading: state.activeRefLoading,
    activeRefError: state.activeRefError,
  });
}

async function openReferenceDoc(url, path) {
  if (state.activeRefPath === path && !state.activeRefLoading && !state.activeRefError) {
    state.activeRefPath = null;
    state.activeRefContent = "";
    renderDossier();
    return;
  }
  const seq = ++state.refLoadSeq;
  state.activeRefPath = path;
  state.activeRefLoading = true;
  state.activeRefError = null;
  state.activeRefContent = "";
  renderDossier();
  try {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const text = await res.text();
    if (seq !== state.refLoadSeq) return;
    state.activeRefContent = text;
    state.activeRefLoading = false;
  } catch (err) {
    if (seq !== state.refLoadSeq) return;
    state.activeRefError = `读取参考笔记失败：${err.message}`;
    state.activeRefLoading = false;
  }
  renderDossier();
}

function renderFightPicker() {
  const sel = $("fightSelect");
  sel.innerHTML = state.fights.map((f) =>
    `<option value="${esc(f.slug)}">${esc(f.title)} (${esc(f.slug)})</option>`
  ).join("");
  if (state.slug) sel.value = state.slug;
}

function renderRoundMatrix() {
  const box = $("roundMatrix");
  const fight = state.fights.find((f) => f.slug === state.slug);
  if (!fight) {
    box.innerHTML = "";
    return;
  }
  box.innerHTML = fight.rounds.map((r) => {
    const active = r.round === state.round ? "active" : "";
    const dots = r.stages.map((s) =>
      `<span class="dot st-${esc(s.status)}" title="${esc(STAGE_LABELS[s.stage] || s.stage)}: ${esc(s.summary)}"></span>`
    ).join("");
    return `<div class="round-pill ${active}" data-round="${r.round}">
      <span class="round-num">R${String(r.round).padStart(2, "0")}</span>
      <span class="dots">${dots}</span>
    </div>`;
  }).join("");
}

async function loadRound(slug, roundNum) {
  const seq = ++state.loadSeq;
  clearBanner();
  stopJobPolling();
  state.activeJob = null;
  state.jobOffset = 0;
  state.jobLogText = "";
  state.vttQuery = "";
  state.activeFrameGroup = null;
  state.slow8xUrl = null;
  state.slow8xLabel = "";
  state.issueCursorKey = null;

  const base = `/api/fights/${encodeURIComponent(slug)}/rounds/${roundNum}`;
  const [detRes, commRes, inspRes, percRes] = await Promise.all([
    apiJson(`${base}?layout=${encodeURIComponent(state.layout)}`),
    apiJson(`${base}/commentary`),
    apiJson(`${base}/inspection`),
    apiJson(`${base}/perception`),
  ]);
  if (seq !== state.loadSeq) return;

  if (!detRes.ok) {
    showBanner("error", `加载第 ${roundNum} 回合失败：${esc(detRes.data.message || detRes.data.error)}`);
    return;
  }

  state.commentary = commRes.ok ? commRes.data : null;
  state.inspection = inspRes.ok ? inspRes.data : null;
  state.perception = percRes.ok ? percRes.data : null;
  state.perceptionDirty = false;

  applyDetail(detRes.data, true);
  renderCommentary();
  renderInspection();
  renderPerception();
  populateSlow8xPicker();
  updateTabBadges();

  if (detRes.data.active_job) {
    state.activeJob = detRes.data.active_job;
    state.jobOffset = 0;
    state.jobLogText = "";
    if (detRes.data.active_job.status === "running") {
      state.selectedStage = detRes.data.active_job.current_stage || detRes.data.active_job.stage;
      startJobPolling(detRes.data.active_job.id);
    } else {
      await pollJobOnce(detRes.data.active_job.id, false);
    }
    renderStageBar();
    renderStageDrawer();
  }
}

function applyDetail(detail, resetDraft) {
  state.detail = detail;
  if (resetDraft) {
    state.draftAnalysis = detail.analysis ? structuredClone(detail.analysis) : null;
    state.loadedSha = detail.analysis_sha256 || null;
    setDirty(false);
    $("rawJsonArea").value = state.draftAnalysis ? JSON.stringify(state.draftAnalysis, null, 2) : "";
    $("jsonErr").textContent = "";
    renderRoundMetaBox();
  }
  $("shaBadge").textContent = state.loadedSha ? `sha256: ${state.loadedSha.slice(0, 10)}` : "";
  renderStageBar();
  renderStageDrawer();
  renderTimeline();
  renderLines();
  renderVideo(false);
  renderGallery();
  renderReview();
  updateTabBadges();
}

/* ---------- Stage Bar, Chain Run & Job Polling ---------- */

function renderStageBar() {
  const bar = $("stageBar");
  const chainBtn = $("chainRunBtn");
  if (!state.detail) {
    bar.innerHTML = "";
    if (chainBtn) chainBtn.disabled = true;
    return;
  }

  const running = Boolean(state.activeJob && state.activeJob.status === "running");
  const runningStage = running ? (state.activeJob.current_stage || state.activeJob.stage) : null;

  bar.innerHTML = state.detail.stages.map((s) => {
    const sel = state.selectedStage === s.stage ? "selected" : "";
    const isRun = runningStage === s.stage;
    const badgeCls = isRun ? "badge-running" : `badge-${esc(s.status)}`;
    const badgeTxt = isRun ? "运行中" : (STATUS_LABELS[s.status] || s.status);
    return `<button class="stage-chip ${sel} ${isRun ? "running-now" : ""}" data-stage="${esc(s.stage)}">
      <div class="stage-chip-top">
        <span class="stage-name">${esc(STAGE_LABELS[s.stage] || s.stage)}</span>
        <span class="stage-badge ${badgeCls}">${esc(badgeTxt)}</span>
      </div>
      <div class="stage-sum" title="${esc(s.summary)}">${esc(s.summary)}</div>
    </button>`;
  }).join("");

  if (chainBtn) {
    const nextStages = computeSmartChainStages();
    const hasScript = Boolean(state.detail.analysis);
    chainBtn.disabled = running || !hasScript;
    const subLabel = running && state.activeJob?.current_stage
      ? `执行: ${STAGE_LABELS[state.activeJob.current_stage] || state.activeJob.current_stage}`
      : nextStages.map((s) => STAGE_LABELS[s] || s).join("→");
    chainBtn.innerHTML = `<span>${running ? "串行运行中..." : "串行补跑"}</span><span class="chain-sub">${esc(subLabel)}</span>`;
    chainBtn.title = `串行执行阶段：${nextStages.join(" -> ")}`;
  }
}

function renderStageDrawer() {
  const box = $("stageDrawer");
  if (!state.detail || !state.selectedStage) {
    box.className = "stage-drawer";
    box.innerHTML = "";
    return;
  }
  const st = state.detail.stages.find((x) => x.stage === state.selectedStage);
  if (!st) return;
  box.className = "stage-drawer open";

  const job = state.activeJob;
  const running = Boolean(job && job.status === "running");
  const canRun = Array.isArray(st.command) && st.command.length > 0;
  const runBtnHtml = canRun
    ? `<button id="rerunStageBtn" class="primary" ${running ? "disabled" : ""}>${running ? "作业运行中..." : `重跑 ${esc(STAGE_LABELS[st.stage])}`}</button>`
    : `<span class="muted-lbl">该阶段不支持从 UI 直接启动</span>`;

  const ttsOptsHtml = st.stage === "tts"
    ? `<label style="font-size:12px;display:flex;align-items:center;gap:4px;"><input id="ttsForceChk" type="checkbox">强制重合成</label>
       <label style="font-size:12px;display:flex;align-items:center;gap:4px;"><input id="ttsAsrChk" type="checkbox">ASR 回译校验</label>`
    : "";

  const issuesHtml = st.issues && st.issues.length
    ? `<div class="issue-list">${st.issues.map((i) => `
        <div class="issue-row ${esc(i.severity)} ${i.key ? "clickable" : ""}" data-key="${esc(i.key || "")}">
          ${i.key ? `<span class="issue-key">${esc(i.key)}</span>` : ""}
          <span class="issue-code">${esc(i.code)}</span>
          <span>${esc(i.message)}${i.suggestion ? `<span class="issue-sugg">→ ${esc(i.suggestion)}</span>` : ""}</span>
        </div>`).join("")}</div>`
    : `<div class="muted-lbl" style="margin-bottom:8px;">当前无问题项。</div>`;

  const jobStages = job && Array.isArray(job.stages) && job.stages.length ? job.stages : (job ? [job.stage] : []);
  const showLog = Boolean(job && (jobStages.includes(st.stage) || job.current_stage === st.stage || job.stage === st.stage));

  let chainProgressHtml = "";
  if (showLog && jobStages.length > 1) {
    const curIdx = jobStages.indexOf(job.current_stage || job.stage);
    chainProgressHtml = `<div class="chain-progress">
      <span class="muted-lbl">串行进度：</span>
      ${jobStages.map((stg, idx) => {
        let cls = "";
        if (job.status === "succeeded") cls = "done";
        else if (job.status === "failed") cls = idx < curIdx ? "done" : idx === curIdx ? "failed" : "";
        else cls = idx < curIdx ? "done" : idx === curIdx ? "current" : "";
        return `<span class="chain-step ${cls}">${esc(STAGE_LABELS[stg] || stg)}</span>`;
      }).join('<span class="muted-lbl">→</span>')}
    </div>`;
  }

  const logHtml = showLog
    ? `${chainProgressHtml}
       <div class="muted-lbl" style="margin-bottom:4px;">作业 ${esc(job.id)} — 状态：<b>${esc(job.status)}</b>${job.current_stage ? ` · 当前：<b>${esc(STAGE_LABELS[job.current_stage] || job.current_stage)}</b>` : ""}${job.exit_code != null ? ` (exit=${job.exit_code})` : ""}</div>
       <div id="jobLogBox" class="job-log-box">${esc(state.jobLogText || "等待日志输出...")}</div>`
    : "";

  box.innerHTML = `
    <div class="drawer-head">
      <span class="drawer-title">${esc(STAGE_LABELS[st.stage])}</span>
      <span class="stage-badge badge-${esc(st.status)}">${esc(STATUS_LABELS[st.status])}</span>
      <span class="muted-lbl">${esc(st.summary)}</span>
      <span class="spacer"></span>
      ${ttsOptsHtml}
      ${runBtnHtml}
    </div>
    ${issuesHtml}
    ${logHtml}
  `;

  const btn = $("rerunStageBtn");
  if (btn) {
    btn.addEventListener("click", () => startStageJob(st.stage));
  }
  box.querySelectorAll(".issue-row.clickable").forEach((el) => {
    el.addEventListener("click", () => focusLine(el.dataset.key, true));
  });
  const logBox = $("jobLogBox");
  if (logBox) logBox.scrollTop = logBox.scrollHeight;
}

async function startStageJob(stage) {
  if (state.dirty) {
    showBanner("error", "请先保存当前脚本修改，再重跑下游阶段。");
    return;
  }
  const force = stage === "tts" ? Boolean($("ttsForceChk")?.checked) : stage === "facts";
  const asr_check = stage === "tts" ? Boolean($("ttsAsrChk")?.checked) : false;
  const { ok, status, data } = await apiJson("/api/jobs", {
    method: "POST",
    body: JSON.stringify({
      slug: state.slug,
      round: state.round,
      stage,
      layout: state.layout,
      force,
      asr_check,
    }),
  });
  if (!ok) {
    showBanner("error", `启动作业失败 (${status})：${esc(data.message || data.error)}`);
    return;
  }
  clearBanner();
  state.activeJob = data;
  state.jobOffset = 0;
  state.jobLogText = "";
  state.selectedStage = data.current_stage || stage;
  renderStageBar();
  renderStageDrawer();
  startJobPolling(data.id);
}

async function startChainJob() {
  if (state.dirty) {
    showBanner("error", "请先保存当前脚本修改，再执行串行补跑。");
    return;
  }
  const stages = computeSmartChainStages();
  const { ok, status, data } = await apiJson("/api/jobs", {
    method: "POST",
    body: JSON.stringify({
      slug: state.slug,
      round: state.round,
      stages,
      layout: state.layout,
    }),
  });
  if (!ok) {
    showBanner("error", `启动串行补跑失败 (${status})：${esc(data.message || data.error)}`);
    return;
  }
  clearBanner();
  state.activeJob = data;
  state.jobOffset = 0;
  state.jobLogText = "";
  state.selectedStage = data.current_stage || stages[0];
  renderStageBar();
  renderStageDrawer();
  startJobPolling(data.id);
}

function stopJobPolling() {
  if (state.jobPollTimer) {
    clearInterval(state.jobPollTimer);
    state.jobPollTimer = null;
  }
}

async function pollJobOnce(jobId, refreshOnFinish = false) {
  const prevStage = state.activeJob?.current_stage || state.activeJob?.stage;
  const { ok, data } = await apiJson(`/api/jobs/${encodeURIComponent(jobId)}?offset=${state.jobOffset}`);
  if (!ok) return;
  state.activeJob = data;
  if (data.log_chunk) {
    state.jobLogText += data.log_chunk;
    state.jobOffset = data.next_offset;
  }
  if (data.current_stage && state.selectedStage === prevStage) {
    state.selectedStage = data.current_stage;
  }
  renderStageBar();
  renderStageDrawer();

  if (data.status !== "running") {
    stopJobPolling();
    if (refreshOnFinish && !state.dirty) {
      const keepJob = state.activeJob;
      const keepLog = state.jobLogText;
      const keepStage = state.selectedStage;
      const base = `/api/fights/${encodeURIComponent(state.slug)}/rounds/${state.round}`;
      const [listRes, detRes, inspRes] = await Promise.all([
        apiJson(`/api/fights?layout=${encodeURIComponent(state.layout)}`),
        apiJson(`${base}?layout=${encodeURIComponent(state.layout)}`),
        apiJson(`${base}/inspection`),
      ]);
      if (listRes.ok) {
        state.fights = listRes.data.fights || [];
        renderRoundMatrix();
      }
      if (inspRes.ok) {
        state.inspection = inspRes.data;
        renderInspection();
        populateSlow8xPicker();
      }
      if (detRes.ok && !state.dirty) {
        applyDetail(detRes.data, true);
      }
      state.activeJob = keepJob;
      state.jobLogText = keepLog;
      state.selectedStage = keepStage;
      renderStageBar();
      renderStageDrawer();
      updateTabBadges();
    }
  }
}

function startJobPolling(jobId) {
  stopJobPolling();
  pollJobOnce(jobId, true);
  state.jobPollTimer = setInterval(() => pollJobOnce(jobId, true), 700);
}

/* ---------- Timeline & Playhead Sync ---------- */

function renderTimeline() {
  const tl = state.detail && state.detail.timeline;
  const track = $("tlTrack");
  const meta = $("tlMeta");
  const info = $("tlInfo");
  if (!tl) {
    track.innerHTML = `<div id="tlPlayhead" class="tl-playhead" aria-hidden="true"></div>`;
    meta.innerHTML = "";
    info.textContent = "";
    return;
  }
  const dur = Math.max(0.1, tl.duration);
  const pct = (t) => Math.max(0, Math.min(100, ((t - tl.start) / dur) * 100));
  info.textContent = `${fmtSec(tl.start)} – ${fmtSec(tl.end)} (${dur.toFixed(1)}s)`;
  meta.innerHTML = `<span>${fmtSec(tl.start)}</span><span>${fmtSec(tl.start + dur / 2)}</span><span>${fmtSec(tl.end)}</span>`;

  let html = "";
  for (const seg of tl.live_segments || []) {
    const left = pct(seg.start);
    const width = Math.max(0.5, pct(seg.end) - left);
    html += `<div class="tl-seg" style="left:${left}%;width:${width}%;" title="原速段 ${seg.seg_index}: ${seg.start.toFixed(1)}s–${seg.end.toFixed(1)}s"></div>`;
  }
  for (const c of tl.commentary || []) {
    const left = pct(c.start);
    const width = Math.max(0.8, (c.duration / dur) * 100);
    html += `<div class="tl-comm ${c.overflow ? "overflow" : ""}" data-key="${esc(c.key)}" style="left:${left}%;width:${width}%;" title="${esc(c.key)} @ ${c.start.toFixed(1)}s (${c.duration}s)${c.overflow ? " [溢出]" : ""}"></div>`;
  }
  for (const m of tl.moments || []) {
    const left = pct(m.trigger_t);
    html += `<div class="tl-moment" data-moment="${m.index}" style="left:${left}%;" title="精讲 ${m.index}: ${esc(m.title)} (${m.start.toFixed(1)}s–${m.end.toFixed(1)}s)"></div>`;
  }
  html += `<div id="tlPlayhead" class="tl-playhead" aria-hidden="true"></div>`;
  track.innerHTML = html;
  updateTimelinePlayhead();
}

function updateTimelinePlayhead() {
  const head = $("tlPlayhead");
  const tl = state.detail && state.detail.timeline;
  const media = state.detail && state.detail.media;
  const player = $("videoPlayer");
  if (!head || !tl || !media || state.videoMode !== "source" || !player || !player.src) {
    if (head) head.classList.remove("show");
    return;
  }
  const srcTime = (player.currentTime || 0) + (media.source_time_offset || 0);
  const ratio = (srcTime - tl.start) / Math.max(0.1, tl.duration);
  if (ratio < 0 || ratio > 1) {
    head.classList.remove("show");
    return;
  }
  head.style.left = `${(ratio * 100).toFixed(3)}%`;
  head.classList.add("show");
}

/* ---------- Draft Editing & Fast /preview ---------- */

function getByPath(obj, path) {
  let cur = obj;
  for (const k of path) {
    if (cur == null) return undefined;
    cur = cur[k];
  }
  return cur;
}

function syncJsonArea() {
  if (state.draftAnalysis) {
    $("rawJsonArea").value = JSON.stringify(state.draftAnalysis, null, 2);
  }
}

function setLineFieldInDraft(path, field, value) {
  if (!state.draftAnalysis) return;
  if (path.length === 1) {
    state.draftAnalysis[path[0]] = value;
  } else if (path[path.length - 1] === "narration") {
    const parent = getByPath(state.draftAnalysis, path.slice(0, -1));
    if (parent) parent.narration = value;
  } else {
    const target = getByPath(state.draftAnalysis, path);
    if (target) target[field] = value;
  }
  syncJsonArea();
  setDirty(true);
  schedulePreview();
}

function setBeatFieldInDraft(path, field, rawVal) {
  if (!state.draftAnalysis) return;
  const target = getByPath(state.draftAnalysis, path);
  if (!target) return;

  if (field === "mode") {
    target.mode = rawVal;
    if (rawVal !== "freeze" && (target.end == null || target.end <= target.start)) {
      target.end = Number((Number(target.start || 0) + 0.6).toFixed(2));
    }
  } else if (field === "start") {
    const num = parseFloat(rawVal);
    if (Number.isNaN(num)) return;
    target.start = num;
  } else if (field === "end") {
    if (String(rawVal).trim() === "") {
      target.end = null;
    } else {
      const num = parseFloat(rawVal);
      if (Number.isNaN(num)) return;
      target.end = num;
    }
  } else if (field === "actor") {
    target.actor = String(rawVal).trim() || null;
  } else if (field === "hand" || field === "power_level") {
    target[field] = rawVal || null;
  } else if (field === "torso_view" || field === "stationary_guard_hand") {
    target[field] = rawVal || "unknown";
  } else if (field === "hand_verified") {
    target.hand_verified = rawVal === "true" ? true : rawVal === "false" ? false : null;
  }

  syncJsonArea();
  setDirty(true);
  schedulePreview();
}

function schedulePreview() {
  if (state.previewTimer) clearTimeout(state.previewTimer);
  state.previewTimer = setTimeout(runPreview, 320);
}

async function runPreview() {
  if (!state.draftAnalysis) return;
  const seq = ++state.previewSeq;
  const { ok, data } = await apiJson(
    `/api/fights/${encodeURIComponent(state.slug)}/rounds/${state.round}/preview?layout=${encodeURIComponent(state.layout)}`,
    { method: "POST", body: JSON.stringify({ analysis: state.draftAnalysis }) }
  );
  if (seq !== state.previewSeq) return;
  if (!ok) {
    showBanner("error", `草稿预检失败：${esc(data.message || data.error)}`);
    return;
  }

  // Capture focus before re-rendering lines
  const active = document.activeElement;
  const focusedKey = active?.dataset?.key;
  const focusedField = active?.dataset?.field;
  const focusedMeta = active?.dataset?.metaField;
  const selStart = active?.selectionStart;
  const selEnd = active?.selectionEnd;

  state.detail.stages = data.stages;
  state.detail.timeline = data.timeline;
  state.detail.lines = data.lines;

  renderStageBar();
  renderStageDrawer();
  renderTimeline();
  renderLines();
  updateTabBadges();

  // Restore focus cleanly without interrupting typing
  if (focusedMeta) {
    const el = document.querySelector(`[data-meta-field="${CSS.escape(focusedMeta)}"]`);
    if (el && el !== document.activeElement) {
      el.focus();
      if (typeof selStart === "number" && el.setSelectionRange) {
        try { el.setSelectionRange(selStart, selEnd); } catch (_) {}
      }
    }
  } else if (focusedKey && focusedField) {
    const el = document.querySelector(`[data-key="${CSS.escape(focusedKey)}"][data-field="${CSS.escape(focusedField)}"]`);
    if (el) {
      el.focus();
      if (typeof selStart === "number" && el.setSelectionRange) {
        try { el.setSelectionRange(selStart, selEnd); } catch (_) {}
      }
    }
  }
}

/* ---------- Panel Renderers ---------- */

function renderCommentary() {
  $("commentaryPanel").innerHTML = renderCommentaryPanel(state.commentary, {
    vttQuery: state.vttQuery,
  });
}

function renderInspection() {
  $("inspectionPanel").innerHTML = renderInspectionPanel(state.inspection, {
    activeFrameGroup: state.activeFrameGroup,
    playingKey: state.playingKey,
  });
}

function renderRoundMetaBox() {
  $("roundMetaBox").innerHTML = renderRoundMeta(state.draftAnalysis, {
    open: state.metaOpen,
  });
}

function renderSelectOpts(options, current) {
  const curVal = current == null ? "" : String(current);
  return options.map(([val, lbl]) =>
    `<option value="${esc(val)}" ${curVal === val ? "selected" : ""}>${esc(lbl)}</option>`
  ).join("");
}

function renderLines() {
  const wrap = $("linesPanel");
  const lines = (state.detail && state.detail.lines) || [];
  if (!lines.length) {
    wrap.innerHTML = `<div class="empty-state">当前回合暂无脚本句子。</div>`;
    return;
  }

  const filtered = lines.filter((lv) => {
    if (state.lineFilter === "issues") return (lv.issues && lv.issues.length > 0) || !lv.tts_fresh;
    if (state.lineFilter === "live") return lv.kind === "live" || lv.kind === "intro" || lv.kind === "outro";
    if (state.lineFilter === "moment") return lv.kind === "beat" || lv.kind === "moment";
    return true;
  });

  if (!filtered.length) {
    wrap.innerHTML = `<div class="empty-state">当前筛选条件下无匹配句子。</div>`;
    return;
  }

  wrap.innerHTML = filtered.map((lv) => {
    const hasErr = lv.issues.some((i) => i.severity === "error");
    const hasWarn = !hasErr && lv.issues.length > 0;
    const cls = hasErr ? "has-error" : hasWarn ? "has-warn" : "";
    const modeLabel = lv.beat_mode ? `${KIND_LABELS[lv.kind]}·${lv.beat_mode}` : (KIND_LABELS[lv.kind] || lv.kind);
    const overChars = lv.max_chars != null && lv.chars > lv.max_chars;
    const charTxt = lv.max_chars != null ? `${lv.chars} / ≤${lv.max_chars} 字` : `${lv.chars} 字`;
    const isPlaying = state.playingKey === lv.key;

    const startControl = lv.kind === "live"
      ? `<input class="start-input" type="number" step="0.1" value="${lv.source_start ?? 0}" data-key="${esc(lv.key)}" data-field="start" title="原视频起播秒数">`
      : `<span class="time-lbl">${lv.source_start != null ? fmtSec(lv.source_start) : ""}${lv.source_end != null ? `–${fmtSec(lv.source_end)}` : ""}</span>`;

    const audioHtml = lv.audio
      ? `<button class="ghost-sm" data-action="play-audio" data-key="${esc(lv.key)}" data-url="${esc(lv.audio.url)}">${isPlaying ? "⏹ 停止" : "▶ 试听"}</button>
         <span class="audio-meta">${lv.audio.duration.toFixed(2)}s · ${lv.audio.cps.toFixed(1)}字/s${lv.audio.tail_db != null ? ` · 尾${lv.audio.tail_db.toFixed(0)}dB` : ""}</span>`
      : `<span class="audio-meta">无音频</span>`;

    const audio1xKey = `audio1x_${lv.key}`;
    const quickFactBtns = `
      ${lv.moment_slow8x_url ? `<button class="ghost-sm" data-action="play-slow8x" data-url="${esc(lv.moment_slow8x_url)}" data-label="${esc(lv.moment_title || lv.key)}" title="切换右侧播放器至 0.125x 物理尾迹">尾迹</button>` : ""}
      ${lv.moment_audio_1x_url ? `<button class="ghost-sm" data-action="play-audio1x" data-key="${esc(audio1xKey)}" data-url="${esc(lv.moment_audio_1x_url)}" title="播放 1.0x 现场原声">${state.playingKey === audio1xKey ? "⏹ 原声" : "原声"}</button>` : ""}
    `;

    const seekBtns = `
      ${lv.source_start != null ? `<button class="ghost-sm" data-action="seek-src" data-sec="${lv.source_start}" title="跳到原片对应时刻">原片</button>` : ""}
      ${lv.output_ms != null ? `<button class="ghost-sm" data-action="seek-out" data-ms="${lv.output_ms}" title="跳到成片对应时刻">成片</button>` : ""}
    `;

    let beatMetaRow = "";
    if (lv.kind === "beat") {
      const hvVal = lv.hand_verified === true ? "true" : lv.hand_verified === false ? "false" : "";
      beatMetaRow = `<div class="beat-meta-row">
        <span class="beat-ctrl">
          <select data-key="${esc(lv.key)}" data-field="mode" data-beat-meta="1" title="节拍模式">${renderSelectOpts(MODE_OPTIONS, lv.beat_mode || "slow")}</select>
        </span>
        <span class="beat-ctrl">起<input type="number" step="0.05" value="${lv.source_start ?? ""}" data-key="${esc(lv.key)}" data-field="start" data-beat-meta="1" title="起点秒"></span>
        <span class="beat-ctrl">止<input type="number" step="0.05" value="${lv.source_end ?? ""}" placeholder="-" data-key="${esc(lv.key)}" data-field="end" data-beat-meta="1" title="触点/终点秒"></span>
        <span class="beat-ctrl"><input type="text" value="${esc(lv.actor || "")}" placeholder="执行方" data-key="${esc(lv.key)}" data-field="actor" data-beat-meta="1" title="执行方"></span>
        <span class="beat-ctrl"><select data-key="${esc(lv.key)}" data-field="hand" data-beat-meta="1" title="出拳手别">${renderSelectOpts(HAND_OPTIONS, lv.hand)}</select></span>
        <span class="beat-ctrl"><select data-key="${esc(lv.key)}" data-field="power_level" data-beat-meta="1" title="发力等级">${renderSelectOpts(POWER_OPTIONS, lv.power_level)}</select></span>
        <span class="beat-ctrl"><select data-key="${esc(lv.key)}" data-field="torso_view" data-beat-meta="1" title="躯干朝向">${renderSelectOpts(TORSO_OPTIONS, lv.torso_view || "unknown")}</select></span>
        <span class="beat-ctrl"><select data-key="${esc(lv.key)}" data-field="stationary_guard_hand" data-beat-meta="1" title="静止护头手">${renderSelectOpts(GUARD_OPTIONS, lv.stationary_guard_hand || "unknown")}</select></span>
        <span class="beat-ctrl"><select data-key="${esc(lv.key)}" data-field="hand_verified" data-beat-meta="1" title="手性逐帧核验">${renderSelectOpts(HAND_VERIFIED_OPTIONS, hvVal)}</select></span>
      </div>`;
    }

    let physicsStrip = "";
    if (lv.physics) {
      const ph = lv.physics;
      const dwellCls = Number(ph.contact_dwell_ms || 0) >= 200 ? "warn" : "";
      physicsStrip = `<div class="physics-strip">
        <span class="phys-pill">速 ${Number(ph.peak_motion_speed ?? 0).toFixed(0)}</span>
        <span class="phys-pill ${dwellCls}">驻 ${ph.contact_dwell_ms ?? 0}ms</span>
        <span class="phys-pill">音 ${Number(ph.impact_transient_db ?? 0).toFixed(1)}dB</span>
        <span class="phys-pill suggest">建议 ${esc(ph.suggested_power_level || "-")}</span>
        ${ph.dominant_hand && ph.dominant_hand !== "unknown" ? `<span class="phys-pill">主导手 ${esc(ph.dominant_hand)}</span>` : ""}
        ${ph.dwell_conflict ? `<span class="phys-pill conflict">⚠ 驻留/拳重冲突</span>` : ""}
        ${ph.hand_conflict ? `<span class="phys-pill conflict">⚠ 手性冲突 (${esc(lv.hand)} vs ${esc(ph.dominant_hand)})</span>` : ""}
      </div>`;
    }

    const issuesHtml = lv.issues.length
      ? `<div class="line-issues">${lv.issues.map((i) =>
          `<div class="mini-issue ${esc(i.severity)}"><b>${esc(i.code)}</b> ${esc(i.message)}${i.suggestion ? ` → ${esc(i.suggestion)}` : ""}</div>`
        ).join("")}</div>`
      : "";

    return `<div class="line-card ${cls}" id="line-${esc(lv.key)}">
      <div class="line-top">
        <span class="key-tag">${esc(lv.key)}</span>
        <span class="kind-tag">${esc(modeLabel)}</span>
        ${lv.moment_title ? `<span style="font-size:12px;color:#d0dcf0;">${esc(lv.moment_title)}</span>` : ""}
        ${!lv.tts_fresh ? `<span class="stale-tag">配音过期</span>` : ""}
        ${startControl}
        <span class="char-count ${overChars ? "over" : ""}">${charTxt}</span>
        <span class="spacer"></span>
        ${audioHtml}
        ${quickFactBtns}
        ${seekBtns}
      </div>
      ${beatMetaRow}
      ${physicsStrip}
      <textarea class="line-text" data-key="${esc(lv.key)}" data-field="text" rows="2">${esc(lv.text)}</textarea>
      ${issuesHtml}
    </div>`;
  }).join("");
}

function focusLine(key, alsoSeek = false) {
  if (!key) return false;
  if (state.activeTab !== "lines") switchTab("lines");
  let el = $(`line-${key}`);
  if (!el && state.lineFilter !== "all") {
    state.lineFilter = "all";
    document.querySelectorAll(".filter-pill").forEach((x) => x.classList.toggle("active", x.dataset.filter === "all"));
    renderLines();
    el = $(`line-${key}`);
  }
  if (!el) return false;
  state.issueCursorKey = key;
  el.scrollIntoView({ behavior: "smooth", block: "center" });
  el.classList.add("highlight");
  setTimeout(() => el.classList.remove("highlight"), 1500);
  if (alsoSeek && state.detail) {
    const lv = state.detail.lines.find((x) => x.key === key);
    if (lv) {
      if (state.videoMode === "output" && lv.output_ms != null) {
        seekVideo("output", lv.output_ms / 1000);
      } else if (lv.source_start != null) {
        seekVideo("source", lv.source_start);
      }
    }
  }
  return true;
}

function jumpIssueLine(direction) {
  const lines = (state.detail && state.detail.lines) || [];
  const issueLines = lines.filter((lv) => (lv.issues && lv.issues.length > 0) || !lv.tts_fresh);
  if (!issueLines.length) {
    showBanner("info", "当前回合没有告警或过期句子。");
    return;
  }
  const curIdx = issueLines.findIndex((lv) => lv.key === state.issueCursorKey);
  let nextIdx;
  if (curIdx === -1) {
    nextIdx = direction > 0 ? 0 : issueLines.length - 1;
  } else {
    nextIdx = (curIdx + direction + issueLines.length) % issueLines.length;
  }
  focusLine(issueLines[nextIdx].key, true);
}

/* ---------- Commentary Quote -> Append CommentaryLine ---------- */

async function quoteNoteToCommentary(noteIdx) {
  const notes = state.commentary?.notes || [];
  const note = notes[noteIdx];
  if (!note) return;
  if (!state.draftAnalysis) {
    showBanner("error", "当前回合尚未创建 analysis.json，无法追加伴随解说。");
    return;
  }

  const rStart = Number(state.draftAnalysis.start ?? 0);
  const rEnd = Number(state.draftAnalysis.end ?? rStart + 180);
  let targetStart = Number(((rStart + rEnd) / 2).toFixed(1));

  const player = $("videoPlayer");
  const media = state.detail?.media;
  if (state.videoMode === "source" && player && player.src && player.currentTime > 0 && media) {
    const curSrc = player.currentTime + (media.source_time_offset || 0);
    if (curSrc >= rStart && curSrc <= rEnd) {
      targetStart = Number(curSrc.toFixed(1));
    }
  } else if (note.can_seek_source && typeof note.t === "number" && note.t >= rStart && note.t <= rEnd) {
    targetStart = Number(note.t.toFixed(1));
  }

  const text = String(note.chinese_chat_angle || note.raw_gist || "").trim();
  if (!text) return;

  if (!Array.isArray(state.draftAnalysis.commentary)) {
    state.draftAnalysis.commentary = [];
  }
  const entry = { start: targetStart, text };
  // Insert in sorted start order so live_XX stays chronological
  let insertIdx = state.draftAnalysis.commentary.findIndex((c) => Number(c.start) > targetStart);
  if (insertIdx === -1) insertIdx = state.draftAnalysis.commentary.length;
  state.draftAnalysis.commentary.splice(insertIdx, 0, entry);

  const newKey = `live_${String(insertIdx + 1).padStart(2, "0")}`;
  syncJsonArea();
  setDirty(true);
  switchTab("lines");
  state.lineFilter = "all";
  document.querySelectorAll(".filter-pill").forEach((x) => x.classList.toggle("active", x.dataset.filter === "all"));

  await runPreview();
  focusLine(newKey, false);
  const ta = document.querySelector(`textarea[data-key="${CSS.escape(newKey)}"][data-field="text"]`);
  if (ta) ta.focus();
}

/* ---------- Audio & 3-Mode Video Player ---------- */

function toggleAudio(key, url) {
  const player = $("audioPlayer");
  if (state.playingKey === key && !player.paused) {
    player.pause();
    state.playingKey = null;
    renderLines();
    renderInspection();
    return;
  }
  state.playingKey = key;
  player.src = url;
  player.play().catch(() => {});
  renderLines();
  renderInspection();
}

function populateSlow8xPicker() {
  const sel = $("slow8xSelect");
  const moments = (state.inspection?.moments || []).filter((m) => m.slow8x_url);
  if (!moments.length) {
    sel.innerHTML = `<option value="">暂无 0.125x 物理尾迹视频（请先运行 facts）</option>`;
    return;
  }
  sel.innerHTML = moments.map((m) =>
    `<option value="${esc(m.slow8x_url)}">M${String(m.index).padStart(2, "0")} ${esc(m.title)} (${fmtSec(m.start)}–${fmtSec(m.end)})</option>`
  ).join("");
  if (state.slow8xUrl && moments.some((m) => m.slow8x_url === state.slow8xUrl)) {
    sel.value = state.slow8xUrl;
  } else {
    state.slow8xUrl = moments[0].slow8x_url;
    state.slow8xLabel = `M${String(moments[0].index).padStart(2, "0")} ${moments[0].title}`;
  }
}

function openSlow8x(url, label) {
  state.videoMode = "slow8x";
  state.slow8xUrl = url;
  state.slow8xLabel = label || "0.125x 物理尾迹";
  const sel = $("slow8xSelect");
  if (sel && Array.from(sel.options).some((o) => o.value === url)) {
    sel.value = url;
  }
  renderVideo(true);
  const player = $("videoPlayer");
  player.play().catch(() => {});
}

function renderVideo(forceReload = false) {
  const media = state.detail && state.detail.media;
  const player = $("videoPlayer");
  const status = $("videoStatus");
  $("modeSourceBtn").classList.toggle("active", state.videoMode === "source");
  $("modeOutputBtn").classList.toggle("active", state.videoMode === "output");
  $("modeSlow8xBtn").classList.toggle("active", state.videoMode === "slow8x");
  $("slow8xPickerRow").style.display = state.videoMode === "slow8x" ? "flex" : "none";

  let url = null;
  let statusTxt = "";

  if (state.videoMode === "slow8x") {
    const sel = $("slow8xSelect");
    url = state.slow8xUrl || (sel && sel.value) || null;
    if (!url) {
      player.removeAttribute("src");
      player.load();
      status.textContent = "暂无 0.125x 物理尾迹视频，请先运行 facts 阶段。";
      updateTimelinePlayhead();
      return;
    }
    statusTxt = `0.125x 物理尾迹：${state.slow8xLabel || url.split("/").pop()}`;
  } else {
    if (!media) {
      status.textContent = "无媒体信息";
      updateTimelinePlayhead();
      return;
    }
    url = state.videoMode === "output" ? media.output_video_url : media.source_video_url;
    if (!url) {
      player.removeAttribute("src");
      player.load();
      status.textContent = state.videoMode === "output" ? "尚未渲染成片" : "未找到回合原片";
      updateTimelinePlayhead();
      return;
    }
    if (state.videoMode === "output") {
      statusTxt = media.render_fresh ? "成片（与当前脚本一致）" : "成片（已过期，重新渲染后可精确跳转）";
    } else {
      statusTxt = `原片（time_offset = ${media.source_time_offset}s）`;
    }
  }

  const fullUrl = new URL(url, window.location.origin).href;
  if (forceReload || player.src !== fullUrl) {
    player.src = url;
  }
  status.textContent = statusTxt;
  updateTimelinePlayhead();
}

function seekVideo(mode, sec) {
  const media = state.detail && state.detail.media;
  if (!media) return;
  let targetSec = sec;
  if (mode === "source") {
    targetSec = Math.max(0, sec - (media.source_time_offset || 0));
  }
  const needSwitch = state.videoMode !== mode;
  state.videoMode = mode;
  renderVideo(false);
  const player = $("videoPlayer");
  const applySeek = () => {
    player.currentTime = targetSec;
    $("videoStatus").textContent = `${mode === "output" ? "成片" : "原片"}已跳转至 ${fmtSec(targetSec)} (${targetSec.toFixed(2)}s)`;
    updateTimelinePlayhead();
  };
  if (needSwitch || player.readyState < 1) {
    player.addEventListener("loadedmetadata", applySeek, { once: true });
  } else {
    applySeek();
  }
}

/* ---------- Tabbed Frame Gallery & Lightbox ---------- */

function renderGallery() {
  const grid = $("galleryGrid");
  const g = state.detail && state.detail.gallery;
  const buckets = {
    audit_frames: (g && g.audit_frames) || [],
    sync_sheets: (g && g.sync_sheets) || [],
    ruler_frames: (g && g.ruler_frames) || [],
  };

  for (const [k, list] of Object.entries(buckets)) {
    const badge = $(`gcount-${k}`);
    if (badge) badge.textContent = list.length ? String(list.length) : "";
  }

  document.querySelectorAll(".gtab-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.gtab === state.galleryTab);
  });

  const items = buckets[state.galleryTab] || [];
  $("galleryCount").textContent = `${items.length} 张`;
  if (!items.length) {
    const emptyHint = state.galleryTab === "ruler_frames"
      ? "暂无标尺帧（cache/frames/rulers）。"
      : "暂无该类帧图，执行 audit 后生成。";
    grid.innerHTML = `<div class="muted-lbl" style="grid-column:1/-1;">${emptyHint}</div>`;
    return;
  }
  grid.innerHTML = items.map((it, idx) => `
    <div class="thumb" data-action="open-gallery-frame" data-idx="${idx}">
      <img src="${esc(it.url)}" alt="${esc(it.name)}" loading="lazy">
      <div class="thumb-cap" title="${esc(it.name)}">${esc(it.name)}</div>
    </div>
  `).join("");
}

function openLightbox(items, index) {
  if (!items || !items.length) return;
  state.modalItems = items;
  state.modalIndex = Math.max(0, Math.min(index, items.length - 1));
  renderLightbox();
  $("imgModal").classList.add("open");
}

function renderLightbox() {
  const item = state.modalItems[state.modalIndex];
  if (!item) return;
  $("modalImg").src = item.url;
  $("modalImg").alt = item.name || "";
  $("modalCap").textContent = item.name || "";
  $("modalCounter").textContent = `${state.modalIndex + 1} / ${state.modalItems.length}`;
  $("modalPrevBtn").disabled = state.modalItems.length <= 1;
  $("modalNextBtn").disabled = state.modalItems.length <= 1;
}

function stepLightbox(delta) {
  if (!state.modalItems.length) return;
  state.modalIndex = (state.modalIndex + delta + state.modalItems.length) % state.modalItems.length;
  renderLightbox();
}

function closeLightbox() {
  $("imgModal").classList.remove("open");
}

/* ---------- Review & Save ---------- */

function renderReview() {
  const box = $("reviewExisting");
  const rev = state.detail && state.detail.review;
  const st = state.detail && state.detail.stages.find((s) => s.stage === "review");
  if (!rev) {
    box.textContent = st ? st.summary : "暂无审核记录";
    return;
  }
  box.innerHTML = `审核者：<b>${esc(rev.reviewer || "-")}</b> · 实听：${rev.audio_listened ? "✓" : "✗"} · 目检：${rev.visual_reviewed ? "✓" : "✗"}<br>
    时间：${esc(rev.reviewed_at || "-")}${st && st.status === "stale" ? `<br><span style="color:#ffb84d;">⚠ ${esc(st.summary)}</span>` : ""}`;
}

async function saveAnalysis() {
  if (!state.draftAnalysis) return;
  clearBanner();
  const { ok, status, data } = await apiJson(
    `/api/fights/${encodeURIComponent(state.slug)}/rounds/${state.round}/analysis?layout=${encodeURIComponent(state.layout)}`,
    {
      method: "PUT",
      body: JSON.stringify({
        analysis: state.draftAnalysis,
        expected_sha256: state.loadedSha,
      }),
    }
  );
  if (status === 409) {
    showBanner(
      "error",
      `<span><b>保存冲突 (409)：</b>${esc(data.message || "磁盘上的 analysis.json 已被外部修改")}</span>
       <span class="spacer"></span>
       <button id="reloadAfterConflictBtn" class="danger">重新加载磁盘版本</button>`
    );
    $("reloadAfterConflictBtn").addEventListener("click", () => loadRound(state.slug, state.round));
    return;
  }
  if (!ok) {
    showBanner("error", `保存失败 (${status})：${esc(data.message || JSON.stringify(data.details || data))}`);
    return;
  }
  applyDetail(data, true);
  showBanner("ok", "脚本已保存，各阶段状态已基于最新内容指纹重算。");

  // Refresh fights matrix & inspection in background so beat edits reflect in inspection too
  const [listRes, inspRes] = await Promise.all([
    apiJson(`/api/fights?layout=${encodeURIComponent(state.layout)}`),
    apiJson(`/api/fights/${encodeURIComponent(state.slug)}/rounds/${state.round}/inspection`),
  ]);
  if (listRes.ok) {
    state.fights = listRes.data.fights || [];
    renderRoundMatrix();
  }
  if (inspRes.ok) {
    state.inspection = inspRes.data;
    renderInspection();
    populateSlow8xPicker();
    updateTabBadges();
  }
}

/* ---------- Tabs ---------- */

function renderPerception() {
  const el = $("perceptionPanel");
  if (!el) return;
  el.innerHTML = renderPerceptionPanel(state.perception, {
    round: state.round,
    filter: state.perceptionFilter,
    dirty: state.perceptionDirty,
  });
  const badge = $("badge-perception");
  if (badge && state.perception && state.perception.summary) {
    badge.textContent = `${state.perception.summary.verified}/${state.perception.summary.total}`;
  }
}

function switchTab(tab) {
  state.activeTab = tab;
  document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === tab));
  $("dossierPanel").style.display = tab === "dossier" ? "block" : "none";
  $("commentaryPanel").style.display = tab === "commentary" ? "block" : "none";
  $("inspectionPanel").style.display = tab === "inspection" ? "block" : "none";
  if ($("perceptionPanel")) $("perceptionPanel").style.display = tab === "perception" ? "block" : "none";
  $("linesPanelWrap").style.display = tab === "lines" ? "block" : "none";
  $("jsonPanel").style.display = tab === "json" ? "block" : "none";
  $("lineFilters").style.display = tab === "lines" ? "flex" : "none";
  if (tab === "json" && state.draftAnalysis) {
    syncJsonArea();
  }
  if (tab === "perception") {
    renderPerception();
  }
}

/* ---------- Event Bindings & Delegation ---------- */

$("fightSelect").addEventListener("change", () => {
  if (state.dirty && !confirm("当前有未保存修改，切换比赛将丢弃修改，确定继续？")) {
    $("fightSelect").value = state.slug;
    return;
  }
  state.slug = $("fightSelect").value;
  state.round = null;
  state.selectedStage = null;
  loadFights(true, true);
});

$("layoutSelect").addEventListener("change", () => {
  if (state.dirty && !confirm("当前有未保存修改，切换画幅将丢弃修改，确定继续？")) {
    $("layoutSelect").value = state.layout;
    return;
  }
  state.layout = $("layoutSelect").value;
  loadFights(true);
});

$("refreshBtn").addEventListener("click", () => {
  if (state.dirty && !confirm("当前有未保存修改，刷新将丢弃未保存内容，确定继续？")) return;
  loadFights(true, true);
});

$("saveBtn").addEventListener("click", saveAnalysis);

$("roundMatrix").addEventListener("click", (e) => {
  const pill = e.target.closest(".round-pill");
  if (!pill) return;
  const r = Number(pill.dataset.round);
  if (r === state.round) return;
  if (state.dirty && !confirm("当前有未保存修改，切换回合将丢弃修改，确定继续？")) return;
  state.round = r;
  state.selectedStage = null;
  renderRoundMatrix();
  loadRound(state.slug, state.round);
});

$("stageBar").addEventListener("click", (e) => {
  const chip = e.target.closest(".stage-chip");
  if (!chip) return;
  const st = chip.dataset.stage;
  state.selectedStage = state.selectedStage === st ? null : st;
  renderStageBar();
  renderStageDrawer();
});

$("chainRunBtn").addEventListener("click", startChainJob);

$("tlTrack").addEventListener("click", (e) => {
  const comm = e.target.closest(".tl-comm");
  if (comm) {
    focusLine(comm.dataset.key, true);
    return;
  }
  const mom = e.target.closest(".tl-moment");
  if (mom) {
    const idx = String(mom.dataset.moment).padStart(2, "0");
    focusLine(`moment_${idx}_b01`, true) || focusLine(`moment_${idx}`, true);
    return;
  }
  const tl = state.detail?.timeline;
  if (tl) {
    const rect = $("tlTrack").getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
    seekVideo("source", tl.start + ratio * tl.duration);
  }
});

document.querySelectorAll(".tab-btn").forEach((b) => {
  b.addEventListener("click", () => switchTab(b.dataset.tab));
});

document.querySelectorAll(".filter-pill").forEach((b) => {
  b.addEventListener("click", () => {
    state.lineFilter = b.dataset.filter;
    document.querySelectorAll(".filter-pill").forEach((x) => x.classList.toggle("active", x === b));
    renderLines();
  });
});

// Dossier delegation
$("dossierPanel").addEventListener("click", async (e) => {
  const btn = e.target.closest("[data-action]");
  if (!btn) return;
  const action = btn.dataset.action;
  if (action === "copy-hook") {
    const idx = Number(btn.dataset.hookIdx);
    const txt = state.dossier?.chat_hooks?.[idx];
    if (!txt) return;
    try {
      await navigator.clipboard.writeText(txt);
      const orig = btn.textContent;
      btn.textContent = "已复制 ✓";
      setTimeout(() => { btn.textContent = orig; }, 1200);
    } catch (_) {
      showBanner("info", "浏览器剪贴板受限，请手动复制该钩子文案。");
    }
  } else if (action === "open-ref") {
    openReferenceDoc(btn.dataset.url, btn.dataset.path);
  }
});

// Commentary delegation
$("commentaryPanel").addEventListener("click", (e) => {
  const btn = e.target.closest("[data-action]");
  if (!btn) return;
  const action = btn.dataset.action;
  if (action === "seek-note" && !btn.disabled) {
    const sec = parseFloat(btn.dataset.sec);
    if (!Number.isNaN(sec)) seekVideo("source", sec);
  } else if (action === "quote-note") {
    quoteNoteToCommentary(Number(btn.dataset.noteIdx));
  }
});

$("commentaryPanel").addEventListener("input", (e) => {
  if (e.target && e.target.id === "vttSearchInput") {
    const val = e.target.value;
    const pos = e.target.selectionStart;
    state.vttQuery = val;
    renderCommentary();
    const inp = $("vttSearchInput");
    if (inp) {
      inp.focus();
      if (typeof pos === "number") inp.setSelectionRange(pos, pos);
    }
  }
});

// Inspection delegation
$("inspectionPanel").addEventListener("click", (e) => {
  const target = e.target.closest("[data-action]");
  if (!target) return;
  const action = target.dataset.action;
  if (action === "play-slow8x") {
    openSlow8x(target.dataset.url, target.dataset.label);
  } else if (action === "play-audio1x") {
    toggleAudio(target.dataset.key, target.dataset.url);
  } else if (action === "seek-src") {
    const sec = parseFloat(target.dataset.sec);
    if (!Number.isNaN(sec)) seekVideo("source", sec);
  } else if (action === "edit-beat") {
    focusLine(target.dataset.key, true);
  } else if (action === "select-frame-group") {
    state.activeFrameGroup = target.dataset.group;
    renderInspection();
  } else if (action === "open-insp-frame") {
    const grp = (state.inspection?.frame_groups || []).find((g) => g.group === target.dataset.group);
    if (grp && grp.frames) {
      openLightbox(grp.frames, Number(target.dataset.idx));
    }
  }
});

// Round Meta collapsible editor delegation
$("roundMetaBox").addEventListener("toggle", (e) => {
  if (e.target && e.target.id === "roundMetaDetails") {
    state.metaOpen = e.target.open;
  }
}, true);

$("roundMetaBox").addEventListener("input", (e) => {
  const field = e.target?.dataset?.metaField;
  if (!field || !state.draftAnalysis) return;
  if (field === "lessons") {
    state.draftAnalysis.lessons = e.target.value
      .split("\n")
      .map((s) => s.trim())
      .filter(Boolean);
  } else {
    state.draftAnalysis[field] = e.target.value;
  }
  const prevEl = $("roundMetaBox").querySelector(".meta-summary-preview");
  if (prevEl) {
    prevEl.textContent = state.draftAnalysis.round_theme || state.draftAnalysis.summary || "点击展开编辑回合战术摘要";
  }
  syncJsonArea();
  setDirty(true);
  schedulePreview();
});

// Lines panel delegation (text, live start, beat metadata, audio, seek, slow8x)
$("linesPanel").addEventListener("input", (e) => {
  const el = e.target;
  if (!el || !el.dataset || !el.dataset.key) return;
  const lv = (state.detail?.lines || []).find((x) => x.key === el.dataset.key);
  if (!lv) return;
  if (el.dataset.field === "text") {
    setLineFieldInDraft(lv.path, "text", el.value);
  } else if (el.dataset.beatMeta === "1" && el.tagName === "INPUT" && el.type === "text") {
    setBeatFieldInDraft(lv.path, el.dataset.field, el.value);
  }
});

$("linesPanel").addEventListener("change", (e) => {
  const el = e.target;
  if (!el || !el.dataset || !el.dataset.key) return;
  const lv = (state.detail?.lines || []).find((x) => x.key === el.dataset.key);
  if (!lv) return;
  if (el.dataset.beatMeta === "1") {
    setBeatFieldInDraft(lv.path, el.dataset.field, el.value);
  } else if (el.dataset.field === "start") {
    const val = parseFloat(el.value);
    if (!Number.isNaN(val)) setLineFieldInDraft(lv.path, "start", val);
  }
});

$("linesPanel").addEventListener("click", (e) => {
  const btn = e.target.closest("[data-action]");
  if (!btn) return;
  const action = btn.dataset.action;
  if (action === "play-audio" || action === "play-audio1x") {
    toggleAudio(btn.dataset.key, btn.dataset.url);
  } else if (action === "seek-src") {
    seekVideo("source", parseFloat(btn.dataset.sec));
  } else if (action === "seek-out") {
    seekVideo("output", parseInt(btn.dataset.ms, 10) / 1000);
  } else if (action === "play-slow8x") {
    openSlow8x(btn.dataset.url, btn.dataset.label);
  }
});

if ($("perceptionPanel")) {
  $("perceptionPanel").addEventListener("change", (e) => {
    const el = e.target;
    if (!el || !el.dataset || !el.dataset.pfield || !state.perception?.perception) return;
    const idx = parseInt(el.dataset.idx, 10);
    const ev = state.perception.perception.events[idx];
    if (!ev) return;
    ev[el.dataset.pfield] = el.value;
    ev.source = "human";
    ev.human_verified = true;
    state.perceptionDirty = true;
    state.perception.summary.verified = state.perception.perception.events.filter((x) => x.human_verified).length;
    state.perception.summary.unverified = state.perception.perception.events.length - state.perception.summary.verified;
    renderPerception();
  });

  $("perceptionPanel").addEventListener("click", async (e) => {
    const fbtn = e.target.closest("[data-pfilter]");
    if (fbtn) {
      state.perceptionFilter = fbtn.dataset.pfilter;
      renderPerception();
      return;
    }
    const btn = e.target.closest("[data-paction]");
    if (!btn || !state.perception?.perception) return;
    const act = btn.dataset.paction;
    if (act === "seek-slow") {
      const sec = parseFloat(btn.dataset.sec);
      seekVideo("source", sec);
      const vid = $("videoPlayer");
      if (vid) {
        vid.playbackRate = 0.25;
        vid.play().catch(() => {});
      }
    } else if (act === "play-skeleton") {
      openSlow8x(btn.dataset.url, "骨骼与出拳轨迹成片");
    } else if (act === "toggle-verify") {
      const idx = parseInt(btn.dataset.idx, 10);
      const ev = state.perception.perception.events[idx];
      if (!ev) return;
      ev.human_verified = !ev.human_verified;
      if (ev.human_verified) ev.source = "human";
      state.perceptionDirty = true;
      state.perception.summary.verified = state.perception.perception.events.filter((x) => x.human_verified).length;
      state.perception.summary.unverified = state.perception.perception.events.length - state.perception.summary.verified;
      renderPerception();
    } else if (act === "delete-ev") {
      const idx = parseInt(btn.dataset.idx, 10);
      state.perception.perception.events.splice(idx, 1);
      state.perceptionDirty = true;
      state.perception.summary.total = state.perception.perception.events.length;
      state.perception.summary.verified = state.perception.perception.events.filter((x) => x.human_verified).length;
      state.perception.summary.unverified = state.perception.summary.total - state.perception.summary.verified;
      renderPerception();
    } else if (act === "save-perc") {
      const url = `/api/fights/${encodeURIComponent(state.slug)}/rounds/${state.round}/perception`;
      const res = await apiJson(url, {
        method: "PUT",
        body: JSON.stringify({ perception: state.perception.perception }),
      });
      if (res.ok) {
        state.perception = res.data;
        state.perceptionDirty = false;
        showBanner("ok", "感知标注已保存到 perception.json");
        renderPerception();
      } else {
        showBanner("error", `保存失败：${esc(res.data.message || res.data.error)}`);
      }
    } else if (act === "export-eval") {
      const onlyVerified = btn.dataset.onlyVerified === "1";
      const url = `/api/fights/${encodeURIComponent(state.slug)}/rounds/${state.round}/perception/export-eval`;
      const res = await apiJson(url, {
        method: "POST",
        body: JSON.stringify({ split: "dev", only_verified: onlyVerified }),
      });
      if (res.ok) {
        showBanner("ok", `已导出 Eval v2：${esc(res.data.path)}（${res.data.num_events} 拳，hash=${esc(res.data.bundle_hash.slice(0, 12))}）`);
      } else {
        showBanner("error", `导出失败：${esc(res.data.message || res.data.error)}`);
      }
    }
  });
}

// Raw JSON actions
$("formatJsonBtn").addEventListener("click", () => {
  try {
    const parsed = JSON.parse($("rawJsonArea").value);
    $("rawJsonArea").value = JSON.stringify(parsed, null, 2);
    $("jsonErr").textContent = "";
  } catch (e) {
    $("jsonErr").textContent = `JSON 语法错误: ${e.message}`;
  }
});

$("previewJsonBtn").addEventListener("click", () => {
  try {
    state.draftAnalysis = JSON.parse($("rawJsonArea").value);
    $("jsonErr").textContent = "";
    renderRoundMetaBox();
    setDirty(true);
    runPreview();
  } catch (e) {
    $("jsonErr").textContent = `JSON 语法错误: ${e.message}`;
  }
});

$("applyJsonBtn").addEventListener("click", () => {
  try {
    state.draftAnalysis = JSON.parse($("rawJsonArea").value);
    $("jsonErr").textContent = "";
    renderRoundMetaBox();
    setDirty(true);
    saveAnalysis();
  } catch (e) {
    $("jsonErr").textContent = `JSON 语法错误: ${e.message}`;
  }
});

// Video 3-mode switcher & playhead
$("modeSourceBtn").addEventListener("click", () => { state.videoMode = "source"; renderVideo(false); });
$("modeOutputBtn").addEventListener("click", () => { state.videoMode = "output"; renderVideo(false); });
$("modeSlow8xBtn").addEventListener("click", () => { state.videoMode = "slow8x"; renderVideo(false); });

$("slow8xSelect").addEventListener("change", () => {
  const sel = $("slow8xSelect");
  state.slow8xUrl = sel.value || null;
  state.slow8xLabel = sel.selectedOptions[0]?.textContent || "";
  if (state.videoMode === "slow8x") renderVideo(true);
});

$("videoPlayer").addEventListener("timeupdate", updateTimelinePlayhead);
$("videoPlayer").addEventListener("seeked", updateTimelinePlayhead);
$("videoPlayer").addEventListener("loadedmetadata", updateTimelinePlayhead);

$("audioPlayer").addEventListener("ended", () => {
  state.playingKey = null;
  renderLines();
  renderInspection();
});

// Right gallery tabs & lightbox
document.querySelectorAll(".gtab-btn").forEach((b) => {
  b.addEventListener("click", () => {
    state.galleryTab = b.dataset.gtab;
    renderGallery();
  });
});

$("galleryGrid").addEventListener("click", (e) => {
  const thumb = e.target.closest("[data-action='open-gallery-frame']");
  if (!thumb) return;
  const g = state.detail?.gallery || {};
  const items = g[state.galleryTab] || [];
  openLightbox(items, Number(thumb.dataset.idx));
});

$("modalPrevBtn").addEventListener("click", (e) => { e.stopPropagation(); stepLightbox(-1); });
$("modalNextBtn").addEventListener("click", (e) => { e.stopPropagation(); stepLightbox(1); });
$("modalCloseBtn").addEventListener("click", (e) => { e.stopPropagation(); closeLightbox(); });
$("imgModal").addEventListener("click", (e) => {
  if (e.target === $("imgModal")) closeLightbox();
});

// Human review submit
$("submitReviewBtn").addEventListener("click", async () => {
  const reviewer = $("reviewerInput").value.trim();
  const audio_listened = $("chkAudio").checked;
  const visual_reviewed = $("chkVisual").checked;
  if (!reviewer || (!audio_listened && !visual_reviewed)) {
    $("reviewMsg").textContent = "请填写审核者并至少勾选一项";
    return;
  }
  $("submitReviewBtn").disabled = true;
  $("reviewMsg").textContent = "正在登记并重新审计...";
  const { ok, data } = await apiJson(
    `/api/fights/${encodeURIComponent(state.slug)}/rounds/${state.round}/review`,
    {
      method: "POST",
      body: JSON.stringify({ reviewer, audio_listened, visual_reviewed, layout: state.layout }),
    }
  );
  $("submitReviewBtn").disabled = false;
  if (!ok) {
    $("reviewMsg").textContent = `失败：${data.message || data.error}`;
    return;
  }
  $("reviewMsg").textContent = data.ok ? "已登记并通过审计" : "已登记（仍有待处理审计项）";
  if (data.detail) applyDetail(data.detail, false);
  const { ok: listOk, data: listData } = await apiJson(`/api/fights?layout=${encodeURIComponent(state.layout)}`);
  if (listOk) {
    state.fights = listData.fights || [];
    renderRoundMatrix();
  }
});

// Global keyboard shortcuts
document.addEventListener("keydown", (e) => {
  const modalOpen = $("imgModal").classList.contains("open");
  if (modalOpen) {
    if (e.key === "Escape") { e.preventDefault(); closeLightbox(); return; }
    if (e.key === "ArrowLeft") { e.preventDefault(); stepLightbox(-1); return; }
    if (e.key === "ArrowRight") { e.preventDefault(); stepLightbox(1); return; }
  }
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "s") {
    e.preventDefault();
    if (state.dirty && state.draftAnalysis) saveAnalysis();
    return;
  }
  if (e.altKey && !e.metaKey && !e.ctrlKey) {
    const k = e.key.toLowerCase();
    if (k === "j" || e.code === "KeyJ") {
      e.preventDefault();
      jumpIssueLine(1);
    } else if (k === "k" || e.code === "KeyK") {
      e.preventDefault();
      jumpIssueLine(-1);
    }
  }
});

// Initial boot
loadFights(false);
