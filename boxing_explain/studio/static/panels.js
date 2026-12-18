/**
 * Pure rendering helpers for Boxing Studio panels.
 * No global DOM mutation or network side effects.
 */

export function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  }[c]));
}

export function fmtSec(sec) {
  if (sec == null || Number.isNaN(Number(sec))) return "--:--";
  const num = Number(sec);
  const sign = num < 0 ? "-" : "";
  const abs = Math.abs(num);
  const m = Math.floor(abs / 60);
  const s = (abs - m * 60).toFixed(1).padStart(4, "0");
  return `${sign}${String(m).padStart(2, "0")}:${s}`;
}

export function fmtMs(ms) {
  if (ms == null || Number.isNaN(Number(ms))) return "--";
  return fmtSec(Number(ms) / 1000);
}

const NOTE_TYPE_LABELS = {
  stats: "数据统计",
  expert_take: "专家观点",
  punch_call: "出拳解说",
  camp_intel: "阵营情报",
  foreshadowing: "战术伏笔",
};

const POWER_LABELS = {
  feint_post: "feint_post 虚晃/顶架",
  light_probe: "light_probe 轻刺点控",
  crisp_snap: "crisp_snap 冷脆快拳",
  heavy_power: "heavy_power 蹬转重拳",
  defense_move: "defense_move 防守移动",
};

const HAND_LABELS = {
  left: "left 左手",
  right: "right 右手",
  both: "both 双手",
  none: "none 无出拳",
  unknown: "unknown 未知",
};

function fmtSize(bytes) {
  if (bytes == null) return "";
  if (bytes < 1024) return `${bytes} B`;
  return `${(bytes / 1024).toFixed(1)} KB`;
}

function renderSafeLink(raw) {
  const txt = String(raw || "").trim();
  if (/^https?:\/\//i.test(txt)) {
    return `<a href="${esc(txt)}" target="_blank" rel="noopener noreferrer">${esc(txt)}</a>`;
  }
  return esc(txt);
}

/**
 * Compact Fighter Identity Quick-Strip shown below the Round Matrix.
 */
export function renderFighterStrip(dossier) {
  if (!dossier || !Array.isArray(dossier.fighters) || !dossier.fighters.length) {
    return "";
  }
  const chips = dossier.fighters.map((f, idx) => {
    const cls = idx === 0 ? "f0" : "f1";
    const stance = f.stance ? `<span class="fighter-chip-stance">${esc(f.stance)}</span>` : "";
    const app = f.appearance
      ? `<span class="fighter-chip-app" title="${esc(f.appearance)}">外观锚点：${esc(f.appearance)}</span>`
      : `<span class="muted-lbl">未标注外观锚点</span>`;
    return `<div class="fighter-chip ${cls}">
      <span class="fighter-chip-name">${esc(f.name || `选手 ${idx + 1}`)}</span>
      ${stance}
      ${app}
    </div>`;
  }).join("");
  return `<span class="strip-title">选手速览</span>${chips}`;
}

/**
 * Fight Dossier tab panel (context.json + segmentation.json + fight.json + references/*.md).
 */
export function renderDossierPanel(dossier, ui = {}) {
  if (!dossier) {
    return `<div class="empty-state">正在加载比赛档案...</div>`;
  }

  const match = dossier.match || {};
  const meta = dossier.meta || {};
  const fighters = dossier.fighters || [];
  const storylines = dossier.tactical_storylines || [];
  const hooks = dossier.chat_hooks || [];
  const sources = dossier.sources || [];
  const refs = dossier.references || [];
  const errors = dossier.errors || [];

  const errHtml = errors.length
    ? `<div class="limit-callout">档案部分文件读取异常（已降级展示）：${esc(errors.join("；"))}</div>`
    : "";

  const matchItems = [
    ["比赛名称", dossier.title || match.title],
    ["日期", match.date || meta.date],
    ["场馆", match.venue],
    ["量级", match.weight_class || meta.weight_class],
    ["头衔", match.titles],
    ["预定回合", match.scheduled_rounds != null ? `${match.scheduled_rounds} 回合` : null],
    ["赛前赔率", match.pre_fight_odds],
    ["来源频道", meta.uploader],
    ["默认配音", meta.tts_voice],
  ].filter(([, v]) => v != null && String(v).trim() !== "");

  const ytLink = meta.youtube_url
    ? `<a href="${esc(meta.youtube_url)}" target="_blank" rel="noopener noreferrer">↗ YouTube 原片</a>`
    : "";

  const matchCard = `
    <div class="sub-card">
      <div class="sub-title">
        <span>赛事档案</span>
        ${ytLink}
      </div>
      ${matchItems.length
        ? `<div class="match-kv-grid">${matchItems.map(([k, v]) => `
            <div class="kv-item">
              <span class="kv-k">${esc(k)}</span>
              <span class="kv-v">${esc(v)}</span>
            </div>`).join("")}</div>`
        : `<div class="muted-lbl">暂无 context.json / fight.json 赛事字段。</div>`}
    </div>`;

  const fightersHtml = fighters.length
    ? `<div class="tale-grid">${fighters.map((f, idx) => {
        const cls = idx === 0 ? "f0" : "f1";
        const stats = [
          ["架势", f.stance],
          ["年龄", f.age != null ? `${f.age} 岁` : null],
          ["战绩", f.pre_fight_record],
          ["身高", f.height_cm != null ? `${f.height_cm} cm` : null],
          ["臂展", f.reach_cm != null ? `${f.reach_cm} cm` : null],
          ["称重", f.weigh_in_lbs != null ? `${f.weigh_in_lbs} lbs` : null],
        ].filter(([, v]) => v != null && String(v).trim() !== "");

        const bouts = Array.isArray(f.reference_bouts) ? f.reference_bouts : [];
        return `<div class="fighter-card ${cls}">
          <div class="fighter-head">
            <div>
              <div class="fighter-name">${esc(f.name || `选手 ${idx + 1}`)}</div>
              ${f.role ? `<div class="fighter-role">${esc(f.role)}</div>` : ""}
            </div>
          </div>
          ${f.appearance ? `<div class="anchor-pill">视觉锚点：${esc(f.appearance)}</div>` : ""}
          ${stats.length
            ? `<div class="tape-stats">${stats.map(([k, v]) => `
                <div class="tape-stat">
                  <div class="tape-stat-k">${esc(k)}</div>
                  <div class="tape-stat-v">${esc(v)}</div>
                </div>`).join("")}</div>`
            : ""}
          ${f.style_summary ? `<p class="style-desc">${esc(f.style_summary)}</p>` : ""}
          ${bouts.length
            ? `<div>
                <div class="kv-k" style="margin-bottom:4px;">参考战绩 / 关键对局</div>
                <ul class="bullet-list">${bouts.map((b) => `<li>${esc(b)}</li>`).join("")}</ul>
              </div>`
            : ""}
        </div>`;
      }).join("")}</div>`
    : `<div class="empty-state">暂无选手档案（缺少 context.json / segmentation.json 选手信息）。</div>`;

  const storylinesCard = storylines.length
    ? `<div class="sub-card">
        <div class="sub-title"><span>核心战术主线</span><span class="muted-lbl">${storylines.length} 条</span></div>
        <ul class="bullet-list">${storylines.map((s) => `<li>${esc(s)}</li>`).join("")}</ul>
      </div>`
    : "";

  const hooksCard = hooks.length
    ? `<div class="sub-card">
        <div class="sub-title"><span>伴随解说闲聊钩子 (Chat Hooks)</span><span class="muted-lbl">${hooks.length} 条</span></div>
        <div class="hook-list">${hooks.map((h, idx) => `
          <div class="hook-row">
            <span class="hook-text">${esc(h)}</span>
            <button class="ghost-sm" data-action="copy-hook" data-hook-idx="${idx}">复制</button>
          </div>`).join("")}</div>
      </div>`
    : "";

  const refsCard = refs.length
    ? `<div class="sub-card">
        <div class="sub-title"><span>本地参考笔记 (references/*.md)</span><span class="muted-lbl">${refs.length} 份</span></div>
        <div class="ref-pills">${refs.map((r) => {
          const active = ui.activeRefPath === r.path ? "active" : "";
          return `<button class="ref-btn ${active}" data-action="open-ref" data-url="${esc(r.url)}" data-path="${esc(r.path)}">${esc(r.name)} <span class="muted-lbl">(${esc(fmtSize(r.size_bytes))})</span></button>`;
        }).join("")}</div>
        ${ui.activeRefLoading
          ? `<div class="md-reader">正在读取笔记内容...</div>`
          : ui.activeRefError
            ? `<div class="limit-callout">${esc(ui.activeRefError)}</div>`
            : ui.activeRefPath
              ? `<div class="md-reader">${esc(ui.activeRefContent || "")}</div>`
              : `<div class="muted-lbl">点击上方文件名按需加载 Markdown 笔记内容。</div>`}
      </div>`
    : "";

  const sourcesCard = sources.length
    ? `<div class="sub-card">
        <div class="sub-title"><span>资料来源</span></div>
        <ul class="bullet-list">${sources.map((src) => `<li>${renderSafeLink(src)}</li>`).join("")}</ul>
      </div>`
    : "";

  return `<div class="dossier-wrap">
    ${errHtml}
    ${matchCard}
    ${fightersHtml}
    ${storylinesCard}
    ${hooksCard}
    ${refsCard}
    ${sourcesCard}
  </div>`;
}

/**
 * Round Broadcast Commentary & cleaned English VTT panel.
 */
export function renderCommentaryPanel(commentary, ui = {}) {
  if (!commentary) {
    return `<div class="empty-state">正在加载原版解说与字幕...</div>`;
  }

  const commentators = commentary.commentators || [];
  const notes = commentary.notes || [];
  const status = commentary.alignment_status || "missing_vtt";
  const offset = commentary.subtitle_offset_s;
  const vttWin = commentary.vtt_window;
  const cues = commentary.vtt_cues || [];
  const query = String(ui.vttQuery || "").trim().toLowerCase();

  let alignText = "";
  if (status === "aligned") {
    alignText = "时间轴已对齐：英文转播笔记时间戳与当前原片一致，可直接点击「跳原片」核对画面。";
  } else if (status === "shifted") {
    const offStr = offset != null ? `${offset >= 0 ? "+" : ""}${offset}s` : "未知偏移";
    alignText = `时间轴存在偏移（offset = ${offStr}）：英文转播笔记时间戳与裁剪版 YouTube 原片不同步，已自动禁用直接跳原片。`;
  } else {
    alignText = "未找到英文 VTT 字幕文件（subs.en.vtt），仅展示已整理的解说笔记。";
  }

  const castHtml = commentators.length
    ? `<div class="chip-row">
        <span class="muted-lbl">解说阵容：</span>
        ${commentators.map((c) => `<span class="info-chip">${esc(c)}</span>`).join("")}
      </div>`
    : "";

  const notesHtml = notes.length
    ? `<div class="note-list">${notes.map((n, idx) => {
        const typeKey = String(n.type || "note");
        const typeLbl = NOTE_TYPE_LABELS[typeKey] || typeKey;
        const canSeek = Boolean(n.can_seek_source) && typeof n.t === "number";
        return `<div class="note-card">
          <div class="note-head">
            <span class="note-type type-${esc(typeKey)}">${esc(typeLbl)}</span>
            <span class="time-lbl">${fmtSec(n.t)}</span>
            ${n.speaker ? `<span class="info-chip">${esc(n.speaker)}</span>` : ""}
            ${n.verified_on_video ? `<span class="verified-pill">✓ 画面已核实</span>` : ""}
            <span class="spacer"></span>
            <button class="ghost-sm" data-action="seek-note" data-sec="${n.t ?? ""}" ${canSeek ? "" : "disabled"} title="${canSeek ? "跳到原片对应时刻" : "时间轴未对齐，无法直接跳原片"}">跳原片</button>
            <button class="ghost-sm" data-action="quote-note" data-note-idx="${idx}" title="追加到当前回合伴随解说并切回脚本面板">引用到伴随</button>
          </div>
          ${n.raw_gist ? `<div class="note-en">${esc(n.raw_gist)}</div>` : ""}
          ${n.chinese_chat_angle ? `<div class="note-zh">${esc(n.chinese_chat_angle)}</div>` : ""}
        </div>`;
      }).join("")}</div>`
    : `<div class="empty-state">本回合暂无 commentary_notes.json 结构化笔记。</div>`;

  const filteredCues = query
    ? cues.filter((c) => String(c.text || "").toLowerCase().includes(query))
    : cues;

  const winBadge = Array.isArray(vttWin) && vttWin.length === 2
    ? `<span class="info-chip">窗口 ${fmtSec(vttWin[0])} – ${fmtSec(vttWin[1])}</span>`
    : "";

  const vttSection = `<div class="vtt-box">
    <div class="vtt-head">
      <span class="card-title">清洗后英文 VTT 字幕</span>
      ${winBadge}
      <span class="time-lbl">${filteredCues.length} / ${cues.length} 条（全片 ${commentary.vtt_total_count ?? 0} 条）</span>
      <input id="vttSearchInput" class="vtt-search" type="search" placeholder="搜索英文关键词（如 jab, body, odds）..." value="${esc(ui.vttQuery || "")}">
    </div>
    ${filteredCues.length
      ? `<div class="vtt-list">${filteredCues.map((c) => `
          <div class="vtt-row">
            <span class="vtt-time">${fmtSec(c.start)}</span>
            <span>${esc(c.text)}</span>
          </div>`).join("")}</div>`
      : `<div class="muted-lbl">${cues.length ? "无匹配字幕行。" : "当前窗口无 VTT 字幕内容。"}</div>`}
  </div>`;

  return `<div class="comm-wrap">
    ${castHtml}
    <div class="align-banner ${esc(status)}">
      <span class="stage-badge badge-${status === "aligned" ? "ok" : status === "shifted" ? "stale" : "waiting"}">${esc(status)}</span>
      <span>${esc(alignText)}</span>
    </div>
    ${notesHtml}
    ${vttSection}
  </div>`;
}

/**
 * Action Recognition & Physical Inspection panel.
 */
export function renderInspectionPanel(inspection, ui = {}) {
  if (!inspection) {
    return `<div class="empty-state">正在加载动作拆解与物理实测数据...</div>`;
  }

  const poseOk = Boolean(inspection.pose_backend_available);
  const hudOverlays = inspection.hud_overlays || [];
  const trace = inspection.agentic_trace;
  const manifests = inspection.manifests || [];
  const moments = inspection.moments || [];
  const frameGroups = inspection.frame_groups || [];

  const poseHtml = poseOk
    ? `<span class="stage-badge badge-ok">2D 姿态手性后端就绪</span>`
    : `<span class="stage-badge badge-stale">2D 姿态手性未启用</span>
       <span style="color:#ffd074;">未安装 rtmlib / onnxruntime，实测 dominant_hand 将回退为 unknown，请结合 0.125x 尾迹人工核验手别。</span>`;

  const hudHtml = hudOverlays.length
    ? `<span class="info-chip">转播角标 HUD：${hudOverlays.length} 处 (${hudOverlays.map((h) => `${h.region} ${fmtSec(h.start)}-${fmtSec(h.end)}`).join("，")})</span>`
    : `<span class="muted-lbl">未检出转播角标 HUD 遮挡</span>`;

  const statusStrip = `<div class="status-strip ${poseOk ? "" : "pose-warn"}">
    ${poseHtml}
    <span class="spacer"></span>
    ${hudHtml}
  </div>`;

  let traceHtml = "";
  if (trace && typeof trace === "object") {
    const funnelMetrics = [
      ["滑窗 P01", trace.covering_windows],
      ["初筛草稿", trace.drafts],
      ["IoU 合并", trace.merged_candidates],
      ["初评保留", trace.screened_candidates],
      ["复看次数", trace.reobserve_total],
      ["弃权淘汰", trace.abstained_candidates],
      ["核实事实", trace.supported_facts_total],
      ["最终精讲", trace.final_moments],
    ].filter(([, v]) => v !== undefined && v !== null);

    const adapterMeta = [
      trace.mode ? `mode=${trace.mode}` : null,
      trace.adapter ? `observer=${trace.adapter}` : null,
      trace.verifier_adapter ? `verifier=${trace.verifier_adapter}` : null,
    ].filter(Boolean).join(" · ");

    const manifestRows = manifests.length
      ? `<div style="margin-top:10px;">
          <div class="kv-k" style="margin-bottom:4px;">证据清单 Manifests (${manifests.length})</div>
          <div class="chip-row">${manifests.map((mf) => {
            const fps = mf.target_fps != null ? `${mf.target_fps}fps` : "";
            const span = mf.start_ms != null && mf.end_ms != null ? `${fmtMs(mf.start_ms)}–${fmtMs(mf.end_ms)}` : "";
            return `<span class="info-chip" title="${esc(mf.manifest_id)}">${esc(mf.manifest_id)} · ${mf.frame_count}帧 ${esc(fps)} ${esc(span)}</span>`;
          }).join("")}</div>
        </div>`
      : "";

    traceHtml = `<div class="sub-card">
      <div class="sub-title">
        <span>Agentic P01–P04 证据漏斗</span>
        <span class="time-lbl">${esc(adapterMeta)}</span>
      </div>
      ${funnelMetrics.length
        ? `<div class="funnel-grid">${funnelMetrics.map(([lbl, val]) => `
            <div class="funnel-box">
              <div class="funnel-num">${esc(val)}</div>
              <div class="funnel-lbl">${esc(lbl)}</div>
            </div>`).join("")}</div>`
        : ""}
      ${manifestRows}
    </div>`;
  } else if (manifests.length) {
    traceHtml = `<div class="sub-card">
      <div class="sub-title"><span>证据清单 Manifests (${manifests.length})</span></div>
      <div class="chip-row">${manifests.map((mf) =>
        `<span class="info-chip">${esc(mf.manifest_id)} · ${mf.frame_count}帧 ${mf.target_fps != null ? `${esc(mf.target_fps)}fps` : ""}</span>`
      ).join("")}</div>
    </div>`;
  }

  const momentsHtml = moments.length
    ? moments.map((m) => {
        const audioKey = `audio1x_m${m.index}`;
        const isAudioPlaying = ui.playingKey === audioKey;
        const slowBtn = m.slow8x_url
          ? `<button class="ghost-sm" data-action="play-slow8x" data-url="${esc(m.slow8x_url)}" data-label="M${m.index} ${esc(m.title)}">▶ 0.125x 物理尾迹</button>`
          : "";
        const audBtn = m.audio_1x_url
          ? `<button class="ghost-sm" data-action="play-audio1x" data-key="${esc(audioKey)}" data-url="${esc(m.audio_1x_url)}">${isAudioPlaying ? "⏹ 停止原声" : "🔊 1.0x 原声"}</button>`
          : "";
        const seekBtn = `<button class="ghost-sm" data-action="seek-src" data-sec="${m.start}">跳原片</button>`;

        const techs = (m.techniques || []).map((t) => `<span class="info-chip">${esc(t)}</span>`).join("");
        const evRefs = (m.evidence_refs || []).map((r) => `<span class="key-tag">${esc(r)}</span>`).join("");

        const vfList = m.verified_facts || [];
        const vfHtml = vfList.length
          ? `<div class="table-scroll">
              <table class="facts-mini-table">
                <thead><tr><th>已核实客观事实 (verified_facts)</th><th>帧/锚点</th><th>状态</th></tr></thead>
                <tbody>${vfList.map((vf) => {
                  const desc = vf.statement || vf.fact || vf.description || vf.text || JSON.stringify(vf);
                  const ref = vf.frame_refs ? (Array.isArray(vf.frame_refs) ? vf.frame_refs.join(", ") : vf.frame_refs) : (vf.fact_id || vf.id || "-");
                  const st = vf.verdict || vf.status || "supported";
                  return `<tr><td>${esc(desc)}</td><td class="time-lbl">${esc(ref)}</td><td><span class="stage-badge badge-ok">${esc(st)}</span></td></tr>`;
                }).join("")}</tbody>
              </table>
            </div>`
          : "";

        const limHtml = (m.limitations && m.limitations.length)
          ? `<div class="limit-callout"><b>视角/遮挡限制：</b>${esc(m.limitations.join("；"))}</div>`
          : "";

        const beats = m.beats || [];
        const beatsTable = beats.length
          ? `<div class="table-scroll">
              <table class="beat-phys-table">
                <thead>
                  <tr>
                    <th>节拍 / 时间</th>
                    <th>脚本标注</th>
                    <th>物理实测 (ffmpeg/numpy)</th>
                    <th>冲突与操作</th>
                  </tr>
                </thead>
                <tbody>${beats.map((b) => {
                  const ph = b.physics;
                  const timeSpan = b.end != null ? `${fmtSec(b.start)}–${fmtSec(b.end)}` : fmtSec(b.start);
                  const hvTxt = b.hand_verified === true ? "已核验✓" : b.hand_verified === false ? "未通过✗" : "未标";
                  const scriptMeta = [
                    b.actor ? `执行:${b.actor}` : null,
                    b.hand ? `手:${b.hand}` : "手:未标",
                    b.power_level ? `力:${b.power_level}` : "力:未标",
                    `手核:${hvTxt}`,
                    b.torso_view && b.torso_view !== "unknown" ? `躯干:${b.torso_view}` : null,
                    b.stationary_guard_hand && b.stationary_guard_hand !== "unknown" ? `护头手:${b.stationary_guard_hand}` : null,
                  ].filter(Boolean).join(" · ");

                  let physCell = `<span class="muted-lbl">${b.mode === "freeze" ? "定格拍无运动实测" : "尚未提取物理事实"}</span>`;
                  const conflicts = [];
                  if (ph) {
                    const spdPct = Math.max(0, Math.min(100, Number(ph.peak_motion_speed || 0)));
                    const dwellHot = Number(ph.contact_dwell_ms || 0) >= 200;
                    physCell = `
                      <div class="speed-bar-wrap">
                        <span>速 ${Number(ph.peak_motion_speed ?? 0).toFixed(0)}</span>
                        <span class="speed-bar"><span class="speed-bar-fill" style="width:${spdPct}%"></span></span>
                        <span class="${dwellHot ? "dwell-hot" : ""}">驻 ${ph.contact_dwell_ms ?? 0}ms</span>
                        <span>音 ${Number(ph.impact_transient_db ?? 0).toFixed(1)}dB</span>
                      </div>
                      <div class="time-lbl" style="margin-top:3px;">
                        转胯 ${Number(ph.torso_turn_score ?? 0).toFixed(1)} · 受迫 ${Number(ph.target_recoil_score ?? 0).toFixed(1)} · 建议 <b>${esc(ph.suggested_power_level || "-")}</b> · 主导手 <b>${esc(ph.dominant_hand || "unknown")}</b>
                      </div>`;
                    if (ph.dwell_conflict) {
                      conflicts.push(`<span class="phys-pill conflict">⚠ 驻留/拳重冲突</span>`);
                    }
                    if (ph.hand_conflict) {
                      conflicts.push(`<span class="phys-pill conflict">⚠ 左右手冲突 (${esc(b.hand)} vs ${esc(ph.dominant_hand)})</span>`);
                    }
                  }

                  return `<tr>
                    <td>
                      <div><span class="key-tag">${esc(b.key)}</span> <span class="kind-tag">${esc(b.mode)}</span></div>
                      <div class="time-lbl" style="margin-top:2px;">${esc(timeSpan)}</div>
                    </td>
                    <td>
                      <div class="time-lbl">${esc(scriptMeta)}</div>
                      <div style="margin-top:3px;color:var(--text-soft);">${esc(b.text)}</div>
                    </td>
                    <td>${physCell}</td>
                    <td>
                      <div style="display:flex;flex-direction:column;gap:4px;align-items:flex-start;">
                        ${conflicts.join("")}
                        <button class="ghost-sm" data-action="edit-beat" data-key="${esc(b.key)}">编辑此拍</button>
                      </div>
                    </td>
                  </tr>`;
                }).join("")}</tbody>
              </table>
            </div>`
          : `<div class="muted-lbl">该精讲未拆分节拍（单段叙述模式）。</div>`;

        return `<div class="moment-card">
          <div class="moment-head">
            <span class="moment-idx">M${String(m.index).padStart(2, "0")}</span>
            <span class="moment-title">${esc(m.title)}</span>
            <span class="kind-tag">${esc(m.category)}</span>
            <span class="info-chip">${esc(m.actor)}</span>
            <span class="time-lbl">${fmtSec(m.start)}–${fmtSec(m.end)}</span>
            <span class="stage-badge badge-${m.confidence === "high" ? "ok" : m.confidence === "medium" ? "warn" : "blocked"}">${esc(m.confidence)}</span>
            ${m.reobserve_count ? `<span class="info-chip">复看×${m.reobserve_count}</span>` : ""}
            <span class="spacer"></span>
            ${slowBtn}
            ${audBtn}
            ${seekBtn}
          </div>
          <div class="moment-body">
            ${(techs || evRefs)
              ? `<div class="chip-row">${techs}${evRefs}</div>`
              : ""}
            <div class="teach-grid">
              ${m.teaching_point ? `<div class="teach-box"><b>教学要点</b>${esc(m.teaching_point)}</div>` : ""}
              ${m.setup_cause ? `<div class="teach-box"><b>前置铺垫与因果</b>${esc(m.setup_cause)}</div>` : ""}
              ${m.practical_drill ? `<div class="teach-box"><b>实战/打靶迁移</b>${esc(m.practical_drill)}</div>` : ""}
            </div>
            ${vfHtml}
            ${limHtml}
            ${beatsTable}
          </div>
        </div>`;
      }).join("")
    : `<div class="empty-state">当前回合暂无启用的精讲动作节点。</div>`;

  let frameBrowserHtml = "";
  if (frameGroups.length) {
    const activeGroupName = frameGroups.some((g) => g.group === ui.activeFrameGroup)
      ? ui.activeFrameGroup
      : frameGroups[0].group;
    const activeGroup = frameGroups.find((g) => g.group === activeGroupName) || frameGroups[0];

    const pills = frameGroups.map((g) => `
      <button class="frame-pill ${g.group === activeGroup.group ? "active" : ""}" data-action="select-frame-group" data-group="${esc(g.group)}">
        ${esc(g.label)} (${g.count})
      </button>`).join("");

    const thumbs = (activeGroup.frames || []).map((fr, idx) => `
      <div class="thumb" data-action="open-insp-frame" data-group="${esc(activeGroup.group)}" data-idx="${idx}">
        <img src="${esc(fr.url)}" alt="${esc(fr.name)}" loading="lazy">
        <div class="thumb-cap" title="${esc(fr.name)}">${esc(fr.name)}</div>
      </div>`).join("");

    frameBrowserHtml = `<div class="sub-card">
      <div class="sub-title">
        <span>逐帧证据浏览器 (cache/frames)</span>
        <span class="time-lbl">${activeGroup.count} 张</span>
      </div>
      <div class="frame-browser-pills">${pills}</div>
      <div class="gallery-grid">${thumbs}</div>
    </div>`;
  }

  return `<div class="insp-wrap">
    ${statusStrip}
    ${traceHtml}
    ${momentsHtml}
    ${frameBrowserHtml}
  </div>`;
}

/**
 * Collapsible Round Meta editor bound to draftAnalysis.
 */
export function renderRoundMeta(draftAnalysis, ui = {}) {
  if (!draftAnalysis) return "";
  const openAttr = ui.open ? "open" : "";
  const theme = draftAnalysis.round_theme || "";
  const summary = draftAnalysis.summary || "";
  const edge = draftAnalysis.edge || "";
  const lessons = Array.isArray(draftAnalysis.lessons) ? draftAnalysis.lessons.join("\n") : "";
  const preview = theme || summary || "点击展开编辑本回合主题、走势、优劣势与学习要点";

  return `<details class="meta-details" id="roundMetaDetails" ${openAttr}>
    <summary class="meta-summary">
      <span>回合战术摘要</span>
      <span class="meta-summary-preview">${esc(preview)}</span>
    </summary>
    <div class="meta-grid">
      <div class="meta-field">
        <label for="metaRoundTheme">回合主题看点 (round_theme)</label>
        <input id="metaRoundTheme" type="text" data-meta-field="round_theme" value="${esc(theme)}" placeholder="≤20 字开场看点">
      </div>
      <div class="meta-field">
        <label for="metaEdge">回合优劣势判定 (edge)</label>
        <input id="metaEdge" type="text" data-meta-field="edge" value="${esc(edge)}" placeholder="谁占优及原因">
      </div>
      <div class="meta-field">
        <label for="metaSummary">战术走势总结 (summary)</label>
        <textarea id="metaSummary" rows="2" data-meta-field="summary">${esc(summary)}</textarea>
      </div>
      <div class="meta-field">
        <label for="metaLessons">学习要点 (lessons，每行一条)</label>
        <textarea id="metaLessons" rows="2" data-meta-field="lessons">${esc(lessons)}</textarea>
      </div>
    </div>
  </details>`;
}

export function renderPerceptionPanel(payload, opts = {}) {
  if (!payload || !payload.exists || !payload.perception) {
    return `<div class="empty-box">本回合尚未生成 <code>perception.json</code>。<br>请先运行：<code>boxing-explain perceive &lt;slug&gt; --rounds ${esc(opts.round ?? 1)}</code></div>`;
  }
  const perc = payload.perception;
  const sum = payload.summary || { total: 0, verified: 0, unverified: 0, conflicts: 0 };
  const filter = opts.filter || "all";
  const dirty = Boolean(opts.dirty);
  const events = Array.isArray(perc.events) ? perc.events : [];
  const names = perc.boxer_names || { boxer_A: "boxer_A", boxer_B: "boxer_B" };

  const visibleEvents = events
    .map((ev, idx) => ({ ev, idx }))
    .filter(({ ev }) => {
      if (filter === "unverified") return !ev.human_verified;
      if (filter === "clear") return ev.visibility === "clear";
      if (filter === "conflicts") return (ev.notes || "").includes("conflict");
      return true;
    });

  const optHtml = (list, cur) =>
    list
      .map(([v, lbl]) => `<option value="${esc(v)}" ${cur === v ? "selected" : ""}>${esc(lbl)}</option>`)
      .join("");

  const roleOpts = [
    ["lead", "前手 lead"],
    ["rear", "后手 rear"],
    ["unknown", "未知"],
  ];
  const typeOpts = [
    ["straight", "直拳 straight"],
    ["hook", "勾/摆 hook"],
    ["uppercut", "上勾 uppercut"],
    ["overhand", "重摆 overhand"],
    ["unknown", "未定 unknown"],
  ];
  const subOpts = [
    ["none", "无子类 none"],
    ["jab_flick", "轻点刺 jab_flick"],
    ["jab_power", "重刺·前手直拳 jab_power"],
    ["jab_double", "双刺 jab_double"],
    ["post", "伸臂顶架(非拳) post"],
    ["paw", "前手拍挡 paw"],
    ["feint", "前手虚晃 feint"],
    ["unknown", "未知 unknown"],
  ];
  const outOpts = [
    ["unknown", "未确认 unknown"],
    ["landed", "命中 landed"],
    ["blocked", "受阻/贴架 blocked"],
    ["missed", "落空 missed"],
  ];
  const visOpts = [
    ["clear", "清晰 clear"],
    ["partial", "部分 partial"],
    ["poor", "遮挡 poor"],
  ];
  const actorOpts = [
    ["boxer_A", `A: ${(names.boxer_A || "boxer_A").split("(")[0].trim()}`],
    ["boxer_B", `B: ${(names.boxer_B || "boxer_B").split("(")[0].trim()}`],
  ];

  const skelBtn = payload.skeleton_video_url
    ? `<button data-paction="play-skeleton" data-url="${esc(payload.skeleton_video_url)}">播放骨骼轨迹成片</button>`
    : "";

  const rows = visibleEvents
    .map(({ ev, idx }) => {
      const verifiedCls = ev.human_verified ? "style='border-left:3px solid #22c55e;padding-left:8px;'" : "style='border-left:3px solid #64748b;padding-left:8px;'";
      const t0 = (ev.onset_ms / 1000).toFixed(2);
      const tPk = (ev.peak_ms / 1000).toFixed(2);
      const t1 = (ev.end_ms / 1000).toFixed(2);
      const noteHtml = ev.notes ? `<div class="muted-lbl" style="color:#f59e0b;">注：${esc(ev.notes)}</div>` : "";
      return `<div class="insp-beat-card" ${verifiedCls} data-ev-idx="${idx}" style="margin-bottom:8px;padding:8px;border:1px solid rgba(255,255,255,0.08);border-radius:8px;background:rgba(255,255,255,0.02);">
        <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-bottom:6px;">
          <strong>${esc(ev.event_id)}</strong>
          <span class="time-lbl">${t0}s → <b>${tPk}s</b> → ${t1}s (驻留 ${ev.extension_dwell_ms}ms)</span>
          <span class="tab-badge">${esc(ev.source)}${ev.human_verified ? " · 已复核" : ""}</span>
          <button data-paction="seek-slow" data-sec="${Math.max(0, (ev.onset_ms - 250) / 1000).toFixed(3)}">0.25x 慢看</button>
          <button data-paction="toggle-verify" data-idx="${idx}" class="${ev.human_verified ? "" : "primary"}">${ev.human_verified ? "取消确认" : "确认通过"}</button>
          <button data-paction="delete-ev" data-idx="${idx}">删除误检</button>
        </div>
        <div style="display:flex;gap:6px;flex-wrap:wrap;">
          <select data-pfield="actor" data-idx="${idx}">${optHtml(actorOpts, ev.actor)}</select>
          <select data-pfield="hand_role" data-idx="${idx}">${optHtml(roleOpts, ev.hand_role)}</select>
          <select data-pfield="punch_type" data-idx="${idx}">${optHtml(typeOpts, ev.punch_type)}</select>
          <select data-pfield="lead_subtype" data-idx="${idx}">${optHtml(subOpts, ev.lead_subtype)}</select>
          <select data-pfield="outcome" data-idx="${idx}">${optHtml(outOpts, ev.outcome)}</select>
          <select data-pfield="visibility" data-idx="${idx}">${optHtml(visOpts, ev.visibility)}</select>
        </div>
        ${noteHtml}
      </div>`;
    })
    .join("");

  return `<div class="perc-panel">
    <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-bottom:10px;">
      <span class="tab-badge">总计 ${sum.total}</span>
      <span class="tab-badge">已核验 ${sum.verified}</span>
      <span class="tab-badge">待复核 ${sum.unverified}</span>
      <span class="tab-badge">冲突 ${sum.conflicts}</span>
      <span style="flex:1"></span>
      ${skelBtn}
      <button data-paction="save-perc" class="primary" ${dirty ? "" : "disabled"}>保存感知标注</button>
      <button data-paction="export-eval" data-only-verified="1">导出已核验 Eval v2</button>
      <button data-paction="export-eval" data-only-verified="0">导出全量 Eval v2</button>
    </div>
    <div class="filter-bar" style="margin-bottom:10px;display:flex;gap:6px;">
      <button class="filter-pill ${filter === "all" ? "active" : ""}" data-pfilter="all">全部 (${events.length})</button>
      <button class="filter-pill ${filter === "unverified" ? "active" : ""}" data-pfilter="unverified">待复核 (${sum.unverified})</button>
      <button class="filter-pill ${filter === "clear" ? "active" : ""}" data-pfilter="clear">清晰</button>
      <button class="filter-pill ${filter === "conflicts" ? "active" : ""}" data-pfilter="conflicts">规则/模型冲突 (${sum.conflicts})</button>
    </div>
    <div id="percEventList">${rows || '<div class="empty-box">当前筛选条件下无事件</div>'}</div>
  </div>`;
}

export { HAND_LABELS, POWER_LABELS };
