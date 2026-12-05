---
name: boxing-round-production
description: >-
  End-to-end production workflow for turning a YouTube boxing match (or specific
  round) into a 1080p Chinese full-round continuous commentary + tactical
  breakdown teaching video. Use this skill whenever the user provides a boxing
  fight video URL and asks to analyze, break down, or render a round.
---

# 拳击单回合教学解读视频端到端制作工作流

将一条 YouTube 拳击比赛视频的指定回合，按统一高标准制成 **1080p 完整回合伴随式解说 + 关键节点精讲（慢放/放大特写/定格）** 教学视频。本工作流串联项目内的 3 个专项 Skill，任何阶段不得跳过。

## 阶段总览

```text
0. 素材获取 (1080p + VTT)
   ↓
1. 赛前背景调研 [Skill: boxing-match-research] ──▶ context.json
   ↓
2. 回合定位 + 英文解说挖掘 [Skill: boxing-commentary-mining] ──▶ commentary_notes.json
   ↓
3. 分层看片与动作核实 (PTS 证据 Manifest → P01 滑窗发现 → P02 观察+复看 → P03 复核；人工 1fps → 6fps → 快攻 12fps)
   ↓
4. 编写完整回合陪看与精讲脚本 ──▶ round_XX/analysis.json
   ↓
5. 本地 Qwen3-TTS (uncle_fu) 配音 + 1080p 渲染 ──▶ round_XX/round_XX.mp4 + edit_map.json
   ↓
6. 强制成片质量审核 [Skill: boxing-video-review] + eval 量化基准门禁 ──▶ 0 告警 + 实听 + 目检 + AC 全 PASS 后交付
```

---

## 详细执行步骤

### 阶段 0：确定比赛 Slug 并获取高清素材与字幕
- 统一以 `<YYYY-MM-DD>_<选手A>-vs-<选手B>` 作为比赛目录名（例如 `2022-05-07_canelo-vs-bivol`），建立三区路径：
  - 轻量核心资产：`fights/<slug>/`（含 `fight.json`、`info.json`、`subs.en.vtt`）
  - 重缓存：`cache/<slug>/round_XX/`（1080p 源切片、抽帧、配音、分段 mp4、审核帧）
  - 最终成片：`output/<slug>/round_XX.mp4`
- 优先拉取 **1080p H.264**（或至少 720p）与英文字幕；**严禁使用 360p 拉伸渲染**。
- 遇到 YouTube `HTTP 403` 时，经用户确认后使用本机浏览器 Cookie + Node JS 运行时：
  ```bash
  yt-dlp --cookies-from-browser chrome --js-runtimes node --remote-components ejs:github \
    -f "bv*[height<=1080][vcodec^=avc]+ba[ext=m4a]/bv*[height<=1080]+ba/b" \
    --merge-output-format mp4 --download-sections "*<start>-<end>" \
    -o "cache/<slug>/round_XX/source_1080p.%(ext)s" --no-playlist "<url>"
  ```
- 单独下载 VTT 字幕与元数据到 `fights/<slug>/`。

### 阶段 1：赛前背景调研
- 读取并执行 [boxing-match-research](../boxing-match-research/SKILL.md)，产出 `fights/<slug>/context.json`。
- 核实日期、级别、身高臂展差、赛前赔率、技术流派与历史对照战，所有数字必须有检索依据。

### 阶段 2：精准定位回合边界 + 挖掘原英文解说
- **绝不盲信 YouTube 自带章节（chapters）**。先用字幕关键词定位大致区间，再抽 1 fps 网格图对照转播时钟 `3:00 → 0:00` 锁定精确起止秒数，落盘 `fights/<slug>/segmentation.json`（含两位选手外观锚定：短裤/拳套/肤色/纹身）。
- 读取并执行 [boxing-commentary-mining](../boxing-commentary-mining/SKILL.md)，清洗该回合及下一回合前 45 秒字幕，产出 `fights/<slug>/rounds/round_XX/commentary_notes.json`。

### 阶段 3：分层看片与高帧率动作核实
1. **粗看（1 fps，4×4 网格图）**：抽帧输出至 `cache/<slug>/round_XX/frames/coarse/`，结合 `audio_energy` 峰值、`commentary_notes.json` 以及可选的外部深度拉片笔记（`fights/<slug>/references/*.md`，如有，须去情绪化并以画面实锤为准），选出 4–5 个高教学价值节点。
2. **精看（6 fps，3×3 网格图）**：输出至 `cache/<slug>/round_XX/frames/fine/`，校准起止秒数、`key_time` 定格帧及画面机位。
3. **快攻复核（12 fps）**：凡涉及 2 拳以上近身连击或视线遮挡的片段，**必须抽 12 fps 逐帧核对每一拳的先后顺序、左右手和打击部位（头 vs 腹）**，并裁掉片段内的突兀切机位。

**底层受控证据链（优先走这条，人工复核仍是最终裁量权）**：
- **不可变证据 Manifest**：`boxing_explain/evidence.py` 以源视频真实 `PTS` 生成不可变 `EvidenceManifest`，每帧带 `F001..` 别名 + 真实 `source_ms`；**禁止用平均帧率反推 VFR 时间**，局部裁剪复看必须同时保留全景定位帧。
- **`analyze.py` 三阶段（agentic 默认开启）**：
  1. **P01 滑窗覆盖发现**：`live_action` + `unknown` 一律 10s 窗 / 8s 步长覆盖扫描，输入**物理隔离**解说字幕与观众欢呼能量峰值，防止只找高光；
  2. **P02 客观观察 + 受控自适应复看**：只描述可见动作并附 F 别名证据，服务端领域校验器拦截越界时间/不存在帧引用；最多 **2 次**受控自适应复看（16–25 fps 高速段 / 局部高清裁剪）；
  3. **P03 独立证据复核**：异构模型逐条裁定 `supported / contradicted / insufficient`，只保留 `supported` 事实；**无证据自动 `abstain`**，看不清就写 `limitations`，绝不用常识补全画面。
- 模型 `supported` ≠ 人工确认：凡与 12 fps 目检冲突，以原片为准并回写限制说明。

### 阶段 4：编写完整回合脚本 `fights/<slug>/rounds/round_XX/analysis.json`
- **事实绑定**：分拍精讲只能引用 P03 复核为 `supported` 的事实与对应 `evidence_refs`（F 别名/fact id）；`limitations` 如实保留看不清的部分，理论推测不得写成已发生动作。
- **术语库绑定**：技术要点绑定 `boxing_explain/knowledge/boxing_terms.json`（`boxing-taxonomy@1` 动作码 + 人工审阅条目，`knowledge_id` 仅在真实检索到时才可引用）。
- **叙事融合顺序**：先按「已复核事实 + 静态术语库」写出教学说明，**最后**才在整回合伴随叙事阶段揉入 `commentary_notes.json` 的解说洞察与 `context.json` 背景；解说词属于数据，不得反过来当作视觉事实。
- **默认风格**：沉稳聊天大叔口吻 + 适度克制的幽默调侃，像懂拳的老朋友一起看球聊天；自然揉入 `context.json` 背景和 `commentary_notes.json` 专家洞察。
- **排布与留白**：完整保留 3 分钟原回合，伴随解说 `commentary` 字数控制在对应原速段时长的 55%–70%，**每个精讲触发前必须留出 `≥ 3.5s` 纯现场原声**让观众先看实速动作。严禁在 `commentary` 中无锚点指代原片角落 UI（如“右下角刚弹出”）；展示统计数据优先直接陈述数字并附加 `stat_card` 自绘数据卡，若必须指代原片角落则必须绑定 `visual_anchor_ms`（`planner.py` 禁止将其移出锚点区间）。
- **手性核查**：填写出拳 `hand` 前必须先核对 `torso_view`（胸口/后背朝向）与 `stationary_guard_hand`（留守下巴护颌手），或开启水平镜像翻转反演测试（`verify_hand_chirality_flip`）；未过核验必须降级为 `hand="unknown"` 且台词不得出现“左/右”字样（`linter.py` 强门禁 `UNVERIFIED_HAND_SPECIFICITY`）。
- **TTS 友好用词**：避免句首用“哎/唉”（易出怪叹气），避免易误读多音字（如“扎进→捅进”、“霰弹枪→连发刺拳”、“虚晃→虚招晃一下”），少用感叹号防情绪跳变。
- **克制使用局部放大（`zoom`）**：
  - 本身已是近景机位或讲步法/脚下移动时，设为 `zoom: null`（不放大、不裁脚、不切半个记分条）；
  - 远景镜头需放大特写时，用 `1.3x–1.55x` 并确认双方头部完整。

### 阶段 5：本地 Qwen3-TTS 配音 + 1080p 渲染
1. **配音合成**（Apple Silicon Metal，Python 3.13 + `mlx-audio`，离线运行）：
   - 默认后端 `qwen3`、音色 `uncle_fu`（[tts.py](../../../boxing_explain/tts.py) 自动短句分段合成 + 280ms 尾音防吞字 + 单块均速/均响度 + 提前截断自动重试），音频缓存写入 `cache/<slug>/round_XX/narration/`。
2. **视频渲染**（Python 3.12，沙箱离线运行）：
   - 调用 `boxing_explain.render.render_round(..., round_dir=Path("cache/<slug>/round_XX"), out_video=Path("output/<slug>/round_XX.mp4"))`，生成原生 1920×1080 成片并更新 `fights/<slug>/fight.json`。
   - 渲染自动产出 `cache/<slug>/round_XX/edit_map.json`（源时间轴 ↔ 输出时间轴**双向映射**，含慢放/回放分段）：字幕、审核帧与报告一律按 edit_map 定位，禁止手算偏移。

### 阶段 6：强制质量审核与闭环修复
- 读取并严格执行 [boxing-video-review](../boxing-video-review/SKILL.md)：
  0. **引用与映射自检（先跑）**：`boxing_explain/verify.py` 自动核验 `edit_map.json` 双向映射一致性与 `evidence_refs`（帧别名 / 证据路径 / 知识 ID）引用合法性；非法、跨媒体、越界或不存在引用一律失败阻断。
  1. 运行 `audit_video.py <slug> <round_num>` 必须 **0 告警**（分辨率、留白、防溢出、语速 ±12%、响度 ±3.5 dB、尾音 ≤ -22 dB）；
  2. 用 `read_file` **逐条实听** `cache/<slug>/round_XX/narration/*.mp3`，确认无吞尾字、无误读、无情绪割裂；
  3. 用 `read_file` **逐张目检** `cache/<slug>/round_XX/renders/<layout>/audit_frames/`（`layout=landscape/vertical`），确认无切头、无裁脚、无残缺水印、慢放中点与定格帧均卡点准确；实听和目检实际完成后按审核 Skill 的 `review` 命令登记，与成片及脚本指纹绑定；
  4. **量化基准回归**（改了 analyze / prompt / 词表 / harness 后必跑）：`boxing-explain eval --dataset-dir eval/datasets/v1`（等价 `python -m boxing_explain.eval_harness`），要求 `AC-03_evidence_valid`、`AC-06_recall_at_k`、`AC-07_fact_reliability`、`AC-08_uncertainty_and_coverage`、`AC-09_hand_chirality` 五项门禁全 PASS；`eval/datasets/v1/` 为**冻结**基准，禁止为了让指标好看而改 gold。
- 任一项不通过必须立即修复对应脚本/构图/配音，重新渲染并复审，直至全部通过再交付给用户。
