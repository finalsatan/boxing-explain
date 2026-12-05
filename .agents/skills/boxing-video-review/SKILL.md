---
name: boxing-video-review
description: >-
  Use this skill after rendering any boxing explanation video (round_XX.mp4) to
  perform an automated technical audit (resolution, A/V sync, audio overlap and
  ducking checks) plus a visual frame-by-frame review checklist covering framing,
  zoom cropping, watermark artifacts, caption-action alignment, and boxing accuracy.
---

# 拳击解读成片质量审核（Boxing Video Review）

每次渲染出回合教学解读视频（`output/<slug>/round_XX.mp4`）后，**必须先执行本审核流程，再交付给用户**，避免把低清素材、音轨叠话、放大裁脚、卡点错位或动作说错的半成品交给观众。

## 执行步骤

### 第一步：运行自动化技术与音轨体检脚本

运行 [audit_video.py](./scripts/audit_video.py) 对成片和各分段做体检，并自动抽取全部审核关键帧：

```bash
uv run --offline --no-project --python 3.12 --with numpy --with pillow --with pydantic \
  python .agents/skills/boxing-video-review/scripts/audit_video.py \
  <slug> <round_num>
```

重点检查脚本输出的 6 项硬指标：
1. **分辨率与编码**：视频流应为 `1920×1080`（或明确不低于原画）、`30fps`、`h264 + aac 44.1kHz stereo`；同时核对原素材分辨率，严禁将 `360p` 拉伸充高清。
2. **分段时长与音画对齐**：成片总时长与对应画幅的 `renders/<layout>/parts/*.mp4` 累加误差应尽量小于 `0.2s`（自动门禁容忍封装误差至 `0.35s`）；每段视频与音频时长一致。只使用与成片、脚本指纹一致的分段记录；旧缓存缺少记录时需重渲。
3. **伴随解说防溢出与留白率**：每段原速伴随解说必须在段尾前完整说完（严禁硬截尾），且长原速段在触发教学精讲前必须留出 **`≥ 3.5s`** 纯现场原声让观众看清实速动作。
4. **伴随解说音轨体检（防叠话/防丢声）**：核对每段 `*_live.mp4` 的前后半段说话分布，杜绝 `adelay` 采样率偏移导致多句叠话。
5. **全片配音语速、响度与吞尾字检查**：全片语速偏差控制在 `±12%` 内、响度偏差 `±3.5 dB` 内，且任意片段末尾 80ms 能量必须回落至 `≤ -22 dB`（拦截吞尾字截断）。
6. **背景原声压低检查**：中文说话期间原场英文解说应压低至不影响听感（`≤ 0.10`），空白间隙恢复现场拳声。

### 第二步：逐条实听配音音频（必须用 `read_file` 听 `cache/<slug>/round_XX/narration/*.mp3`！）

自动化数值无法听出情绪跳变和读音错误。**交付前必须使用 `read_file` 直接听审所有精讲音频（`moment_*.mp3`、`outro.mp3`）及代表性原速伴随音频（`live_*.mp3`）**，逐条核对以下 5 项：
- **无吞尾字/缺词**：最后一个字发音完整清晰；
- **无多音字误读**：重点盯防 `扎(zhā/zhà)`、`霰(xiàn/sǎn)`、`晃(huǎng/huàng)`、`重(zhòng/chóng)`、`长(cháng/zhǎng)`、`弹(dàn/tán)`，一旦误读立即改写为无歧义口语词；
- **无怪叹气/错断句**：避免句首出现易触发沉重叹气的“哎/唉”，避免长定语连写导致错断（如“大弧度后/手摆拳”）；
- **无刺耳大口吸气声**：长段落必须拆成 25–48 字短块分段合成再拼接；
- **全片声色与情绪基调统一**：听对比首段、中段、精讲段和片尾，确认不存在“一段压低气声说书、下一段突然大嗓门播音”的割裂感。

### 第三步：逐帧视觉目检（用 `read_file` 查看 `audit_frames/` 全部截图）

脚本会为**开场、每段原速伴随、每句伴随解说（`sync_live_commentary.jpg`）、每个精讲的第 1 遍慢放、放大慢放和定格帧、片尾总结**抽图到 `cache/<slug>/round_XX/renders/<layout>/audit_frames/`（`layout` 为 `landscape` 或 `vertical`，竖版脚本加 `--vertical`）。必须逐张查看并逐项过关；原速伴随需重点对照 `sync_live_commentary.jpg` 核对每句字幕与当下画面及 `stat_card` 同步，分拍精讲还需逐拍检查完整动作区间，少量代表帧不能证明反击或因果关系：

| 审核维度 | 必须通过的标准（任一项不通过即回炉修复） |
|---|---|
| **放大构图与主体完整** | 讲解**步法/距离/移动**时，双方脚部必须完整可见（优先全景不放大）；放大特写时**双方头部与出拳手臂必须完整在画面内**，绝不能切掉头顶；本来就是近景的机位无需强行放大。 |
| **水印与边缘干净度** | 局部放大后，画面四角不能露出半截被截断的原转播水印或左下角半截记分条（如半个 `CANELO` 或半行 `NOVEMBER 5`）。 |
| **UI 与字幕排版** | 左上角状态角标无重叠；字幕与金色“教学要点”横幅间距清晰不压字；无缺失字形的豆腐块（`□`）；单行字幕不超过屏幕宽度的 80%。 |
| **慢放中点与定格双卡点** | 不仅核对**定格帧**，更要核对**慢放中点截图（`slow1` / `slow2_zoom`）**上字幕正在念的动作是否与当下画面同步，杜绝“字幕在讲撤步、画面已经切到下一动作”。 |
| **拳击动作事实准确性** | 对照 **6 fps / 12 fps 精看图** 逐帧核对每一拳的**先后顺序、左右手、打击部位（头 vs 腹）与结果（命中/打在抱架上/抡空）**；快攻连击必须抽 12 fps 确认且避开切机位；看不清绝不强行定性。 |
| **转场与听感体验** | 原速切入精讲、精讲切回原速有柔和淡入淡出与轻柔提示音，过渡自然不生硬。 |

## 审核输出

自动检查通过不等于完成验收。脚本在仍需实听/目检时返回 `1`，报告分别提供 `automated_passed`（Python 属性）与 `passed`。实际完成后用 `python -m boxing_explain.cli review <slug> --rounds <N> --layout <layout> --reviewer '<姓名>' --audio-listened --visual-reviewed` 登记并重审；只勾选已完成的项目。登记与视频、脚本指纹绑定，文件变化后失效，不能覆盖自动告警。若当前工具无法播放音频，明确保留待实听状态，不以 ASR 或能量曲线替代。

审核完毕后，整理简明审核报告：
- **通过项**：分辨率、时长、音轨分布、画面清晰度；
- **发现的问题与修复动作**：列出具体片段编号与时间戳，修完后对改动分段重渲并再次抽帧复核，直到零硬伤再交付。
