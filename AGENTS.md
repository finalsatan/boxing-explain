# boxing-explain 项目工程规范（AGENTS.md）

本项目将 YouTube 拳击比赛视频制作成 **1080p 完整回合伴随式中文教学解读视频**（原速陪看 + 关键节点回放/慢放/局部放大/定格精讲）。

## 核心目录与模块

- `boxing_explain/`：核心 Python 包
  - `schemas.py`：Pydantic 数据结构（`Segmentation`、`RoundAnalysis`、`CommentaryLine`、`ZoomSpec` 等）
  - `download.py`：`yt-dlp` 下载（支持 `cookies_from_browser`、1080p 优先）与 VTT 字幕解析
  - `media.py`：`ffmpeg` 真实源 PTS 抽帧、网格图拼接、音频能量曲线与 macOS/Linux 中文字体探测
  - `evidence.py`：源时间轴有理数探测、SHA-256 不可变 `EvidenceManifest`（`F001..` 短别名、局部裁剪）与 `EditMap` 双向时间映射
  - `vision_adapter.py`：统一 `VisionModel` 适配层（Claude / Gemini REST / Qwen3-VL OpenAI 兼容 / `FakeVisionModel`）、SHA-256 缓存与 `BudgetLedger`
  - `knowledge.py` + `knowledge/boxing_terms.json` + `punch_terms.py`：`boxing-taxonomy@2` 受控动作词典（含轻刺/重刺·前手直拳/双刺/伸臂顶架/拍挡/虚晃子类）、反幻觉领域校验器、中文术语规范与静态专业术语库
  - `perception/`：确定性感知层（M1 短裤配色追踪绑定 `tracking.py` → M2 Halpe-26 姿态与背身纠错 `pose.py` → M3 站架解算 `stance.py` → M4 生物力学出拳检测 `punch_spotter.py` → M5 轻量时空骨架分类器与保守融合 `action_model.py` → M6 三路命中判定 `contact.py` → 纯 Pillow 骨骼轨迹叠加渲染 `overlay.py`）
  - `eval_v2.py`（配合 `eval/datasets/v2/`）：逐事件拳击动作识别评测集与量化指标（事件 P/R/F1、执行人/前后手准确率、拳型 Macro-F1、前手子类混淆矩阵）
  - `discovery.py`：覆盖优先滑窗生成、Temporal IoU 候选合并、dHash 重放标记与五维多样性排序
  - `analyze.py`：受控证据驱动五步分析（P01 滑窗发现 → P02 观察+自适应复看 → P03 独立复核/弃权 → P04 绑定事实与知识写稿）
  - `fact_extractor.py` + `linter.py` + `planner.py` + `verify.py`：纯离线运动学/声学物理量提取、Pre-TTS 强门禁预检、配音时间轴预求解与成片审计
  - `eval_harness.py`（配合 `eval/datasets/v1/`）：冻结内容寻址基准集与 AC-03/06/07/08 门禁评测
  - `llm.py`：Claude 多模态结构化输出封装
  - `segment.py`：分批抽帧时间轴标注与回合合并规则 `merge_rounds`
  - `tts.py`：中文配音（优先本地 Apple Silicon MLX `Qwen3-TTS-12Hz-1.7B-CustomVoice`，短句分段合成防漂移与吞尾字；备用 `edge-tts`）
  - `render.py`：1080p 视频渲染（Pillow RGBA 透明图层 + `ffmpeg overlay`，支持完整回合伴随解说、自动原声 ducking、双遍慢放与局部放大）
- `docs/`：架构与方案设计文档（`docs/architecture.md`）
- `tests/`：离线 `pytest` 单元测试与端到端渲染冒烟测试
- `.agents/skills/`：项目级可复用 Skill（端到端制作 `boxing-round-production` + 背景调研 `boxing-match-research` + 英文解说挖掘 `boxing-commentary-mining` + 成片审核 `boxing-video-review`）
- **多场比赛三区分离数据布局**（比赛统一用 `<YYYY-MM-DD>_<选手A>-vs-<选手B>` slug 命名）：
  - `fights/<slug>/`：轻量文本/JSON 核心资产（`fight.json`、`info.json`、`context.json`、`segmentation.json`、`subs.en.vtt`、`rounds/round_XX/commentary_notes.json`、`analysis.json`），**纳入 Git 跟踪**；
  - `output/<slug>/`：最终验收成片 `round_XX.mp4`（已加入 `.gitignore`）；
  - `cache/<slug>/`：可重建中间重缓存（1080p 原画切片、`energy.npy`、`frames/`、`narration/`、`parts/`、`audit_frames/`，已加入 `.gitignore`）。

## 本地运行与测试约定（macOS Apple Silicon）

- **轻量离线命令与测试（Python 3.12）**：
  ```bash
  uv run --offline --no-project --python 3.12 --with pytest --with pydantic --with pillow --with numpy python -m pytest -v
  ```
- **感知层姿态推理（Python 3.12 + rtmlib / ONNX Runtime）**：
  ```bash
  uv run --offline --no-project --python 3.12 --with rtmlib --with onnxruntime --with opencv-python-headless --with pydantic --with pillow --with numpy python -m boxing_explain.cli perceive <slug> --rounds 1
  ```
  注意：首次运行 `rtmlib` 会下载 YOLOX-m + RTMPose Halpe-26 ONNX 权重至 `~/.cache/rtmlib/hub/checkpoints/`，缓存完成后可全程 `--offline` 运行；且 `poses.npz` 缓存落盘于 `cache/<slug>/round_XX/perception/`，后续重调规则/模型融合与训练无需重跑姿态推理。
- **本地 Qwen3-TTS 推理（Python 3.13 + Metal GPU）**：
  ```bash
  uv run --offline --no-project --python 3.13 --with mlx-audio --with pydantic --with pillow --with numpy python ...
  ```
  注意：MLX 调用 Metal GPU 需要运行在沙箱外；纯 `ffmpeg` 渲染、抽帧和 `pytest` 均应保持离线沙箱内执行。

## 已踩过的技术红线（务必遵守）

1. **不要使用 `ffmpeg` 的 `drawtext` 或 `subtitles` 滤镜**：本机 Homebrew 默认 `ffmpeg` 未编译 `libfreetype/libass`，所有角标、要点横幅、片尾卡片和字幕一律通过 Pillow 生成透明 PNG 再用 `overlay` 合成。
2. **绝不在 `adelay` 之前使用 `loudnorm`**：`loudnorm` 内部会升频到 `192 kHz`，放在 `adelay` 前会导致延迟偏移被压缩、多条伴随解说挤在开头叠话；必须先 `aresample=44100` + `adelay=<ms>:all=1` + 混音，最后再统一 `loudnorm` + `aresample=44100`。
3. **局部裁剪放大后必须接 `setsar=1`**：`crop + scale` 会产生非 1:1 SAR（如 `3321:3320`），直接送入 `concat` 会报错失败。
4. **TTS 音频过 `atempo` 前必须保留尾部静音保护**：尾部保留 `≥ 250ms` 真实余音 + 零填充再做 `atempo`，防止 WSOLA 窗口吃掉最后一个音节。
5. **代码修改与成片交付双门禁**：
   - 修改 `boxing_explain/` 后，必须运行 `pytest` 确认全部通过；
   - 交付任何 `round_XX.mp4` 成片前，必须跑完 `boxing-video-review`（`audit_video.py` 0 告警 + `read_file` 实听音频 + 目检 `audit_frames/`）。
