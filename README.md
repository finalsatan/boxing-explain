# boxing-explain

将 YouTube 拳击比赛视频制作成 **1080p 完整回合伴随式中文教学解读视频**（全程原速陪看 + 关键节点回放 / 慢放 / 局部放大特写 / 关键帧定格精讲）。

## 目录结构

```text
boxing-explain/
├── README.md                  # 项目概览与常用命令
├── AGENTS.md                  # Agent 工程规范与技术红线
├── pyproject.toml             # 依赖与 pytest 配置
├── docs/
│   └── architecture.md        # 系统架构与方案设计文档
├── boxing_explain/            # 通用核心 Python 包（下载、抽帧、切分、本地 TTS、1080p 渲染）
├── tests/                     # 离线单元测试与端到端冒烟测试
├── .agents/skills/            # 项目级可复用 Skill 与端到端制作工作流
│   ├── boxing-round-production/   # 端到端单回合制作总工作流
│   ├── boxing-match-research/     # 赛前背景知识调研
│   ├── boxing-commentary-mining/  # 原英文转播字幕清洗与专家干货挖掘
│   └── boxing-video-review/       # 成片自动化体检 + 实听 + 逐帧审核
├── fights/                    # ★ 每场比赛的轻量核心资产（可读 slug 命名，纳入 Git 跟踪）
│   └── <YYYY-MM-DD_a-vs-b>/
│       ├── fight.json         # 比赛总索引与进度
│       ├── info.json          # 视频元数据
│       ├── context.json       # 赛前背景调研档案
│       ├── segmentation.json  # 选手外观锚定 + 回合时间轴
│       ├── subs.en.vtt        # 原英文转播字幕
│       └── rounds/round_XX/
│           ├── commentary_notes.json  # 英文专家解说提炼
│           └── analysis.json          # 定稿中文陪看与精讲脚本
├── output/                    # ★ 最终验收成片（不进 Git）：output/<slug>/round_XX.mp4
└── cache/                     # ★ 可重建中间缓存（不进 Git）：原画切片、抽帧、配音、临时分段、审核帧
```

## 常用命令（macOS Apple Silicon）

### 1. 运行全量离线测试
```bash
uv run --offline --no-project --python 3.12 --with pytest --with pydantic --with pillow --with numpy python -m pytest -v
```

### 2. 审核指定比赛回合的成片
```bash
uv run --offline --no-project --python 3.12 --with numpy --with pillow --with pydantic \
  python .agents/skills/boxing-video-review/scripts/audit_video.py \
  2022-05-07_canelo-vs-bivol 1
```

### 3. 播放成片
```bash
open output/2022-05-07_canelo-vs-bivol/round_01.mp4
```

## 已制作比赛
- `2022-05-07_canelo-vs-bivol`：阿瓦雷兹 vs 比沃尔（第 1 回合已完成并验收，见 [fight.json](fights/2022-05-07_canelo-vs-bivol/fight.json)）

## 制作质量门禁

执行顺序为 `analyze → lint → tts → plan → render → audit → review`（入口：`python -m boxing_explain.cli`）。

- **逐拍证据**：新生成的 `MomentBeat.fact_ids` 必须引用本精讲的已复核事实，播放区间覆盖完整动作。`claim_kind=counter/causal` 需要前后两段事实；时间有序只是必要条件，写稿后还有一次视觉复核。复核失败或预算不足时弃用该候选。
- **步法可见性**：讲具体撤步、脚位时，源事实与最终构图都需 `feet_visible=visible`；关闭放大不能解决源机位本来就裁脚的问题。历史脚本缺少证据字段时会提示补录，不能将提示当成已证明动作正确。
- **节奏**：TTS 前估算短动作台词长度；TTS 后用实际时长拦截动作拍尾部定格超过 2.5 秒、纯定格超过 3.5 秒，以及总长至少 8 秒且定格占比超过 65% 的精讲。报告给出需精简的配音键，修稿后重跑 TTS；不截断声音补救。
- **缓存隔离**：共用 `round_XX/narration/`；横竖版的分段、映射、渲染记录及审核结果分别位于 `round_XX/renders/landscape/`、`round_XX/renders/vertical/`。视频、脚本及分段 SHA-256 不匹配时不能使用缓存验收。旧版缓存需重渲生成记录。
- **交付状态**：`automated_passed` 只表示自动检查通过，`passed` 还要求实际实听与目检。`run`、`audit` 遇到未完成验收返回非零退出码。没有音频实听能力时保持待审，不以 ASR 或数值检查代替。

完成实听与目检后，由实际审核者登记（不要预先执行）：

```bash
uv run --offline --no-project --python 3.12 --with numpy --with pillow --with pydantic \
  python -m boxing_explain.cli review 2022-05-07_canelo-vs-bivol \
  --rounds 9 --layout landscape --reviewer '审核者姓名' --audio-listened --visual-reviewed
```

登记会重新审计，不能覆盖自动检查的失败。成片或脚本变化后，已有实听/目检记录失效；横竖版分别验收。工具记录操作者声明，不能验证其是否实际听看。
