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
uv run --offline --no-project --python 3.12 --with numpy --with pillow \
  python .agents/skills/boxing-video-review/scripts/audit_video.py \
  2022-05-07_canelo-vs-bivol 1
```

### 3. 播放成片
```bash
open output/2022-05-07_canelo-vs-bivol/round_01.mp4
```

## 已制作比赛
- `2022-05-07_canelo-vs-bivol`：阿瓦雷兹 vs 比沃尔（第 1 回合已完成并验收，见 [fight.json](fights/2022-05-07_canelo-vs-bivol/fight.json)）
