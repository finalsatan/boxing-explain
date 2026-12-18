# 拳击动作精准识别优化方案（v2 感知层）

> 版本：v2.0-draft · 2026-12-12
> 背景：抖音评论指出《比沃尔 vs 阿瓦雷兹》解读「没有分清刺拳和直拳控距的区别」。经代码审查，根因是项目**没有专门的动作识别能力**：拳种判断完全依赖通用多模态大模型看 8 fps 抽帧，动作词典里前手只有一个 `jab`。
> 目标：建立**确定性感知层**（追踪 → 姿态 → 站架 → 出拳事件），把「谁、哪只手、前手还是后手、什么拳、什么子类、打没打中」变成可量化、可审计、可回放的机器事实，大模型只负责讲解。

---

## 0. 目标、非目标与成功标准

### 0.1 目标

1. 每一拍解说里出现的拳种词（刺拳 / 轻刺 / 重刺·前手直拳 / 伸臂顶架 / 后手直拳 / 勾拳 / 上勾拳）都要能对应到一个**机器检测出的出拳事件**，并且**类型、手别、执行人一致**。
2. 明确区分**前手家族子类**：轻点刺、重刺（前手直拳）、双刺、伸臂顶架 / 卡位、前手量距 / 拍挡、前手虚晃。
3. 看不清的不说：遮挡、背身、切镜头时自动降级为「出拳」「前手」这类安全说法，或者干脆弃权。
4. 建立**真实可量化的评测集**（人工逐拳标注），替代目前「自己考自己」的 12 条样本。

### 0.2 非目标（本期不做）

- 实时直播处理、多机位融合、3D 重建。
- 自动生成 CompuBox 级别的全场命中统计（作为远期方向，本期只做到「有讲解的片段内」精准）。

### 0.3 成功标准（初始门槛，Phase 1 测出基线后校准）

| 指标 | 定义 | 门槛 |
|---|---|---|
| 解说拳种主张准确率 | 成片中所有明确拳种词与人工标注一致的比例 | **≥ 98%**（宁可弃权，不可说错） |
| 执行人归属准确率 | 出拳事件归属到正确拳手 | ≥ 97% |
| 前 / 后手准确率 | 清晰可见样本 | ≥ 95% |
| 拳型 Macro-F1 | 直 / 勾 / 上勾（清晰可见） | ≥ 0.85 |
| 前手子类准确率 | 轻刺 / 重刺 / 顶架 / 虚晃 | ≥ 0.80 |
| 出拳事件召回 | 清晰可见样本，起始帧 ±2 帧（80 ms）内 | ≥ 0.85 |
| 弃权率 | 候选拍中被降级 / 弃权的比例 | ≤ 25%（防止全弃权作弊） |

---

## 1. 现状诊断（摘要）

| 问题 | 位置 | 影响 |
|---|---|---|
| 拳种完全靠 VLM 看 8 fps / 480px 抽帧 | [analyze.py:537](/Users/murphy/code/ai/boxing-explain/boxing_explain/analyze.py:537) | 刺拳在 25 fps 源里只有 5–8 帧，8 fps 只剩 2 帧；VLM 对细粒度动作天生弱 |
| 词典只有 `jab` / `cross` | [knowledge.py:30](/Users/murphy/code/ai/boxing-explain/boxing_explain/knowledge.py:30) | 刺拳、前手直拳、伸臂顶架被混为一谈，正是网友指出的问题 |
| 发力等级 `power_level` 与拳种分离 | [schemas.py:185](/Users/murphy/code/ai/boxing-explain/boxing_explain/schemas.py:185) | 已有 `feint_post` / `light_probe` 雏形，但没跟拳种绑定，也没有可靠的测量来源 |
| 姿态模块未生效 | [pose_chirality.py](/Users/murphy/code/ai/boxing-explain/boxing_explain/pose_chirality.py) | 本机没装 `rtmlib`，一直回退为 `unknown`；而且只判断左右手，不判断拳种和前后手 |
| 物理量不区分人 | [fact_extractor.py](/Users/murphy/code/ai/boxing-explain/boxing_explain/fact_extractor.py) | 在画面固定框内做帧差，测的是画面运动，不是某人某手 |
| 评测集循环论证 | [eval/datasets/v1](/Users/murphy/code/ai/boxing-explain/eval/datasets/v1/gold.jsonl) | 12 条，标准答案来自自己写的 `analysis.json`，预测是手写的 |

已发布稿件的典型问题：R7「左手前手直拳」与「刺拳」混用；R7「左手一记重拳」未定类；R2 已经发现「伸直不收卡位置」，却仍叫「标准刺拳混用」；全篇没讲透刺拳控距和后手直拳控距的差异。

---

## 2. 总体架构

核心变化：在现有 P01–P04 之前插入**感知层（Perception Layer）**。感知层纯本地、确定性、可缓存，产出结构化的出拳事件时间线；VLM 从「识别者」降级为「讲解者 + 情境补充者」。

```mermaid
flowchart TD
    A["source_1080p.mp4（25fps 原帧）"] --> B["M1 检测 + 追踪 + 身份绑定"]
    B --> C["M2 逐帧 2D 姿态（Halpe-26 带脚点）"]
    C --> D["M3 站架与前后手解算"]
    C --> E["M4 出拳事件检测 + 规则分类"]
    D --> E
    E --> F["M5 学习型分类器（Phase 4，可选融合）"]
    E --> G["M6 命中判定（姿态 + 头部后仰 + 击打声）"]
    F --> H["perception.json 出拳事件时间线"]
    G --> H
    H --> I["P01 发现：出拳密度 / 交锋事件参与选题"]
    H --> J["P02 观察：VLM 只补充情境，不得改写拳种"]
    H --> K["P03 复核：VLM 结论与事件一致性校验"]
    H --> L["P04 写稿：分拍绑定 event_id，自动填 hand / type / subtype"]
    L --> M["Linter 术语门禁 + 事件绑定门禁"]
    M --> N["TTS / Plan / Render（可选骨骼与轨迹叠加）"]
    H --> O["Studio 事件复核与标注 → 评测集 / 训练集"]
```

---

## 3. 动作分类体系 v2（`boxing-taxonomy@2`）

### 3.1 结构：一个出拳事件 = 多个正交维度

| 维度 | 取值 | 说明 |
|---|---|---|
| `actor` | `boxer_A` / `boxer_B` | 执行人 |
| `hand_side` | `left` / `right` | 解剖学左右 |
| `hand_role` | `lead` / `rear` | **由站架推出**，刺拳 = 前手，不等于「左手」 |
| `punch_type` | `straight` / `hook` / `uppercut` / `overhand` / `unknown` | 拳型 |
| `lead_subtype` | `jab_flick` 轻点刺 / `jab_power` 重刺·前手直拳 / `jab_double` 双刺 / `post` 伸臂顶架 / `paw` 前手拍挡量距 / `feint` 前手虚晃 / `none` | 仅 `hand_role=lead` 且 `punch_type=straight` 时填写 |
| `target` | `head` / `body` / `guard` / `unknown` | 打击目标 |
| `outcome` | `landed` / `blocked` / `missed` / `unknown` | 结果 |
| `confidence` | 0–1 | 各维度独立置信度 |

`ActionCode` 向下兼容：保留 `jab` / `cross` 等旧码，新增 `jab_flick`、`jab_power`、`lead_post`、`lead_paw`、`lead_feint`，旧码作为父类。

### 3.2 中文术语规范（写入知识库与 Linter）

| 机器标签 | 允许的中文说法 | 禁止 |
|---|---|---|
| `jab_flick` | 轻刺、点刺、前手点一下 | 重刺、前手直拳、砸 |
| `jab_power` | 重刺、前手直拳、带步刺拳 | 轻点、试探 |
| `jab_double` | 双刺、连刺 | — |
| `post` | 伸臂顶架、前手卡位、长臂定距 | **刺拳**、打中、命中 |
| `paw` | 前手拍挡、前手量距、遮眼 | 刺拳、出拳命中 |
| `feint` | 前手虚晃、假动作 | 打中、命中 |
| `straight + rear` | 后手直拳、右直拳（正架） | 刺拳、前手 |
| `unknown` 子类 | 前手、前手出拳 | 任何子类专有词 |

> [!IMPORTANT]
> 「刺拳控距」和「直拳控距」作为两条独立知识条目写进 [boxing_terms.json](/Users/murphy/code/ai/boxing-explain/boxing_explain/knowledge/boxing_terms.json)：
> - **刺拳控距**：前手、不转移或少转移重心，作用是量距、打断对方启动、遮挡视线；打空了代价小，可以高频使用。
> - **后手直拳控距**：后手、需要蹬地转胯送肩，作用是惩罚直线冲进来的对手、把人逼退；打空了会暴露空当，必须有前手铺垫。
> - **伸臂顶架不是拳**：手臂伸直停住不收，作用是卡住对方的前进路线和视线（比沃尔的标志性习惯）。

### 3.3 子类判别特征（M4 规则依据）

| 子类 | 关键特征 |
|---|---|
| `jab_flick` | 伸展幅度中等、出收快（总时长 ≤ 200 ms）、前脚基本不动、肩线转角小 |
| `jab_power` | 前脚同步前移 ≥ 0.15 躯干长、肩线转角明显、伸展到满 |
| `post` | 手臂伸满后**停留 ≥ 240 ms（6 帧）**、手腕速度接近 0、贴住对方拳套或胸口 |
| `paw` | 手腕轨迹偏横向、贴近对方拳套、伸展不满 |
| `feint` | 启动有速度但伸展 < 50% 就收回，或肩、头有启动但手几乎没动 |
| `rear straight` | 后手、肩线转角大、后脚跟抬起或转动、手腕沿两人连线方向直线推进 |
| `hook` | 手腕轨迹呈水平弧线、肘角在峰值时 70°–120° |
| `uppercut` | 手腕主要做竖直向上运动、肘角小 |

---

## 4. 新增模块设计

新增子包 `boxing_explain/perception/`。所有模型推理放在**可选依赖**里；纯几何、规则部分只依赖 NumPy，保证 `pytest` 离线可跑（沿用 `pose_backend_available()` 的回退模式）。

### M1 检测、追踪与身份绑定 — `perception/tracking.py`

- **检测**：用 rtmlib 自带的 RTMDet / YOLOX-ONNX（Apache-2.0，避开 YOLOv8 的 AGPL 许可）。
- **追踪**：用 NumPy 实现 ByteTrack 风格的 IoU + 卡尔曼关联；遇到切镜头（复用已有的 `detect_scene_cuts`）就重置轨迹。
- **身份绑定**：把 `Fighter.appearance` 结构化成 `trunk_color`、`glove_color` 两个字段（加入 [schemas.py](/Users/murphy/code/ai/boxing-explain/boxing_explain/schemas.py) 的 `Fighter`），对每条轨迹的腰部、手部区域做 HSV 直方图匹配，绑定到 `boxer_A` / `boxer_B`。
- **过滤**：裁判（服装颜色加站位）、场边人员、观众（框高小于画面 18%）。
- **产出**：`cache/<slug>/round_XX/perception/tracks.npz`。

### M2 逐帧姿态 — `perception/pose.py`

- **模型**：rtmlib 的 `BodyWithFeet`（RTMPose Halpe-26，带脚踝和脚尖点，用来判断站架）；备选 RTMO 单阶段模型。
- **帧率**：**原帧率 25 fps 全帧处理**，以 M1 的框做 top-down 推理。
- **平滑**：One-Euro 滤波；检测左右关键点互换（背身时常见），用时序一致性纠正。
- **加速**：onnxruntime + CoreML Execution Provider（M5 芯片）。
- **产出**：`cache/.../perception/poses.npz`，形状 `[T, 2 人, 26, 3]`。

### M3 站架与前后手 — `perception/stance.py`

- 以「对手方向」为前方，比较双脚和双肩在两人连线上的投影，判断哪只脚在前（左脚在前 = 正架）。
- 以 `Fighter.stance` 作为先验，滑窗投票，检测换架事件。
- 输出每帧 `stance` 与 `lead_hand`，把 M4 的 `hand_side` 映射成 `hand_role`。

### M4 出拳事件检测与规则分类 — `perception/punch_spotter.py`（核心）

1. **候选**：手腕相对本人肩部、沿「指向对手」方向的速度出现峰值，同时伸展比（腕肩距 / 臂长）从低于 0.55 升到高于 0.8。
2. **分段**：确定 `onset`、`peak`、`retract_end` 三个帧号，以及满伸停留时长。
3. **拳型**：看轨迹方向（直线 / 水平弧 / 竖直）和峰值肘角。
4. **子类**：按 §3.3 的特征打分，给出子类和置信度。
5. **目标与接触**：峰值帧手腕到对手头部、躯干、拳套关键点的最近距离。
6. **产出**：`PunchEvent` 列表，见 §5。

### M5 学习型分类器 — `perception/action_model.py`（Phase 4，可选）

- 输入：以事件为中心、±0.6 s 的双人骨架序列（含相对坐标）。
- 模型：ST-GCN++ / PoseC3D（pyskl / MMAction2）或轻量 Transformer；Mac 上用 PyTorch MPS 或 MLX 训练，骨架模型参数小，可行。
- 数据：BoxingVI（6,915 个片段、6 种拳型，需先确认许可）+ Studio 中积累的自有标注。
- 精确卡帧：可选 E2E-Spot / T-DEED 做逐帧事件定位。
- 与 M4 规则**加权融合**；两者冲突时降级为 `unknown` 并送人工复核。

### M6 命中判定 — `perception/contact.py`

- 综合三路信号：峰值帧拳到头 / 躯干的距离、对手头部关键点在之后 120 ms 内的后仰加速度、已有的 `impact_transient_db` 击打声。
- 只输出 `landed` / `blocked` / `missed` / `unknown`；不确定时一律 `unknown`，台词不得出现「打中」。

### M7 感知编排 — `perception/run.py` + CLI `perceive`

- 新增子命令：`boxing-explain perceive --fight <slug> --round N [--span a-b]`。
- 默认只处理 P01 选中的候选窗口（省时），可选 `--full-round`。
- **轻量结果**写入 `fights/<slug>/rounds/round_XX/perception.json`（纳入 Git）；重缓存写入 `cache/`。
- 全部结果以「源视频 SHA + 模型版本 + 参数」作为缓存键，与已有的 `EvidenceManifest` 一致。

---

## 5. 数据结构（新增到 `schemas.py`）

```python
class PunchEvent(BaseModel):
    event_id: str                      # "R02-E0137"
    actor: Literal["boxer_A", "boxer_B"]
    hand_side: Literal["left", "right"]
    hand_role: Literal["lead", "rear", "unknown"]
    punch_type: Literal["straight", "hook", "uppercut", "overhand", "unknown"]
    lead_subtype: Literal["jab_flick", "jab_power", "jab_double",
                          "post", "paw", "feint", "none", "unknown"] = "none"
    target: Literal["head", "body", "guard", "unknown"] = "unknown"
    outcome: Literal["landed", "blocked", "missed", "unknown"] = "unknown"
    onset_ms: int; peak_ms: int; end_ms: int
    extension_dwell_ms: int
    features: dict[str, float]         # 伸展比、肘角、肩线转角、前脚位移、腕速峰值...
    confidence: dict[str, float]       # 每个维度独立置信度
    visibility: Literal["clear", "partial", "poor"]
    source: Literal["rule", "model", "fused", "human"]
    human_verified: bool = False

class RoundPerception(BaseModel):
    schema_version: str = "perception@1"
    source_sha256: str
    models: dict[str, str]             # {"pose": "rtmpose-m-halpe26@...", ...}
    stance_timeline: list[StanceSpan]
    events: list[PunchEvent]
```

`MomentBeat` 新增 `event_ids: list[str]`；同时新增 `punch_type`、`lead_subtype` 两个字段，**由事件自动填充**，不再由大模型自由填写。

---

## 6. 现有流水线改造点

| 模块 | 改造 |
|---|---|
| [discovery.py](/Users/murphy/code/ai/boxing-explain/boxing_explain/discovery.py) | 五维多样性排序加入「出拳密度、前手子类多样性、交锋事件」信号，让「刺拳控距」「顶架」这类教学点更容易被选中 |
| [analyze.py](/Users/murphy/code/ai/boxing-explain/boxing_explain/analyze.py) P02 | 提示词注入窗口内的事件表（时间、执行人、前后手、类型、子类、置信度）；VLM 只能确认 / 补充情境（距离、位置、战术意图），**不能改写拳种**；有异议时输出 `contradicted` 和理由，进入人工复核 |
| P03 | 新增「VLM 事实 vs 感知事件」一致性校验，冲突即弃权或降级 |
| P04 | 写稿时每拍必须绑定 `event_ids`；按 §3.2 术语表生成拳种词；子类为 `unknown` 时只用安全说法 |
| [fact_extractor.py](/Users/murphy/code/ai/boxing-explain/boxing_explain/fact_extractor.py) | 固定屏幕框改为按追踪结果的人物 ROI；`dominant_hand` 改由 M3 / M4 结果给出 |
| [pose_chirality.py](/Users/murphy/code/ai/boxing-explain/boxing_explain/pose_chirality.py) | 并入 M2 / M3，保留纯几何函数，避免重复 |
| [linter.py](/Users/murphy/code/ai/boxing-explain/boxing_explain/linter.py) | 新增门禁（见下） |
| [render.py](/Users/murphy/code/ai/boxing-explain/boxing_explain/render.py) / [ui_overlay.py](/Users/murphy/code/ai/boxing-explain/boxing_explain/ui_overlay.py) | 可选 L1 战术画板：慢放时用 Pillow 叠加出拳手腕轨迹和「前手轻刺 / 后手直拳」角标（**不使用 drawtext**）。对外回应质疑最有说服力 |
| Studio（[boxing_explain/studio](/Users/murphy/code/ai/boxing-explain/boxing_explain/studio)） | 在已有的「action inspection」上加事件复核面板：逐事件 0.25x 播放 + 骨骼叠加 + 一键改标签；改动写回 `perception.json`（`source=human`），同时沉淀为评测集和训练集 |
| [eval_harness.py](/Users/murphy/code/ai/boxing-explain/boxing_explain/eval_harness.py) | 新增 `eval/datasets/v2`，支持逐事件评测（见 §7） |

### 新增 Linter 门禁

| 代码 | 级别 | 规则 |
|---|---|---|
| `PUNCH_CLAIM_UNBOUND` | error | 台词出现具体拳种词，但本拍没有绑定事件 |
| `PUNCH_TYPE_MISMATCH` | error | 台词拳种与事件 `punch_type` / `hand_role` 冲突（例如事件是后手直拳，台词写刺拳） |
| `LEAD_SUBTYPE_MISMATCH` | error | 台词子类词与 `lead_subtype` 冲突（例如 `post` 写成刺拳，`jab_flick` 写成重刺 / 前手直拳） |
| `AMBIGUOUS_TERM` | error | 出现「左手直拳」「前手直拳」却没有 `jab_power` 事件支撑；「左手重拳」未定类 |
| `OUTCOME_UNVERIFIED` | error | 台词说「打中 / 命中 / 打仰」，但事件 `outcome != landed` |
| `LOW_CONFIDENCE_CLAIM` | warning | 绑定事件对应维度的置信度 < 0.7，但台词用了具体子类词 |

---

## 7. 数据标注与评测（eval v2）

### 7.1 标注范围

- **第一批（开发集）**：Canelo vs Bivol R1、R2、R7，**每一拳都标**。CompuBox 全场统计约为比沃尔 710 拳、阿瓦雷兹 495 拳，3 个回合约 300 拳。
- **第二批（冻结测试集）**：同场 R10、R11 + Tyson vs Mercedes 一个回合（老录像、低清、不同机位，检验泛化）。
- 测试集一旦冻结，不得根据测试结果反向调参；门槛变更要记录（沿用 17.5 节原则）。

### 7.2 标注流程

1. 先由 M1–M4 预标注，再在 Studio 里逐事件 0.25x 复核修正（预计比从零开始标快 3–5 倍）。
2. 标注规范文档：`eval/datasets/v2/ANNOTATION_GUIDE.md`，附每个子类的正反例截图。
3. 难例必须标 `visibility=poor`，不强行给类型。

### 7.3 指标

- 事件检测 P / R / F1（起始帧 ±2 帧）
- 执行人、前后手准确率；拳型 Macro-F1；前手子类混淆矩阵
- 命中判定准确率；弃权率与覆盖率
- **端到端**：成片台词中拳种主张的人工审核准确率
- 按机位（远景 / 近景 / 背身）分桶报告

### 7.4 基线

Phase 1 先用**现有的 VLM 流水线**在 v2 上跑一次真实基线，用数字回答「现在到底错多少」，作为后续改进的对照。

---

## 8. 运行环境与依赖

| 项 | 方案 |
|---|---|
| 推理依赖 | `rtmlib`、`onnxruntime`（CoreML EP）、`opencv-python-headless`，已在 `pyproject.toml` 的 `pose` 可选依赖里 |
| 运行命令 | `uv run --offline --no-project --python 3.12 --with rtmlib --with onnxruntime --with opencv-python-headless --with pydantic --with pillow --with numpy python -m boxing_explain.cli perceive ...` |
| 模型权重 | rtmlib 首次运行会联网下载 ONNX；需要**一次性预下载**到 `~/.cache/rtmlib`，之后离线运行。写入 AGENTS.md |
| 预估耗时（待实测） | 一个 3 分钟回合 4,500 帧 × 2 人，CoreML 下预计 3–8 分钟；只跑候选窗口时 < 1 分钟 |
| 训练（Phase 4） | PyTorch MPS 或 MLX；骨架模型小，M5 + 24GB 足够 |
| 测试 | 纯几何、规则、Linter 用合成关键点序列写单元测试，保持离线；推理后端缺失时自动跳过并回退 |

> [!WARNING]
> 许可证：YOLOv8 / v10 为 AGPL，优先用 rtmlib 自带的 RTMDet / YOLOX（Apache-2.0）。BoxingVI、BoxMAC 用于训练前需确认数据集许可。

---

## 9. 分阶段实施计划

```mermaid
flowchart LR
    P0["Phase 0 止血（1–2 天）"] --> P1["Phase 1 标注与基线（约 1 周）"]
    P1 --> P2["Phase 2 感知层 MVP（1–2 周）"]
    P2 --> P3["Phase 3 流水线融合 + 可视化（1–2 周）"]
    P3 --> P4["Phase 4 学习型模型（2 周+，可选）"]
    P4 --> P5["Phase 5 跨比赛泛化"]
```

### Phase 0 · 止血（1–2 天）
- 上线 taxonomy v2 枚举、§3.2 术语表、「刺拳控距 / 直拳控距 / 伸臂顶架」三条知识条目。
- Linter 先上**纯文本**的 `AMBIGUOUS_TERM` 门禁（不依赖感知层）。
- 人工复核已发布的 Canelo vs Bivol 8 个回合所有前手、后手描述，列出勘误清单；视情况发勘误视频或置顶评论。
- **验收**：pytest 全绿；勘误清单产出；已发布脚本在新门禁下 0 个 error（修改后）。

### Phase 1 · 标注与真实基线（约 1 周）
- 标注规范 + Studio 标注面板（先做最小版：事件列表 + 0.25x 播放 + 改标签）。
- 完成开发集约 300 拳标注；`eval_harness` 支持 v2 逐事件指标。
- 跑现有 VLM 流水线基线。
- **验收**：v2 数据集冻结哈希；基线报告（各项指标真实数字）。

### Phase 2 · 感知层 MVP（1–2 周）
- M1 追踪 + 身份绑定 → M2 姿态 → M3 站架 → M4 规则出拳检测，以及 M6 命中判定初版。
- CLI `perceive`，产出 `perception.json`；`fact_extractor` 改用人物 ROI。
- **验收**：开发集上执行人 ≥ 95%、前后手 ≥ 93%、事件召回 ≥ 0.80（MVP 门槛）；新增单元测试全绿。

### Phase 3 · 流水线融合与可视化（1–2 周）
- P01–P04 改造、分拍绑定 `event_ids`、Linter 全套事件门禁。
- 渲染支持慢放手腕轨迹 + 前后手 / 子类角标。
- Studio 事件复核面板完善。
- 用新流水线**重做 Canelo vs Bivol 至少 1 个回合**（建议 R2，比沃尔前手用法最丰富），并做一期「刺拳 vs 直拳控距」专题短视频回应质疑。
- **验收**：达到 §0.3 全部门槛；成片通过 `boxing-video-review`（AGENTS.md 双门禁）。

### Phase 4 · 学习型模型（2 周+，可选）
- 用 BoxingVI + 自有标注训练骨架分类器，与规则融合；可选 E2E-Spot 精确卡帧。
- 主动学习：Studio 里人工修正的样本自动回流训练集。
- **验收**：在冻结测试集上，融合模型相对纯规则版有显著提升（拳型 Macro-F1 +5pt 或子类准确率 +5pt）。

### Phase 5 · 跨比赛泛化
- Tyson 系列老录像（4:3、低清、隔行扫描）专项适配：去隔行、超分辨率预处理、降低置信阈值并提高弃权。
- 新比赛接入时，先跑感知层自动预标注，人工抽检 50 拳校准。

---

## 10. 文件变更清单

| 类型 | 路径 |
|---|---|
| 新增 | `boxing_explain/perception/{__init__,tracking,pose,stance,punch_spotter,contact,action_model,run}.py` |
| 新增 | `tests/test_perception_{stance,spotter,tracking,contact}.py`、`tests/test_linter_punch_terms.py` |
| 新增 | `eval/datasets/v2/{cases,gold,ANNOTATION_GUIDE.md}`、`fights/<slug>/rounds/round_XX/perception.json` |
| 修改 | `schemas.py`（`PunchEvent`、`RoundPerception`、`MomentBeat.event_ids` / `punch_type` / `lead_subtype`、`Fighter` 颜色字段） |
| 修改 | `knowledge.py` + `knowledge/boxing_terms.json`（taxonomy@2、术语表、新知识条目） |
| 修改 | `linter.py`、`analyze.py`、`discovery.py`、`fact_extractor.py`、`pose_chirality.py`、`eval_harness.py`、`cli.py`、`pipeline.py` |
| 修改 | `render.py`、`ui_overlay.py`（轨迹 / 角标叠加）、`studio/*`（事件复核面板） |
| 修改 | `AGENTS.md`、`docs/architecture.md`、`.agents/skills/boxing-round-production`（新增 `perceive` 步骤与模型预下载说明） |

---

## 11. 风险与应对

| 风险 | 应对 |
|---|---|
| 背身、遮挡导致姿态左右互换 | 时序一致性纠错 + 追踪 ID 约束；`visibility=poor` 时强制弃权 |
| 正面机位下勾拳和直拳的 2D 投影难区分 | 结合肘角 + 轨迹曲率 + 多帧；置信度低时只说「前手出拳」 |
| 切镜头、慢动作回放混入 | 复用 `detect_scene_cuts` 与 dHash 回放标记；回放片段不参与事件统计 |
| 搂抱、贴身短打误检 | 两人躯干距离小于阈值时进入「内围模式」，提高检测阈值，只报告可确认的事件 |
| 25 fps 运动模糊 | 以手腕轨迹和肘角为主（对模糊不敏感），不依赖单帧外观 |
| 老录像画质差 | Phase 5 专项预处理；提高弃权率而不是硬判 |
| 工作量超预期 | Phase 0–3 先交付规则版即可解决本次质疑；Phase 4 视效果再投入 |

---

## 12. 需要你确认的决策

1. **人工标注投入**：Phase 1 需要你（或你指定的懂拳的人）在 Studio 里复核约 300 拳的预标注，预计 3–5 小时。可以接受吗？
2. **已发布视频**：Phase 0 出勘误清单后，是否发勘误视频 / 置顶评论？
3. **Phase 4 是否纳入本期**：还是先做到 Phase 3（规则版感知层）再评估？
4. **成片是否叠加骨骼 / 轨迹可视化**：建议在精讲慢放里默认开启，作为「看得见的证据」。
