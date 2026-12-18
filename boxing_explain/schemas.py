"""Pydantic 数据结构：既是 Claude 结构化输出的 schema，也是各阶段落盘的 JSON 格式。

所有时间都是相对原视频开头的秒数（float）。
"""

from typing import Literal, Optional

from pydantic import BaseModel, Field


# ---------- 回合切分 ----------

class Fighter(BaseModel):
    name: str = Field(description="选手姓名；不知道就写 'A' / 'B'")
    appearance: str = Field(description="可在画面中辨认的外观：短裤颜色、拳套颜色、肤色、纹身、发型等")
    stance: Literal["orthodox", "southpaw", "switch", "unknown"] = Field(
        default="unknown",
        description="架势：orthodox=右势(左前右后)/southpaw=左势(右前左后)/switch=左右切换/unknown=未知",
    )
    trunk_color: Optional[str] = Field(
        default=None,
        description="结构化短裤主色（如 white / black / blue / red / pink），供感知层 HSV 外观身份绑定",
    )
    glove_color: Optional[str] = Field(
        default=None,
        description="结构化拳套主色（如 red / white / burgundy / black / blue）",
    )


class TimelineSpan(BaseModel):
    start: float
    end: float
    state: Literal["live", "break", "replay", "other"] = Field(
        description="live=回合进行中（含裁判读秒、暂停）；break=回合间休息/角落；"
        "replay=转播方插入的慢镜头回放；other=入场、介绍、广告、赛后采访等"
    )
    round_hint: Optional[int] = Field(
        default=None, description="画面字幕或解说中能确认的回合号，确认不了就填 null"
    )


class TimelineBatch(BaseModel):
    spans: list[TimelineSpan]
    fighters: list[Fighter] = Field(description="能看出来的选手（最多 2 人），看不出来就给空列表")


class Round(BaseModel):
    number: int
    start: float
    end: float


class Segmentation(BaseModel):
    fighters: list[Fighter]
    rounds: list[Round]


# ---------- 回合分析 ----------

Category = Literal[
    "offense", "defense", "counter", "footwork", "ring_control",
    "clinch", "knockdown", "combination", "feint", "body_work",
]


class CandidateMoment(BaseModel):
    start: float
    end: float
    category: Category
    title: str = Field(description="中文短标题，≤12 字，例如 '刺拳-右直拳打下巴'")
    why: str = Field(description="为什么这一段值得拳击学习者看")


class RoundOverview(BaseModel):
    summary: str = Field(description="本回合的战术走向，中文 2-4 句")
    edge: str = Field(description="谁占优以及原因，中文 1-2 句")
    candidates: list[CandidateMoment]


class MomentDetail(BaseModel):
    start: float = Field(description="修正后的动作起点")
    end: float = Field(description="修正后的动作终点")
    key_time: float = Field(description="最适合定格讲解的那一帧时间（如拳头接触瞬间）")
    actor: str = Field(description="主动方选手名")
    techniques: list[str] = Field(description="涉及的技术，如 ['刺拳', '后手直拳', '下潜']")
    narration: str = Field(description="中文口语解说词，面向拳击学习者，讲清动作细节和战术意图")
    teaching_point: str = Field(description="定格时显示的要点，中文 ≤20 字")
    confidence: Literal["high", "medium", "low"] = Field(
        description="对画面判断的把握；看不清、遮挡、不确定出拳类型时选 low"
    )


class ZoomSpec(BaseModel):
    """局部放大特写指令（归一化中心坐标与放大倍数）。"""
    scale: float = Field(default=1.0, ge=1.0, le=2.5, description="放大倍数，例如 1.5 表示 1.5 倍特写")
    cx: float = Field(default=0.5, ge=0.0, le=1.0, description="聚焦中心横坐标（0-1）")
    cy: float = Field(default=0.5, ge=0.0, le=1.0, description="聚焦中心纵坐标（0-1）")


class StatCardSpec(BaseModel):
    """自绘半透明高对比统计卡片规格（替代依赖转播原画角落字幕）。"""
    title: str
    left_label: str
    left_value: str
    right_label: str
    right_value: str
    subtitle: str = ""


class CommentaryLine(BaseModel):
    """完整回合原速播放期间的伴随式解说词。"""
    start: float = Field(description="该句解说开始切入的原视频秒数")
    text: str = Field(description="中文口语伴随解说词（轻松看球聊天风格，1-2 句）")
    visual_anchor_ms: Optional[tuple[int, int]] = Field(
        default=None,
        description="可选视觉锚点原视频区间 (start_ms, end_ms)，用于绑定转播弹窗/画面角落事件",
    )
    anchor_frame: Optional[str] = Field(
        default=None,
        description="可选视觉锚点核验帧路径或证据别名",
    )
    stat_card: Optional[StatCardSpec] = Field(
        default=None,
        description="可选自绘统计卡片，在伴随解说播放期间叠加于画面安全区",
    )


class FreezeAnnotation(BaseModel):
    """L0.5 定格帧战术画板标注指令（相对原始 16:9 画面的归一化 [0, 1] 坐标）。"""
    kind: Literal["circle", "arrow", "spotlight", "callout"]
    color: Literal["red", "gold", "cyan", "white"] = "gold"
    x: float = Field(ge=0.0, le=1.0, description="焦点或起点归一化横坐标")
    y: float = Field(ge=0.0, le=1.0, description="焦点或起点归一化纵坐标")
    r: Optional[float] = Field(
        default=None, ge=0.02, le=0.35, description="circle / spotlight 半径（相对画面高度）"
    )
    x2: Optional[float] = Field(default=None, ge=0.0, le=1.0, description="arrow 终点横坐标")
    y2: Optional[float] = Field(default=None, ge=0.0, le=1.0, description="arrow 终点纵坐标")
    label: Optional[str] = Field(default=None, max_length=16, description="极简标签，如 '前脚占外侧'")


# ---------- 第一性原理物理事实（手性/拳重）----------

HandSide = Literal["left", "right", "both", "none", "unknown"]
PowerLevel = Literal["feint_post", "light_probe", "crisp_snap", "heavy_power", "defense_move"]


class MomentBeat(BaseModel):
    """精讲分拍锚点：将一句解说词精确绑定到一段慢放/点刹定格/原速动作或一帧定格画面。"""
    mode: Literal["freeze", "slow", "normal", "step"] = Field(
        default="slow",
        description=(
            "step=点刹定格流（以 play_speed 从 start 播到触点帧 end 后立刻原地定格直至本句念完）；"
            "freeze=在 start 帧定格讲解；slow=从 start 匀速慢放到 end；normal=原速回看"
        ),
    )
    start: float = Field(description="该节拍对应的原视频起始秒数（freeze 模式即定格帧时间）")
    end: Optional[float] = Field(
        default=None,
        description="该节拍对应的原视频结束/触点秒数（step/slow/normal 模式必填且 > start；freeze 模式忽略）",
    )
    play_speed: float = Field(
        default=0.60,
        ge=0.25,
        le=1.0,
        description="仅 step 模式生效：推进到触点帧的播放倍速（默认 0.60x 干脆利落，到位即冻住）",
    )
    text: str = Field(description="该节拍精确同步的中文口语解说词（step 模式建议 4-12 字极短动作词）")
    fact_ids: list[str] = Field(default_factory=list, description="本拍实际展示的已复核事实 ID；不能仅在整段引用")
    claim_kind: Literal["observation", "counter", "causal", "theory"] = Field(
        default="observation", description="counter/causal 必须同时展示前因和后果；theory 必须明确是通用练习建议"
    )
    feet_visible: Literal["visible", "not_visible", "unknown"] = Field(
        default="unknown", description="最终构图能否完整看到双方脚部；讲具体步法必须 visible"
    )
    show_teaching_point: bool = Field(
        default=False,
        description="是否在该节拍显示金色教学要点横幅（通常设在最后一条 freeze 总结拍）",
    )
    zoom: Optional[ZoomSpec] = Field(
        default=None,
        description="可选局部放大覆盖；为 None 时继承 Moment.zoom",
    )
    annotations: list[FreezeAnnotation] = Field(
        default_factory=list,
        description="L0.5 定格战术标注（仅 freeze 模式绘制，单帧建议 ≤ 2 个）",
    )
    actor: Optional[str] = Field(default=None, description="本拍动作执行方选手名")
    hand: Optional[HandSide] = Field(
        default=None,
        description=(
            "出拳/动作手别：left=左手(右势前手)/right=右手(右势后手)/both=双手抱架/none=纯步法闪躲"
        ),
    )
    power_level: Optional[PowerLevel] = Field(
        default=None,
        description=(
            "物理发力等级：feint_post(虚晃/伸臂顶架) / light_probe(轻刺点控) / "
            "crisp_snap(冷脆快拳) / heavy_power(蹬转重拳) / defense_move(纯防守移动)"
        ),
    )
    torso_view: Literal["chest_visible", "back_visible", "side_profile", "unknown"] = Field(
        default="unknown",
        description="躯干朝向视角：chest_visible / back_visible / side_profile / unknown",
    )
    stationary_guard_hand: Literal["left", "right", "neither", "unknown"] = Field(
        default="unknown",
        description="出拳瞬间停留在护头/下巴位的静止防守手别",
    )
    hand_verified: Optional[bool] = Field(
        default=None,
        description="是否已完成逐帧手性核验；为 False 时禁止台词出现明确左右/前后手词",
    )
    event_ids: list[str] = Field(
        default_factory=list,
        description="本拍绑定的感知层 PunchEvent.event_id 列表（taxonomy@2 证据门禁）",
    )
    hand_role: Optional[Literal["lead", "rear", "unknown"]] = Field(
        default=None,
        description="由站架+手别推出的前手/后手角色（由感知层自动填充）",
    )
    punch_type: Optional[Literal["straight", "hook", "uppercut", "overhand", "unknown"]] = Field(
        default=None,
        description="拳型分类（由感知层自动填充）",
    )
    lead_subtype: Optional[
        Literal["jab_flick", "jab_power", "jab_double", "post", "paw", "feint", "none", "unknown"]
    ] = Field(
        default=None,
        description="前手直线家族子类（轻刺/重刺·前手直拳/双刺/伸臂顶架/拍挡/虚晃）",
    )


class Moment(BaseModel):
    """最终剪辑使用的教学精讲片段（候选 + 精看结果合并）。"""
    category: Category
    title: str
    start: float
    end: float
    key_time: float
    actor: str
    techniques: list[str]
    narration: str
    teaching_point: str
    confidence: Literal["high", "medium", "low"]
    enabled: bool = True
    zoom: Optional[ZoomSpec] = None
    beats: list[MomentBeat] = Field(
        default_factory=list,
        description="分拍锚定列表；非空时按节拍逐拍精确同步音画，替代匀速双遍循环模式",
    )
    replay_normal_after: bool = Field(
        default=False,
        description="拆解结束后是否紧接一段 1.0x 原速纯现场原声重播（先拆透再原速回味，强化顿悟感）",
    )
    setup_cause: str = Field(
        default="",
        description="前置铺垫与因果（为什么这一招能打成，或对手暴露了什么习惯/空档）",
    )
    practical_drill: str = Field(
        default="",
        description="给业余爱好者的实战/打靶迁移启示（怎么练、怎么用或怎么防）",
    )
    evidence_refs: list[str] = Field(
        default_factory=list,
        description="事实证据锚点（如 原解说字幕时间戳、12fps 精看帧区间、manifest 证据帧区间）",
    )
    manifest_id: Optional[str] = Field(
        default=None, description="支撑该精讲片段的最终 EvidenceManifest ID"
    )
    verified_facts: list[dict] = Field(
        default_factory=list,
        description="经 P03 独立复核为 supported 的客观事实快照",
    )
    limitations: list[str] = Field(
        default_factory=list,
        description="遮挡/机位导致无法确认的技术细节说明",
    )
    reobserve_count: int = Field(
        default=0, ge=0, description="触发受控自适应复看的次数（0-2）"
    )


class RoundAnalysis(BaseModel):
    number: int
    start: float
    end: float
    summary: str
    edge: str
    intro_narration: str
    outro_narration: str
    lessons: list[str]
    moments: list[Moment]
    commentary: list[CommentaryLine] = Field(
        default_factory=list,
        description="完整回合伴随式解说词列表；非空时默认以“完整回合陪看 + 教学精讲插播”模式渲染",
    )
    round_theme: str = Field(
        default="",
        description="本回合核心战术看点（≤20 字），在完整回合开场标题卡中展示，帮助观众带着问题看比赛",
    )
    visual_style: Literal["classic", "clean"] = Field(
        default="classic",
        description="classic=带角标/横幅/片尾卡教学风；clean=对标实战拉片风（零角标、无转场黑场、紧凑描边字幕、硬切直连）",
    )
    pre_round_start: Optional[float] = Field(
        default=None,
        description="可选赛前画面起点秒数（< start），用于在铃响前铺垫背景介绍与档案卡，不影响正式回合统计与感知窗口",
    )
    source_audio_mode: Literal["duck", "mute"] = Field(
        default="duck",
        description="原视频音轨模式：duck=保留原声并在解说时压低；mute=完全静音原视频底噪，仅保留中文解说与转场音效",
    )
    transition_style: Literal["none", "fade_whoosh", "stinger"] = Field(
        default="none",
        description="正常解说与回放精讲之间的转场样式：none=沿用默认；fade_whoosh=柔暗淡入淡出+轻过渡音；stinger=0.45s 广播级过渡提示卡+轻音效",
    )

    def effective_live_start(self) -> float:
        """返回完整回合首段原速画面的实际起点（若配置了合法赛前起点则从赛前画面起播）。"""
        if self.pre_round_start is not None and 0.0 <= self.pre_round_start < self.start:
            return float(self.pre_round_start)
        return float(self.start)


# ---------- 运动学与声学物理事实提取结果 ----------


class BeatPhysicalFacts(BaseModel):
    """单拍实测物理事实（纯 ffmpeg + numpy 测得，供 linter 交叉校验手脚/拳重标签）。"""
    beat_index: int = Field(description="对应 Moment.beats 的 1-based 序号（与 analysis.json 完全一致）")
    start: float = Field(description="该拍原视频起始秒数")
    end: float = Field(description="该拍原视频结束/触点秒数")
    peak_motion_speed: float = Field(ge=0.0, le=100.0, description="上肢交锋核心区相邻帧位移速率 95 分位（归一化 0-100）")
    motion_blur_drop: float = Field(ge=0.0, le=100.0, description="高速帧相对静止帧的水平梯度高频能量下降量（动态模糊程度 0-100）")
    contact_dwell_ms: int = Field(ge=0, description="触点邻域内最长连续低变化驻留时长（毫秒，1 帧 = 40ms）")
    torso_turn_score: float = Field(ge=0.0, description="腰胯带在整拍内的外观变化幅度（转胯送肩强度）")
    target_recoil_score: float = Field(ge=0.0, description="触点后上半身受迫运动能量")
    impact_transient_db: float = Field(description="100-2500Hz 皮革击打频段 20ms 峰值包络相对底噪突显度（dB，全静音为 0.0）")
    suggested_power_level: PowerLevel = Field(description="依据五维物理量判定的发力等级")
    dominant_hand: Literal["left", "right", "unknown"] = Field(
        default="unknown",
        description="实测主导运动手别（left / right / unknown），用于与脚本 hand 字段交叉校验",
    )
    hand_displacement_ratio: Optional[float] = Field(
        default=None,
        description="主导手相对另一侧的位移比值",
    )


class HudOverlayEvent(BaseModel):
    """转播画面角落 HUD/统计卡片自动检测事件。"""
    region: str
    start: float
    end: float
    confidence: float = 1.0


class MomentPhysicalFacts(BaseModel):
    moment_index: int = Field(description="启用精讲点的 1-based 序号")
    title: str
    start: float
    end: float
    slow8x_video: str = Field(description="0.125x 运动尾迹检验视频相对路径")
    audio_1x: str = Field(description="1.0x 原声切片相对路径")
    beats: list[BeatPhysicalFacts] = Field(default_factory=list)


class RoundPhysicalFacts(BaseModel):
    schema_version: str = "1.0"
    round_number: int
    moments: list[MomentPhysicalFacts] = Field(default_factory=list)
    hud_overlays: list[HudOverlayEvent] = Field(default_factory=list)

    def beat_facts(self, moment_index: int, beat_index: int) -> BeatPhysicalFacts | None:
        for m in self.moments:
            if m.moment_index == moment_index:
                for b in m.beats:
                    if b.beat_index == beat_index:
                        return b
        return None


# ---------- 感知层结构化输出（v2：追踪 → 姿态 → 站架 → 出拳事件） ----------

class StanceSpan(BaseModel):
    """选手站架时间段（用于把解剖学左/右手映射为前手/后手，支持换架检测）。"""

    actor: Literal["boxer_A", "boxer_B"]
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    stance: Literal["orthodox", "southpaw", "unknown"]
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class PunchEvent(BaseModel):
    """单个检测到的出拳或前手控距事件（感知层核心事实单元）。"""

    event_id: str = Field(description="回合内唯一编号，如 R01-E0012")
    actor: Literal["boxer_A", "boxer_B"]
    hand_side: Literal["left", "right"]
    hand_role: Literal["lead", "rear", "unknown"] = "unknown"
    punch_type: Literal["straight", "hook", "uppercut", "overhand", "unknown"] = "unknown"
    lead_subtype: Literal[
        "jab_flick", "jab_power", "jab_double", "post", "paw", "feint", "none", "unknown"
    ] = "none"
    target: Literal["head", "body", "guard", "unknown"] = "unknown"
    outcome: Literal["landed", "blocked", "missed", "unknown"] = "unknown"
    onset_ms: int = Field(ge=0)
    peak_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    extension_dwell_ms: int = Field(default=0, ge=0)
    features: dict[str, float] = Field(
        default_factory=dict,
        description="可解释运动学/声学特征（ext_ratio, elbow_angle_deg, shoulder_turn_deg 等）",
    )
    confidence: dict[str, float] = Field(
        default_factory=dict,
        description="各维度独立置信度（actor, hand_role, punch_type, lead_subtype, outcome）",
    )
    visibility: Literal["clear", "partial", "poor"] = "partial"
    source: Literal["rule", "model", "fused", "human"] = "rule"
    human_verified: bool = False
    notes: str = ""


class DefenseEvent(BaseModel):
    """P1 防守、抱架状态变化与受击头部后仰事件（与 PunchEvent 互补，对齐老教练拆解维度）。"""

    event_id: str = Field(description="回合内唯一编号，如 R01-D0005")
    actor: Literal["boxer_A", "boxer_B"]
    kind: Literal["guard_drop", "slip", "duck", "shoulder_roll", "head_snap", "retract_low"]
    hand_role: Literal["lead", "rear", "both", "none", "unknown"] = "none"
    start_ms: int = Field(ge=0)
    peak_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    severity: float = Field(default=0.0, ge=0.0, description="归一化幅度（躯干尺度或角度）")
    confidence: float = Field(default=0.7, ge=0.0, le=1.0)
    related_punch_id: Optional[str] = None
    description: str = ""


class HabitPattern(BaseModel):
    """P2 跨时间段重复出现的技战术习惯与漏洞聚合（如「上步掉后手抱架吃刺拳」）。"""

    pattern_id: str
    actor: Literal["boxer_A", "boxer_B"]
    kind: Literal[
        "rear_guard_drop_on_advance",
        "jab_retract_to_waist",
        "stepping_vs_stationary_jab",
        "low_guard_fatigue",
    ]
    count: int = Field(ge=0)
    punished_count: int = Field(default=0, ge=0, description="伴随 0.8s 内受击/头部后仰的次数")
    evidence_event_ids: list[str] = Field(default_factory=list)
    summary: str = ""


class RoundPerception(BaseModel):
    """单回合确定性感知层产物（轻量 JSON 落盘于 fights/<slug>/rounds/round_XX/perception.json）。"""

    schema_version: str = "perception@1"
    round_number: int = 1
    fps: float = 25.0
    start_ms: int = 0
    end_ms: int = 0
    source_sha256: str = ""
    boxer_names: dict[str, str] = Field(
        default_factory=dict,
        description="{'boxer_A': '...', 'boxer_B': '...'} 映射",
    )
    models: dict[str, str] = Field(
        default_factory=dict,
        description="使用的感知模型与版本，如 {'pose': 'rtmpose-halpe26', 'action': 'rule@1'}",
    )
    stance_timeline: list[StanceSpan] = Field(default_factory=list)
    events: list[PunchEvent] = Field(default_factory=list)
    defense_events: list[DefenseEvent] = Field(default_factory=list)
    habit_patterns: list[HabitPattern] = Field(default_factory=list)
    frozen_frame_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    cache_tracks_path: str = ""
    cache_poses_path: str = ""

    def event_by_id(self, event_id: str) -> PunchEvent | None:
        for ev in self.events:
            if ev.event_id == event_id:
                return ev
        return None

    def events_in_window(self, start_ms: int, end_ms: int) -> list[PunchEvent]:
        return [
            ev
            for ev in self.events
            if ev.end_ms >= start_ms and ev.onset_ms <= end_ms
        ]


class RoundWrapUp(BaseModel):
    intro_narration: str = Field(description="片头口语解说，中文 2-3 句，交代本回合看点")
    outro_narration: str = Field(description="片尾口语总结，中文 2-3 句")
    lessons: list[str] = Field(description="给学习者的 2-4 条可练习的要点，每条 ≤20 字")


# ---------- TTS Stage 清单协议（解耦配音与渲染） ----------

class SubtitleSpanModel(BaseModel):
    start: float
    end: float
    text: str


class NarrationItem(BaseModel):
    key: str = Field(description="语义键，如 'live_01', 'moment_01_b02', 'outro'")
    text: str
    audio_path: str = Field(description="相对 cache/<slug>/round_XX/ 或绝对路径")
    duration: float
    cps: float = Field(default=0.0, description="实测语速（汉字/秒）")
    tail_db: Optional[float] = Field(default=None, description="末尾 80ms RMS 响度（dB）")
    asr_cer: Optional[float] = Field(default=None, description="可选本地 ASR 回译字符错误率")
    asr_tail_ok: Optional[bool] = Field(default=None, description="可选本地 ASR 尾字完整性检查")
    needs_human_listen: bool = False
    subtitles: list[SubtitleSpanModel] = Field(default_factory=list)


class NarrationManifest(BaseModel):
    schema_version: str = "1.0"
    round_number: int
    backend: str
    voice: str
    items: dict[str, NarrationItem] = Field(default_factory=dict)


# ---------- TimelinePlanner 求解器协议 ----------

class ScheduledCommentary(BaseModel):
    key: str
    orig_start: float
    rel_start: float
    duration: float
    recommended_atempo: float = 1.0


class LiveSegmentPlan(BaseModel):
    seg_index: int
    start: float
    end: float
    duration: float
    speech_duration: float
    silence_ratio: float
    pre_moment_gap: Optional[float] = None
    scheduled: list[ScheduledCommentary] = Field(default_factory=list)


class BeatTimingPlan(BaseModel):
    beat_index: int
    key: str
    mode: Literal["freeze", "slow", "normal", "step"]
    total_dur: float
    speed: float
    play_dur: float
    hold_dur: float


class MomentPlan(BaseModel):
    moment_index: int
    title: str
    trigger_t: float
    beats: list[BeatTimingPlan] = Field(default_factory=list)


class OverflowFixRequest(BaseModel):
    key: str
    seg_index: int
    text: str
    audio_duration: float
    available_duration: float
    suggested_max_chars: int


class BeatTimingFix(BaseModel):
    key: str
    hold_duration: float
    max_hold_duration: float
    suggested_max_chars: int
    message: str


class TimelinePlan(BaseModel):
    schema_version: str = "1.0"
    round_number: int
    full_mode: bool
    live_segments: list[LiveSegmentPlan] = Field(default_factory=list)
    moments: list[MomentPlan] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    overflow_fixes: list[OverflowFixRequest] = Field(default_factory=list)
    timing_fixes: list[BeatTimingFix] = Field(default_factory=list)
    blocking_errors: list[str] = Field(default_factory=list)

    @property
    def renderable(self) -> bool:
        return not (self.overflow_fixes or self.timing_fixes or self.blocking_errors)

    @property
    def ok(self) -> bool:
        return self.renderable and not self.warnings


# ---------- Pre-TTS Linter & Automated Audit 协议 ----------

class LintIssue(BaseModel):
    severity: Literal["error", "warning"]
    code: str
    location: str
    message: str
    suggestion: str = ""


class AuditReport(BaseModel):
    schema_version: str = "1.0"
    round_number: int
    video_path: str
    width: int = 0
    height: int = 0
    duration: float = 0.0
    size_mb: float = 0.0
    warnings: list[str] = Field(default_factory=list)
    lint_issues: list[LintIssue] = Field(default_factory=list)
    needs_human_listen: list[str] = Field(default_factory=list)
    needs_human_visual: list[str] = Field(default_factory=list)
    sync_sheets: list[str] = Field(default_factory=list)
    audit_frames: list[str] = Field(default_factory=list)
    edit_map_path: Optional[str] = Field(
        default=None, description="本次成片对应的 edit_map.json 路径（源毫秒↔成品毫秒映射）"
    )
    video_sha256: str = ""
    analysis_sha256: str = ""

    @property
    def automated_passed(self) -> bool:
        return not self.warnings and not any(i.severity == "error" for i in self.lint_issues)

    @property
    def passed(self) -> bool:
        return (
            self.automated_passed
            and not self.needs_human_listen
            and not self.needs_human_visual
        )
