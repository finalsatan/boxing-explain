"""Pydantic 数据结构：既是 Claude 结构化输出的 schema，也是各阶段落盘的 JSON 格式。

所有时间都是相对原视频开头的秒数（float）。
"""

from typing import Literal, Optional

from pydantic import BaseModel, Field


# ---------- 回合切分 ----------

class Fighter(BaseModel):
    name: str = Field(description="选手姓名；不知道就写 'A' / 'B'")
    appearance: str = Field(description="可在画面中辨认的外观：短裤颜色、拳套颜色、肤色、纹身、发型等")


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


class CommentaryLine(BaseModel):
    """完整回合原速播放期间的伴随式解说词。"""
    start: float = Field(description="该句解说开始切入的原视频秒数")
    text: str = Field(description="中文口语伴随解说词（轻松看球聊天风格，1-2 句）")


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


class RoundWrapUp(BaseModel):
    intro_narration: str = Field(description="片头口语解说，中文 2-3 句，交代本回合看点")
    outro_narration: str = Field(description="片尾口语总结，中文 2-3 句")
    lessons: list[str] = Field(description="给学习者的 2-4 条可练习的要点，每条 ≤20 字")
