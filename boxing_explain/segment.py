"""把整场视频切成回合。

做法：每 3 秒抽一帧拼成带时间戳的网格图，分批交给 Claude 标注时间轴状态
（live / break / replay / other），再用规则把 live 段合并成回合：
回合之间至少有约 60 秒非 live 时间，回合内的插播回放一般远短于这个长度。
"""

from collections import Counter
from pathlib import Path

from . import llm
from .download import Cue, transcript_window
from .media import contact_sheets, duration, extract_frames
from .schemas import Fighter, Round, Segmentation, TimelineBatch, TimelineSpan

SAMPLE_EVERY = 3.0      # 秒
SHEETS_PER_CALL = 12    # 每次请求的网格图数量（每张 16 帧 = 48 秒）
SPLIT_GAP = 30.0        # 非 live 超过这么久就认为回合结束
MIN_ROUND = 45.0        # live 总时长低于此值的段落丢弃（入场、误判）

SYSTEM = """你是专业的拳击比赛视频分析员。你会看到按时间顺序排列的视频截帧网格，\
每个小格左上角的黄色数字是该帧在原视频中的秒数。

任务：给出这段时间的状态时间轴。
- live：回合进行中，选手在场上交手（包括裁判读秒、短暂暂停、医生检查）。
- break：回合间休息，选手坐在角落、教练处理、举牌女郎。
- replay：转播方插入的慢镜头/多角度回放（画面常有回放标识、过渡特效、明显慢动作）。
- other：入场仪式、介绍、广告、演播室、赛后采访等。

要求：时间轴覆盖输入的完整时间范围，相邻段首尾相接，不要遗漏；\
同一状态的连续帧合并成一段。只有画面字幕（如 ROUND 3）或解说词明确时才填 round_hint。"""


def _label_batch(sheets, cues: list[Cue], title: str, known: list[Fighter]) -> TimelineBatch:
    t0, t1 = sheets[0][1], sheets[-1][2] + SAMPLE_EVERY
    content: list[dict] = [{"type": "text", "text": f"视频标题：{title}\n本批时间范围：{t0:.0f}s – {t1:.0f}s，每 {SAMPLE_EVERY:.0f} 秒一帧。"}]
    if known:
        content.append({"type": "text", "text": "已识别的选手：" + "；".join(f"{f.name}（{f.appearance}）" for f in known)})
    tr = transcript_window(cues, t0, t1)
    if tr:
        content.append({"type": "text", "text": f"<commentary>\n{tr}\n</commentary>\n（解说字幕可能有识别错误，仅作参考）"})
    for img, _, _ in sheets:
        content.append(llm.image_block(img))
    content.append({"type": "text", "text": "请输出这段时间的状态时间轴，并描述你能辨认出的选手外观。"})
    return llm.ask(SYSTEM, content, TimelineBatch, effort="medium")


def merge_rounds(spans: list[TimelineSpan]) -> list[Round]:
    live = sorted((s for s in spans if s.state == "live" and s.end > s.start), key=lambda s: s.start)
    groups: list[list[TimelineSpan]] = []
    for s in live:
        if groups and s.start - groups[-1][-1].end <= SPLIT_GAP:
            groups[-1].append(s)
        else:
            groups.append([s])

    rounds: list[Round] = []
    for g in groups:
        if sum(s.end - s.start for s in g) < MIN_ROUND:
            continue
        start, end = g[0].start, g[-1].end
        hints = [s.round_hint for s in spans if s.round_hint and s.start < end and s.end > start - SPLIT_GAP]
        hint = Counter(hints).most_common(1)[0][0] if hints else None
        rounds.append(Round(number=hint or 0, start=start, end=end))

    # 没有回合号提示，或回合号不递增时，按顺序编号
    nums = [r.number for r in rounds]
    if 0 in nums or nums != sorted(set(nums)):
        for i, r in enumerate(rounds, 1):
            r.number = i
    return rounds


def segment(
    video: Path,
    cues: list[Cue],
    title: str,
    out: Path,
    *,
    force: bool = False,
    log=print,
) -> Segmentation:
    if out.exists() and not force:
        return Segmentation.model_validate_json(out.read_text())

    total = duration(video)
    log(f"抽帧：每 {SAMPLE_EVERY:.0f} 秒一帧，共约 {int(total / SAMPLE_EVERY)} 帧")
    frames = extract_frames(video, 0, total, fps=1 / SAMPLE_EVERY, width=320)
    sheets = contact_sheets(frames, cols=4, rows=4, label_fmt="{:.0f}s")

    spans: list[TimelineSpan] = []
    fighters: list[Fighter] = []
    for k in range(0, len(sheets), SHEETS_PER_CALL):
        batch = sheets[k:k + SHEETS_PER_CALL]
        log(f"  标注时间轴 {batch[0][1]:.0f}s – {batch[-1][2]:.0f}s")
        res = _label_batch(batch, cues, title, fighters)
        spans.extend(res.spans)
        if len(res.fighters) > len(fighters):
            fighters = res.fighters

    seg = Segmentation(fighters=fighters, rounds=merge_rounds(spans))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(seg.model_dump_json(indent=2))
    (out.parent / "timeline.json").write_text(
        "[\n" + ",\n".join(s.model_dump_json() for s in spans) + "\n]"
    )
    return seg
