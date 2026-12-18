"""渲染前时间轴求解器（TimelinePlanner）。

在 TTS Stage 产出真实音频时长（NarrationManifest）之后、ffmpeg 渲染之前执行：
1. 用真实音频时长预排布每个原速段的伴随解说，提前拦截重叠、段尾溢出与精讲前留白不足；
2. 轻微超窗时支持安全范围内的时间前移与 atempo 微调自愈（<= 1.12x），严重超窗时输出
   OverflowFixRequest 供上层流水线定向精简该单句，避免渲染到一半报错中断；
3. 计算每个 MomentBeat 的精确慢放速率与尾部静帧补齐时长，落盘 timeline_plan.json。
"""

from __future__ import annotations

import math
from pathlib import Path

from .schemas import (
    BeatTimingPlan,
    BeatTimingFix,
    LiveSegmentPlan,
    MomentBeat,
    MomentPlan,
    NarrationManifest,
    OverflowFixRequest,
    RoundAnalysis,
    ScheduledCommentary,
    TimelinePlan,
)
from .quality import MAX_ACTION_HOLD, MAX_FREEZE_HOLD, MAX_HOLD_RATIO

MIN_BEAT_SPEED = 0.25
BEAT_GAP = 0.20
BEAT_END_PAD = 0.45
STEP_GAP = 0.08
STEP_END_PAD = 0.22
MIN_LINE_GAP = 0.45
SEG_END_PAD = 0.35


def commentary_belongs_to_segment(
    line_start: float,
    seg_start: float,
    seg_end: float,
    *,
    has_following_moment: bool,
) -> bool:
    """判定伴随解说是否归属当前原速段，闭合 [seg_end - 1.2, seg_end - 0.5) 盲区。"""
    lower = seg_start - 0.5
    if has_following_moment:
        return lower <= line_start < seg_end - 0.5
    return lower <= line_start <= seg_end


def beat_timing_fix(beat: MomentBeat, clip_dur: float, *, key: str, is_last: bool) -> BeatTimingFix | None:
    bt = plan_beat_timing(beat, clip_dur, is_last=is_last)
    limit = MAX_FREEZE_HOLD if beat.mode == "freeze" else MAX_ACTION_HOLD
    if bt["hold_dur"] <= limit:
        return None
    available = max(.2, bt["play_dur"] + limit - (STEP_END_PAD if beat.mode == "step" else BEAT_END_PAD))
    return BeatTimingFix(key=key, hold_duration=round(bt["hold_dur"], 3), max_hold_duration=limit,
        suggested_max_chars=max(1, int(available * len(beat.text.strip()) / max(.2, clip_dur) * .9)),
        message="定格超长：缩短本拍台词，或移到有完整动作证据的连续慢放/片尾；禁止截音频或自动补写动作")


def plan_beat_timing(beat: MomentBeat, clip_dur: float, *, is_last: bool = False) -> dict[str, float]:
    """计算单个精讲节拍的精确视频时长、慢放速率与尾部静帧补齐时长。"""
    if beat.mode == "step":
        pad = STEP_END_PAD if is_last else STEP_GAP
        act_end = beat.end if (beat.end is not None and beat.end > beat.start + 0.03) else beat.start + 0.24
        act_dur = max(0.04, act_end - beat.start)
        speed = max(0.25, min(1.0, beat.play_speed))
        play_dur = act_dur / speed
        # 保证到达触点帧后至少有 >= 0.25s 清晰定格感知，同时完整容纳配音
        total_dur = max(clip_dur + pad, play_dur + 0.25)
        hold_dur = max(0.0, total_dur - play_dur)
        return {"total_dur": total_dur, "speed": speed, "play_dur": play_dur, "hold_dur": hold_dur}

    pad = BEAT_END_PAD if is_last else BEAT_GAP
    target_dur = max(0.8, clip_dur + pad)
    if beat.mode == "freeze":
        return {"total_dur": target_dur, "speed": 0.0, "play_dur": 0.0, "hold_dur": target_dur}

    act_end = beat.end if (beat.end is not None and beat.end > beat.start + 0.05) else beat.start + 0.5
    act_dur = max(0.08, act_end - beat.start)
    if beat.mode == "normal":
        total_dur = max(target_dur, act_dur + 0.15)
        hold_dur = max(0.0, total_dur - act_dur)
        return {"total_dur": total_dur, "speed": 1.0, "play_dur": act_dur, "hold_dur": hold_dur}

    speed = max(MIN_BEAT_SPEED, min(1.0, act_dur / target_dur))
    play_dur = act_dur / speed
    total_dur = max(target_dur, play_dur)
    hold_dur = max(0.0, total_dur - play_dur)
    return {"total_dur": total_dur, "speed": speed, "play_dur": play_dur, "hold_dur": hold_dur}


def _schedule_live_segment(
    seg_idx: int,
    seg_start: float,
    seg_end: float,
    has_following_moment: bool,
    indexed_lines: list[tuple[str, float, str, float, tuple[int, int] | None]],
    *,
    min_pre_moment_gap: float = 3.5,
    min_silence_ratio: float = 0.28,
    max_atempo_heal: float = 1.12,
) -> tuple[LiveSegmentPlan, list[str], list[OverflowFixRequest], list[str]]:
    """对单个原速段执行真实时长排布、视觉锚点约束、留白检查与局部自愈。"""
    seg_dur = max(0.5, seg_end - seg_start)
    warnings: list[str] = []
    fixes: list[OverflowFixRequest] = []
    blocking_errors: list[str] = []
    scheduled: list[ScheduledCommentary] = []

    # 筛选落在本原速段内的伴随词
    seg_lines = [
        item for item in sorted(indexed_lines, key=lambda x: x[1])
        if commentary_belongs_to_segment(
            item[1], seg_start, seg_end, has_following_moment=has_following_moment
        )
    ]

    # 对紧接精讲的长原速段（>= 12s），预留精讲前纯现场原声缓冲
    effective_tail_pad = min_pre_moment_gap if (has_following_moment and seg_dur >= 12.0) else SEG_END_PAD
    hard_limit = seg_dur - SEG_END_PAD
    soft_limit = max(hard_limit - max(0.0, effective_tail_pad - SEG_END_PAD), 0.5)

    cursor = 0.0
    for idx_in_seg, (key, orig_start, text, dur, visual_anchor_ms) in enumerate(seg_lines):
        is_last_in_seg = idx_in_seg == len(seg_lines) - 1
        rel_t = max(cursor, orig_start - seg_start)
        limit = soft_limit if (is_last_in_seg and has_following_moment and seg_dur >= 12.0) else hard_limit
        rec_atempo = 1.0

        if visual_anchor_ms is not None:
            a0, a1 = visual_anchor_ms
            anchor_rel_start = a0 / 1000.0 - seg_start
            anchor_rel_end = a1 / 1000.0 - seg_start
            min_rel_start = max(0.0, anchor_rel_start - 0.5)
            max_rel_end = anchor_rel_end + 1.0
            eff_limit = min(limit, max_rel_end)
            earliest = max(cursor, min_rel_start)
            rel_t = max(earliest, orig_start - seg_start)

            if rel_t + dur > eff_limit:
                shifted = max(earliest, eff_limit - dur)
                if shifted + dur <= eff_limit + 0.05 and shifted >= anchor_rel_start - 0.5 - 1e-6:
                    rel_t = shifted
                else:
                    blocking_errors.append(
                        f"原速段 {seg_idx} 视觉锚定伴随解说 {key}（锚点 {a0 / 1000.0:.2f}s–{a1 / 1000.0:.2f}s，"
                        f"配音 {dur:.2f}s）与段边界/留白或前序游标冲突（earliest={earliest:.2f}s, limit={eff_limit:.2f}s），"
                        f"禁止静默移出视觉锚点区间"
                    )
                    continue
        elif rel_t + dur > limit:
            # 1) 优先尝试前移到 cursor 与理想留白边界之间
            shifted = max(cursor, limit - dur)
            if shifted + dur <= limit + 0.05:
                rel_t = shifted
            elif shifted + dur <= hard_limit + 0.05:
                # 满足不溢出段尾，但压缩了精讲前留白：尝试在 max_atempo_heal 内轻微提速保住留白
                avail_soft = max(0.3, limit - cursor)
                needed_tempo = dur / avail_soft
                if 1.0 < needed_tempo <= max_atempo_heal:
                    rel_t = cursor
                    rec_atempo = round(needed_tempo, 3)
                else:
                    rel_t = shifted
                    actual_gap = seg_dur - (rel_t + dur)
                    if has_following_moment and seg_dur >= 12.0 and actual_gap < min_pre_moment_gap - 0.1:
                        warnings.append(
                            f"原速段 {seg_idx}（{seg_start:.1f}s–{seg_end:.1f}s）触发精讲前留白仅 "
                            f"{actual_gap:.2f}s（要求 >= {min_pre_moment_gap:.1f}s），请略微精简或前移 {key}"
                        )
            else:
                # 2) 会超出段尾硬边界：先尝试 max_atempo_heal 自愈
                avail_hard = max(0.3, hard_limit - cursor)
                needed_tempo = dur / avail_hard
                if 1.0 < needed_tempo <= max_atempo_heal:
                    rel_t = cursor
                    rec_atempo = round(needed_tempo, 3)
                else:
                    # 严重超窗：产出局部精简修复请求
                    est_cps = max(3.8, len(text.strip()) / max(0.4, dur))
                    suggested_chars = max(8, int(math.floor(avail_hard * est_cps * 0.90)))
                    fixes.append(
                        OverflowFixRequest(
                            key=key,
                            seg_index=seg_idx,
                            text=text,
                            audio_duration=round(dur, 2),
                            available_duration=round(avail_hard, 2),
                            suggested_max_chars=suggested_chars,
                        )
                    )
                    continue

        eff_dur = dur / rec_atempo
        scheduled.append(
            ScheduledCommentary(
                key=key,
                orig_start=orig_start,
                rel_start=round(rel_t, 3),
                duration=round(eff_dur, 3),
                recommended_atempo=rec_atempo,
            )
        )
        cursor = rel_t + eff_dur + MIN_LINE_GAP

    speech_dur = sum(s.duration for s in scheduled)
    silence_ratio = round(max(0.0, 1.0 - speech_dur / seg_dur), 3)
    pre_gap: float | None = None
    if has_following_moment:
        if scheduled:
            last_end = max(s.rel_start + s.duration for s in scheduled)
            pre_gap = round(max(0.0, seg_dur - last_end), 2)
        else:
            pre_gap = round(seg_dur, 2)

    if seg_dur >= 15.0 and silence_ratio < min_silence_ratio:
        warnings.append(
            f"原速段 {seg_idx}（{seg_start:.1f}s–{seg_end:.1f}s）留白率仅 {silence_ratio:.0%}（建议 >= {min_silence_ratio:.0%}）"
        )

    plan = LiveSegmentPlan(
        seg_index=seg_idx,
        start=seg_start,
        end=seg_end,
        duration=round(seg_dur, 3),
        speech_duration=round(speech_dur, 3),
        silence_ratio=silence_ratio,
        pre_moment_gap=pre_gap,
        scheduled=scheduled,
    )
    return plan, warnings, fixes, blocking_errors


def plan_round_timeline(
    analysis: RoundAnalysis,
    manifest: NarrationManifest,
    *,
    min_confidence: str = "medium",
    min_pre_moment_gap: float = 3.5,
    min_silence_ratio: float = 0.28,
    max_atempo_heal: float = 1.12,
) -> TimelinePlan:
    """基于 RoundAnalysis 与真实 TTS 时长清单生成确定性时间轴规划。"""
    conf_rank = {"low": 0, "medium": 1, "high": 2}
    min_rank = conf_rank.get(min_confidence, 1)
    moments = sorted(
        (m for m in analysis.moments if m.enabled and conf_rank[m.confidence] >= min_rank),
        key=lambda m: m.end,
    )
    full_mode = bool(analysis.commentary)
    live_segments: list[LiveSegmentPlan] = []
    moment_plans: list[MomentPlan] = []
    warnings: list[str] = []
    overflow_fixes: list[OverflowFixRequest] = []
    timing_fixes: list[BeatTimingFix] = []
    blocking_errors: list[str] = []

    indexed_lines: list[tuple[str, float, str, float, tuple[int, int] | None]] = []
    for i, line in enumerate(analysis.commentary, 1):
        key = f"live_{i:02d}"
        item = manifest.items.get(key)
        if item is None:
            blocking_errors.append(f"NarrationManifest 缺少伴随解说音频键: {key}")
            continue
        indexed_lines.append((key, line.start, line.text, item.duration, line.visual_anchor_ms))

    cur_t = analysis.effective_live_start()
    seg_idx = 0
    trigger_pad = 0.35 if analysis.visual_style == "clean" else 0.60
    for i, m in enumerate(moments, 1):
        trigger_t = min(analysis.end, m.end + trigger_pad)
        if full_mode and trigger_t > cur_t + 0.4:
            seg_idx += 1
            seg_plan, seg_warns, seg_fixes, seg_blocks = _schedule_live_segment(
                seg_idx,
                cur_t,
                trigger_t,
                has_following_moment=True,
                indexed_lines=indexed_lines,
                min_pre_moment_gap=min_pre_moment_gap,
                min_silence_ratio=min_silence_ratio,
                max_atempo_heal=max_atempo_heal,
            )
            live_segments.append(seg_plan)
            warnings.extend(seg_warns)
            overflow_fixes.extend(seg_fixes)
            blocking_errors.extend(seg_blocks)

        beat_plans: list[BeatTimingPlan] = []
        if m.beats:
            n_beats = len(m.beats)
            for j, b in enumerate(m.beats, 1):
                key = f"moment_{i:02d}_b{j:02d}"
                item = manifest.items.get(key)
                if item is None:
                    blocking_errors.append(f"NarrationManifest 缺少精讲节拍音频键: {key}")
                    continue
                bt = plan_beat_timing(b, item.duration, is_last=(j == n_beats))
                fix = beat_timing_fix(b, item.duration, key=key, is_last=(j == n_beats))
                if fix:
                    timing_fixes.append(fix)
                beat_plans.append(
                    BeatTimingPlan(
                        beat_index=j,
                        key=key,
                        mode=b.mode,
                        total_dur=round(bt["total_dur"], 3),
                        speed=round(bt["speed"], 4),
                        play_dur=round(bt["play_dur"], 3),
                        hold_dur=round(bt["hold_dur"], 3),
                    )
                )
        total = sum(b.total_dur for b in beat_plans)
        holds = sum(b.hold_dur for b in beat_plans)
        if total >= 8 and holds / total > MAX_HOLD_RATIO:
            blocking_errors.append(f"精讲 {i} 定格占比 {holds / total:.0%} > {MAX_HOLD_RATIO:.0%}，请缩短台词或增加有证据的连续回放")
        moment_plans.append(
            MomentPlan(
                moment_index=i,
                title=m.title,
                trigger_t=round(trigger_t, 3),
                beats=beat_plans,
            )
        )
        cur_t = max(cur_t, trigger_t)

    if full_mode and analysis.end - cur_t > 0.6:
        seg_idx += 1
        seg_plan, seg_warns, seg_fixes, seg_blocks = _schedule_live_segment(
            seg_idx,
            cur_t,
            analysis.end,
            has_following_moment=False,
            indexed_lines=indexed_lines,
            min_pre_moment_gap=min_pre_moment_gap,
            min_silence_ratio=min_silence_ratio,
            max_atempo_heal=max_atempo_heal,
        )
        live_segments.append(seg_plan)
        warnings.extend(seg_warns)
        overflow_fixes.extend(seg_fixes)
        blocking_errors.extend(seg_blocks)

    if full_mode:
        accounted_keys = {sc.key for seg in live_segments for sc in seg.scheduled} | {
            fx.key for fx in overflow_fixes
        }
        for key, orig_start, _text, _dur, _anchor in indexed_lines:
            if key not in accounted_keys and not any(key in err for err in blocking_errors):
                blocking_errors.append(
                    f"伴随解说 {key}（{orig_start:.2f}s）未落入任何可渲染原速段，请调整起播时间或精讲边界"
                )

    return TimelinePlan(
        round_number=analysis.number,
        full_mode=full_mode,
        live_segments=live_segments,
        moments=moment_plans,
        warnings=warnings,
        overflow_fixes=overflow_fixes,
        timing_fixes=timing_fixes,
        blocking_errors=blocking_errors,
    )


def save_timeline_plan(plan: TimelinePlan, round_dir: Path) -> Path:
    out = round_dir / "timeline_plan.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(plan.model_dump_json(indent=2), encoding="utf-8")
    return out


def load_timeline_plan(round_dir: Path) -> TimelinePlan | None:
    p = round_dir / "timeline_plan.json"
    if not p.exists():
        return None
    return TimelinePlan.model_validate_json(p.read_text(encoding="utf-8"))
