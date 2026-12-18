"""视频渲染模块：把 RoundAnalysis + NarrationManifest/TimelinePlan 渲染为逐回合教学解读视频。

支持两种视觉与剪辑模式：
1. visual_style="clean"（实战拉片风，对标 Cannon 50s）：
   - 零左上角胶囊角标、零转场黑场、零叮咚提示音、紧凑无底框黑描边字幕；
   - 配合 MomentBeat(mode="step") 点刹定格流（全 I 帧局部源零跳帧衔接：播到触点瞬间原地冻住 + 一拳一短词）
     及 replay_normal_after（拆透后 1.0x 原速纯原声回味）。
2. visual_style="classic"（默认传统教学风，100% 兼容既有测试与历史成片）：
   - 保留状态胶囊角标、片头横幅、金色教学要点条、L0.5 定格战术标注与片尾复盘卡片。
"""

from __future__ import annotations

import shutil
import json
import subprocess
from pathlib import Path
from typing import Callable

from .evidence import EditMap, EditMapSegment, save_edit_map, sha256_file
from .artifacts import model_fingerprint, render_work_dir
from .media import duration, run
from .planner import BEAT_END_PAD, BEAT_GAP, MIN_BEAT_SPEED, plan_beat_timing as _plan_beat_timing
from .planner import beat_timing_fix, commentary_belongs_to_segment
from .quality import MAX_HOLD_RATIO
from .render_legacy import (
    MAX_SPEED,
    MIN_FREEZE,
    MIN_SPEED,
    _render_intro,
    _render_moment_normal,
    _render_moment_slow_and_freeze,
)
from .schemas import (
    CommentaryLine,
    Moment,
    MomentBeat,
    NarrationManifest,
    RoundAnalysis,
    StatCardSpec,
    TimelinePlan,
    ZoomSpec,
)
from .tts import (
    DEFAULT_RATE,
    DEFAULT_VOICE,
    NarrationClip,
    SubtitleSpan,
    load_narration_manifest,
    manifest_item_to_clip,
    synthesize,
)
from .ui_overlay import (
    H,
    V_BOX_H,
    V_BOX_W,
    V_BOX_Y,
    VH,
    VW,
    W,
    _draw_pill,
    _draw_vpill,
    _fit_vfont,
    _font,
    _render_hud_png,
    _render_intro_overlay,
    _render_outro_backdrop,
    _render_subtitle_png,
    _render_vertical_hud_png,
    _s,
    _vfont,
    _wrap_vertical_lines,
    apply_freeze_annotations,
    compute_zoom_crop_box,
    render_stat_card_png,
    render_transition_stinger_png,
)

FPS = 30
_VIDEO_ENCODER_ARGS: list[str] | None = None

#: 分段记录回调：(kind, source_start_ms, source_end_ms, speed, output_duration_ms)
EditHook = Callable[[str, int, int, float, int], None]


def _record_edit(
    edit_hook: EditHook | None,
    kind: str,
    source_start_ms: int,
    source_end_ms: int,
    speed: float,
    out_dur_ms: int,
) -> None:
    """把一段真实拼入成片的段落上报给 edit_map 记录器（源毫秒 ↔ 成品毫秒）。"""
    if edit_hook is None:
        return
    edit_hook(kind, int(source_start_ms), int(max(source_start_ms, source_end_ms)), float(speed), int(out_dur_ms))


def _src_ms(seconds: float) -> int:
    return int(round(max(0.0, seconds) * 1000))


def _effective_speed(moment: Moment, part: Path) -> float:
    """legacy 慢放/定格分段的等效倍速 = 源区间跨度 / 成品时长（失败时退回 0.5x）。"""
    src_ms = max(1, _src_ms(moment.end) - _src_ms(moment.start))
    try:
        out_ms = max(1, int(round(duration(part) * 1000)))
    except Exception:  # noqa: BLE001 - 时长探测失败不应阻断渲染
        return 0.5
    return max(0.01, min(4.0, src_ms / out_ms))


def _video_encoder_args() -> list[str]:
    global _VIDEO_ENCODER_ARGS
    if _VIDEO_ENCODER_ARGS is not None:
        return _VIDEO_ENCODER_ARGS
    out = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    if "h264_videotoolbox" in out:
        probe = subprocess.run(
            [
                "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=black:s=128x128:d=0.04",
                "-c:v", "h264_videotoolbox", "-f", "null", "-",
            ],
            capture_output=True,
        )
        if probe.returncode == 0:
            _VIDEO_ENCODER_ARGS = ["-c:v", "h264_videotoolbox", "-b:v", "8500k", "-pix_fmt", "yuv420p"]
            return _VIDEO_ENCODER_ARGS
    _VIDEO_ENCODER_ARGS = ["-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p"]
    return _VIDEO_ENCODER_ARGS


def _zoom_crop_filter(zoom: ZoomSpec | None) -> str:
    """把已归一化到 W×H 的画面按 zoom 配置裁剪并 Lanczos 放大回 W×H。"""
    if zoom is None or zoom.scale <= 1.01:
        return ""
    x, y, cw, ch = compute_zoom_crop_box(zoom)
    return f",crop={cw}:{ch}:{x}:{y},scale={W}:{H}:flags=lanczos,setsar=1"


def _extract_frame(video: Path, t_clip: float, out_png: Path, zoom: ZoomSpec | None = None) -> Path:
    vf = f"scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2" + _zoom_crop_filter(zoom)
    run([
        "ffmpeg", "-y", "-v", "error",
        "-ss", f"{max(0.0, t_clip):.3f}",
        "-i", str(video),
        "-frames:v", "1",
        "-vf", vf,
        str(out_png),
    ])
    return out_png


def _prepare_intra_window(video: Path, clip_start: float, clip_dur: float, out_mp4: Path) -> Path:
    """将精讲局部窗口预先解码为全 I 帧（-g 1）临时切片，彻底消除多拍点刹之间的 GOP 跳帧与闪烁。"""
    run([
        "ffmpeg", "-y", "-v", "error",
        "-ss", f"{max(0.0, clip_start):.3f}",
        "-t", f"{max(0.5, clip_dur):.3f}",
        "-i", str(video),
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "14", "-g", "1", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2",
        str(out_mp4),
    ])
    return out_mp4


def detect_vertical_pillarbox_crop(
    video: Path,
    start: float,
    end: float,
    time_offset: float = 0.0,
) -> tuple[int, int, int, int] | None:
    """探测 16:9 源片左右是否有对称硬编码黑边（如 4:3 老录像），返回归一化到 W×H 的 (cw, ch, cx, cy)。"""
    if not video.exists() or end <= start:
        return None
    import numpy as np

    probe_w, probe_h = 320, 180
    span = max(1.0, end - start)
    sample_ts = [max(0.0, start - time_offset + span * frac) for frac in (0.15, 0.5, 0.85)]
    left_bounds: list[int] = []
    right_bounds: list[int] = []
    for t in sample_ts:
        proc = subprocess.run(
            [
                "ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", str(video),
                "-frames:v", "1",
                "-vf", f"scale={probe_w}:{probe_h}:force_original_aspect_ratio=decrease,pad={probe_w}:{probe_h}:(ow-iw)/2:(oh-ih)/2",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
            ],
            capture_output=True,
        )
        expected = probe_w * probe_h * 3
        if proc.returncode != 0 or len(proc.stdout) < expected:
            continue
        arr = np.frombuffer(proc.stdout[:expected], dtype=np.uint8).reshape(probe_h, probe_w, 3)
        col_max = arr.max(axis=(0, 2))
        xs = np.where(col_max > 25)[0]
        if len(xs) < probe_w // 3:
            continue
        left_bounds.append(int(xs[0]))
        right_bounds.append(int(xs[-1]))

    if not left_bounds:
        return None
    # 取多帧并集边界，避免裁掉任一机位的有效内容
    x0 = min(left_bounds)
    x1 = max(right_bounds)
    left_ratio = x0 / probe_w
    right_ratio = (probe_w - 1 - x1) / probe_w
    if left_ratio < 0.08 or right_ratio < 0.08 or abs(left_ratio - right_ratio) > 0.04:
        return None
    cx = max(0, int(round(x0 * W / probe_w)) // 2 * 2)
    rx = min(W, int(round((x1 + 1) * W / probe_w)) // 2 * 2)
    cw = max(W // 2, (rx - cx) // 2 * 2)
    if cx + cw > W:
        cw = (W - cx) // 2 * 2
    return (cw, H, cx, 0)


def _vertical_box_height(pillarbox_crop: tuple[int, int, int, int] | None) -> int:
    if pillarbox_crop is None:
        return V_BOX_H
    cw, ch, _, _ = pillarbox_crop
    if cw <= 0 or ch <= 0:
        return V_BOX_H
    return min(820, max(V_BOX_H, int(round(V_BOX_W * ch / cw)) // 2 * 2))


def _vertical_compose_filter(
    src_label: str,
    out_label: str,
    zoom_filter: str = "",
    *,
    pillarbox_crop: tuple[int, int, int, int] | None = None,
    box_h: int = V_BOX_H,
) -> list[str]:
    """把 1920×1080 归一化流合成为 1080×1920 竖屏：模糊压暗背景 + 中央赛场画面（支持裁掉左右黑边放大）。"""
    z = f"{zoom_filter.lstrip(',')}," if zoom_filter else ""
    pb = f"crop={pillarbox_crop[0]}:{pillarbox_crop[1]}:{pillarbox_crop[2]}:{pillarbox_crop[3]}," if pillarbox_crop else ""
    bg_lbl = f"{src_label}_bg"
    fg_lbl = f"{src_label}_fg"
    vbg = f"{src_label}_vbg"
    vfg = f"{src_label}_vfg"
    return [
        f"[{src_label}]split=2[{bg_lbl}][{fg_lbl}]",
        (
            f"[{bg_lbl}]{pb}scale={VW}:{VH}:force_original_aspect_ratio=increase,"
            f"crop={VW}:{VH},gblur=sigma=28,eq=brightness=-0.12:saturation=0.85,setsar=1[{vbg}]"
        ),
        f"[{fg_lbl}]{z}{pb}scale={V_BOX_W}:{box_h}:flags=lanczos,setsar=1[{vfg}]",
        f"[{vbg}][{vfg}]overlay=0:{V_BOX_Y},setsar=1,format=yuv420p[{out_label}]",
    ]


def _build_subtitle_chain(
    base_label: str,
    subs: list[SubtitleSpan],
    first_input_idx: int,
    tmp_dir: Path,
    prefix: str,
    *,
    layout: str = "landscape",
    clean: bool = False,
    box_bottom: int = V_BOX_Y + V_BOX_H,
) -> tuple[list[str], list[str], str]:
    """为字幕列表生成 PNG 输入参数与 overlay 滤镜链。"""
    input_args: list[str] = []
    filters: list[str] = []
    cur = base_label
    for i, sp in enumerate(subs):
        png = _render_subtitle_png(
            tmp_dir / f"{prefix}_sub_{i:02d}.png",
            sp.text,
            layout=layout,
            clean=clean,
            box_bottom=box_bottom,
        )
        input_args.extend(["-i", str(png)])
        inp_idx = first_input_idx + i
        nxt = f"vsub{i}"
        filters.append(f"[{cur}][{inp_idx}:v]overlay=0:0:enable='between(t,{sp.start:.3f},{sp.end:.3f})'[{nxt}]")
        cur = nxt
    return input_args, filters, cur


def _render_live_segment(
    video: Path,
    seg_start: float,
    seg_end: float,
    time_offset: float,
    round_num: int,
    scheduled_clips: list[
        tuple[float, NarrationClip]
        | tuple[float, NarrationClip, float]
        | tuple[float, NarrationClip, float, StatCardSpec | None]
    ],
    out_mp4: Path,
    tmp_dir: Path,
    seg_idx: int,
    *,
    show_intro_banner: bool = False,
    match_title: str = "",
    round_theme: str = "",
    layout: str = "landscape",
    vertical_title: str = "",
    vertical_subtitle: str = "",
    clean_style: bool = False,
    mute_source_audio: bool = False,
    fade_in_dur: float = 0.0,
    fade_out_dur: float = 0.0,
    whoosh_in: bool = False,
    pillarbox_crop: tuple[int, int, int, int] | None = None,
    vertical_box_h: int = V_BOX_H,
) -> Path:
    """渲染完整回合中一段原速比赛画面 + 伴随式中文解说 + 自动背景音压低（ducking）。"""
    dur = max(0.5, seg_end - seg_start)
    box_bottom = V_BOX_Y + vertical_box_h
    inputs: list[str] = [
        "-ss", f"{max(0.0, seg_start - time_offset):.3f}", "-t", f"{dur + 0.5:.3f}", "-i", str(video),
    ]
    next_idx = 1

    if clean_style and layout != "vertical":
        filters: list[str] = [
            f"[0:v]scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,fps={FPS},setsar=1,format=yuv420p,trim=duration={dur:.3f},setpts=PTS-STARTPTS[vbase]",
        ]
        cur_v = "vbase"
    else:
        if layout == "vertical":
            live_badge = (
                "全程伴随解说"
                if (vertical_subtitle and "回合" not in vertical_subtitle)
                else f"第 {round_num} 回合 · 全程伴随解说"
            )
            hud_live = _render_vertical_hud_png(
                tmp_dir / f"live_{seg_idx:02d}_hud.png",
                badge_text=live_badge,
                badge_bg=(24, 128, 118, 232),
                vertical_title=vertical_title,
                vertical_subtitle=vertical_subtitle,
                box_bottom=box_bottom,
            )
            inputs.extend(["-i", str(hud_live)])
            next_idx += 1
            filters = [
                f"[0:v]scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,fps={FPS},setsar=1,format=yuv420p,trim=duration={dur:.3f},setpts=PTS-STARTPTS[vnorm]",
                *_vertical_compose_filter("vnorm", "v0", pillarbox_crop=pillarbox_crop, box_h=vertical_box_h),
                "[v0][1:v]overlay=0:0[vbase]",
            ]
        else:
            hud_live = _render_hud_png(
                tmp_dir / f"live_{seg_idx:02d}_hud.png",
                badge_text=f"第 {round_num} 回合 · 全程伴随解说",
                badge_bg=(24, 128, 118, 232),
            )
            inputs.extend(["-i", str(hud_live)])
            next_idx += 1
            filters = [
                f"[0:v]scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,fps={FPS},setsar=1,format=yuv420p,trim=duration={dur:.3f},setpts=PTS-STARTPTS[v0]",
                "[v0][1:v]overlay=0:0[vbase]",
            ]
        cur_v = "vbase"

        if show_intro_banner and layout != "vertical":
            banner = _render_intro_overlay(
                tmp_dir / f"live_{seg_idx:02d}_banner.png",
                round_num,
                match_title,
                include_badge=False,
                round_theme=round_theme,
            )
            inputs.extend(["-i", str(banner)])
            filters.append(f"[{cur_v}][{next_idx}:v]overlay=0:0:enable='between(t,0.3,5.8)'[vban]")
            cur_v = "vban"
            next_idx += 1

    all_subs: list[SubtitleSpan] = []
    duck_terms: list[str] = []
    audio_labels: list[str] = []
    for k, entry in enumerate(scheduled_clips):
        stat_card: StatCardSpec | None = None
        if len(entry) == 4:
            rel_t, clip, tempo, stat_card = entry
        elif len(entry) == 3:
            rel_t, clip, tempo = entry
        else:
            rel_t, clip = entry
            tempo = 1.0
        if rel_t >= dur - 0.2:
            continue
        inputs.extend(["-i", str(clip.audio_path)])
        a_idx = next_idx
        next_idx += 1
        delay_ms = max(0, int(round(rel_t * 1000)))
        a_lbl = f"ac{k}"
        tempo_seg = f"apad=pad_dur=0.28,atempo={tempo:.3f}," if abs(tempo - 1.0) > 0.015 else ""
        filters.append(
            f"[{a_idx}:a]aresample=44100,aformat=sample_rates=44100:channel_layouts=stereo,"
            f"{tempo_seg}adelay={delay_ms}:all=1,"
            f"apad=whole_dur={dur:.3f},atrim=duration={dur:.3f}[{a_lbl}]"
        )
        audio_labels.append(f"[{a_lbl}]")
        eff_dur = clip.duration / tempo
        end_t = min(dur, rel_t + eff_dur)
        if stat_card is not None:
            card_png = render_stat_card_png(
                tmp_dir / f"live_{seg_idx:02d}_stat_{k:02d}.png",
                stat_card,
                layout=layout,
            )
            inputs.extend(["-i", str(card_png)])
            c_idx = next_idx
            next_idx += 1
            nxt_v = f"vcard{k}"
            filters.append(
                f"[{cur_v}][{c_idx}:v]overlay=0:0:enable='between(t,{rel_t:.3f},{end_t:.3f})'[{nxt_v}]"
            )
            cur_v = nxt_v
        duck_terms.append(f"between(t,{max(0.0, rel_t - 0.12):.3f},{min(dur, end_t + 0.12):.3f})")
        for sp in clip.subtitles:
            s_t = rel_t + sp.start / tempo
            e_t = min(dur - 0.05, rel_t + sp.end / tempo)
            if e_t > s_t + 0.1:
                all_subs.append(SubtitleSpan(start=s_t, end=e_t, text=sp.text))

    sub_inputs, sub_filters, final_v = _build_subtitle_chain(
        cur_v, all_subs, next_idx, tmp_dir, f"live_{seg_idx:02d}",
        layout=layout, clean=clean_style, box_bottom=box_bottom,
    )
    inputs.extend(sub_inputs)
    filters.extend(sub_filters)

    v_fades: list[str] = []
    if fade_in_dur > 0.01:
        v_fades.append(f"fade=t=in:st=0:d={min(fade_in_dur, dur * 0.4):.3f}")
    if fade_out_dur > 0.01:
        fd = min(fade_out_dur, dur * 0.4)
        v_fades.append(f"fade=t=out:st={max(0.02, dur - fd):.3f}:d={fd:.3f}")
    if v_fades:
        filters.append(f"[{final_v}]{','.join(v_fades)}[vfinal]")
        final_v = "vfinal"

    bg_hi = "0.68" if clean_style else "0.52"
    bg_lo = "0.10" if clean_style else "0.08"
    need_abg = (not mute_source_audio) or (not audio_labels)
    if mute_source_audio:
        if need_abg:
            filters.append(
                f"anullsrc=r=44100:cl=stereo,aformat=sample_rates=44100:channel_layouts=stereo,"
                f"atrim=duration={dur:.3f}[abg]"
            )
    else:
        if duck_terms:
            duck_expr = "+".join(duck_terms)
            vol_filter = f"volume='if({duck_expr},{bg_lo},{bg_hi})':eval=frame"
        else:
            vol_filter = f"volume={bg_hi}"

        fade_d = 0.05 if clean_style else 0.16
        filters.append(
            f"[0:a]aresample=44100,aformat=sample_rates=44100:channel_layouts=stereo,{vol_filter},"
            f"afade=t=in:st=0:d={fade_d:.2f},afade=t=out:st={max(0.03, dur - fade_d):.3f}:d={fade_d:.2f},"
            f"apad=whole_dur={dur:.3f},atrim=duration={dur:.3f}[abg]"
        )

    sfx_labels: list[str] = []
    if whoosh_in:
        filters.append(
            f"aevalsrc='0.11*exp(-7*t)*sin(2*PI*(620-260*t)*t)+0.07*exp(-11*t)*sin(2*PI*440*t)':s=44100:d=0.35,"
            f"aformat=sample_rates=44100:channel_layouts=stereo,afade=t=in:st=0:d=0.02,afade=t=out:st=0.25:d=0.10,"
            f"apad=whole_dur={dur:.3f},atrim=duration={dur:.3f}[asfx_in]"
        )
        sfx_labels.append("[asfx_in]")

    if audio_labels:
        if len(audio_labels) == 1:
            filters.append(f"{audio_labels[0]}loudnorm=I=-16:TP=-1.5:LRA=11,aresample=44100[avoice]")
        else:
            filters.append(
                f"{''.join(audio_labels)}amix=inputs={len(audio_labels)}:duration=first:normalize=0,"
                f"loudnorm=I=-16:TP=-1.5:LRA=11,aresample=44100[avoice]"
            )
        mix_ins = (["[avoice]", *sfx_labels] if mute_source_audio else ["[abg]", "[avoice]", *sfx_labels])
        if len(mix_ins) == 1:
            filters.append(f"{mix_ins[0]}acopy[aout]")
        else:
            filters.append(f"{''.join(mix_ins)}amix=inputs={len(mix_ins)}:duration=first:normalize=0[aout]")
    elif sfx_labels:
        mix_ins = ["[abg]", *sfx_labels]
        filters.append(f"{''.join(mix_ins)}amix=inputs={len(mix_ins)}:duration=first:normalize=0[aout]")
    else:
        filters.append("[abg]acopy[aout]")

    run([
        "ffmpeg", "-y", "-v", "error",
        *inputs,
        "-filter_complex", ";".join(filters),
        "-map", f"[{final_v}]", "-map", "[aout]",
        *_video_encoder_args(),
        "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2",
        "-t", f"{dur:.3f}",
        str(out_mp4),
    ])
    return out_mp4


def _render_replay_normal_tail(
    local_src: Path,
    rel_start: float,
    rel_dur: float,
    out_mp4: Path,
    *,
    layout: str = "landscape",
    zoom_filter: str = "",
    mute_source_audio: bool = False,
    fade_out_dur: float = 0.0,
    pillarbox_crop: tuple[int, int, int, int] | None = None,
    vertical_box_h: int = V_BOX_H,
) -> Path:
    """在点刹拆解结束后追加一段 1.0x 原速重放（强化顿悟闭环；支持静音底轨与淡出转场）。"""
    dur = max(0.8, rel_dur)
    fade_seg = (
        f",fade=t=out:st={max(0.05, dur - min(fade_out_dur, dur * 0.4)):.3f}:d={min(fade_out_dur, dur * 0.4):.3f}"
        if fade_out_dur > 0.01
        else ""
    )
    base_norm = (
        f"[0:v]trim=duration={dur:.3f},setpts=PTS-STARTPTS,"
        f"scale={W}:{H}:force_original_aspect_ratio=decrease,"
        f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,fps={FPS},setsar=1,format=yuv420p"
    )
    if layout == "vertical":
        vid_chain = [
            f"{base_norm}[vsrc]",
            *_vertical_compose_filter(
                "vsrc", "vcomp", zoom_filter=zoom_filter,
                pillarbox_crop=pillarbox_crop, box_h=vertical_box_h,
            ),
            f"[vcomp]{fade_seg.lstrip(',') if fade_seg else 'null'}[vout]",
        ]
    else:
        vid_chain = [f"{base_norm}{zoom_filter},format=yuv420p{fade_seg}[vout]"]

    if mute_source_audio:
        audio_chain = (
            f"anullsrc=r=44100:cl=stereo,aformat=sample_rates=44100:channel_layouts=stereo,"
            f"atrim=duration={dur:.3f}[aout]"
        )
    else:
        audio_chain = (
            f"[0:a]aresample=44100,aformat=sample_rates=44100:channel_layouts=stereo,volume=0.72,"
            f"afade=t=in:st=0:d=0.05,afade=t=out:st={max(0.05, dur - 0.08):.3f}:d=0.08,"
            f"apad=whole_dur={dur:.3f},atrim=duration={dur:.3f}[aout]"
        )
    run([
        "ffmpeg", "-y", "-v", "error",
        "-ss", f"{max(0.0, rel_start):.3f}", "-t", f"{dur + 0.15:.3f}", "-i", str(local_src),
        "-filter_complex", ";".join([*vid_chain, audio_chain]),
        "-map", "[vout]", "-map", "[aout]",
        *_video_encoder_args(),
        "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2",
        "-t", f"{dur:.3f}",
        str(out_mp4),
    ])
    return out_mp4


def _render_transition_stinger(
    video: Path,
    anchor_t: float,
    time_offset: float,
    out_mp4: Path,
    tmp_dir: Path,
    *,
    kind: str,
    badge_text: str,
    title_text: str = "",
    subtitle_text: str = "",
    layout: str = "landscape",
    dur: float = 0.45,
) -> Path:
    """渲染 0.45s 广播级短转场卡片 + 柔和扫频过渡音（纯 Pillow + ffmpeg）。"""
    tag = out_mp4.stem
    raw_bg = _extract_frame(video, max(0.0, anchor_t - time_offset), tmp_dir / f"{tag}_bg.png")
    card_img = render_transition_stinger_png(
        tmp_dir / f"{tag}_card.jpg",
        kind=kind,
        badge_text=badge_text,
        title_text=title_text,
        subtitle_text=subtitle_text,
        layout=layout,
        bg_frame=raw_bg,
    )
    tw, th = (VW, VH) if layout == "vertical" else (W, H)
    if kind == "to_breakdown":
        sfx_expr = "0.12*exp(-6*t)*sin(2*PI*(380+380*t)*t)+0.08*exp(-10*t)*sin(2*PI*570*t)"
    else:
        sfx_expr = "0.11*exp(-6*t)*sin(2*PI*(620-260*t)*t)+0.07*exp(-10*t)*sin(2*PI*440*t)"
    filters = [
        (
            f"[0:v]scale={tw}:{th},fps={FPS},setsar=1,format=yuv420p,"
            f"trim=duration={dur:.3f},setpts=PTS-STARTPTS,"
            f"fade=t=in:st=0:d=0.10,fade=t=out:st={max(0.12, dur - 0.10):.3f}:d=0.10[vout]"
        ),
        (
            f"aevalsrc='{sfx_expr}':s=44100:d={dur:.3f},"
            f"aformat=sample_rates=44100:channel_layouts=stereo,"
            f"afade=t=in:st=0:d=0.025,afade=t=out:st={max(0.10, dur - 0.12):.3f}:d=0.12,"
            f"atrim=duration={dur:.3f}[aout]"
        ),
    ]
    run([
        "ffmpeg", "-y", "-v", "error",
        "-loop", "1", "-t", f"{dur + 0.15:.3f}", "-i", str(card_img),
        "-filter_complex", ";".join(filters),
        "-map", "[vout]", "-map", "[aout]",
        *_video_encoder_args(),
        "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2",
        "-t", f"{dur:.3f}",
        str(out_mp4),
    ])
    return out_mp4


def _render_moment_beats(
    video: Path,
    round_start: float,
    round_end: float,
    time_offset: float,
    moment: Moment,
    idx: int,
    total: int,
    beat_clips: list[NarrationClip],
    out_mp4: Path,
    tmp_dir: Path,
    *,
    layout: str = "landscape",
    vertical_title: str = "",
    vertical_subtitle: str = "",
    clean_style: bool = False,
    mute_source_audio: bool = False,
    transition_style: str = "none",
    edit_hook: EditHook | None = None,
    pillarbox_crop: tuple[int, int, int, int] | None = None,
    vertical_box_h: int = V_BOX_H,
) -> Path:
    """分拍锚定 / 点刹定格（Step-Freeze）精讲渲染。

    先将当前片段局部窗口转为全 I 帧（-g 1）切片，使相邻节拍之间实现 0 跳帧像素级连续衔接。
    """
    box_bottom = V_BOX_Y + vertical_box_h
    if len(beat_clips) != len(moment.beats):
        raise ValueError(f"beat_clips 数量 ({len(beat_clips)}) 与 moment.beats ({len(moment.beats)}) 不一致")
    for j, (beat, clip) in enumerate(zip(moment.beats, beat_clips), 1):
        fix = beat_timing_fix(beat, clip.duration, key=f"moment_{idx:02d}_b{j:02d}", is_last=j == len(moment.beats))
        if fix:
            raise RuntimeError(f"{fix.key}: {fix.message}（{fix.hold_duration:.2f}s > {fix.max_hold_duration}s）")
    timings = [_plan_beat_timing(b, c.duration, is_last=j == len(moment.beats))
               for j, (b, c) in enumerate(zip(moment.beats, beat_clips), 1)]
    beat_total_dur = sum(t["total_dur"] for t in timings)
    if beat_total_dur >= 8 and sum(t["hold_dur"] for t in timings) / beat_total_dur > MAX_HOLD_RATIO:
        raise RuntimeError(f"精讲 {idx} 定格占比过高，请缩短台词或使用有证据的连续慢放")

    orig_min_t = max(round_start, min([moment.start, *(b.start for b in moment.beats)]) - 0.45)
    orig_max_t = min(round_end, max([moment.end, *(b.end or b.start for b in moment.beats)]) + 0.65)
    local_src = _prepare_intra_window(
        video,
        orig_min_t - time_offset,
        max(1.0, orig_max_t - orig_min_t),
        tmp_dir / f"m{idx:02d}_intra.mp4",
    )

    beat_mp4s: list[Path] = []
    n_beats = len(moment.beats)

    for b_idx, (beat, clip) in enumerate(zip(moment.beats, beat_clips), 1):
        is_first = b_idx == 1
        is_last = b_idx == n_beats
        plan = _plan_beat_timing(beat, clip.duration, is_last=is_last)
        total_dur = plan["total_dur"]
        speed = plan["speed"]
        hold_dur = plan["hold_dur"]

        eff_zoom = beat.zoom if beat.zoom is not None else moment.zoom
        has_zoom = eff_zoom is not None and eff_zoom.scale > 1.01
        zoom_filter = _zoom_crop_filter(eff_zoom)

        use_hud = not (clean_style and layout != "vertical")
        hud_png = tmp_dir / f"m{idx:02d}_b{b_idx:02d}_hud.png"
        if use_hud:
            if beat.mode == "freeze":
                if beat.show_teaching_point:
                    badge_bg = (218, 152, 24, 242)
                    badge_l = f"关键帧定格 · 放大 {eff_zoom.scale:.1f}x" if has_zoom else "关键帧定格"
                    badge_v = f"关键定格 · 放大 {eff_zoom.scale:.1f}x" if has_zoom else "关键定格"
                else:
                    badge_bg = (42, 118, 208, 238)
                    badge_l = "画面定格 · 焦点拆解"
                    badge_v = "画面定格 · 拆解"
            elif beat.mode == "normal":
                badge_bg = (36, 154, 108, 238)
                badge_l = "原速回看 · 1.0x"
                badge_v = "原速回看"
            elif beat.mode == "step":
                badge_bg = (208, 52, 56, 238)
                badge_l = "逐拳点刹拆解"
                badge_v = "逐拳拆解"
            else:
                badge_bg = (184, 42, 118, 238) if has_zoom else (208, 52, 56, 238)
                badge_l = f"放大特写 {eff_zoom.scale:.1f}x · 慢放 {speed:.2f}x" if has_zoom else f"分拍慢放 · {speed:.2f}x"
                badge_v = f"放大特写 {eff_zoom.scale:.1f}x · {speed:.2f}x" if has_zoom else f"分拍慢放 · {speed:.2f}x"

            tp = moment.teaching_point if beat.show_teaching_point else ""
            if layout == "vertical":
                _render_vertical_hud_png(
                    hud_png,
                    badge_text=badge_v,
                    badge_bg=badge_bg,
                    title_text=moment.title,
                    teaching_point=tp,
                    vertical_title=vertical_title,
                    vertical_subtitle=vertical_subtitle,
                    box_bottom=box_bottom,
                )
            else:
                _render_hud_png(
                    hud_png,
                    badge_text=badge_l,
                    badge_bg=badge_bg,
                    title_text=f"精讲 {idx}/{total} · {moment.title}",
                    sub_text="" if tp else f"{moment.actor} · {' / '.join(moment.techniques[:3])}",
                    teaching_point=tp,
                )

        # 输入索引：use_hud=True -> 0=视频, 1=hud, 2=配音, 3+=字幕；use_hud=False -> 0=视频, 1=配音, 2+=字幕
        audio_in_idx = 2 if use_hud else 1
        first_sub_idx = 3 if use_hud else 2
        sub_inputs, sub_filters, final_v = _build_subtitle_chain(
            "vbase", clip.subtitles, first_sub_idx, tmp_dir, f"m{idx:02d}_b{b_idx:02d}",
            layout=layout, clean=clean_style, box_bottom=box_bottom,
        )

        if beat.mode == "freeze":
            t_frz = max(orig_min_t, min(orig_max_t, beat.start))
            frz_png = _extract_frame(local_src, t_frz - orig_min_t, tmp_dir / f"m{idx:02d}_b{b_idx:02d}_frz.png", zoom=eff_zoom)
            if beat.annotations:
                apply_freeze_annotations(frz_png, beat.annotations, zoom=eff_zoom, out_png=frz_png)
            in_video_args = ["-loop", "1", "-t", f"{total_dur + 0.2:.3f}", "-i", str(frz_png)]
            base_norm = (
                f"[0:v]scale={W}:{H}:force_original_aspect_ratio=decrease,"
                f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,fps={FPS},setsar=1,format=yuv420p,"
                f"trim=duration={total_dur:.3f},setpts=PTS-STARTPTS"
            )
            if layout == "vertical":
                vid_chain = [
                    f"{base_norm}[vsrc]",
                    *_vertical_compose_filter("vsrc", "vcomp", pillarbox_crop=pillarbox_crop, box_h=vertical_box_h),
                    "[vcomp][1:v]overlay=0:0[vbase]",
                ]
            elif use_hud:
                vid_chain = [f"{base_norm}[vsrc]", "[vsrc][1:v]overlay=0:0[vbase]"]
            else:
                vid_chain = [f"{base_norm}[vbase]"]
        else:
            act_s = max(orig_min_t, beat.start)
            min_span = 0.04 if beat.mode == "step" else 0.05
            act_e = min(orig_max_t, beat.end if (beat.end is not None and beat.end > act_s + min_span) else act_s + 0.28)
            act_dur = max(0.04, act_e - act_s)
            in_video_args = ["-ss", f"{max(0.0, act_s - orig_min_t):.3f}", "-t", f"{act_dur + 0.25:.3f}", "-i", str(local_src)]
            tpad_seg = f",tpad=stop_mode=clone:stop_duration={hold_dur + 0.30:.3f}" if hold_dur > 0.01 else ""
            base_norm = (
                f"[0:v]trim=duration={act_dur:.3f},setpts=(PTS-STARTPTS)/{speed:.5f},"
                f"scale={W}:{H}:force_original_aspect_ratio=decrease,"
                f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,fps={FPS},setsar=1,format=yuv420p"
                f"{tpad_seg},trim=duration={total_dur:.3f},setpts=PTS-STARTPTS"
            )
            if layout == "vertical":
                vid_chain = [
                    f"{base_norm}[vsrc]",
                    *_vertical_compose_filter(
                        "vsrc", "vcomp", zoom_filter=zoom_filter,
                        pillarbox_crop=pillarbox_crop, box_h=vertical_box_h,
                    ),
                    "[vcomp][1:v]overlay=0:0[vbase]",
                ]
            elif use_hud:
                vid_chain = [f"{base_norm}{zoom_filter},format=yuv420p[vsrc]", "[vsrc][1:v]overlay=0:0[vbase]"]
            else:
                vid_chain = [f"{base_norm}{zoom_filter},format=yuv420p[vbase]"]

        fade_in_d = 0.16 if transition_style == "stinger" else (0.22 if transition_style == "fade_whoosh" else (0.0 if clean_style else 0.16))
        fade_out_d = 0.16 if transition_style == "stinger" else (0.22 if transition_style == "fade_whoosh" else (0.0 if clean_style else 0.16))
        fade_parts: list[str] = []
        if is_first and fade_in_d > 0.01:
            fade_parts.append(f"fade=t=in:st=0:d={fade_in_d:.2f}")
        if is_last and not moment.replay_normal_after and fade_out_d > 0.01:
            fade_parts.append(f"fade=t=out:st={max(0.1, total_dur - fade_out_d):.3f}:d={fade_out_d:.2f}")
        fade_chain = f"[{final_v}]{','.join(fade_parts)}[vout]" if fade_parts else f"[{final_v}]null[vout]"

        play_entry_sfx = is_first and (
            transition_style == "fade_whoosh" or (transition_style == "none" and not clean_style)
        )
        if play_entry_sfx:
            if transition_style == "fade_whoosh":
                sfx_src = (
                    f"aevalsrc='0.12*exp(-6*t)*sin(2*PI*(380+380*t)*t)+0.07*exp(-10*t)*sin(2*PI*570*t)':s=44100:d=0.35,"
                    f"aformat=sample_rates=44100:channel_layouts=stereo,afade=t=in:st=0:d=0.02,afade=t=out:st=0.25:d=0.10,"
                    f"apad=whole_dur={total_dur:.3f},atrim=duration={total_dur:.3f}[achime]"
                )
            else:
                sfx_src = (
                    f"aevalsrc='0.14*exp(-18*t)*sin(2*PI*(520+260*t)*t)':s=44100:d=0.16,"
                    f"aformat=sample_rates=44100:channel_layouts=stereo,apad=whole_dur={total_dur:.3f},atrim=duration={total_dur:.3f}[achime]"
                )
            audio_chain = [
                sfx_src,
                f"[{audio_in_idx}:a]aresample=44100,aformat=sample_rates=44100:channel_layouts=stereo,loudnorm=I=-16:TP=-1.5:LRA=11,aresample=44100,apad=whole_dur={total_dur:.3f},atrim=duration={total_dur:.3f}[anarr]",
                "[achime][anarr]amix=inputs=2:duration=first:normalize=0[aout]",
            ]
        else:
            audio_chain = [
                f"[{audio_in_idx}:a]aresample=44100,aformat=sample_rates=44100:channel_layouts=stereo,loudnorm=I=-16:TP=-1.5:LRA=11,aresample=44100,apad=whole_dur={total_dur:.3f},atrim=duration={total_dur:.3f}[aout]",
            ]

        beat_mp4 = tmp_dir / f"m{idx:02d}_b{b_idx:02d}.mp4"
        filters = [*vid_chain, *sub_filters, fade_chain, *audio_chain]
        extra_hud_in = ["-i", str(hud_png)] if use_hud else []
        run([
            "ffmpeg", "-y", "-v", "error",
            *in_video_args,
            *extra_hud_in,
            "-i", str(clip.audio_path),
            *sub_inputs,
            "-filter_complex", ";".join(filters),
            "-map", "[vout]", "-map", "[aout]",
            *_video_encoder_args(),
            "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2",
            "-t", f"{total_dur:.3f}",
            str(beat_mp4),
        ])
        beat_mp4s.append(beat_mp4)
        # edit_map：逐拍记录真实成品毫秒位置（freeze 段源起止相同、speed=0.0）
        beat_dur_ms = int(round(duration(beat_mp4) * 1000))
        if beat.mode == "freeze":
            _record_edit(
                edit_hook, "freeze", _src_ms(t_frz), _src_ms(t_frz), 0.0, beat_dur_ms
            )
        elif beat.mode == "normal":
            _record_edit(edit_hook, "normal_replay", _src_ms(act_s), _src_ms(act_e), 1.0, beat_dur_ms)
        elif beat.mode == "step":
            speed = plan["speed"] if plan["speed"] > 0 else 0.5
            _record_edit(edit_hook, "step", _src_ms(act_s), _src_ms(act_e), speed, beat_dur_ms)
        else:
            speed = plan["speed"] if plan["speed"] > 0 else 0.5
            _record_edit(edit_hook, "slow", _src_ms(act_s), _src_ms(act_e), speed, beat_dur_ms)

    if moment.replay_normal_after:
        rep_s = max(orig_min_t, moment.start - 0.12)
        rep_e = min(orig_max_t, moment.end + 0.32)
        rep_mp4 = tmp_dir / f"m{idx:02d}_replay_normal.mp4"
        rep_fade_out = 0.16 if transition_style == "stinger" else (0.22 if transition_style == "fade_whoosh" else 0.0)
        _render_replay_normal_tail(
            local_src,
            rep_s - orig_min_t,
            max(0.8, rep_e - rep_s),
            rep_mp4,
            layout=layout,
            zoom_filter=_zoom_crop_filter(moment.zoom),
            mute_source_audio=mute_source_audio,
            fade_out_dur=rep_fade_out,
            pillarbox_crop=pillarbox_crop,
            vertical_box_h=vertical_box_h,
        )
        beat_mp4s.append(rep_mp4)
        _record_edit(
            edit_hook,
            "normal_replay",
            _src_ms(rep_s),
            _src_ms(rep_e),
            1.0,
            int(round(duration(rep_mp4) * 1000)),
        )

    beat_concat = tmp_dir / f"m{idx:02d}_concat.txt"
    beat_concat.write_text(
        "\n".join(f"file '{p.resolve().as_posix()}'" for p in beat_mp4s) + "\n",
        encoding="utf-8",
    )
    run([
        "ffmpeg", "-y", "-v", "error",
        "-f", "concat", "-safe", "0", "-i", str(beat_concat),
        "-c", "copy",
        str(out_mp4),
    ])
    return out_mp4


def _render_outro(
    video: Path,
    round_end: float,
    time_offset: float,
    analysis: RoundAnalysis,
    clip: NarrationClip,
    out_mp4: Path,
    tmp_dir: Path,
    *,
    layout: str = "landscape",
) -> Path:
    dur = clip.duration + 1.0
    raw_bg = _extract_frame(video, max(0.0, round_end - 2.0 - time_offset), tmp_dir / "outro_raw.png")
    card_bg = _render_outro_backdrop(
        raw_bg,
        tmp_dir / "outro_card.jpg",
        analysis.number,
        analysis.lessons,
        analysis.edge,
        layout=layout,
    )
    sub_inputs, sub_filters, final_v = _build_subtitle_chain("v0", clip.subtitles, 2, tmp_dir, "outro", layout=layout)
    tw, th = (VW, VH) if layout == "vertical" else (W, H)

    filters = [
        f"[0:v]scale={tw}:{th},fps={FPS},setsar=1,format=yuv420p,trim=duration={dur:.3f},setpts=PTS-STARTPTS[v0]",
        *sub_filters,
        f"[1:a]aformat=sample_rates=44100:channel_layouts=stereo,loudnorm=I=-16:TP=-1.5:LRA=11,aresample=44100,apad=whole_dur={dur:.3f},atrim=duration={dur:.3f}[aout]",
    ]
    run([
        "ffmpeg", "-y", "-v", "error",
        "-loop", "1", "-t", f"{dur + 0.2:.3f}", "-i", str(card_bg),
        "-i", str(clip.audio_path),
        *sub_inputs,
        "-filter_complex", ";".join(filters),
        "-map", f"[{final_v}]", "-map", "[aout]",
        *_video_encoder_args(),
        "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2",
        "-t", f"{dur:.3f}",
        str(out_mp4),
    ])
    return out_mp4


def _schedule_commentary(
    lines: list[tuple[CommentaryLine, NarrationClip]],
    seg_start: float,
    seg_end: float,
    *,
    has_following_moment: bool = False,
) -> list[tuple[float, NarrationClip]]:
    """把落在该段原速画面内的伴随解说按时间排布，严防重叠与截尾溢出。"""
    seg_dur = seg_end - seg_start
    scheduled: list[tuple[float, NarrationClip]] = []
    cursor = 0.0
    for line, clip in sorted(lines, key=lambda x: x[0].start):
        if not commentary_belongs_to_segment(
            line.start, seg_start, seg_end, has_following_moment=has_following_moment
        ):
            continue
        rel_t = max(cursor, line.start - seg_start)
        if rel_t + clip.duration > seg_dur - 0.35:
            shifted = max(cursor, seg_dur - clip.duration - 0.35)
            if shifted + clip.duration <= seg_dur - 0.2:
                rel_t = shifted
            else:
                raise RuntimeError(
                    f"原速段 [{seg_start:.1f}s–{seg_end:.1f}s] 伴随解说溢出："
                    f"{clip.audio_path.name} ({clip.duration:.2f}s) 排在 {rel_t:.2f}s 超过段长 {seg_dur:.2f}s，请精简该段解说词"
                )
        scheduled.append((rel_t, clip))
        cursor = rel_t + clip.duration + 0.45
    return scheduled


def _resolve_clip(
    key: str,
    text: str,
    out_mp3: Path,
    manifest: NarrationManifest | None,
    round_dir: Path,
    *,
    voice: str | None,
    rate: str,
    tts_backend: str | None,
    force_tts: bool,
) -> NarrationClip:
    if manifest is not None and not force_tts and key in manifest.items:
        if manifest.items[key].text != text:
            raise RuntimeError(f"配音 {key} 文本已过期，请重跑 tts/plan")
        clip = manifest_item_to_clip(manifest.items[key], round_dir)
        if clip.audio_path.exists():
            return clip
    return synthesize(text, out_mp3, voice=voice, rate=rate, backend=tts_backend, force=force_tts)


def render_round(
    video: Path,
    analysis: RoundAnalysis,
    round_dir: Path,
    *,
    out_video: Path | None = None,
    match_title: str = "",
    layout: str = "landscape",
    vertical_title: str = "",
    vertical_subtitle: str = "",
    time_offset: float = 0.0,
    voice: str | None = None,
    rate: str = DEFAULT_RATE,
    tts_backend: str | None = None,
    min_confidence: str = "medium",
    force_tts: bool = False,
    manifest: NarrationManifest | None = None,
    plan: TimelinePlan | None = None,
    log: Callable[[str], None] = print,
) -> Path:
    """根据 RoundAnalysis（及可选 NarrationManifest / TimelinePlan）渲染整回合教学视频。"""
    if layout not in ("landscape", "vertical"):
        raise ValueError(f"不支持的 layout={layout!r}，仅支持 'landscape' 或 'vertical'")

    clean_style = analysis.visual_style == "clean"
    mute_source_audio = analysis.source_audio_mode == "mute"
    transition_style = analysis.transition_style
    v_title = vertical_title or match_title
    v_subtitle = vertical_subtitle or f"第{analysis.number}回合解析"
    pillarbox_crop = (
        detect_vertical_pillarbox_crop(video, analysis.start, analysis.end, time_offset=time_offset)
        if layout == "vertical"
        else None
    )
    vertical_box_h = _vertical_box_height(pillarbox_crop)
    if pillarbox_crop is not None:
        log(f"  [vertical] 检测到左右黑边，自动裁切 {pillarbox_crop[0]}×{pillarbox_crop[1]}@{pillarbox_crop[2]} → 竖屏画面放大至 {V_BOX_W}×{vertical_box_h}")

    conf_rank = {"low": 0, "medium": 1, "high": 2}
    min_rank = conf_rank.get(min_confidence, 1)
    moments = sorted(
        (m for m in analysis.moments if m.enabled and conf_rank[m.confidence] >= min_rank),
        key=lambda m: m.end,
    )
    if not moments:
        raise RuntimeError("没有启用的片段可供渲染")

    narr_dir = round_dir / "narration"
    work_dir = render_work_dir(round_dir, layout)
    parts_dir = work_dir / "parts"
    tmp_dir = work_dir / "render_tmp"
    narr_dir.mkdir(parents=True, exist_ok=True)
    if parts_dir.exists():
        shutil.rmtree(parts_dir)
    parts_dir.mkdir(parents=True, exist_ok=True)
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    if manifest is None and not force_tts:
        manifest = load_narration_manifest(round_dir)

    full_mode = bool(analysis.commentary)
    has_outro = bool(analysis.outro_narration and analysis.outro_narration.strip())
    clip_by_key: dict[str, NarrationClip] = {}

    moment_tts_count = sum(len(m.beats) if m.beats else 1 for m in moments)
    total_tts = moment_tts_count + (1 if has_outro else 0) + (len(analysis.commentary) if full_mode else 1)
    src_note = "manifest 预合成" if manifest is not None else f"backend={tts_backend or 'auto'}"
    log(f"① 加载/合成中文配音（{src_note}，style={analysis.visual_style}，共 {total_tts} 段）")

    moment_clips: list[NarrationClip | list[NarrationClip]] = []
    for i, m in enumerate(moments, 1):
        if m.beats:
            b_clips: list[NarrationClip] = []
            for j, b in enumerate(m.beats, 1):
                k = f"moment_{i:02d}_b{j:02d}"
                c = _resolve_clip(
                    k, b.text, narr_dir / f"{k}.mp3", manifest, round_dir,
                    voice=voice, rate=rate, tts_backend=tts_backend, force_tts=force_tts,
                )
                clip_by_key[k] = c
                b_clips.append(c)
            moment_clips.append(b_clips)
        else:
            k = f"moment_{i:02d}"
            c = _resolve_clip(
                k, m.narration, narr_dir / f"{k}.mp3", manifest, round_dir,
                voice=voice, rate=rate, tts_backend=tts_backend, force_tts=force_tts,
            )
            clip_by_key[k] = c
            moment_clips.append(c)

    outro_clip: NarrationClip | None = None
    if has_outro:
        outro_clip = _resolve_clip(
            "outro", analysis.outro_narration, narr_dir / "outro.mp3", manifest, round_dir,
            voice=voice, rate=rate, tts_backend=tts_backend, force_tts=force_tts,
        )
        clip_by_key["outro"] = outro_clip

    parts: list[Path] = []
    edit_segments: list[EditMapSegment] = []
    output_cursor_ms = 0

    def _hook(kind: str, s0: int, s1: int, speed: float, out_dur_ms: int) -> None:
        """记录一段实际拼入成片的分段（输出时间轴由真实分段时长累加推进）。"""
        nonlocal output_cursor_ms
        dur_ms = max(1, int(out_dur_ms))
        edit_segments.append(
            EditMapSegment(
                seg_id=f"seg{len(edit_segments) + 1:03d}",
                kind=kind,  # type: ignore[arg-type]
                source_start_ms=max(0, int(s0)),
                source_end_ms=max(max(0, int(s0)), int(s1)),
                output_start_ms=output_cursor_ms,
                output_end_ms=output_cursor_ms + dur_ms,
                speed=float(speed),
            )
        )
        output_cursor_ms += dur_ms

    def _record_part(part: Path, kind: str, s0: float, s1: float, speed: float) -> None:
        _hook(kind, _src_ms(s0), _src_ms(s1), speed, int(round(duration(part) * 1000)))

    trigger_pad = 0.35 if clean_style else 0.60
    if full_mode:
        comm_pairs: list[tuple[CommentaryLine, NarrationClip]] = []
        line_by_key: dict[str, CommentaryLine] = {}
        card_by_clip_id: dict[int, StatCardSpec | None] = {}
        for i, line in enumerate(analysis.commentary, 1):
            k = f"live_{i:02d}"
            c = _resolve_clip(
                k, line.text, narr_dir / f"{k}.mp3", manifest, round_dir,
                voice=voice, rate=rate, tts_backend=tts_backend, force_tts=force_tts,
            )
            clip_by_key[k] = c
            line_by_key[k] = line
            card_by_clip_id[id(c)] = line.stat_card
            comm_pairs.append((line, c))

        plan_live_by_idx = {seg.seg_index: seg for seg in (plan.live_segments if plan else [])}

        cur_t = analysis.effective_live_start()
        seg_idx = 0
        after_breakdown = False
        live_fade_d = 0.16 if transition_style == "stinger" else (0.22 if transition_style == "fade_whoosh" else 0.0)
        for i, (m, clip) in enumerate(zip(moments, moment_clips), 1):
            trigger_t = min(analysis.end, m.end + trigger_pad)
            if trigger_t > cur_t + 0.4:
                seg_idx += 1
                if seg_idx in plan_live_by_idx:
                    sched = [
                        (
                            sc.rel_start,
                            clip_by_key[sc.key],
                            sc.recommended_atempo,
                            line_by_key[sc.key].stat_card if sc.key in line_by_key else None,
                        )
                        for sc in plan_live_by_idx[seg_idx].scheduled
                        if sc.key in clip_by_key
                    ]
                else:
                    sched = [
                        (rel_t, c, 1.0, card_by_clip_id.get(id(c)))
                        for rel_t, c in _schedule_commentary(comm_pairs, cur_t, trigger_t, has_following_moment=True)
                    ]
                log(f"② 渲染完整回合原速段 {seg_idx}（{cur_t:.1f}s – {trigger_t:.1f}s，含 {len(sched)} 条伴随解说）")
                live_part = _render_live_segment(
                    video, cur_t, trigger_t, time_offset, analysis.number,
                    sched, parts_dir / f"{seg_idx:02d}a_live.mp4", tmp_dir, seg_idx,
                    show_intro_banner=(seg_idx == 1), match_title=match_title,
                    round_theme=analysis.round_theme,
                    layout=layout, vertical_title=v_title, vertical_subtitle=v_subtitle,
                    clean_style=clean_style,
                    mute_source_audio=mute_source_audio,
                    fade_in_dur=(live_fade_d if after_breakdown else 0.0),
                    fade_out_dur=live_fade_d,
                    whoosh_in=(after_breakdown and transition_style == "fade_whoosh"),
                    pillarbox_crop=pillarbox_crop, vertical_box_h=vertical_box_h,
                )
                parts.append(live_part)
                _record_part(live_part, "live", cur_t, trigger_t, 1.0)
            if transition_style == "stinger":
                t_in = _render_transition_stinger(
                    video, trigger_t, time_offset,
                    parts_dir / f"{seg_idx:02d}b_trans_in_{i:02d}.mp4", tmp_dir,
                    kind="to_breakdown",
                    badge_text=f"慢放拆解 · 精讲 {i}/{len(moments)}",
                    title_text=m.title,
                    subtitle_text=f"{m.actor} · {' / '.join(m.techniques[:3])}" if m.techniques else m.actor,
                    layout=layout,
                )
                parts.append(t_in)
                _record_part(t_in, "transition", trigger_t, trigger_t, 0.0)
            if m.beats and isinstance(clip, list):
                replay_note = " + 1.0x原速回味" if m.replay_normal_after else ""
                log(f"③ 切入逐拍拆解 {i}/{len(moments)}：{m.title}（{len(m.beats)} 拍{replay_note}）")
                parts.append(
                    _render_moment_beats(
                        video, analysis.start, analysis.end, time_offset,
                        m, i, len(moments), clip, parts_dir / f"{seg_idx:02d}c_breakdown_{i:02d}.mp4", tmp_dir,
                        layout=layout, vertical_title=v_title, vertical_subtitle=v_subtitle,
                        clean_style=clean_style,
                        mute_source_audio=mute_source_audio,
                        transition_style=transition_style,
                        edit_hook=_hook,
                        pillarbox_crop=pillarbox_crop, vertical_box_h=vertical_box_h,
                    )
                )
            else:
                zoom_note = f" + 放大 {m.zoom.scale:.1f}x" if (m.zoom and m.zoom.scale > 1.01) else ""
                log(f"③ 切入教学精讲（legacy）{i}/{len(moments)}：{m.title}（慢放{zoom_note} + 定格）")
                legacy_part = _render_moment_slow_and_freeze(
                    video, analysis.start, analysis.end, time_offset,
                    m, i, len(moments), clip, parts_dir / f"{seg_idx:02d}c_breakdown_{i:02d}.mp4", tmp_dir,
                    layout=layout, vertical_title=v_title, vertical_subtitle=v_subtitle,
                    zoom_crop_filter=_zoom_crop_filter,
                    extract_frame=_extract_frame,
                    build_subtitle_chain=_build_subtitle_chain,
                    vertical_compose_filter=_vertical_compose_filter,
                    video_encoder_args=_video_encoder_args,
                )
                parts.append(legacy_part)
                _record_part(legacy_part, "slow", m.start, m.end, _effective_speed(m, legacy_part))
            cur_t = max(cur_t, trigger_t)
            has_more_live = (analysis.end - cur_t > 0.6)
            if transition_style == "stinger" and has_more_live:
                t_out = _render_transition_stinger(
                    video, cur_t, time_offset,
                    parts_dir / f"{seg_idx:02d}d_trans_out_{i:02d}.mp4", tmp_dir,
                    kind="to_live",
                    badge_text="回到实速 · 继续看局",
                    title_text=f"第 {analysis.number} 回合",
                    subtitle_text="保持原速节奏",
                    layout=layout,
                )
                parts.append(t_out)
                _record_part(t_out, "transition", cur_t, cur_t, 0.0)
            after_breakdown = True

        if analysis.end - cur_t > 0.6:
            seg_idx += 1
            if seg_idx in plan_live_by_idx:
                sched = [
                    (
                        sc.rel_start,
                        clip_by_key[sc.key],
                        sc.recommended_atempo,
                        line_by_key[sc.key].stat_card if sc.key in line_by_key else None,
                    )
                    for sc in plan_live_by_idx[seg_idx].scheduled
                    if sc.key in clip_by_key
                ]
            else:
                sched = [
                    (rel_t, c, 1.0, card_by_clip_id.get(id(c)))
                    for rel_t, c in _schedule_commentary(comm_pairs, cur_t, analysis.end, has_following_moment=False)
                ]
            log(f"② 渲染回合收尾原速段 {seg_idx}（{cur_t:.1f}s – {analysis.end:.1f}s）")
            tail_live = _render_live_segment(
                video, cur_t, analysis.end, time_offset, analysis.number,
                sched, parts_dir / f"{seg_idx:02d}a_live.mp4", tmp_dir, seg_idx,
                layout=layout, vertical_title=v_title, vertical_subtitle=v_subtitle,
                clean_style=clean_style,
                mute_source_audio=mute_source_audio,
                fade_in_dur=(live_fade_d if after_breakdown else 0.0),
                fade_out_dur=(live_fade_d if has_outro else 0.0),
                whoosh_in=(after_breakdown and transition_style == "fade_whoosh"),
                pillarbox_crop=pillarbox_crop, vertical_box_h=vertical_box_h,
            )
            parts.append(tail_live)
            _record_part(tail_live, "live", cur_t, analysis.end, 1.0)
    else:
        intro_clip = _resolve_clip(
            "intro", analysis.intro_narration, narr_dir / "intro.mp3", manifest, round_dir,
            voice=voice, rate=rate, tts_backend=tts_backend, force_tts=force_tts,
        )
        log(f"② 渲染片头（legacy，{intro_clip.duration:.1f}s）")
        intro_part = _render_intro(
            video, analysis.start, time_offset, analysis.number, match_title,
            intro_clip, parts_dir / "00_intro.mp4", tmp_dir,
            layout=layout, vertical_title=v_title, vertical_subtitle=v_subtitle,
            round_theme=analysis.round_theme,
            build_subtitle_chain=_build_subtitle_chain,
            vertical_compose_filter=_vertical_compose_filter,
            video_encoder_args=_video_encoder_args,
        )
        parts.append(intro_part)
        # 静态片头卡：源时间轴锚点相同（speed>0 只是为了让静态段通过 schema 校验）
        _record_part(intro_part, "intro", analysis.start, analysis.start, 1.0)
        for i, (m, clip) in enumerate(zip(moments, moment_clips), 1):
            log(f"③ 渲染片段（legacy）{i}/{len(moments)}：{m.title}")
            normal_part = _render_moment_normal(
                video, analysis.start, analysis.end, time_offset,
                m, i, len(moments), parts_dir / f"{i:02d}a_normal.mp4", tmp_dir,
                layout=layout, vertical_title=v_title, vertical_subtitle=v_subtitle,
                vertical_compose_filter=_vertical_compose_filter,
                video_encoder_args=_video_encoder_args,
            )
            parts.append(normal_part)
            _record_part(normal_part, "normal_replay", m.start, m.end, 1.0)
            if m.beats and isinstance(clip, list):
                parts.append(
                    _render_moment_beats(
                        video, analysis.start, analysis.end, time_offset,
                        m, i, len(moments), clip, parts_dir / f"{i:02d}b_explain.mp4", tmp_dir,
                        layout=layout, vertical_title=v_title, vertical_subtitle=v_subtitle,
                        clean_style=clean_style,
                        edit_hook=_hook,
                    )
                )
            else:
                explain_part = _render_moment_slow_and_freeze(
                    video, analysis.start, analysis.end, time_offset,
                    m, i, len(moments), clip, parts_dir / f"{i:02d}b_explain.mp4", tmp_dir,
                    layout=layout, vertical_title=v_title, vertical_subtitle=v_subtitle,
                    zoom_crop_filter=_zoom_crop_filter,
                    extract_frame=_extract_frame,
                    build_subtitle_chain=_build_subtitle_chain,
                    vertical_compose_filter=_vertical_compose_filter,
                    video_encoder_args=_video_encoder_args,
                )
                parts.append(explain_part)
                _record_part(explain_part, "slow", m.start, m.end, _effective_speed(m, explain_part))

    if outro_clip is not None:
        log(f"④ 渲染片尾总结卡片（{outro_clip.duration:.1f}s）")
        outro_part = _render_outro(
            video, analysis.end, time_offset, analysis, outro_clip,
            parts_dir / "99_outro.mp4", tmp_dir,
            layout=layout,
        )
        parts.append(outro_part)
        # 静态片尾卡：源时间轴锚定在回合终点
        _record_part(outro_part, "outro", analysis.end, analysis.end, 1.0)

    concat_list = tmp_dir / "concat.txt"
    concat_list.write_text(
        "\n".join(f"file '{p.resolve().as_posix()}'" for p in parts) + "\n",
        encoding="utf-8",
    )
    suffix = "_vertical" if layout == "vertical" else ""
    final_video = out_video or (round_dir / f"round_{analysis.number:02d}{suffix}.mp4")
    final_video.parent.mkdir(parents=True, exist_ok=True)
    log(f"⑤ 拼接成片 → {final_video}")
    run([
        "ffmpeg", "-y", "-v", "error",
        "-f", "concat", "-safe", "0", "-i", str(concat_list),
        "-c", "copy", "-movflags", "+faststart",
        str(final_video),
    ])

    if edit_segments:
        real_ms = int(round(duration(final_video) * 1000))
        total_output_ms = max(output_cursor_ms, real_ms, edit_segments[-1].output_end_ms)
        edit_map = EditMap(
            round_number=analysis.number,
            total_output_ms=total_output_ms,
            segments=edit_segments,
        )
        save_edit_map(edit_map, work_dir / "edit_map.json")
        log(f"⑥ edit_map.json 已写入（{len(edit_segments)} 段 / 成品 {total_output_ms} ms）")
    (work_dir / "render_manifest.json").write_text(json.dumps({
        "layout": layout, "video_path": str(final_video.resolve()),
        "video_sha256": sha256_file(final_video), "analysis_sha256": model_fingerprint(analysis),
        "parts": {p.name: sha256_file(p) for p in parts},
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return final_video
