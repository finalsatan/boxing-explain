"""历史渲染路径归档（Legacy）：旧版集锦模式与匀速双遍慢放模式。

主流程已收敛为「完整回合伴随 + MomentBeat 分拍精讲」（见 render.py）。
本模块仅用于兼容未提供 commentary 或 beats 的历史 analysis.json 与回归测试。
"""

from __future__ import annotations

from pathlib import Path

from .media import run
from .schemas import Moment
from .tts import NarrationClip
from .ui_overlay import (
    H,
    W,
    _render_hud_png,
    _render_intro_overlay,
    _render_vertical_hud_png,
)

FPS = 30
MIN_FREEZE = 2.6
MIN_SPEED = 0.25
MAX_SPEED = 0.55


def _render_intro(
    video: Path,
    round_start: float,
    time_offset: float,
    round_num: int,
    match_title: str,
    clip: NarrationClip,
    out_mp4: Path,
    tmp_dir: Path,
    *,
    layout: str = "landscape",
    vertical_title: str = "",
    vertical_subtitle: str = "",
    round_theme: str = "",
    build_subtitle_chain,
    vertical_compose_filter,
    video_encoder_args,
) -> Path:
    dur = clip.duration + 0.5
    if layout == "vertical":
        hud = _render_vertical_hud_png(
            tmp_dir / "intro_hud.png",
            badge_text=f"第 {round_num} 回合 · 教学解读",
            badge_bg=(200, 38, 56, 240),
            vertical_title=vertical_title,
            vertical_subtitle=vertical_subtitle,
        )
        v_chain = [
            f"[0:v]scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,fps={FPS},setsar=1,format=yuv420p,trim=duration={dur:.3f},setpts=PTS-STARTPTS[vnorm]",
            *vertical_compose_filter("vnorm", "v0"),
            "[v0][1:v]overlay=0:0[vbase]",
        ]
    else:
        hud = _render_intro_overlay(tmp_dir / "intro_hud.png", round_num, match_title, round_theme=round_theme)
        v_chain = [
            f"[0:v]scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,fps={FPS},setsar=1,format=yuv420p,trim=duration={dur:.3f},setpts=PTS-STARTPTS[v0]",
            "[v0][1:v]overlay=0:0[vbase]",
        ]
    sub_inputs, sub_filters, final_v = build_subtitle_chain("vbase", clip.subtitles, 3, tmp_dir, "intro", layout=layout)

    filters = [
        *v_chain,
        *sub_filters,
        f"[0:a]aformat=sample_rates=44100:channel_layouts=stereo,volume=0.18,afade=t=in:st=0:d=0.3,afade=t=out:st={max(0.1, dur-0.3):.3f}:d=0.3,apad=whole_dur={dur:.3f},atrim=duration={dur:.3f}[abg]",
        f"[2:a]aformat=sample_rates=44100:channel_layouts=stereo,loudnorm=I=-16:TP=-1.5:LRA=11,aresample=44100,apad=whole_dur={dur:.3f},atrim=duration={dur:.3f}[anarr]",
        "[abg][anarr]amix=inputs=2:duration=first:normalize=0[aout]",
    ]
    run([
        "ffmpeg", "-y", "-v", "error",
        "-ss", f"{max(0.0, round_start - time_offset):.3f}", "-t", f"{dur + 0.5:.3f}", "-i", str(video),
        "-i", str(hud),
        "-i", str(clip.audio_path),
        *sub_inputs,
        "-filter_complex", ";".join(filters),
        "-map", f"[{final_v}]", "-map", "[aout]",
        *video_encoder_args(),
        "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2",
        "-t", f"{dur:.3f}",
        str(out_mp4),
    ])
    return out_mp4


def _render_moment_normal(
    video: Path,
    round_start: float,
    round_end: float,
    time_offset: float,
    moment: Moment,
    idx: int,
    total: int,
    out_mp4: Path,
    tmp_dir: Path,
    *,
    layout: str = "landscape",
    vertical_title: str = "",
    vertical_subtitle: str = "",
    vertical_compose_filter,
    video_encoder_args,
) -> Path:
    s = max(round_start, moment.start - 1.8)
    e = min(round_end, moment.end + 1.0)
    dur = max(1.5, e - s)
    if layout == "vertical":
        hud = _render_vertical_hud_png(
            tmp_dir / f"m{idx:02d}_norm_hud.png",
            badge_text="原速 1.0x",
            badge_bg=(24, 128, 118, 235),
            title_text=f"片段 {idx}/{total} · {moment.title}",
            vertical_title=vertical_title,
            vertical_subtitle=vertical_subtitle,
        )
        v_chain = [
            f"[0:v]scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,fps={FPS},setsar=1,format=yuv420p,trim=duration={dur:.3f},setpts=PTS-STARTPTS[vnorm]",
            *vertical_compose_filter("vnorm", "v0"),
            "[v0][1:v]overlay=0:0[vout]",
        ]
    else:
        hud = _render_hud_png(
            tmp_dir / f"m{idx:02d}_norm_hud.png",
            badge_text="原速 1.0x",
            badge_bg=(24, 128, 118, 235),
            title_text=f"片段 {idx}/{total} · {moment.title}",
            sub_text=f"{moment.actor} · {' / '.join(moment.techniques[:3])}",
        )
        v_chain = [
            f"[0:v]scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,fps={FPS},setsar=1,format=yuv420p,trim=duration={dur:.3f},setpts=PTS-STARTPTS[v0]",
            "[v0][1:v]overlay=0:0[vout]",
        ]
    filters = [
        *v_chain,
        f"[0:a]aformat=sample_rates=44100:channel_layouts=stereo,volume=0.72,afade=t=in:st=0:d=0.15,afade=t=out:st={max(0.1, dur-0.2):.3f}:d=0.2,apad=whole_dur={dur:.3f},atrim=duration={dur:.3f}[aout]",
    ]
    run([
        "ffmpeg", "-y", "-v", "error",
        "-ss", f"{max(0.0, s - time_offset):.3f}", "-t", f"{dur + 0.4:.3f}", "-i", str(video),
        "-i", str(hud),
        "-filter_complex", ";".join(filters),
        "-map", "[vout]", "-map", "[aout]",
        *video_encoder_args(),
        "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2",
        "-t", f"{dur:.3f}",
        str(out_mp4),
    ])
    return out_mp4


def _render_moment_slow_and_freeze(
    video: Path,
    round_start: float,
    round_end: float,
    time_offset: float,
    moment: Moment,
    idx: int,
    total: int,
    clip: NarrationClip,
    out_mp4: Path,
    tmp_dir: Path,
    *,
    layout: str = "landscape",
    vertical_title: str = "",
    vertical_subtitle: str = "",
    zoom_crop_filter,
    extract_frame,
    build_subtitle_chain,
    vertical_compose_filter,
    video_encoder_args,
) -> Path:
    src_s, src_e = moment.start, moment.end
    if src_e - src_s < 2.2:
        pad = (2.2 - (src_e - src_s)) / 2
        src_s = max(round_start, src_s - pad)
        src_e = min(round_end, src_e + pad)
    action_dur = max(1.0, src_e - src_s)
    has_zoom = moment.zoom is not None and moment.zoom.scale > 1.01
    loops = 2 if (clip.duration - action_dur / MIN_SPEED) > 4.5 or (has_zoom and action_dur <= 4.2 and clip.duration >= 13.0) else 1
    target_slow = max(3.0, clip.duration - (3.4 if loops == 2 else MIN_FREEZE))
    speed = max(MIN_SPEED, min(MAX_SPEED, (action_dur * loops) / target_slow))
    one_loop_dur = action_dur / speed
    slow_dur = one_loop_dur * loops
    freeze_dur = max(MIN_FREEZE, clip.duration - slow_dur + 0.6)
    total_dur = slow_dur + freeze_dur

    zoom_filter = zoom_crop_filter(moment.zoom)
    key_frame = extract_frame(video, moment.key_time - time_offset, tmp_dir / f"m{idx:02d}_key.png", zoom=moment.zoom)

    badge_p1 = f"教学精讲 · 慢放 {speed:.2f}x"
    if loops == 1 and has_zoom:
        badge_p1 = f"放大特写 {moment.zoom.scale:.1f}x · 慢放 {speed:.2f}x"
    badge_p2 = f"放大特写 {moment.zoom.scale:.1f}x · 慢放 {speed:.2f}x" if has_zoom else f"教学精讲 · 再看一遍 {speed:.2f}x"
    badge_frz = f"关键帧定格 · 放大 {moment.zoom.scale:.1f}x" if has_zoom else "关键帧定格"

    if layout == "vertical":
        hud_p1 = _render_vertical_hud_png(
            tmp_dir / f"m{idx:02d}_slow1_hud.png",
            badge_text=f"慢放精讲 · {speed:.2f}x" if not (loops == 1 and has_zoom) else f"放大特写 {moment.zoom.scale:.1f}x · {speed:.2f}x",
            badge_bg=(208, 52, 56, 238),
            title_text=moment.title,
            vertical_title=vertical_title,
            vertical_subtitle=vertical_subtitle,
        )
        hud_p2 = _render_vertical_hud_png(
            tmp_dir / f"m{idx:02d}_slow2_hud.png",
            badge_text=f"放大特写 {moment.zoom.scale:.1f}x · {speed:.2f}x" if has_zoom else f"慢放精讲 · 再看一遍 {speed:.2f}x",
            badge_bg=(184, 42, 118, 238) if has_zoom else (208, 52, 56, 238),
            title_text=moment.title,
            vertical_title=vertical_title,
            vertical_subtitle=vertical_subtitle,
        )
        hud_freeze = _render_vertical_hud_png(
            tmp_dir / f"m{idx:02d}_freeze_hud.png",
            badge_text=f"关键定格 · 放大 {moment.zoom.scale:.1f}x" if has_zoom else "关键定格",
            badge_bg=(218, 152, 24, 242),
            title_text=moment.title,
            teaching_point=moment.teaching_point,
            vertical_title=vertical_title,
            vertical_subtitle=vertical_subtitle,
        )
    else:
        hud_p1 = _render_hud_png(
            tmp_dir / f"m{idx:02d}_slow1_hud.png",
            badge_text=badge_p1,
            badge_bg=(208, 52, 56, 238),
            title_text=f"精讲 {idx}/{total} · {moment.title}",
            sub_text=f"{moment.actor} · {' / '.join(moment.techniques[:3])}",
        )
        hud_p2 = _render_hud_png(
            tmp_dir / f"m{idx:02d}_slow2_hud.png",
            badge_text=badge_p2,
            badge_bg=(184, 42, 118, 238) if has_zoom else (208, 52, 56, 238),
            title_text=f"精讲 {idx}/{total} · {moment.title}",
            sub_text=f"{moment.actor} · {' / '.join(moment.techniques[:3])}",
        )
        hud_freeze = _render_hud_png(
            tmp_dir / f"m{idx:02d}_freeze_hud.png",
            badge_text=badge_frz,
            badge_bg=(218, 152, 24, 242),
            title_text=f"精讲 {idx}/{total} · {moment.title}",
            teaching_point=moment.teaching_point,
        )

    sub_inputs, sub_filters, final_v = build_subtitle_chain("vcat", clip.subtitles, 6, tmp_dir, f"m{idx:02d}", layout=layout)
    base_norm = (
        f"[0:v]setpts=(PTS-STARTPTS)/{speed:.5f},"
        f"scale={W}:{H}:force_original_aspect_ratio=decrease,"
        f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,fps={FPS},setsar=1,format=yuv420p"
    )
    if layout == "vertical":
        if loops == 2:
            slow_chain = [
                f"{base_norm},trim=duration={one_loop_dur:.3f},setpts=PTS-STARTPTS,split=2[sl1_raw][sl2_in]",
                *vertical_compose_filter("sl1_raw", "sl1_v"),
                "[sl1_v][2:v]overlay=0:0[sl1]",
                *vertical_compose_filter("sl2_in", "sl2_v", zoom_filter=zoom_filter),
                "[sl2_v][3:v]overlay=0:0[sl2]",
                "[sl1][sl2]concat=n=2:v=1:a=0[vslow]",
            ]
        else:
            slow_chain = [
                f"{base_norm},trim=duration={slow_dur:.3f},setpts=PTS-STARTPTS[vslow_src]",
                *vertical_compose_filter("vslow_src", "vslow_raw", zoom_filter=zoom_filter),
                "[vslow_raw][2:v]overlay=0:0[vslow]",
            ]
        freeze_chain = [
            f"[1:v]scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,fps={FPS},setsar=1,format=yuv420p,trim=duration={freeze_dur:.3f},setpts=PTS-STARTPTS[vfrz_src]",
            *vertical_compose_filter("vfrz_src", "vfrz_raw"),
            "[vfrz_raw][4:v]overlay=0:0[vfrz]",
        ]
    else:
        if loops == 2:
            slow_chain = [
                f"{base_norm},trim=duration={one_loop_dur:.3f},setpts=PTS-STARTPTS,split=2[sl1_raw][sl2_in]",
                "[sl1_raw][2:v]overlay=0:0[sl1]",
                f"[sl2_in]null{zoom_filter},format=yuv420p[sl2_z]",
                "[sl2_z][3:v]overlay=0:0[sl2]",
                "[sl1][sl2]concat=n=2:v=1:a=0[vslow]",
            ]
        else:
            slow_chain = [
                f"{base_norm}{zoom_filter},format=yuv420p,trim=duration={slow_dur:.3f},setpts=PTS-STARTPTS[vslow_raw]",
                "[vslow_raw][2:v]overlay=0:0[vslow]",
            ]
        freeze_chain = [
            f"[1:v]scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,fps={FPS},setsar=1,format=yuv420p,trim=duration={freeze_dur:.3f},setpts=PTS-STARTPTS[vfrz_raw]",
            "[vfrz_raw][4:v]overlay=0:0[vfrz]",
        ]

    filters = [
        *slow_chain,
        *freeze_chain,
        "[vslow][vfrz]concat=n=2:v=1:a=0[vcat]",
        *sub_filters,
        f"[{final_v}]fade=t=in:st=0:d=0.16,fade=t=out:st={max(0.1, total_dur - 0.16):.3f}:d=0.16[vfade]",
        f"aevalsrc='0.14*exp(-18*t)*sin(2*PI*(520+260*t)*t)':s=44100:d=0.16,aformat=sample_rates=44100:channel_layouts=stereo,apad=whole_dur={total_dur:.3f},atrim=duration={total_dur:.3f}[achime]",
        f"[5:a]aresample=44100,aformat=sample_rates=44100:channel_layouts=stereo,loudnorm=I=-16:TP=-1.5:LRA=11,aresample=44100,apad=whole_dur={total_dur:.3f},atrim=duration={total_dur:.3f}[anarr]",
        "[achime][anarr]amix=inputs=2:duration=first:normalize=0[aout]",
    ]
    run([
        "ffmpeg", "-y", "-v", "error",
        "-ss", f"{max(0.0, src_s - time_offset):.3f}", "-t", f"{action_dur + 0.3:.3f}", "-i", str(video),
        "-loop", "1", "-t", f"{freeze_dur + 0.2:.3f}", "-i", str(key_frame),
        "-i", str(hud_p1),
        "-i", str(hud_p2),
        "-i", str(hud_freeze),
        "-i", str(clip.audio_path),
        *sub_inputs,
        "-filter_complex", ";".join(filters),
        "-map", "[vfade]", "-map", "[aout]",
        *video_encoder_args(),
        "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2",
        "-t", f"{total_dur:.3f}",
        str(out_mp4),
    ])
    return out_mp4
