"""视频渲染模块：把 RoundAnalysis + TTS 配音渲染为逐回合教学解读视频。

渲染不依赖 ffmpeg 的 drawtext / libass 滤镜，所有角标、要点条、片头片尾卡片和
中文字幕均由 Pillow 绘制为高清透明 PNG，再通过 ffmpeg overlay 滤镜合成，确保在
macOS Homebrew 默认 ffmpeg 及 Linux 环境下均可稳定运行。
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Callable

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .media import cjk_font, run
from .schemas import CommentaryLine, Moment, RoundAnalysis, ZoomSpec
from .tts import DEFAULT_RATE, DEFAULT_VOICE, NarrationClip, SubtitleSpan, synthesize

W, H = 1920, 1080
FPS = 30
MIN_FREEZE = 2.6
MIN_SPEED = 0.25
MAX_SPEED = 0.55


def _s(v: float) -> int:
    """按 1280×720 逻辑基准等比缩放到当前输出分辨率。"""
    return round(v * W / 1280)

_VIDEO_ENCODER_ARGS: list[str] | None = None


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


def _font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(cjk_font(), size=_s(size))


def _draw_pill(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    font: ImageFont.FreeTypeFont,
    bg: tuple[int, int, int, int],
    fg: tuple[int, int, int, int] = (255, 255, 255, 255),
    pad_x: int = 18,
    pad_y: int = 10,
    radius: int = 10,
    outline: tuple[int, int, int, int] | None = None,
) -> tuple[int, int, int, int]:
    x, y = xy
    px, py, rad = _s(pad_x), _s(pad_y), _s(radius)
    bb = draw.textbbox((0, 0), text, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    rect = (x, y, x + tw + px * 2, y + th + py * 2)
    draw.rounded_rectangle(rect, radius=rad, fill=bg, outline=outline, width=_s(2) if outline else 0)
    draw.text((x + px - bb[0], y + py - bb[1]), text, font=font, fill=fg)
    return rect


def _render_hud_png(
    out: Path,
    badge_text: str,
    badge_bg: tuple[int, int, int, int],
    title_text: str = "",
    sub_text: str = "",
    teaching_point: str = "",
) -> Path:
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    f_badge = _font(24)
    f_title = _font(24)
    f_sub = _font(19)

    r1 = _draw_pill(draw, (_s(28), _s(22)), badge_text, f_badge, bg=badge_bg)
    if title_text:
        _draw_pill(
            draw,
            (r1[2] + _s(10), _s(22)),
            title_text,
            f_title,
            bg=(14, 18, 26, 238),
            outline=(255, 255, 255, 55),
        )
    if sub_text:
        _draw_pill(
            draw,
            (_s(28), r1[3] + _s(8)),
            sub_text,
            f_sub,
            bg=(14, 18, 26, 228),
            fg=(230, 236, 244, 255),
            pad_x=14,
            pad_y=7,
            radius=8,
        )

    if teaching_point:
        f_tag = _font(22)
        f_pt = _font(30)
        tag = "教学要点"
        bb_tag = draw.textbbox((0, 0), tag, font=f_tag)
        bb_pt = draw.textbbox((0, 0), teaching_point, font=f_pt)
        tag_w = (bb_tag[2] - bb_tag[0]) + _s(28)
        pt_w = bb_pt[2] - bb_pt[0]
        box_w = min(W - _s(80), tag_w + pt_w + _s(56))
        box_h = _s(68)
        bx = (W - box_w) // 2
        by = H - _s(188)
        draw.rounded_rectangle(
            (bx, by, bx + box_w, by + box_h),
            radius=_s(14),
            fill=(16, 20, 28, 235),
            outline=(245, 180, 45, 235),
            width=_s(3),
        )
        draw.rounded_rectangle(
            (bx + _s(10), by + _s(11), bx + _s(10) + tag_w, by + box_h - _s(11)),
            radius=_s(9),
            fill=(245, 180, 45, 255),
        )
        draw.text(
            (bx + _s(24) - bb_tag[0], by + (box_h - (bb_tag[3] - bb_tag[1])) // 2 - bb_tag[1]),
            tag,
            font=f_tag,
            fill=(18, 20, 24, 255),
        )
        draw.text(
            (bx + _s(28) + tag_w - bb_pt[0], by + (box_h - (bb_pt[3] - bb_pt[1])) // 2 - bb_pt[1]),
            teaching_point,
            font=f_pt,
            fill=(255, 255, 255, 255),
        )

    img.save(out)
    return out


def _render_intro_overlay(out: Path, round_num: int, match_title: str, include_badge: bool = True) -> Path:
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    if include_badge:
        _draw_pill(draw, (_s(28), _s(22)), f"第 {round_num} 回合 · 教学解读", _font(26), bg=(200, 38, 56, 240))

    f_big = _font(44)
    f_small = _font(24)
    heading = f"第 {round_num} 回合 战术与技术拆解"
    bb1 = draw.textbbox((0, 0), heading, font=f_big)
    bb2 = draw.textbbox((0, 0), match_title, font=f_small) if match_title else (0, 0, 0, 0)
    card_w = min(W - _s(120), max(bb1[2] - bb1[0], bb2[2] - bb2[0]) + _s(96))
    card_h = _s(136) if match_title else _s(90)
    cx = (W - card_w) // 2
    cy = _s(104)
    draw.rounded_rectangle(
        (cx, cy, cx + card_w, cy + card_h),
        radius=_s(18),
        fill=(12, 16, 24, 220),
        outline=(255, 255, 255, 65),
        width=_s(2),
    )
    draw.text(
        (cx + (card_w - (bb1[2] - bb1[0])) // 2 - bb1[0], cy + _s(22) - bb1[1]),
        heading,
        font=f_big,
        fill=(255, 255, 255, 255),
    )
    if match_title:
        draw.text(
            (cx + (card_w - (bb2[2] - bb2[0])) // 2 - bb2[0], cy + _s(84) - bb2[1]),
            match_title,
            font=f_small,
            fill=(245, 195, 70, 255),
        )

    img.save(out)
    return out


def _render_subtitle_png(out: Path, text: str) -> Path:
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    font = _font(32)
    bb = draw.textbbox((0, 0), text, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    pad_x, pad_y = _s(26), _s(12)
    bx = (W - (tw + pad_x * 2)) // 2
    by = H - th - pad_y * 2 - _s(34)
    draw.rounded_rectangle(
        (bx, by, bx + tw + pad_x * 2, by + th + pad_y * 2),
        radius=_s(12),
        fill=(8, 10, 14, 220),
    )
    tx = bx + pad_x - bb[0]
    ty = by + pad_y - bb[1]
    draw.text((tx + _s(2), ty + _s(2)), text, font=font, fill=(0, 0, 0, 220))
    draw.text((tx, ty), text, font=font, fill=(255, 255, 255, 255))
    img.save(out)
    return out


def _render_outro_backdrop(bg_frame: Path, out: Path, round_num: int, lessons: list[str], edge: str) -> Path:
    base = Image.open(bg_frame).convert("RGB").resize((W, H), Image.Resampling.LANCZOS)
    base = base.filter(ImageFilter.GaussianBlur(radius=_s(14))).convert("RGBA")
    dark = Image.new("RGBA", (W, H), (10, 14, 22, 195))
    img = Image.alpha_composite(base, dark)
    draw = ImageDraw.Draw(img)

    _draw_pill(draw, (_s(48), _s(36)), f"第 {round_num} 回合 · 总结与训练清单", _font(26), bg=(245, 180, 45, 245), fg=(18, 20, 24, 255))

    f_title = _font(36)
    draw.text((_s(52), _s(106)), "本回合带回训练馆练的要点", font=f_title, fill=(255, 255, 255, 255))

    f_num = _font(26)
    f_item = _font(30)
    y = _s(178)
    for idx, lesson in enumerate(lessons[:4], 1):
        draw.rounded_rectangle(
            (_s(52), y, W - _s(52), y + _s(72)),
            radius=_s(14),
            fill=(24, 30, 42, 220),
            outline=(255, 255, 255, 45),
            width=_s(2),
        )
        draw.rounded_rectangle((_s(68), y + _s(14), _s(114), y + _s(58)), radius=_s(10), fill=(210, 46, 62, 245))
        bbn = draw.textbbox((0, 0), str(idx), font=f_num)
        draw.text(
            (_s(68) + (_s(46) - (bbn[2] - bbn[0])) // 2 - bbn[0], y + _s(14) + (_s(44) - (bbn[3] - bbn[1])) // 2 - bbn[1]),
            str(idx),
            font=f_num,
            fill=(255, 255, 255, 255),
        )
        bbi = draw.textbbox((0, 0), lesson, font=f_item)
        draw.text((_s(134) - bbi[0], y + (_s(72) - (bbi[3] - bbi[1])) // 2 - bbi[1]), lesson, font=f_item, fill=(250, 252, 255, 255))
        y += _s(88)

    if edge:
        f_edge = _font(20)
        short_edge = edge if len(edge) <= 52 else edge[:51] + "…"
        draw.text((_s(54), y + _s(10)), f"回合态势：{short_edge}", font=f_edge, fill=(190, 202, 218, 240))

    img.convert("RGB").save(out, quality=92)
    return out


def _zoom_crop_filter(zoom: ZoomSpec | None) -> str:
    """把已归一化到 W×H 的画面按 zoom 配置裁剪并 Lanczos 放大回 W×H。"""
    if zoom is None or zoom.scale <= 1.01:
        return ""
    cw = max(64, int(W / zoom.scale) // 2 * 2)
    ch = max(64, int(H / zoom.scale) // 2 * 2)
    x = max(0, min(W - cw, int(round(zoom.cx * W - cw / 2))))
    y = max(0, min(H - ch, int(round(zoom.cy * H - ch / 2))))
    # 若焦点本身未靠近顶部（cy >= 0.42），避开顶部转播角标安全区；若需保住选手头部（cy < 0.42），允许顶格构图
    top_safe = _s(52)
    if zoom.cy >= 0.42 and y < top_safe and top_safe + ch <= H:
        y = top_safe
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


def _render_live_segment(
    video: Path,
    seg_start: float,
    seg_end: float,
    time_offset: float,
    round_num: int,
    scheduled_clips: list[tuple[float, NarrationClip]],
    out_mp4: Path,
    tmp_dir: Path,
    seg_idx: int,
    *,
    show_intro_banner: bool = False,
    match_title: str = "",
) -> Path:
    """渲染完整回合中一段原速比赛画面 + 伴随式中文解说 + 自动背景音压低（ducking）。"""
    dur = max(0.5, seg_end - seg_start)
    hud_live = _render_hud_png(
        tmp_dir / f"live_{seg_idx:02d}_hud.png",
        badge_text=f"第 {round_num} 回合 · 全程伴随解说",
        badge_bg=(24, 128, 118, 232),
    )

    inputs: list[str] = [
        "-ss", f"{max(0.0, seg_start - time_offset):.3f}", "-t", f"{dur + 0.5:.3f}", "-i", str(video),
        "-i", str(hud_live),
    ]
    next_idx = 2
    filters: list[str] = [
        f"[0:v]scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,fps={FPS},setsar=1,format=yuv420p,trim=duration={dur:.3f},setpts=PTS-STARTPTS[v0]",
        "[v0][1:v]overlay=0:0[vbase]",
    ]
    cur_v = "vbase"

    # 第一段开头 5.5 秒叠加片头标题卡，不遮挡后续交手
    if show_intro_banner:
        banner = _render_intro_overlay(tmp_dir / f"live_{seg_idx:02d}_banner.png", round_num, match_title, include_badge=False)
        inputs.extend(["-i", str(banner)])
        filters.append(f"[{cur_v}][{next_idx}:v]overlay=0:0:enable='between(t,0.3,5.8)'[vban]")
        cur_v = "vban"
        next_idx += 1

    # 汇总所有伴随解说音频与偏移后的字幕
    all_subs: list[SubtitleSpan] = []
    duck_terms: list[str] = []
    audio_labels: list[str] = []
    for k, (rel_t, clip) in enumerate(scheduled_clips):
        if rel_t >= dur - 0.2:
            continue
        inputs.extend(["-i", str(clip.audio_path)])
        a_idx = next_idx
        next_idx += 1
        delay_ms = max(0, int(round(rel_t * 1000)))
        a_lbl = f"ac{k}"
        filters.append(
            f"[{a_idx}:a]aresample=44100,aformat=sample_rates=44100:channel_layouts=stereo,"
            f"adelay={delay_ms}:all=1,"
            f"apad=whole_dur={dur:.3f},atrim=duration={dur:.3f}[{a_lbl}]"
        )
        audio_labels.append(f"[{a_lbl}]")
        end_t = min(dur, rel_t + clip.duration)
        duck_terms.append(f"between(t,{max(0.0, rel_t - 0.15):.3f},{min(dur, end_t + 0.15):.3f})")
        for sp in clip.subtitles:
            s_t = rel_t + sp.start
            e_t = min(dur - 0.05, rel_t + sp.end)
            if e_t > s_t + 0.1:
                all_subs.append(SubtitleSpan(start=s_t, end=e_t, text=sp.text))

    sub_inputs, sub_filters, final_v = _build_subtitle_chain(cur_v, all_subs, next_idx, tmp_dir, f"live_{seg_idx:02d}")
    inputs.extend(sub_inputs)
    filters.extend(sub_filters)

    # 背景原声：有解说时压低至 0.08（避免原英文解说干扰），间隙恢复至 0.52 保留真实拳声与欢呼
    if duck_terms:
        duck_expr = "+".join(duck_terms)
        vol_filter = f"volume='if({duck_expr},0.08,0.52)':eval=frame"
    else:
        vol_filter = "volume=0.52"

    filters.append(
        f"[0:a]aresample=44100,aformat=sample_rates=44100:channel_layouts=stereo,{vol_filter},"
        f"afade=t=in:st=0:d=0.15,afade=t=out:st={max(0.05, dur - 0.18):.3f}:d=0.18,"
        f"apad=whole_dur={dur:.3f},atrim=duration={dur:.3f}[abg]"
    )
    if audio_labels:
        if len(audio_labels) == 1:
            filters.append(f"{audio_labels[0]}loudnorm=I=-16:TP=-1.5:LRA=11,aresample=44100[avoice]")
        else:
            filters.append(
                f"{''.join(audio_labels)}amix=inputs={len(audio_labels)}:duration=first:normalize=0,"
                f"loudnorm=I=-16:TP=-1.5:LRA=11,aresample=44100[avoice]"
            )
        filters.append("[abg][avoice]amix=inputs=2:duration=first:normalize=0[aout]")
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


def _build_subtitle_chain(
    base_label: str,
    subs: list[SubtitleSpan],
    first_input_idx: int,
    tmp_dir: Path,
    prefix: str,
) -> tuple[list[str], list[str], str]:
    """为字幕列表生成 PNG 输入参数与 overlay 滤镜链。"""
    input_args: list[str] = []
    filters: list[str] = []
    cur = base_label
    for i, sp in enumerate(subs):
        png = _render_subtitle_png(tmp_dir / f"{prefix}_sub_{i:02d}.png", sp.text)
        input_args.extend(["-i", str(png)])
        inp_idx = first_input_idx + i
        nxt = f"vsub{i}"
        filters.append(f"[{cur}][{inp_idx}:v]overlay=0:0:enable='between(t,{sp.start:.3f},{sp.end:.3f})'[{nxt}]")
        cur = nxt
    return input_args, filters, cur


def _render_intro(
    video: Path,
    round_start: float,
    time_offset: float,
    round_num: int,
    match_title: str,
    clip: NarrationClip,
    out_mp4: Path,
    tmp_dir: Path,
) -> Path:
    dur = clip.duration + 0.5
    hud = _render_intro_overlay(tmp_dir / "intro_hud.png", round_num, match_title)
    sub_inputs, sub_filters, final_v = _build_subtitle_chain("vbase", clip.subtitles, 3, tmp_dir, "intro")

    filters = [
        f"[0:v]scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,fps={FPS},setsar=1,format=yuv420p,trim=duration={dur:.3f},setpts=PTS-STARTPTS[v0]",
        "[v0][1:v]overlay=0:0[vbase]",
        *sub_filters,
        f"[0:a]aformat=sample_rates=44100:channel_layouts=stereo,volume=0.18,afade=t=in:st=0:d=0.3,afade=t=out:st={max(0.1, dur-0.3):.3f}:d=0.3,apad=whole_dur={dur:.3f},atrim=duration={dur:.3f}[abg]",
        f"[2:a]aformat=sample_rates=44100:channel_layouts=stereo,loudnorm=I=-16:TP=-1.5:LRA=11,aresample=44100,apad=whole_dur={dur:.3f},atrim=duration={dur:.3f}[anarr]",
        "[abg][anarr]amix=inputs=2:duration=first:normalize=0[aout]",
    ]
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-ss", f"{max(0.0, round_start - time_offset):.3f}", "-t", f"{dur + 0.5:.3f}", "-i", str(video),
        "-i", str(hud),
        "-i", str(clip.audio_path),
        *sub_inputs,
        "-filter_complex", ";".join(filters),
        "-map", f"[{final_v}]", "-map", "[aout]",
        *_video_encoder_args(),
        "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2",
        "-t", f"{dur:.3f}",
        str(out_mp4),
    ]
    run(cmd)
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
) -> Path:
    s = max(round_start, moment.start - 1.8)
    e = min(round_end, moment.end + 1.0)
    dur = max(1.5, e - s)
    hud = _render_hud_png(
        tmp_dir / f"m{idx:02d}_norm_hud.png",
        badge_text="原速 1.0x",
        badge_bg=(24, 128, 118, 235),
        title_text=f"片段 {idx}/{total} · {moment.title}",
        sub_text=f"{moment.actor} · {' / '.join(moment.techniques[:3])}",
    )
    filters = [
        f"[0:v]scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,fps={FPS},setsar=1,format=yuv420p,trim=duration={dur:.3f},setpts=PTS-STARTPTS[v0]",
        "[v0][1:v]overlay=0:0[vout]",
        f"[0:a]aformat=sample_rates=44100:channel_layouts=stereo,volume=0.72,afade=t=in:st=0:d=0.15,afade=t=out:st={max(0.1, dur-0.2):.3f}:d=0.2,apad=whole_dur={dur:.3f},atrim=duration={dur:.3f}[aout]",
    ]
    run([
        "ffmpeg", "-y", "-v", "error",
        "-ss", f"{max(0.0, s - time_offset):.3f}", "-t", f"{dur + 0.4:.3f}", "-i", str(video),
        "-i", str(hud),
        "-filter_complex", ";".join(filters),
        "-map", "[vout]", "-map", "[aout]",
        *_video_encoder_args(),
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
) -> Path:
    # 动作极短时前后各微扩 0.4s，避免慢放过短、定格过长像 PPT
    src_s, src_e = moment.start, moment.end
    if src_e - src_s < 2.2:
        pad = (2.2 - (src_e - src_s)) / 2
        src_s = max(round_start, src_s - pad)
        src_e = min(round_end, src_e + pad)
    action_dur = max(1.0, src_e - src_s)
    has_zoom = moment.zoom is not None and moment.zoom.scale > 1.01
    # 若单遍最慢（0.25x）仍比解说短 4.5 秒以上，或配置了放大特写且适合“先全景慢放再放大特写”，走双遍回放
    loops = 2 if (clip.duration - action_dur / MIN_SPEED) > 4.5 or (has_zoom and action_dur <= 4.2 and clip.duration >= 13.0) else 1
    target_slow = max(3.0, clip.duration - (3.4 if loops == 2 else MIN_FREEZE))
    speed = max(MIN_SPEED, min(MAX_SPEED, (action_dur * loops) / target_slow))
    one_loop_dur = action_dur / speed
    slow_dur = one_loop_dur * loops
    freeze_dur = max(MIN_FREEZE, clip.duration - slow_dur + 0.6)
    total_dur = slow_dur + freeze_dur

    zoom_filter = _zoom_crop_filter(moment.zoom)
    key_frame = _extract_frame(video, moment.key_time - time_offset, tmp_dir / f"m{idx:02d}_key.png", zoom=moment.zoom)

    badge_p1 = f"教学精讲 · 慢放 {speed:.2f}x"
    if loops == 1 and has_zoom:
        badge_p1 = f"放大特写 {moment.zoom.scale:.1f}x · 慢放 {speed:.2f}x"
    hud_p1 = _render_hud_png(
        tmp_dir / f"m{idx:02d}_slow1_hud.png",
        badge_text=badge_p1,
        badge_bg=(208, 52, 56, 238),
        title_text=f"精讲 {idx}/{total} · {moment.title}",
        sub_text=f"{moment.actor} · {' / '.join(moment.techniques[:3])}",
    )
    badge_p2 = f"放大特写 {moment.zoom.scale:.1f}x · 慢放 {speed:.2f}x" if has_zoom else f"教学精讲 · 再看一遍 {speed:.2f}x"
    hud_p2 = _render_hud_png(
        tmp_dir / f"m{idx:02d}_slow2_hud.png",
        badge_text=badge_p2,
        badge_bg=(184, 42, 118, 238) if has_zoom else (208, 52, 56, 238),
        title_text=f"精讲 {idx}/{total} · {moment.title}",
        sub_text=f"{moment.actor} · {' / '.join(moment.techniques[:3])}",
    )
    badge_frz = f"关键帧定格 · 放大 {moment.zoom.scale:.1f}x" if has_zoom else "关键帧定格"
    hud_freeze = _render_hud_png(
        tmp_dir / f"m{idx:02d}_freeze_hud.png",
        badge_text=badge_frz,
        badge_bg=(218, 152, 24, 242),
        title_text=f"精讲 {idx}/{total} · {moment.title}",
        teaching_point=moment.teaching_point,
    )

    # 输入索引：0=视频, 1=定格图, 2=hud_p1, 3=hud_p2, 4=hud_freeze, 5=配音, 6+=字幕
    sub_inputs, sub_filters, final_v = _build_subtitle_chain("vcat", clip.subtitles, 6, tmp_dir, f"m{idx:02d}")
    base_norm = (
        f"[0:v]setpts=(PTS-STARTPTS)/{speed:.5f},"
        f"scale={W}:{H}:force_original_aspect_ratio=decrease,"
        f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,fps={FPS},setsar=1,format=yuv420p"
    )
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

    filters = [
        *slow_chain,
        f"[1:v]scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,fps={FPS},setsar=1,format=yuv420p,trim=duration={freeze_dur:.3f},setpts=PTS-STARTPTS[vfrz_raw]",
        "[vfrz_raw][4:v]overlay=0:0[vfrz]",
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
        *_video_encoder_args(),
        "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2",
        "-t", f"{total_dur:.3f}",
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
) -> Path:
    dur = clip.duration + 1.0
    raw_bg = _extract_frame(video, max(0.0, round_end - 2.0 - time_offset), tmp_dir / "outro_raw.png")
    card_bg = _render_outro_backdrop(raw_bg, tmp_dir / "outro_card.jpg", analysis.number, analysis.lessons, analysis.edge)
    sub_inputs, sub_filters, final_v = _build_subtitle_chain("v0", clip.subtitles, 2, tmp_dir, "outro")

    filters = [
        f"[0:v]scale={W}:{H},fps={FPS},setsar=1,format=yuv420p,trim=duration={dur:.3f},setpts=PTS-STARTPTS[v0]",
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
) -> list[tuple[float, NarrationClip]]:
    """把落在该段原速画面内的伴随解说按时间排布，严防重叠与截尾溢出。"""
    seg_dur = seg_end - seg_start
    scheduled: list[tuple[float, NarrationClip]] = []
    cursor = 0.0
    for line, clip in sorted(lines, key=lambda x: x[0].start):
        if not (seg_start - 0.5 <= line.start < seg_end - 1.2):
            continue
        rel_t = max(cursor, line.start - seg_start)
        if rel_t + clip.duration > seg_dur - 0.35:
            # 尝试整体往前略微腾空间；若仍会溢出直接报错提醒精简台词，绝不静默切尾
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


def render_round(
    video: Path,
    analysis: RoundAnalysis,
    round_dir: Path,
    *,
    out_video: Path | None = None,
    match_title: str = "",
    time_offset: float = 0.0,
    voice: str | None = None,
    rate: str = DEFAULT_RATE,
    tts_backend: str | None = None,
    min_confidence: str = "medium",
    force_tts: bool = False,
    log: Callable[[str], None] = print,
) -> Path:
    """根据 RoundAnalysis 合成中文配音并渲染整回合教学视频。

    当 analysis.commentary 非空时，采用“完整回合全程伴随解说 + 关键节点拉回精讲（慢放/放大/定格）”模式；
    否则退回“片头 + 精选片段集锦 + 片尾”模式。
    """
    conf_rank = {"low": 0, "medium": 1, "high": 2}
    min_rank = conf_rank.get(min_confidence, 1)
    moments = sorted(
        (m for m in analysis.moments if m.enabled and conf_rank[m.confidence] >= min_rank),
        key=lambda m: m.end,
    )
    if not moments:
        raise RuntimeError("没有启用的片段可供渲染")

    narr_dir = round_dir / "narration"
    parts_dir = round_dir / "parts"
    tmp_dir = round_dir / "render_tmp"
    narr_dir.mkdir(parents=True, exist_ok=True)
    if parts_dir.exists():
        shutil.rmtree(parts_dir)
    parts_dir.mkdir(parents=True, exist_ok=True)
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    full_mode = bool(analysis.commentary)

    # 1) 合成全部配音
    total_tts = len(moments) + 1 + (len(analysis.commentary) if full_mode else 1)
    log(f"① 合成中文配音（backend={tts_backend or 'auto'}，voice={voice or 'auto'}，共 {total_tts} 段）")
    moment_clips = [
        synthesize(m.narration, narr_dir / f"moment_{i:02d}.mp3", voice=voice, rate=rate, backend=tts_backend, force=force_tts)
        for i, m in enumerate(moments, 1)
    ]
    outro_clip = synthesize(analysis.outro_narration, narr_dir / "outro.mp3", voice=voice, rate=rate, backend=tts_backend, force=force_tts)

    parts: list[Path] = []
    if full_mode:
        comm_pairs = [
            (
                line,
                synthesize(line.text, narr_dir / f"live_{i:02d}.mp3", voice=voice, rate=rate, backend=tts_backend, force=force_tts),
            )
            for i, line in enumerate(analysis.commentary, 1)
        ]
        cur_t = analysis.start
        seg_idx = 0
        for i, (m, clip) in enumerate(zip(moments, moment_clips), 1):
            trigger_t = min(analysis.end, m.end + 0.6)
            if trigger_t > cur_t + 0.4:
                seg_idx += 1
                sched = _schedule_commentary(comm_pairs, cur_t, trigger_t)
                log(f"② 渲染完整回合原速段 {seg_idx}（{cur_t:.1f}s – {trigger_t:.1f}s，含 {len(sched)} 条伴随解说）")
                parts.append(
                    _render_live_segment(
                        video, cur_t, trigger_t, time_offset, analysis.number,
                        sched, parts_dir / f"{seg_idx:02d}a_live.mp4", tmp_dir, seg_idx,
                        show_intro_banner=(seg_idx == 1), match_title=match_title,
                    )
                )
            zoom_note = f" + 放大 {m.zoom.scale:.1f}x" if (m.zoom and m.zoom.scale > 1.01) else ""
            log(f"③ 切入教学精讲 {i}/{len(moments)}：{m.title}（慢放{zoom_note} + 定格）")
            parts.append(
                _render_moment_slow_and_freeze(
                    video, analysis.start, analysis.end, time_offset,
                    m, i, len(moments), clip, parts_dir / f"{seg_idx:02d}b_breakdown_{i:02d}.mp4", tmp_dir,
                )
            )
            cur_t = max(cur_t, trigger_t)

        # 若最后一个精讲点距离回合结束还有剩余画面，补完到铃响
        if analysis.end - cur_t > 0.6:
            seg_idx += 1
            sched = _schedule_commentary(comm_pairs, cur_t, analysis.end)
            log(f"② 渲染回合收尾原速段 {seg_idx}（{cur_t:.1f}s – {analysis.end:.1f}s）")
            parts.append(
                _render_live_segment(
                    video, cur_t, analysis.end, time_offset, analysis.number,
                    sched, parts_dir / f"{seg_idx:02d}a_live.mp4", tmp_dir, seg_idx,
                )
            )
    else:
        intro_clip = synthesize(analysis.intro_narration, narr_dir / "intro.mp3", voice=voice, rate=rate, force=force_tts)
        log(f"② 渲染片头（{intro_clip.duration:.1f}s）")
        parts.append(
            _render_intro(
                video, analysis.start, time_offset, analysis.number, match_title,
                intro_clip, parts_dir / "00_intro.mp4", tmp_dir,
            )
        )
        for i, (m, clip) in enumerate(zip(moments, moment_clips), 1):
            log(f"③ 渲染片段 {i}/{len(moments)}：{m.title}（原速 + 慢放 + 定格）")
            parts.append(
                _render_moment_normal(
                    video, analysis.start, analysis.end, time_offset,
                    m, i, len(moments), parts_dir / f"{i:02d}a_normal.mp4", tmp_dir,
                )
            )
            parts.append(
                _render_moment_slow_and_freeze(
                    video, analysis.start, analysis.end, time_offset,
                    m, i, len(moments), clip, parts_dir / f"{i:02d}b_explain.mp4", tmp_dir,
                )
            )

    log(f"④ 渲染片尾总结卡片（{outro_clip.duration:.1f}s）")
    parts.append(
        _render_outro(
            video, analysis.end, time_offset, analysis, outro_clip,
            parts_dir / "99_outro.mp4", tmp_dir,
        )
    )

    # 3) 无损拼接成最终回合成片
    concat_list = tmp_dir / "concat.txt"
    concat_list.write_text(
        "\n".join(f"file '{p.resolve().as_posix()}'" for p in parts) + "\n",
        encoding="utf-8",
    )
    final_video = out_video or (round_dir / f"round_{analysis.number:02d}.mp4")
    final_video.parent.mkdir(parents=True, exist_ok=True)
    log(f"⑤ 拼接成片 → {final_video}")
    run([
        "ffmpeg", "-y", "-v", "error",
        "-f", "concat", "-safe", "0", "-i", str(concat_list),
        "-c", "copy", "-movflags", "+faststart",
        str(final_video),
    ])
    return final_video
