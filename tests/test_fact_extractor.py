"""离线单测：运动学/声学事实提取器 + 手性/拳重强门禁。

全部只依赖标准库 + numpy + Pillow + 系统 ffmpeg（无 opencv / scipy），
用 lavfi 之外的 numpy 逐帧合成可控的“静止驻留 + 快速移动块 + 高频脉冲音”测试小视频。
"""

from __future__ import annotations

import subprocess
import wave
from pathlib import Path

import numpy as np

from boxing_explain.fact_extractor import (
    HEAD_BOX,
    POST_MARGIN,
    PRE_MARGIN,
    _aligned_pair,
    _camera_shifts,
    _crop,
    _decode_video,
    _gray_batch,
    _phase_align_shift,
    extract_round_facts,
)
from boxing_explain.linter import lint_analysis
from boxing_explain.media import duration
from boxing_explain.schemas import (
    BeatPhysicalFacts,
    Moment,
    MomentBeat,
    MomentPhysicalFacts,
    RoundAnalysis,
    RoundPhysicalFacts,
)

W, H = 640, 360
FPS = 25
N_FRAMES = 125  # 5.0s
PULSE_T = 2.04  # 触点时间
STATIC_BG = 26


def _make_frames() -> np.ndarray:
    """合成 5s 帧序列：0.6s 起一块亮块向右高速推进，2.4s 后停死（驻留）。

    2.4s 之后的驻留段再叠加“手持镜头”整体平移（背景与目标块一起每帧向右上
    移动 3px），用于验证 `_phase_align_shift` 刚体对齐能扣除镜头摇移，
    驻留检测依然成立。
    """
    frames = np.empty((N_FRAMES, H, W, 3), dtype=np.uint8)
    # 高频条纹纹理背景（模拟围绳/观众细节），使“未扣摇移”时 3px 平移就会产生
    # 巨大帧差，从而真正检验相位相关对齐是否生效
    yy, xx = np.mgrid[0:H, 0:W]
    tex = (
        120
        + 42 * np.sin(2 * np.pi * yy / 8.0) * np.sin(2 * np.pi * xx / 12.0)
        + 26 * np.sin(2 * np.pi * (xx + yy) / 9.0)
    )
    frames[:, :, :] = np.clip(tex, 0, 255).astype(np.uint8)[:, :, None]
    # 静态“对手头部/抱架”色块（供驻留区统计）
    frames[:, 110:210, 380:450] = 70
    frames[:, 120:160, 400:430] = 110
    span = W - 140  # 亮块水平可推进范围
    for k in range(N_FRAMES):
        if k < 15:
            x = 80
        elif k < 60:  # 0.6s~2.4s：匀速高速推进 450px/s（越界即回到起点，帧差依然巨大）
            x = 80 + ((k - 15) * 18) % span
        else:  # 2.4s 之后停死在末端（形成长驻留顶架）
            x = 80 + span - 18
        frames[k, 40:120, x:x + 55] = 235  # 出拳亮块（落在上肢交锋核心区）
        if k >= 60:
            frames[k] = _pan(frames[k], k - 59)
    return frames


def _pan(frame: np.ndarray, steps: int, px_per_step: int = 3) -> np.ndarray:
    """模拟手持镜头：整帧内容每帧向右上平移 px_per_step 像素（无环绕伪影）。"""
    sh = min(steps * px_per_step, H - 80, W - 80)
    out = np.empty_like(frame)
    out[0:H - sh, sh:W] = frame[sh:H, 0:W - sh]  # 内容整体向右上移动
    return out


def _write_video(path: Path, frames: np.ndarray) -> None:
    enc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
            "-framerate", str(FPS), "-i", "-",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18", "-pix_fmt", "yuv420p",
            str(path),
        ],
        stdin=subprocess.PIPE,
    )
    assert enc.stdin is not None
    for fr in frames:
        enc.stdin.write(fr.tobytes())
    enc.stdin.close()
    enc.wait()
    assert enc.returncode == 0


def _write_wav(path: Path, sr: int = 44100) -> None:
    """静音底噪 + 1200Hz 60ms 高频脉冲（模拟皮革击打瞬态）。"""
    t = np.arange(int(sr * N_FRAMES / FPS)) / sr
    pcm = np.zeros_like(t)
    sel = (t >= PULSE_T) & (t < PULSE_T + 0.06)
    pcm[sel] = 0.55 * np.sin(2 * np.pi * 1200 * t[sel])
    data = (pcm * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(data.tobytes())


def _make_source(path: Path, tmp: Path) -> Path:
    vid = tmp / "src_video.mp4"
    aud = tmp / "src_audio.wav"
    _write_video(vid, _make_frames())
    _write_wav(aud)
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-i", str(vid), "-i", str(aud),
            "-c:v", "copy", "-c:a", "aac", "-b:a", "128k", "-shortest", str(path),
        ],
        check=True,
    )
    return path


def _analysis(beats: list[MomentBeat], *, start: float = 0.6, end: float = 3.0) -> RoundAnalysis:
    return RoundAnalysis(
        number=1,
        start=0.0,
        end=5.0,
        summary="合成测试回合",
        edge="红方",
        intro_narration="开场。",
        outro_narration="收尾。",
        lessons=["先点控再打实拳"],
        moments=[
            Moment(
                category="offense",
                title="推进入驻留",
                start=start,
                end=end,
                key_time=end,
                actor="红方",
                techniques=["后手直拳"],
                narration="合成讲解。",
                teaching_point="发力与驻留",
                confidence="high",
                beats=beats,
            )
        ],
    )


def test_extract_round_facts_on_synthetic_clip(tmp_path: Path):
    src = _make_source(tmp_path / "round_source.mp4", tmp_path)
    analysis = _analysis([
        MomentBeat(mode="step", start=0.6, end=PULSE_T, play_speed=0.6, text="推进入触点。"),
        MomentBeat(mode="step", start=2.44, end=3.0, play_speed=0.6, text="贴住抱架停死。"),
    ])

    cache = tmp_path / "cache"
    facts = extract_round_facts(src, analysis, cache, time_offset=0.0)

    # ---- 汇总 JSON 与目检工件都生成 ----
    facts_json = cache / "facts" / "facts.json"
    assert facts_json.exists()
    reloaded = RoundPhysicalFacts.model_validate_json(facts_json.read_text(encoding="utf-8"))
    assert reloaded.round_number == 1
    assert len(reloaded.moments) == 1
    assert len(reloaded.moments[0].beats) == 2
    assert facts == reloaded

    slow = cache / "facts" / "moment_01_slow8x.mp4"
    audio = cache / "facts" / "moment_01_audio_1x.mp3"
    assert slow.exists() and audio.exists()

    # 0.125x 慢放：时长约为原窗口（2.64s）的 8 倍
    win = (3.0 + 0.24) - (0.6 - 0.16)
    pts = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=r_frame_rate,width,height", "-of", "csv=p=0", str(slow)],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    assert "25/1" in pts
    assert pts.startswith("1280,720") or "1280,720" in pts
    assert abs(duration(slow) - win * 8) < 1.2, f"慢放时长 {duration(slow):.2f}s 偏离 {win * 8:.2f}s"
    assert 2.5 < duration(audio) < 3.6

    b1, b2 = facts.moments[0].beats
    assert b1.beat_index == 1 and b2.beat_index == 2

    # ---- 快速推进拍：位移速率高 + 击打瞬态清晰 + 驻留短（真发力）----
    assert b1.peak_motion_speed > 25.0, b1
    assert b1.peak_motion_speed > b2.peak_motion_speed + 15.0, (b1, b2)
    assert b1.impact_transient_db > 6.0, b1
    assert b1.contact_dwell_ms < 200, b1
    assert b1.suggested_power_level in ("heavy_power", "crisp_snap"), b1

    # ---- 贴住抱架停死拍：无击打声 + 长驻留 -> 顶架/虚探 ----
    assert b2.contact_dwell_ms >= 200, b2
    assert b2.impact_transient_db == 0.0, b2
    assert b2.suggested_power_level == "feint_post", b2

    # 其余维度量表都在合理量纲内
    for b in (b1, b2):
        assert 0.0 <= b.motion_blur_drop <= 100.0
        assert 0.0 <= b.torso_turn_score <= 100.0
        assert 0.0 <= b.target_recoil_score <= 100.0

    # ---- 手持镜头摇移鲁棒性：驻留段带 3px/帧摇移，扣移后才测得出贴靠驻留 ----
    h, w = 360, 640
    ys, xs = _crop(h, w, HEAD_BOX)
    win_start = max(0.0, 0.6 - PRE_MARGIN)
    gray = _gray_batch(_decode_video(src, win_start, (3.0 + POST_MARGIN) - win_start, 640, 360))
    shifts = _camera_shifts(gray)
    assert all(shifts[k] == (3, -3) for k in range(62, 68)), shifts[58:70]
    raw_diffs, aligned_resid = [], []
    for k in range(62, 68):
        raw_diffs.append(float(np.abs(gray[k][ys, xs] - gray[k - 1][ys, xs]).mean()))
        dy, dx = _phase_align_shift(gray[k - 1][ys, xs], gray[k][ys, xs], 20)
        pv, cv = _aligned_pair(gray[k - 1][ys, xs], gray[k][ys, xs], dy, dx)
        aligned_resid.append(float(np.abs(cv - pv).mean()))
    assert float(np.mean(raw_diffs)) > 10.0, raw_diffs       # 未扣摇移：帧差巨大
    assert float(np.mean(aligned_resid)) < 1.0, aligned_resid  # 扣刚体平移后≈0


def _static_facts(contact_dwell_ms: int, impact_db: float) -> RoundPhysicalFacts:
    return RoundPhysicalFacts(
        round_number=9,
        moments=[
            MomentPhysicalFacts(
                moment_index=1,
                title="测试精讲",
                start=0.0,
                end=2.0,
                slow8x_video="facts/moment_01_slow8x.mp4",
                audio_1x="facts/moment_01_audio_1x.mp3",
                beats=[
                    BeatPhysicalFacts(
                        beat_index=1,
                        start=0.0,
                        end=0.6,
                        peak_motion_speed=18.0,
                        motion_blur_drop=12.0,
                        contact_dwell_ms=contact_dwell_ms,
                        torso_turn_score=6.0,
                        target_recoil_score=5.0,
                        impact_transient_db=impact_db,
                        suggested_power_level="feint_post",
                    )
                ],
            )
        ],
    )


def _beat_analysis(beats: list[MomentBeat]) -> RoundAnalysis:
    return RoundAnalysis(
        number=9,
        start=0.0,
        end=10.0,
        summary="门禁测试",
        edge="红方",
        intro_narration="开场。",
        outro_narration="收尾。",
        lessons=["要点"],
        moments=[
            Moment(
                category="offense",
                title="门禁测试",
                start=0.0,
                end=2.0,
                key_time=1.5,
                actor="阿瓦雷兹",
                techniques=["左刺拳"],
                narration="讲解。",
                teaching_point="要点",
                confidence="high",
                beats=beats,
            )
        ],
    )


def test_linter_gates_hand_chirality_and_power_level():
    analysis = _beat_analysis([
        # 1) 轻刺点控却写成重拳
        MomentBeat(
            mode="step", start=0.0, end=0.5, play_speed=0.6,
            text="右手重拳猛砸额头抱架。", hand="right", power_level="light_probe",
        ),
        # 2) 伸臂顶架写成实击命中
        MomentBeat(
            mode="step", start=0.5, end=1.0, play_speed=0.6,
            text="右手贴额，第一下就打中抱架。", hand="right", power_level="feint_post",
        ),
        # 3) 标注左手却写右手出拳（左右颠倒）
        MomentBeat(
            mode="step", start=1.0, end=1.5, play_speed=0.6,
            text="后手直拳封住蓝角。", hand="left", power_level="crisp_snap",
        ),
        # 4) 标注右手却写左手出拳（左右颠倒）
        MomentBeat(
            mode="step", start=1.5, end=2.0, play_speed=0.6,
            text="前手刺拳轻点测距。", hand="right", power_level="light_probe",
        ),
        # 5) 分拍缺手性与拳重 -> warning
        MomentBeat(mode="step", start=2.0, end=2.4, play_speed=0.6, text="小撤步调整距离。"),
    ])
    issues = lint_analysis(analysis)
    codes = [i.code for i in issues]
    assert codes.count("POWER_LEVEL_MISMATCH") == 2, codes
    assert codes.count("HAND_CHIRALITY_MISMATCH") == 2, codes
    assert "MISSING_STEP_FACT" in codes
    assert any(i.severity == "error" for i in issues)
    assert all(i.severity == "warning" for i in issues if i.code == "MISSING_STEP_FACT")


def test_linter_fact_dwell_conflict_and_clean_label():
    # 实测驻留 480ms + 击打声突显 1.2dB，却标成 heavy_power -> error
    conflict = _beat_analysis([
        MomentBeat(
            mode="step", start=0.0, end=0.6, play_speed=0.6,
            text="右手重勾拳发力扫肋。", hand="right", power_level="heavy_power",
        ),
    ])
    issues = lint_analysis(conflict, facts=_static_facts(480, 1.2))
    codes = [i.code for i in issues]
    assert "FACT_DWELL_CONFLICT" in codes, codes
    assert all(i.severity == "error" for i in issues if i.code == "FACT_DWELL_CONFLICT")

    # 合规标注：手性/拳重与实测一致且无重拳浮夸词 -> 0 条错误
    clean = _beat_analysis([
        MomentBeat(
            mode="step", start=0.0, end=0.6, play_speed=0.6,
            text="右手贴住额头抱架，伸臂封挡视线。", hand="right", power_level="feint_post",
        ),
        MomentBeat(
            mode="step", start=0.6, end=1.2, play_speed=0.6,
            text="冷脆甩出左手平勾。", hand="left", power_level="crisp_snap",
        ),
    ])
    clean_issues = lint_analysis(clean, facts=_static_facts(240, 2.0))
    assert not [i for i in clean_issues if i.severity == "error"], clean_issues
