"""测试赛前引入段（pre_round_start）、原声静音（source_audio_mode=mute）与广播级转场（transition_style=stinger）。"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from boxing_explain import render
from boxing_explain.evidence import load_edit_map, map_source_to_output_ms
from boxing_explain.media import audio_energy, duration
from boxing_explain.planner import plan_round_timeline
from boxing_explain.schemas import (
    CommentaryLine,
    Moment,
    MomentBeat,
    NarrationItem,
    NarrationManifest,
    RoundAnalysis,
)
from boxing_explain.tts import NarrationClip, SubtitleSpan
from boxing_explain.verify import check_analysis_alignment


def _make_tone_mp3(path: Path, freq: int, dur: float) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", f"sine=frequency={freq}:sample_rate=44100:duration={dur:.2f}",
            "-af", "volume=0.25,apad=pad_dur=0.25",
            "-b:a", "192k", str(path),
        ],
        check=True,
    )
    return path


def test_pre_round_start_alignment_and_planner():
    analysis = RoundAnalysis(
        number=1,
        pre_round_start=15.0,
        start=45.0,
        end=90.0,
        source_audio_mode="mute",
        transition_style="stinger",
        summary="总结",
        edge="优势",
        intro_narration="开场",
        outro_narration="收尾",
        lessons=["要点一"],
        commentary=[
            CommentaryLine(start=16.0, text="赛前背景介绍内容"),
            CommentaryLine(start=46.0, text="正式开打第一句解说"),
        ],
        moments=[
            Moment(
                category="combination",
                title="组合拆解",
                start=60.0,
                end=64.0,
                key_time=62.5,
                actor="红方",
                techniques=["刺拳"],
                narration="精讲拆解",
                teaching_point="要点",
                confidence="high",
                beats=[
                    MomentBeat(
                        start=60.0,
                        end=63.0,
                        mode="slow",
                        text="前手刺拳起手压迫",
                        actor="红方",
                        hand="left",
                        hand_verified=True,
                        power_level="crisp_snap",
                    )
                ],
            )
        ],
    )
    assert check_analysis_alignment(analysis) == []
    manifest = NarrationManifest(
        round_number=1,
        backend="mock",
        voice="mock",
        items={
            "live_01": NarrationItem(key="live_01", text="赛前背景介绍内容", audio_path="narration/live_01.mp3", duration=3.0),
            "live_02": NarrationItem(key="live_02", text="正式开打第一句解说", audio_path="narration/live_02.mp3", duration=3.0),
            "moment_01_b01": NarrationItem(key="moment_01_b01", text="前手刺拳起手压迫", audio_path="narration/moment_01_b01.mp3", duration=3.0),
        },
    )
    plan = plan_round_timeline(analysis, manifest)
    assert plan.blocking_errors == []
    assert plan.live_segments[0].start == 15.0
    assert [sc.key for sc in plan.live_segments[0].scheduled] == ["live_01", "live_02"]


def test_mute_source_audio_and_stinger_transition_smoke(tmp_path: Path, monkeypatch):
    # 源视频故意叠加高音量 180Hz 底噪，若静音生效，无人声间隙应彻底低于 -55 dB
    src_video = tmp_path / "source.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=25:duration=18",
            "-f", "lavfi", "-i", "sine=frequency=180:sample_rate=44100:duration=18",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k",
            str(src_video),
        ],
        check=True,
    )

    def fake_synthesize(text: str, out_mp3: Path, **_kwargs) -> NarrationClip:
        freq = 480 if "live" in out_mp3.name else 560
        dur_tone = 1.4 if "live" in out_mp3.name else 1.8
        _make_tone_mp3(out_mp3, freq=freq, dur=dur_tone)
        real_dur = duration(out_mp3)
        subs = [SubtitleSpan(start=0.1, end=round(real_dur - 0.1, 2), text=text[:14])]
        out_mp3.with_suffix(".subs.json").write_text(
            json.dumps(
                {
                    "backend": "mock",
                    "text": text,
                    "duration": round(real_dur, 3),
                    "subtitles": [{"start": s.start, "end": s.end, "text": s.text} for s in subs],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        return NarrationClip(audio_path=out_mp3, duration=real_dur, subtitles=subs)

    monkeypatch.setattr(render, "synthesize", fake_synthesize)

    analysis = RoundAnalysis(
        number=1,
        pre_round_start=2.0,
        start=6.0,
        end=16.5,
        source_audio_mode="mute",
        transition_style="stinger",
        summary="测试总结",
        edge="占优",
        intro_narration="测试开场。",
        outro_narration="测试收尾总结。",
        lessons=["要点一", "要点二"],
        commentary=[
            CommentaryLine(start=2.4, text="赛前背景介绍测试"),
            CommentaryLine(start=13.5, text="回到实速尾段解说"),
        ],
        moments=[
            Moment(
                category="combination",
                title="中近距离连击",
                start=9.0,
                end=11.5,
                key_time=10.5,
                actor="红方",
                techniques=["左刺拳", "右直拳"],
                narration="连击拆解。",
                teaching_point="压重心切近距离",
                confidence="high",
                replay_normal_after=True,
                beats=[
                    MomentBeat(
                        start=9.0,
                        end=11.2,
                        mode="slow",
                        text="前手试探后紧接后手压进",
                        actor="红方",
                        hand="both",
                        hand_verified=True,
                        power_level="crisp_snap",
                    )
                ],
            )
        ],
    )
    round_dir = tmp_path / "round_01"
    round_dir.mkdir()
    (round_dir / "analysis.json").write_text(analysis.model_dump_json(indent=2), encoding="utf-8")

    out_video = render.render_round(
        video=src_video,
        analysis=analysis,
        round_dir=round_dir,
        match_title="测试对阵",
        log=lambda _msg: None,
    )
    assert out_video.exists()

    parts_dir = round_dir / "renders" / "landscape" / "parts"
    assert (parts_dir / "01b_trans_in_01.mp4").exists()
    assert (parts_dir / "01d_trans_out_01.mp4").exists()

    # 验证原视频 180Hz 强噪声已被彻底静音：live_01 (0.4-2.1s) 之后的 4.0-6.5s 间隙必须接近纯静音
    e = audio_energy(parts_dir / "01a_live.mp4", hop=0.5)
    assert e[2] > -24.0, f"live_01 应在 ~1.0s 发声，实际 {e[2]:.1f} dB"
    assert e[10] < -55.0 and e[11] < -55.0, f"静音模式下间隙应 < -55 dB，实际 {e[10]:.1f}, {e[11]:.1f} dB"

    # 验证 edit_map.json 正确记录了 transition 分段且不影响源时间映射
    edit_map = load_edit_map(round_dir / "renders" / "landscape" / "edit_map.json")
    trans_segs = [s for s in edit_map.segments if s.kind == "transition"]
    assert len(trans_segs) == 2
    assert map_source_to_output_ms(edit_map, 12100)  # 应命中真实原速/回放段

    # 验证 audit_video.py 无额外技术告警
    audit_script = Path(".agents/skills/boxing-video-review/scripts/audit_video.py")
    proc = subprocess.run([sys.executable, str(audit_script), str(round_dir)], capture_output=True, text=True)
    assert "分段累加时长" not in proc.stdout
    assert "分辨率: 1920x1080" in proc.stdout
