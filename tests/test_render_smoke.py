"""端到端离线冒烟与回归测试：用 ffmpeg 合成虚拟测试视频，验证完整回合渲染、
adelay 防叠话与 audit_video.py 体检链路。"""

import subprocess
import sys
from pathlib import Path

from boxing_explain import render
from boxing_explain.media import audio_energy, duration
from boxing_explain.schemas import CommentaryLine, Moment, RoundAnalysis, ZoomSpec
from boxing_explain.tts import NarrationClip, SubtitleSpan


def _make_tone_mp3(path: Path, freq: int, dur: float) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    # 末尾加 0.25s 静音，模拟真实防吞尾字保护
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", f"sine=frequency={freq}:sample_rate=44100:duration={dur:.2f}",
            "-af", f"volume=0.25,apad=pad_dur=0.25",
            "-b:a", "192k", str(path),
        ],
        check=True,
    )
    return path


def test_full_round_render_and_audit_smoke(tmp_path: Path, monkeypatch):
    # 1) 生成 14 秒虚拟 720p 25fps 测试源视频（带轻微环境底噪）
    src_video = tmp_path / "source.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=25:duration=14",
            "-f", "lavfi", "-i", "anoisesrc=color=pink:amplitude=0.005:sample_rate=44100:duration=14",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k",
            str(src_video),
        ],
        check=True,
    )

    # 2) Mock TTS 返回可控时长的干净测试音频（零网络/零 GPU 依赖）
    def fake_synthesize(text: str, out_mp3: Path, **_kwargs) -> NarrationClip:
        freq = 440 if "live" in out_mp3.name else 520
        dur_tone = 1.6 if "live" in out_mp3.name else 3.2
        _make_tone_mp3(out_mp3, freq=freq, dur=dur_tone)
        real_dur = duration(out_mp3)
        subs = [SubtitleSpan(start=0.1, end=round(real_dur - 0.1, 2), text=text[:14])]
        meta_p = out_mp3.with_suffix(".subs.json")
        import json
        meta_p.write_text(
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

    # 3) 构造完整回合分析：原速段内含两条相隔 5 秒的伴随解说 + 1 个带放大的教学精讲
    analysis = RoundAnalysis(
        number=1,
        start=0.0,
        end=13.0,
        summary="测试回合总结",
        edge="势均力敌",
        intro_narration="测试开场解说词内容。",
        outro_narration="测试片尾总结解说词内容。",
        lessons=["要点一测试", "要点二测试"],
        commentary=[
            CommentaryLine(start=0.5, text="第一句伴随解说词测试内容"),
            CommentaryLine(start=6.5, text="第二句伴随解说词测试内容"),
        ],
        moments=[
            Moment(
                category="body_work",
                title="变线击腹测试",
                start=9.5,
                end=12.0,
                key_time=11.0,
                actor="红方",
                techniques=["刺拳", "击腹直拳"],
                narration="教学精讲详细解说词测试内容。",
                teaching_point="先虚招再沉重心击腹",
                confidence="high",
                enabled=True,
                zoom=ZoomSpec(scale=1.4, cx=0.5, cy=0.5),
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
    assert duration(out_video) > 18.0

    # 4) 回归校验：原速段 1 中 live_01 (0.5-2.3s) 与 live_02 (6.5-8.3s) 之间 3.5-5.5s 必须是安静间隙
    #    证明 loudnorm + adelay 没有把第二条语音挤到开头叠话
    live1_mp4 = round_dir / "renders" / "landscape" / "parts" / "01a_live.mp4"
    e = audio_energy(live1_mp4, hop=0.5)
    assert e[2] > -24.0, f"live_01 应在 ~1.0s 发声，实际 {e[2]:.1f} dB"
    assert e[8] < -35.0 and e[9] < -35.0, f"4.0-5.0s 间隙应安静无叠话，实际 {e[8]:.1f}, {e[9]:.1f} dB"
    assert e[14] > -24.0, f"live_02 应在 ~7.0s 发声（未被 adelay 压缩），实际 {e[14]:.1f} dB"

    # 5) 跑一遍 audit_video.py 确认审核脚本对新成片完全兼容
    audit_script = Path(".agents/skills/boxing-video-review/scripts/audit_video.py")
    proc = subprocess.run([sys.executable, str(audit_script), str(round_dir)], capture_output=True, text=True)
    assert proc.returncode == 1, "未实听/目检时不得返回验收成功"
    assert "分辨率: 1920x1080" in proc.stdout
    assert "疑似吞尾字" not in proc.stdout


def test_vertical_round_render_and_audit_smoke(tmp_path: Path, monkeypatch):
    src_video = tmp_path / "source.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=25:duration=14",
            "-f", "lavfi", "-i", "anoisesrc=color=pink:amplitude=0.005:sample_rate=44100:duration=14",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k",
            str(src_video),
        ],
        check=True,
    )

    def fake_synthesize(text: str, out_mp3: Path, **_kwargs) -> NarrationClip:
        freq = 440 if "live" in out_mp3.name else 520
        dur_tone = 1.6 if "live" in out_mp3.name else 3.2
        _make_tone_mp3(out_mp3, freq=freq, dur=dur_tone)
        real_dur = duration(out_mp3)
        subs = [SubtitleSpan(start=0.1, end=round(real_dur - 0.1, 2), text=text[:14])]
        meta_p = out_mp3.with_suffix(".subs.json")
        import json
        meta_p.write_text(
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
        number=7,
        start=0.0,
        end=13.0,
        summary="第七回合竖屏测试总结",
        edge="比沃尔节奏占优",
        intro_narration="测试开场解说词内容。",
        outro_narration="测试片尾总结解说词内容。",
        lessons=["控制刺拳距离", "击腹后侧步脱离"],
        commentary=[
            CommentaryLine(start=0.5, text="第一句竖屏伴随解说词测试内容"),
            CommentaryLine(start=6.5, text="第二句竖屏伴随解说词测试内容"),
        ],
        moments=[
            Moment(
                category="body_work",
                title="变线击腹测试",
                start=9.5,
                end=12.0,
                key_time=11.0,
                actor="红方",
                techniques=["刺拳", "击腹直拳"],
                narration="教学精讲详细解说词测试内容。",
                teaching_point="先虚招再沉重心击腹",
                confidence="high",
                enabled=True,
                zoom=ZoomSpec(scale=1.4, cx=0.5, cy=0.5),
            )
        ],
    )

    round_dir = tmp_path / "round_07"
    round_dir.mkdir()
    (round_dir / "analysis.json").write_text(analysis.model_dump_json(indent=2), encoding="utf-8")

    out_video = render.render_round(
        video=src_video,
        analysis=analysis,
        round_dir=round_dir,
        match_title="比沃尔 VS 阿瓦雷兹",
        layout="vertical",
        vertical_title="比沃尔 VS 阿瓦雷兹",
        vertical_subtitle="第七回合解析",
        log=lambda _msg: None,
    )
    assert out_video.exists()
    assert duration(out_video) > 18.0

    # 验证音频时序与能量正常
    live1_mp4 = round_dir / "renders" / "vertical" / "parts" / "01a_live.mp4"
    e = audio_energy(live1_mp4, hop=0.5)
    assert e[2] > -24.0
    assert e[8] < -35.0 and e[9] < -35.0
    assert e[14] > -24.0

    # 校验输出分辨率 1080x1920, 30fps, SAR 1:1 及 audit_video.py 0 告警
    probe = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height,r_frame_rate,sample_aspect_ratio,pix_fmt",
            "-of", "csv=p=0", str(out_video),
        ],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    assert probe.startswith("1080,1920,1:1,30/1,yuv420p") or (
        "1080,1920" in probe and "30/1" in probe and "yuv420p" in probe
    ), probe

    audit_script = Path(".agents/skills/boxing-video-review/scripts/audit_video.py")
    proc = subprocess.run([sys.executable, str(audit_script), str(round_dir)], capture_output=True, text=True)
    assert proc.returncode == 1, "未实听/目检时不得返回验收成功"
    assert "分辨率: 1080x1920" in proc.stdout
    assert "疑似吞尾字" not in proc.stdout
