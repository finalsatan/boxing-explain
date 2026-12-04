"""测试 P2 Linter、ASR CER 计算、回合选择器及 P0/P1/P2 离线端到端流水线。"""

import subprocess
from pathlib import Path

from boxing_explain.linter import lint_analysis
from boxing_explain.media import duration
from boxing_explain.pipeline import (
    FightPaths,
    parse_round_selector,
    stage_audit,
    stage_lint,
    stage_plan,
    stage_render,
)
from boxing_explain.schemas import (
    CommentaryLine,
    FreezeAnnotation,
    Moment,
    MomentBeat,
    NarrationItem,
    NarrationManifest,
    RoundAnalysis,
    SubtitleSpanModel,
    ZoomSpec,
)
from boxing_explain.tts import _char_error_rate


def test_linter_catches_polyphone_sigh_exclamation_and_footwork_zoom():
    analysis = RoundAnalysis(
        number=1,
        start=0.0,
        end=60.0,
        summary="测试",
        edge="红方",
        intro_narration="开场",
        outro_narration="片尾总结。",
        lessons=["要点"],
        commentary=[
            CommentaryLine(start=2.0, text="哎，这记霰弹枪刺拳扎进去了！！"),
            CommentaryLine(start=18.0, text="这是一段超过二十六个字完全没有任何逗号句号停顿的超长测试句子容易错断句"),
        ],
        moments=[
            Moment(
                category="footwork",
                title="侧步占角",
                start=30.0,
                end=33.0,
                key_time=31.5,
                actor="红方",
                techniques=["侧步"],
                narration="讲解",
                teaching_point="前脚先动",
                confidence="high",
                zoom=ZoomSpec(scale=1.5, cx=0.5, cy=0.5),
                beats=[
                    MomentBeat(
                        mode="freeze",
                        start=31.5,
                        text="定格看脚位。",
                        annotations=[
                            FreezeAnnotation(kind="circle", x=0.4, y=0.8, r=0.08),
                            FreezeAnnotation(kind="arrow", x=0.4, y=0.8, x2=0.5, y2=0.8),
                            FreezeAnnotation(kind="callout", x=0.5, y=0.5, label="第三个超载"),
                        ],
                    )
                ],
            )
        ],
    )
    issues = lint_analysis(analysis)
    codes = {i.code for i in issues}
    assert "LEADING_SIGH" in codes
    assert "POLYPHONE_RISK" in codes
    assert "EXCESSIVE_EXCLAMATION" in codes
    assert "LONG_UNBROKEN_CLAUSE" in codes
    assert "ZOOM_FOOTWORK_CONFLICT" in codes
    assert "ANNOTATION_OVERLOAD" in codes


def test_char_error_rate_and_round_selector():
    assert _char_error_rate("刺拳后移头离开中线。", "刺拳后移头离开中线") == 0.0
    assert _char_error_rate("刺拳后移头", "刺拳后移") == 0.2
    assert parse_round_selector("all", [1, 2, 3]) == [1, 2, 3]
    assert parse_round_selector("1,3-5", [1, 2, 3, 4, 5]) == [1, 3, 4, 5]


def _make_tone(path: Path, freq: int, dur: float) -> float:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", f"sine=frequency={freq}:sample_rate=44100:duration={dur:.2f}",
            "-af", "volume=0.22,apad=pad_dur=0.25",
            "-b:a", "192k", str(path),
        ],
        check=True,
    )
    return duration(path)


def test_end_to_end_decoupled_pipeline_with_l05_annotations(tmp_path: Path):
    """验证 P0/P1/P2 全链路：manifest 预合成 → plan → render（含 L0.5 定格标注）→ audit。"""
    paths = FightPaths(slug="2026-01-01_a-vs-b", root=tmp_path)
    paths.round_dir_meta(1).mkdir(parents=True, exist_ok=True)
    rc = paths.round_cache(1)
    rc.mkdir(parents=True, exist_ok=True)

    # 1) 生成 16 秒测试源视频
    src_video = rc / "source_1080p.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=25:duration=16",
            "-f", "lavfi", "-i", "anoisesrc=color=pink:amplitude=0.005:sample_rate=44100:duration=16",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", str(src_video),
        ],
        check=True,
    )

    # 2) 写入带 L0.5 定格标注与教学因果字段的 analysis.json
    analysis = RoundAnalysis(
        number=1,
        start=0.0,
        end=15.0,
        summary="红方控距反击",
        edge="红方占优",
        round_theme="刺拳控距与拉反击",
        intro_narration="开场测试。",
        outro_narration="片尾复盘测试。",
        lessons=["刺拳出完立刻回收护架"],
        commentary=[
            CommentaryLine(start=0.5, text="开局红方先用刺拳测距。"),
            CommentaryLine(start=5.0, text="注意蓝方压步准备强攻。"),
        ],
        moments=[
            Moment(
                category="counter",
                title="后仰拉反击",
                start=11.0,
                end=13.5,
                key_time=12.4,
                actor="红方",
                techniques=["后仰", "右直拳"],
                narration="精讲总词。",
                teaching_point="后仰蓄力再迎击",
                confidence="high",
                setup_cause="前两次刺拳诱发蓝方前扑反击",
                practical_drill="打靶练刺拳后微后仰接后手直拳",
                evidence_refs=["6fps:11.0s-13.5s"],
                beats=[
                    MomentBeat(mode="slow", start=11.0, end=12.4, text="慢放看他顺势后仰让过刺拳。"),
                    MomentBeat(
                        mode="freeze",
                        start=12.4,
                        text="定格看后手护架空档与反击路线。",
                        show_teaching_point=True,
                        annotations=[
                            FreezeAnnotation(kind="spotlight", color="gold", x=0.5, y=0.45, r=0.14, label="重心后移"),
                            FreezeAnnotation(kind="arrow", color="red", x=0.42, y=0.48, x2=0.58, y2=0.44, label="迎击路线"),
                        ],
                    ),
                ],
            )
        ],
    )
    paths.round_analysis(1).write_text(analysis.model_dump_json(indent=2), encoding="utf-8")

    # 3) 生成离线 NarrationManifest（模拟独立 TTS Stage 产出，Render Stage 零 TTS 依赖）
    narr_dir = rc / "narration"
    items: dict[str, NarrationItem] = {}
    spec = {
        "live_01": ("开局红方先用刺拳测距。", 1.6, 440),
        "live_02": ("注意蓝方压步准备强攻。", 1.6, 460),
        "moment_01_b01": ("慢放看他顺势后仰让过刺拳。", 2.0, 520),
        "moment_01_b02": ("定格看后手护架空档与反击路线。", 2.0, 540),
        "outro": ("片尾复盘测试。", 1.8, 500),
    }
    for k, (txt, d_in, freq) in spec.items():
        mp3 = narr_dir / f"{k}.mp3"
        real_d = _make_tone(mp3, freq=freq, dur=d_in)
        items[k] = NarrationItem(
            key=k,
            text=txt,
            audio_path=f"narration/{k}.mp3",
            duration=round(real_d, 3),
            cps=4.5,
            tail_db=-45.0,
            subtitles=[SubtitleSpanModel(start=0.1, end=round(real_d - 0.1, 2), text=txt[:12])],
        )
    manifest = NarrationManifest(round_number=1, backend="mock", voice="mock", items=items)
    (narr_dir / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    # 4) 依次执行 lint → plan → render → audit
    lint_issues = stage_lint(paths, 1, check_cuts=False, log=lambda _: None)
    assert not any(i.severity == "error" for i in lint_issues)

    plan = stage_plan(paths, 1, log=lambda _: None)
    assert plan.ok

    out_mp4 = stage_render(paths, 1, log=lambda _: None)
    assert out_mp4.exists()
    assert duration(out_mp4) > 18.0

    report = stage_audit(paths, 1, log=lambda _: None)
    assert report.automated_passed, f"Audit failed: warnings={report.warnings}, lint={report.lint_issues}"
    assert not report.passed
    assert report.width == 1920 and report.height == 1080
    assert (paths.round_render_cache(1) / "audit_report.json").exists()
