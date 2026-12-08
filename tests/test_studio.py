"""Boxing Studio 行为测试：状态引擎（句子索引/位置映射/过期判定）与 HTTP API。"""

from __future__ import annotations

import http.client
import io
import json
import time
from pathlib import Path
from types import SimpleNamespace

from boxing_explain.artifacts import model_fingerprint
from boxing_explain.evidence import sha256_file
from boxing_explain.pipeline import FightPaths
from boxing_explain.schemas import (
    AuditReport,
    BeatPhysicalFacts,
    CommentaryLine,
    HudOverlayEvent,
    Moment,
    MomentBeat,
    MomentPhysicalFacts,
    NarrationItem,
    NarrationManifest,
    RoundAnalysis,
    RoundPhysicalFacts,
)
from boxing_explain.studio.server import StudioContext, StudioRequestHandler
from boxing_explain.studio.status import (
    build_round_detail,
    evaluate_stages,
    line_index,
    lint_location_to_key,
    list_fights_summary,
    load_round_ctx,
)
from boxing_explain.tts import collect_round_narration_tasks


def _make_analysis(*, disabled_first: bool = False, text_override: str | None = None) -> RoundAnalysis:
    moments: list[Moment] = []
    if disabled_first:
        moments.append(
            Moment(
                category="offense",
                title="已禁用片段",
                start=105.0,
                end=108.0,
                key_time=106.5,
                actor="Canelo",
                techniques=["刺拳"],
                narration="不会进入配音",
                teaching_point="忽略",
                confidence="high",
                enabled=False,
            )
        )
    moments.append(
        Moment(
            category="counter",
            title="刺拳迎击",
            start=120.0,
            end=123.0,
            key_time=122.0,
            actor="Bivol",
            techniques=["刺拳"],
            narration="回看这一记刺拳。",
            teaching_point="前手先控距",
            confidence="high",
            enabled=True,
            beats=[
                MomentBeat(
                    mode="slow",
                    start=120.2,
                    end=121.4,
                    text="前手轻刺试探距离。",
                    actor="Bivol",
                    hand="left",
                    power_level="light_probe",
                ),
                MomentBeat(
                    mode="step",
                    start=121.4,
                    end=122.2,
                    text="顺势撤步拉开。",
                    actor="Bivol",
                    hand="none",
                    power_level="defense_move",
                ),
            ],
        )
    )
    return RoundAnalysis(
        number=1,
        start=100.0,
        end=200.0,
        summary="测试回合",
        edge="比沃尔占优",
        intro_narration="第一回合开场。",
        outro_narration="这一回合节奏很清晰。",
        lessons=["控制距离"],
        moments=moments,
        commentary=[
            CommentaryLine(start=102.0, text=text_override or "开局双方先试探距离。"),
            CommentaryLine(start=140.0, text="中段继续拼刺拳。"),
        ],
    )


def _seed_round_fixture(tmp_path: Path, analysis: RoundAnalysis) -> FightPaths:
    slug = "2022-05-07_test-fight"
    paths = FightPaths(slug=slug, root=tmp_path)
    ap = paths.round_analysis(analysis.number)
    ap.parent.mkdir(parents=True, exist_ok=True)
    ap.write_text(analysis.model_dump_json(indent=2), encoding="utf-8")

    rc = paths.round_cache(analysis.number)
    narr_dir = rc / "narration"
    narr_dir.mkdir(parents=True, exist_ok=True)

    items: dict[str, NarrationItem] = {}
    for key, text, mp3 in collect_round_narration_tasks(analysis, rc):
        mp3.write_bytes(b"ID3fake-mp3-" + key.encode("utf-8"))
        items[key] = NarrationItem(
            key=key,
            text=text,
            audio_path=f"narration/{mp3.name}",
            duration=2.0,
            cps=4.5,
            tail_db=-45.0,
        )
    manifest = NarrationManifest(
        round_number=analysis.number,
        backend="qwen3",
        voice="uncle_fu",
        items=items,
    )
    (narr_dir / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    # 伪造已渲染成片 + render_manifest + audit_report
    out_mp4 = paths.round_output(analysis.number, "landscape")
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    out_mp4.write_bytes(b"0123456789abcdef" * 16)
    vid_hash = sha256_file(out_mp4)
    ana_hash = model_fingerprint(analysis)

    wc = paths.round_render_cache(analysis.number, "landscape")
    wc.mkdir(parents=True, exist_ok=True)
    (wc / "render_manifest.json").write_text(
        json.dumps(
            {
                "layout": "landscape",
                "video_path": str(out_mp4),
                "video_sha256": vid_hash,
                "analysis_sha256": ana_hash,
                "parts": {},
            }
        ),
        encoding="utf-8",
    )
    report = AuditReport(
        round_number=analysis.number,
        video_path=str(out_mp4),
        width=1920,
        height=1080,
        duration=100.0,
        size_mb=1.0,
        video_sha256=vid_hash,
        analysis_sha256=ana_hash,
    )
    (wc / "audit_report.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return paths


def test_line_index_matches_collect_round_narration_tasks():
    analysis = _make_analysis(disabled_first=True)
    # 再加一个更早结束的 enabled moment，验证排序一致
    earlier = Moment(
        category="footwork",
        title="早段步法",
        start=110.0,
        end=112.0,
        key_time=111.5,
        actor="Bivol",
        techniques=["侧移"],
        narration="这一步侧移很关键。",
        teaching_point="先动脚再出拳",
        confidence="high",
        enabled=True,
    )
    analysis.moments.append(earlier)

    refs = line_index(analysis)
    tasks = collect_round_narration_tasks(analysis, Path("."))
    assert [r.key for r in refs] == [k for k, _, _ in tasks]
    assert [r.text for r in refs] == [t for _, t, _ in tasks]
    # earlier 排在 moment_01，刺拳迎击排在 moment_02
    assert "moment_01" in [r.key for r in refs]
    assert "moment_02_b01" in [r.key for r in refs]


def test_lint_issues_attach_to_right_key_with_disabled_moment(tmp_path: Path):
    analysis = _make_analysis(disabled_first=True)
    # 在 enabled moment（raw index 2, narration index 1）的 beat 1 制造手性冲突 error
    analysis.moments[1].beats[0].hand = "left"
    analysis.moments[1].beats[0].text = "右手重直拳打出去。"
    # 在 commentary[2] 制造多音字 warning
    analysis.commentary[1].text = "这一下虚晃很漂亮。"
    # 在 outro 制造叹气词 warning
    analysis.outro_narration = "哎，这一回合真精彩。"

    assert lint_location_to_key("commentary[2]@140.0s", analysis) == "live_02"
    assert lint_location_to_key("moment[2](刺拳迎击).beat[1]", analysis) == "moment_01_b01"
    assert lint_location_to_key("moment[2](刺拳迎击)", analysis) == "moment_01"
    assert lint_location_to_key("outro", analysis) == "outro"
    assert lint_location_to_key("round_01", analysis) is None

    paths = _seed_round_fixture(tmp_path, analysis)
    detail = build_round_detail(paths, 1)
    by_key = {lv["key"]: lv for lv in detail["lines"]}

    assert any(i["code"] == "HAND_CHIRALITY_MISMATCH" for i in by_key["moment_01_b01"]["issues"])
    assert any(i["code"] == "POLYPHONE_RISK" for i in by_key["live_02"]["issues"])
    assert any(i["code"] == "LEADING_SIGH" for i in by_key["outro"]["issues"])


def test_tts_staleness_and_downstream_render_audit_stale_on_edit(tmp_path: Path):
    analysis = _make_analysis()
    paths = _seed_round_fixture(tmp_path, analysis)

    # 基线：tts / render / audit 全部 ok
    stages_before = {s.stage: s for s in evaluate_stages(load_round_ctx(paths, 1))}
    assert stages_before["tts"].status == "ok"
    assert stages_before["render"].status == "ok"
    assert stages_before["audit"].status == "ok"

    # 只修改 live_01 文本并写盘
    edited = analysis.model_copy(deep=True)
    edited.commentary[0].text = "开局双方试探，阿瓦先往前压了一步。"
    paths.round_analysis(1).write_text(edited.model_dump_json(indent=2), encoding="utf-8")

    ctx_after = load_round_ctx(paths, 1)
    stages_after = {s.stage: s for s in evaluate_stages(ctx_after)}

    assert ctx_after.tts_stale_keys == ["live_01"]
    assert stages_after["tts"].status == "stale"
    assert "live_01" in stages_after["tts"].summary
    assert [i.key for i in stages_after["tts"].issues] == ["live_01"]
    assert stages_after["plan"].status == "waiting"
    assert stages_after["render"].status == "stale"
    assert stages_after["audit"].status == "stale"


class _MemorySocket:
    def __init__(self, raw_request: bytes) -> None:
        self._in = io.BytesIO(raw_request)
        self.out = io.BytesIO()

    def makefile(self, mode: str, *_args, **_kwargs):
        return self._in if "r" in mode else self.out

    def sendall(self, data: bytes) -> None:
        self.out.write(data)


def _dispatch_http(
    ctx: StudioContext,
    path: str,
    *,
    method: str = "GET",
    body: dict | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    """在内存流上驱动真实的 StudioRequestHandler（离线、无需绑定端口，可在沙箱内运行）。"""
    payload = json.dumps(body).encode("utf-8") if body is not None else b""
    hdrs = {"Host": "127.0.0.1", "Connection": "close"}
    if body is not None:
        hdrs["Content-Type"] = "application/json"
        hdrs["Content-Length"] = str(len(payload))
    if headers:
        hdrs.update(headers)
    head = f"{method} {path} HTTP/1.1\r\n" + "".join(f"{k}: {v}\r\n" for k, v in hdrs.items()) + "\r\n"
    sock = _MemorySocket(head.encode("utf-8") + payload)
    fake_server = SimpleNamespace(studio_ctx=ctx)
    StudioRequestHandler(sock, ("127.0.0.1", 0), fake_server)  # type: ignore[arg-type]

    resp_bytes = sock.out.getvalue()

    class _RespSock:
        def makefile(self, *_args, **_kwargs):
            return io.BytesIO(resp_bytes)

    resp = http.client.HTTPResponse(_RespSock())  # type: ignore[arg-type]
    resp.begin()
    return resp.status, dict(resp.getheaders()), resp.read()


def test_server_range_request_and_media_whitelist(tmp_path: Path):
    analysis = _make_analysis()
    paths = _seed_round_fixture(tmp_path, analysis)
    out_mp4 = paths.round_output(1, "landscape")
    raw_bytes = out_mp4.read_bytes()

    # 根目录外的敏感文件不应被 /media 访问
    (tmp_path / "secret.txt").write_text("top-secret", encoding="utf-8")

    ctx = StudioContext(tmp_path)
    rel_mp4 = out_mp4.relative_to(tmp_path).as_posix()
    status, hdrs, data = _dispatch_http(ctx, f"/media/{rel_mp4}", headers={"Range": "bytes=10-29"})
    assert status == 206
    assert data == raw_bytes[10:30]
    assert hdrs.get("Content-Range") == f"bytes 10-29/{len(raw_bytes)}"
    assert hdrs.get("Accept-Ranges") == "bytes"

    # 越权路径必须被拒绝
    st_traversal, _, _ = _dispatch_http(ctx, "/media/output/../../secret.txt")
    assert st_traversal == 404
    st_root, _, _ = _dispatch_http(ctx, "/media/secret.txt")
    assert st_root == 404


def test_server_put_validation_and_conflict_and_atomic_save(tmp_path: Path):
    analysis = _make_analysis()
    paths = _seed_round_fixture(tmp_path, analysis)
    ap = paths.round_analysis(1)
    original_disk = ap.read_text(encoding="utf-8")
    original_sha = model_fingerprint(analysis)

    ctx = StudioContext(tmp_path)

    # 1) 非法 analysis 返回 422，且不修改磁盘文件
    st_bad, _, _ = _dispatch_http(
        ctx,
        f"/api/fights/{paths.slug}/rounds/1/analysis",
        method="PUT",
        body={"analysis": {"number": "not-an-int"}, "expected_sha256": original_sha},
    )
    assert st_bad == 422
    assert ap.read_text(encoding="utf-8") == original_disk

    # 2) 指纹过期返回 409，且不修改磁盘文件
    edited = analysis.model_copy(deep=True)
    edited.commentary[0].text = "尝试覆盖写入。"
    st_conflict, _, body_conflict = _dispatch_http(
        ctx,
        f"/api/fights/{paths.slug}/rounds/1/analysis",
        method="PUT",
        body={"analysis": edited.model_dump(mode="json"), "expected_sha256": "deadbeef"},
    )
    assert st_conflict == 409
    assert json.loads(body_conflict)["current_sha256"] == original_sha
    assert ap.read_text(encoding="utf-8") == original_disk

    # 3) 正确指纹保存成功，返回重算后的 detail（tts 变 stale）
    st_ok, _, body_ok = _dispatch_http(
        ctx,
        f"/api/fights/{paths.slug}/rounds/1/analysis",
        method="PUT",
        body={"analysis": edited.model_dump(mode="json"), "expected_sha256": original_sha},
    )
    assert st_ok == 200
    detail = json.loads(body_ok)
    stages = {s["stage"]: s for s in detail["stages"]}
    assert stages["tts"]["status"] == "stale"
    assert "live_01" in stages["tts"]["summary"]
    assert detail["analysis_sha256"] == model_fingerprint(edited)

    # 4) preview 不写盘
    preview_draft = edited.model_copy(deep=True)
    preview_draft.commentary[1].text = "哎，这一下虚晃！"
    st_prev, _, body_prev = _dispatch_http(
        ctx,
        f"/api/fights/{paths.slug}/rounds/1/preview",
        method="POST",
        body={"analysis": preview_draft.model_dump(mode="json")},
    )
    assert st_prev == 200
    prev_data = json.loads(body_prev)
    prev_stages = {s["stage"]: s for s in prev_data["stages"]}
    assert prev_stages["lint"]["status"] == "warn"
    # 磁盘仍为 edited，未被 preview 改写
    assert RoundAnalysis.model_validate_json(ap.read_text(encoding="utf-8")).commentary[1].text == edited.commentary[1].text

    # 5) GET /api/fights 与 /api/fights/{slug}/rounds/1
    st_list, _, body_list = _dispatch_http(ctx, "/api/fights")
    assert st_list == 200
    fights = json.loads(body_list)["fights"]
    assert len(fights) == 1
    assert fights[0]["slug"] == paths.slug
    assert fights[0]["rounds"][0]["round"] == 1


def _seed_facts_fixture(paths: FightPaths, analysis: RoundAnalysis) -> RoundPhysicalFacts:
    rc = paths.round_cache(analysis.number)
    facts_dir = rc / "facts"
    facts_dir.mkdir(parents=True, exist_ok=True)
    slow_file = facts_dir / "moment_01_slow8x.mp4"
    aud_file = facts_dir / "moment_01_audio_1x.mp3"
    slow_file.write_bytes(b"fake-slow8x-mp4")
    aud_file.write_bytes(b"fake-audio-1x-mp3")

    enabled = [m for m in analysis.moments if m.enabled]
    m0 = enabled[0]
    facts = RoundPhysicalFacts(
        round_number=analysis.number,
        moments=[
            MomentPhysicalFacts(
                moment_index=1,
                title=m0.title,
                start=m0.start,
                end=m0.end,
                slow8x_video="facts/moment_01_slow8x.mp4",
                audio_1x="facts/moment_01_audio_1x.mp3",
                beats=[
                    BeatPhysicalFacts(
                        beat_index=1,
                        start=m0.beats[0].start,
                        end=m0.beats[0].end or m0.beats[0].start,
                        peak_motion_speed=42.0,
                        motion_blur_drop=5.0,
                        contact_dwell_ms=240,
                        torso_turn_score=12.0,
                        target_recoil_score=4.0,
                        impact_transient_db=2.1,
                        suggested_power_level="feint_post",
                        dominant_hand="right",
                        hand_displacement_ratio=2.3,
                    ),
                    BeatPhysicalFacts(
                        beat_index=2,
                        start=m0.beats[1].start,
                        end=m0.beats[1].end or m0.beats[1].start,
                        peak_motion_speed=30.0,
                        motion_blur_drop=1.0,
                        contact_dwell_ms=40,
                        torso_turn_score=8.0,
                        target_recoil_score=3.0,
                        impact_transient_db=1.0,
                        suggested_power_level="defense_move",
                        dominant_hand="unknown",
                        hand_displacement_ratio=1.05,
                    ),
                ],
            )
        ],
        hud_overlays=[HudOverlayEvent(region="bottom_right", start=130.0, end=136.0, confidence=0.88)],
    )
    (facts_dir / "facts.json").write_text(facts.model_dump_json(indent=2), encoding="utf-8")
    return facts


def test_dossier_endpoint_merges_appearance_references_and_handles_missing(tmp_path: Path):
    analysis = _make_analysis()
    paths = _seed_round_fixture(tmp_path, analysis)

    paths.fight_meta.write_text(
        json.dumps(
            {
                "slug": paths.slug,
                "title": "测试大战",
                "date": "2022-05-07",
                "weight_class": "175 lbs",
                "youtube_id": "abc123",
                "youtube_url": "https://youtu.be/abc123",
                "uploader": "DAZN",
                "tts_voice": "qwen3:uncle_fu",
                "extra_ignored": "nope",
            }
        ),
        encoding="utf-8",
    )
    paths.context_json.write_text(
        json.dumps(
            {
                "match": {"venue": "Las Vegas", "scheduled_rounds": 12},
                "fighters": [
                    {"name": "阿瓦雷兹 (Canelo Alvarez)", "height_cm": 173},
                    {"name": "比沃尔 (Dmitry Bivol)", "height_cm": 183},
                ],
                "tactical_storylines": ["臂展与刺拳控距"],
                "chat_hooks": ["赛前冷门赔率"],
                "sources": ["https://example.com/wiki"],
            }
        ),
        encoding="utf-8",
    )
    paths.segmentation_json.write_text(
        json.dumps(
            {
                "fighters": [
                    {"name": "Canelo", "appearance": "粉红短裤白拳套", "stance": "orthodox"},
                    {"name": "Dmitry Bivol", "appearance": "黑短裤酒红拳套", "stance": "orthodox"},
                ],
                "rounds": [{"number": 1, "start": 100.0, "end": 200.0}],
            }
        ),
        encoding="utf-8",
    )
    ref_dir = paths.fight_dir / "references"
    ref_dir.mkdir(parents=True, exist_ok=True)
    ref_md = ref_dir / "notes_long_guard.md"
    ref_md.write_text("# 长臂框架笔记\n\n细节拆解。", encoding="utf-8")

    ctx = StudioContext(tmp_path)
    st, _, body = _dispatch_http(ctx, f"/api/fights/{paths.slug}/dossier")
    assert st == 200
    data = json.loads(body)
    assert data["slug"] == paths.slug
    assert data["title"] == "测试大战"
    assert data["meta"]["youtube_id"] == "abc123"
    assert "extra_ignored" not in data["meta"]
    assert data["fighters"][0]["appearance"] == "粉红短裤白拳套"
    assert data["fighters"][1]["appearance"] == "黑短裤酒红拳套"
    assert data["tactical_storylines"] == ["臂展与刺拳控距"]
    assert data["chat_hooks"] == ["赛前冷门赔率"]
    assert len(data["references"]) == 1
    assert data["references"][0]["name"] == "notes_long_guard.md"
    assert data["errors"] == []

    # references/*.md 可通过 /media/ 正常拉取
    st_md, hdrs_md, md_bytes = _dispatch_http(ctx, data["references"][0]["url"])
    assert st_md == 200
    assert "text/markdown" in hdrs_md.get("Content-Type", "")
    assert "长臂框架笔记" in md_bytes.decode("utf-8")

    # 损坏的 context.json 不返回 500，记录错误并回退到 segmentation.json 选手列表
    paths.context_json.write_text("{not-valid-json", encoding="utf-8")
    st_bad, _, body_bad = _dispatch_http(ctx, f"/api/fights/{paths.slug}/dossier")
    assert st_bad == 200
    data_bad = json.loads(body_bad)
    assert len(data_bad["errors"]) == 1
    assert len(data_bad["fighters"]) == 2
    assert data_bad["fighters"][0]["appearance"] == "粉红短裤白拳套"

    # 不存在的比赛返回 404
    st_404, _, _ = _dispatch_http(ctx, "/api/fights/nonexistent-fight/dossier")
    assert st_404 == 404


def test_commentary_endpoint_aligned_shifted_and_missing_vtt(tmp_path: Path):
    analysis = _make_analysis()  # round 1: 100.0 - 200.0
    paths = _seed_round_fixture(tmp_path, analysis)
    ctx = StudioContext(tmp_path)

    # 1) 无 VTT 文件 -> missing_vtt
    notes_p = paths.round_commentary_notes(1)
    notes_p.write_text(
        json.dumps(
            {
                "round": 1,
                "commentators": ["Todd Grisham", "Daniel Jacobs"],
                "notes": [{"t": 120.0, "type": "stats", "speaker": "Todd", "raw_gist": "jab count"}],
            }
        ),
        encoding="utf-8",
    )
    st_miss, _, body_miss = _dispatch_http(ctx, f"/api/fights/{paths.slug}/rounds/1/commentary")
    assert st_miss == 200
    miss_data = json.loads(body_miss)
    assert miss_data["alignment_status"] == "missing_vtt"
    assert miss_data["vtt_cues"] == []
    assert miss_data["notes"][0]["can_seek_source"] is False

    # 2) 对齐 VTT（含滚动重复行）-> aligned
    vtt_text = "\n".join(
        [
            "WEBVTT",
            "",
            "00:01:55.000 --> 00:01:58.000",
            "Bivol establishing the jab early",
            "",
            "00:01:58.000 --> 00:02:01.000",
            "Bivol establishing the jab early",
            "and controlling the distance",
            "",
            "00:02:01.000 --> 00:02:02.000",
            "and controlling the distance",
            "",
            "00:08:20.000 --> 00:08:24.000",
            "Live betting odds have flipped to Bivol",
            "",
        ]
    )
    (paths.fight_dir / "subs.en.vtt").write_text(vtt_text, encoding="utf-8")

    st_al, _, body_al = _dispatch_http(ctx, f"/api/fights/{paths.slug}/rounds/1/commentary")
    assert st_al == 200
    al_data = json.loads(body_al)
    assert al_data["alignment_status"] == "aligned"
    assert al_data["subtitle_offset_s"] == 0.0
    assert al_data["notes"][0]["can_seek_source"] is True
    texts_al = [c["text"] for c in al_data["vtt_cues"]]
    assert texts_al == ["Bivol establishing the jab early", "and controlling the distance"]

    # 3) 偏移时间轴（笔记在 505s，远超回合 100..200s）-> shifted，切取笔记窗口字幕且不可跳原画
    notes_p.write_text(
        json.dumps(
            {
                "round": 1,
                "commentators": ["Todd Grisham"],
                "notes": [{"t": 505.0, "type": "stats", "speaker": "Todd", "raw_gist": "odds flipped"}],
            }
        ),
        encoding="utf-8",
    )
    st_sh, _, body_sh = _dispatch_http(ctx, f"/api/fights/{paths.slug}/rounds/1/commentary")
    assert st_sh == 200
    sh_data = json.loads(body_sh)
    assert sh_data["alignment_status"] == "shifted"
    assert sh_data["subtitle_offset_s"] == 405.0
    assert sh_data["notes"][0]["can_seek_source"] is False
    assert [c["text"] for c in sh_data["vtt_cues"]] == ["Live betting odds have flipped to Bivol"]


def test_inspection_endpoint_and_enriched_line_view_and_preview(tmp_path: Path):
    analysis = _make_analysis()
    # 制造 dwell_conflict + hand_conflict：beat 1 标为 left + heavy_power，而 facts 实测 right + dwell=240ms + impact=2.1dB
    analysis.moments[0].beats[0].hand = "left"
    analysis.moments[0].beats[0].power_level = "heavy_power"
    analysis.moments[0].beats[0].hand_verified = True
    analysis.moments[0].beats[0].torso_view = "chest_visible"
    analysis.moments[0].beats[0].stationary_guard_hand = "right"
    analysis.round_theme = "前手控距与撤步反击"

    paths = _seed_round_fixture(tmp_path, analysis)
    _seed_facts_fixture(paths, analysis)

    rc = paths.round_cache(1)
    # 写入 agentic_trace.json、manifest.json、frames 子目录（含 rulers 和自定义目录）
    (rc / "agentic_trace.json").write_text(
        json.dumps({"mode": "agentic", "final_moments": 1, "reobserve_total": 1}),
        encoding="utf-8",
    )
    man_dir = rc / "manifests" / "m_abc"
    man_dir.mkdir(parents=True, exist_ok=True)
    (man_dir / "manifest.json").write_text(
        json.dumps(
            {
                "manifest_id": "m_abc",
                "requested_fps": 12.0,
                "effective_count": 18,
                "start_ms": 120000,
                "end_ms": 123000,
                "crop_bbox": None,
            }
        ),
        encoding="utf-8",
    )
    (rc / "frames" / "coarse").mkdir(parents=True, exist_ok=True)
    (rc / "frames" / "coarse" / "grid_01.jpg").write_bytes(b"jpg-coarse")
    (rc / "frames" / "rulers").mkdir(parents=True, exist_ok=True)
    (rc / "frames" / "rulers" / "ruler_01.png").write_bytes(b"png-ruler")
    (rc / "frames" / "empty_dir").mkdir(parents=True, exist_ok=True)
    (rc / "frames" / "custom_zoom").mkdir(parents=True, exist_ok=True)
    (rc / "frames" / "custom_zoom" / "z_01.jpg").write_bytes(b"jpg-custom")

    ctx = StudioContext(tmp_path)

    # 1) /inspection 完整聚合
    st_i, _, body_i = _dispatch_http(ctx, f"/api/fights/{paths.slug}/rounds/1/inspection")
    assert st_i == 200
    insp = json.loads(body_i)
    assert isinstance(insp["pose_backend_available"], bool)
    assert insp["agentic_trace"]["mode"] == "agentic"
    assert len(insp["manifests"]) == 1
    assert insp["manifests"][0]["manifest_id"] == "m_abc"
    assert insp["manifests"][0]["frame_count"] == 18
    assert len(insp["hud_overlays"]) == 1
    assert len(insp["moments"]) == 1
    m_view = insp["moments"][0]
    assert m_view["slow8x_url"].endswith("/facts/moment_01_slow8x.mp4")
    assert m_view["audio_1x_url"].endswith("/facts/moment_01_audio_1x.mp3")
    b0 = m_view["beats"][0]
    assert b0["key"] == "moment_01_b01"
    assert b0["physics"]["dwell_conflict"] is True
    assert b0["physics"]["hand_conflict"] is True
    assert b0["physics"]["contact_dwell_ms"] == 240
    assert [g["group"] for g in insp["frame_groups"]] == ["coarse", "rulers", "custom_zoom"]

    # 2) /rounds/1 响应包含 enriched LineView + gallery.ruler_frames + round_meta + pose_backend_available
    st_d, _, body_d = _dispatch_http(ctx, f"/api/fights/{paths.slug}/rounds/1")
    assert st_d == 200
    detail = json.loads(body_d)
    assert detail["round_meta"]["round_theme"] == "前手控距与撤步反击"
    assert detail["round_meta"]["lessons"] == ["控制距离"]
    assert isinstance(detail["pose_backend_available"], bool)
    assert [r["name"] for r in detail["gallery"]["ruler_frames"]] == ["ruler_01.png"]

    by_key = {lv["key"]: lv for lv in detail["lines"]}
    lv_b1 = by_key["moment_01_b01"]
    assert lv_b1["hand"] == "left"
    assert lv_b1["power_level"] == "heavy_power"
    assert lv_b1["torso_view"] == "chest_visible"
    assert lv_b1["stationary_guard_hand"] == "right"
    assert lv_b1["hand_verified"] is True
    assert lv_b1["physics"]["dwell_conflict"] is True
    assert lv_b1["physics"]["hand_conflict"] is True
    assert lv_b1["moment_slow8x_url"].endswith("/facts/moment_01_slow8x.mp4")
    assert lv_b1["moment_audio_1x_url"].endswith("/facts/moment_01_audio_1x.mp3")

    # 3) /preview 实时反映 hand / power_level 修正并消除冲突，且不改写磁盘
    draft = analysis.model_copy(deep=True)
    draft.moments[0].beats[0].hand = "right"
    draft.moments[0].beats[0].power_level = "feint_post"
    draft.moments[0].beats[0].text = "右手轻探试探距离。"
    st_p, _, body_p = _dispatch_http(
        ctx,
        f"/api/fights/{paths.slug}/rounds/1/preview",
        method="POST",
        body={"analysis": draft.model_dump(mode="json")},
    )
    assert st_p == 200
    prev = json.loads(body_p)
    prev_b1 = {lv["key"]: lv for lv in prev["lines"]}["moment_01_b01"]
    assert prev_b1["hand"] == "right"
    assert prev_b1["power_level"] == "feint_post"
    assert prev_b1["physics"]["dwell_conflict"] is False
    assert prev_b1["physics"]["hand_conflict"] is False
    assert not any(i["code"] in ("FACT_DWELL_CONFLICT", "FACT_HAND_CONFLICT") for i in prev_b1["issues"])


def test_inspection_matches_facts_when_moments_reordered_by_end(tmp_path: Path):
    analysis = _make_analysis()
    # raw_idx=0 是 120.0..123.0；在末尾追加一个更早结束的 raw_idx=1 (108.0..110.0)
    # _active_moments_indexed 会把 raw_idx=1 排在 index=1，raw_idx=0 排在 index=2
    # 而 fact_extractor 按原始 enabled 顺序产出 moment_index=1 (120..123), moment_index=2 (108..110)
    analysis.moments.append(
        Moment(
            category="footwork",
            title="前段侧移",
            start=108.0,
            end=110.0,
            key_time=109.0,
            actor="Bivol",
            techniques=["侧移"],
            narration="先侧移再出拳。",
            teaching_point="脚步先行",
            confidence="high",
            enabled=True,
            beats=[
                MomentBeat(
                    mode="step",
                    start=108.2,
                    end=109.2,
                    text="轻快侧移避开中线。",
                    actor="Bivol",
                    hand="none",
                    power_level="defense_move",
                )
            ],
        )
    )
    paths = _seed_round_fixture(tmp_path, analysis)
    rc = paths.round_cache(1)
    facts_dir = rc / "facts"
    facts_dir.mkdir(parents=True, exist_ok=True)
    (facts_dir / "moment_01_slow8x.mp4").write_bytes(b"m1")
    (facts_dir / "moment_01_audio_1x.mp3").write_bytes(b"a1")
    (facts_dir / "moment_02_slow8x.mp4").write_bytes(b"m2")
    (facts_dir / "moment_02_audio_1x.mp3").write_bytes(b"a2")

    facts = RoundPhysicalFacts(
        round_number=1,
        moments=[
            MomentPhysicalFacts(
                moment_index=1,
                title="刺拳迎击",
                start=120.0,
                end=123.0,
                slow8x_video="facts/moment_01_slow8x.mp4",
                audio_1x="facts/moment_01_audio_1x.mp3",
                beats=[
                    BeatPhysicalFacts(
                        beat_index=1,
                        start=120.2,
                        end=121.4,
                        peak_motion_speed=55.0,
                        motion_blur_drop=10.0,
                        contact_dwell_ms=80,
                        torso_turn_score=14.0,
                        target_recoil_score=7.0,
                        impact_transient_db=6.0,
                        suggested_power_level="crisp_snap",
                        dominant_hand="left",
                    )
                ],
            ),
            MomentPhysicalFacts(
                moment_index=2,
                title="前段侧移",
                start=108.0,
                end=110.0,
                slow8x_video="facts/moment_02_slow8x.mp4",
                audio_1x="facts/moment_02_audio_1x.mp3",
                beats=[
                    BeatPhysicalFacts(
                        beat_index=1,
                        start=108.2,
                        end=109.2,
                        peak_motion_speed=22.0,
                        motion_blur_drop=0.0,
                        contact_dwell_ms=0,
                        torso_turn_score=6.0,
                        target_recoil_score=1.0,
                        impact_transient_db=0.5,
                        suggested_power_level="defense_move",
                        dominant_hand="unknown",
                    )
                ],
            ),
        ],
    )
    (facts_dir / "facts.json").write_text(facts.model_dump_json(indent=2), encoding="utf-8")

    ctx = StudioContext(tmp_path)
    st, _, body = _dispatch_http(ctx, f"/api/fights/{paths.slug}/rounds/1/inspection")
    assert st == 200
    insp = json.loads(body)
    assert [m["title"] for m in insp["moments"]] == ["前段侧移", "刺拳迎击"]
    assert insp["moments"][0]["slow8x_url"].endswith("moment_02_slow8x.mp4")
    assert insp["moments"][0]["beats"][0]["physics"]["peak_motion_speed"] == 22.0
    assert insp["moments"][1]["slow8x_url"].endswith("moment_01_slow8x.mp4")
    assert insp["moments"][1]["beats"][0]["physics"]["peak_motion_speed"] == 55.0


def test_static_serving_and_traversal_rejection(tmp_path: Path):
    ctx = StudioContext(tmp_path)
    st_ok, hdrs_ok, data_ok = _dispatch_http(ctx, "/static/index.html")
    assert st_ok == 200
    assert "text/html" in hdrs_ok.get("Content-Type", "")
    assert len(data_ok) > 0

    for bad_path in (
        "/static/../server.py",
        "/static/..%2fserver.py",
        "/static/subdir/app.js",
        "/static/does_not_exist.js",
        "/static/server.py",
    ):
        st_bad, _, _ = _dispatch_http(ctx, bad_path)
        assert st_bad == 404, f"Expected 404 for {bad_path}, got {st_bad}"


def test_list_fights_summary_stat_cache_invalidates_on_edit(tmp_path: Path):
    analysis = _make_analysis()
    paths = _seed_round_fixture(tmp_path, analysis)

    s1 = list_fights_summary(tmp_path)
    tts_s1 = {s["stage"]: s["status"] for s in s1[0]["rounds"][0]["stages"]}["tts"]
    assert tts_s1 == "ok"

    # 修改 analysis.json 后，stat 签名变化应立即刷新缓存
    edited = analysis.model_copy(deep=True)
    edited.commentary[0].text = "修改后使配音过期的全新台词。"
    paths.round_analysis(1).write_text(edited.model_dump_json(indent=2), encoding="utf-8")

    s2 = list_fights_summary(tmp_path)
    tts_s2 = {s["stage"]: s["status"] for s in s2[0]["rounds"][0]["stages"]}["tts"]
    assert tts_s2 == "stale"


def test_job_manager_multistage_validation_sequential_and_stop_on_failure(tmp_path: Path, monkeypatch):
    analysis = _make_analysis()
    paths = _seed_round_fixture(tmp_path, analysis)
    ctx = StudioContext(tmp_path)

    # 1) 非法 stage / 空 stages 返回 400
    st_empty, _, _ = _dispatch_http(
        ctx, "/api/jobs", method="POST", body={"slug": paths.slug, "round": 1, "stages": []}
    )
    assert st_empty == 400
    st_bad, _, _ = _dispatch_http(
        ctx, "/api/jobs", method="POST", body={"slug": paths.slug, "round": 1, "stages": ["facts", "bogus"]}
    )
    assert st_bad == 400

    # 2) 多阶段全部成功：按顺序执行并写入 stage banner
    executed: list[str] = []

    def _fake_run_ok(argv: list[str], log_fh, env):
        st_name = argv[3]
        executed.append(st_name)
        log_fh.write(f"ran {st_name}\n".encode("utf-8"))
        log_fh.flush()
        return 0

    monkeypatch.setattr(ctx.jobs, "_run_stage", _fake_run_ok)
    st_acc, _, body_acc = _dispatch_http(
        ctx,
        "/api/jobs",
        method="POST",
        body={"slug": paths.slug, "round": 1, "stages": ["facts", "tts", "render"]},
    )
    assert st_acc == 202
    job_init = json.loads(body_acc)
    assert job_init["stages"] == ["facts", "tts", "render"]
    assert job_init["stage"] == "facts"

    deadline = time.monotonic() + 5.0
    job_final = None
    while time.monotonic() < deadline:
        st_poll, _, body_poll = _dispatch_http(ctx, f"/api/jobs/{job_init['id']}")
        assert st_poll == 200
        job_final = json.loads(body_poll)
        if job_final["status"] != "running":
            break
        time.sleep(0.02)

    assert job_final is not None
    assert job_final["status"] == "succeeded"
    assert job_final["exit_code"] == 0
    assert job_final["current_stage"] == "render"
    assert executed == ["facts", "tts", "render"]
    assert "=== [studio] stage: facts ===" in job_final["log_chunk"]
    assert "=== [studio] stage: tts ===" in job_final["log_chunk"]
    assert "=== [studio] stage: render ===" in job_final["log_chunk"]

    # 3) 中途失败立即终止，不继续执行后续阶段
    executed_fail: list[str] = []

    def _fake_run_fail(argv: list[str], log_fh, env):
        st_name = argv[3]
        executed_fail.append(st_name)
        log_fh.write(f"ran {st_name}\n".encode("utf-8"))
        log_fh.flush()
        return 2 if st_name == "tts" else 0

    monkeypatch.setattr(ctx.jobs, "_run_stage", _fake_run_fail)
    st_acc2, _, body_acc2 = _dispatch_http(
        ctx,
        "/api/jobs",
        method="POST",
        body={"slug": paths.slug, "round": 1, "stages": ["facts", "tts", "render", "audit"]},
    )
    assert st_acc2 == 202
    job2_id = json.loads(body_acc2)["id"]

    deadline = time.monotonic() + 5.0
    job2_final = None
    while time.monotonic() < deadline:
        _, _, body_poll = _dispatch_http(ctx, f"/api/jobs/{job2_id}")
        job2_final = json.loads(body_poll)
        if job2_final["status"] != "running":
            break
        time.sleep(0.02)

    assert job2_final is not None
    assert job2_final["status"] == "failed"
    assert job2_final["exit_code"] == 2
    assert job2_final["current_stage"] == "tts"
    assert executed_fail == ["facts", "tts"]
    assert "=== [studio] stage: render ===" not in job2_final["log_chunk"]

    # 4) 单阶段 stage 向后兼容
    executed_single: list[str] = []

    def _fake_run_single(argv: list[str], log_fh, env):
        executed_single.append(argv[3])
        return 0

    monkeypatch.setattr(ctx.jobs, "_run_stage", _fake_run_single)
    st_acc3, _, body_acc3 = _dispatch_http(
        ctx,
        "/api/jobs",
        method="POST",
        body={"slug": paths.slug, "round": 1, "stage": "lint"},
    )
    assert st_acc3 == 202
    job3_init = json.loads(body_acc3)
    assert job3_init["stage"] == "lint"
    assert job3_init["stages"] == ["lint"]
    deadline = time.monotonic() + 5.0
    job3_final = None
    while time.monotonic() < deadline:
        _, _, body_poll = _dispatch_http(ctx, f"/api/jobs/{job3_init['id']}")
        job3_final = json.loads(body_poll)
        if job3_final["status"] != "running":
            break
        time.sleep(0.02)
    assert job3_final is not None
    assert job3_final["status"] == "succeeded"
    assert executed_single == ["lint"]


def test_modular_frontend_assets_served_with_expected_content_types(tmp_path: Path):
    ctx = StudioContext(tmp_path)
    expected = [
        ("/", "text/html", b"/static/studio.css"),
        ("/static/studio.css", "text/css", b"--accent:"),
        ("/static/panels.js", "application/javascript", b"export function renderDossierPanel"),
        ("/static/app.js", "application/javascript", b'from "/static/panels.js"'),
    ]
    for path, ctype_sub, marker in expected:
        st, hdrs, body = _dispatch_http(ctx, path)
        assert st == 200, f"Expected 200 for {path}, got {st}"
        assert ctype_sub in hdrs.get("Content-Type", ""), f"Bad Content-Type for {path}: {hdrs.get('Content-Type')}"
        assert marker in body, f"Missing expected marker {marker!r} in {path}"
