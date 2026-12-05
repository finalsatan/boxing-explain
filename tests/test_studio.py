"""Boxing Studio 行为测试：状态引擎（句子索引/位置映射/过期判定）与 HTTP API。"""

from __future__ import annotations

import http.client
import io
import json
from pathlib import Path
from types import SimpleNamespace

from boxing_explain.artifacts import model_fingerprint
from boxing_explain.evidence import sha256_file
from boxing_explain.pipeline import FightPaths
from boxing_explain.schemas import (
    AuditReport,
    CommentaryLine,
    Moment,
    MomentBeat,
    NarrationItem,
    NarrationManifest,
    RoundAnalysis,
)
from boxing_explain.studio.server import StudioContext, StudioRequestHandler
from boxing_explain.studio.status import (
    build_round_detail,
    evaluate_stages,
    line_index,
    lint_location_to_key,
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
