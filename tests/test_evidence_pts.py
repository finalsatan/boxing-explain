"""真实 PTS 抽帧、不可变证据清单（Evidence Manifest）与 Edit Map 时间映射测试。

全部离线运行：源视频用 Pillow 逐帧（二进制色块编码帧号）通过管道喂给 ffmpeg 编码，
不使用 `drawtext` / `subtitles` 滤镜（本机 ffmpeg 未编译 libfreetype/libass）。
"""

from __future__ import annotations

import subprocess
from fractions import Fraction
from pathlib import Path

import pytest
from PIL import Image

from boxing_explain import media
from boxing_explain.evidence import (
    EditMap,
    EditMapSegment,
    EvidenceFrameRecord,
    crop_manifest_region,
    extract_evidence_manifest,
    load_edit_map,
    load_evidence_manifest,
    map_output_to_source_ms,
    map_source_to_output_ms,
    probe_video_timeline,
    pts_to_source_ms,
    save_edit_map,
)

W, H = 320, 240
NBITS = 6
BLOCK = 40
PAD = 20
BLOCK_PITCH = BLOCK + 8


# --------------------------------------------------------------------------------------
# 合成素材：每帧顶部用 6 个黑白色块编码帧号 0..63
# --------------------------------------------------------------------------------------
def _make_frame(index: int) -> Image.Image:
    img = Image.new("RGB", (W, H), (18, 18, 18))
    px = img.load()
    for b in range(NBITS):
        on = (index >> b) & 1
        x0 = PAD + b * BLOCK_PITCH
        fill = (255, 255, 255) if on else (0, 0, 0)
        for y in range(PAD, PAD + 48):
            for x in range(x0, x0 + BLOCK):
                px[x, y] = fill
    return img


def _encode(out: Path, fps: int, n_frames: int, ts_offset: float | None = None) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-nostdin", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-g", "30",
    ]
    if ts_offset is not None:
        cmd += ["-output_ts_offset", f"{ts_offset:g}"]
    cmd.append(str(out))
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    for i in range(n_frames):
        proc.stdin.write(_make_frame(i).tobytes())
    proc.stdin.close()
    assert proc.wait() == 0, "ffmpeg 编码合成视频失败"
    return out


def _read_frame_index(path: Path) -> int:
    """从图片顶部色块解出原始帧号（6 bit）。"""
    with Image.open(path) as im:
        gray = im.convert("L")
        px = gray.load()
        idx = 0
        for b in range(NBITS):
            x = PAD + b * BLOCK_PITCH + BLOCK // 2
            if px[x, PAD + 24] > 128:
                idx |= 1 << b
        return idx


@pytest.fixture(scope="module")
def src25(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _encode(tmp_path_factory.mktemp("src") / "src25.mp4", 25, 25)


@pytest.fixture(scope="module")
def src10(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _encode(tmp_path_factory.mktemp("src") / "src10.mp4", 10, 20)


@pytest.fixture(scope="module")
def src25_offset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """非零 start_time（+5s）的源，用于验证 origin_pts 不为 0 时的零点换算。"""
    return _encode(tmp_path_factory.mktemp("src") / "src25_off.mp4", 25, 25, ts_offset=5.0)


# --------------------------------------------------------------------------------------
# 1. 探测 + 有理数精度
# --------------------------------------------------------------------------------------
def test_probe_video_timeline_and_rational_pts(src25: Path) -> None:
    probe = probe_video_timeline(src25)
    assert (probe.width, probe.height) == (W, H)
    assert probe.time_base_den > 0 and probe.time_base_num == 1
    assert probe.origin_pts >= 0
    assert probe.avg_fps == pytest.approx(25.0, abs=1e-6)
    assert probe.duration_ms == pytest.approx(1000, abs=40)
    assert len(probe.video_sha256) == 64
    assert probe.decoder_version.startswith("ffmpeg")
    assert probe.origin_seconds == pytest.approx(probe.origin_pts / probe.time_base_den)

    # 真实 PTS → 源毫秒（1/12800 时间基，精确有理数）
    assert pts_to_source_ms(2560, 1, 12800) == 200
    assert pts_to_source_ms(4608, 1, 12800) == 360
    assert pts_to_source_ms(66560, 1, 12800) == 5200

    # 非零 origin_pts（5s = 64000 @ 1/12800）
    assert pts_to_source_ms(66560, 1, 12800, origin_pts=64000) == 200
    assert pts_to_source_ms(66000, 1, 12800, origin_pts=64000) == 156  # 156.25ms

    # 非零时移 1200s
    assert pts_to_source_ms(2560, 1, 12800, 0, 1200.0) == 1_200_200
    # 其它时间基
    assert pts_to_source_ms(9001, 1, 90000) == 100  # 100.011ms
    with pytest.raises(ValueError):
        pts_to_source_ms(1, 1, 0)


# --------------------------------------------------------------------------------------
# 2. 真实 PTS 抽帧：帧号解码校验（对标 AC-02）
# --------------------------------------------------------------------------------------
def test_manifest_frames_match_real_source_pts(src25: Path, tmp_path: Path) -> None:
    manifest = extract_evidence_manifest(
        src25, tmp_path / "out", start_ms=200, end_ms=680, target_fps=8.0
    )
    assert manifest.requested_fps == 8.0
    assert manifest.effective_count == len(manifest.frames) >= 3
    assert manifest.manifest_id and len(manifest.manifest_id) == 64
    manifest_dir = tmp_path / "out" / manifest.config_hash[:16]
    assert (manifest_dir / "manifest.json").exists()

    assert [f.alias for f in manifest.frames] == [f"F{i:03d}" for i in range(1, len(manifest.frames) + 1)]
    assert [f.ordinal for f in manifest.frames] == list(range(1, len(manifest.frames) + 1))
    assert len({f.source_pts for f in manifest.frames}) == len(manifest.frames)
    assert manifest.time_base_den == 12800

    for fr in manifest.frames:
        assert 200 <= fr.source_ms < 680
        assert manifest.start_ms <= fr.source_ms < manifest.end_ms
        decoded = _read_frame_index(manifest_dir / fr.rel_path)
        # 图片里解码出的真实帧号 × 帧间隔，与实际记录 source_ms 误差 ≤ 1 个源帧间隔（40ms）
        assert abs(decoded * 40 - fr.source_ms) <= 40, (decoded, fr.source_ms)
        assert fr.source_ms == pts_to_source_ms(
            fr.source_pts, manifest.time_base_num, manifest.time_base_den, manifest.origin_pts
        )
        assert fr.source_t == round(fr.source_ms / 1000.0, 3)

    # 8fps 采样，相邻帧间隔约 120–200ms，不应触发缺帧告警
    assert manifest.gaps_ms == []
    # 25fps 源抽 8fps 只是采样间隔量化（160ms），不应误报“帧率不足”
    assert not [w for w in manifest.warnings if "帧率" in w]
    assert manifest.resolve_alias("F001") is manifest.frames[0]
    assert manifest.resolve_alias("F999") is None


def test_low_source_fps_never_fabricates_frames(src10: Path, tmp_path: Path) -> None:
    manifest = extract_evidence_manifest(
        src10, tmp_path / "low", start_ms=200, end_ms=680, target_fps=25.0
    )
    # 10fps 源在 [200,680) 内只有 5 个真实帧：200/300/400/500/600ms
    assert manifest.effective_count == 5
    assert len({f.source_pts for f in manifest.frames}) == len(manifest.frames)
    assert [f.source_ms for f in manifest.frames] == [200, 300, 400, 500, 600]
    assert manifest.gaps_ms, "100ms 的源间隔超过 25fps 的缺口阈值，应显式记录缺帧"
    assert any("低于请求帧率" in w for w in manifest.warnings)


def test_nonzero_origin_pts_keeps_source_zero(src25_offset: Path, tmp_path: Path) -> None:
    probe = probe_video_timeline(src25_offset)
    assert probe.origin_pts > 0
    assert probe.origin_seconds == pytest.approx(5.0, abs=1e-6)

    manifest = extract_evidence_manifest(
        src25_offset, tmp_path / "off", start_ms=200, end_ms=680, target_fps=8.0
    )
    assert [f.source_ms for f in manifest.frames] == [200, 360, 520]
    manifest_dir = tmp_path / "off" / manifest.config_hash[:16]
    for fr in manifest.frames:
        assert abs(_read_frame_index(manifest_dir / fr.rel_path) * 40 - fr.source_ms) <= 40

    # media.extract_frames 也返回以首帧为零点的源时间轴
    frames = media.extract_frames(src25_offset, 0.2, 0.68, fps=8.0, width=160)
    assert [round(f.t, 2) for f in frames] == [0.2, 0.36, 0.52]
    assert [f.source_ms for f in frames] == [200, 360, 520]


# --------------------------------------------------------------------------------------
# 3. 缓存幂等与非法输入拒绝（对标 AC-01 / AC-03）
# --------------------------------------------------------------------------------------
def test_manifest_cache_is_idempotent(src25: Path, tmp_path: Path) -> None:
    first = extract_evidence_manifest(src25, tmp_path / "cache", start_ms=200, end_ms=680, target_fps=8.0)
    second = extract_evidence_manifest(src25, tmp_path / "cache", start_ms=200, end_ms=680, target_fps=8.0)
    assert first.manifest_id == second.manifest_id
    assert [f.image_sha256 for f in first.frames] == [f.image_sha256 for f in second.frames]
    manifest_dir = tmp_path / "cache" / first.config_hash[:16]
    loaded = load_evidence_manifest(manifest_dir / "manifest.json")
    assert loaded.manifest_id == first.manifest_id
    assert load_evidence_manifest(manifest_dir).manifest_id == first.manifest_id

    # 缓存文件被破坏 → 重新生成（哈希校验失败视为未命中）
    victim = manifest_dir / first.frames[0].rel_path
    victim.write_bytes(b"not an image")
    third = extract_evidence_manifest(src25, tmp_path / "cache", start_ms=200, end_ms=680, target_fps=8.0)
    assert third.manifest_id == first.manifest_id
    assert (manifest_dir / first.frames[0].rel_path).stat().st_size > 100


def test_invalid_requests_are_rejected(src25: Path, tmp_path: Path) -> None:
    out = tmp_path / "bad"
    with pytest.raises(ValueError):
        extract_evidence_manifest(src25, out, start_ms=500, end_ms=500)
    with pytest.raises(ValueError):
        extract_evidence_manifest(src25, out, start_ms=800, end_ms=200)
    with pytest.raises(ValueError):
        extract_evidence_manifest(src25, out, start_ms=-10, end_ms=400)
    with pytest.raises(ValueError):
        extract_evidence_manifest(src25, out, start_ms=0, end_ms=400, target_fps=0)
    with pytest.raises(ValueError):
        extract_evidence_manifest(src25, out, start_ms=0, end_ms=400, max_frames=0)
    with pytest.raises(ValueError):
        extract_evidence_manifest(src25, out, start_ms=0, end_ms=400, max_frames=129)
    with pytest.raises(ValueError):
        extract_evidence_manifest(src25, out, start_ms=0, end_ms=400, crop_bbox=(300, 200, 64, 64))
    with pytest.raises(ValueError):
        extract_evidence_manifest(src25, out, start_ms=0, end_ms=400, crop_bbox=(-1, 0, 64, 64))
    assert not (out / "manifest.json").exists()


def test_crop_manifest_region(src25: Path, tmp_path: Path) -> None:
    parent = extract_evidence_manifest(src25, tmp_path / "p", start_ms=0, end_ms=1000, target_fps=8.0)
    aliases = [parent.frames[1].alias, parent.frames[3].alias]
    child = crop_manifest_region(src25, parent, aliases, (20, 20, 160, 120), tmp_path / "p" / "crops")

    assert child.parent_manifest_id == parent.manifest_id
    assert len(child.frames) == 2
    assert all(f.source_bbox == (20, 20, 160, 120) for f in child.frames)
    expected_ms = [parent.resolve_alias(a).source_ms for a in aliases]
    assert [f.source_ms for f in child.frames] == expected_ms
    assert [f.parent_frame_id for f in child.frames] == [
        parent.resolve_alias(a).frame_id for a in aliases
    ]
    child_dir = tmp_path / "p" / "crops" / child.config_hash[:16]
    for fr in child.frames:
        with Image.open(child_dir / fr.rel_path) as im:
            assert im.size == (160, 120)

    with pytest.raises(ValueError):
        crop_manifest_region(src25, parent, ["F999"], (20, 20, 160, 120), tmp_path / "p" / "x")
    with pytest.raises(ValueError):
        crop_manifest_region(src25, parent, aliases, (0, 0, W + 1, 120), tmp_path / "p" / "y")


# --------------------------------------------------------------------------------------
# 4. media.extract_frames / contact_sheets 兼容性
# --------------------------------------------------------------------------------------
def test_media_extract_frames_uses_real_pts(src25: Path, src10: Path) -> None:
    frames = media.extract_frames(src25, 0.2, 0.68, fps=8.0, width=160)
    assert 3 <= len(frames) <= 4
    assert frames[0].t == pytest.approx(0.20, abs=0.005)
    assert [f.t for f in frames] == sorted(f.t for f in frames)
    assert len({f.pts for f in frames}) == len(frames)
    for fr in frames:
        assert fr.pts is not None and fr.source_ms is not None
        assert fr.source_ms == pytest.approx(fr.t * 1000, abs=1)
        assert fr.image.size == (160, 120)

    # 空区间 / 反向区间直接返回空列表
    assert media.extract_frames(src25, 1.0, 1.0, fps=8.0, width=160) == []
    assert media.extract_frames(src25, 0.8, 0.4, fps=8.0, width=160) == []

    # 源帧率不足时不复制假帧
    low = media.extract_frames(src10, 0.2, 0.68, fps=25.0, width=160)
    assert len(low) == 5
    assert len({f.pts for f in low}) == len(low)


def test_media_contact_sheets_alias_and_backward_compat() -> None:
    # 前两个位置参数保持 (t, image)
    legacy = media.Frame(0.5, Image.new("RGB", (16, 16)))
    assert legacy.t == 0.5 and legacy.pts is None and legacy.alias is None

    frames = [
        media.Frame(1.0, Image.new("RGB", (64, 48))),
        media.Frame(2.0, Image.new("RGB", (64, 48)), pts=50, source_ms=2000, alias="F002"),
    ]
    sheets = media.contact_sheets(frames, cols=2, rows=1)
    assert len(sheets) == 1
    sheet, t0, t1 = sheets[0]
    assert (t0, t1) == (1.0, 2.0)
    assert sheet.size == (128, 48)
    assert media.contact_sheets([], cols=2, rows=1) == []


# --------------------------------------------------------------------------------------
# 5. EditMap 双向时间映射
# --------------------------------------------------------------------------------------
def _build_edit_map() -> EditMap:
    return EditMap(
        round_number=3,
        total_output_ms=6000,
        segments=[
            EditMapSegment(
                seg_id="s1", kind="live", source_start_ms=10_000, source_end_ms=12_000,
                output_start_ms=0, output_end_ms=2000, speed=1.0,
            ),
            EditMapSegment(
                seg_id="s2", kind="slow", source_start_ms=10_500, source_end_ms=11_500,
                output_start_ms=2000, output_end_ms=4500, speed=0.4,
            ),
            EditMapSegment(
                seg_id="s3", kind="step", source_start_ms=10_900, source_end_ms=11_100,
                output_start_ms=4500, output_end_ms=5000, speed=0.5,
            ),
            EditMapSegment(
                seg_id="s4", kind="freeze", source_start_ms=10_950, source_end_ms=10_950,
                output_start_ms=5000, output_end_ms=6000, speed=0.0,
            ),
        ],
    )


def test_edit_map_source_to_output_mapping() -> None:
    edit_map = _build_edit_map()

    # 同一动作同时出现在原速 / 慢放 / 逐帧步进中 → 返回多个成品位置
    assert map_source_to_output_ms(edit_map, 11_000) == [1000, 3250, 4750]
    assert map_source_to_output_ms(edit_map, 11_000, prefer_kind="slow") == [3250]
    assert map_source_to_output_ms(edit_map, 10_500) == [500, 2000]

    # freeze：源时间在 ±40ms 容差内 → 定格段起点
    assert map_source_to_output_ms(edit_map, 10_950) == [950, 3125, 4625, 5000]
    assert 5000 in map_source_to_output_ms(edit_map, 10_980)
    assert 5000 not in map_source_to_output_ms(edit_map, 11_050)
    assert map_source_to_output_ms(edit_map, 9_000) == []
    assert map_source_to_output_ms(edit_map, 12_001) == []


def test_edit_map_output_to_source_roundtrip() -> None:
    edit_map = _build_edit_map()

    for out_ms in (0, 1, 250, 1000, 1999, 2000, 2517, 3250, 4499, 4500, 4750, 5000, 5999):
        resolved = map_output_to_source_ms(edit_map, out_ms)
        assert resolved is not None, out_ms
        src_ms, seg = resolved
        assert edit_map.segment_by_id(seg.seg_id) is seg
        back = map_source_to_output_ms(edit_map, src_ms, prefer_kind=seg.kind)
        if seg.kind == "freeze":
            assert seg.output_start_ms in back
        else:
            assert min(abs(b - out_ms) for b in back) <= 1, (out_ms, src_ms, back)

    # 慢放段：源 1000ms → 成品 2500ms
    assert map_output_to_source_ms(edit_map, 2_000) == (10_500, edit_map.segments[1])
    assert map_output_to_source_ms(edit_map, 3_250)[0] == 11_000
    assert map_output_to_source_ms(edit_map, 4_750)[0] == 11_000
    assert map_output_to_source_ms(edit_map, 6_000) is None
    assert map_output_to_source_ms(edit_map, -1) is None


def test_edit_map_save_load_and_validation(tmp_path: Path) -> None:
    edit_map = _build_edit_map()
    path = save_edit_map(edit_map, tmp_path / "rounds" / "round_03" / "edit_map.json")
    assert path.exists()
    assert load_edit_map(path) == edit_map

    with pytest.raises(ValueError):
        EditMapSegment(
            seg_id="x", kind="live", source_start_ms=0, source_end_ms=100,
            output_start_ms=1000, output_end_ms=1000, speed=1.0,
        )
    with pytest.raises(ValueError):
        EditMapSegment(
            seg_id="y", kind="slow", source_start_ms=500, source_end_ms=100,
            output_start_ms=0, output_end_ms=1000, speed=0.5,
        )
    with pytest.raises(ValueError):
        EditMap(
            round_number=1, total_output_ms=500,
            segments=[EditMapSegment(
                seg_id="z", kind="live", source_start_ms=0, source_end_ms=100,
                output_start_ms=0, output_end_ms=1000, speed=1.0,
            )],
        )


def test_frame_record_is_immutable() -> None:
    rec = EvidenceFrameRecord(
        frame_id="ef_x", alias="F001", ordinal=1, source_pts=0, time_base_num=1,
        time_base_den=12800, source_ms=0, image_sha256="0" * 64, rel_path="F001.jpg",
    )
    with pytest.raises(Exception):
        rec.source_ms = 10  # type: ignore[misc]
    with pytest.raises(Exception):
        EvidenceFrameRecord(**{**rec.model_dump(), "unexpected": 1})  # extra="forbid"
    assert rec.source_t == 0.0 and Fraction(rec.source_pts, rec.time_base_den) == 0
