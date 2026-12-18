"""源视频真实 PTS 时间轴探测、不可变证据帧清单（Evidence Manifest）与剪辑时间映射（Edit Map）。

设计要点（对齐 `docs/AI_Boxing_Analyst_V1.0_详细技术设计.md` 3.2–3.4 / 4.5 / 14.2）：

* 领域时间一律为**整数毫秒**、**半开区间** `[start_ms, end_ms)`，以源文件首个可显示视频帧为零点；
* 原始时间只能由 `pts × time_base` 用 `fractions.Fraction` 有理数推导，**严禁** `frame_index / avg_fps` 估算；
* 抽帧必须来自真实解码帧（`-copyts` + `select` + `showinfo`），同一 PTS 绝不重复充当多个证据，
  源帧率不足时只返回真实抽样结果 + `gaps_ms` / `warnings`，**不插造重复帧**；
* 清单以规范化 JSON 的 SHA-256 寻址，可缓存复用；同一内容、不同采样/裁剪参数不混淆缓存。

所有 ffmpeg / ffprobe 均以参数列表调用（禁止 `shell=True`），所有画面合成交给 Pillow（本机 ffmpeg 无
`libfreetype`/`libass`，禁止 `drawtext` / `subtitles` 滤镜）。
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION = "1.0"
FREEZE_TOLERANCE_MS = 40
_CLIP_MIN_SPAN_S = 0.02
_STEP_EPSILON_S = 0.002  # 抽帧最小间隔容差，避免 25fps 抽 25fps 时漏掉相邻帧

_PTS_RE = re.compile(r"\bpts:\s*(-?\d+)")
_PTS_TIME_RE = re.compile(r"\bpts_time:\s*(-?[0-9.]+)")


# --------------------------------------------------------------------------------------
# 通用工具
# --------------------------------------------------------------------------------------
def canonical_json(obj: object) -> str:
    """规范化 JSON（键排序、紧凑分隔符），用于确定性哈希。"""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=list)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    """流式分块计算文件 SHA-256。"""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def _run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True)


def _parse_rate(rate: str | None) -> float:
    if not rate:
        return 0.0
    try:
        num, _, den = rate.partition("/")
        n, d = int(num), int(den or 1)
    except (TypeError, ValueError):
        return 0.0
    if d == 0:
        return 0.0
    return float(Fraction(n, d))


def _parse_showinfo(stderr: str) -> list[tuple[int | None, float | None]]:
    """解析 `[Parsed_showinfo_*]` 行中的真实 `pts` 与 `pts_time`（ft 顺序保持解码/输出顺序）。"""
    out: list[tuple[int | None, float | None]] = []
    for line in stderr.splitlines():
        if "Parsed_showinfo" not in line or " n:" not in line:
            continue
        m_pts = _PTS_RE.search(line)
        m_t = _PTS_TIME_RE.search(line)
        if m_pts is None and m_t is None:
            continue
        out.append((int(m_pts.group(1)) if m_pts else None, float(m_t.group(1)) if m_t else None))
    return out


# --------------------------------------------------------------------------------------
# 1. 源时间轴探测
# --------------------------------------------------------------------------------------
class VideoProbe(BaseModel):
    """源视频时间轴元信息（PTS 原点不可猜，必须探测）。"""

    model_config = ConfigDict(extra="forbid")

    video_sha256: str
    width: int
    height: int
    duration_ms: int
    time_base_num: int
    time_base_den: int
    origin_pts: int
    origin_seconds: float
    avg_fps: float
    decoder_version: str


def pts_to_source_ms(
    pts: int,
    time_base_num: int,
    time_base_den: int,
    origin_pts: int = 0,
    time_offset_s: float = 0.0,
) -> int:
    """把原始帧 PTS 精确换算为源时间轴毫秒（有理数运算，无浮点累积误差）。"""
    if time_base_den == 0:
        raise ValueError("time_base_den 不能为 0")
    rel = (
        Fraction(pts - origin_pts, 1) * Fraction(time_base_num, time_base_den)
        + Fraction(str(time_offset_s))
    )
    return int(round(float(rel * 1000)))


def _first_displayable_pts(video: Path) -> int | None:
    """探测首个可显示视频帧的真实 PTS（取前几帧的最小合法值）。"""
    proc = _run([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-read_intervals", "%+#3",
        "-show_entries", "frame=pts,best_effort_timestamp,pts_time",
        "-of", "json", str(video),
    ])
    if proc.returncode != 0:
        return None
    try:
        frames = json.loads(proc.stdout or "{}").get("frames") or []
    except json.JSONDecodeError:
        return None
    candidates: list[int] = []
    for fr in frames:
        for key in ("pts", "best_effort_timestamp"):
            val = fr.get(key)
            if isinstance(val, int):
                candidates.append(val)
                break
    return min(candidates) if candidates else None


def probe_video_timeline(video: Path) -> VideoProbe:
    """探测源视频的 SHA-256、分辨率、time_base、时长、零点 PTS 与解码器版本。"""
    video = Path(video)
    if not video.exists():
        raise FileNotFoundError(f"视频不存在: {video}")

    proc = _run([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries",
        "stream=width,height,time_base,avg_frame_rate,start_pts,duration:format=duration",
        "-of", "json", str(video),
    ])
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe 失败: {video}\n{proc.stderr[-2000:]}")
    data = json.loads(proc.stdout or "{}")
    streams = data.get("streams") or []
    if not streams:
        raise RuntimeError(f"没有可用的视频流: {video}")
    st = streams[0]

    tb_raw = str(st.get("time_base") or "1/1000")
    tb_num_s, _, tb_den_s = tb_raw.partition("/")
    try:
        tb_num, tb_den = int(tb_num_s), int(tb_den_s or 1)
    except ValueError as exc:  # pragma: no cover - 异常输入
        raise RuntimeError(f"无法解析 time_base: {tb_raw}") from exc
    if tb_den <= 0:
        raise RuntimeError(f"非法 time_base: {tb_raw}")

    duration_raw = data.get("format", {}).get("duration") or st.get("duration")
    try:
        duration_ms = int(round(float(duration_raw) * 1000))
    except (TypeError, ValueError):
        duration_ms = 0

    start_pts = st.get("start_pts")
    origin_pts = _first_displayable_pts(video)
    if origin_pts is None:
        origin_pts = int(start_pts) if isinstance(start_pts, int) else 0

    ver = _run(["ffmpeg", "-version"])
    decoder_version = (ver.stdout or ver.stderr).splitlines()[0].strip() if (ver.stdout or ver.stderr) else ""

    return VideoProbe(
        video_sha256=sha256_file(video),
        width=int(st.get("width") or 0),
        height=int(st.get("height") or 0),
        duration_ms=duration_ms,
        time_base_num=tb_num,
        time_base_den=tb_den,
        origin_pts=int(origin_pts),
        origin_seconds=float(Fraction(int(origin_pts) * tb_num, tb_den)),
        avg_fps=_parse_rate(st.get("avg_frame_rate")),
        decoder_version=decoder_version,
    )


# --------------------------------------------------------------------------------------
# 2. 证据清单
# --------------------------------------------------------------------------------------
class EvidenceFrameRecord(BaseModel):
    """单帧证据：绑定真实 PTS、time_base、源毫秒与图片内容哈希。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    frame_id: str
    alias: str
    ordinal: int = Field(ge=1)
    source_pts: int
    time_base_num: int
    time_base_den: int
    source_ms: int
    image_sha256: str
    rel_path: str
    source_bbox: tuple[int, int, int, int] | None = None
    parent_frame_id: str | None = None

    @property
    def source_t(self) -> float:
        """源时间轴秒（仅展示用，内部一律用 `source_ms`）。"""
        return round(self.source_ms / 1000.0, 3)


class EvidenceManifest(BaseModel):
    """不可变证据帧清单：以规范化 JSON 的 SHA-256 寻址，可安全复用缓存。"""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = SCHEMA_VERSION
    manifest_id: str
    config_hash: str
    video_sha256: str
    decoder_version: str
    width: int
    height: int
    time_base_num: int
    time_base_den: int
    origin_pts: int
    origin_seconds: float
    start_ms: int
    end_ms: int
    requested_fps: float
    effective_count: int
    max_frames: int
    max_edge: int
    crop_bbox: tuple[int, int, int, int] | None = None
    time_offset_s: float = 0.0
    frames: list[EvidenceFrameRecord] = Field(default_factory=list)
    gaps_ms: list[int] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    parent_manifest_id: str | None = None

    @property
    def effective_fps(self) -> float:
        span = (self.end_ms - self.start_ms) / 1000.0
        if span <= 0:
            return 0.0
        return round(self.effective_count / span, 3)

    def resolve_alias(self, alias: str) -> EvidenceFrameRecord | None:
        """把本次观察范围内的短别名（F001…）映射回真实帧记录。"""
        for fr in self.frames:
            if fr.alias == alias:
                return fr
        return None


def _manifest_core(manifest: EvidenceManifest) -> dict:
    return {
        "schema_version": manifest.schema_version,
        "config_hash": manifest.config_hash,
        "video_sha256": manifest.video_sha256,
        "decoder_version": manifest.decoder_version,
        "width": manifest.width,
        "height": manifest.height,
        "time_base_num": manifest.time_base_num,
        "time_base_den": manifest.time_base_den,
        "origin_pts": manifest.origin_pts,
        "start_ms": manifest.start_ms,
        "end_ms": manifest.end_ms,
        "requested_fps": manifest.requested_fps,
        "effective_count": manifest.effective_count,
        "max_frames": manifest.max_frames,
        "max_edge": manifest.max_edge,
        "crop_bbox": manifest.crop_bbox,
        "time_offset_s": manifest.time_offset_s,
        "gaps_ms": manifest.gaps_ms,
        "parent_manifest_id": manifest.parent_manifest_id,
        "frames": [
            {
                "alias": fr.alias,
                "ordinal": fr.ordinal,
                "source_pts": fr.source_pts,
                "source_ms": fr.source_ms,
                "image_sha256": fr.image_sha256,
                "source_bbox": fr.source_bbox,
            }
            for fr in manifest.frames
        ],
    }


def _manifest_id(manifest: EvidenceManifest) -> str:
    return _sha256_text(canonical_json(_manifest_core(manifest)))


def _frame_id(video_sha256: str, source_pts: int, bbox: tuple[int, int, int, int] | None) -> str:
    return "ef_" + _sha256_text(canonical_json({
        "video_sha256": video_sha256,
        "source_pts": source_pts,
        "source_bbox": bbox,
    }))[:20]


def _validate_bbox(
    crop_bbox: tuple[int, int, int, int] | None, width: int, height: int
) -> tuple[int, int, int, int] | None:
    if crop_bbox is None:
        return None
    x, y, cw, ch = (int(v) for v in crop_bbox)
    if x < 0 or y < 0 or cw < 16 or ch < 16:
        raise ValueError(f"crop_bbox 非法（需 x>=0, y>=0, w>=16, h>=16）: {crop_bbox}")
    if x + cw > width or y + ch > height:
        raise ValueError(f"crop_bbox 越界: {crop_bbox} 超出源分辨率 {width}x{height}")
    return (x, y, cw, ch)


def _scale_filter(max_edge: int) -> str:
    edge = max(16, int(max_edge))
    return (
        f"scale=w=min(iw\\,{edge}):h=min(ih\\,{edge})"
        ":force_original_aspect_ratio=decrease:force_divisible_by=2"
    )


def _extract_graphics(
    *,
    video: Path,
    out_dir: Path,
    clip_start: float,
    clip_end: float,
    select_expr: str,
    max_edge: int,
    max_frames: int,
    crop_bbox: tuple[int, int, int, int] | None,
    quality: str = "3",
) -> tuple[list[Path], list[tuple[int | None, float | None]]]:
    """跑一次 `-copyts` 抽帧：返回落盘图片（按顺序）与 showinfo 解析出的真实 PTS 序列。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob("F*.jpg"):
        stale.unlink()
    filters = [f"select='{select_expr}'"]
    if crop_bbox is not None:
        x, y, cw, ch = crop_bbox
        filters.append(f"crop={cw}:{ch}:{x}:{y}")
        filters.append("setsar=1")
    filters.append(_scale_filter(max_edge))
    filters.append("showinfo")
    cmd = [
        "ffmpeg", "-nostdin", "-hide_banner", "-v", "info",
        "-copyts", "-ss", f"{clip_start:.6f}", "-to", f"{clip_end:.6f}",
        "-i", str(video),
        "-an", "-sn",
        "-vf", ",".join(filters),
        "-fps_mode", "passthrough",
        "-frames:v", str(int(max_frames)),
        "-q:v", quality,
        str(out_dir / "F%03d.jpg"),
    ]
    proc = _run(cmd)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg 抽帧失败（{video}）:\n{proc.stderr[-2000:]}")
    files = sorted(out_dir.glob("F*.jpg"))
    info = _parse_showinfo(proc.stderr)
    return files, info[: len(files)] if info else []


def _achievable_fps(target_fps: float, source_fps: float) -> float:
    """给定源帧率与最小采样间隔，理论可达的最大抽样帧率（仅用于诊断告警）。"""
    if target_fps <= 0 or source_fps <= 0:
        return target_fps
    step = max(0.0, 1.0 / target_fps - _STEP_EPSILON_S)
    if step <= 0:
        return target_fps
    k = max(1, math.ceil(step * source_fps - 1e-9))
    return min(target_fps, source_fps / k)


def _frames_verified(manifest_dir: Path, manifest: EvidenceManifest) -> bool:
    if not manifest.frames:
        return False
    for fr in manifest.frames:
        p = manifest_dir / fr.rel_path
        if not p.exists():
            return False
        try:
            if sha256_file(p) != fr.image_sha256:
                return False
        except OSError:  # pragma: no cover - IO 异常
            return False
    return True


def load_evidence_manifest(manifest_dir_or_file: Path) -> EvidenceManifest:
    """从 `manifest.json` 或清单目录加载证据清单。"""
    p = Path(manifest_dir_or_file)
    if p.is_dir():
        p = p / "manifest.json"
    if not p.exists():
        raise FileNotFoundError(f"证据清单不存在: {p}")
    return EvidenceManifest.model_validate_json(p.read_text(encoding="utf-8"))


def extract_evidence_manifest(
    video: Path,
    out_dir: Path,
    *,
    start_ms: int,
    end_ms: int,
    target_fps: float = 8.0,
    max_frames: int = 64,
    max_edge: int = 960,
    crop_bbox: tuple[int, int, int, int] | None = None,
    time_offset_s: float = 0.0,
    probe: VideoProbe | None = None,
) -> EvidenceManifest:
    """按真实源 PTS 抽帧并生成不可变证据清单（同参数命中缓存直接复用）。"""
    video = Path(video)
    out_dir = Path(out_dir)

    if end_ms <= start_ms:
        raise ValueError(f"非法区间（要求 end_ms > start_ms）: [{start_ms}, {end_ms})")
    if start_ms < 0:
        raise ValueError(f"start_ms 不能为负: {start_ms}")
    if not (target_fps > 0):
        raise ValueError(f"target_fps 必须为正: {target_fps}")
    if not (1 <= max_frames <= 128):
        raise ValueError(f"max_frames 需在 1..128: {max_frames}")
    if max_edge < 16:
        raise ValueError(f"max_edge 过小: {max_edge}")

    video_probe = probe or probe_video_timeline(video)
    bbox = _validate_bbox(crop_bbox, video_probe.width, video_probe.height)

    config_hash = _sha256_text(canonical_json({
        "schema_version": SCHEMA_VERSION,
        "video_sha256": video_probe.video_sha256,
        "start_ms": int(start_ms),
        "end_ms": int(end_ms),
        "target_fps": float(target_fps),
        "max_frames": int(max_frames),
        "max_edge": int(max_edge),
        "crop_bbox": bbox,
        "time_offset_s": float(time_offset_s),
    }))
    manifest_dir = out_dir / config_hash[:16]

    cached_file = manifest_dir / "manifest.json"
    if cached_file.exists():
        try:
            cached = load_evidence_manifest(cached_file)
        except Exception:  # noqa: BLE001 - 损坏缓存按未命中处理
            cached = None
        if cached is not None and cached.config_hash == config_hash and _frames_verified(manifest_dir, cached):
            return cached

    clip_start = max(0.0, start_ms / 1000.0 - time_offset_s)
    clip_end = max(clip_start + _CLIP_MIN_SPAN_S, end_ms / 1000.0 - time_offset_s)
    if clip_end <= clip_start:
        raise ValueError(f"切片区间为空: [{clip_start}, {clip_end})")

    step_expr = max(0.0, (1.0 / target_fps) - _STEP_EPSILON_S)
    # 容器时间轴以 origin_pts 为零点；select 里的 t 是容器时间，故需加回原点秒数
    sel_start = clip_start + video_probe.origin_seconds
    sel_end = clip_end + video_probe.origin_seconds
    select_expr = (
        f"gte(t,{sel_start:.6f})*lt(t,{sel_end:.6f})*"
        f"(isnan(prev_selected_t)+gte(t-prev_selected_t,{step_expr:.6f}))"
    )

    files, info = _extract_graphics(
        video=video,
        out_dir=manifest_dir,
        clip_start=clip_start,
        clip_end=clip_end,
        select_expr=select_expr,
        max_edge=max_edge,
        max_frames=max_frames,
        crop_bbox=bbox,
    )

    records: list[EvidenceFrameRecord] = []
    seen_pts: set[int] = set()
    for p, (parsed_pts, _parsed_t) in zip(files, info):
        if parsed_pts is None or parsed_pts in seen_pts:
            # 解析不到真实 PTS 或 PTS 重复时绝不伪造：丢弃该图（warnings 中标记）
            p.unlink(missing_ok=True)
            continue
        seen_pts.add(parsed_pts)
        source_ms = pts_to_source_ms(
            parsed_pts,
            video_probe.time_base_num,
            video_probe.time_base_den,
            video_probe.origin_pts,
            time_offset_s,
        )
        alias = f"F{len(records) + 1:03d}"
        records.append(EvidenceFrameRecord(
            frame_id=_frame_id(video_probe.video_sha256, parsed_pts, bbox),
            alias=alias,
            ordinal=len(records) + 1,
            source_pts=parsed_pts,
            time_base_num=video_probe.time_base_num,
            time_base_den=video_probe.time_base_den,
            source_ms=source_ms,
            image_sha256=sha256_file(p),
            rel_path=p.name,
            source_bbox=bbox,
        ))

    dropped = len(files) - len(records)
    records.sort(key=lambda r: (r.source_ms, r.source_pts))
    # 让 rel_path 与 alias/序号强一致（两阶段重命名，避免图片互相覆盖）
    staged: list[tuple[EvidenceFrameRecord, str, str]] = []
    for i, rec in enumerate(records, 1):
        tmp_name = f".staged_{i:03d}.jpg"
        (manifest_dir / rec.rel_path).replace(manifest_dir / tmp_name)
        staged.append((rec, tmp_name, f"F{i:03d}.jpg"))
    records = []
    for i, (rec, tmp_name, target) in enumerate(staged, 1):
        (manifest_dir / tmp_name).replace(manifest_dir / target)
        records.append(rec.model_copy(update={
            "rel_path": target, "ordinal": i, "alias": f"F{i:03d}",
        }))
    for stale in manifest_dir.glob("F*.jpg"):
        if stale.name not in {r.rel_path for r in records}:
            stale.unlink(missing_ok=True)

    warnings: list[str] = []
    gaps_ms: list[int] = []
    gap_threshold = math.ceil(1500 / target_fps)
    for prev, cur in zip(records, records[1:]):
        gap = cur.source_ms - prev.source_ms
        if gap > gap_threshold:
            gaps_ms.append(int(gap))

    span_s = max(1e-9, (end_ms - start_ms) / 1000.0)
    effective_count = len(records)
    effective_fps = effective_count / span_s
    if dropped > 0:
        warnings.append(f"有 {dropped} 张图片未能解析出真实 PTS，已丢弃（绝不伪造时间戳）")
    if effective_count == 0:
        warnings.append("在所请求区间内没有可用的真实视频帧")
    else:
        source_fps = video_probe.avg_fps
        if source_fps and source_fps < target_fps * 0.999:
            warnings.append(
                f"源视频平均帧率 {source_fps:.2f}fps 低于请求帧率 {target_fps:g}fps："
                f"仅抽取真实帧（{effective_count} 帧，实际约 {effective_fps:.2f}fps），未插造重复帧"
            )
        elif effective_fps < _achievable_fps(target_fps, source_fps) * 0.9:
            warnings.append(
                f"源有效帧率低于请求帧率：请求 {target_fps:g}fps，实际约 {effective_fps:.2f}fps"
                f"（{effective_count} 帧，可能有解码丢帧）"
            )
        if gaps_ms:
            warnings.append(
                f"存在 {len(gaps_ms)} 处缺帧缺口（>{gap_threshold}ms）: {gaps_ms}"
            )

    manifest = EvidenceManifest(
        schema_version=SCHEMA_VERSION,
        manifest_id="",
        config_hash=config_hash,
        video_sha256=video_probe.video_sha256,
        decoder_version=video_probe.decoder_version,
        width=video_probe.width,
        height=video_probe.height,
        time_base_num=video_probe.time_base_num,
        time_base_den=video_probe.time_base_den,
        origin_pts=video_probe.origin_pts,
        origin_seconds=video_probe.origin_seconds,
        start_ms=int(start_ms),
        end_ms=int(end_ms),
        requested_fps=float(target_fps),
        effective_count=effective_count,
        max_frames=int(max_frames),
        max_edge=int(max_edge),
        crop_bbox=bbox,
        time_offset_s=float(time_offset_s),
        frames=records,
        gaps_ms=gaps_ms,
        warnings=warnings,
    )
    manifest = manifest.model_copy(update={"manifest_id": _manifest_id(manifest)})
    (manifest_dir / "manifest.json").write_text(
        manifest.model_dump_json(indent=2), encoding="utf-8"
    )
    return manifest


def crop_manifest_region(
    video: Path,
    parent: EvidenceManifest,
    frame_aliases: list[str],
    crop_bbox: tuple[int, int, int, int],
    out_dir: Path,
    *,
    max_edge: int = 960,
    time_offset_s: float = 0.0,
) -> EvidenceManifest:
    """从父清单选定的真实帧按 `crop_bbox`（原始像素坐标）派生局部裁剪清单。"""
    video = Path(video)
    out_dir = Path(out_dir)
    if not frame_aliases:
        raise ValueError("frame_aliases 不能为空")

    selected: list[EvidenceFrameRecord] = []
    for alias in frame_aliases:
        rec = parent.resolve_alias(alias)
        if rec is None:
            raise ValueError(f"父清单 {parent.manifest_id[:12]} 中不存在别名: {alias}")
        if rec in selected:
            continue
        selected.append(rec)

    bbox = _validate_bbox(crop_bbox, parent.width, parent.height)
    if bbox is None:  # pragma: no cover - `_validate_bbox` 已保证非 None
        raise ValueError("crop_bbox 不能为空")

    config_hash = _sha256_text(canonical_json({
        "schema_version": SCHEMA_VERSION,
        "kind": "crop",
        "video_sha256": parent.video_sha256,
        "parent_manifest_id": parent.manifest_id,
        "frame_ids": [r.frame_id for r in selected],
        "crop_bbox": bbox,
        "max_edge": int(max_edge),
        "time_offset_s": float(time_offset_s),
    }))
    manifest_dir = out_dir / config_hash[:16]
    cached_file = manifest_dir / "manifest.json"
    if cached_file.exists():
        try:
            cached = load_evidence_manifest(cached_file)
        except Exception:  # noqa: BLE001
            cached = None
        if cached is not None and cached.config_hash == config_hash and _frames_verified(manifest_dir, cached):
            return cached

    tb_num, tb_den = parent.time_base_num, parent.time_base_den
    tb = Fraction(tb_num, tb_den)
    pts_list = [rec.source_pts for rec in selected]
    first_rel_s = float(Fraction(min(pts_list) - parent.origin_pts, 1) * tb)
    last_rel_s = float(Fraction(max(pts_list) - parent.origin_pts, 1) * tb)
    clip_start = max(0.0, first_rel_s - 0.002)
    clip_end = last_rel_s + 0.5

    select_expr = "+".join(f"eq(pts,{p})" for p in sorted(set(pts_list)))
    files, info = _extract_graphics(
        video=video,
        out_dir=manifest_dir,
        clip_start=clip_start,
        clip_end=max(clip_end, clip_start + _CLIP_MIN_SPAN_S),
        select_expr=select_expr,
        max_edge=max_edge,
        max_frames=len(pts_list),
        crop_bbox=bbox,
    )

    by_pts: dict[int, Path] = {}
    for p, (parsed_pts, _parsed_t) in zip(files, info):
        if parsed_pts is None or parsed_pts in by_pts:
            p.unlink(missing_ok=True)
            continue
        by_pts[parsed_pts] = p

    records: list[EvidenceFrameRecord] = []
    warnings: list[str] = []
    for rec in selected:
        p = by_pts.get(rec.source_pts)
        if p is None:
            warnings.append(f"未能按 PTS {rec.source_pts} 取到裁剪帧（别名 {rec.alias}）")
            continue
        alias = f"F{len(records) + 1:03d}"
        records.append(EvidenceFrameRecord(
            frame_id=_frame_id(parent.video_sha256, rec.source_pts, bbox),
            alias=alias,
            ordinal=len(records) + 1,
            source_pts=rec.source_pts,
            time_base_num=tb_num,
            time_base_den=tb_den,
            source_ms=rec.source_ms,
            image_sha256=sha256_file(p),
            rel_path=p.name,
            source_bbox=bbox,
            parent_frame_id=rec.frame_id,
        ))

    gaps_ms: list[int] = []
    threshold = math.ceil(1500 / (parent.requested_fps or 8.0))
    for prev, cur in zip(records, records[1:]):
        gap = cur.source_ms - prev.source_ms
        if gap > threshold:
            gaps_ms.append(int(gap))
    if not records:
        warnings.append("裁剪清单为空")

    manifest = EvidenceManifest(
        schema_version=SCHEMA_VERSION,
        manifest_id="",
        config_hash=config_hash,
        video_sha256=parent.video_sha256,
        decoder_version=parent.decoder_version,
        width=bbox[2],
        height=bbox[3],
        time_base_num=tb_num,
        time_base_den=tb_den,
        origin_pts=parent.origin_pts,
        origin_seconds=parent.origin_seconds,
        start_ms=records[0].source_ms if records else parent.start_ms,
        end_ms=records[-1].source_ms if records else parent.end_ms,
        requested_fps=parent.requested_fps,
        effective_count=len(records),
        max_frames=len(pts_list),
        max_edge=int(max_edge),
        crop_bbox=bbox,
        time_offset_s=float(time_offset_s),
        frames=records,
        gaps_ms=gaps_ms,
        warnings=warnings,
        parent_manifest_id=parent.manifest_id,
    )
    manifest = manifest.model_copy(update={"manifest_id": _manifest_id(manifest)})
    (manifest_dir / "manifest.json").write_text(
        manifest.model_dump_json(indent=2), encoding="utf-8"
    )
    return manifest


# --------------------------------------------------------------------------------------
# 3. 剪辑时间映射（Edit Map）
# --------------------------------------------------------------------------------------
SegmentKind = Literal["intro", "live", "slow", "step", "freeze", "normal_replay", "transition", "outro"]


class EditMapSegment(BaseModel):
    """成品时间轴中的一段：源区间 → 成品区间 + 变速倍率（freeze 为 0.0）。"""

    model_config = ConfigDict(extra="forbid")

    seg_id: str
    kind: SegmentKind
    source_start_ms: int
    source_end_ms: int
    output_start_ms: int
    output_end_ms: int
    speed: float

    @model_validator(mode="after")
    def _validate(self) -> "EditMapSegment":
        if self.output_end_ms <= self.output_start_ms:
            raise ValueError("要求 output_end_ms > output_start_ms")
        if self.output_start_ms < 0:
            raise ValueError("output_start_ms 不能为负")
        if self.source_end_ms < self.source_start_ms:
            raise ValueError("要求 source_end_ms >= source_start_ms")
        if self.source_start_ms < 0:
            raise ValueError("source_start_ms 不能为负")
        if self.kind not in ("freeze", "transition") and not (self.speed > 0):
            raise ValueError(f"{self.kind} 段的速度必须为正: {self.speed}")
        if self.speed < 0:
            raise ValueError("speed 不能为负")
        return self


class EditMap(BaseModel):
    """成品剪辑时间映射：支持源时间 ↔ 成品时间双向换算（原速 / 慢放 / 逐帧步进 / 定格）。"""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = SCHEMA_VERSION
    round_number: int
    total_output_ms: int
    segments: list[EditMapSegment] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate(self) -> "EditMap":
        if self.total_output_ms < 0:
            raise ValueError("total_output_ms 不能为负")
        for seg in self.segments:
            if seg.output_end_ms > self.total_output_ms:
                raise ValueError(
                    f"段 {seg.seg_id} 超出 total_output_ms: {seg.output_end_ms} > {self.total_output_ms}"
                )
        return self

    def segment_by_id(self, seg_id: str) -> EditMapSegment | None:
        """按 seg_id 取段（便于核对某个成品位置落在哪一段）。"""
        for seg in self.segments:
            if seg.seg_id == seg_id:
                return seg
        return None


def _segment_is_point(seg: EditMapSegment) -> bool:
    return seg.kind in ("freeze", "transition") or seg.source_end_ms == seg.source_start_ms


def map_source_to_output_ms(
    edit_map: EditMap, source_ms: int, *, prefer_kind: str | None = None
) -> list[int]:
    """源时间 → 所有对应成品时间（同一动作可能同时出现在原速与慢放/定格回放里）。"""
    hits: list[int] = []
    for seg in edit_map.segments:
        if prefer_kind is not None and seg.kind != prefer_kind:
            continue
        if prefer_kind is None and seg.kind == "transition":
            continue
        point = _segment_is_point(seg)
        if point:
            tol = FREEZE_TOLERANCE_MS if seg.kind == "freeze" else 0
            if abs(source_ms - seg.source_start_ms) <= tol or (
                seg.source_end_ms != seg.source_start_ms
                and abs(source_ms - seg.source_end_ms) <= tol
            ):
                hits.append(int(seg.output_start_ms))
            continue
        if seg.source_start_ms <= source_ms <= seg.source_end_ms:
            ratio = Fraction(source_ms - seg.source_start_ms, seg.source_end_ms - seg.source_start_ms)
            out_span = seg.output_end_ms - seg.output_start_ms
            hits.append(int(round(float(seg.output_start_ms + ratio * out_span))))
    return sorted(set(hits))


def map_output_to_source_ms(
    edit_map: EditMap, output_ms: int
) -> tuple[int, EditMapSegment] | None:
    """成品时间 → (源时间, 所在段)；不在任何段内时返回 None。"""
    if output_ms < 0:
        return None
    for seg in edit_map.segments:
        if not (seg.output_start_ms <= output_ms < seg.output_end_ms):
            continue
        if _segment_is_point(seg):
            return int(seg.source_start_ms), seg
        ratio = Fraction(output_ms - seg.output_start_ms, seg.output_end_ms - seg.output_start_ms)
        src_span = seg.source_end_ms - seg.source_start_ms
        return int(round(float(seg.source_start_ms + ratio * src_span))), seg
    return None


def save_edit_map(edit_map: EditMap, path: Path) -> Path:
    """写入剪辑时间映射 JSON（UTF-8，缩进便于人工核对）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(edit_map.model_dump_json(indent=2), encoding="utf-8")
    return path


def load_edit_map(path: Path) -> EditMap:
    return EditMap.model_validate_json(Path(path).read_text(encoding="utf-8"))
