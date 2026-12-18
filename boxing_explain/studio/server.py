"""Boxing Studio HTTP 服务器（纯 Python 标准库 ThreadingHTTPServer）。

提供 JSON API、白名单受控 Range 媒体服务、以及基于子进程 CLI 的单回合串行作业调度器。
"""

from __future__ import annotations

import json
import mimetypes
import os
import re
import shlex
import subprocess
import sys
import tempfile
import threading
import uuid
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from pydantic import BaseModel, Field, ValidationError

from ..artifacts import model_fingerprint
from ..eval_v2 import compute_v2_bundle_hash, export_perception_to_eval_v2_case, save_v2_cases
from ..pipeline import FightPaths
from ..schemas import RoundAnalysis, RoundPerception
from .readers import (
    load_fight_dossier,
    load_round_commentary,
    load_round_inspection,
    load_round_perception_payload,
)
from .status import (
    StageId,
    build_round_detail,
    list_fights_summary,
    preview_analysis,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
_PKG_ROOT = str(Path(__file__).resolve().parents[2])
_ALLOWED_MEDIA_ROOTS = frozenset({"fights", "cache", "output"})
_ALLOWED_STATIC_EXTS = frozenset({".css", ".js", ".html", ".svg"})
_STATIC_CONTENT_TYPES = {
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".html": "text/html; charset=utf-8",
    ".svg": "image/svg+xml",
}


def _subprocess_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    existing = env.get("PYTHONPATH", "")
    parts = [p for p in existing.split(os.pathsep) if p]
    if _PKG_ROOT not in parts:
        env["PYTHONPATH"] = os.pathsep.join([_PKG_ROOT, *parts])
    return env
_ALLOWED_MEDIA_EXTS = frozenset({".mp4", ".mp3", ".wav", ".jpg", ".jpeg", ".png", ".json", ".vtt", ".log", ".txt", ".md"})
_RUNNABLE_STAGES = frozenset({"facts", "lint", "tts", "plan", "render", "audit"})
_VALID_LAYOUTS = frozenset({"landscape", "vertical"})
_SLUG_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")


class Job(BaseModel):
    id: str
    slug: str
    round: int
    stage: StageId
    stages: list[StageId] = Field(default_factory=list)
    current_stage: StageId | None = None
    layout: str
    argv: list[str]
    status: str  # running | succeeded | failed
    started_at: str
    ended_at: str | None = None
    exit_code: int | None = None
    log_path: str


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_slug(slug: str) -> str:
    if not slug or slug in (".", "..") or not _SLUG_RE.match(slug):
        raise ValueError(f"非法 slug: {slug!r}")
    return slug


def _safe_layout(layout: str | None) -> str:
    val = (layout or "landscape").strip()
    if val not in _VALID_LAYOUTS:
        raise ValueError(f"非法 layout: {val!r}")
    return val


def _resolve_media_path(root: Path, raw_rel: str) -> Path | None:
    """将 /media/<rel> 解析到受白名单限制的本地文件路径（允许缓存目录内合法符号链接）。"""
    rel = unquote(raw_rel).lstrip("/")
    if not rel or "\x00" in rel:
        return None
    parts = Path(rel).parts
    if not parts or parts[0] not in _ALLOWED_MEDIA_ROOTS:
        return None
    if any(p in ("", ".", "..") for p in parts):
        return None
    candidate = root.joinpath(*parts)
    if candidate.suffix.lower() not in _ALLOWED_MEDIA_EXTS:
        return None
    if not candidate.is_file():
        return None
    return candidate


def _resolve_static_path(raw_name: str) -> Path | None:
    """将 /static/<filename> 严格解析到 STATIC_DIR 内的扁平白名单文件，拒绝任何目录穿越。"""
    name = unquote(raw_name)
    if not name or "\x00" in name or "/" in name or "\\" in name or name in (".", ".."):
        return None
    if Path(name).name != name:
        return None
    candidate = STATIC_DIR / name
    if candidate.suffix.lower() not in _ALLOWED_STATIC_EXTS:
        return None
    try:
        resolved = candidate.resolve()
        static_root = STATIC_DIR.resolve()
    except OSError:
        return None
    if resolved.parent != static_root or not resolved.is_file():
        return None
    return resolved


def _parse_range_header(header: str, file_size: int) -> tuple[int, int] | None:
    """解析单个 HTTP Range 字节范围；返回 (start, end) 闭区间，无效返回 None。"""
    m = _RANGE_RE.match(header.strip())
    if not m or file_size <= 0:
        return None
    start_s, end_s = m.groups()
    if not start_s and not end_s:
        return None
    if not start_s:
        suffix = int(end_s)
        if suffix <= 0:
            return None
        start = max(0, file_size - suffix)
        end = file_size - 1
    else:
        start = int(start_s)
        end = int(end_s) if end_s else file_size - 1
        if start >= file_size:
            return None
        end = min(end, file_size - 1)
    if start > end:
        return None
    return start, end


class JobManager:
    """基于子进程 CLI 的单回合串行作业管理器。"""

    def __init__(self, root: Path, *, tts_python: str | None = None) -> None:
        self.root = root.resolve()
        self.tts_python = tts_python
        self._lock = threading.Lock()
        self._jobs: dict[str, Job] = {}
        self._active_by_round: dict[tuple[str, int], str] = {}

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def active_for(self, slug: str, round_num: int) -> Job | None:
        with self._lock:
            jid = self._active_by_round.get((slug, round_num))
            return self._jobs.get(jid) if jid else None

    def _build_stage_argv(
        self,
        slug: str,
        round_num: int,
        stage: str,
        *,
        layout: str,
        force: bool,
        asr_check: bool,
    ) -> list[str]:
        if stage == "tts" and self.tts_python:
            prefix = shlex.split(self.tts_python)
        else:
            prefix = [sys.executable]

        argv = [
            *prefix,
            "-m",
            "boxing_explain.cli",
            stage,
            slug,
            "--rounds",
            str(round_num),
            "--root",
            str(self.root),
        ]
        if stage in ("render", "audit"):
            argv.extend(["--layout", layout])
        if stage == "facts" or (stage == "tts" and force):
            argv.append("--force")
        if stage == "tts" and asr_check:
            argv.append("--asr-check")
        return argv

    def _run_stage(self, argv: list[str], log_fh: Any, env: dict[str, str]) -> int:
        proc = subprocess.Popen(
            argv,
            cwd=str(self.root),
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            env=env,
        )
        return proc.wait()

    def start(
        self,
        slug: str,
        round_num: int,
        stage: str | None = None,
        *,
        stages: list[str] | None = None,
        layout: str = "landscape",
        force: bool = False,
        asr_check: bool = False,
    ) -> tuple[Job, bool]:
        """启动单阶段或多阶段串行作业；若同回合已有运行中作业则返回 (existing_job, False)。"""
        stage_list: list[str]
        if stages is not None:
            if not isinstance(stages, list) or not stages:
                raise ValueError("stages 必须是非空阶段列表")
            stage_list = []
            for st in stages:
                if not isinstance(st, str) or st not in _RUNNABLE_STAGES:
                    raise ValueError(f"不支持从 Studio 运行阶段: {st!r}")
                stage_list.append(st)
        else:
            if not stage or stage not in _RUNNABLE_STAGES:
                raise ValueError(f"不支持从 Studio 运行阶段: {stage}")
            stage_list = [stage]

        _safe_slug(slug)
        layout = _safe_layout(layout)
        primary_stage = stage_list[0]

        with self._lock:
            prev_id = self._active_by_round.get((slug, round_num))
            if prev_id and self._jobs[prev_id].status == "running":
                return self._jobs[prev_id], False

            prefix_tag = primary_stage if len(stage_list) == 1 else "pipeline"
            job_id = f"{prefix_tag}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
            paths = FightPaths(slug=slug, root=self.root)
            log_dir = paths.round_cache(round_num) / "studio_jobs"
            log_dir.mkdir(parents=True, exist_ok=True)
            log_file = log_dir / f"{job_id}.log"

            first_argv = self._build_stage_argv(
                slug, round_num, primary_stage, layout=layout, force=force, asr_check=asr_check
            )

            rel_log = log_file.relative_to(self.root).as_posix()
            job = Job(
                id=job_id,
                slug=slug,
                round=round_num,
                stage=primary_stage,  # type: ignore[arg-type]
                stages=stage_list,  # type: ignore[arg-type]
                current_stage=primary_stage,  # type: ignore[arg-type]
                layout=layout,
                argv=first_argv,
                status="running",
                started_at=_now_iso(),
                log_path=rel_log,
            )
            self._jobs[job_id] = job
            self._active_by_round[(slug, round_num)] = job_id

        env = _subprocess_env()
        log_fh = log_file.open("wb")

        def _waiter() -> None:
            final_rc = 0
            try:
                for st in stage_list:
                    st_argv = self._build_stage_argv(
                        slug, round_num, st, layout=layout, force=force, asr_check=asr_check
                    )
                    with self._lock:
                        cur = self._jobs[job_id]
                        self._jobs[job_id] = cur.model_copy(
                            update={"current_stage": st, "argv": st_argv}
                        )
                    if len(stage_list) > 1:
                        log_fh.write(f"=== [studio] stage: {st} ===\n".encode("utf-8"))
                    log_fh.write(f"$ {' '.join(shlex.quote(a) for a in st_argv)}\n".encode("utf-8"))
                    log_fh.flush()
                    try:
                        rc = self._run_stage(st_argv, log_fh, env)
                    except Exception as exc:  # noqa: BLE001
                        log_fh.write(f"[studio] 启动子进程失败: {exc}\n".encode("utf-8"))
                        log_fh.flush()
                        final_rc = -1
                        break
                    final_rc = rc
                    if rc != 0:
                        break
            finally:
                log_fh.close()
            with self._lock:
                cur = self._jobs[job_id]
                self._jobs[job_id] = cur.model_copy(
                    update={
                        "status": "succeeded" if final_rc == 0 else "failed",
                        "exit_code": final_rc,
                        "ended_at": _now_iso(),
                    }
                )

        threading.Thread(target=_waiter, daemon=True).start()
        return job, True

    def read_log(self, job_id: str, offset: int = 0) -> tuple[str, int, int]:
        job = self.get(job_id)
        if job is None:
            return "", 0, 0
        log_file = self.root / job.log_path
        if not log_file.exists():
            return "", 0, 0
        size = log_file.stat().st_size
        off = max(0, min(offset, size))
        with log_file.open("rb") as fh:
            fh.seek(off)
            chunk = fh.read()
        return chunk.decode("utf-8", errors="replace"), off + len(chunk), size


class StudioContext:
    def __init__(self, root: Path, *, tts_python: str | None = None) -> None:
        self.root = root.resolve()
        self.tts_python = tts_python
        self.jobs = JobManager(self.root, tts_python=tts_python)
        self._write_locks: dict[tuple[str, int], threading.Lock] = {}
        self._write_locks_guard = threading.Lock()

    def round_lock(self, slug: str, round_num: int) -> threading.Lock:
        with self._write_locks_guard:
            lk = self._write_locks.get((slug, round_num))
            if lk is None:
                lk = threading.Lock()
                self._write_locks[(slug, round_num)] = lk
            return lk


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


class StudioHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], ctx: StudioContext) -> None:
        self.studio_ctx = ctx
        super().__init__(server_address, StudioRequestHandler)


class StudioRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    @property
    def ctx(self) -> StudioContext:
        return self.server.studio_ctx  # type: ignore[attr-defined]

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # 保持终端输出整洁
        return

    def _send_bytes(
        self,
        status: int,
        body: bytes,
        content_type: str,
        *,
        extra_headers: dict[str, str] | None = None,
        head_only: bool = False,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        if not head_only and body:
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def _send_json(self, status: int, payload: Any) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, body, "application/json; charset=utf-8")

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        raw = self.rfile.read(length) if length > 0 else b"{}"
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("请求体必须是 JSON 对象")
        return data

    def do_HEAD(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path.startswith("/media/"):
            self._serve_media(parsed.path[len("/media/") :], head_only=True)
            return
        if parsed.path.startswith("/static/"):
            self._serve_static(parsed.path[len("/static/") :], head_only=True)
            return
        self._send_bytes(HTTPStatus.NOT_FOUND, b"", "text/plain; charset=utf-8", head_only=True)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        try:
            if path == "/favicon.ico":
                self._send_bytes(HTTPStatus.NO_CONTENT, b"", "image/x-icon")
                return

            if path in ("/", "/index.html"):
                index_file = STATIC_DIR / "index.html"
                if not index_file.exists():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "index_missing"})
                    return
                self._send_bytes(HTTPStatus.OK, index_file.read_bytes(), "text/html; charset=utf-8")
                return

            if path.startswith("/static/"):
                self._serve_static(path[len("/static/") :], head_only=False)
                return

            if path.startswith("/media/"):
                self._serve_media(path[len("/media/") :], head_only=False)
                return

            if path == "/api/fights":
                layout = _safe_layout(qs.get("layout", ["landscape"])[0])
                fights = list_fights_summary(self.ctx.root, layout=layout)
                self._send_json(HTTPStatus.OK, {"fights": fights, "layout": layout})
                return

            m_dossier = re.match(r"^/api/fights/([^/]+)/dossier$", path)
            if m_dossier:
                slug = _safe_slug(unquote(m_dossier.group(1)))
                paths = FightPaths(slug=slug, root=self.ctx.root)
                if not paths.fight_dir.exists():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "fight_not_found"})
                    return
                self._send_json(HTTPStatus.OK, load_fight_dossier(paths))
                return

            m_comm = re.match(r"^/api/fights/([^/]+)/rounds/(\d+)/commentary$", path)
            if m_comm:
                slug = _safe_slug(unquote(m_comm.group(1)))
                round_num = int(m_comm.group(2))
                paths = FightPaths(slug=slug, root=self.ctx.root)
                if not paths.fight_dir.exists():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "fight_not_found"})
                    return
                self._send_json(HTTPStatus.OK, load_round_commentary(paths, round_num))
                return

            m_insp = re.match(r"^/api/fights/([^/]+)/rounds/(\d+)/inspection$", path)
            if m_insp:
                slug = _safe_slug(unquote(m_insp.group(1)))
                round_num = int(m_insp.group(2))
                paths = FightPaths(slug=slug, root=self.ctx.root)
                if not paths.fight_dir.exists():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "fight_not_found"})
                    return
                self._send_json(HTTPStatus.OK, load_round_inspection(paths, round_num))
                return

            m_perc = re.match(r"^/api/fights/([^/]+)/rounds/(\d+)/perception$", path)
            if m_perc:
                slug = _safe_slug(unquote(m_perc.group(1)))
                round_num = int(m_perc.group(2))
                paths = FightPaths(slug=slug, root=self.ctx.root)
                if not paths.fight_dir.exists():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "fight_not_found"})
                    return
                self._send_json(HTTPStatus.OK, load_round_perception_payload(paths, round_num))
                return

            m_round = re.match(r"^/api/fights/([^/]+)/rounds/(\d+)$", path)
            if m_round:
                slug = _safe_slug(unquote(m_round.group(1)))
                round_num = int(m_round.group(2))
                layout = _safe_layout(qs.get("layout", ["landscape"])[0])
                paths = FightPaths(slug=slug, root=self.ctx.root)
                if not paths.fight_dir.exists():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "fight_not_found"})
                    return
                detail = build_round_detail(paths, round_num, layout=layout)
                active_job = self.ctx.jobs.active_for(slug, round_num)
                detail["active_job"] = active_job.model_dump(mode="json") if active_job else None
                self._send_json(HTTPStatus.OK, detail)
                return

            m_job = re.match(r"^/api/jobs/([^/]+)$", path)
            if m_job:
                job_id = unquote(m_job.group(1))
                job = self.ctx.jobs.get(job_id)
                if job is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "job_not_found"})
                    return
                offset = int(qs.get("offset", ["0"])[0] or "0")
                chunk, next_offset, total_size = self.ctx.jobs.read_log(job_id, offset=offset)
                payload = job.model_dump(mode="json")
                payload.update({"log_chunk": chunk, "next_offset": next_offset, "log_size": total_size})
                self._send_json(HTTPStatus.OK, payload)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found", "path": path})
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "bad_request", "message": str(exc)})
        except Exception as exc:  # noqa: BLE001
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "internal_error", "message": str(exc)})

    def do_PUT(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        qs = parse_qs(parsed.query)
        m_perc = re.match(r"^/api/fights/([^/]+)/rounds/(\d+)/perception$", parsed.path)
        if m_perc:
            try:
                slug = _safe_slug(unquote(m_perc.group(1)))
                round_num = int(m_perc.group(2))
                body = self._read_json_body()
                raw_perc = body.get("perception") if isinstance(body.get("perception"), dict) else body
                try:
                    validated_p = RoundPerception.model_validate(raw_perc)
                except ValidationError as exc:
                    self._send_json(
                        HTTPStatus.UNPROCESSABLE_ENTITY,
                        {"error": "validation_error", "message": "perception.json 校验失败", "details": exc.errors()},
                    )
                    return
                paths = FightPaths(slug=slug, root=self.ctx.root)
                pp = paths.round_perception(round_num)
                with self.ctx.round_lock(slug, round_num):
                    _atomic_write_text(pp, validated_p.model_dump_json(indent=2) + "\n")
                self._send_json(HTTPStatus.OK, load_round_perception_payload(paths, round_num))
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "bad_request", "message": str(exc)})
            except Exception as exc:  # noqa: BLE001
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "internal_error", "message": str(exc)})
            return

        m_ana = re.match(r"^/api/fights/([^/]+)/rounds/(\d+)/analysis$", parsed.path)
        if not m_ana:
            m_exp = re.match(r"^/api/fights/([^/]+)/rounds/(\d+)/perception/export-eval$", parsed.path)
            if m_exp:
                slug = _safe_slug(unquote(m_exp.group(1)))
                round_num = int(m_exp.group(2))
                body = self._read_json_body() if int(self.headers.get("Content-Length") or "0") > 0 else {}
                split = "test" if body.get("split") == "test" else "dev"
                only_verified = bool(body.get("only_verified", False))
                paths = FightPaths(slug=slug, root=self.ctx.root)
                pp = paths.round_perception(round_num)
                if not pp.is_file():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "perception_not_found"})
                    return
                perc = RoundPerception.model_validate_json(pp.read_text(encoding="utf-8"))
                case = export_perception_to_eval_v2_case(
                    perc, fight_slug=slug, split=split, only_verified=only_verified
                )
                out_path = self.ctx.root / "eval" / "datasets" / "v2" / f"{slug}_r{round_num:02d}_{split}.jsonl"
                save_v2_cases([case], out_path)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "path": str(out_path.relative_to(self.ctx.root)),
                        "case_id": case.case_id,
                        "num_events": len(case.events),
                        "bundle_hash": compute_v2_bundle_hash([case]),
                    },
                )
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"})
            return
        try:
            slug = _safe_slug(unquote(m_ana.group(1)))
            round_num = int(m_ana.group(2))
            layout = _safe_layout(qs.get("layout", ["landscape"])[0])
            body = self._read_json_body()
            raw_analysis = body.get("analysis")
            if not isinstance(raw_analysis, dict):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "missing_analysis", "message": "缺少 analysis 字段"})
                return
            expected_sha = body.get("expected_sha256")
            if expected_sha is None:
                expected_sha = body.get("analysis_sha256")

            try:
                validated = RoundAnalysis.model_validate(raw_analysis)
            except ValidationError as exc:
                self._send_json(
                    HTTPStatus.UNPROCESSABLE_ENTITY,
                    {"error": "validation_error", "message": "analysis.json 校验失败", "details": exc.errors()},
                )
                return

            paths = FightPaths(slug=slug, root=self.ctx.root)
            ap = paths.round_analysis(round_num)

            with self.ctx.round_lock(slug, round_num):
                current_sha: str | None = None
                if ap.exists():
                    try:
                        current_obj = RoundAnalysis.model_validate_json(ap.read_text(encoding="utf-8"))
                        current_sha = model_fingerprint(current_obj)
                    except Exception:  # noqa: BLE001
                        current_sha = "__corrupt__"
                if current_sha != expected_sha:
                    self._send_json(
                        HTTPStatus.CONFLICT,
                        {
                            "error": "conflict",
                            "message": "磁盘上的 analysis.json 在打开后已被修改，为避免覆盖已拒绝保存，请刷新页面后重试。",
                            "expected_sha256": expected_sha,
                            "current_sha256": current_sha,
                        },
                    )
                    return

                _atomic_write_text(ap, validated.model_dump_json(indent=2) + "\n")

            detail = build_round_detail(paths, round_num, layout=layout)
            active_job = self.ctx.jobs.active_for(slug, round_num)
            detail["active_job"] = active_job.model_dump(mode="json") if active_job else None
            self._send_json(HTTPStatus.OK, detail)
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "bad_request", "message": str(exc)})
        except Exception as exc:  # noqa: BLE001
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "internal_error", "message": str(exc)})

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        qs = parse_qs(parsed.query)
        try:
            m_prev = re.match(r"^/api/fights/([^/]+)/rounds/(\d+)/preview$", parsed.path)
            if m_prev:
                slug = _safe_slug(unquote(m_prev.group(1)))
                round_num = int(m_prev.group(2))
                layout = _safe_layout(qs.get("layout", ["landscape"])[0])
                body = self._read_json_body()
                raw_analysis = body.get("analysis") if isinstance(body.get("analysis"), dict) else body
                try:
                    draft = RoundAnalysis.model_validate(raw_analysis)
                except ValidationError as exc:
                    self._send_json(
                        HTTPStatus.UNPROCESSABLE_ENTITY,
                        {"error": "validation_error", "message": "草稿 analysis 校验失败", "details": exc.errors()},
                    )
                    return
                paths = FightPaths(slug=slug, root=self.ctx.root)
                self._send_json(HTTPStatus.OK, preview_analysis(paths, round_num, draft, layout=layout))
                return

            if parsed.path == "/api/jobs":
                body = self._read_json_body()
                slug = _safe_slug(str(body.get("slug", "")))
                round_num = int(body["round"])
                raw_stages = body.get("stages")
                raw_stage = body.get("stage")
                layout = _safe_layout(body.get("layout", "landscape"))
                force = bool(body.get("force", False))
                asr_check = bool(body.get("asr_check", False))
                if raw_stages is not None:
                    job, started = self.ctx.jobs.start(
                        slug,
                        round_num,
                        stages=raw_stages,
                        layout=layout,
                        force=force,
                        asr_check=asr_check,
                    )
                else:
                    job, started = self.ctx.jobs.start(
                        slug,
                        round_num,
                        str(raw_stage or ""),
                        layout=layout,
                        force=force,
                        asr_check=asr_check,
                    )
                if not started:
                    running_label = job.current_stage or job.stage
                    self._send_json(
                        HTTPStatus.CONFLICT,
                        {
                            "error": "job_running",
                            "message": f"第 {round_num} 回合已有正在运行的作业（{running_label}）",
                            "job": job.model_dump(mode="json"),
                        },
                    )
                    return
                self._send_json(HTTPStatus.ACCEPTED, job.model_dump(mode="json"))
                return

            m_rev = re.match(r"^/api/fights/([^/]+)/rounds/(\d+)/review$", parsed.path)
            if m_rev:
                slug = _safe_slug(unquote(m_rev.group(1)))
                round_num = int(m_rev.group(2))
                body = self._read_json_body()
                layout = _safe_layout(body.get("layout") or qs.get("layout", ["landscape"])[0])
                reviewer = str(body.get("reviewer") or "").strip()
                audio_listened = bool(body.get("audio_listened", False))
                visual_reviewed = bool(body.get("visual_reviewed", False))
                if not reviewer or not (audio_listened or visual_reviewed):
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "invalid_review", "message": "请填写审核者并至少勾选一项实听/目检"},
                    )
                    return
                cmd = [
                    sys.executable,
                    "-m",
                    "boxing_explain.cli",
                    "review",
                    slug,
                    "--rounds",
                    str(round_num),
                    "--root",
                    str(self.ctx.root),
                    "--layout",
                    layout,
                    "--reviewer",
                    reviewer,
                ]
                if audio_listened:
                    cmd.append("--audio-listened")
                if visual_reviewed:
                    cmd.append("--visual-reviewed")
                proc = subprocess.run(cmd, cwd=str(self.ctx.root), capture_output=True, text=True, env=_subprocess_env())
                paths = FightPaths(slug=slug, root=self.ctx.root)
                detail = build_round_detail(paths, round_num, layout=layout)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": proc.returncode == 0,
                        "exit_code": proc.returncode,
                        "output": (proc.stdout + proc.stderr).strip(),
                        "detail": detail,
                    },
                )
                return

            m_exp = re.match(r"^/api/fights/([^/]+)/rounds/(\d+)/perception/export-eval$", parsed.path)
            if m_exp:
                slug = _safe_slug(unquote(m_exp.group(1)))
                round_num = int(m_exp.group(2))
                body = self._read_json_body() if int(self.headers.get("Content-Length") or "0") > 0 else {}
                split = "test" if body.get("split") == "test" else "dev"
                only_verified = bool(body.get("only_verified", False))
                paths = FightPaths(slug=slug, root=self.ctx.root)
                pp = paths.round_perception(round_num)
                if not pp.is_file():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "perception_not_found"})
                    return
                perc = RoundPerception.model_validate_json(pp.read_text(encoding="utf-8"))
                case = export_perception_to_eval_v2_case(
                    perc, fight_slug=slug, split=split, only_verified=only_verified
                )
                out_path = self.ctx.root / "eval" / "datasets" / "v2" / f"{slug}_r{round_num:02d}_{split}.jsonl"
                save_v2_cases([case], out_path)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "path": str(out_path.relative_to(self.ctx.root)),
                        "case_id": case.case_id,
                        "num_events": len(case.events),
                        "bundle_hash": compute_v2_bundle_hash([case]),
                    },
                )
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"})
        except (KeyError, ValueError, json.JSONDecodeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "bad_request", "message": str(exc)})
        except Exception as exc:  # noqa: BLE001
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "internal_error", "message": str(exc)})

    def _serve_static(self, raw_name: str, *, head_only: bool) -> None:
        target = _resolve_static_path(raw_name)
        if target is None:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "static_not_found"})
            return
        ctype = _STATIC_CONTENT_TYPES.get(target.suffix.lower(), "application/octet-stream")
        self._send_bytes(HTTPStatus.OK, target.read_bytes(), ctype, head_only=head_only)

    def _serve_media(self, raw_rel: str, *, head_only: bool) -> None:
        target = _resolve_media_path(self.ctx.root, raw_rel)
        if target is None:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "media_not_found"})
            return

        file_size = target.stat().st_size
        if target.suffix.lower() == ".md":
            ctype = "text/markdown; charset=utf-8"
        else:
            ctype, _ = mimetypes.guess_type(str(target))
            if not ctype:
                ctype = "application/octet-stream"

        range_hdr = self.headers.get("Range")
        if range_hdr:
            parsed_range = _parse_range_header(range_hdr, file_size)
            if parsed_range is None:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{file_size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            start, end = parsed_range
            length = end - start + 1
            self.send_response(HTTPStatus.PARTIAL_CONTENT)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
            self.send_header("Content-Length", str(length))
            self.end_headers()
            if head_only:
                return
            self._stream_file(target, start, length)
            return

        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(file_size))
        self.end_headers()
        if head_only:
            return
        self._stream_file(target, 0, file_size)

    def _stream_file(self, path: Path, offset: int, length: int, chunk_size: int = 65536) -> None:
        remaining = length
        try:
            with path.open("rb") as fh:
                if offset:
                    fh.seek(offset)
                while remaining > 0:
                    data = fh.read(min(chunk_size, remaining))
                    if not data:
                        break
                    self.wfile.write(data)
                    remaining -= len(data)
        except (BrokenPipeError, ConnectionResetError):
            pass


def create_server(
    root: Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    tts_python: str | None = None,
) -> StudioHTTPServer:
    ctx = StudioContext(root=root, tts_python=tts_python)
    return StudioHTTPServer((host, port), ctx)


def serve_studio(
    root: Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    tts_python: str | None = None,
) -> None:
    srv = create_server(root, host=host, port=port, tts_python=tts_python)
    actual_host, actual_port = srv.server_address[:2]
    print(f"Boxing Studio 已启动: http://{actual_host}:{actual_port}  (root={root.resolve()})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nBoxing Studio 已停止。", flush=True)
    finally:
        srv.server_close()
