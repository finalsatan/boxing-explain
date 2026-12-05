"""多模型统一视觉适配层：Fake / Claude / Gemini REST / 本地 Qwen3-VL OpenAI 兼容端点。

对应设计文档 5.1–5.3、13.3 节：

* 统一 ``analyze_structured(req, schema)`` 接口与 ``VisionResult`` 返回体；
* ``BudgetLedger``：调用前硬预算预留，任一上限不足直接抛 ``BudgetExceededError``，绝不超发；
  缓存命中只记 ``cache_hits`` 不扣 API 预算；超时/未知用量按保守预留结算并记 ``usage_unknown``；
* ``compute_cache_key``：由模型/阶段/manifest/图片哈希/prompt 哈希/Schema 哈希/解码参数得到的
  确定性 SHA-256，可落盘复用；
* HTTP 一律走标准库 ``urllib.request``，并可注入 ``http_post`` 便于零网络单测；
  Claude 的 ``anthropic`` 为**延迟导入**，不做硬依赖。
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import socket
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Generic, Literal, TypeVar

from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, ValidationError

T = TypeVar("T", bound=BaseModel)

__all__ = [
    "BudgetExceededError",
    "BudgetLedger",
    "CapabilityUnsupportedError",
    "ClaudeVisionAdapter",
    "FakeVisionModel",
    "GeminiVisionAdapter",
    "ImageInput",
    "ModelCapabilities",
    "QwenOpenAIVisionAdapter",
    "Reservation",
    "Usage",
    "VisionCallError",
    "VisionError",
    "VisionFormatError",
    "VisionRequest",
    "VisionResult",
    "build_frame_table",
    "chunk_images_deterministically",
    "compute_cache_key",
    "create_vision_model",
    "default_http_post",
    "sanitize_json_schema",
]


# ---------------------------------------------------------------- 错误类型


class VisionError(RuntimeError):
    """适配层统一错误基类（可被上层归一化成 {code, retryable, message}）。"""


class BudgetExceededError(VisionError):
    """预算硬上限不足：不发请求。"""


class CapabilityUnsupportedError(VisionError):
    """模型能力不足（图片数/输入体积/多图支持），绝不静默丢帧。"""


class VisionCallError(VisionError):
    """调用失败（网络/超时/供应商拒绝）。"""


class VisionFormatError(VisionError):
    """模型输出不是合法 JSON 或不符合 Schema（允许 1 次修复重试）。"""


# ---------------------------------------------------------------- 核心数据结构


class ModelCapabilities(BaseModel):
    model_config = ConfigDict(extra="forbid")

    multi_image: bool = True
    native_video: bool = False
    structured_output: bool = True
    max_images: int = Field(default=64, ge=1)
    max_input_bytes: int = Field(default=20_000_000, ge=1)


class Usage(BaseModel):
    """用量记录。缺计费/超时使用 ``usage_unknown=True``，绝不伪造精确费用。"""

    model_config = ConfigDict(extra="forbid")

    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    cost_usd_micros: int | None = Field(default=None, ge=0)
    estimated: bool = True
    usage_unknown: bool = False

    @property
    def total_tokens(self) -> int | None:
        if self.input_tokens is None and self.output_tokens is None:
            return None
        return (self.input_tokens or 0) + (self.output_tokens or 0)


class ImageInput(BaseModel):
    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    alias: str = Field(min_length=1)
    image: Image.Image
    source_ms: int | None = Field(default=None, ge=0)
    sha256: str | None = None


class VisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(min_length=1)
    stage: str = Field(min_length=1)
    system_prompt: str
    user_text: str
    images: list[ImageInput] = Field(default_factory=list)
    manifest_id: str | None = None
    max_output_tokens: int = Field(default=4096, ge=1)
    effort: Literal["low", "medium", "high"] = "high"
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)


class VisionResult(BaseModel, Generic[T]):
    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    parsed: T
    model_id: str
    provider_request_id: str | None = None
    usage: Usage = Field(default_factory=Usage)
    cached: bool = False
    cache_key: str


# ---------------------------------------------------------------- 预算账本（13.3）


@dataclass(frozen=True)
class Reservation:
    """一次调用前锁定的保守预留。"""

    calls: int = 1
    frames: int = 0
    tokens: int = 0


class BudgetLedger(BaseModel):
    """Run 级预算账本：call / frame / token 三档硬上限 + unknown usage 计数。"""

    model_config = ConfigDict(extra="forbid")

    max_model_calls: int = Field(default=120, ge=0)
    max_submitted_frames: int = Field(default=6000, ge=0)
    max_total_tokens: int = Field(default=2_000_000, ge=0)

    calls_used: int = Field(default=0, ge=0)
    frames_submitted: int = Field(default=0, ge=0)
    tokens_used: int = Field(default=0, ge=0)
    unknown_usage_calls: int = Field(default=0, ge=0)
    cache_hits: int = Field(default=0, ge=0)

    @property
    def remaining_calls(self) -> int:
        return max(0, self.max_model_calls - self.calls_used)

    @property
    def remaining_frames(self) -> int:
        return max(0, self.max_submitted_frames - self.frames_submitted)

    @property
    def remaining_tokens(self) -> int:
        return max(0, self.max_total_tokens - self.tokens_used)

    def check_and_reserve(self, num_frames: int, est_tokens: int) -> Reservation:
        """调用前预留；任何一项不足立即抛错（事务语义：要么全预留要么不预留）。"""

        if num_frames < 0:
            raise ValueError("num_frames 不得为负")
        if est_tokens < 0:
            raise ValueError("est_tokens 不得为负")
        if self.calls_used + 1 > self.max_model_calls:
            raise BudgetExceededError(
                f"模型调用预算耗尽：已用 {self.calls_used}/{self.max_model_calls} 次"
            )
        if self.frames_submitted + num_frames > self.max_submitted_frames:
            raise BudgetExceededError(
                f"提交帧预算不足：已用 {self.frames_submitted}/{self.max_submitted_frames} 帧，"
                f"本次需要 {num_frames} 帧"
            )
        if self.tokens_used + est_tokens > self.max_total_tokens:
            raise BudgetExceededError(
                f"token 预算不足：已用 {self.tokens_used}/{self.max_total_tokens}，"
                f"本次预留 {est_tokens}"
            )
        self.calls_used += 1
        self.frames_submitted += num_frames
        self.tokens_used += est_tokens
        return Reservation(calls=1, frames=num_frames, tokens=est_tokens)

    def settle(self, reservation: Reservation, usage: Usage) -> None:
        """按实际用量结算；usage 未知时保留保守预留并记 ``usage_unknown``。"""

        if usage.usage_unknown or usage.total_tokens is None:
            self.unknown_usage_calls += 1
            return
        self.tokens_used = max(0, self.tokens_used - reservation.tokens + usage.total_tokens)

    def record_cache_hit(self) -> None:
        self.cache_hits += 1


# ---------------------------------------------------------------- 缓存与编码工具

_JPEG_QUALITY = 85


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_text(text: str) -> str:
    return _sha256_bytes(text.encode("utf-8"))


def encode_jpeg(img: Image.Image, quality: int = _JPEG_QUALITY) -> bytes:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _image_sha256(img: Image.Image) -> str:
    return _sha256_bytes(encode_jpeg(img))


def build_frame_table(images: Sequence[ImageInput]) -> str:
    """生成有序 F 别名时间表；模型只能引用这里出现过的别名。"""

    lines = ["# 输入帧时间表（源时间轴毫秒，按提交顺序；引用帧只能用下列 F 别名）"]
    for idx, image in enumerate(images, start=1):
        ms = "unknown" if image.source_ms is None else str(image.source_ms)
        lines.append(f"{idx}. {image.alias} @ source_ms={ms}")
    return "\n".join(lines)


def _cache_key(
    model_id: str,
    req: VisionRequest,
    schema: type[BaseModel],
    image_hashes: Sequence[str],
) -> str:
    payload = {
        "model_id": model_id,
        "stage": req.stage,
        "manifest_id": req.manifest_id,
        "images": list(image_hashes),
        "system_prompt_sha256": _sha256_text(req.system_prompt),
        "user_text_sha256": _sha256_text(req.user_text),
        "schema_sha256": _sha256_text(
            json.dumps(schema.model_json_schema(), sort_keys=True, ensure_ascii=False)
        ),
        "temperature": req.temperature,
        "effort": req.effort,
    }
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return _sha256_bytes(canonical.encode("utf-8"))


def compute_cache_key(model_id: str, req: VisionRequest, schema: type[BaseModel]) -> str:
    """确定性缓存键：同样的模型/输入/提示词/Schema/解码参数 → 同一个键。"""

    hashes = [image.sha256 or _image_sha256(image.image) for image in req.images]
    return _cache_key(model_id, req, schema, hashes)


def chunk_images_deterministically(
    images: Sequence[ImageInput], max_images: int, overlap: int = 4
) -> list[list[ImageInput]]:
    """能力不足时确定性分片并保留重叠，绝不静默丢帧。"""

    if max_images < 1:
        raise ValueError("max_images 必须 >= 1")
    if overlap < 0:
        raise ValueError("overlap 不得为负")
    if not images:
        return []
    step = max(1, max_images - overlap)
    chunks: list[list[ImageInput]] = []
    start = 0
    while start < len(images):
        chunk = list(images[start : start + max_images])
        chunks.append(chunk)
        if start + max_images >= len(images):
            break
        start += step
    return chunks


# ---------------------------------------------------------------- JSON Schema 清理

_GEMINI_UNSUPPORTED_KEYS = frozenset(
    {"$defs", "definitions", "additionalProperties", "$schema", "title", "default"}
)


def sanitize_json_schema(
    schema: Mapping[str, Any] | type[BaseModel],
    *,
    max_depth: int = 12,
) -> dict[str, Any]:
    """把 Pydantic Schema 清理成 Gemini / vLLM 更容易接受的子集。

    内联 ``$ref``、丢弃 ``$defs``/``additionalProperties``/``title``/``default``，
    把固定长度 tuple（``prefixItems``）降级为普通数组。清理只影响「提示强度」，
    真实校验仍然由 ``schema.model_validate_json`` 在返回后完成。
    """

    if isinstance(schema, type):
        raw: dict[str, Any] = schema.model_json_schema()
    else:
        raw = dict(schema)

    defs = dict(raw.get("$defs") or raw.get("definitions") or {})

    def resolve(node: Any, depth: int) -> Any:
        if depth > max_depth:
            return {}
        if isinstance(node, list):
            return [resolve(item, depth + 1) for item in node]
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            ref = node["$ref"]
            name = ref.rsplit("/", 1)[-1]
            target = defs.get(name)
            if target is None:
                return resolve({k: v for k, v in node.items() if k != "$ref"}, depth + 1)
            return resolve(target, depth + 1)
        out: dict[str, Any] = {}
        for key, value in node.items():
            if key in _GEMINI_UNSUPPORTED_KEYS:
                continue
            if key == "prefixItems":
                out["items"] = resolve(value[0], depth + 1) if value else {}
                continue
            if key == "anyOf":
                branches = [resolve(item, depth + 1) for item in value]
                non_null = [b for b in branches if b.get("type") != "null"]
                nullable = len(non_null) != len(branches)
                if len(non_null) == 1:
                    merged = dict(non_null[0])
                    if nullable:
                        merged["nullable"] = True
                    out.update(merged)
                    continue
                out["anyOf"] = non_null
                if nullable:
                    out["nullable"] = True
                continue
            out[key] = resolve(value, depth + 1)
        return out

    cleaned = resolve(raw, 0)
    cleaned.setdefault("type", "object")
    return cleaned


def _prompt_text(prep: "_PreparedRequest", repair_note: str | None) -> str:
    blocks = [prep.req.user_text, prep.frame_table]
    if repair_note:
        blocks.append(
            "上一次输出未通过校验，原因如下：\n"
            f"{repair_note}\n"
            "请只输出符合 JSON Schema 的单个 JSON 对象，不要代码围栏、不要解释文字。"
        )
    return "\n\n".join(block for block in blocks if block)


# ---------------------------------------------------------------- 传输层


def default_http_post(
    url: str,
    headers: Mapping[str, str],
    payload: Mapping[str, Any],
    *,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    """标准库 POST，返回解析后的 JSON dict。"""

    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json", **headers}, method="POST"
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            body = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:  # 4xx/5xx：归一化为调用错误（不盲目重试）
        detail = exc.read().decode("utf-8", errors="replace")[:800]
        raise VisionCallError(f"HTTP {exc.code} 调用失败：{detail}") from exc
    try:
        return json.loads(body)
    except json.JSONDecodeError as exc:
        raise VisionCallError(f"响应不是合法 JSON：{body[:800]}") from exc


def _is_timeout(exc: BaseException) -> bool:
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return True
    if isinstance(exc, urllib.error.URLError):
        reason = getattr(exc, "reason", None)
        return isinstance(reason, (TimeoutError, socket.timeout)) or "timed out" in str(reason).lower()
    return "timeout" in type(exc).__name__.lower() or "timed out" in str(exc).lower()


# ---------------------------------------------------------------- 内部数据结构


@dataclass
class ModelReply:
    """适配器原始返回的统一中间态。"""

    parsed: Any | None = None
    text: str | None = None
    usage: Usage = field(default_factory=Usage)
    provider_request_id: str | None = None
    stop_reason: str | None = None


@dataclass
class _PreparedRequest:
    req: VisionRequest
    schema: type[BaseModel]
    image_b64: list[str]
    image_hashes: list[str]
    total_bytes: int
    cache_key: str
    frame_table: str


def _strip_code_fence(text: str) -> str:
    stripped = text.strip()
    if not stripped.startswith("```"):
        return stripped
    lines = stripped.splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip().startswith("```"):
        lines = lines[:-1]
    return "\n".join(lines).strip()


# ---------------------------------------------------------------- 适配器基类


class StructuredVisionModel:
    """统一适配层：能力检查 → 缓存 → 预算预留 → 调用 → 严格校验 → 结算。"""

    adapter_name = "base"
    max_repair_attempts = 1

    def __init__(
        self,
        *,
        model_id: str,
        cache_dir: Path | str | None = None,
        budget: BudgetLedger | None = None,
        capabilities: ModelCapabilities | None = None,
    ) -> None:
        self.model_id = model_id
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.ledger = budget if budget is not None else BudgetLedger()
        self.capabilities = capabilities if capabilities is not None else ModelCapabilities()
        self.call_count = 0
        self.requests: list[VisionRequest] = []
        self.repair_notes: list[str | None] = []

    # -------- 子类需实现
    def _request(self, prep: _PreparedRequest, repair_note: str | None) -> ModelReply:
        raise NotImplementedError

    # -------- 能力 & 准备
    def _check_capabilities(self, req: VisionRequest) -> None:
        if len(req.images) > self.capabilities.max_images:
            raise CapabilityUnsupportedError(
                f"{self.adapter_name} 最多支持 {self.capabilities.max_images} 张图片，"
                f"本次请求有 {len(req.images)} 张；请用 chunk_images_deterministically 显式分片，"
                "不允许静默丢帧"
            )
        if len(req.images) > 1 and not self.capabilities.multi_image:
            raise CapabilityUnsupportedError(
                f"{self.adapter_name} 不支持多图输入，但本次请求有 {len(req.images)} 张图片"
            )

    def _prepare(self, req: VisionRequest, schema: type[BaseModel]) -> _PreparedRequest:
        image_b64: list[str] = []
        hashes: list[str] = []
        total_bytes = 0
        for image in req.images:
            jpeg = encode_jpeg(image.image)
            total_bytes += len(jpeg)
            image_b64.append(base64.standard_b64encode(jpeg).decode("ascii"))
            hashes.append(image.sha256 or _sha256_bytes(jpeg))
        if total_bytes > self.capabilities.max_input_bytes:
            raise CapabilityUnsupportedError(
                f"输入图片总体积 {total_bytes} 字节超过上限 {self.capabilities.max_input_bytes}"
            )
        return _PreparedRequest(
            req=req,
            schema=schema,
            image_b64=image_b64,
            image_hashes=hashes,
            total_bytes=total_bytes,
            cache_key=_cache_key(self.model_id, req, schema, hashes),
            frame_table=build_frame_table(req.images),
        )

    # -------- 缓存
    def _cache_path(self, cache_key: str) -> Path | None:
        if self.cache_dir is None:
            return None
        return self.cache_dir / f"{cache_key}.json"

    def _read_cache_by_key(self, cache_key: str, schema: type[T]) -> T | None:
        path = self._cache_path(cache_key)
        if path is None or not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return schema.model_validate(data["parsed"])
        except (json.JSONDecodeError, KeyError, TypeError, ValidationError, OSError):
            # 缓存损坏视为未命中，绝不冒险复用
            return None

    def _read_cache(self, prep: _PreparedRequest) -> BaseModel | None:
        return self._read_cache_by_key(prep.cache_key, prep.schema)

    def _write_cache(self, prep: _PreparedRequest, parsed: BaseModel) -> None:
        path = self._cache_path(prep.cache_key)
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_id": self.model_id,
            "adapter": self.adapter_name,
            "cache_key": prep.cache_key,
            "stage": prep.req.stage,
            "parsed": parsed.model_dump(mode="json"),
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # -------- 估算与结算
    def _estimate_tokens(self, prep: _PreparedRequest) -> int:
        """保守预留：max_output_tokens + 每图 1200 token 的视觉输入上界估计。"""

        input_est = max(1200 + 1200 * len(prep.req.images), prep.total_bytes // 3)
        return prep.req.max_output_tokens + input_est

    # -------- 校验
    def _materialize(self, reply: ModelReply, schema: type[T]) -> T:
        if reply.parsed is not None:
            value = reply.parsed
            if isinstance(value, BaseModel):
                value = value.model_dump(mode="json")
            if isinstance(value, str):
                try:
                    return schema.model_validate_json(_strip_code_fence(value))
                except (ValidationError, json.JSONDecodeError) as exc:
                    raise VisionFormatError(f"模型输出不符合 Schema：{exc}") from exc
            try:
                return schema.model_validate(value)
            except ValidationError as exc:
                raise VisionFormatError(f"模型输出不符合 Schema：{exc}") from exc
        if reply.text is not None:
            try:
                return schema.model_validate_json(_strip_code_fence(reply.text))
            except (ValidationError, json.JSONDecodeError) as exc:
                raise VisionFormatError(f"模型输出不是合法 JSON / 不符合 Schema：{exc}") from exc
        raise VisionFormatError("模型没有返回可解析的结构化结果")

    # -------- 主入口
    def analyze_structured(self, req: VisionRequest, schema: type[T]) -> VisionResult[T]:
        self._check_capabilities(req)
        if self.cache_dir is not None and all(img.sha256 for img in req.images):
            fast_key = _cache_key(
                self.model_id, req, schema, [img.sha256 for img in req.images if img.sha256]
            )
            cached = self._read_cache_by_key(fast_key, schema)
            if cached is not None:
                self.ledger.record_cache_hit()
                return VisionResult(
                    parsed=cached,
                    model_id=self.model_id,
                    provider_request_id=None,
                    usage=Usage(estimated=True),
                    cached=True,
                    cache_key=fast_key,
                )

        prep = self._prepare(req, schema)
        cached = self._read_cache_by_key(prep.cache_key, schema)
        if cached is not None:
            self.ledger.record_cache_hit()
            return VisionResult(
                parsed=cached,
                model_id=self.model_id,
                provider_request_id=None,
                usage=Usage(estimated=True),
                cached=True,
                cache_key=prep.cache_key,
            )

        est_tokens = self._estimate_tokens(prep)
        repair_note: str | None = None
        last_error: VisionFormatError | None = None
        for attempt in range(self.max_repair_attempts + 1):
            reservation = self.ledger.check_and_reserve(len(req.images), est_tokens)
            reply = self._invoke(prep, repair_note, reservation)
            try:
                parsed = self._materialize(reply, schema)
            except VisionFormatError as exc:
                last_error = exc
                # 保守结算：格式不合法按未知用量处理，不退回预留
                self.ledger.settle(reservation, Usage(usage_unknown=True, estimated=True))
                if attempt < self.max_repair_attempts:
                    repair_note = str(exc)
                    continue
                raise
            self.ledger.settle(reservation, reply.usage)
            self._write_cache(prep, parsed)
            return VisionResult(
                parsed=parsed,
                model_id=self.model_id,
                provider_request_id=reply.provider_request_id,
                usage=reply.usage,
                cached=False,
                cache_key=prep.cache_key,
            )
        raise last_error or VisionFormatError("格式修复重试后仍未得到合法结果")  # pragma: no cover

    # -------- 调用包装：统一超时/异常 -> unknown usage
    def _invoke(
        self, prep: _PreparedRequest, repair_note: str | None, reservation: Reservation
    ) -> ModelReply:
        self.call_count += 1
        self.requests.append(prep.req)
        self.repair_notes.append(repair_note)
        try:
            return self._request(prep, repair_note)
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException as exc:  # noqa: BLE001 - 供应商异常统一归一化
            # 超时/未知是否被处理成功：按保守预留记账，绝不宣称严格 exactly-once
            self.ledger.settle(reservation, Usage(usage_unknown=True, estimated=True))
            if isinstance(exc, VisionCallError):
                raise
            kind = "超时" if _is_timeout(exc) else "调用异常"
            raise VisionCallError(
                f"{self.adapter_name} {kind}（usage 未知，已按保守预留结算）：{exc}"
            ) from exc


# ---------------------------------------------------------------- Fake（CI 重放）


class FakeVisionModel(StructuredVisionModel):
    """零费用重放：预置响应队列或规则函数，可模拟损坏 JSON / 超时。"""

    adapter_name = "fake"

    def __init__(
        self,
        responses: Sequence[Any] | None = None,
        rule: Callable[[VisionRequest, type[BaseModel]], Any] | None = None,
        *,
        model_id: str = "fake-vision",
        usage: Usage | Callable[[_PreparedRequest], Usage] | None = None,
        cache_dir: Path | str | None = None,
        budget: BudgetLedger | None = None,
        capabilities: ModelCapabilities | None = None,
    ) -> None:
        super().__init__(
            model_id=model_id,
            cache_dir=cache_dir,
            budget=budget,
            capabilities=capabilities,
        )
        self._responses = list(responses or [])
        self._rule = rule
        self._usage = usage

    def _make_usage(self, prep: _PreparedRequest) -> Usage:
        if callable(self._usage):
            return self._usage(prep)
        if isinstance(self._usage, Usage):
            return self._usage
        return Usage(
            input_tokens=1200 + 900 * len(prep.req.images),
            output_tokens=180,
            estimated=True,
        )

    def _request(self, prep: _PreparedRequest, repair_note: str | None) -> ModelReply:
        if self._responses:
            item: Any = self._responses.pop(0)
        elif self._rule is not None:
            item = self._rule(prep.req, prep.schema)
        else:
            raise VisionCallError("FakeVisionModel 没有可用响应")
        if isinstance(item, type) and issubclass(item, BaseException):
            raise item()
        if isinstance(item, BaseException):
            raise item
        usage = self._make_usage(prep)
        request_id = f"fake-{self.call_count}"
        if isinstance(item, ModelReply):
            return item
        if isinstance(item, (BaseModel, Mapping)):
            return ModelReply(parsed=item, usage=usage, provider_request_id=request_id)
        if isinstance(item, str):
            return ModelReply(text=item, usage=usage, provider_request_id=request_id)
        raise VisionCallError(f"FakeVisionModel 不支持的响应类型：{type(item)!r}")


# ---------------------------------------------------------------- Claude


class ClaudeVisionAdapter(StructuredVisionModel):
    """Anthropic Messages 适配器；``anthropic`` 延迟导入，可注入自定义 client。"""

    adapter_name = "claude"

    def __init__(
        self,
        *,
        model_id: str | None = None,
        client: Any | None = None,
        cache_dir: Path | str | None = None,
        budget: BudgetLedger | None = None,
        capabilities: ModelCapabilities | None = None,
        max_tokens_ceiling: int = 16_000,
    ) -> None:
        super().__init__(
            model_id=model_id
            or os.environ.get("CLAUDE_VISION_MODEL_ID", "claude-sonnet-4-5"),
            cache_dir=cache_dir,
            budget=budget,
            capabilities=capabilities,
        )
        self._client = client
        self.max_tokens_ceiling = max_tokens_ceiling

    def _get_client(self) -> Any:
        if self._client is None:
            import anthropic  # 延迟导入：无 SDK / 离线环境不影响其它适配器

            self._client = anthropic.Anthropic(max_retries=2)
        return self._client

    def _image_block(self, prep: _PreparedRequest, index: int) -> dict[str, Any]:
        return {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/jpeg",
                "data": prep.image_b64[index],
            },
        }

    def _request(self, prep: _PreparedRequest, repair_note: str | None) -> ModelReply:
        client = self._get_client()
        content: list[dict[str, Any]] = [
            {"type": "text", "text": _prompt_text(prep, repair_note)}
        ]
        for index in range(len(prep.req.images)):
            content.append(self._image_block(prep, index))
        max_tokens = min(prep.req.max_output_tokens, self.max_tokens_ceiling)
        kwargs: dict[str, Any] = {
            "model": self.model_id,
            "max_tokens": max_tokens,
            "temperature": prep.req.temperature,
            "system": prep.req.system_prompt,
            "messages": [{"role": "user", "content": content}],
        }
        response: Any
        parse = getattr(getattr(client, "messages", None), "parse", None)
        if callable(parse):
            response = parse(output_format=prep.schema, **kwargs)
            parsed = getattr(response, "parsed_output", None)
            stop_reason = getattr(response, "stop_reason", None)
            if stop_reason == "refusal":
                raise VisionCallError(
                    f"Claude 拒绝了请求（provider_request_id="
                    f"{getattr(response, '_request_id', None)}）"
                )
            text = None if parsed is not None else self._extract_text(response)
            return ModelReply(
                parsed=parsed,
                text=text,
                usage=self._extract_usage(response),
                provider_request_id=getattr(response, "_request_id", None),
                stop_reason=stop_reason,
            )
        response = getattr(client, "messages").create(**kwargs)
        return ModelReply(
            text=self._extract_text(response),
            usage=self._extract_usage(response),
            provider_request_id=getattr(response, "_request_id", None),
            stop_reason=getattr(response, "stop_reason", None),
        )

    @staticmethod
    def _extract_text(response: Any) -> str:
        chunks: list[str] = []
        for block in getattr(response, "content", []) or []:
            text = getattr(block, "text", None)
            if text is None and isinstance(block, Mapping):
                text = block.get("text")
            if text:
                chunks.append(text)
        return "".join(chunks)

    @staticmethod
    def _extract_usage(response: Any) -> Usage:
        raw = getattr(response, "usage", None)
        if raw is None:
            return Usage(estimated=True, usage_unknown=True)
        get = raw.get if isinstance(raw, Mapping) else lambda key, default=None: getattr(
            raw, key, default
        )
        return Usage(
            input_tokens=get("input_tokens"),
            output_tokens=get("output_tokens"),
            estimated=False,
            usage_unknown=get("input_tokens") is None and get("output_tokens") is None,
        )


# ---------------------------------------------------------------- Gemini（REST）


GEMINI_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


class GeminiVisionAdapter(StructuredVisionModel):
    """Gemini ``generateContent`` REST 适配器（标准库 urllib，无 SDK 依赖）。"""

    adapter_name = "gemini"

    def __init__(
        self,
        *,
        model_id: str | None = None,
        api_key: str | None = None,
        http_post: Callable[..., dict[str, Any]] | None = None,
        endpoint: str | None = None,
        timeout_s: float = 120.0,
        cache_dir: Path | str | None = None,
        budget: BudgetLedger | None = None,
        capabilities: ModelCapabilities | None = None,
    ) -> None:
        super().__init__(
            model_id=model_id or os.environ.get("GEMINI_MODEL_ID", "gemini-2.5-pro"),
            cache_dir=cache_dir,
            budget=budget,
            capabilities=capabilities,
        )
        self.api_key = api_key if api_key is not None else os.environ.get("GEMINI_API_KEY")
        self._http_post = http_post
        self.endpoint = endpoint or GEMINI_ENDPOINT
        self.timeout_s = timeout_s

    def _post(self, url: str, headers: dict[str, str], payload: dict[str, Any]) -> dict[str, Any]:
        if self._http_post is not None:
            return self._http_post(url, headers, payload)
        return default_http_post(url, headers, payload, timeout_s=self.timeout_s)

    def build_payload(self, prep: _PreparedRequest, repair_note: str | None) -> dict[str, Any]:
        parts: list[dict[str, Any]] = [{"text": _prompt_text(prep, repair_note)}]
        for index, _ in enumerate(prep.req.images):
            parts.append(
                {"inline_data": {"mime_type": "image/jpeg", "data": prep.image_b64[index]}}
            )
        generation_config: dict[str, Any] = {
            "temperature": prep.req.temperature,
            "maxOutputTokens": prep.req.max_output_tokens,
            "responseMimeType": "application/json",
        }
        if self.capabilities.structured_output:
            generation_config["responseSchema"] = sanitize_json_schema(prep.schema)
        return {
            "contents": [{"role": "user", "parts": parts}],
            "systemInstruction": {"parts": [{"text": prep.req.system_prompt}]},
            "generationConfig": generation_config,
        }

    def _request(self, prep: _PreparedRequest, repair_note: str | None) -> ModelReply:
        if not self.api_key and self._http_post is None:
            raise VisionCallError("缺少 GEMINI_API_KEY（可用 http_post 注入离线传输）")
        url = self.endpoint.format(model=self.model_id)
        if self.api_key and "{key}" in self.endpoint:
            url = self.endpoint.format(model=self.model_id, key=self.api_key)
        headers: dict[str, str] = {}
        if self.api_key:
            headers["x-goog-api-key"] = self.api_key
        response = self._post(url, headers, self.build_payload(prep, repair_note))
        text = self._extract_text(response)
        usage = self._extract_usage(response)
        if not text:
            raise VisionCallError(f"Gemini 没有返回文本输出：{json.dumps(response)[:600]}")
        return ModelReply(
            text=text,
            usage=usage,
            provider_request_id=response.get("responseId"),
        )

    @staticmethod
    def _extract_text(response: Mapping[str, Any]) -> str:
        candidates = response.get("candidates") or []
        chunks: list[str] = []
        for candidate in candidates:
            for part in (candidate.get("content") or {}).get("parts") or []:
                if isinstance(part, Mapping) and part.get("text"):
                    chunks.append(part["text"])
        return "".join(chunks)

    @staticmethod
    def _extract_usage(response: Mapping[str, Any]) -> Usage:
        meta = response.get("usageMetadata") or {}
        prompt_tokens = meta.get("promptTokenCount")
        output_tokens = meta.get("candidatesTokenCount")
        if prompt_tokens is None and output_tokens is None:
            return Usage(estimated=True, usage_unknown=True)
        return Usage(
            input_tokens=prompt_tokens,
            output_tokens=output_tokens,
            estimated=False,
        )


# ---------------------------------------------------------------- Qwen（OpenAI 兼容）


def _chat_completions_url(base_url: str) -> str:
    trimmed = base_url.rstrip("/")
    if trimmed.endswith("/chat/completions"):
        return trimmed
    if trimmed.endswith("/v1"):
        return f"{trimmed}/chat/completions"
    return f"{trimmed}/v1/chat/completions"


class QwenOpenAIVisionAdapter(StructuredVisionModel):
    """本地 vLLM / OpenAI 兼容 ``/v1/chat/completions`` 适配器（Qwen3-VL）。"""

    adapter_name = "qwen"

    def __init__(
        self,
        *,
        model_id: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        http_post: Callable[..., dict[str, Any]] | None = None,
        timeout_s: float = 180.0,
        cache_dir: Path | str | None = None,
        budget: BudgetLedger | None = None,
        capabilities: ModelCapabilities | None = None,
    ) -> None:
        super().__init__(
            model_id=model_id or os.environ.get("QWEN_MODEL_ID", "Qwen3-VL-8B-Instruct"),
            cache_dir=cache_dir,
            budget=budget,
            capabilities=capabilities,
        )
        self.base_url = base_url or os.environ.get("QWEN_BASE_URL", "http://127.0.0.1:8000")
        self.api_key = api_key if api_key is not None else os.environ.get("QWEN_API_KEY")
        self._http_post = http_post
        self.timeout_s = timeout_s

    def _post(self, url: str, headers: dict[str, str], payload: dict[str, Any]) -> dict[str, Any]:
        if self._http_post is not None:
            return self._http_post(url, headers, payload)
        return default_http_post(url, headers, payload, timeout_s=self.timeout_s)

    def build_payload(self, prep: _PreparedRequest, repair_note: str | None) -> dict[str, Any]:
        schema = sanitize_json_schema(prep.schema)
        user_content: list[dict[str, Any]] = [
            {"type": "text", "text": _prompt_text(prep, repair_note)},
        ]
        for index, _ in enumerate(prep.req.images):
            user_content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{prep.image_b64[index]}"
                    },
                }
            )
        user_content.append(
            {
                "type": "text",
                "text": "JSON Schema（输出必须是符合该 Schema 的单个 JSON 对象）：\n"
                + json.dumps(schema, ensure_ascii=False, sort_keys=True),
            }
        )
        payload: dict[str, Any] = {
            "model": self.model_id,
            "temperature": prep.req.temperature,
            "max_tokens": prep.req.max_output_tokens,
            "messages": [
                {"role": "system", "content": prep.req.system_prompt},
                {"role": "user", "content": user_content},
            ],
        }
        if self.capabilities.structured_output:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": prep.schema.__name__,
                    "schema": schema,
                    "strict": False,  # vLLM 对 strict 支持不一，最终以 Pydantic 二次校验为准
                },
            }
        return payload

    def _request(self, prep: _PreparedRequest, repair_note: str | None) -> ModelReply:
        url = _chat_completions_url(self.base_url)
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        response = self._post(url, headers, self.build_payload(prep, repair_note))
        choices = response.get("choices") or []
        if not choices:
            raise VisionCallError(f"Qwen 没有返回 choices：{json.dumps(response)[:600]}")
        message = choices[0].get("message") or {}
        text = message.get("content")
        if isinstance(text, list):  # 部分实现返回分段内容
            text = "".join(
                part.get("text", "") for part in text if isinstance(part, Mapping)
            )
        if not text:
            raise VisionCallError(f"Qwen 返回空内容：{json.dumps(response)[:600]}")
        usage_raw = response.get("usage") or {}
        usage = Usage(
            input_tokens=usage_raw.get("prompt_tokens"),
            output_tokens=usage_raw.get("completion_tokens"),
            estimated=False,
            usage_unknown=(
                usage_raw.get("prompt_tokens") is None
                and usage_raw.get("completion_tokens") is None
            ),
        )
        return ModelReply(
            text=text,
            usage=usage,
            provider_request_id=response.get("id"),
            stop_reason=choices[0].get("finish_reason"),
        )


# ---------------------------------------------------------------- 工厂


def create_vision_model(
    adapter: Literal["claude", "gemini", "qwen", "fake"],
    *,
    model_id: str | None = None,
    cache_dir: Path | str | None = None,
    budget: BudgetLedger | None = None,
    **kwargs: Any,
) -> StructuredVisionModel:
    common = {"cache_dir": cache_dir, "budget": budget}
    if adapter == "claude":
        return ClaudeVisionAdapter(model_id=model_id, **common, **kwargs)
    if adapter == "gemini":
        return GeminiVisionAdapter(model_id=model_id, **common, **kwargs)
    if adapter == "qwen":
        return QwenOpenAIVisionAdapter(model_id=model_id, **common, **kwargs)
    if adapter == "fake":
        if model_id is not None:
            kwargs.setdefault("model_id", model_id)
        return FakeVisionModel(**common, **kwargs)
    raise ValueError(f"未知适配器 {adapter!r}，可选：claude / gemini / qwen / fake")
