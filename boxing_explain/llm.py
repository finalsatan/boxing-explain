"""Claude 调用封装：图片 + 文本输入，Pydantic 结构化输出。"""

import base64
import io
import os
from typing import TypeVar

import anthropic
from PIL import Image
from pydantic import BaseModel

MODEL = os.environ.get("BOXING_EXPLAIN_MODEL", "claude-opus-5-5")

T = TypeVar("T", bound=BaseModel)

_client: anthropic.Anthropic | None = None


def client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        _client = anthropic.Anthropic(max_retries=4)
    return _client


def image_block(img: Image.Image, quality: int = 80) -> dict:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    return {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/jpeg", "data": base64.standard_b64encode(buf.getvalue()).decode()},
    }


def ask(system: str, content: list[dict], schema: type[T], effort: str = "high") -> T:
    """一次结构化调用。拒答时启用服务端回退（fallbacks="default"）。"""
    resp = client().beta.messages.parse(
        model=MODEL,
        max_tokens=16000,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        thinking={"type": "adaptive"},
        output_config={"effort": effort},
        system=system,
        messages=[{"role": "user", "content": content}],
        output_format=schema,
    )
    if resp.stop_reason == "refusal":
        raise RuntimeError(f"Claude 拒绝了请求（request_id={resp._request_id}）")
    if resp.stop_reason == "max_tokens":
        raise RuntimeError(f"输出被截断（request_id={resp._request_id}），请减少单次输入的帧数")
    if resp.parsed_output is None:
        raise RuntimeError(f"没有解析出结构化结果（request_id={resp._request_id}）")
    return resp.parsed_output
