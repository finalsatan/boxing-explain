"""按画幅隔离渲染缓存，用内容指纹绑定成片、脚本与审核记录。"""

import hashlib
from pathlib import Path

from .evidence import canonical_json


def render_work_dir(round_dir: Path, layout: str) -> Path:
    if layout not in ("landscape", "vertical"):
        raise ValueError(f"不支持的画幅 {layout}")
    return Path(round_dir) / "renders" / layout


def model_fingerprint(model) -> str:
    return hashlib.sha256(canonical_json(model.model_dump(mode="json")).encode()).hexdigest()
