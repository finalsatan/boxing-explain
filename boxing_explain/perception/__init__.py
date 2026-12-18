"""确定性拳击感知层（M1 追踪 → M2 Halpe-26 姿态 → M3 站架 → M4 出拳事件 → M5 模型融合 → M6 命中判定）。

所有纯几何与规则函数仅依赖 NumPy + 标准库，可 100% 离线单元测试；
模型推理（rtmlib / onnxruntime / opencv）全部惰性导入，环境缺失时优雅降级。
"""

from .pose import (
    HALPE_L_ANKLE,
    HALPE_L_BIG_TOE,
    HALPE_L_ELBOW,
    HALPE_L_HEEL,
    HALPE_L_HIP,
    HALPE_L_KNEE,
    HALPE_L_SHOULDER,
    HALPE_L_WRIST,
    HALPE_NOSE,
    HALPE_R_ANKLE,
    HALPE_R_BIG_TOE,
    HALPE_R_ELBOW,
    HALPE_R_HEEL,
    HALPE_R_HIP,
    HALPE_R_KNEE,
    HALPE_R_SHOULDER,
    HALPE_R_WRIST,
    NUM_HALPE_KPTS,
    pose_backend_available,
)

__all__ = [
    "HALPE_L_ANKLE",
    "HALPE_L_BIG_TOE",
    "HALPE_L_ELBOW",
    "HALPE_L_HEEL",
    "HALPE_L_HIP",
    "HALPE_L_KNEE",
    "HALPE_L_SHOULDER",
    "HALPE_L_WRIST",
    "HALPE_NOSE",
    "HALPE_R_ANKLE",
    "HALPE_R_BIG_TOE",
    "HALPE_R_ELBOW",
    "HALPE_R_HEEL",
    "HALPE_R_HIP",
    "HALPE_R_KNEE",
    "HALPE_R_SHOULDER",
    "HALPE_R_WRIST",
    "NUM_HALPE_KPTS",
    "pose_backend_available",
]
