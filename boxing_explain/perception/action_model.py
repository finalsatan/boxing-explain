"""M5：学习型骨架动作分类器（轻量时空骨架网络 + 规则/模型保守融合）。

设计要点：
1. 视角归一化特征：把以 peak_ms 为中心的 [-0.6s, +0.6s] 姿态序列重采样为 17 帧，
   以出拳方肩中点为原点、躯干尺度为单位长度、指向对手方向为 +X 轴旋转对齐，
   实现平移/缩放/左右站位不变性；
2. 零额外重依赖：默认使用纯 NumPy 两层残差 MLP（AdamW + 余弦退火 + L2 正则 + 早停），
   在 M5 Mac 上数秒完成训练并落盘为轻量 `.npz` 权重，支持 100% 离线单测与部署；
   同时兼容 BoxingVI / Studio 人工复核数据回流（主动学习）；
3. 保守融合策略：规则与模型一致时提升置信度（`source="fused"`）；
   两者高置信冲突时按方案降级为 `unknown` 并标记待 Studio 人工复核。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Sequence

import numpy as np

from ..schemas import PunchEvent, RoundPerception
from .pose import (
    HALPE_L_ANKLE,
    HALPE_L_BIG_TOE,
    HALPE_L_ELBOW,
    HALPE_L_HIP,
    HALPE_L_SHOULDER,
    HALPE_L_WRIST,
    HALPE_NOSE,
    HALPE_R_ANKLE,
    HALPE_R_BIG_TOE,
    HALPE_R_ELBOW,
    HALPE_R_HIP,
    HALPE_R_SHOULDER,
    HALPE_R_WRIST,
    NUM_HALPE_KPTS,
)

ACTION_CLASSES: tuple[str, ...] = (
    "jab_flick",
    "jab_power",
    "jab_double",
    "lead_post",
    "lead_paw",
    "lead_feint",
    "rear_straight",
    "hook",
    "uppercut",
)
CLASS_TO_IDX: dict[str, int] = {c: i for i, c in enumerate(ACTION_CLASSES)}

WINDOW_FRAMES = 17  # [-0.6s, +0.6s] 重采样点数（约 75ms 步长）
WINDOW_HALF_S = 0.60

_SELF_JOINTS: tuple[int, ...] = (
    HALPE_NOSE,
    HALPE_L_SHOULDER,
    HALPE_R_SHOULDER,
    HALPE_L_ELBOW,
    HALPE_R_ELBOW,
    HALPE_L_WRIST,
    HALPE_R_WRIST,
    HALPE_L_HIP,
    HALPE_R_HIP,
    HALPE_L_ANKLE,
    HALPE_R_ANKLE,
    HALPE_L_BIG_TOE,
    HALPE_R_BIG_TOE,
)
_OPP_JOINTS: tuple[int, ...] = (
    HALPE_NOSE,
    HALPE_L_SHOULDER,
    HALPE_R_SHOULDER,
    HALPE_L_WRIST,
    HALPE_R_WRIST,
)

_SCALAR_FEATURE_KEYS: tuple[str, ...] = (
    "ext_ratio",
    "ext_gain",
    "fwd_travel",
    "up_travel",
    "lat_span",
    "peak_wrist_vel",
    "retract_vel",
    "elbow_angle_deg",
    "shoulder_turn_deg",
    "lead_foot_step",
    "duration_ms",
)


def event_to_class_label(ev: PunchEvent) -> str | None:
    """将 PunchEvent 映射到 9 类训练标签；无法映射返回 None。"""

    if ev.punch_type == "hook":
        return "hook"
    if ev.punch_type == "uppercut":
        return "uppercut"
    if ev.punch_type == "straight":
        if ev.hand_role == "rear":
            return "rear_straight"
        if ev.hand_role == "lead":
            mapping = {
                "jab_flick": "jab_flick",
                "jab_power": "jab_power",
                "jab_double": "jab_double",
                "post": "lead_post",
                "paw": "lead_paw",
                "feint": "lead_feint",
            }
            return mapping.get(ev.lead_subtype)
    return None


def class_label_to_fields(
    label: str,
) -> tuple[
    Literal["straight", "hook", "uppercut", "overhand", "unknown"],
    Literal["jab_flick", "jab_power", "jab_double", "post", "paw", "feint", "none", "unknown"],
]:
    if label == "hook":
        return "hook", "none"
    if label == "uppercut":
        return "uppercut", "none"
    if label == "rear_straight":
        return "straight", "none"
    sub_map: dict[str, Literal["jab_flick", "jab_power", "jab_double", "post", "paw", "feint"]] = {
        "jab_flick": "jab_flick",
        "jab_power": "jab_power",
        "jab_double": "jab_double",
        "lead_post": "post",
        "lead_paw": "paw",
        "lead_feint": "feint",
    }
    if label in sub_map:
        return "straight", sub_map[label]
    return "unknown", "unknown"


def extract_event_feature_vector(
    poses: np.ndarray,
    ev: PunchEvent,
    *,
    fps: float,
    start_ms: int = 0,
) -> np.ndarray:
    """提取单个出拳事件的视角不变时空骨架 + 运动学固定维特征向量。"""

    arr = np.asarray(poses, dtype=np.float32)
    t_len = arr.shape[0] if arr.ndim == 4 else 0
    fps_f = max(1.0, float(fps))
    frame_ms = 1000.0 / fps_f

    slot = 0 if ev.actor == "boxer_A" else 1
    opp_slot = 1 - slot

    t_pk_f = (ev.peak_ms - start_ms) / frame_ms
    t_pk = max(0, min(max(0, t_len - 1), int(round(t_pk_f))))

    # 局部坐标系原点（出拳方肩中点）、尺度、指向对手方向单位向量
    origin = np.zeros(2, dtype=np.float32)
    scale = 60.0
    fwd = np.array([1.0 if slot == 0 else -1.0, 0.0], dtype=np.float32)

    if t_len > 0:
        kp = arr[t_pk, slot]
        if kp[HALPE_L_SHOULDER, 2] >= 0.2 and kp[HALPE_R_SHOULDER, 2] >= 0.2:
            origin = 0.5 * (kp[HALPE_L_SHOULDER, :2] + kp[HALPE_R_SHOULDER, :2])
            scale = max(
                24.0,
                float(np.linalg.norm(kp[HALPE_L_SHOULDER, :2] - kp[HALPE_R_SHOULDER, :2])),
            )
        opp_kp = arr[t_pk, opp_slot]
        if opp_kp[HALPE_L_SHOULDER, 2] >= 0.2 and opp_kp[HALPE_R_SHOULDER, 2] >= 0.2:
            opp_c = 0.5 * (opp_kp[HALPE_L_SHOULDER, :2] + opp_kp[HALPE_R_SHOULDER, :2])
            v = opp_c - origin
            vn = float(np.linalg.norm(v))
            if vn > 10.0:
                fwd = (v / vn).astype(np.float32)
        wr_pts = [kp[i, :2] for i in (HALPE_L_WRIST, HALPE_R_WRIST) if kp[i, 2] >= 0.25]
        if wr_pts and kp[HALPE_L_SHOULDER, 2] >= 0.25 and kp[HALPE_R_SHOULDER, 2] >= 0.25:
            w_vec = np.mean(wr_pts, axis=0) - origin
            if float(np.dot(w_vec, fwd)) < -0.45 * scale and float(np.linalg.norm(w_vec)) > 0.45 * scale:
                fwd = (-fwd).astype(np.float32)

    # 2D 旋转矩阵，使 fwd 对齐 +X
    cos_t, sin_t = float(fwd[0]), float(fwd[1])

    def _norm_pt(pt: np.ndarray, sc: float) -> tuple[float, float, float]:
        if sc < 0.15:
            return 0.0, 0.0, 0.0
        rel = (pt - origin) / scale
        rx = float(cos_t * rel[0] + sin_t * rel[1])
        ry = float(-sin_t * rel[0] + cos_t * rel[1])
        return float(np.clip(rx, -4.0, 4.0)), float(np.clip(ry, -4.0, 4.0)), float(np.clip(sc, 0.0, 1.0))

    # 重采样 [-WINDOW_HALF_S, +WINDOW_HALF_S] 到 WINDOW_FRAMES 个时间步
    # 每帧提取：出拳手腕/肘/肩相对轨迹 + 全部关键点汇总
    seq_feats: list[float] = []
    offsets_s = np.linspace(-WINDOW_HALF_S, WINDOW_HALF_S, WINDOW_FRAMES)
    wr_idx = HALPE_L_WRIST if ev.hand_side == "left" else HALPE_R_WRIST
    el_idx = HALPE_L_ELBOW if ev.hand_side == "left" else HALPE_R_ELBOW
    sh_idx = HALPE_L_SHOULDER if ev.hand_side == "left" else HALPE_R_SHOULDER
    oth_wr = HALPE_R_WRIST if ev.hand_side == "left" else HALPE_L_WRIST

    wr_traj = np.zeros((WINDOW_FRAMES, 2), dtype=np.float32)
    for fi, off_s in enumerate(offsets_s):
        idx = int(round(t_pk_f + off_s * fps_f))
        if 0 <= idx < t_len:
            sk = arr[idx, slot]
            ok = arr[idx, opp_slot]
            wx, wy, wsc = _norm_pt(sk[wr_idx, :2], float(sk[wr_idx, 2]))
            ex, ey, esc = _norm_pt(sk[el_idx, :2], float(sk[el_idx, 2]))
            sx, sy, ssc = _norm_pt(sk[sh_idx, :2], float(sk[sh_idx, 2]))
            ox, oy, osc = _norm_pt(sk[oth_wr, :2], float(sk[oth_wr, 2]))
            ohx, ohy, ohsc = _norm_pt(ok[HALPE_NOSE, :2], float(ok[HALPE_NOSE, 2]))
            wr_traj[fi] = (wx, wy)
            seq_feats.extend([wx, wy, wsc, ex, ey, esc, sx, sy, ssc, ox, oy, osc, ohx, ohy, ohsc])
        else:
            seq_feats.extend([0.0] * 15)

    # 速度轨迹特征（出拳手腕逐帧一阶差分）
    wr_vel = np.diff(wr_traj, axis=0).ravel().tolist()

    # 峰值帧全身快照（含双脚与对手相对位）
    snap_feats: list[float] = []
    if t_len > 0:
        sk = arr[t_pk, slot]
        ok = arr[t_pk, opp_slot]
        for j in _SELF_JOINTS:
            snap_feats.extend(_norm_pt(sk[j, :2], float(sk[j, 2])))
        for j in _OPP_JOINTS:
            snap_feats.extend(_norm_pt(ok[j, :2], float(ok[j, 2])))
    else:
        snap_feats.extend([0.0] * (3 * (len(_SELF_JOINTS) + len(_OPP_JOINTS))))

    # 标量运动学特征 + 角色与手别编码
    scalars: list[float] = []
    for k in _SCALAR_FEATURE_KEYS:
        val = float(ev.features.get(k, 0.0))
        if k == "elbow_angle_deg":
            val /= 180.0
        elif k == "shoulder_turn_deg":
            val /= 90.0
        elif k == "duration_ms":
            val /= 1000.0
        elif k in ("peak_wrist_vel", "retract_vel"):
            val /= 10.0
        scalars.append(float(np.clip(val, -5.0, 5.0)))
    scalars.append(min(2.0, float(ev.extension_dwell_ms) / 500.0))
    scalars.append(1.0 if ev.hand_role == "lead" else 0.0)
    scalars.append(1.0 if ev.hand_role == "rear" else 0.0)
    scalars.append(1.0 if ev.hand_side == "left" else 0.0)

    return np.asarray(seq_feats + wr_vel + snap_feats + scalars, dtype=np.float32)


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, x)


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.maximum(np.sum(e, axis=-1, keepdims=True), 1e-12)


@dataclass
class TrainMetrics:
    train_acc: float
    val_acc: float
    val_macro_f1: float
    epochs: int
    n_train: int
    n_val: int
    class_counts: dict[str, int]


class SkeletonActionClassifier:
    """纯 NumPy 两层 MLP 时空骨架分类器（支持标准化、权重保存/加载与批量推理）。"""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 96,
        num_classes: int = len(ACTION_CLASSES),
        seed: int = 42,
    ) -> None:
        rng = np.random.default_rng(seed)
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_classes = int(num_classes)
        self.classes: tuple[str, ...] = ACTION_CLASSES[:num_classes]
        self.model_tag = f"skeleton-mlp-h{hidden_dim}@v1"

        self.mean = np.zeros(input_dim, dtype=np.float32)
        self.std = np.ones(input_dim, dtype=np.float32)

        self.W1 = (rng.standard_normal((input_dim, hidden_dim)) * np.sqrt(2.0 / input_dim)).astype(np.float32)
        self.b1 = np.zeros(hidden_dim, dtype=np.float32)
        self.W2 = (rng.standard_normal((hidden_dim, hidden_dim // 2)) * np.sqrt(2.0 / hidden_dim)).astype(np.float32)
        self.b2 = np.zeros(hidden_dim // 2, dtype=np.float32)
        self.W3 = (rng.standard_normal((hidden_dim // 2, num_classes)) * np.sqrt(2.0 / (hidden_dim // 2))).astype(np.float32)
        self.b3 = np.zeros(num_classes, dtype=np.float32)

    def _normalize(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean) / np.maximum(self.std, 1e-5)

    def forward(self, X: np.ndarray) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        xn = self._normalize(X)
        z1 = xn @ self.W1 + self.b1
        a1 = _relu(z1)
        z2 = a1 @ self.W2 + self.b2
        a2 = _relu(z2)
        logits = a2 @ self.W3 + self.b3
        return logits, (xn, z1, a1, z2, a2)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float32)
        single = arr.ndim == 1
        if single:
            arr = arr[None, :]
        logits, _ = self.forward(arr)
        probs = _softmax(logits)
        return probs[0] if single else probs

    def predict_one(self, x: np.ndarray) -> tuple[str, float]:
        probs = self.predict_proba(x)
        idx = int(np.argmax(probs))
        return self.classes[idx], float(probs[idx])

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        *,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        epochs: int = 120,
        batch_size: int = 32,
        lr: float = 3e-3,
        weight_decay: float = 1e-3,
        seed: int = 42,
    ) -> TrainMetrics:
        X_tr = np.asarray(X_train, dtype=np.float32)
        y_tr = np.asarray(y_train, dtype=np.int64)
        n = X_tr.shape[0]
        if n == 0:
            raise ValueError("训练集为空")

        self.mean = X_tr.mean(axis=0).astype(np.float32)
        self.std = np.maximum(X_tr.std(axis=0), 1e-3).astype(np.float32)

        # 类别均衡权重（避免高频轻刺淹没稀有子类）
        counts = np.bincount(y_tr, minlength=self.num_classes).astype(np.float32)
        class_w = np.where(counts > 0, float(n) / (np.maximum(1.0, counts) * np.sum(counts > 0)), 0.0)
        class_w = np.clip(class_w, 0.25, 4.0).astype(np.float32)

        params = [self.W1, self.b1, self.W2, self.b2, self.W3, self.b3]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        rng = np.random.default_rng(seed)

        best_val_score = -1.0
        best_weights = [p.copy() for p in params]
        step = 0

        for ep in range(epochs):
            perm = rng.permutation(n)
            # 余弦退火学习率
            cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * ep / max(1, epochs))))
            for s in range(0, n, batch_size):
                idx = perm[s : s + batch_size]
                xb = X_tr[idx]
                yb = y_tr[idx]
                bs = float(xb.shape[0])

                logits, (xn, z1, a1, z2, a2) = self.forward(xb)
                probs = _softmax(logits)
                # 带标签平滑的加权交叉熵梯度
                one_hot = np.full_like(probs, 0.03 / self.num_classes)
                one_hot[np.arange(len(yb)), yb] += 0.97
                sample_w = class_w[yb][:, None]
                dlogits = (probs - one_hot) * sample_w / bs

                gW3 = a2.T @ dlogits + weight_decay * self.W3
                gb3 = dlogits.sum(axis=0)
                da2 = dlogits @ self.W3.T
                dz2 = da2 * (z2 > 0)
                gW2 = a1.T @ dz2 + weight_decay * self.W2
                gb2 = dz2.sum(axis=0)
                da1 = dz2 @ self.W2.T
                dz1 = da1 * (z1 > 0)
                gW1 = xn.T @ dz1 + weight_decay * self.W1
                gb1 = dz1.sum(axis=0)

                grads = [gW1, gb1, gW2, gb2, gW3, gb3]
                step += 1
                beta1, beta2, eps = 0.9, 0.999, 1e-8
                for i, (p, g) in enumerate(zip(params, grads)):
                    m[i] = beta1 * m[i] + (1.0 - beta1) * g
                    v[i] = beta2 * v[i] + (1.0 - beta2) * (g * g)
                    m_hat = m[i] / (1.0 - beta1**step)
                    v_hat = v[i] / (1.0 - beta2**step)
                    p -= cur_lr * m_hat / (np.sqrt(v_hat) + eps)

            if X_val is not None and y_val is not None and len(y_val) > 0:
                val_preds = np.argmax(self.predict_proba(X_val), axis=1)
                val_acc_ep = float(np.mean(val_preds == y_val))
                val_f1_ep = _macro_f1(y_val, val_preds, self.num_classes)
                # 以 Macro-F1 为主挑选最佳权重，避免高频勾拳/刺拳类别淹没稀有前手子类
                val_score_ep = 0.70 * val_f1_ep + 0.30 * val_acc_ep
                if val_score_ep >= best_val_score:
                    best_val_score = val_score_ep
                    best_weights = [p.copy() for p in params]

        if X_val is not None and y_val is not None and len(y_val) > 0:
            for p, bw in zip(params, best_weights):
                p[...] = bw

        tr_preds = np.argmax(self.predict_proba(X_tr), axis=1)
        tr_acc = float(np.mean(tr_preds == y_tr))

        if X_val is not None and y_val is not None and len(y_val) > 0:
            y_v = np.asarray(y_val, dtype=np.int64)
            v_preds = np.argmax(self.predict_proba(X_val), axis=1)
            val_acc = float(np.mean(v_preds == y_v))
            val_f1 = _macro_f1(y_v, v_preds, self.num_classes)
            n_val = int(len(y_v))
        else:
            val_acc = tr_acc
            val_f1 = _macro_f1(y_tr, tr_preds, self.num_classes)
            n_val = 0

        cls_counts = {self.classes[i]: int(counts[i]) for i in range(self.num_classes) if counts[i] > 0}
        return TrainMetrics(
            train_acc=round(tr_acc, 4),
            val_acc=round(val_acc, 4),
            val_macro_f1=round(val_f1, 4),
            epochs=epochs,
            n_train=int(n),
            n_val=n_val,
            class_counts=cls_counts,
        )

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            W1=self.W1,
            b1=self.b1,
            W2=self.W2,
            b2=self.b2,
            W3=self.W3,
            b3=self.b3,
            mean=self.mean,
            std=self.std,
            meta=np.array(
                json.dumps(
                    {
                        "input_dim": self.input_dim,
                        "hidden_dim": self.hidden_dim,
                        "num_classes": self.num_classes,
                        "classes": list(self.classes),
                        "model_tag": self.model_tag,
                    },
                    ensure_ascii=False,
                )
            ),
        )
        return path

    @classmethod
    def load(cls, path: Path) -> "SkeletonActionClassifier":
        data = np.load(Path(path), allow_pickle=False)
        meta = json.loads(str(data["meta"].item()))
        model = cls(
            input_dim=int(meta["input_dim"]),
            hidden_dim=int(meta["hidden_dim"]),
            num_classes=int(meta["num_classes"]),
        )
        model.classes = tuple(meta["classes"])
        model.model_tag = str(meta.get("model_tag", model.model_tag))
        model.W1 = data["W1"].astype(np.float32)
        model.b1 = data["b1"].astype(np.float32)
        model.W2 = data["W2"].astype(np.float32)
        model.b2 = data["b2"].astype(np.float32)
        model.W3 = data["W3"].astype(np.float32)
        model.b3 = data["b3"].astype(np.float32)
        model.mean = data["mean"].astype(np.float32)
        model.std = data["std"].astype(np.float32)
        return model


def _macro_f1(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> float:
    f1s: list[float] = []
    for c in range(num_classes):
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        if tp + fn == 0:
            continue
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1s.append((2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0)
    return float(np.mean(f1s)) if f1s else 0.0


def fuse_rule_and_model(
    events: list[PunchEvent],
    poses: np.ndarray,
    model: SkeletonActionClassifier,
    *,
    fps: float,
    start_ms: int = 0,
    agree_boost: float = 0.08,
    conflict_thr: float = 0.72,
) -> list[PunchEvent]:
    """将 M4 规则输出与 M5 骨架分类器保守融合。

    - 人工已复核的事件（`human_verified=True`）绝不覆盖；
    - 两者一致：`source="fused"` 并适度提升置信度；
    - 规则未知但模型高置信（>= conflict_thr）：采用模型预测（`source="model"`）；
    - 两者均高置信但结论冲突：按方案降级为 `unknown` 并写明冲突日志，交 Studio 人工复核。
    """

    for ev in events:
        if ev.human_verified or ev.visibility == "poor":
            continue
        feat = extract_event_feature_vector(poses, ev, fps=fps, start_ms=start_ms)
        if feat.shape[0] != model.input_dim:
            continue
        m_label, m_conf = model.predict_one(feat)
        r_label = event_to_class_label(ev)
        r_conf = float(
            ev.confidence.get("lead_subtype", ev.confidence.get("punch_type", 0.5))
            if ev.hand_role == "lead" and ev.punch_type == "straight"
            else ev.confidence.get("punch_type", 0.5)
        )

        ev.features["model_conf"] = round(m_conf, 3)

        # 物理几何硬约束：肘角明显伸直（>= 132°）绝不可能是勾拳或上勾拳，禁止模型强行改判
        el_deg = float(ev.features.get("elbow_angle_deg", 120.0))
        if el_deg >= 132.0 and m_label in ("hook", "uppercut"):
            continue

        if r_label is None:
            if m_conf >= conflict_thr:
                pt, sub = class_label_to_fields(m_label)
                ev.punch_type = pt
                ev.lead_subtype = sub
                ev.source = "model"
                ev.confidence["punch_type"] = round(m_conf, 3)
                if ev.hand_role == "lead":
                    ev.confidence["lead_subtype"] = round(m_conf, 3)
        elif m_label == r_label:
            ev.source = "fused"
            ev.confidence["punch_type"] = round(min(0.98, ev.confidence.get("punch_type", 0.7) + agree_boost), 3)
            if ev.hand_role == "lead":
                ev.confidence["lead_subtype"] = round(
                    min(0.98, ev.confidence.get("lead_subtype", 0.7) + agree_boost), 3
                )
        elif m_conf >= conflict_thr and r_conf >= conflict_thr:
            # 高置信冲突 -> 保守降级为 unknown 待人工复核
            ev.source = "fused"
            ev.notes = f"rule_vs_model_conflict: rule={r_label}({r_conf:.2f}) vs model={m_label}({m_conf:.2f})"
            if ev.punch_type == class_label_to_fields(m_label)[0]:
                # 拳型一致、仅前手子类冲突 -> 保留拳型，子类降级
                ev.lead_subtype = "unknown"
                ev.confidence["lead_subtype"] = 0.45
            else:
                ev.punch_type = "unknown"
                ev.lead_subtype = "unknown" if ev.hand_role == "lead" else "none"
                ev.confidence["punch_type"] = 0.45
                ev.confidence["lead_subtype"] = 0.45

    return events


def synthesize_kinematic_dataset(
    n_per_class: int = 24,
    *,
    fps: float = 25.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """生成物理一致的 9 类拳击动作合成骨架训练集（供冷启动数据增强与离线单测）。"""

    rng = np.random.default_rng(seed)
    xs: list[np.ndarray] = []
    ys: list[int] = []
    t_len = 35  # 1.4s @ 25fps
    t_pk = 17

    for cls_idx, label in enumerate(ACTION_CLASSES):
        for _ in range(n_per_class):
            poses = np.zeros((t_len, 2, NUM_HALPE_KPTS, 3), dtype=np.float32)
            scale = float(rng.uniform(55.0, 90.0))
            arm = scale * float(rng.uniform(1.6, 1.9))
            origin = np.array([rng.uniform(400, 700), rng.uniform(350, 500)], dtype=np.float32)
            opp_dist = scale * float(rng.uniform(2.0, 3.0))
            facing = 1.0 if rng.random() > 0.3 else -1.0

            is_rear = label == "rear_straight"
            hand_side: Literal["left", "right"] = "right" if is_rear else "left"
            hand_role: Literal["lead", "rear"] = "rear" if is_rear else "lead"

            # 构造逐帧关键点
            for t in range(t_len):
                tau = (t - t_pk) / float(fps)  # 秒
                # 脉冲包络
                if label == "lead_post":
                    env = float(np.clip(1.0 - max(0.0, abs(tau) - 0.18) / 0.14, 0.0, 1.0))
                elif label == "jab_double":
                    e1 = float(np.exp(-((tau + 0.28) / 0.08) ** 2))
                    e2 = float(np.exp(-(tau / 0.08) ** 2))
                    env = max(e1, e2)
                elif label == "lead_feint":
                    env = float(np.exp(-(tau / 0.07) ** 2)) * 0.50
                else:
                    env = float(np.exp(-(tau / 0.11) ** 2))

                noise = rng.normal(0.0, 0.025 * scale, size=(NUM_HALPE_KPTS, 2)).astype(np.float32)

                # 基础躯干与双脚（正架：左前右后）
                sh_l = origin + np.array([facing * 0.35 * scale, 0.0], dtype=np.float32)
                sh_r = origin + np.array([-facing * 0.35 * scale, 0.0], dtype=np.float32)
                if label in ("jab_power", "rear_straight"):
                    shift = facing * (0.20 if label == "jab_power" else 0.28) * scale * env
                    sh_l = sh_l + np.array([shift, 0.0], dtype=np.float32)
                    sh_r = sh_r + np.array([shift * 0.5, 0.0], dtype=np.float32)

                poses[t, 0, HALPE_NOSE, :2] = origin + np.array([facing * 0.1 * scale, -0.45 * scale])
                poses[t, 0, HALPE_L_SHOULDER, :2] = sh_l
                poses[t, 0, HALPE_R_SHOULDER, :2] = sh_r
                poses[t, 0, HALPE_L_HIP, :2] = sh_l + np.array([0.0, 1.4 * scale])
                poses[t, 0, HALPE_R_HIP, :2] = sh_r + np.array([0.0, 1.4 * scale])

                foot_step = facing * 0.25 * scale * env if label == "jab_power" else 0.0
                poses[t, 0, HALPE_L_ANKLE, :2] = sh_l + np.array([facing * 0.3 * scale + foot_step, 3.1 * scale])
                poses[t, 0, HALPE_R_ANKLE, :2] = sh_r + np.array([-facing * 0.3 * scale, 3.1 * scale])
                poses[t, 0, HALPE_L_BIG_TOE, :2] = poses[t, 0, HALPE_L_ANKLE, :2] + np.array([facing * 0.2 * scale, 0.05 * scale])
                poses[t, 0, HALPE_R_BIG_TOE, :2] = poses[t, 0, HALPE_R_ANKLE, :2] + np.array([facing * 0.2 * scale, 0.05 * scale])

                # 静止护颌手
                poses[t, 0, HALPE_R_ELBOW, :2] = sh_r + np.array([facing * 0.15 * scale, 0.65 * scale])
                poses[t, 0, HALPE_R_WRIST, :2] = sh_r + np.array([facing * 0.35 * scale, -0.05 * scale])
                poses[t, 0, HALPE_L_ELBOW, :2] = sh_l + np.array([facing * 0.15 * scale, 0.65 * scale])
                poses[t, 0, HALPE_L_WRIST, :2] = sh_l + np.array([facing * 0.35 * scale, -0.05 * scale])

                # 运动出拳手臂
                sh_act = sh_r if is_rear else sh_l
                el_i = HALPE_R_ELBOW if is_rear else HALPE_L_ELBOW
                wr_i = HALPE_R_WRIST if is_rear else HALPE_L_WRIST

                if label == "hook":
                    el_pos = sh_act + np.array([facing * (0.25 + 0.35 * env) * arm, (0.30 - 0.25 * env) * arm])
                    wr_pos = el_pos + np.array([facing * 0.25 * arm * env, (-0.10 + 0.35 * env) * arm])
                elif label == "uppercut":
                    el_pos = sh_act + np.array([facing * 0.25 * arm, (0.55 - 0.25 * env) * arm])
                    wr_pos = el_pos + np.array([facing * 0.30 * arm * env, (0.15 - 0.70 * env) * arm])
                elif label == "lead_paw":
                    el_pos = sh_act + np.array([facing * (0.25 + 0.35 * env) * arm, 0.25 * arm * (1.0 - 0.5 * env)])
                    wr_pos = sh_act + np.array([facing * (0.30 + 0.45 * env) * arm, 0.25 * arm * np.sin(tau * 12.0) * env])
                else:
                    reach = 0.28 + (0.68 if label != "lead_feint" else 0.45) * env
                    el_pos = sh_act + np.array([facing * 0.50 * reach * arm, 0.18 * (1.0 - env) * arm])
                    wr_pos = sh_act + np.array([facing * reach * arm, -0.03 * arm])

                poses[t, 0, el_i, :2] = el_pos
                poses[t, 0, wr_i, :2] = wr_pos
                poses[t, 0, :, :2] += noise
                poses[t, 0, :, 2] = 0.85

                # 对手位置
                opp_o = origin + np.array([facing * opp_dist, 0.0], dtype=np.float32)
                poses[t, 1, HALPE_NOSE, :2] = opp_o + np.array([-facing * 0.1 * scale, -0.45 * scale])
                poses[t, 1, HALPE_L_SHOULDER, :2] = opp_o + np.array([0.0, 0.0])
                poses[t, 1, HALPE_R_SHOULDER, :2] = opp_o + np.array([facing * 0.5 * scale, 0.0])
                poses[t, 1, HALPE_L_WRIST, :2] = opp_o + np.array([-facing * 0.35 * scale, -0.15 * scale])
                poses[t, 1, HALPE_R_WRIST, :2] = opp_o + np.array([-facing * 0.30 * scale, -0.15 * scale])
                poses[t, 1, :, 2] = 0.80

            pt, sub = class_label_to_fields(label)
            dwell = int(rng.uniform(260, 520)) if label == "lead_post" else int(rng.uniform(35, 110))
            ev = PunchEvent(
                event_id=f"SYN-{cls_idx}",
                actor="boxer_A",
                hand_side=hand_side,
                hand_role=hand_role,
                punch_type=pt,
                lead_subtype=sub,
                onset_ms=int((t_pk - 5) * 1000 / fps),
                peak_ms=int(t_pk * 1000 / fps),
                end_ms=int((t_pk + 6) * 1000 / fps),
                extension_dwell_ms=dwell,
                features={
                    "ext_ratio": float(rng.uniform(0.82, 0.96) if label not in ("hook", "uppercut", "lead_feint", "lead_paw") else rng.uniform(0.50, 0.72)),
                    "ext_gain": float(rng.uniform(0.35, 0.60) if label != "lead_feint" else rng.uniform(0.15, 0.28)),
                    "fwd_travel": float(rng.uniform(0.35, 0.65) if label not in ("hook", "uppercut", "lead_feint") else rng.uniform(0.12, 0.28)),
                    "up_travel": float(rng.uniform(0.35, 0.65) if label == "uppercut" else rng.uniform(-0.05, 0.15)),
                    "lat_span": float(rng.uniform(0.28, 0.55) if label in ("hook", "lead_paw") else rng.uniform(0.04, 0.16)),
                    "peak_wrist_vel": float(rng.uniform(3.8, 6.5) if label in ("jab_power", "rear_straight", "hook", "uppercut") else rng.uniform(1.8, 3.8)),
                    "retract_vel": float(rng.uniform(0.5, 1.5) if label == "lead_post" else rng.uniform(2.5, 5.5)),
                    "elbow_angle_deg": float(rng.uniform(148, 175) if pt == "straight" else rng.uniform(82, 118)),
                    "shoulder_turn_deg": float(rng.uniform(16, 36) if label in ("jab_power", "rear_straight", "hook") else rng.uniform(2, 10)),
                    "lead_foot_step": float(rng.uniform(0.16, 0.35) if label == "jab_power" else rng.uniform(0.0, 0.08)),
                    "duration_ms": float(dwell + rng.uniform(160, 260)),
                },
            )
            xs.append(extract_event_feature_vector(poses, ev, fps=fps, start_ms=0))
            ys.append(cls_idx)

    return np.stack(xs, axis=0), np.asarray(ys, dtype=np.int64)


def collect_samples_from_perception(
    perception: RoundPerception,
    poses_path: Path,
    *,
    only_human_verified: bool = False,
    min_unverified_conf: float = 0.72,
) -> tuple[list[np.ndarray], list[int]]:
    """从落盘的 perception.json + poses.npz 收集训练样本（支持 Studio 人工复核数据回流）。"""

    if not poses_path.exists():
        return [], []
    data = np.load(poses_path, allow_pickle=False)
    poses = data["poses"].astype(np.float32)
    fps = float(data["fps"].item()) if "fps" in data else perception.fps
    start_ms = int(data["start_ms"].item()) if "start_ms" in data else perception.start_ms

    xs: list[np.ndarray] = []
    ys: list[int] = []
    for ev in perception.events:
        if only_human_verified and not ev.human_verified:
            continue
        if ev.visibility == "poor":
            continue
        lbl = event_to_class_label(ev)
        if lbl is None or lbl not in CLASS_TO_IDX:
            continue
        if not ev.human_verified:
            pt_conf = float(ev.confidence.get("punch_type", 0.0))
            sub_conf = float(ev.confidence.get("lead_subtype", pt_conf)) if ev.hand_role == "lead" else pt_conf
            if min(pt_conf, sub_conf) < min_unverified_conf:
                continue
        feat = extract_event_feature_vector(poses, ev, fps=fps, start_ms=start_ms)
        xs.append(feat)
        ys.append(CLASS_TO_IDX[lbl])
    return xs, ys
