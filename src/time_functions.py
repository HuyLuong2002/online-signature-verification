"""T3 – Hàm thời gian (time functions) theo Bảng I của [1] + kênh riêng của MOBISIG.

Bảng I của [1] (23 hàm), trích xuất từ x, y và áp lực z:
   1–7   x, y, z, θ (góc tiếp tuyến), v (tốc độ), ρ (log bán kính cong), a (gia tốc)
   8–14  đạo hàm bậc 1 của 1–7
  15–16  đạo hàm bậc 2 của x, y
  17     vr: tỉ số tốc độ min / max trong cửa sổ 5 mẫu
  18–19  α (góc giữa hai mẫu liên tiếp) và đạo hàm của nó
  20–21  sin α, cos α
  22–23  tỉ số độ dài nét / bề rộng trong cửa sổ 5 và 7 mẫu

MOBISIG dùng ngón tay, nên "áp lực" z là giá trị pressure của Android (0–1).
Kênh bổ sung: diện tích ngón tay, gia tốc kế, con quay. Lưu ý: ~34% file có
con quay toàn 0 (thiết bị không ghi), nên bộ có gyro chỉ để thí nghiệm.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np

from .data import COL, Signature, normalize_xy, resample_time

EPS = 1e-8

TF23 = (
    "x", "y", "z", "theta", "v", "rho", "a",
    "dx", "dy", "dz", "dtheta", "dv", "drho", "da",
    "ddx", "ddy",
    "vr", "alpha", "dalpha", "sin", "cos", "r5", "r7",
)
TF11 = ("x", "y", "z", "theta", "v", "rho", "a", "dx", "dy", "ddx", "ddy")
FINGER = ("fa", "dfa")
IMU_ACC = ("accx", "accy", "accz")
IMU_GYRO = ("gyrx", "gyry", "gyrz")

FEATURE_SETS: dict[str, tuple[str, ...]] = {
    # Bộ của [1]
    "tf11": TF11,
    "tf23": TF23,
    # Bộ mở rộng cho MOBISIG
    "tf23+fa": TF23 + FINGER,
    "tf23+fa+acc": TF23 + FINGER + IMU_ACC,
    "tf23+fa+imu": TF23 + FINGER + IMU_ACC + IMU_GYRO,
    # Bộ đặc trưng cục bộ dùng cho DTW trong [2] (Bảng 4)
    "xy": ("x", "y"),
    "x1y1": ("x1", "y1"),
    "x2y2": ("x2", "y2"),
    "xyx1y1x2y2": ("x", "y", "x1", "y1", "x2", "y2"),
    "xyx1y1x2y2pp1": ("x", "y", "x1", "y1", "x2", "y2", "z", "p1"),
}


# ---------------------------------------------------------------------------
# Các phép toán cơ bản trên chuỗi 1 chiều
# ---------------------------------------------------------------------------

def deriv(f: np.ndarray) -> np.ndarray:
    """Đạo hàm hồi quy bậc 2 (cửa sổ ±2 mẫu), cách tính chuẩn cho hàm thời gian
    trong các hệ thống của nhóm BiDA [1]: ḟ_n = Σ_τ τ(f_{n+τ} − f_{n−τ}) / (2 Σ_τ τ²)."""
    p = np.pad(f, 2, mode="edge")
    return ((p[3:-1] - p[1:-3]) + 2.0 * (p[4:] - p[:-4])) / 10.0


def diff_keep(f: np.ndarray) -> np.ndarray:
    """Sai phân bậc 1 giữ nguyên độ dài (như x1, y1 trong [2])."""
    return np.diff(f, append=f[-1]) if len(f) > 1 else np.zeros_like(f)


def _windows(f: np.ndarray, w: int) -> np.ndarray:
    h = w // 2
    p = np.pad(f, h, mode="edge")
    return np.lib.stride_tricks.sliding_window_view(p, w)


def _stroke_ratio(x: np.ndarray, y: np.ndarray, w: int, max_ratio: float = 50.0) -> np.ndarray:
    seg = np.hypot(np.diff(x, prepend=x[0]), np.diff(y, prepend=y[0]))
    length = _windows(seg, w)[:, 1:].sum(1)
    xw = _windows(x, w)
    width = xw.max(1) - xw.min(1)
    # Nét thẳng đứng có bề rộng ~0, chặn trên để tỉ số không bùng nổ.
    return np.minimum(length / np.maximum(width, EPS), max_ratio)


# ---------------------------------------------------------------------------
# Trích xuất
# ---------------------------------------------------------------------------

def compute_all(sig: Signature | np.ndarray, xy_norm: str = "height",
                resample_hz: float | None = None) -> dict[str, np.ndarray]:
    """Tính mọi hàm thời gian có thể, trả về dict tên → mảng (N,)."""
    data = sig.data if isinstance(sig, Signature) else np.asarray(sig)
    data = data.astype(np.float64)
    if resample_hz:
        data = resample_time(data, data[:, COL["timestamp"]], resample_hz)

    xy = normalize_xy(data[:, [COL["x"], COL["y"]]], xy_norm)
    x, y = xy[:, 0], xy[:, 1]
    z = data[:, COL["pressure"]]

    dx, dy, dz = deriv(x), deriv(y), deriv(z)
    theta = np.unwrap(np.arctan2(dy, dx))
    v = np.hypot(dx, dy)
    dtheta = deriv(theta)
    rho = np.log((v + EPS) / (np.abs(dtheta) + EPS))
    dv = deriv(v)
    a = np.hypot(dv, v * dtheta)

    vw = _windows(v, 5)
    vr = vw.min(1) / np.maximum(vw.max(1), EPS)

    alpha = np.arctan2(np.diff(y, append=y[-1]), np.diff(x, append=x[-1]))
    if len(alpha) > 1:
        alpha[-1] = alpha[-2]
    alpha = np.unwrap(alpha)

    fa = data[:, COL["fingerarea"]]
    x1, y1 = diff_keep(x), diff_keep(y)
    return {
        "x": x, "y": y, "z": z, "theta": theta, "v": v, "rho": rho, "a": a,
        "dx": dx, "dy": dy, "dz": dz, "dtheta": dtheta, "dv": dv,
        "drho": deriv(rho), "da": deriv(a),
        "ddx": deriv(dx), "ddy": deriv(dy),
        "vr": vr, "alpha": alpha, "dalpha": deriv(alpha),
        "sin": np.sin(alpha), "cos": np.cos(alpha),
        "r5": _stroke_ratio(x, y, 5), "r7": _stroke_ratio(x, y, 7),
        "fa": fa, "dfa": deriv(fa),
        "accx": data[:, COL["accelx"]], "accy": data[:, COL["accely"]],
        "accz": data[:, COL["accelz"]],
        "gyrx": data[:, COL["gyrox"]], "gyry": data[:, COL["gyroy"]],
        "gyrz": data[:, COL["gyroz"]],
        "x1": x1, "y1": y1, "x2": diff_keep(x1), "y2": diff_keep(y1),
        "p1": diff_keep(z),
    }


def resolve(feature_set: str | Sequence[str]) -> tuple[str, ...]:
    if isinstance(feature_set, str):
        if feature_set not in FEATURE_SETS:
            raise KeyError(f"Bộ đặc trưng không tồn tại: {feature_set}. Có: {list(FEATURE_SETS)}")
        return FEATURE_SETS[feature_set]
    return tuple(feature_set)


def zscore(feat: np.ndarray) -> np.ndarray:
    """Chuẩn hóa từng kênh về trung bình 0, độ lệch chuẩn 1 trong một chữ ký.
    Kênh hằng (vd. con quay toàn 0) giữ nguyên giá trị 0."""
    mu = feat.mean(0, keepdims=True)
    sd = feat.std(0, keepdims=True)
    return (feat - mu) / np.where(sd < 1e-6, 1.0, sd)


def extract(sig: Signature | np.ndarray, feature_set: str | Sequence[str] = "tf23",
            normalize: str = "signature", xy_norm: str = "height",
            resample_hz: float | None = None) -> np.ndarray:
    """Trích ma trận đặc trưng (N, D) float32 cho một chữ ký.

    ``normalize``: ``"signature"`` = z-score từng kênh trong chữ ký;
    ``"none"`` = giữ nguyên (dùng kèm ``ChannelNormalizer`` fit trên tập dev).
    """
    names = resolve(feature_set)
    allf = compute_all(sig, xy_norm=xy_norm, resample_hz=resample_hz)
    feat = np.stack([allf[n] for n in names], axis=1)
    if normalize == "signature":
        feat = zscore(feat)
    elif normalize != "none":
        raise ValueError(f"normalize không hợp lệ: {normalize}")
    return np.nan_to_num(feat).astype(np.float32)


def extract_many(sigs: Sequence[Signature], feature_set: str | Sequence[str] = "tf23",
                 **kw) -> list[np.ndarray]:
    return [extract(s, feature_set, **kw) for s in sigs]


class ChannelNormalizer:
    """Chuẩn hóa từng kênh bằng thống kê toàn cục (fit trên người thuộc tập dev).

    Dùng khi muốn giữ thông tin biên độ tuyệt đối giữa các chữ ký; tham số được lưu
    ra JSON để xuất cùng mô hình (T9).
    """

    def __init__(self, names: Sequence[str] | None = None):
        self.names = tuple(names) if names else None
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None

    def fit(self, feats: Sequence[np.ndarray]) -> "ChannelNormalizer":
        allf = np.concatenate(feats, axis=0).astype(np.float64)
        self.mean = allf.mean(0)
        sd = allf.std(0)
        self.std = np.where(sd < 1e-6, 1.0, sd)
        return self

    def transform(self, feat: np.ndarray) -> np.ndarray:
        return ((feat - self.mean) / self.std).astype(np.float32)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({
            "names": list(self.names) if self.names else None,
            "mean": self.mean.tolist(), "std": self.std.tolist(),
        }, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ChannelNormalizer":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        obj = cls(d["names"])
        obj.mean, obj.std = np.array(d["mean"]), np.array(d["std"])
        return obj
