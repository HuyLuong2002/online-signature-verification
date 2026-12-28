"""T3 – Hàm thời gian cho SVC2004.

``deriv()`` là đạo hàm hồi quy bậc 2, dùng chung cho HMM, DTW và đặc trưng toàn cục.
``handbook_functions()`` trả 14 hàm (Task 2) hoặc 12 hàm (Task 1) theo Handbook mục 10.4.
``dtw_features()`` dựng các bộ hàm đã chuẩn hóa z cho hệ thống DTW.
"""
from __future__ import annotations

import numpy as np

from .svc_data import SvcSignature, align

EPS = 1e-8
PRESSURE_FEATS = {"hb14", "p", "angle"}


def deriv(f: np.ndarray) -> np.ndarray:
    """Đạo hàm hồi quy bậc 2 (cửa sổ ±2 mẫu):
    ḟ_n = Σ_τ τ(f_{n+τ} − f_{n−τ}) / (2 Σ_τ τ²)."""
    p = np.pad(f, 2, mode="edge")
    return ((p[3:-1] - p[1:-3]) + 2.0 * (p[4:] - p[:-4])) / 10.0


def zscore(feat: np.ndarray) -> np.ndarray:
    """Chuẩn hóa từng kênh về trung bình 0, độ lệch chuẩn 1 trong một chữ ký."""
    mu = feat.mean(0, keepdims=True)
    sd = feat.std(0, keepdims=True)
    return (feat - mu) / np.where(sd < 1e-6, 1.0, sd)


def handbook_functions(sig: SvcSignature, use_pressure: bool = True) -> np.ndarray:
    """(N, 14) với Task 2 hoặc (N, 12) khi không có / không dùng áp lực, chưa chuẩn hóa."""
    x, y = align(sig.channel("x"), sig.channel("y"))
    dx, dy = deriv(x), deriv(y)
    v = np.hypot(dx, dy)
    theta = np.unwrap(np.arctan2(dy, dx))
    dtheta = deriv(theta)
    rho = np.log(np.clip(v / (np.abs(dtheta) + EPS), 1e-3, 1e5))   # log bán kính cong
    dv = deriv(v)
    a = np.hypot(dv, v * dtheta)                                    # gia tốc tiếp tuyến + hướng tâm
    funcs = [x, y]
    if use_pressure and sig.has_pressure:
        funcs.append(sig.channel("pressure"))
    funcs += [theta, v, rho, a]
    base = np.stack(funcs, axis=1)
    return np.concatenate([base, np.stack([deriv(f) for f in base.T], axis=1)], axis=1)


def dtw_features(sig: SvcSignature, feat: str, penup: bool = True) -> np.ndarray:
    """(N, D): bộ hàm ``feat`` đã chuẩn hóa z. ``penup=False``: bỏ các điểm nhấc bút."""
    if not penup:
        sig = sig.without_penup()
    names = feat.split("+")
    if not sig.has_pressure and PRESSURE_FEATS & set(names + [feat]):
        raise ValueError(f"{feat}: cần áp lực / góc bút, chỉ có ở Task 2")
    if feat in ("hb12", "hb14"):
        return zscore(handbook_functions(sig, use_pressure=feat == "hb14"))
    x, y = align(sig.channel("x"), sig.channel("y"))
    get = {"xy": lambda: [x, y], "dxdy": lambda: [deriv(x), deriv(y)],
           "p": lambda: [sig.channel("pressure")],
           "angle": lambda: [sig.channel("azimuth"), sig.channel("altitude")]}
    unknown = [n for n in names if n not in get]
    if unknown:
        raise ValueError(f"Bộ hàm không hỗ trợ: {feat}")
    return zscore(np.stack([c for n in names for c in get[n]()], axis=1))
