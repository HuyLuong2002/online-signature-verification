"""T2 – Các chỉ số FAR, FRR, EER và đường DET.

``svc_protocol`` dùng ``eer()`` để chấm từng (người, lượt) theo giao thức SVC2004.
Quy ước điểm: ``higher_is_genuine=False`` cho khoảng cách (nhỏ = giống),
``higher_is_genuine=True`` cho điểm tương đồng (lớn = giống).
"""
from __future__ import annotations

from typing import Mapping

import numpy as np


def _as_distance(genuine, impostor, higher_is_genuine: bool) -> tuple[np.ndarray, np.ndarray]:
    """Đưa về quy ước khoảng cách: chấp nhận khi điểm <= ngưỡng."""
    g = np.asarray(genuine, dtype=np.float64).ravel()
    im = np.asarray(impostor, dtype=np.float64).ravel()
    if len(g) == 0 or len(im) == 0:
        raise ValueError("Cần ít nhất một điểm thật và một điểm giả")
    return (-g, -im) if higher_is_genuine else (g, im)


def error_rates(genuine, impostor, higher_is_genuine: bool = False
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """FAR, FRR (tỉ lệ 0–1) tại mọi ngưỡng là một giá trị điểm có trong dữ liệu.

    Trả về ``(thresholds, far, frr)``, ngưỡng ở thang điểm gốc, sắp theo chiều
    FAR tăng dần (càng dễ chấp nhận). Chấp nhận khi điểm <= ngưỡng (khoảng cách)
    hoặc điểm >= ngưỡng (``higher_is_genuine=True``).
    """
    g, im = _as_distance(genuine, impostor, higher_is_genuine)
    thr = np.unique(np.concatenate([g, im]))
    frr = 1.0 - np.searchsorted(np.sort(g), thr, side="right") / len(g)
    far = np.searchsorted(np.sort(im), thr, side="right") / len(im)
    return (-thr if higher_is_genuine else thr), far, frr


def eer_point(genuine, impostor, higher_is_genuine: bool = False) -> tuple[float, float]:
    """``(EER %, ngưỡng)`` tại điểm |FAR − FRR| nhỏ nhất; EER = (FAR + FRR) / 2.

    Nếu nhiều ngưỡng cùng có |FAR − FRR| nhỏ nhất thì lấy ngưỡng khó tính nhất
    (FAR thấp nhất).
    """
    thr, far, frr = error_rates(genuine, impostor, higher_is_genuine)
    k = int(np.argmin(np.abs(far - frr)))
    return 100.0 * float((far[k] + frr[k]) / 2), float(thr[k])


def eer(genuine, impostor, higher_is_genuine: bool = False) -> float:
    """EER (%) với ngưỡng chung."""
    return eer_point(genuine, impostor, higher_is_genuine)[0]


def eer_threshold(genuine, impostor, higher_is_genuine: bool = False) -> float:
    """Ngưỡng tại EER."""
    return eer_point(genuine, impostor, higher_is_genuine)[1]


def far_frr_at(genuine, impostor, threshold: float,
               higher_is_genuine: bool = False) -> tuple[float, float]:
    """FAR, FRR (%) tại một ngưỡng cố định."""
    g = np.asarray(genuine, dtype=np.float64).ravel()
    im = np.asarray(impostor, dtype=np.float64).ravel()
    if higher_is_genuine:
        accept_g, accept_im = g >= threshold, im >= threshold
    else:
        accept_g, accept_im = g <= threshold, im <= threshold
    return 100.0 * float(accept_im.mean()), 100.0 * float(1.0 - accept_g.mean())


def det_curve(genuine, impostor, higher_is_genuine: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """``(FAR, FRR)`` (tỉ lệ 0–1) khi quét ngưỡng, FAR tăng dần, FRR giảm dần."""
    _, far, frr = error_rates(genuine, impostor, higher_is_genuine)
    return far, frr


_DET_TICKS = (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4)


def plot_det(curves: Mapping[str, tuple[np.ndarray, np.ndarray]], ax=None,
             title: str | None = None, mark_eer: bool = True):
    """Vẽ đường DET trên thang probit.

    ``curves``: ``{nhãn: (far, frr)}`` lấy từ ``det_curve``. Trục hoành là FAR,
    trục tung là FRR (%), mốc 0.1–40%. Đường càng gần góc dưới trái càng tốt.
    """
    import matplotlib.pyplot as plt
    from scipy.stats import norm

    if ax is None:
        _, ax = plt.subplots(figsize=(5.2, 5.2))
    lo, hi = 1e-4, 1 - 1e-4
    for label, (far, frr) in curves.items():
        x = norm.ppf(np.clip(far, lo, hi))
        y = norm.ppf(np.clip(frr, lo, hi))
        k = int(np.argmin(np.abs(np.asarray(far) - np.asarray(frr))))
        e = 100 * (far[k] + frr[k]) / 2
        line, = ax.plot(x, y, label=f"{label} (EER {e:.2f}%)" if mark_eer else label)
        if mark_eer:
            ax.plot(x[k], y[k], "o", color=line.get_color(), ms=4)
    ticks = norm.ppf(_DET_TICKS)
    labels = [f"{100 * t:g}" for t in _DET_TICKS]
    ax.set_xticks(ticks, labels)
    ax.set_yticks(ticks, labels)
    lim = (norm.ppf(0.0005), norm.ppf(0.5))
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.plot(lim, lim, color="0.75", lw=0.8, ls="--")
    ax.set_xlabel("FAR – tỉ lệ chấp nhận sai (%)")
    ax.set_ylabel("FRR – tỉ lệ từ chối sai (%)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")
    if title:
        ax.set_title(title)
    return ax
