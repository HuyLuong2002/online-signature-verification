"""T4 – DTW lõi cho SVC2004.

Quy ước: các hàm ở đây trả về **khoảng cách** (nhỏ = giống). Hệ thống
``src.dtw_system.DTWVerifier`` đổi sang điểm lớn = giống theo giao diện ``Verifier``.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np


def _cost(a: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Khoảng cách Euclid giữa từng điểm của a (N, D) và B (K, M, D) → (K, N, M)."""
    a2 = (a * a).sum(-1)[None, :, None]
    b2 = (B * B).sum(-1)[:, None, :]
    ab = np.einsum("nd,kmd->knm", a, B, optimize=True)
    return np.sqrt(np.maximum(a2 + b2 - 2.0 * ab, 0.0))


def _accumulate(C: np.ndarray) -> np.ndarray:
    """Ma trận chi phí tích lũy D (K, N+1, M+1), tính theo đường chéo để vectorize."""
    K, N, M = C.shape
    D = np.full((K, N + 1, M + 1), np.inf, dtype=C.dtype)
    D[:, 0, 0] = 0.0
    for d in range(2, N + M + 1):
        i = np.arange(max(1, d - M), min(N, d - 1) + 1)
        j = d - i
        best = np.minimum(np.minimum(D[:, i - 1, j - 1], D[:, i - 1, j]), D[:, i, j - 1])
        D[:, i, j] = C[:, i - 1, j - 1] + best
    return D


def dtw_batch(query: np.ndarray, refs: Sequence[np.ndarray], band: float | None = None,
              chunk: int = 32) -> np.ndarray:
    """Khoảng cách DTW giữa ``query`` và từng chuỗi trong ``refs``, chuẩn hóa theo N + M.

    ``band``: ràng buộc Sakoe–Chiba theo tỉ lệ (vd. 0.2); ``None`` = không ràng buộc.
    """
    query = np.asarray(query, dtype=np.float32)
    N = len(query)
    out = np.empty(len(refs), dtype=np.float64)
    order = np.argsort([len(r) for r in refs])
    for s in range(0, len(order), chunk):
        idx = order[s:s + chunk]
        lens = np.array([len(refs[k]) for k in idx])
        M = int(lens.max())
        B = np.zeros((len(idx), M, query.shape[1]), dtype=np.float32)
        for r, k in enumerate(idx):
            B[r, :lens[r]] = refs[k]
        C = _cost(query, B)
        if band is not None:
            ii = (np.arange(N) / max(N - 1, 1))[None, :, None]
            jj = np.arange(M)[None, None, :] / np.maximum(lens - 1, 1)[:, None, None]
            C = np.where(np.abs(ii - jj) > band, np.inf, C).astype(np.float32)
        D = _accumulate(C)
        out[idx] = D[np.arange(len(idx)), N, lens] / (N + lens)
    return out


def dtw_distance(a: np.ndarray, b: np.ndarray, band: float | None = None) -> float:
    return float(dtw_batch(a, [b], band=band)[0])


def dtw_path(a: np.ndarray, b: np.ndarray) -> tuple[float, np.ndarray]:
    """Khoảng cách DTW và đường căn chỉnh (L, 2) gồm các cặp chỉ số (i, j)."""
    D = _accumulate(_cost(np.asarray(a, np.float32), np.asarray(b, np.float32)[None]))[0]
    i, j = len(a), len(b)
    path = [(i - 1, j - 1)]
    while (i, j) != (1, 1):
        steps = [(i - 1, j - 1), (i - 1, j), (i, j - 1)]
        i, j = min(steps, key=lambda p: D[p] if p[0] > 0 and p[1] > 0 else np.inf)
        path.append((i - 1, j - 1))
    return float(D[-1, -1] / (len(a) + len(b))), np.array(path[::-1])


def align_pair(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Căn chỉnh hai chuỗi theo đường DTW, trả về hai chuỗi cùng độ dài L."""
    _, path = dtw_path(a, b)
    return a[path[:, 0]], b[path[:, 1]]
