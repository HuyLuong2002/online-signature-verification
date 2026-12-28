"""Bản cải tiến (v2) dùng cho demo: đặc trưng của DTW v2 và HMM v2 cho một chữ ký.

Cùng công thức với mục 7 của ``kaggle/svc2004_kaggle_v2.ipynb`` (nơi học tham số và đánh giá):

  - DTW v2: log tỉ số khoảng cách tới mẫu gần nhất của nhiều bộ hàm, log mẫu số chuẩn hóa (độ ổn định
    của 5 mẫu đăng ký), chênh lệch số điểm và số nét;
  - HMM v2: mô hình nền học từ nhiều người, điều chỉnh MAP các trung bình theo 5 mẫu đăng ký; đặc trưng
    là tỉ số log-likelihood và TB, SD của tỉ số này khi bỏ lần lượt từng mẫu đăng ký ra.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.special import logsumexp

from .dtw_baseline import dtw_batch
from .svc_data import SvcSignature
from .time_functions import dtw_features, handbook_functions, zscore

MIN_DISTANCE = 1e-6                    # tránh log(0) khi hai chữ ký trùng khít


# ---------------------------------------------------------------------------
# DTW v2
# ---------------------------------------------------------------------------

def smooth(sig: SvcSignature, sigma: float) -> SvcSignature:
    """Lọc nhiễu Gauss tọa độ (và áp lực), riêng từng nét để không trộn qua chỗ nhấc bút."""
    d = sig.data.copy()
    starts = np.flatnonzero(np.r_[True, d[1:, 3] == 0])
    for a, b in zip(starts, np.r_[starts[1:], len(d)]):
        for c in (0, 1, 6) if sig.has_pressure else (0, 1):
            d[a:b, c] = gaussian_filter1d(d[a:b, c], sigma, mode="nearest")
    return SvcSignature(sig.user, sig.index, d)


def sequence(sig: SvcSignature, feat: str) -> np.ndarray:
    """Bộ hàm DTW; đuôi ``~1.5`` nghĩa là lọc nhiễu trước với độ lệch chuẩn 1.5 mẫu."""
    name, _, sigma = feat.partition("~")
    return dtw_features(smooth(sig, float(sigma)) if sigma else sig, name)


def enroll_norm(refs: Sequence[SvcSignature], feat: str, band: float) -> np.ndarray:
    """[TB khoảng cách tới mẫu gần nhất, TB khoảng cách tới mẫu đại diện] giữa các mẫu đăng ký."""
    seqs, n = [sequence(s, feat) for s in refs], len(refs)
    R = np.full((n, n), np.nan)
    for i in range(n - 1):
        R[i, i + 1:] = R[i + 1:, i] = dtw_batch(seqs[i], seqs[i + 1:], band=band)
    return np.array([np.nanmin(R, axis=1).mean(), np.nanmean(R, axis=1).min()])


def nearest_distance(refs: Sequence[SvcSignature], sig: SvcSignature, feat: str, band: float) -> float:
    d = dtw_batch(sequence(sig, feat), [sequence(s, feat) for s in refs], band=band)
    return max(float(d.min()), MIN_DISTANCE)


def length_stats(sig: SvcSignature) -> np.ndarray:
    return np.array([np.log(len(sig)), np.log1p((sig.channel("button") == 0).sum())])


# ---------------------------------------------------------------------------
# HMM v2
# ---------------------------------------------------------------------------

def hmm_sequence(sig: SvcSignature) -> np.ndarray:
    return zscore(handbook_functions(sig))


class BackgroundHMM:
    """HMM nền trái sang phải, phát xạ GMM chéo; mảng ``(trạng thái, Gauss, hàm)``."""

    def __init__(self, means: np.ndarray, precisions: np.ndarray, logweights: np.ndarray,
                 stay: float, move: float, relevance: float):
        self.means, self.prec, self.logw = means, precisions, logweights
        self.stay, self.move, self.relevance = stay, move, relevance
        self.states = len(means)

    def _components(self, X: np.ndarray, n: int, means: np.ndarray) -> np.ndarray:
        m, prec = means[n], self.prec[n]
        quad = (X * X) @ prec.T - 2 * X @ (m * prec).T + (m * m * prec).sum(1)
        return self.logw[n] + 0.5 * (np.log(prec).sum(1) - X.shape[1] * np.log(2 * np.pi) - quad)

    def _stats(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Thống kê bậc 0 và bậc 1; chữ ký chia đều thành ``states`` đoạn."""
        seg = np.minimum(np.arange(len(q)) * self.states // len(q), self.states - 1)
        c, f = np.zeros(self.means.shape[:2]), np.zeros(self.means.shape)
        for n in range(self.states):
            X = q[seg == n]
            r = self._components(X, n, self.means)
            r = np.exp(r - logsumexp(r, 1, keepdims=True))
            c[n], f[n] = r.sum(0), r.T @ X
        return c, f

    def adapt(self, seqs: Sequence[np.ndarray]) -> np.ndarray:
        """Điều chỉnh MAP các trung bình; trọng số và phương sai giữ như mô hình nền."""
        stats = [self._stats(q) for q in seqs]
        c, f = sum(s[0] for s in stats), sum(s[1] for s in stats)
        return (f + self.relevance * self.means) / (c + self.relevance)[..., None]

    def loglik(self, q: np.ndarray, means: np.ndarray) -> float:
        """log p(O | λ) / số điểm (thuật toán tiến)."""
        B = np.stack([logsumexp(self._components(q, n, means), 1) for n in range(self.states)], axis=1)
        a = np.full(self.states, -np.inf)
        a[0] = B[0, 0]
        for b in B[1:]:
            a = np.logaddexp(a + self.stay, np.r_[-np.inf, a[:-1] + self.move]) + b
        return float(logsumexp(a) / len(q))

    def llr(self, q: np.ndarray, means: np.ndarray) -> float:
        """Tỉ số log-likelihood giữa mô hình riêng và mô hình nền."""
        return self.loglik(q, means) - self.loglik(q, self.means)

    def enroll(self, seqs: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """(trung bình đã điều chỉnh, [TB, SD] tỉ số của từng mẫu khi mô hình học từ 4 mẫu còn lại)."""
        loo = [self.llr(q, self.adapt([s for j, s in enumerate(seqs) if j != i])) for i, q in enumerate(seqs)]
        return self.adapt(seqs), np.array([np.mean(loo), np.std(loo)])
