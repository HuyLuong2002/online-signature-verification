"""T5 – Hệ thống HMM trên hàm thời gian, theo Handbook of Biometrics ch.10, mục 10.4.

Đây là hệ thống mà Fierrez & Ortega-Garcia (đội 19 của SVC2004) nộp vào cuộc thi.

Trích đặc trưng (mục 10.4, "Function-Based Approach"):
  1. trừ tâm khối, xoay theo góc tiếp tuyến trung bình của quỹ đạo;
  2. 7 hàm thời gian x, y, p, θ (góc tiếp tuyến), v (độ lớn vận tốc), ρ (log bán kính cong),
     a (độ lớn gia tốc) + đạo hàm bậc 1 của cả 7 → 14 hàm (Task 1 không có p → 12 hàm);
  3. chuẩn hóa từng hàm về trung bình 0, độ lệch chuẩn 1 (mặc định ``feat_norm="signature"``:
     tính riêng trên từng chữ ký). Cách hiểu khác của chữ "claim-dependent" trong sách là lấy
     thống kê từ các chữ ký đăng ký của người được khai báo (``feat_norm="claim"``); thử trên
     Task 2 (3 lượt đầu, N=2, M=32) cho EER skilled 17.2% so với 10.1% của cách mặc định.
Mô hình: mỗi người một HMM trái sang phải, không nhảy cóc trạng thái, phát xạ là hỗn hợp
Gauss (GMM, hiệp phương sai chéo). Điểm = log p(O | λ) / Ns.

Số trạng thái N và số Gauss M chọn bằng cross-validation theo người. Nhiều Gauss (M = 16–64)
cho kết quả tốt hơn hẳn ít Gauss (M = 2): EER skilled Task 2 khoảng 10% so với khoảng 27%.

Khởi tạo: chia đều mỗi chữ ký đăng ký thành N đoạn, đoạn thứ i gán cho trạng thái i,
k-means trong từng trạng thái để lấy M thành phần Gauss; sau đó chạy Baum-Welch.

Chạy thử: ``python -m src.hmm_system --task 2 --states 2 --mix 32``
"""
from __future__ import annotations

import argparse
import logging
import warnings
from typing import Sequence

import numpy as np

from .svc_data import Signatures, SvcSignature, load_svc
from .time_functions import deriv

EPS = 1e-8
logging.getLogger("hmmlearn").setLevel(logging.ERROR)   # bỏ cảnh báo "Degenerate mixture covariance"


# ---------------------------------------------------------------------------
# Hàm thời gian theo Handbook ch.10
# ---------------------------------------------------------------------------

def align(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Trừ tâm khối rồi xoay sao cho góc tiếp tuyến trung bình bằng 0."""
    x = x - x.mean()
    y = y - y.mean()
    dx, dy = np.diff(x), np.diff(y)
    step = np.hypot(dx, dy)
    moving = step > 0
    if moving.any():
        ang = np.arctan2(np.sin(np.arctan2(dy[moving], dx[moving])).mean(),
                         np.cos(np.arctan2(dy[moving], dx[moving])).mean())
        c, s = np.cos(-ang), np.sin(-ang)
        x, y = c * x - s * y, s * x + c * y
    return x, y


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


# ---------------------------------------------------------------------------
# HMM
# ---------------------------------------------------------------------------

class HMMVerifier:
    """Hệ thống HMM; giao diện theo ``svc_protocol.Verifier``."""

    needs_fit = False

    def __init__(self, states: int = 2, mix: int = 32, n_iter: int = 15, use_pressure: bool = True,
                 norm: str = "none", feat_norm: str = "signature", min_covar: float = 1e-2, seed: int = 0):
        if norm not in ("none", "enroll"):
            raise ValueError("norm phải là 'none' hoặc 'enroll'")
        self.states, self.mix, self.n_iter = states, mix, n_iter
        self.use_pressure, self.norm = use_pressure, norm
        if feat_norm not in ("claim", "signature"):
            raise ValueError("feat_norm phải là 'claim' hoặc 'signature'")
        self.feat_norm = feat_norm
        self.min_covar, self.seed = min_covar, seed
        self._cache: dict[tuple[int, int], np.ndarray] = {}

    def fit(self, sigs: Signatures, users: Sequence[int]) -> "HMMVerifier":
        return self                      # mỗi người một mô hình, không học gì từ người khác

    def features(self, sig: SvcSignature) -> np.ndarray:
        """Hàm thời gian chưa chuẩn hóa (có cache)."""
        key = (sig.user, sig.index)
        if key not in self._cache:
            self._cache[key] = handbook_functions(sig, self.use_pressure)
        return self._cache[key]

    def _normalize(self, f: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
        if self.feat_norm == "signature":             # z-score riêng từng chữ ký
            mu, sd = f.mean(0), f.std(0)
            sd = np.where(sd > EPS, sd, 1.0)
        return (f - mu) / sd

    # -- khởi tạo theo chia đều đoạn ------------------------------------------
    def _init_params(self, seqs: list[np.ndarray]):
        from sklearn.cluster import KMeans
        N, M = self.states, self.mix
        D = seqs[0].shape[1]
        means = np.zeros((N, M, D))
        covars = np.ones((N, M, D))
        weights = np.full((N, M), 1.0 / M)
        for i in range(N):
            frames = np.concatenate([s[int(round(i * len(s) / N)):int(round((i + 1) * len(s) / N))]
                                     for s in seqs])
            m = min(M, len(frames))
            km = KMeans(m, n_init=3, random_state=self.seed).fit(frames)
            for j in range(M):
                pts = frames[km.labels_ == j] if j < m else frames
                means[i, j] = pts.mean(0) if len(pts) else frames.mean(0)
                covars[i, j] = np.maximum(pts.var(0) if len(pts) > 1 else frames.var(0), self.min_covar)
                weights[i, j] = max(len(pts), 1)
            weights[i] /= weights[i].sum()
        avg_len = np.mean([len(s) for s in seqs])
        stay = float(np.clip(1.0 - N / avg_len, 0.5, 0.99))
        trans = np.zeros((N, N))
        for i in range(N - 1):
            trans[i, i], trans[i, i + 1] = stay, 1.0 - stay
        trans[-1, -1] = 1.0
        start = np.zeros(N)
        start[0] = 1.0
        return start, trans, means, covars, weights

    def enroll(self, refs: Sequence[SvcSignature]):
        from hmmlearn.hmm import GMMHMM
        raw = [self.features(s) for s in refs]
        allf = np.concatenate(raw)
        mu, sd = allf.mean(0), allf.std(0)
        sd = np.where(sd > EPS, sd, 1.0)
        seqs = [self._normalize(f, mu, sd) for f in raw]
        X, lengths = np.concatenate(seqs), [len(s) for s in seqs]
        start, trans, means, covars, weights = self._init_params(seqs)
        model = GMMHMM(n_components=self.states, n_mix=self.mix, covariance_type="diag",
                       n_iter=self.n_iter, init_params="", params="tmcw",
                       min_covar=self.min_covar, random_state=self.seed)
        model.startprob_, model.transmat_ = start, trans
        model.means_, model.covars_, model.weights_ = means, covars, weights
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                model.fit(X, lengths)
                ok = all(np.isfinite(a).all() for a in (model.transmat_, model.means_, model.covars_,
                                                        model.weights_))
            except (ValueError, np.linalg.LinAlgError):
                ok = False
            if not ok:                       # Baum-Welch hỏng (ít dữ liệu): giữ mô hình khởi tạo
                model.startprob_, model.transmat_ = start, trans
                model.means_, model.covars_, model.weights_ = means, covars, weights
        offset = 0.0
        if self.norm == "enroll":            # chuẩn hóa điểm theo người: trừ điểm TB của mẫu đăng ký
            offset = float(np.mean([model.score(s) / len(s) for s in seqs]))
        return model, offset, mu, sd

    def score(self, model, sig: SvcSignature) -> float:
        hmm, offset, mu, sd = model
        O = self._normalize(self.features(sig), mu, sd)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ll = hmm.score(O) / len(O)
        return float(max(ll, -1e6) - offset)


def main(argv: Sequence[str] | None = None) -> None:
    from .svc_protocol import format_summary, get_trials, run_trials, summarize
    ap = argparse.ArgumentParser(description="HMM trên SVC2004 (một bộ tham số, không CV)")
    ap.add_argument("--task", type=int, default=2, choices=(1, 2))
    ap.add_argument("--states", type=int, default=2)
    ap.add_argument("--mix", type=int, default=32)
    ap.add_argument("--norm", default="none", choices=("none", "enroll"))
    ap.add_argument("--no-pressure", action="store_true")
    ap.add_argument("--users", type=int, default=40, help="chạy thử với N người đầu")
    args = ap.parse_args(argv)
    sigs = load_svc(args.task)
    trials = [t for t in get_trials() if t.user <= args.users]
    sys_ = HMMVerifier(args.states, args.mix, use_pressure=not args.no_pressure, norm=args.norm)
    print(format_summary(summarize(run_trials(sys_, sigs, trials, verbose=True)),
                         f"HMM T{args.task} N={args.states} M={args.mix}"))


if __name__ == "__main__":
    main()
