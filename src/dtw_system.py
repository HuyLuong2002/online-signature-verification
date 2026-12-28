"""T4 – Hệ thống DTW trên SVC2004, theo giao diện ``svc_protocol.Verifier``.

Với 5 mẫu đăng ký, mẫu đại diện là mẫu có khoảng cách trung bình tới 4 mẫu còn lại nhỏ nhất.
Chữ ký kiểm tra cho vector

    v = [d_min / m_min, d_max / m_max, d_tmpl / m_tmpl]

trong đó ``m`` là trung bình khoảng cách tương ứng giữa các mẫu đăng ký với nhau.
Ba cách ra điểm (lớn = giống):

- ``min``: −v₁
- ``mean3``: −trung bình của v
- ``team6``: PCA còn 1 chiều + hồi quy logistic (học trong ``fit()`` trên người train)

``fit()`` cũng hiệu chuẩn điểm về [0, 1] bằng logistic. EER theo (người, lượt) không đổi khi
biến đổi đơn điệu; điểm [0, 1] dùng khi ghép với hệ thống khác.

Chạy thử: ``python -m src.dtw_system --task 2 --feat dxdy+p --scoring min``
"""
from __future__ import annotations

import argparse
from typing import Sequence

import numpy as np

from .dtw_baseline import dtw_batch, dtw_distance
from .svc_data import Signatures, SvcSignature, load_svc
from .svc_protocol import Trial, get_trials
from .time_functions import dtw_features

SCORINGS = ("min", "mean3", "team6")


class DTWVerifier:
    """DTW kiểu đội 6; khoảng cách được cache theo (mẫu, chữ ký kiểm tra)."""

    def __init__(self, feat: str = "hb12", band: float | None = 0.1, scoring: str = "min",
                 penup: bool = True, neg: str = "random", trials: Sequence[Trial] | None = None):
        if scoring not in SCORINGS:
            raise ValueError(f"scoring phải thuộc {SCORINGS}")
        if neg not in ("random", "random+skilled"):
            raise ValueError("neg phải là 'random' hoặc 'random+skilled'")
        self.feat, self.band, self.scoring, self.penup, self.neg = feat, band, scoring, penup, neg
        self.needs_fit = scoring == "team6"
        self.w = {"min": np.array([-1.0, 0.0, 0.0]), "mean3": np.full(3, -1 / 3), "team6": None}[scoring]
        self.calib = None
        self.used_users: set[int] = set()
        self._trials = list(trials) if trials is not None else None
        self._seq: dict[tuple[int, int], np.ndarray] = {}
        self._dist: dict[tuple[tuple[int, int], tuple[int, int]], float] = {}
        self._sigs: Signatures | None = None

    def _trials_or_default(self) -> list[Trial]:
        if self._trials is None:
            self._trials = get_trials()
        return self._trials

    def _sequence(self, sig: SvcSignature) -> np.ndarray:
        key = (sig.user, sig.index)
        if key not in self._seq:
            self._seq[key] = dtw_features(sig, self.feat, self.penup)
        return self._seq[key]

    def _distance(self, ref: SvcSignature, query: SvcSignature) -> float:
        a, b = (ref.user, ref.index), (query.user, query.index)
        key = (a, b)
        if key not in self._dist:
            self._dist[key] = dtw_distance(self._sequence(ref), self._sequence(query), band=self.band)
            self._dist[(b, a)] = self._dist[key]
        return self._dist[key]

    def _ensure_row(self, ref: SvcSignature, queries: Sequence[SvcSignature]) -> None:
        missing = [q for q in queries if ((ref.user, ref.index), (q.user, q.index)) not in self._dist]
        if not missing:
            return
        d = dtw_batch(self._sequence(ref), [self._sequence(q) for q in missing], band=self.band)
        for q, val in zip(missing, d):
            self._dist[((ref.user, ref.index), (q.user, q.index))] = float(val)
            self._dist[((q.user, q.index), (ref.user, ref.index))] = float(val)

    def enroll(self, refs: Sequence[SvcSignature]):
        refs = list(refs)
        self._ensure_all_refs(refs)
        n = len(refs)
        R = np.array([[self._distance(refs[i], refs[j]) for j in range(n)] for i in range(n)])
        off = ~np.eye(n, dtype=bool)
        mean_d = np.where(off, R, 0.0).sum(1) / (n - 1)
        tmpl = int(np.argmin(mean_d))
        norm = np.array([np.where(off, R, np.inf).min(1).mean(),
                         np.where(off, R, -np.inf).max(1).mean(),
                         mean_d[tmpl]])
        return refs, tmpl, norm

    def _ensure_all_refs(self, refs: Sequence[SvcSignature]) -> None:
        for i, ref in enumerate(refs):
            self._ensure_row(ref, refs[i + 1:])

    def vector(self, model, sig: SvcSignature) -> np.ndarray:
        refs, tmpl, norm = model
        self._ensure_row_for_query(refs, sig)
        d = np.array([self._distance(ref, sig) for ref in refs])
        v = np.array([d.min(), d.max(), d[tmpl]]) / np.where(norm == 0, 1.0, norm)
        if not np.isfinite(v).all():
            raise ValueError(f"Khoảng cách không hữu hạn tới U{sig.user}S{sig.index}")
        return v

    def _ensure_row_for_query(self, refs: Sequence[SvcSignature], sig: SvcSignature) -> None:
        for ref in refs:
            self._ensure_row(ref, [sig])

    def fit(self, sigs: Signatures, users: Sequence[int]) -> "DTWVerifier":
        from sklearn.linear_model import LogisticRegression

        self._sigs = sigs
        users = set(users)
        X, y = [], []
        self.used_users = set()
        for t in self._trials_or_default():
            if t.user not in users:
                continue
            model = self.enroll([sigs[(t.user, s)] for s in t.enroll])
            neg = [k for k in t.test_keys("random") if k[0] in users]
            if self.neg == "random+skilled":
                neg += t.test_keys("skilled")
            for keys, label in ((t.test_keys("genuine"), 1), (neg, 0)):
                for k in keys:
                    X.append(self.vector(model, sigs[k]))
                    y.append(label)
                    self.used_users.add(k[0])
                    self.used_users.add(t.user)
        if not X:
            raise ValueError("fit() không có mẫu: kiểm tra users và file lượt thử")
        X, y = np.asarray(X), np.asarray(y)
        if self.scoring == "team6":
            w = np.linalg.svd(X - X.mean(0), full_matrices=False)[2][0]
            self.w = -w if w.sum() > 0 else w
        raw = X @ self.w
        lr = LogisticRegression(class_weight="balanced").fit(raw[:, None], y)
        self.calib = float(lr.coef_[0, 0]), float(lr.intercept_[0])
        if self.calib[0] <= 0:
            raise ValueError(f"{self.feat} {self.scoring}: bộ phân lớp ngược chiều")
        return self

    def score(self, model, sig: SvcSignature) -> float:
        if self.w is None:
            raise RuntimeError("scoring='team6' cần gọi fit() trước khi score()")
        s = float(self.vector(model, sig) @ self.w)
        if self.calib is None:
            return s
        return float(1.0 / (1.0 + np.exp(-(self.calib[0] * s + self.calib[1]))))


def main(argv: Sequence[str] | None = None) -> None:
    from .svc_protocol import format_summary, run_trials, summarize

    ap = argparse.ArgumentParser(description="DTW trên SVC2004 (một bộ tham số, không CV)")
    ap.add_argument("--task", type=int, default=2, choices=(1, 2))
    ap.add_argument("--feat", default=None, help="mặc định: hb12 (Task 1) hoặc dxdy+p (Task 2)")
    ap.add_argument("--band", type=float, default=0.1)
    ap.add_argument("--scoring", default="min", choices=SCORINGS)
    ap.add_argument("--no-band", action="store_true")
    ap.add_argument("--users", type=int, default=40, help="chạy thử với N người đầu")
    args = ap.parse_args(argv)
    feat = args.feat or ("hb12" if args.task == 1 else "dxdy+p")
    band = None if args.no_band else args.band
    sigs = load_svc(args.task)
    trials = [t for t in get_trials() if t.user <= args.users]
    sys_ = DTWVerifier(feat=feat, band=band, scoring=args.scoring, trials=trials)
    if sys_.needs_fit:
        sys_.fit(sigs, sorted({t.user for t in trials}))
    print(format_summary(summarize(run_trials(sys_, sigs, trials, verbose=True)),
                         f"DTW T{args.task} {feat} {args.scoring}"))


if __name__ == "__main__":
    main()
