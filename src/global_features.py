"""T6 – Hệ thống đặc trưng toàn cục + cửa sổ Parzen, theo Handbook of Biometrics ch.10, mục 10.4.

  - Đặc trưng: các đặc trưng tính được từ dữ liệu SVC2004 trong Bảng 10.1 (100 đặc trưng gốc;
    bỏ những đặc trưng cần phạm vi thu nhận của thiết bị, cần ngưỡng độ cong không được nêu,
    hoặc trùng nghĩa). Số thứ tự trong ``FEATURES`` là hạng của đặc trưng trong Bảng 10.1.
  - Chuẩn hóa: trung bình và độ lệch chuẩn tính trên chữ ký thật của các người dùng để học
    (``fit``), không dùng người đang kiểm tra.
  - Xếp hạng: khoảng cách Mahalanobis vô hướng giữa trung bình của từng người và phân bố chung,
    S(F_k) = Σ_i Σ_j |d_i − d_j| (công thức 10.1), cũng chỉ trên người dùng để học.
  - So khớp: mật độ Parzen Gauss từ 5 vector đăng ký, điểm = log mật độ (bỏ hằng số).

Dữ liệu SVC2004 chỉ ghi một điểm khi nhấc bút (không có quỹ đạo lúc nhấc bút), nên các đặc
trưng "khi nhấc bút" được tính trên các đoạn nối giữa hai nét.

Chạy thử: ``python -m src.global_features --task 2 --n-feat 40``
"""
from __future__ import annotations

import argparse
from typing import Sequence

import numpy as np

from .svc_data import FS, Signatures, SvcSignature, load_svc
from .time_functions import deriv

EPS = 1e-9


def _count_sign_changes(f: np.ndarray) -> int:
    s = np.sign(f[np.abs(f) > EPS])
    return int((s[1:] != s[:-1]).sum()) if len(s) > 1 else 0


def _count_local_max(f: np.ndarray) -> int:
    return int(((f[1:-1] > f[:-2]) & (f[1:-1] >= f[2:])).sum()) if len(f) > 2 else 0


def _stroke_ranges(f: np.ndarray, down: np.ndarray) -> float:
    """Δ = Σ (max − min) trên từng nét bút chạm (định nghĩa Δx, Δy của Bảng 10.1)."""
    total, start = 0.0, None
    for i, d in enumerate(np.append(down, False)):
        if d and start is None:
            start = i
        elif not d and start is not None:
            seg = f[start:i]
            total += float(seg.max() - seg.min())
            start = None
    return total


def _pen_down_starts(down: np.ndarray) -> np.ndarray:
    return np.flatnonzero(down & ~np.r_[False, down[:-1]])


def _pen_up_starts(down: np.ndarray) -> np.ndarray:
    return np.flatnonzero(~down & np.r_[False, down[:-1]])


def extract(sig: SvcSignature) -> dict[str, float]:
    """Vector đặc trưng toàn cục của một chữ ký (khóa = tên ngắn, xem ``FEATURES``)."""
    x, y = sig.channel("x").astype(float), sig.channel("y").astype(float)
    down = sig.channel("button") > 0
    if not down.any():
        down = np.ones(len(x), bool)
    n = len(x)
    dt = 1.0 / FS
    Ts = max(n - 1, 1) * dt
    Tw = max(down.sum(), 1) * dt
    vx, vy = deriv(x) / dt, deriv(y) / dt
    ax, ay = deriv(vx) / dt, deriv(vy) / dt
    jx, jy = deriv(ax) / dt, deriv(ay) / dt
    v = np.hypot(vx, vy)
    a = np.hypot(ax, ay)
    j = np.hypot(jx, jy)
    at = deriv(v) / dt                                           # gia tốc tiếp tuyến
    ac = np.sqrt(np.maximum(a ** 2 - at ** 2, 0))                # gia tốc hướng tâm
    xmin, xmax, ymin, ymax = x.min(), x.max(), y.min(), y.max()
    W, H = xmax - xmin + EPS, ymax - ymin + EPS
    Dx = _stroke_ranges(x, down) + EPS
    Dy = _stroke_ranges(y, down) + EPS
    Amin = W * H
    pd = _pen_down_starts(down)
    pu = _pen_up_starts(down)
    first_pd = pd[0] if len(pd) else 0
    last_pu = pu[-1] if len(pu) else n - 1
    up_seg = ~down                                               # điểm nhấc bút / đoạn nối
    vbar = v[down].mean()
    vxmax, vymax, vmax, amax = np.abs(vx).max() + EPS, np.abs(vy).max() + EPS, v.max() + EPS, a.max() + EPS
    ang = np.arctan2(vy, vx)[v > EPS]
    hist = np.histogram(ang, bins=8, range=(-np.pi, np.pi))[0] / max(len(ang), 1)
    xy = np.stack([x, y], 1)
    sub = xy[:: max(1, n // 200)]
    maxdist = np.sqrt(((sub[:, None] - sub[None]) ** 2).sum(-1)).max()
    t_idx = lambda i: i * dt / Tw
    f = {
        "Ts": Ts,                                                 # 1 tổng thời gian ký
        "n_penup": float(len(pu)),                                # 2 số lần nhấc bút
        "sign_dxdy": float(_count_sign_changes(vx) + _count_sign_changes(vy)),   # 3
        "jerk_avg": j.mean(),                                     # 4
        "std_ay": ay.std(),                                       # 5
        "std_vy": vy.std(),                                       # 6
        "std_y_Dy": y.std() / Dy,                                 # 7
        "nmax_x": float(_count_local_max(x)),                     # 8
        "std_ax": ax.std(),                                       # 9
        "std_vx": vx.std(),                                       # 10
        "jrms": np.sqrt((j ** 2).mean()),                         # 11
        "nmax_y": float(_count_local_max(y)),                     # 12
        "t_2nd_pd": (pd[1] * dt / Ts) if len(pd) > 1 else 0.0,    # 13
        "vbar_vxmax": vbar / vxmax,                               # 14
        "Amin_DxDy": Amin / (Dx * Dy),                            # 15
        "xlpu_xmax": (x[last_pu] - xmax) / Dx,                    # 16
        "x1pd_xmin": (x[first_pd] - xmin) / Dx,                   # 17
        "ylpu_ymin": (y[last_pu] - ymin) / Dy,                    # 18
        "y1pd_ymin": (y[first_pd] - ymin) / Dy,                   # 19
        "Twv_H": Tw * vbar / H,                                   # 20
        "Twv_W": Tw * vbar / W,                                   # 21
        "Tw_Ts": Tw / Ts,                                         # 22
        "vbar_vymax": vbar / vymax,                               # 23
        "ylpu_ymax": (y[last_pu] - ymax) / Dy,                    # 24
        "T_slope_ratio": ((vx * vy > 0).sum() + 1) / ((vx * vy < 0).sum() + 1),  # 25
        "vbar_vmax": vbar / vmax,                                 # 26
        "y1pd_ymax": (y[first_pd] - ymax) / Dy,                   # 27
        "xlpu_xmin": (x[last_pu] - xmin) / Dx,                    # 28
        "vrms_vmax": np.sqrt((v ** 2).mean()) / vmax,             # 29
        "WDy_HDx": W * Dy / (H * Dx),                             # 30
        "vxy_corr": (vx * vy).mean() / vmax ** 2,                 # 31
        "T_vy_pos_up": (up_seg & (vy > 0)).sum() * dt / Tw,       # 32
        "n_vx0": float(_count_sign_changes(vx)),                  # 33
        **{f"dir_s{k + 1}": float(hist[k]) for k in range(8)},    # 34, 51, 56, 57, 61, 63, 66, 73
        "T_vx_pos": (vx > 0).sum() * dt / Tw,                     # 40
        "T_vx_neg_up": (up_seg & (vx < 0)).sum() * dt / Tw,       # 41
        "T_vx_pos_up": (up_seg & (vx > 0)).sum() * dt / Tw,       # 42
        "n_vy0": float(_count_sign_changes(vy)),                  # 44
        "arms_amax": np.sqrt((a ** 2).mean()) / amax,             # 45
        "std_x_Dx": x.std() / Dx,                                 # 46
        "atrms_amax": np.sqrt((at ** 2).mean()) / amax,           # 48
        "T_vy_neg_up": (up_seg & (vy < 0)).sum() * dt / Tw,       # 50
        "t_3rd_pd": (pd[2] * dt / Ts) if len(pd) > 2 else 0.0,    # 52
        "maxdist_Amin": maxdist / Amin,                           # 53
        "T_vx_neg": (vx < 0).sum() * dt / Tw,                     # 58
        "T_vy_pos": (vy > 0).sum() * dt / Tw,                     # 59
        "T_vy_neg": (vy < 0).sum() * dt / Tw,                     # 60
        "t_vxmin": t_idx(int(np.argmin(vx))),                     # 62
        "T_1st_pu": ((pd[pd > pu[0]][0] - pu[0]) * dt / Tw) if len(pu) and (pd > pu[0]).any() else 0.0,  # 64
        "t_vxmax": t_idx(int(np.argmax(vx))),                     # 68
        "acrms_amax": np.sqrt((ac ** 2).mean()) / amax,           # 69
        "t_vmax": t_idx(int(np.argmax(v))),                       # 82
        "t_vymin": t_idx(int(np.argmin(vy))),                     # 87
        "t_vymax": t_idx(int(np.argmax(vy))),                     # 90
    }
    return {k: float(np.nan_to_num(val, nan=0.0, posinf=0.0, neginf=0.0)) for k, val in f.items()}


def feature_matrix(sigs: Sequence[SvcSignature]) -> np.ndarray:
    return np.array([list(extract(s).values()) for s in sigs])


def ranking_scores(Z: np.ndarray, owners: np.ndarray) -> np.ndarray:
    """S(F_k) của công thức 10.1 trên ma trận đã chuẩn hóa z (mỗi cột một đặc trưng)."""
    users = np.unique(owners)
    mu_all, sd_all = Z.mean(0), Z.std(0) + EPS
    d = np.abs(np.array([Z[owners == u].mean(0) for u in users]) - mu_all) / sd_all  # (U, K)
    return np.abs(d[:, None, :] - d[None, :, :]).sum((0, 1))


class GlobalParzenVerifier:
    """Hệ thống đặc trưng toàn cục + Parzen; giao diện theo ``svc_protocol.Verifier``."""

    needs_fit = True

    def __init__(self, n_feat: int = 40, h: float = 0.5, bandwidth: str = "global", clip: float = 5.0,
                 sd_floor: float = 0.1):
        if bandwidth not in ("global", "user"):
            raise ValueError("bandwidth phải là 'global' hoặc 'user'")
        self.n_feat, self.h, self.bandwidth, self.clip, self.sd_floor = n_feat, h, bandwidth, clip, sd_floor
        self._cache: dict[tuple[int, int], np.ndarray] = {}
        self.mu = self.sd = self.order = None

    def raw(self, sig: SvcSignature) -> np.ndarray:
        key = (sig.user, sig.index)
        if key not in self._cache:
            self._cache[key] = np.array(list(extract(sig).values()))
        return self._cache[key]

    def fit(self, sigs: Signatures, users: Sequence[int]) -> "GlobalParzenVerifier":
        keys = [k for k in sigs if k[0] in set(users) and sigs[k].genuine]
        X = np.array([self.raw(sigs[k]) for k in keys])
        owners = np.array([k[0] for k in keys])
        self.mu, self.sd = X.mean(0), X.std(0) + EPS
        self.order = np.argsort(-ranking_scores(self._z_all(X), owners))
        return self

    def _z_all(self, X: np.ndarray) -> np.ndarray:
        return np.clip((X - self.mu) / self.sd, -self.clip, self.clip)

    def vector(self, sig: SvcSignature) -> np.ndarray:
        if self.order is None:
            raise RuntimeError("Gọi fit() trước")
        return self._z_all(self.raw(sig))[self.order[: self.n_feat]]

    def enroll(self, refs: Sequence[SvcSignature]):
        V = np.array([self.vector(s) for s in refs])
        if self.bandwidth == "user":                   # cửa sổ theo độ phân tán của chính người đó
            bw = self.h * np.maximum(V.std(0), self.sd_floor)
        else:                                          # cửa sổ chung, tăng theo số chiều
            bw = np.full(V.shape[1], self.h * np.sqrt(self.n_feat))
        return V, bw

    def score(self, model, sig: SvcSignature) -> float:
        V, bw = model
        e = -0.5 * (((V - self.vector(sig)) / bw) ** 2).sum(1) - np.log(bw).sum()
        return float(e.max() + np.log(np.exp(e - e.max()).mean()))


def _feature_names() -> tuple[str, ...]:
    demo = np.zeros((10, 4))
    demo[:, 0], demo[:, 1], demo[:, 3] = np.arange(10), np.arange(10) ** 1.5, 1
    return tuple(extract(SvcSignature(0, 1, demo)).keys())


FEATURES = _feature_names()


def main(argv: Sequence[str] | None = None) -> None:
    from .svc_data import users_of
    from .svc_protocol import format_summary, get_trials, run_trials, summarize, user_folds
    ap = argparse.ArgumentParser(description="Đặc trưng toàn cục + Parzen trên SVC2004 (CV 4 fold, một bộ tham số)")
    ap.add_argument("--task", type=int, default=2, choices=(1, 2))
    ap.add_argument("--n-feat", type=int, default=40)
    ap.add_argument("--h", type=float, default=0.5)
    ap.add_argument("--bandwidth", default="global", choices=("global", "user"))
    args = ap.parse_args(argv)
    sigs, trials = load_svc(args.task), get_trials()
    table = {}
    for tr_u, te_u in user_folds(users_of(sigs)):
        sys_ = GlobalParzenVerifier(args.n_feat, args.h, args.bandwidth).fit(sigs, tr_u)
        table.update(run_trials(sys_, sigs, trials, te_u))
    print(f"{len(FEATURES)} đặc trưng có sẵn")
    print(format_summary(summarize(table), f"Global T{args.task} K={args.n_feat} h={args.h} {args.bandwidth}"))


if __name__ == "__main__":
    main()
