"""T2 – Giao thức đánh giá và các chỉ số FAR, FRR, EER, aEER, DET.

Đây là nơi lấy số liệu chính thức của đồ án; ``dtw_baseline`` và ``train`` (Siamese RNN)
đều import từ đây để mọi hệ thống được chấm theo cùng một cách.

Chia người (writer-independent, chia theo người như [1]):
  - train: USER1–50   cập nhật trọng số mạng
  - val:   USER51–62  chọn epoch, siêu tham số, ngưỡng cho demo
  - eval:  USER63–83  báo cáo kết quả cuối, chạy một lần cho mỗi cấu hình

Giao thức cho mỗi người u trong tập đánh giá (theo [1], thích nghi cho MOBISIG):
  - Đăng ký: ``n_enroll`` chữ ký thật đầu tiên của phiên 1 (1 / 4 / 10)
  - Thật: 30 chữ ký thật của phiên 2 và 3
  - Skilled: 20 chữ ký giả của u
  - Random: chữ ký thật số 1 của mọi người khác trong cùng tập
  - 1vs1: mỗi cặp (đăng ký, kiểm tra) là một điểm; 4vs1: trung bình 4 điểm

Quy ước điểm: ``higher_is_genuine=False`` cho khoảng cách (DTW, nhỏ = giống),
``higher_is_genuine=True`` cho xác suất (Siamese RNN, lớn = giống).

Định dạng điểm dùng chung: ``{user: {"genuine": M, "skilled": M, "random": M}}``,
M là ma trận (n_enroll, n_test). Lưu ra ``.npz`` với khóa ``f"{user}_{kind}"``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

from .data import Signature, group_by_owner

Scores = dict[int, dict[str, np.ndarray]]
KINDS = ("genuine", "skilled", "random")

# ---------------------------------------------------------------------------
# Chia người
# ---------------------------------------------------------------------------

SPLITS: dict[str, tuple[int, ...]] = {
    "train": tuple(range(1, 51)),
    "val": tuple(range(51, 63)),
    "eval": tuple(range(63, 84)),
}


def split_users(name: str) -> list[int]:
    """Danh sách người của một tập; ``"dev"`` = train + val (dùng cho chuẩn hóa toàn cục)."""
    if name == "dev":
        return list(SPLITS["train"] + SPLITS["val"])
    if name not in SPLITS:
        raise ValueError(f"Tập không hợp lệ: {name} (chọn train / val / eval / dev)")
    return list(SPLITS[name])


def forger_crossings(sigs: Sequence[Signature], users_a: Iterable[int],
                     users_b: Iterable[int]) -> list[tuple[int, int]]:
    """Các cặp (chủ chữ ký, người ký giả) mà hai người thuộc hai tập khác nhau.

    Dùng để kiểm tra rò rỉ: người ký giả cho người eval không nên nằm trong train.
    """
    a, b = set(users_a), set(users_b)
    out = {(s.owner, s.writer) for s in sigs if not s.genuine
           and ((s.owner in a and s.writer in b) or (s.owner in b and s.writer in a))}
    return sorted(out)


# ---------------------------------------------------------------------------
# FAR, FRR, EER
# ---------------------------------------------------------------------------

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
    (FAR thấp nhất), giữ đúng cách tính của bản DTW ban đầu.
    """
    thr, far, frr = error_rates(genuine, impostor, higher_is_genuine)
    k = int(np.argmin(np.abs(far - frr)))
    return 100.0 * float((far[k] + frr[k]) / 2), float(thr[k])


def eer(genuine, impostor, higher_is_genuine: bool = False) -> float:
    """EER (%) với ngưỡng chung."""
    return eer_point(genuine, impostor, higher_is_genuine)[0]


def eer_threshold(genuine, impostor, higher_is_genuine: bool = False) -> float:
    """Ngưỡng tại EER (dùng cho T9: chọn trên tập validation, không chọn trên eval)."""
    return eer_point(genuine, impostor, higher_is_genuine)[1]


def far_frr_at(genuine, impostor, threshold: float,
               higher_is_genuine: bool = False) -> tuple[float, float]:
    """FAR, FRR (%) tại một ngưỡng cố định, ví dụ ngưỡng chọn trên validation."""
    g = np.asarray(genuine, dtype=np.float64).ravel()
    im = np.asarray(impostor, dtype=np.float64).ravel()
    if higher_is_genuine:
        accept_g, accept_im = g >= threshold, im >= threshold
    else:
        accept_g, accept_im = g <= threshold, im <= threshold
    return 100.0 * float(accept_im.mean()), 100.0 * float(1.0 - accept_g.mean())


def user_eer(scores: Scores, impostor: str, higher_is_genuine: bool = False) -> float:
    """aEER (%) theo [2]: trung bình EER của từng người (ngưỡng riêng, chọn a posteriori)."""
    vals = [eer(s["genuine"], s[impostor], higher_is_genuine) for s in scores.values()]
    return float(np.mean(vals))


def per_user_eer(scores: Scores, impostor: str, higher_is_genuine: bool = False) -> dict[int, float]:
    """EER (%) của từng người, dùng để vẽ boxplot."""
    return {u: eer(s["genuine"], s[impostor], higher_is_genuine) for u, s in scores.items()}


# ---------------------------------------------------------------------------
# Giao thức
# ---------------------------------------------------------------------------

@dataclass
class Trials:
    enroll: list[Signature]
    genuine: list[Signature]
    skilled: list[Signature]
    random: list[Signature] = field(default_factory=list)

    def tests(self) -> dict[str, list[Signature]]:
        return {"genuine": self.genuine, "skilled": self.skilled, "random": self.random}


def build_trials(sigs: Sequence[Signature], users: Iterable[int] | None = None,
                 n_enroll: int = 4, test_sessions: Sequence[int] = (2, 3)) -> dict[int, Trials]:
    """Giao thức cho từng người. ``test_sessions=(2,)`` + ``n_enroll=15`` tái lập [2]."""
    groups = group_by_owner(sigs)
    users = sorted(groups if users is None else users)
    missing = [u for u in users if u not in groups]
    if missing:
        raise ValueError(f"Không có dữ liệu của người: {missing}")
    first_gen = {u: groups[u]["genuine"][0] for u in users}
    trials = {}
    for u in users:
        gen = groups[u]["genuine"]
        s1 = [s for s in gen if s.session == 1]
        if n_enroll > len(s1):
            raise ValueError(f"Phiên 1 chỉ có {len(s1)} chữ ký thật")
        trials[u] = Trials(
            enroll=s1[:n_enroll],
            genuine=[s for s in gen if s.session in test_sessions],
            skilled=list(groups[u]["skilled"]),
            random=[first_gen[v] for v in users if v != u],
        )
    return trials


def aggregate(scores: Scores, mode: str = "mean") -> Scores:
    """``"1vs1"``: giữ mọi cặp; ``"mean"`` (4vs1 như [1]) / ``"min"`` / ``"max"``:
    gộp các chữ ký đăng ký thành 1 điểm cho mỗi chữ ký kiểm tra.

    Với điểm "cao = thật" (RNN), dùng ``"max"`` thay cho ``"min"`` nếu muốn lấy cặp giống nhất.
    """
    fns = {
        "1vs1": lambda m: np.asarray(m).ravel(),
        "mean": lambda m: np.asarray(m).mean(0),
        "min": lambda m: np.asarray(m).min(0),
        "max": lambda m: np.asarray(m).max(0),
    }
    if mode not in fns:
        raise ValueError(f"mode không hợp lệ: {mode}")
    agg = fns[mode]
    return {u: {k: agg(v) for k, v in d.items()} for u, d in scores.items()}


def pooled(scores: Scores, kind: str) -> np.ndarray:
    """Gộp điểm của một loại kiểm tra qua mọi người (đầu vào cho EER ngưỡng chung)."""
    return np.concatenate([np.asarray(s[kind]).ravel() for s in scores.values()])


def summarize(scores: Scores, higher_is_genuine: bool = False) -> dict[str, float]:
    """EER (ngưỡng chung) và aEER (ngưỡng riêng) cho skilled và random, đơn vị %."""
    g = pooled(scores, "genuine")
    return {
        "EER_skilled": eer(g, pooled(scores, "skilled"), higher_is_genuine),
        "EER_random": eer(g, pooled(scores, "random"), higher_is_genuine),
        "aEER_skilled": user_eer(scores, "skilled", higher_is_genuine),
        "aEER_random": user_eer(scores, "random", higher_is_genuine),
    }


def summarize_modes(scores: Scores, higher_is_genuine: bool = False,
                    modes: Sequence[str] | None = None) -> list[dict]:
    """Bảng kết quả theo từng chế độ gộp điểm; với 1 chữ ký đăng ký chỉ có ``1vs1``."""
    n_enroll = next(iter(next(iter(scores.values())).values())).shape[0]
    if modes is None:
        modes = ["1vs1"] if n_enroll == 1 else ["1vs1", "mean"]
    return [{"n_enroll": n_enroll, "mode": m,
             **summarize(aggregate(scores, m), higher_is_genuine)} for m in modes]


def trial_counts(scores: Scores) -> dict[str, int]:
    """Tổng số điểm của mỗi loại (để đối chiếu với giao thức)."""
    return {k: int(sum(np.asarray(s[k]).size for s in scores.values())) for k in KINDS}


# ---------------------------------------------------------------------------
# Lưu / đọc điểm
# ---------------------------------------------------------------------------

def save_scores(path: str | Path, scores: Scores) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{f"{u}_{k}": np.asarray(v) for u, d in scores.items()
                                 for k, v in d.items()})


def load_scores(path: str | Path) -> Scores:
    out: Scores = {}
    with np.load(path) as z:
        for key in z.files:
            u, kind = key.split("_", 1)
            out.setdefault(int(u), {})[kind] = z[key]
    return dict(sorted(out.items()))


# ---------------------------------------------------------------------------
# Đường DET
# ---------------------------------------------------------------------------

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
