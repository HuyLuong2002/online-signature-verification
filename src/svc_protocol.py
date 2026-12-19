"""T2 – Giao thức đánh giá SVC2004 và module chấm điểm.

Giao thức (Yeung et al. 2004, mục 4.1), cho mỗi người u trong 40 người:
  - 10 lượt (trial); mỗi lượt đăng ký bằng 5 chữ ký thật chọn ngẫu nhiên trong S1–S10
  - kiểm tra: 10 chữ ký thật S11–S20, 20 chữ ký giả skilled S21–S40,
    20 chữ ký giả random = 1 chữ ký thật (chọn ngẫu nhiên) của 20 người khác
  - hệ thống trả về điểm, càng lớn càng giống (SVC2004 yêu cầu trong [0, 1]; EER theo từng
    (người, lượt) không đổi khi biến đổi đơn điệu nên ở đây không bắt buộc)
  - EER tính cho từng (người, lượt) với skilled và random riêng; báo cáo TB / SD / max / min
    trên 40 × 10 giá trị, giống trang kết quả SVC2004. Thêm EER ngưỡng chung (gộp mọi điểm).

Mọi hệ thống dùng chung một file lượt thử (``results/svc2004_trials.json``), như ban tổ chức
dùng chung tập ngẫu nhiên cho mọi đội.

Một hệ thống cần có:
  ``needs_fit``           True nếu ``fit`` học từ người khác (khi đó CV phải fit lại mỗi fold)
  ``fit(sigs, users)``    học tham số chung từ các người ``users`` (chỉ dùng chữ ký thật)
  ``enroll(list_sig)``    → mô hình của một người từ 5 chữ ký đăng ký
  ``score(model, sig)``   → float, lớn = giống

Chạy: ``python -m src.svc_protocol --make-trials`` để tạo file lượt thử.
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Protocol, Sequence

import numpy as np

from .evaluation import eer
from .svc_data import N_GENUINE, N_USERS, Signatures, SvcSignature

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
DEFAULT_TRIALS = RESULTS_DIR / "svc2004_trials.json"
KINDS = ("genuine", "skilled", "random")
IMPOSTORS = ("skilled", "random")


# ---------------------------------------------------------------------------
# Lượt thử
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Trial:
    user: int
    trial: int                               # 0–9
    enroll: tuple[int, ...]                  # chỉ số chữ ký đăng ký (trong 1–10)
    genuine: tuple[int, ...]                 # 11–20
    skilled: tuple[int, ...]                 # 21–40
    random: tuple[tuple[int, int], ...]      # (người khác, chỉ số chữ ký thật 1–20)

    def test_keys(self, kind: str) -> list[tuple[int, int]]:
        if kind == "random":
            return [tuple(r) for r in self.random]
        return [(self.user, s) for s in getattr(self, kind)]


def make_trials(users: Sequence[int] = tuple(range(1, N_USERS + 1)), n_trials: int = 10,
                n_enroll: int = 5, n_random: int = 20, seed: int = 2004) -> list[Trial]:
    """Sinh lượt thử theo giao thức SVC2004; cùng seed thì cùng kết quả."""
    rng = np.random.default_rng(seed)
    users = list(users)
    out = []
    for u in users:
        others = [v for v in users if v != u]
        if len(others) < n_random:
            raise ValueError(f"Cần ít nhất {n_random + 1} người để lấy {n_random} chữ ký random")
        for t in range(n_trials):
            enroll = tuple(sorted(int(s) for s in rng.choice(np.arange(1, 11), n_enroll, replace=False)))
            rand_users = rng.choice(others, n_random, replace=False)
            rand = tuple((int(v), int(rng.integers(1, N_GENUINE + 1))) for v in rand_users)
            out.append(Trial(u, t, enroll, tuple(range(11, 21)), tuple(range(21, 41)), rand))
    return out


def save_trials(trials: Sequence[Trial], path: str | Path = DEFAULT_TRIALS, **meta) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = {"protocol": "SVC2004 (Yeung et al. 2004, sec. 4.1)", **meta,
           "trials": [asdict(t) for t in trials]}
    path.write_text(json.dumps(doc, indent=1), encoding="utf-8")


def load_trials(path: str | Path = DEFAULT_TRIALS) -> list[Trial]:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    return [Trial(d["user"], d["trial"], tuple(d["enroll"]), tuple(d["genuine"]), tuple(d["skilled"]),
                  tuple(tuple(r) for r in d["random"])) for d in doc["trials"]]


def get_trials(path: str | Path = DEFAULT_TRIALS) -> list[Trial]:
    """Đọc file lượt thử; nếu chưa có thì tạo với seed mặc định và lưu lại."""
    path = Path(path)
    if not path.exists():
        save_trials(make_trials(), path, seed=2004)
    return load_trials(path)


def user_folds(users: Sequence[int], k: int = 4, seed: int = 0) -> list[tuple[list[int], list[int]]]:
    """Chia người thành k fold (cross-validation theo người): [(train, test), ...]."""
    users = list(users)
    perm = np.random.default_rng(seed).permutation(users)
    parts = [sorted(int(u) for u in p) for p in np.array_split(perm, k)]
    return [(sorted(set(users) - set(p)), p) for p in parts]


# ---------------------------------------------------------------------------
# Chấm điểm
# ---------------------------------------------------------------------------

class Verifier(Protocol):
    needs_fit: bool
    def fit(self, sigs: Signatures, users: Sequence[int]) -> "Verifier": ...
    def enroll(self, refs: Sequence[SvcSignature]) -> Any: ...
    def score(self, model: Any, sig: SvcSignature) -> float: ...


# {(user, trial): {"genuine": (10,), "skilled": (20,), "random": (20,)}}
ScoreTable = dict[tuple[int, int], dict[str, np.ndarray]]


def run_trials(system: Verifier, sigs: Signatures, trials: Iterable[Trial],
               users: Iterable[int] | None = None, verbose: bool = False) -> ScoreTable:
    """Chấm điểm mọi lượt của các người ``users`` (mặc định: mọi người có trong ``trials``)."""
    keep = None if users is None else set(users)
    out: ScoreTable = {}
    t0 = time.time()
    for tr in trials:
        if keep is not None and tr.user not in keep:
            continue
        model = system.enroll([sigs[(tr.user, s)] for s in tr.enroll])
        out[(tr.user, tr.trial)] = {
            kind: np.array([system.score(model, sigs[k]) for k in tr.test_keys(kind)], dtype=np.float64)
            for kind in KINDS}
        if verbose and tr.trial == 9:
            print(f"  người {tr.user} xong ({time.time() - t0:.0f}s)", flush=True)
    return out


def subset(table: ScoreTable, users: Iterable[int]) -> ScoreTable:
    keep = set(users)
    return {k: v for k, v in table.items() if k[0] in keep}


def trial_eers(table: ScoreTable, impostor: str) -> np.ndarray:
    """EER (%) của từng (người, lượt): ngưỡng riêng, a posteriori, như SVC2004."""
    return np.array([eer(s["genuine"], s[impostor], higher_is_genuine=True) for s in table.values()])


def summarize(table: ScoreTable) -> dict[str, float]:
    """TB / SD / max / min của EER theo (người, lượt) + EER ngưỡng chung, cho skilled và random (%)."""
    out: dict[str, float] = {"n_users": len({u for u, _ in table}), "n_trials": len(table)}
    g = np.concatenate([s["genuine"] for s in table.values()])
    for imp in IMPOSTORS:
        e = trial_eers(table, imp)
        out.update({f"{imp}_avg": float(e.mean()), f"{imp}_sd": float(e.std(ddof=0)),
                    f"{imp}_max": float(e.max()), f"{imp}_min": float(e.min()),
                    f"{imp}_global": eer(g, np.concatenate([s[imp] for s in table.values()]),
                                         higher_is_genuine=True)})
    return out


def format_summary(s: Mapping[str, float], name: str = "") -> str:
    return (f"{name:28s} skilled {s['skilled_avg']:6.2f} ±{s['skilled_sd']:6.2f} (max {s['skilled_max']:6.2f})"
            f" | random {s['random_avg']:5.2f} ±{s['random_sd']:5.2f} (max {s['random_max']:6.2f})"
            f" | ngưỡng chung: skilled {s['skilled_global']:5.2f} random {s['random_global']:5.2f}")


def save_table(path: str | Path, table: ScoreTable) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{f"{u}_{t}_{k}": v for (u, t), d in table.items() for k, v in d.items()})


def load_table(path: str | Path) -> ScoreTable:
    out: ScoreTable = {}
    with np.load(path) as z:
        for key in z.files:
            u, t, kind = key.split("_", 2)
            out.setdefault((int(u), int(t)), {})[kind] = z[key]
    return dict(sorted(out.items()))


# ---------------------------------------------------------------------------
# Cross-validation theo người để chọn siêu tham số
# ---------------------------------------------------------------------------

@dataclass
class CVResult:
    table: ScoreTable                     # điểm của mọi người, mỗi người chấm bởi tham số chọn khi không có họ
    chosen: list[dict]                    # tham số chọn ở từng fold
    grid: list[dict]                      # bảng kết quả từng bộ tham số trên toàn bộ 40 người (lạc quan)
    criterion: str

    @property
    def summary(self) -> dict[str, float]:
        return summarize(self.table)


def _key(p: Mapping) -> str:
    return json.dumps(dict(p), sort_keys=True)


def param_grid(**axes: Sequence) -> list[dict]:
    names = list(axes)
    return [dict(zip(names, vals)) for vals in itertools.product(*(axes[n] for n in names))]


def _run_full(build, p, sigs, trials):
    t0 = time.time()
    return run_trials(build(**p), sigs, trials), time.time() - t0


def cross_validate(build: Callable[..., Verifier], grid: Sequence[Mapping], sigs: Signatures,
                   trials: Sequence[Trial], k: int = 4, seed: int = 0, criterion: str = "skilled",
                   verbose: bool = True, n_jobs: int = 1) -> CVResult:
    """Chọn tham số trên (k−1)/k số người, chấm trên số người còn lại, xoay vòng k lần.

    ``criterion``: "skilled", "random" hoặc "mean" (trung bình hai EER TB). Hệ thống không cần
    ``fit`` (HMM) chỉ chấm mỗi bộ tham số một lần trên toàn bộ người rồi tách theo fold;
    ``n_jobs`` > 1 thì chấm song song các bộ tham số đó trên nhiều tiến trình (Kaggle có 4 CPU).
    """
    users = sorted({t.user for t in trials})
    folds = user_folds(users, k, seed)

    def crit(s):
        return {"skilled": s["skilled_avg"], "random": s["random_avg"],
                "mean": 0.5 * (s["skilled_avg"] + s["random_avg"])}[criterion]

    full: dict[str, ScoreTable] = {}           # cho hệ thống không cần fit
    grid_rows = []
    nofit = [p for p in grid if not build(**p).needs_fit]

    def record(p, table, secs):
        full[_key(p)] = table
        s = summarize(table)
        grid_rows.append({**p, **s})
        if verbose:
            print(format_summary(s, _key(p)) + f" | {secs:.0f}s", flush=True)

    if n_jobs > 1 and len(nofit) > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=n_jobs) as ex:
            futs = {ex.submit(_run_full, build, p, sigs, trials): p for p in nofit}
            for fut, p in futs.items():
                record(p, *fut.result())
    else:
        for p in nofit:
            record(p, *_run_full(build, p, sigs, trials))

    table: ScoreTable = {}
    chosen = []
    for fi, (tr_users, te_users) in enumerate(folds):
        best, best_val, best_sys = None, np.inf, None
        for p in grid:
            if _key(p) in full:
                val = crit(summarize(subset(full[_key(p)], tr_users)))
                sys_ = None
            else:
                sys_ = build(**p).fit(sigs, tr_users)
                val = crit(summarize(run_trials(sys_, sigs, trials, tr_users)))
            if val < best_val:
                best, best_val, best_sys = p, val, sys_
        if _key(best) in full:
            table.update(subset(full[_key(best)], te_users))
        else:
            table.update(run_trials(best_sys, sigs, trials, te_users))
        chosen.append({"fold": fi, "test_users": te_users, "params": dict(best), "train_crit": best_val})
        if verbose:
            print(f"fold {fi}: chọn {_key(best)} (EER {criterion} trên người train {best_val:.2f})", flush=True)
    return CVResult(dict(sorted(table.items())), chosen, grid_rows, criterion)


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Giao thức SVC2004")
    ap.add_argument("--make-trials", action="store_true", help="tạo lại file lượt thử")
    ap.add_argument("--seed", type=int, default=2004)
    ap.add_argument("--out", default=str(DEFAULT_TRIALS))
    args = ap.parse_args(argv)
    if args.make_trials:
        tr = make_trials(seed=args.seed)
        save_trials(tr, args.out, seed=args.seed)
        print(f"Đã ghi {len(tr)} lượt thử vào {args.out}")


if __name__ == "__main__":
    main()
