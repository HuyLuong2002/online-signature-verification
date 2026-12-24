"""T7 – Chuẩn hóa và ghép điểm nhiều hệ thống (Handbook of Biometrics ch.10, mục 10.2.5 và 10.4).

Đầu vào: bảng điểm của từng hệ thống theo giao thức SVC2004 (``svc_protocol.save_table``,
ví dụ ``hmm_task2_scores.npz``, ``global_task2_scores.npz``, sau này ``dtw_task2_scores.npz``).
Các bảng phải dùng chung file lượt thử, để mỗi (người, lượt) có cùng các chữ ký kiểm tra.

  1. Chuẩn hóa điểm từng hệ thống về [0, 1]. Tham số chuẩn hóa chỉ học trên điểm của người
     trong tập học của fold (không dùng nhãn của người đang kiểm tra):
       - ``minmax``: min / max (lấy phân vị 1% và 99% cho bền với điểm ngoại lai);
       - ``zscore``: (s − TB) / SD rồi qua hàm sigmoid;
       - ``tanh``: tanh-estimator (Jain et al. 2005) dùng trung vị và MAD, bền với ngoại lai
         (HMM có vài điểm log-likelihood rất âm khi mô hình suy biến).
  2. Ghép: ``sum`` (tổng có trọng số w_i, Σw = 1) hoặc ``max``, như Handbook mục 10.4.
  3. Chọn cách chuẩn hóa, luật ghép, trọng số bằng cross-validation theo người (cùng fold với
     ``svc_protocol.user_folds``), rồi báo cáo trên người không dùng để chọn.

Chạy:
  ``python -m src.fusion --run-dir results/20261219_1726_svc2004/svc2004 --systems hmm global --tasks 1 2``
  Khi có DTW: ``--systems dtw hmm`` hoặc ``--systems dtw hmm global`` (cần file ``dtw_task<t>_scores.npz``
  trong ``--run-dir`` hoặc truyền thêm ``--extra-dir`` chứa file đó).
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from .svc_protocol import (IMPOSTORS, KINDS, ScoreTable, format_summary, load_table, save_table,
                           subset, summarize, user_folds)

NORMS = ("minmax", "zscore", "tanh")
RULES = ("sum", "max")


# ---------------------------------------------------------------------------
# Chuẩn hóa
# ---------------------------------------------------------------------------

def _all_scores(table: ScoreTable) -> np.ndarray:
    return np.concatenate([d[k] for d in table.values() for k in KINDS])


@dataclass
class Normalizer:
    method: str
    a: float = 0.0
    b: float = 1.0

    @classmethod
    def fit(cls, scores: np.ndarray, method: str) -> "Normalizer":
        s = scores[np.isfinite(scores)]
        if method == "minmax":
            lo, hi = np.percentile(s, [1, 99])
            return cls(method, lo, max(hi - lo, 1e-12))
        if method == "zscore":
            return cls(method, s.mean(), max(s.std(), 1e-12))
        if method == "tanh":
            med = np.median(s)
            mad = np.median(np.abs(s - med)) * 1.4826
            return cls(method, med, max(mad, 1e-12))
        raise ValueError(f"method không hợp lệ: {method} (chọn {NORMS})")

    def __call__(self, s: np.ndarray) -> np.ndarray:
        z = (np.nan_to_num(s, nan=-1e6, neginf=-1e6, posinf=1e6) - self.a) / self.b
        if self.method == "minmax":
            return np.clip(z, 0.0, 1.0)
        if self.method == "zscore":
            return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))
        return 0.5 * (np.tanh(0.5 * z) + 1.0)     # tanh-estimator, hệ số 0.5 thay 0.01 vì điểm thô đã gọn


def normalize_table(table: ScoreTable, norm: Normalizer) -> ScoreTable:
    return {key: {k: norm(v) for k, v in d.items()} for key, d in table.items()}


# ---------------------------------------------------------------------------
# Ghép
# ---------------------------------------------------------------------------

def check_aligned(tables: Mapping[str, ScoreTable]) -> list[tuple[int, int]]:
    """Các bảng phải có cùng (người, lượt) và cùng số điểm mỗi loại."""
    names = list(tables)
    keys = sorted(tables[names[0]])
    for n in names[1:]:
        if sorted(tables[n]) != keys:
            raise ValueError(f"Bảng {n} khác (người, lượt) với {names[0]}: kiểm tra dùng chung file lượt thử")
        for key in keys:
            for k in KINDS:
                if tables[n][key][k].shape != tables[names[0]][key][k].shape:
                    raise ValueError(f"{n} {key} {k}: số điểm khác nhau")
    return keys


def fuse(normed: Mapping[str, ScoreTable], rule: str, weights: Sequence[float] | None = None) -> ScoreTable:
    names = list(normed)
    keys = check_aligned(normed)
    w = np.ones(len(names)) / len(names) if weights is None else np.asarray(weights, float)
    out: ScoreTable = {}
    for key in keys:
        out[key] = {}
        for k in KINDS:
            S = np.stack([normed[n][key][k] for n in names])        # (hệ thống, số điểm)
            out[key][k] = (w[:, None] * S).sum(0) if rule == "sum" else S.max(0)
    return out


def fusion_grid(n_systems: int, step: float = 0.1) -> list[dict]:
    """Mọi (chuẩn hóa, luật, trọng số); trọng số trên lưới bước ``step``, tổng bằng 1."""
    ticks = np.round(np.arange(0, 1 + 1e-9, step), 6)
    ws = [w for w in itertools.product(ticks, repeat=n_systems) if abs(sum(w) - 1) < 1e-6]
    grid = []
    for norm in NORMS:
        grid += [{"norm": norm, "rule": "sum", "weights": tuple(float(x) for x in w)} for w in ws]
        grid.append({"norm": norm, "rule": "max", "weights": None})
    return grid


def apply(tables: Mapping[str, ScoreTable], params: Mapping, fit_users: Sequence[int],
          users: Sequence[int] | None = None) -> ScoreTable:
    """Học chuẩn hóa trên ``fit_users`` rồi ghép điểm cho ``users`` (mặc định: mọi người)."""
    normed = {}
    for n, t in tables.items():
        norm = Normalizer.fit(_all_scores(subset(t, fit_users)), params["norm"])
        normed[n] = normalize_table(t if users is None else subset(t, users), norm)
    return fuse(normed, params["rule"], params["weights"])


# ---------------------------------------------------------------------------
# Cross-validation
# ---------------------------------------------------------------------------

@dataclass
class FusionCV:
    table: ScoreTable
    chosen: list[dict]

    @property
    def summary(self) -> dict[str, float]:
        return summarize(self.table)


def _crit(s: Mapping[str, float], criterion: str) -> float:
    return {"skilled": s["skilled_avg"], "random": s["random_avg"],
            "mean": 0.5 * (s["skilled_avg"] + s["random_avg"])}[criterion]


def cv_fusion(tables: Mapping[str, ScoreTable], grid: Sequence[Mapping] | None = None, k: int = 4,
              seed: int = 0, criterion: str = "skilled", verbose: bool = True) -> FusionCV:
    keys = check_aligned(tables)
    users = sorted({u for u, _ in keys})
    grid = fusion_grid(len(tables)) if grid is None else grid
    out: ScoreTable = {}
    chosen = []
    for fi, (tr, te) in enumerate(user_folds(users, k, seed)):
        best, best_val = None, np.inf
        for p in grid:
            val = _crit(summarize(apply(tables, p, tr, tr)), criterion)
            if val < best_val - 1e-12:
                best, best_val = p, val
        out.update(apply(tables, best, tr, te))
        chosen.append({"fold": fi, "test_users": te, "params": dict(best), "train_crit": best_val})
        if verbose:
            print(f"  fold {fi}: chọn {best} (EER {criterion} trên người train {best_val:.2f})", flush=True)
    return FusionCV(dict(sorted(out.items())), chosen)


# ---------------------------------------------------------------------------
# Dòng lệnh
# ---------------------------------------------------------------------------

def _find(system: str, task: int, dirs: Sequence[Path]) -> Path:
    for d in dirs:
        f = d / f"{system}_task{task}_scores.npz"
        if f.exists():
            return f
    raise FileNotFoundError(f"Không thấy {system}_task{task}_scores.npz trong {[str(d) for d in dirs]}")


def main(argv: Sequence[str] | None = None) -> None:
    from .run_svc_experiments import SVC2004_DEV
    ap = argparse.ArgumentParser(description="Ghép điểm SVC2004 với cross-validation theo người")
    ap.add_argument("--run-dir", required=True, help="thư mục chứa <system>_task<t>_scores.npz")
    ap.add_argument("--extra-dir", nargs="*", default=[], help="thư mục khác chứa file điểm (vd DTW của Lợi)")
    ap.add_argument("--systems", nargs="+", default=["hmm", "global"])
    ap.add_argument("--tasks", nargs="+", type=int, default=[1, 2], choices=(1, 2))
    ap.add_argument("--criterion", default="skilled", choices=("skilled", "random", "mean"))
    ap.add_argument("--step", type=float, default=0.1, help="bước lưới trọng số")
    args = ap.parse_args(argv)
    run_dir = Path(args.run_dir)
    dirs = [run_dir, *map(Path, args.extra_dir)]
    name = "fusion_" + "+".join(args.systems)
    lines = ["| Task | Hệ thống | Skilled TB ± SD | Random TB ± SD |", "|---|---|---|---|"]
    for task in args.tasks:
        tables = {s: load_table(_find(s, task, dirs)) for s in args.systems}
        print(f"=== {name} | Task {task} ===", flush=True)
        for s, t in tables.items():
            print(format_summary(summarize(t), f"  {s}"))
        res = cv_fusion(tables, fusion_grid(len(tables), args.step), criterion=args.criterion)
        s = res.summary
        print(format_summary(s, f"  {name} (CV)"), flush=True)
        save_table(run_dir / f"{name}_task{task}_scores.npz", res.table)
        (run_dir / f"{name}_task{task}_cv.json").write_text(json.dumps(
            {"systems": args.systems, "task": task, "criterion": args.criterion, "summary": s,
             "chosen": res.chosen}, indent=1, ensure_ascii=False), encoding="utf-8")
        row = {"system": name, "task": task, "quick": False, "criterion": args.criterion,
               "chosen": "; ".join(json.dumps(c["params"], sort_keys=True) for c in res.chosen),
               **{k: round(v, 3) for k, v in s.items()}, "minutes": 0}
        summary_csv = run_dir / "summary.csv"
        new = not summary_csv.exists()
        with open(summary_csv, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        for team, (sa, ss, ra, rs) in SVC2004_DEV[task].items():
            lines.append(f"| {task} | SVC2004 {team} | {sa:.2f} ± {ss:.2f} | {ra:.2f} ± {rs:.2f} |")
        for sname, t in [*tables.items(), (name, res.table)]:
            ts = summarize(t)
            lines.append(f"| {task} | **{sname} (nhóm, CV)** | {ts['skilled_avg']:.2f} ± {ts['skilled_sd']:.2f}"
                         f" | {ts['random_avg']:.2f} ± {ts['random_sd']:.2f} |")
    table_md = "\n".join(lines)
    print("\n" + table_md)
    (run_dir / f"comparison_{name}_t{''.join(map(str, args.tasks))}.md").write_text(table_md + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
