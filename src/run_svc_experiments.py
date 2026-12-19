"""T8 (phần của Lương) – Chạy HMM và đặc trưng toàn cục trên SVC2004 với cross-validation theo người.

Mỗi hệ thống, mỗi task:
  - lưới siêu tham số, CV 4 fold theo người (chọn trên 30 người, chấm 10 người còn lại);
  - ghi ``results/svc2004/<system>_task<t>_scores.npz`` (điểm của mọi lượt, định dạng
    ``svc_protocol.save_table``, để T7 ghép điểm), ``..._cv.json`` (tham số chọn ở từng fold,
    bảng lưới) và thêm dòng vào ``results/svc2004/summary.csv``;
  - in bảng so sánh với kết quả SVC2004 trên 40 người public.

Chạy: ``python -m src.run_svc_experiments --systems hmm global --tasks 1 2``
      ``python -m src.run_svc_experiments --quick``   (lưới nhỏ, 3 lượt/người, để thử)
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Sequence

from .global_features import GlobalParzenVerifier
from .hmm_system import HMMVerifier
from .svc_data import load_svc
from .svc_protocol import (RESULTS_DIR, cross_validate, format_summary, get_trials, param_grid,
                           save_table)

OUT_DIR = RESULTS_DIR / "svc2004"

# Kết quả SVC2004 trên 40 người public (cse.hkust.edu.hk/svc2004/results-EER1.html, -EER2.html):
# (skilled TB, skilled SD, random TB, random SD), %
SVC2004_DEV = {
    1: {"106 (đội 6, DTW)": (5.50, 7.73, 3.65, 4.80), "126": (6.45, 10.41, 3.49, 4.53),
        "124": (7.33, 7.71, 2.93, 3.72), "119b (đội 19, HMM)": (11.99, 17.66, 2.88, 3.68)},
    2: {"219b (đội 19, HMM)": (6.90, 9.45, 3.02, 3.65), "206 (đội 6, DTW)": (6.96, 11.76, 3.47, 4.23),
        "229": (7.64, 12.62, 4.45, 6.84), "219a (đội 19)": (8.90, 11.72, 3.08, 3.74)},
}

GRIDS = {
    "hmm": param_grid(states=[1, 2, 4], mix=[16, 32, 64]),
    "global": param_grid(n_feat=[10, 20, 30, 40, 50, 61], bandwidth=["global", "user"], h=[0.5, 1.0]),
}
QUICK_GRIDS = {
    "hmm": param_grid(states=[2], mix=[16, 32]),
    "global": param_grid(n_feat=[20, 40], bandwidth=["user"], h=[1.0]),
}
BUILDERS = {"hmm": HMMVerifier, "global": GlobalParzenVerifier}


def run(system: str, task: int, quick: bool = False, k: int = 4, seed: int = 0,
        criterion: str = "skilled", out_dir: Path = OUT_DIR, data_root: str | None = None,
        n_jobs: int = 1) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    sigs = load_svc(task, None if data_root is None else Path(data_root) / f"Task{task}")
    trials = get_trials(out_dir.parent / "svc2004_trials.json")
    if quick:
        trials = [t for t in trials if t.trial < 3]
    grid = (QUICK_GRIDS if quick else GRIDS)[system]
    print(f"=== {system} | Task {task} | {len(grid)} bộ tham số | {len(trials)} lượt | CV {k} fold ===", flush=True)
    t0 = time.time()
    res = cross_validate(BUILDERS[system], grid, sigs, trials, k=k, seed=seed, criterion=criterion,
                         n_jobs=n_jobs)
    tag = f"{system}_task{task}" + ("_quick" if quick else "")
    save_table(out_dir / f"{tag}_scores.npz", res.table)
    s = res.summary
    (out_dir / f"{tag}_cv.json").write_text(json.dumps(
        {"system": system, "task": task, "criterion": criterion, "k": k, "seed": seed,
         "summary": s, "chosen": res.chosen, "grid_all_users": res.grid}, indent=1, ensure_ascii=False),
        encoding="utf-8")
    row = {"system": system, "task": task, "quick": quick, "criterion": criterion,
           "chosen": "; ".join(json.dumps(c["params"], sort_keys=True) for c in res.chosen),
           **{kk: round(v, 3) for kk, v in s.items()}, "minutes": round((time.time() - t0) / 60, 1)}
    summary_csv = out_dir / "summary.csv"
    new = not summary_csv.exists()
    with open(summary_csv, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    print(format_summary(s, f"{system} Task {task} (CV)"), flush=True)
    return s


def comparison_table(results: dict[tuple[str, int], dict]) -> str:
    lines = ["| Task | Hệ thống | Skilled TB ± SD | Random TB ± SD |", "|---|---|---|---|"]
    for task in sorted({t for _, t in results}):
        for name, (sa, ss, ra, rs) in SVC2004_DEV[task].items():
            lines.append(f"| {task} | SVC2004 {name} | {sa:.2f} ± {ss:.2f} | {ra:.2f} ± {rs:.2f} |")
        for (system, t), s in results.items():
            if t == task:
                lines.append(f"| {task} | **{system} (nhóm, CV)** | {s['skilled_avg']:.2f} ± {s['skilled_sd']:.2f}"
                             f" | {s['random_avg']:.2f} ± {s['random_sd']:.2f} |")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--systems", nargs="+", default=["hmm", "global"], choices=list(BUILDERS))
    ap.add_argument("--tasks", nargs="+", type=int, default=[1, 2], choices=(1, 2))
    ap.add_argument("--criterion", default="skilled", choices=("skilled", "random", "mean"))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--data-root", default=None, help="thư mục chứa Task1/, Task2/ (mặc định: dataset/)")
    ap.add_argument("--out", default=str(OUT_DIR), help="thư mục kết quả (Kaggle: /kaggle/working/...)")
    ap.add_argument("--jobs", type=int, default=1, help="số tiến trình chấm song song lưới HMM")
    args = ap.parse_args(argv)
    out_dir = Path(args.out)
    results = {(sy, t): run(sy, t, args.quick, criterion=args.criterion, out_dir=out_dir,
                            data_root=args.data_root, n_jobs=args.jobs)
               for sy in args.systems for t in args.tasks}
    table = comparison_table(results)
    print("\n" + table)
    tag = "_quick" if args.quick else ""
    (out_dir / f"comparison{tag}_{'_'.join(args.systems)}_t{''.join(map(str, args.tasks))}.md").write_text(
        table + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
