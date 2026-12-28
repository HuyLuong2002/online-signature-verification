"""T10 – Đưa tham số bản cải tiến từ kết quả Kaggle vào demo.

Đọc trong một lần chạy ``kaggle/svc2004_kaggle_v2.ipynb``:
  - ``demo_v2_task1.json``, ``demo_v2_task1_nen.npz``: tham số học lại trên đủ 40 người;
  - ``{dtw,hmm,fusion}_v2_task1_scores.npz``: điểm CV theo người, dùng để tính ngưỡng và FAR / FRR.

Rồi tính trên 400 lượt Task 1 khoảng độ ổn định của mẫu đăng ký (``norm_range``, ``loo_range``).

Chạy: ``python -m src.calibrate_demo --jobs 4`` (lần chạy mới nhất trong ``results/``, cần ``dataset/Task1``)
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Sequence

import numpy as np

from .demo_system import DEFAULT_CALIBRATION, METHODS
from .evaluation import eer_point, far_frr_at
from .improved import BackgroundHMM, enroll_norm, hmm_sequence
from .svc_data import SvcSignature, read_signature, task_dir
from .svc_protocol import KINDS, ScoreTable, get_trials, load_table

TASK = 1
RESULTS = Path(__file__).resolve().parent.parent / "results"


def latest_run() -> Path:
    hits = sorted(RESULTS.rglob(f"demo_v2_task{TASK}.json"), key=lambda p: p.parents[1].name)
    if not hits:
        raise SystemExit("Không thấy kết quả bản cải tiến trong results/: chạy notebook Kaggle rồi giải nén vào đó")
    return hits[-1].parent


def _user_stats(par: dict, bg: BackgroundHMM, user: int) -> tuple[np.ndarray, np.ndarray]:
    d = task_dir(TASK)
    sigs = {i: SvcSignature(user, i, read_signature(d / f"U{user}S{i}.TXT")) for i in range(1, 11)}
    norms, loos = [], []
    for t in get_trials():
        if t.user == user:
            refs = [sigs[i] for i in t.enroll]
            norms.append([enroll_norm(refs, f, par["band"]) for f in par["dtw"]["feats"]])
            loos.append(bg.enroll([hmm_sequence(s) for s in refs])[1])
    return np.array(norms), np.array(loos)


def _range(x: np.ndarray) -> list:
    return [x.min(0).tolist(), x.max(0).tolist()]


def describe(table: ScoreTable) -> dict:
    """Ngưỡng EER skilled và FAR / FRR (%) theo ngưỡng 0, 0.01, ..., 1."""
    s = {k: np.concatenate([d[k] for d in table.values()]) for k in KINDS}
    eer, thr = eer_point(s["genuine"], s["skilled"], higher_is_genuine=True)

    def rates(t: float) -> dict[str, float]:
        far_s, frr = far_frr_at(s["genuine"], s["skilled"], t, higher_is_genuine=True)
        far_r, _ = far_frr_at(s["genuine"], s["random"], t, higher_is_genuine=True)
        return {"far_skilled": round(far_s, 2), "far_random": round(far_r, 2), "frr": round(frr, 2)}

    return {"threshold": float(thr), "eer_skilled": round(eer, 2), **rates(thr),
            "curve": [{"threshold": round(float(t), 2), **rates(t)} for t in np.linspace(0, 1, 101)]}


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Đưa tham số bản cải tiến từ kết quả Kaggle vào demo")
    ap.add_argument("--run-dir", type=Path, help="thư mục chứa demo_v2_task1.json; mặc định: lần chạy mới nhất")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", type=Path, default=DEFAULT_CALIBRATION)
    args = ap.parse_args(argv)
    run = args.run_dir or latest_run()
    par = json.loads((run / f"demo_v2_task{TASK}.json").read_text(encoding="utf-8"))
    if par["dtw"]["parts"] != ["min", "norm", "len"]:
        raise SystemExit(f"src/improved.py chỉ hỗ trợ DTW v2 kiểu min+norm+len, không phải {par['dtw']['parts']}")
    with np.load(run / f"demo_v2_task{TASK}_nen.npz") as z:
        nen = {k: z[k] for k in z.files}
    h = par["hmm"]
    bg = BackgroundHMM(nen["means"], nen["precisions"], nen["logweights"], h["stay"], h["move"], h["relevance"])
    users = sorted({t.user for t in get_trials()})
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        norms, loos = map(np.concatenate, zip(*ex.map(partial(_user_stats, par, bg), users)))

    w = round(par["w_dtw"], 4)
    doc = {"model": run.parent.name,
           "source": f"SVC2004 Task {TASK}, {len(users)} người, 10 lượt / người; ngưỡng tính trên điểm CV theo người",
           "dtw": {"feats": par["dtw"]["feats"], "band": par["band"], "a": par["dtw"]["a"], "b": par["dtw"]["b"],
                   "norm_range": _range(norms)},
           "hmm": {**h, "loo_range": _range(loos)},
           "weights": {"dtw": w, "hmm": round(1 - w, 4)},
           "methods": {m: describe(load_table(run / f"{m}_v2_task{TASK}_scores.npz")) for m in METHODS}}
    np.savez_compressed(args.out.with_name(args.out.stem + "_nen.npz"), **nen)
    args.out.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    for n, m in doc["methods"].items():
        print(n, {k: v for k, v in m.items() if k != "curve"})
    print("trọng số", doc["weights"], "→", args.out)


if __name__ == "__main__":
    main()
