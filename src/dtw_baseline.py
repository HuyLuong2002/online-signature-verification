"""T6 – Baseline DTW, T7 (phần đầu vào) và tiện ích căn chỉnh cho T8 (TA-RNN).

Quy ước điểm: DTW trả về **khoảng cách** (nhỏ = giống). Hàm ``eer`` nhận cờ
``higher_is_genuine`` để dùng chung được với điểm sigmoid của Siamese RNN.

Giao thức mặc định (theo [1], thích nghi cho MOBISIG):
  - Đăng ký: ``n_enroll`` chữ ký thật đầu tiên của phiên 1 (1 / 4 / 10)
  - Thật: 30 chữ ký thật của phiên 2 và 3
  - Skilled: 20 chữ ký giả của người đó
  - Random: chữ ký thật số 1 của mọi người khác trong cùng tập người đánh giá
  - 1vs1: mỗi cặp (đăng ký, kiểm tra) là một điểm; NvsK: trung bình N điểm

Chạy: ``python -m src.dtw_baseline --features x1y1 tf23 --enroll 1 4``
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
from typing import Sequence

import numpy as np

from .data import load_mobisig
# Re-export để code cũ (`from src.dtw_baseline import eer, build_trials, ...`) vẫn chạy.
from .evaluation import (SPLITS, Trials, aggregate, build_trials, eer,  # noqa: F401
                         save_scores, summarize, user_eer)
from .time_functions import extract

# ---------------------------------------------------------------------------
# DTW
# ---------------------------------------------------------------------------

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
    """Căn chỉnh hai chuỗi theo đường DTW, trả về hai chuỗi cùng độ dài L (đầu vào TA-RNN [3])."""
    _, path = dtw_path(a, b)
    return a[path[:, 0]], b[path[:, 1]]


# ---------------------------------------------------------------------------
# Chấm điểm (giao thức và chỉ số đánh giá nằm ở evaluation.py)
# ---------------------------------------------------------------------------

def score_trials(trials: dict[int, Trials], feats: dict[str, np.ndarray],
                 band: float | None = None, verbose: bool = True) -> dict[int, dict[str, np.ndarray]]:
    """Ma trận khoảng cách (n_enroll, n_test) cho từng loại kiểm tra của từng người."""
    out = {}
    t0 = time.time()
    for n, (u, tr) in enumerate(trials.items(), 1):
        tests = {"genuine": tr.genuine, "skilled": tr.skilled, "random": tr.random}
        flat = [s for kind in tests.values() for s in kind]
        ref_feats = [feats[s.key] for s in flat]
        M = np.stack([dtw_batch(feats[e.key], ref_feats, band=band) for e in tr.enroll])
        res, start = {}, 0
        for kind, lst in tests.items():
            res[kind] = M[:, start:start + len(lst)]
            start += len(lst)
        out[u] = res
        if verbose and (n % 10 == 0 or n == len(trials)):
            print(f"  {n}/{len(trials)} người, {time.time() - t0:.0f}s", flush=True)
    return out


def fuse(dtw_dist: np.ndarray, rnn_score: np.ndarray, w: float = 0.5,
         dtw_stats: tuple[float, float] = (0.0, 1.0),
         rnn_stats: tuple[float, float] = (0.0, 1.0)) -> np.ndarray:
    """Ghép điểm DTW + RNN (T7): z-norm mỗi hệ bằng (mean, std) ước lượng trên tập dev,
    đổi DTW sang dạng "cao = thật" rồi lấy trung bình có trọng số ``w`` cho DTW."""
    d = -(np.asarray(dtw_dist) - dtw_stats[0]) / dtw_stats[1]
    r = (np.asarray(rnn_score) - rnn_stats[0]) / rnn_stats[1]
    return w * d + (1.0 - w) * r


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_users(spec: str | None) -> list[int] | None:
    if not spec or spec == "all":
        return None
    if spec in SPLITS:
        return list(SPLITS[spec])
    users: list[int] = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        users.extend(range(int(a), int(b or a) + 1))
    return users


def run(features: Sequence[str], enroll: Sequence[int], users: list[int] | None,
        band: float | None, out_dir: Path, resample_hz: float | None = None,
        test_sessions: Sequence[int] = (2, 3)) -> list[dict]:
    sigs = load_mobisig(users=users)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for fs in features:
        print(f"[{fs}] trích đặc trưng {len(sigs)} chữ ký...", flush=True)
        feats = {s.key: extract(s, fs, resample_hz=resample_hz) for s in sigs}
        for n in enroll:
            print(f"[{fs}] {n} chữ ký đăng ký", flush=True)
            dist = score_trials(build_trials(sigs, users, n, test_sessions), feats, band=band)
            modes = ["1vs1"] if n == 1 else ["1vs1", "mean", "min"]
            for mode in modes:
                row = {"features": fs, "n_enroll": n, "mode": mode,
                       "test_sessions": "+".join(map(str, test_sessions)),
                       "band": band, "resample_hz": resample_hz,
                       "n_users": len(dist), **summarize(aggregate(dist, mode))}
                rows.append(row)
                print("   " + ", ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}"
                                       for k, v in row.items()), flush=True)
            save_scores(out_dir / f"dtw_scores_{fs}_e{n}.npz", dist)
    path = out_dir / "dtw_baseline.csv"
    write_header = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        if write_header:
            w.writeheader()
        w.writerows(rows)
    print(f"Đã ghi {path}")
    return rows


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Baseline DTW trên MOBISIG")
    p.add_argument("--features", nargs="+", default=["x1y1", "tf23"])
    p.add_argument("--enroll", nargs="+", type=int, default=[1, 4])
    p.add_argument("--users", default="all", help='"all", tên tập (train / val / eval) hoặc dạng "1-62,70"')
    p.add_argument("--band", type=float, default=None)
    p.add_argument("--resample-hz", type=float, default=None)
    p.add_argument("--test-sessions", nargs="+", type=int, default=[2, 3])
    p.add_argument("--out", default="results")
    a = p.parse_args(argv)
    run(a.features, a.enroll, _parse_users(a.users), a.band, Path(a.out), a.resample_hz,
        a.test_sessions)


if __name__ == "__main__":
    main()
