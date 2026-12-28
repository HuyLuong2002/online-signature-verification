"""T10 – ``enroll()`` / ``verify()`` thống nhất cho DTW, HMM và ghép điểm.

Demo ký bằng chuột / cảm ứng nên không có áp lực: dùng cấu hình Task 1 (12 hàm thời gian).

  - ``from_strokes()``: nét ký từ canvas → ``SvcSignature`` cùng dạng với file SVC2004 Task 1
    (100 Hz, điểm đầu mỗi nét có button = 0, không ghi quỹ đạo lúc nhấc bút);
  - ``enroll(refs)`` → mẫu (dict lưu được bằng JSON);
  - ``verify(template, sig, method)`` → điểm trong [0, 1] (lớn = giống), ngưỡng, quyết định.

Dùng bản cải tiến DTW v2, HMM v2 và ghép v2 (``src/improved.py``). Tham số, ngưỡng mặc định và mô hình nền
đọc từ ``app/calibration.json`` và ``app/calibration_nen.npz``, tạo bằng ``python -m src.calibrate_demo``
từ kết quả chạy ``kaggle/svc2004_kaggle_v2.ipynb``.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .improved import BackgroundHMM, enroll_norm, hmm_sequence, length_stats, nearest_distance
from .svc_data import FS, SvcSignature

METHODS = ("dtw", "hmm", "fusion")
N_ENROLL = 5
MIN_POINTS, MAX_POINTS = 30, 3000                                 # 0.3 s – 30 s bút chạm ở 100 Hz
DEFAULT_CALIBRATION = Path(__file__).resolve().parent.parent / "app" / "calibration.json"
QUERY_INDEX = 0                                                   # khác chỉ số 1..5 của mẫu đăng ký


class SignatureError(ValueError):
    """Chữ ký đầu vào không dùng được (quá ngắn, quá dài, không di chuyển...)."""


# ---------------------------------------------------------------------------
# Đầu vào từ canvas
# ---------------------------------------------------------------------------

def _resample(stroke: np.ndarray) -> np.ndarray:
    """Nội suy tuyến tính một nét (x, y, t ms) về bước đều 1/FS giây."""
    t = np.maximum.accumulate(stroke[:, 2])
    keep = np.r_[True, np.diff(t) > 0]
    t, xy = t[keep], stroke[keep, :2]
    step = 1000.0 / FS
    grid = t[0] + step * np.arange(int((t[-1] - t[0]) // step) + 1)
    return np.column_stack([np.interp(grid, t, xy[:, 0]), np.interp(grid, t, xy[:, 1]), grid])


def from_strokes(strokes: Sequence[Sequence[Sequence[float]]], index: int = QUERY_INDEX) -> SvcSignature:
    """``strokes``: danh sách nét, mỗi nét là danh sách ``[x, y, t]`` (t tính bằng ms, trục y hướng xuống)."""
    rows = []
    for s in strokes:
        if len(s) == 0:
            continue
        pts = np.asarray([p[:3] for p in s], dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 3 or not np.isfinite(pts).all():
            raise SignatureError("Mỗi điểm cần x, y, t là số hữu hạn")
        if np.ptp(pts[:, 2]) > 1000.0 * MAX_POINTS / FS:
            raise SignatureError(f"Chữ ký quá dài (tối đa {MAX_POINTS / FS:.0f} giây)")
        r = _resample(pts)
        button = np.ones(len(r))
        button[0] = 0.0                       # quy ước SVC2004: điểm đầu nét
        rows.append(np.column_stack([r[:, 0], -r[:, 1], r[:, 2], button]))
    if not rows:
        raise SignatureError("Chưa có nét ký nào")
    data = np.concatenate(rows)
    if len(data) < MIN_POINTS:
        raise SignatureError(f"Chữ ký quá ngắn (cần ít nhất {MIN_POINTS / FS:.1f} giây đặt bút)")
    if len(data) > MAX_POINTS:
        raise SignatureError(f"Chữ ký quá dài (tối đa {MAX_POINTS / FS:.0f} giây)")
    if np.ptp(data[:, 0]) == 0 or np.ptp(data[:, 1]) == 0:
        raise SignatureError("Chữ ký phải có nét theo cả hai chiều ngang và dọc")
    return SvcSignature(0, index, data)


# ---------------------------------------------------------------------------
# Tham số đã học
# ---------------------------------------------------------------------------

def _sigmoid(z: float) -> float:
    return float(1.0 / (1.0 + np.exp(-np.clip(z, -30, 30))))


@dataclass(frozen=True)
class Calibration:
    model: str                                # tên lần chạy đã học tham số; mẫu đăng ký ghi lại tên này
    dtw: dict[str, Any]                       # feats, band, a, b, norm_range
    hmm: dict[str, Any]                       # relevance, stay, move, a, b, loo_range
    weights: dict[str, float]                 # trọng số ghép hai logit, tổng = 1
    methods: dict[str, dict[str, Any]]        # ngưỡng, FAR / FRR, đường FAR–FRR theo ngưỡng
    background: BackgroundHMM

    @classmethod
    def load(cls, path: str | Path = DEFAULT_CALIBRATION) -> "Calibration":
        path = Path(path)
        nen = path.with_name(path.stem + "_nen.npz")
        for f in (path, nen):
            if not f.exists():
                raise FileNotFoundError(f"Không thấy {f}: chạy python -m src.calibrate_demo")
        d = json.loads(path.read_text(encoding="utf-8"))
        h = d["hmm"]
        with np.load(nen) as z:
            bg = BackgroundHMM(z["means"], z["precisions"], z["logweights"], h["stay"], h["move"], h["relevance"])
        return cls(d["model"], d["dtw"], h, d["weights"], d["methods"], bg)

    def scores(self, logit: Mapping[str, float]) -> dict[str, float]:
        """Logit DTW, HMM → điểm [0, 1] của cả ba phương pháp."""
        fused = sum(self.weights[k] * logit[k] for k in ("dtw", "hmm"))
        return {"dtw": _sigmoid(logit["dtw"]), "hmm": _sigmoid(logit["hmm"]), "fusion": _sigmoid(fused)}


# ---------------------------------------------------------------------------
# Đăng ký và xác thực
# ---------------------------------------------------------------------------

def enroll(refs: Sequence[SvcSignature], calibration: Calibration | None = None) -> dict[str, Any]:
    """5 chữ ký thật → mẫu của một người, chỉ gồm kiểu dữ liệu JSON."""
    if len(refs) != N_ENROLL:
        raise SignatureError(f"Cần đúng {N_ENROLL} chữ ký đăng ký, nhận {len(refs)}")
    cal = calibration or Calibration.load()
    means, loo = cal.background.enroll([hmm_sequence(s) for s in refs])
    return {
        "model": cal.model,
        "refs": [s.data.tolist() for s in refs],
        "dtw": {"norm": [enroll_norm(refs, f, cal.dtw["band"]).tolist() for f in cal.dtw["feats"]],
                "length": np.mean([length_stats(s) for s in refs], axis=0).tolist()},
        "hmm": {"means": means.tolist(), "loo": loo.tolist()},
    }


def logits(template: Mapping[str, Any], sig: SvcSignature, cal: Calibration) -> dict[str, float]:
    """Logit thật / giả của DTW v2 và HMM v2, lớn = giống.

    Độ ổn định của 5 mẫu đăng ký được chặn trong khoảng gặp trên SVC2004 (``norm_range``, ``loo_range``).
    Không chặn thì 5 mẫu gần như trùng nhau làm mẫu số rất nhỏ và chữ ký thật bị từ chối nhầm.
    """
    if template["model"] != cal.model:
        raise ValueError("Mẫu đăng ký thuộc phiên bản mô hình khác: cần đăng ký lại")
    refs = [SvcSignature(0, i + 1, np.asarray(r)) for i, r in enumerate(template["refs"])]
    feats, band = cal.dtw["feats"], cal.dtw["band"]
    lo, hi = np.asarray(cal.dtw["norm_range"])                           # mỗi cái (số bộ hàm, 2)
    norm = np.maximum(template["dtw"]["norm"], lo)
    d = np.array([nearest_distance(refs, sig, f, band) for f in feats])
    x = np.concatenate([np.log(d / norm[:, 0]), np.log(np.minimum(norm, hi)).ravel(),
                        np.abs(length_stats(sig) - template["dtw"]["length"])])
    llr = cal.background.llr(hmm_sequence(sig), np.asarray(template["hmm"]["means"]))
    h = np.r_[llr, np.clip(template["hmm"]["loo"], *np.asarray(cal.hmm["loo_range"]))]
    return {"dtw": float(x @ cal.dtw["a"] + cal.dtw["b"]), "hmm": float(h @ cal.hmm["a"] + cal.hmm["b"])}


def verify(template: Mapping[str, Any], sig: SvcSignature, method: str = "fusion",
           threshold: float | None = None, calibration: Calibration | None = None) -> dict[str, Any]:
    """Chấp nhận khi điểm >= ngưỡng. ``threshold=None``: ngưỡng EER skilled chung trên SVC2004."""
    if method not in METHODS:
        raise ValueError(f"method phải thuộc {METHODS}")
    cal = calibration or Calibration.load()
    scores = cal.scores(logits(template, sig, cal))
    thr = cal.methods[method]["threshold"] if threshold is None else float(threshold)
    return {"method": method, "score": scores[method], "threshold": thr,
            "accepted": bool(scores[method] >= thr), "scores": scores}
