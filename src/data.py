"""T1 – Đọc và tiền xử lý MOBISIG.

Quy ước tên file theo [2], mục 3.2: ``SIGN_<T>_USER<SID>_USER<WID>_<NR>.csv``
  - T = GEN (chữ ký thật) hoặc FOR (chữ ký giả skilled)
  - SID: người sở hữu chữ ký (thư mục USER<SID>), WID: người thực hiện ký
  - NR: 1–45 với GEN (15 chữ ký / phiên, 3 phiên), 1–20 với FOR (10 ở phiên 2, 10 ở phiên 3)

Định dạng dữ liệu trung gian dùng chung cho cả nhóm là ``Signature`` (xem bên dưới):
``data`` là mảng float32 (N, 13) theo thứ tự ``COLUMNS``; ``timestamp`` tính bằng ms
và được dời về 0 ở điểm đầu tiên.
"""
from __future__ import annotations

import pickle
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

COLUMNS = (
    "x", "y", "timestamp", "pressure", "fingerarea",
    "velocityx", "velocityy",
    "accelx", "accely", "accelz",
    "gyrox", "gyroy", "gyroz",
)
COL = {name: i for i, name in enumerate(COLUMNS)}

DEFAULT_ROOT = Path(__file__).resolve().parent.parent / "dataset" / "MOBISIG"
CACHE_VERSION = 1

_FNAME_RE = re.compile(r"^SIGN_(GEN|FOR)_USER(\d+)_USER(\d+)_(\d+)\.csv$", re.IGNORECASE)


@dataclass
class Signature:
    owner: int          # SID – chữ ký này được dùng cho tài khoản của ai
    writer: int         # WID – ai thực sự ký
    genuine: bool       # True nếu GEN, False nếu FOR (skilled forgery)
    index: int          # NR trong tên file
    session: int        # 1, 2 hoặc 3
    data: np.ndarray = field(repr=False)  # (N, 13) float32, cột theo COLUMNS

    @property
    def key(self) -> str:
        kind = "GEN" if self.genuine else "FOR"
        return f"{kind}_{self.owner}_{self.writer}_{self.index}"

    def __len__(self) -> int:
        return len(self.data)

    def channel(self, name: str) -> np.ndarray:
        return self.data[:, COL[name]]


def session_of(genuine: bool, index: int) -> int:
    if genuine:
        return (index - 1) // 15 + 1
    return 2 if index <= 10 else 3


def parse_filename(name: str) -> dict:
    m = _FNAME_RE.match(Path(name).name)
    if m is None:
        raise ValueError(f"Tên file không đúng quy ước MOBISIG: {name}")
    kind, sid, wid, nr = m.groups()
    genuine = kind.upper() == "GEN"
    sid, wid, nr = int(sid), int(wid), int(nr)
    if genuine != (sid == wid):
        raise ValueError(f"SID/WID mâu thuẫn với loại chữ ký: {name}")
    return dict(owner=sid, writer=wid, genuine=genuine, index=nr,
                session=session_of(genuine, nr))


def read_csv(path: str | Path) -> np.ndarray:
    arr = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64, ndmin=2)
    if arr.shape[1] != len(COLUMNS):
        raise ValueError(f"{path}: có {arr.shape[1]} cột, cần {len(COLUMNS)}")
    return arr


def clean(arr: np.ndarray) -> np.ndarray:
    """Bỏ các điểm trùng timestamp (giữ điểm cuối) và dời timestamp về 0."""
    arr = arr[np.argsort(arr[:, COL["timestamp"]], kind="stable")]
    t = arr[:, COL["timestamp"]]
    keep = np.append(np.diff(t) != 0, True)
    arr = arr[keep].copy()
    arr[:, COL["timestamp"]] -= arr[0, COL["timestamp"]]
    return arr


def load_signature(path: str | Path) -> Signature:
    meta = parse_filename(Path(path).name)
    data = clean(read_csv(path)).astype(np.float32)
    return Signature(data=data, **meta)


def load_mobisig(root: str | Path = DEFAULT_ROOT,
                 users: Iterable[int] | None = None,
                 cache: str | Path | None = "auto") -> list[Signature]:
    """Đọc toàn bộ MOBISIG, sắp xếp theo (owner, genuine trước, index).

    ``cache="auto"`` lưu bản pickle cạnh thư mục dữ liệu để lần sau đọc nhanh
    (đọc 5395 file CSV mất ~30 giây). ``cache=None`` để tắt.
    """
    root = Path(root)
    if cache == "auto":
        cache = root.parent / f"mobisig_cache_v{CACHE_VERSION}.pkl"
    sigs: list[Signature] | None = None
    if cache is not None and Path(cache).exists():
        with open(cache, "rb") as f:
            sigs = pickle.load(f)
    if sigs is None:
        files = sorted(root.glob("USER*/SIGN_*.csv"))
        if not files:
            raise FileNotFoundError(f"Không tìm thấy file chữ ký trong {root}")
        sigs = [load_signature(p) for p in files]
        sigs.sort(key=lambda s: (s.owner, not s.genuine, s.index))
        if cache is not None:
            with open(cache, "wb") as f:
                pickle.dump(sigs, f, protocol=pickle.HIGHEST_PROTOCOL)
    if users is not None:
        wanted = set(users)
        sigs = [s for s in sigs if s.owner in wanted]
    return sigs


def group_by_owner(sigs: Sequence[Signature]) -> dict[int, dict[str, list[Signature]]]:
    """{owner: {"genuine": [...45], "skilled": [...20]}} theo thứ tự index."""
    out: dict[int, dict[str, list[Signature]]] = {}
    for s in sorted(sigs, key=lambda s: (s.owner, s.index)):
        d = out.setdefault(s.owner, {"genuine": [], "skilled": []})
        d["genuine" if s.genuine else "skilled"].append(s)
    return out


# ---------------------------------------------------------------------------
# Chuẩn hóa vị trí / kích thước
# ---------------------------------------------------------------------------

def normalize_xy(xy: np.ndarray, method: str = "height") -> np.ndarray:
    """Trừ tâm và chuẩn hóa kích thước tọa độ (N, 2).

    - ``"none"``: chỉ trừ tâm
    - ``"height"``: chia cho chiều cao khung bao (giữ tỉ lệ khung hình)
    - ``"box"``: đưa vào [-0.5, 0.5] riêng từng trục (mất tỉ lệ khung hình)
    - ``"zscore"``: trừ trung bình, chia độ lệch chuẩn từng trục

    Trục y được lật (màn hình có y hướng xuống) để chữ ký đúng chiều khi vẽ.
    """
    xy = np.asarray(xy, dtype=np.float64).copy()
    xy[:, 1] = -xy[:, 1]
    if method == "zscore":
        return (xy - xy.mean(0)) / np.maximum(xy.std(0), 1e-8)
    lo, hi = xy.min(0), xy.max(0)
    xy -= (lo + hi) / 2 if method in ("height", "box") else xy.mean(0)
    if method == "height":
        xy /= max(hi[1] - lo[1], 1e-8)
    elif method == "box":
        xy /= np.maximum(hi - lo, 1e-8)
    elif method != "none":
        raise ValueError(f"method không hợp lệ: {method}")
    return xy


# ---------------------------------------------------------------------------
# Xử lý độ dài chuỗi
# ---------------------------------------------------------------------------

def resample_time(arr: np.ndarray, t: np.ndarray, rate_hz: float = 60.0) -> np.ndarray:
    """Nội suy tuyến tính về tần số lấy mẫu đều (MOBISIG lấy mẫu theo sự kiện ~60 Hz)."""
    step = 1000.0 / rate_hz
    t_new = np.arange(t[0], t[-1] + 1e-9, step)
    return _interp_rows(arr, t, t_new)


def resample_length(arr: np.ndarray, length: int) -> np.ndarray:
    """Nội suy tuyến tính chuỗi (N, D) về đúng ``length`` điểm."""
    arr = np.asarray(arr)
    if len(arr) == 1:
        return np.repeat(arr, length, axis=0)
    src = np.linspace(0.0, 1.0, len(arr))
    dst = np.linspace(0.0, 1.0, length)
    return _interp_rows(arr, src, dst)


def _interp_rows(arr: np.ndarray, src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float64)
    out = np.empty((len(dst), arr.shape[1]), dtype=np.float64)
    for j in range(arr.shape[1]):
        out[:, j] = np.interp(dst, src, arr[:, j])
    return out


def pad_sequences(seqs: Sequence[np.ndarray], max_len: int | None = None,
                  truncate: str = "post", value: float = 0.0,
                  dtype=np.float32) -> tuple[np.ndarray, np.ndarray]:
    """Gộp các chuỗi (N_i, D) thành mảng (B, L, D) + độ dài thật (B,).

    Chuỗi dài hơn ``max_len`` bị cắt (``truncate="post"`` cắt đuôi, ``"pre"`` cắt đầu).
    Dùng độ dài trả về cho ``pack_padded_sequence`` trong PyTorch.
    """
    lengths = np.array([len(s) for s in seqs], dtype=np.int64)
    L = int(lengths.max()) if max_len is None else int(max_len)
    D = seqs[0].shape[1]
    out = np.full((len(seqs), L, D), value, dtype=dtype)
    for i, s in enumerate(seqs):
        s = s[:L] if truncate == "post" else s[-L:]
        out[i, :len(s)] = s
    return out, np.minimum(lengths, L)


def length_stats(sigs: Sequence[Signature]) -> dict:
    n = np.array([len(s) for s in sigs])
    q = np.percentile(n, [0, 5, 50, 95, 99, 100])
    return dict(zip(["min", "p5", "median", "p95", "p99", "max"], q.tolist()))
