"""T1 – Đọc và tiền xử lý dữ liệu SVC2004 Task 1 / Task 2.

Giao diện ``load_svc()`` và ``SvcSignature`` giữ nguyên so với bản tối thiểu.
Tiền xử lý dùng chung: ``align()`` trừ tâm khối rồi xoay theo góc tiếp tuyến trung bình
(Handbook ch.10). Điểm nhấc bút (button = 0) được giữ mặc định; ``without_penup()`` bỏ chúng.

Định dạng file (bài SVC2004, mục 3.3): ``UxSy.TXT``, x = người (1–40), y = chữ ký
(1–20 thật, 21–40 giả skilled). Dòng đầu là số điểm; mỗi dòng sau:
``x  y  timestamp  button  [azimuth  altitude  pressure]`` (3 cột cuối chỉ có ở Task 2).
button = 1 khi bút chạm, 0 khi nhấc bút.

Timestamp trong dữ liệu không đều (có bước âm), nên các module khác giả định lấy mẫu
đều ``FS`` = 100 Hz theo chỉ số điểm.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

FS = 100.0                     # Hz, giả định lấy mẫu đều
COLUMNS = ("x", "y", "timestamp", "button", "azimuth", "altitude", "pressure")
COL = {name: i for i, name in enumerate(COLUMNS)}
DATASET_DIR = Path(__file__).resolve().parent.parent / "dataset"
N_USERS, N_GENUINE, N_FORGERY = 40, 20, 20

_FNAME_RE = re.compile(r"^U(\d+)S(\d+)\.TXT$", re.IGNORECASE)


@dataclass
class SvcSignature:
    user: int                       # người sở hữu chữ ký (1–40)
    index: int                      # 1–40 theo tên file
    data: np.ndarray = field(repr=False)  # (N, 4) Task 1 hoặc (N, 7) Task 2, float64, cột theo COLUMNS

    @property
    def genuine(self) -> bool:
        return self.index <= N_GENUINE

    @property
    def session(self) -> int | None:
        """Phiên ký của chữ ký thật (S1–S10 phiên 1, S11–S20 phiên 2); None với chữ ký giả."""
        return (1 if self.index <= 10 else 2) if self.genuine else None

    @property
    def has_pressure(self) -> bool:
        return self.data.shape[1] >= 7

    def channel(self, name: str) -> np.ndarray:
        return self.data[:, COL[name]]

    def without_penup(self) -> "SvcSignature":
        """Bỏ các điểm button = 0; giữ nguyên nếu không còn điểm chạm."""
        mask = self.channel("button") > 0
        if not mask.any() or bool(mask.all()):
            return self
        return SvcSignature(self.user, self.index, self.data[mask])

    def aligned_xy(self) -> tuple[np.ndarray, np.ndarray]:
        """Tọa độ đã trừ tâm khối và xoay theo góc tiếp tuyến trung bình."""
        return align(self.channel("x"), self.channel("y"))

    def __len__(self) -> int:
        return len(self.data)


Signatures = dict[tuple[int, int], SvcSignature]   # (user, index) → chữ ký


def task_dir(task: int, root: str | Path | None = None) -> Path:
    """Thư mục chứa ``U1S1.TXT`` của task, chấp nhận ``dataset/Task1/`` hoặc ``dataset/Task1/Task1/``."""
    base = Path(root) if root is not None else DATASET_DIR / f"Task{task}"
    for d in (base, base / f"Task{task}"):
        if (d / "U1S1.TXT").exists() or (d / "u1s1.txt").exists():
            return d
    hits = sorted(base.rglob("U1S1.TXT"))
    if hits:
        return hits[0].parent
    raise FileNotFoundError(f"Không thấy U1S1.TXT trong {base}: giải nén Task{task}.zip vào dataset/")


def read_signature(path: str | Path) -> np.ndarray:
    path = Path(path)
    with open(path) as f:
        n = int(f.readline().split()[0])
        arr = np.loadtxt(f, dtype=np.float64, ndmin=2)
    if len(arr) != n:
        raise ValueError(f"{path.name}: dòng đầu ghi {n} điểm nhưng có {len(arr)}")
    if arr.shape[1] not in (4, 7):
        raise ValueError(f"{path.name}: có {arr.shape[1]} cột, cần 4 (Task 1) hoặc 7 (Task 2)")
    return arr


def load_svc(task: int, root: str | Path | None = None) -> Signatures:
    """Đọc toàn bộ 40 × 40 chữ ký của một task."""
    d = task_dir(task, root)
    sigs: Signatures = {}
    for p in d.iterdir():
        m = _FNAME_RE.match(p.name)
        if m:
            u, s = int(m.group(1)), int(m.group(2))
            sigs[(u, s)] = SvcSignature(u, s, read_signature(p))
    expected = N_USERS * (N_GENUINE + N_FORGERY)
    if len(sigs) != expected:
        raise ValueError(f"Task {task}: đọc được {len(sigs)} chữ ký, cần {expected}")
    return dict(sorted(sigs.items()))


def users_of(sigs: Signatures) -> list[int]:
    return sorted({u for u, _ in sigs})


def align(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Trừ tâm khối rồi xoay sao cho góc tiếp tuyến trung bình bằng 0."""
    x = np.asarray(x, dtype=np.float64) - np.mean(x)
    y = np.asarray(y, dtype=np.float64) - np.mean(y)
    dx, dy = np.diff(x), np.diff(y)
    step = np.hypot(dx, dy)
    moving = step > 0
    if moving.any():
        ang = np.arctan2(np.sin(np.arctan2(dy[moving], dx[moving])).mean(),
                         np.cos(np.arctan2(dy[moving], dx[moving])).mean())
        c, s = np.cos(-ang), np.sin(-ang)
        x, y = c * x - s * y, s * x + c * y
    return x, y
