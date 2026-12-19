"""T4 – Tạo cặp chữ ký cho Siamese RNN và DataLoader.

Ba loại cặp (chỉ lấy trong các người thuộc tập train):
  - thật–thật cùng người              nhãn 1
  - thật–giả skilled của cùng người   nhãn 0
  - thật của u – thật của v ≠ u       nhãn 0 (giả random)

Ba kịch bản huấn luyện theo [1]: ``"skilled"``, ``"random"``, ``"skilled+random"``
(cặp âm nửa skilled, nửa random). Hai lớp luôn cân bằng 50/50.

Khác [1] (tập cặp cố định 4 × 12 × 300): mỗi epoch rút lại ngẫu nhiên
``pairs_per_user`` cặp dương và chừng đó cặp âm cho mỗi người, vì MOBISIG chỉ có
50 người train nên cặp cố định dễ overfit.

Đặc trưng được nội suy về cùng độ dài ``length`` (mặc định 256) vì lớp 2 của mạng
nối hai nhánh theo từng bước thời gian (Hình 5 của [1]).

Cặp được biểu diễn bằng khóa chữ ký: ``(key_a, key_b, label)``, ``key_a`` luôn là
chữ ký thật của người được nhận danh.
"""
from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

from .data import Signature, group_by_owner, resample_length
from .evaluation import KINDS, Scores, Trials
from .time_functions import extract

Pair = tuple[str, str, int]
SCENARIOS = ("skilled", "random", "skilled+random")

# ---------------------------------------------------------------------------
# Đặc trưng
# ---------------------------------------------------------------------------

def signature_features(sig: Signature | np.ndarray, feature_set: str = "tf23",
                       length: int | None = 256, normalize: str = "signature") -> np.ndarray:
    """Đặc trưng (length, D) float32 của một chữ ký; ``length=None`` giữ độ dài gốc."""
    f = extract(sig, feature_set, normalize=normalize)
    if length is not None:
        f = resample_length(f, length)
    return np.ascontiguousarray(f, dtype=np.float32)


def build_features(sigs: Sequence[Signature], feature_set: str = "tf23",
                   length: int | None = 256, normalize: str = "signature",
                   cache: str | Path | None = None) -> dict[str, np.ndarray]:
    """``{sig.key: (length, D)}`` cho mọi chữ ký; có ``cache`` thì lưu / đọc ``.npz``.

    File cache ghi kèm cấu hình; nếu cấu hình khác thì tính lại.
    """
    meta = {"feature_set": feature_set, "length": length, "normalize": normalize}
    if cache is not None and Path(cache).exists():
        with np.load(cache) as z:
            if "__meta__" in z.files and json.loads(str(z["__meta__"])) == meta:
                feats = {k: z[k] for k in z.files if k != "__meta__"}
                if all(s.key in feats for s in sigs):
                    return {s.key: feats[s.key] for s in sigs}
    feats = {s.key: signature_features(s, feature_set, length, normalize) for s in sigs}
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, __meta__=json.dumps(meta), **feats)
    return feats


# ---------------------------------------------------------------------------
# Tạo cặp huấn luyện
# ---------------------------------------------------------------------------

def _choose(n_total: int, k: int, rng: np.random.Generator) -> np.ndarray:
    """k chỉ số không lặp trong [0, n_total); nếu k > n_total thì cho phép lặp."""
    return rng.choice(n_total, size=k, replace=k > n_total)


def _positive_pairs(gen: Sequence[Signature], k: int, rng: np.random.Generator) -> list[Pair]:
    combos = list(combinations(range(len(gen)), 2))
    return [(gen[i].key, gen[j].key, 1) for i, j in (combos[c] for c in _choose(len(combos), k, rng))]


def _skilled_pairs(gen: Sequence[Signature], forg: Sequence[Signature], k: int,
                   rng: np.random.Generator) -> list[Pair]:
    idx = _choose(len(gen) * len(forg), k, rng)
    return [(gen[c // len(forg)].key, forg[c % len(forg)].key, 0) for c in idx]


def _random_pairs(u: int, groups: Mapping[int, Mapping[str, list[Signature]]],
                  others: Sequence[int], k: int, rng: np.random.Generator) -> list[Pair]:
    gen = groups[u]["genuine"]
    seen: set[tuple[str, str]] = set()
    out: list[Pair] = []
    for _ in range(50 * k):                       # rút đến khi đủ k cặp khác nhau
        if len(out) == k:
            break
        v = int(others[rng.integers(len(others))])
        a = gen[rng.integers(len(gen))].key
        b = groups[v]["genuine"][rng.integers(len(groups[v]["genuine"]))].key
        if (a, b) not in seen:
            seen.add((a, b))
            out.append((a, b, 0))
    return out


def train_pairs(sigs_or_groups, users: Iterable[int], scenario: str,
                pairs_per_user: int = 96, rng: np.random.Generator | int | None = None) -> list[Pair]:
    """Rút một tập cặp huấn luyện (một epoch).

    Mỗi người u trong ``users``: ``pairs_per_user`` cặp dương + ``pairs_per_user`` cặp âm.
    Cặp random chỉ ghép với người khác **cũng thuộc ``users``** (không dùng người val / eval).
    Trong một người, các cặp cùng loại không trùng nhau.
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"scenario không hợp lệ: {scenario} (chọn {SCENARIOS})")
    groups = sigs_or_groups if isinstance(sigs_or_groups, Mapping) else group_by_owner(sigs_or_groups)
    users = sorted(users)
    if len(users) < 2 and scenario != "skilled":
        raise ValueError("Cặp random cần ít nhất 2 người")
    rng = np.random.default_rng(rng)
    k = pairs_per_user
    n_sk = {"skilled": k, "random": 0, "skilled+random": k // 2}[scenario]
    pairs: list[Pair] = []
    for u in users:
        gen, forg = groups[u]["genuine"], groups[u]["skilled"]
        pairs += _positive_pairs(gen, k, rng)
        if n_sk:
            pairs += _skilled_pairs(gen, forg, n_sk, rng)
        if k - n_sk:
            pairs += _random_pairs(u, groups, [v for v in users if v != u], k - n_sk, rng)
    return pairs


def pair_kind(pair: Pair) -> str:
    """``"genuine"`` / ``"skilled"`` / ``"random"`` của một cặp, suy ra từ khóa chữ ký."""
    a, b, label = pair
    if label == 1:
        return "genuine"
    return "skilled" if b.startswith("FOR_") else "random"


def describe_pairs(pairs: Sequence[Pair]) -> dict[str, int]:
    """Đếm số cặp theo loại, dùng để in log và kiểm tra cân bằng."""
    out = {k: 0 for k in KINDS}
    for p in pairs:
        out[pair_kind(p)] += 1
    return out


# ---------------------------------------------------------------------------
# Cặp theo giao thức đánh giá (validation / eval)
# ---------------------------------------------------------------------------

def protocol_pairs(trials: Mapping[int, Trials]) -> list[tuple[int, str, int, int, str, str]]:
    """Mọi cặp (chữ ký đăng ký, chữ ký kiểm tra) của giao thức, trải phẳng.

    Mỗi phần tử: ``(user, kind, i_enroll, j_test, key_enroll, key_test)``.
    Chấm điểm cả danh sách theo batch rồi dùng ``scores_from_flat`` để dựng lại ma trận.
    """
    out = []
    for u, tr in trials.items():
        for kind, tests in tr.tests().items():
            for i, e in enumerate(tr.enroll):
                for j, t in enumerate(tests):
                    out.append((u, kind, i, j, e.key, t.key))
    return out


def scores_from_flat(trials: Mapping[int, Trials], flat: Sequence[tuple], values: Sequence[float]) -> Scores:
    """Dựng lại ``{user: {kind: (n_enroll, n_test)}}`` từ điểm của ``protocol_pairs``."""
    if len(flat) != len(values):
        raise ValueError("Số điểm không khớp số cặp")
    out: Scores = {u: {k: np.full((len(tr.enroll), len(v)), np.nan, dtype=np.float64)
                       for k, v in tr.tests().items()} for u, tr in trials.items()}
    for (u, kind, i, j, _, _), s in zip(flat, values):
        out[u][kind][i, j] = s
    return out


# ---------------------------------------------------------------------------
# PyTorch Dataset / DataLoader
# ---------------------------------------------------------------------------

try:
    import torch
    from torch.utils.data import DataLoader, Dataset
except ImportError:            # cho phép dùng phần tạo cặp mà không cần torch
    torch = None
    Dataset = object


class PairDataset(Dataset):
    """Trả về ``(a, b, label)``: hai tensor (L, D) float32 và nhãn float (1 = cùng người).

    ``swap_prob``: xác suất đổi chỗ a và b. Mạng nối hai nhánh theo thứ tự nên
    f(a, b) ≠ f(b, a); đổi chỗ ngẫu nhiên khi train để mạng không phụ thuộc thứ tự.
    Đặt 0 khi chấm điểm.
    """

    def __init__(self, feats: Mapping[str, np.ndarray], pairs: Sequence[Pair], swap_prob: float = 0.5):
        if torch is None:
            raise ImportError("Cần cài PyTorch: pip install torch")
        missing = {k for a, b, _ in pairs for k in (a, b)} - set(feats)
        if missing:
            raise KeyError(f"Thiếu đặc trưng của {len(missing)} chữ ký, ví dụ {sorted(missing)[:3]}")
        self.feats = feats
        self.pairs = list(pairs)
        self.swap_prob = swap_prob

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, i: int):
        a, b, label = self.pairs[i]
        if self.swap_prob > 0 and torch.rand(()).item() < self.swap_prob:
            a, b = b, a
        return (torch.from_numpy(self.feats[a]), torch.from_numpy(self.feats[b]),
                torch.tensor(float(label)))


def make_loader(feats: Mapping[str, np.ndarray], pairs: Sequence[Pair], batch_size: int = 128,
                shuffle: bool = True, swap_prob: float = 0.5, num_workers: int = 0,
                seed: int | None = None, pin_memory: bool = False):
    """DataLoader cho cặp; mọi chữ ký cùng độ dài nên ghép batch bằng collate mặc định."""
    gen = None
    if seed is not None:
        gen = torch.Generator().manual_seed(seed)
    return DataLoader(PairDataset(feats, pairs, swap_prob), batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, generator=gen, pin_memory=pin_memory,
                      drop_last=False)
