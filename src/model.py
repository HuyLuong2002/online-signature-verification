"""T5 – Siamese RNN theo Hình 5 của [1].

  chữ ký a (L, 23) ─┐                       ┌─ nhánh RNN 46 khối nhớ (dùng chung trọng số)
  chữ ký b (L, 23) ─┘ → mỗi bên qua nhánh ──┘
  → nối theo chiều đặc trưng tại từng bước t → RNN 23 khối nhớ → trạng thái cuối
  → Linear → logit (sigmoid khi chấm điểm, 1 = cùng người)

4 biến thể: ``lstm``, ``gru``, ``blstm``, ``bgru`` (chữ ``b`` = hai chiều).
Hai chữ ký phải cùng độ dài L (nội suy ở ``pairs.signature_features``).

Đo tốc độ trên máy: ``python -m src.model --bench``.
"""
from __future__ import annotations

import argparse
import time

import torch
from torch import nn

VARIANTS = ("lstm", "gru", "blstm", "bgru")


class SiameseRNN(nn.Module):
    def __init__(self, in_dim: int = 23, cell: str = "lstm", bidirectional: bool = False,
                 h1: int = 46, h2: int = 23, dropout: float = 0.0):
        super().__init__()
        if cell not in ("lstm", "gru"):
            raise ValueError(f"cell không hợp lệ: {cell}")
        RNN = nn.LSTM if cell == "lstm" else nn.GRU
        self.config = dict(in_dim=in_dim, cell=cell, bidirectional=bidirectional,
                           h1=h1, h2=h2, dropout=dropout)
        self.k = 2 if bidirectional else 1
        self.branch = RNN(in_dim, h1, batch_first=True, bidirectional=bidirectional)
        self.drop = nn.Dropout(dropout)
        self.top = RNN(2 * self.k * h1, h2, batch_first=True, bidirectional=bidirectional)
        self.head = nn.Linear(self.k * h2, 1)

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """a, b: (B, L, D) cùng L → logit (B,)."""
        if a.shape != b.shape:
            raise ValueError(f"Hai chữ ký phải cùng kích thước: {tuple(a.shape)} và {tuple(b.shape)}")
        ha, _ = self.branch(a)
        hb, _ = self.branch(b)
        h = self.drop(torch.cat([ha, hb], dim=-1))     # (B, L, 2·k·h1)
        _, hn = self.top(h)
        if isinstance(hn, tuple):                       # LSTM trả (h_n, c_n)
            hn = hn[0]
        z = torch.cat(list(hn[-self.k:]), dim=-1)       # (B, k·h2): chiều xuôi (+ chiều ngược)
        return self.head(z).squeeze(-1)

    @torch.no_grad()
    def score(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Điểm 0–1, trung bình hai chiều f(a, b) và f(b, a) vì mạng không đối xứng."""
        return 0.5 * (torch.sigmoid(self(a, b)) + torch.sigmoid(self(b, a)))


def build_model(variant: str = "blstm", in_dim: int = 23, dropout: float = 0.0, **kw) -> SiameseRNN:
    if variant not in VARIANTS:
        raise ValueError(f"variant không hợp lệ: {variant} (chọn {VARIANTS})")
    return SiameseRNN(in_dim, cell=variant.lstrip("b"), bidirectional=variant.startswith("b"),
                      dropout=dropout, **kw)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Đo tốc độ
# ---------------------------------------------------------------------------

def bench(variants=VARIANTS, length: int = 256, batch: int = 128, steps: int = 10,
          pairs_per_epoch: int = 9600, val_pairs: int = 2928, threads: int | None = None) -> None:
    """Thời gian train 1 epoch và chấm validation 1 lần, trên dữ liệu ngẫu nhiên cùng kích thước."""
    if threads:
        torch.set_num_threads(threads)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"torch {torch.__version__} | thiết bị {dev} | {torch.get_num_threads()} luồng | "
          f"L={length}, batch={batch}")
    a = torch.randn(batch, length, 23, device=dev)
    b = torch.randn(batch, length, 23, device=dev)
    y = torch.randint(0, 2, (batch,), device=dev).float()
    for v in variants:
        m = build_model(v).to(dev)
        opt = torch.optim.Adam(m.parameters(), 1e-3)
        loss_fn = nn.BCEWithLogitsLoss()
        for i in range(steps + 2):                      # 2 bước đầu để khởi động
            if i == 2:
                t0 = time.perf_counter()
            opt.zero_grad()
            loss_fn(m(a, b), y).backward()
            opt.step()
        t_step = (time.perf_counter() - t0) / steps
        m.eval()
        t0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(3):
                m.score(a, b)
        t_inf = (time.perf_counter() - t0) / 3
        n_steps = -(-pairs_per_epoch // batch)
        t_epoch = t_step * n_steps + t_inf * (-(-val_pairs // batch))
        print(f"{v:6s} {count_params(m):7,d} tham số | {t_step:.2f} s/bước train | "
              f"~{t_epoch:.0f} s/epoch (train {pairs_per_epoch} cặp + chấm val {val_pairs} cặp) | "
              f"100 epoch ≈ {t_epoch * 100 / 60:.0f} phút")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Siamese RNN – đo tốc độ")
    p.add_argument("--bench", action="store_true")
    p.add_argument("--variants", nargs="+", default=list(VARIANTS))
    p.add_argument("--length", type=int, default=256)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--threads", type=int, default=None)
    args = p.parse_args()
    if args.bench:
        bench(args.variants, args.length, args.batch, args.steps, threads=args.threads)
    else:
        for v in VARIANTS:
            print(v, f"{count_params(build_model(v)):,d} tham số")
