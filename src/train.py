"""T5 – Huấn luyện Siamese RNN, chọn epoch theo EER validation, chấm điểm tập eval.

Ví dụ:
  python -m src.train --variant blstm --scenario skilled --seed 0
  python -m src.train --variant lstm --scenario skilled --epochs 2 --limit-users 6 --length 64   # chạy thử

Mỗi run ghi vào ``<out>/<variant>_<scenario>_L<length>_s<seed>/``:
  config.json      siêu tham số, epoch tốt nhất, ngưỡng EER trên validation (cho T9)
  history.csv      train loss, EER validation theo epoch (vẽ đường huấn luyện như Hình 6 của [1])
  best.pt          trọng số tốt nhất + cấu hình mô hình
  scores_val.npz   điểm validation, scores_eval.npz điểm eval (định dạng của evaluation.py)
và thêm dòng vào ``<out>/rnn_summary.csv`` (cùng cột với dtw_baseline.csv + model, scenario, seed).

Tiêu chí chọn epoch (EER 4vs1 trên validation): skilled → EER skilled; random → EER random;
skilled+random → trung bình hai EER.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
from torch import nn

from .data import DEFAULT_ROOT, group_by_owner, load_mobisig
from .evaluation import (Scores, aggregate, build_trials, eer_threshold, pooled, save_scores,
                         split_users, summarize)
from .model import VARIANTS, build_model, count_params
from .pairs import (SCENARIOS, build_features, describe_pairs, make_loader, protocol_pairs,
                    scores_from_flat, train_pairs)

# ---------------------------------------------------------------------------
# Chấm điểm theo giao thức
# ---------------------------------------------------------------------------

@torch.no_grad()
def score_protocol(model: nn.Module, feats: Mapping[str, np.ndarray], trials,
                   device: str = "cpu", batch: int = 512, flat=None) -> Scores:
    """Điểm 0–1 (trung bình hai chiều) cho mọi cặp của giao thức → ``{user: {kind: (n_enroll, n_test)}}``."""
    model.eval()
    flat = protocol_pairs(trials) if flat is None else flat
    out = np.empty(len(flat), dtype=np.float64)
    for i in range(0, len(flat), batch):
        chunk = flat[i:i + batch]
        a = torch.from_numpy(np.stack([feats[p[4]] for p in chunk])).to(device)
        b = torch.from_numpy(np.stack([feats[p[5]] for p in chunk])).to(device)
        out[i:i + len(chunk)] = model.score(a, b).cpu().numpy()
    return scores_from_flat(trials, flat, out)


def criterion(summary: Mapping[str, float], scenario: str) -> float:
    if scenario == "skilled":
        return summary["EER_skilled"]
    if scenario == "random":
        return summary["EER_random"]
    return 0.5 * (summary["EER_skilled"] + summary["EER_random"])


def demo_threshold(scores: Scores, scenario: str) -> float:
    """Ngưỡng tại EER trên validation (4vs1) cho loại giả mạo của kịch bản, dùng cho demo (T9)."""
    s = aggregate(scores, "mean")
    impostors = {"skilled": ["skilled"], "random": ["random"],
                 "skilled+random": ["skilled", "random"]}[scenario]
    imp = np.concatenate([pooled(s, k) for k in impostors])
    return eer_threshold(pooled(s, "genuine"), imp, higher_is_genuine=True)


def report(scores: Scores) -> dict[str, dict[str, float]]:
    """EER cho 1vs1 (mọi cặp, như Bảng II của [1]) và 4vs1 (trung bình, như Bảng III)."""
    return {mode: summarize(aggregate(scores, agg), higher_is_genuine=True)
            for mode, agg in (("1vs1", "1vs1"), ("4vs1", "mean"))}


# ---------------------------------------------------------------------------
# Huấn luyện
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device(name: str) -> str:
    if name != "auto":
        return name
    return "cuda" if torch.cuda.is_available() else "cpu"


def train_one_epoch(model, loader, opt, loss_fn, device, clip: float | None) -> float:
    model.train()
    total, n = 0.0, 0
    for a, b, y in loader:
        a, b, y = a.to(device, non_blocking=True), b.to(device, non_blocking=True), y.to(device)
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model(a, b), y)
        loss.backward()
        if clip:
            nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()
        total += loss.item() * len(y)
        n += len(y)
    return total / max(n, 1)


def append_summary(path: Path, rows: Sequence[dict]) -> None:
    write_header = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        if write_header:
            w.writeheader()
        w.writerows(rows)


def run(args: argparse.Namespace) -> dict:
    set_seed(args.seed)
    device = pick_device(args.device)
    if device == "cuda":
        torch.backends.cudnn.benchmark = True
    if args.threads:
        torch.set_num_threads(args.threads)

    name = f"{args.variant}_{args.scenario}_L{args.length}_s{args.seed}"
    out_root = Path(args.out)
    run_dir = out_root / name
    run_dir.mkdir(parents=True, exist_ok=True)

    # --- Dữ liệu ---------------------------------------------------------
    train_u, val_u, eval_u = split_users("train"), split_users("val"), split_users("eval")
    if args.limit_users:
        train_u, val_u, eval_u = (u[:args.limit_users] for u in (train_u, val_u, eval_u))
    cache_dir = Path(args.cache_dir) if args.cache_dir else Path(args.data_root).parent
    cache_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    sigs = load_mobisig(args.data_root, users=train_u + val_u + eval_u,
                        cache=cache_dir / "mobisig_cache_v1.pkl")
    feats = build_features(sigs, args.features, args.length,
                           cache=cache_dir / f"feats_{args.features}_L{args.length}.npz")
    groups = group_by_owner(sigs)
    val_trials = build_trials(sigs, val_u, n_enroll=4)
    val_flat = protocol_pairs(val_trials)
    in_dim = next(iter(feats.values())).shape[1]
    print(f"[{name}] {len(sigs)} chữ ký, đặc trưng {args.features} ({in_dim} kênh), L={args.length}, "
          f"{device} | train {len(train_u)} người, val {len(val_u)}, eval {len(eval_u)} | "
          f"{time.time() - t0:.0f}s", flush=True)

    # --- Mô hình -----------------------------------------------------------
    model = build_model(args.variant, in_dim=in_dim, dropout=args.dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()
    config = {**vars(args), "name": name, "device": device, "in_dim": in_dim,
              "model": model.config, "n_params": count_params(model),
              "users": {"train": train_u, "val": val_u, "eval": eval_u}}
    print(f"[{name}] {count_params(model):,d} tham số", flush=True)

    # --- Vòng epoch ----------------------------------------------------------
    history, best, best_epoch, bad = [], float("inf"), 0, 0
    for epoch in range(1, args.epochs + 1):
        t_ep = time.time()
        pairs = train_pairs(groups, train_u, args.scenario, args.pairs_per_user,
                            rng=args.seed * 100_003 + epoch)
        if epoch == 1:
            print(f"[{name}] cặp mỗi epoch: {describe_pairs(pairs)}", flush=True)
        loader = make_loader(feats, pairs, args.batch, shuffle=True, swap_prob=0.5,
                             num_workers=args.num_workers, seed=args.seed * 100_003 + epoch,
                             pin_memory=device == "cuda")
        loss = train_one_epoch(model, loader, opt, loss_fn, device, args.clip)
        val = summarize(aggregate(score_protocol(model, feats, val_trials, device, flat=val_flat), "mean"),
                        higher_is_genuine=True)
        crit = criterion(val, args.scenario)
        row = {"epoch": epoch, "train_loss": round(loss, 5),
               "val_EER_skilled": round(val["EER_skilled"], 3),
               "val_EER_random": round(val["EER_random"], 3),
               "criterion": round(crit, 3), "seconds": round(time.time() - t_ep, 1)}
        history.append(row)
        improved = crit < best - 1e-9
        if improved:
            best, best_epoch, bad = crit, epoch, 0
            torch.save({"state_dict": model.state_dict(), "model": model.config,
                        "variant": args.variant, "epoch": epoch}, run_dir / "best.pt")
        else:
            bad += 1
        print(f"[{name}] epoch {epoch:3d} | loss {loss:.4f} | val EER skilled {val['EER_skilled']:6.2f} "
              f"random {val['EER_random']:6.2f} | {row['seconds']:.0f}s{'  *' if improved else ''}",
              flush=True)
        with open(run_dir / "history.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            w.writeheader()
            w.writerows(history)
        if bad >= args.patience:
            print(f"[{name}] dừng sớm: {args.patience} epoch không cải thiện", flush=True)
            break

    # --- Chấm điểm bằng mô hình tốt nhất -------------------------------------
    ckpt = torch.load(run_dir / "best.pt", map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    val_scores = score_protocol(model, feats, val_trials, device, flat=val_flat)
    eval_scores = score_protocol(model, feats, build_trials(sigs, eval_u, n_enroll=4), device)
    save_scores(run_dir / "scores_val.npz", val_scores)
    save_scores(run_dir / "scores_eval.npz", eval_scores)

    config.update(best_epoch=best_epoch, best_val_criterion=best, epochs_run=len(history),
                  threshold=demo_threshold(val_scores, args.scenario),
                  val=report(val_scores), eval=report(eval_scores))
    (run_dir / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

    rows = []
    for split, rep in (("val", config["val"]), ("eval", config["eval"])):
        for mode, s in rep.items():
            rows.append({"model": args.variant, "scenario": args.scenario, "seed": args.seed,
                         "features": args.features, "length": args.length, "split": split,
                         "n_enroll": 4, "mode": mode, "best_epoch": best_epoch,
                         "n_users": len(val_u if split == "val" else eval_u),
                         **{k: round(v, 3) for k, v in s.items()}})
    append_summary(out_root / "rnn_summary.csv", rows)
    e = config["eval"]
    print(f"[{name}] XONG | epoch tốt nhất {best_epoch} | eval 1vs1 skilled {e['1vs1']['EER_skilled']:.2f} "
          f"random {e['1vs1']['EER_random']:.2f} | 4vs1 skilled {e['4vs1']['EER_skilled']:.2f} "
          f"random {e['4vs1']['EER_random']:.2f}", flush=True)
    return config


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Huấn luyện Siamese RNN trên MOBISIG")
    p.add_argument("--variant", choices=VARIANTS, default="blstm")
    p.add_argument("--scenario", choices=SCENARIOS, default="skilled")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--features", default="tf23")
    p.add_argument("--length", type=int, default=256)
    p.add_argument("--pairs-per-user", type=int, default=96)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--data-root", default=str(DEFAULT_ROOT))
    p.add_argument("--cache-dir", default=None, help="nơi ghi cache (Kaggle: /kaggle/working)")
    p.add_argument("--out", default="results/rnn")
    p.add_argument("--device", default="auto")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--limit-users", type=int, default=None, help="chạy thử với N người mỗi tập")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    run(parse_args(argv))


if __name__ == "__main__":
    main()
