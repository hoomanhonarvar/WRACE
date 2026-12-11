#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train the WRACE LIME head from the cached features (see extract_features.py).

Model independent: the same script is used for Gemma, Qwen or any other causal LM.
The hidden size and the number of cached layers are read from the feature cache, so the
only thing that selects the model is --model_name (e.g. gemma3-1b, qwen25-05b, qwen3-06b):

    cache dir  : <base_dir>/<model_name>/feature_cache
    output dir : <base_dir>/<model_name>/lime_regressor_v2

--cache_dir / --output_dir can still be given explicitly and override these defaults.

Compared with the previous version this script
  * trains on cached features -> seconds per epoch instead of ~5.5 minutes,
  * uses a compact head (SimpleLimeHead) with optional features-only ablation,
  * normalizes every example's targets by its own RMS (zero predictor = NMSE 1),
  * offers MSE, pairwise-rank, or MSE+rank losses,
  * reports per-example Spearman / Pearson / top-k overlap next to NMSE,
  * runs simple baselines (word identity, ridge on lexical / dynamic features),
  * has a --sanity_overfit mode, and a saner schedule / regularization.

The language model itself is not needed here; no generation and no LIME computation happen.

Examples:
    CUDA_VISIBLE_DEVICES=5 python train.py --model_name gemma3-1b
    CUDA_VISIBLE_DEVICES=5 python train.py --model_name qwen3-06b
"""

import argparse
import json
import math
import os
import random
import time
from datetime import datetime
from glob import glob

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import random_split
from tqdm import tqdm

from wrace import SimpleLimeHead


DEFAULT_BASE_DIR = "/mnt/disk3/honarvar/WRACE"


# -----------------------------------------------------------------------------
# Cache loading
# -----------------------------------------------------------------------------

class Split:
    """All cached examples of one JSONL split, stored as flat tensors."""

    def __init__(self, cache_dir, name):
        files = sorted(glob(os.path.join(cache_dir, name, "shard_*.pt")))
        if not files:
            raise FileNotFoundError(f"No shards found in {os.path.join(cache_dir, name)}. Run extract_features.py first.")
        shards = [torch.load(f, map_location="cpu", weights_only=True) for f in files]
        shards = [s for s in shards if not s.get("empty")]
        if not shards:
            raise RuntimeError(f"All shards of split {name!r} are empty.")
        self.name = name
        self.extra_names = shards[0]["extra_names"]
        self.selected_layers = shards[0]["selected_layers"]
        self.ids = [i for s in shards for i in s["ids"]]
        self.words = [w for s in shards for w in s["words"]]
        self.lengths = torch.cat([s["lengths"] for s in shards])
        self.word_states = torch.cat([s["word_states"] for s in shards])
        self.answer_mean = torch.cat([s["answer_mean"] for s in shards])
        self.extras = torch.cat([s["extras"] for s in shards])
        self.targets = torch.cat([s["targets"] for s in shards])
        del shards

        self.num_examples = len(self.ids)
        self.offsets = torch.cat([torch.zeros(1, dtype=torch.long), self.lengths.cumsum(0)])
        example_of_word = torch.repeat_interleave(torch.arange(self.num_examples), self.lengths)
        sums = torch.zeros(self.num_examples).index_add_(0, example_of_word, self.targets.square())
        self.rms = (sums / self.lengths).sqrt()
        self.valid = self.rms > 1e-12
        safe = torch.where(self.valid, self.rms, torch.ones_like(self.rms))
        self.norm_targets = self.targets / safe[example_of_word]

    def valid_subset(self, indices):
        kept = [i for i in indices if bool(self.valid[i])]
        return kept

    def word_index(self, example_ids):
        starts = self.offsets[example_ids].tolist()
        ends = self.offsets[torch.as_tensor(example_ids) + 1].tolist()
        return torch.cat([torch.arange(s, e) for s, e in zip(starts, ends)])


def make_batch(split, example_ids, extra_mean, extra_std, device):
    ids = torch.as_tensor(example_ids, dtype=torch.long)
    word_idx = split.word_index(ids)
    lengths = split.lengths[ids]
    return {
        "word_states": split.word_states[word_idx].to(device),
        "answer": split.answer_mean[ids].to(device),
        "example_index": torch.repeat_interleave(torch.arange(len(ids)), lengths).to(device),
        "extras": ((split.extras[word_idx] - extra_mean) / extra_std).to(device),
        "target": split.norm_targets[word_idx].to(device),
        "lengths": lengths.to(device),
    }


def to_padded(flat, lengths):
    batch, width = len(lengths), int(lengths.max())
    mask = torch.arange(width, device=flat.device).unsqueeze(0) < lengths.unsqueeze(1)
    padded = flat.new_zeros(batch, width)
    padded[mask] = flat
    return padded, mask


# -----------------------------------------------------------------------------
# Losses
# -----------------------------------------------------------------------------

def pairwise_rank_loss(pred, target, mask, num_partners=16):
    """Weighted logistic loss over random word pairs of the same example."""
    batch, width = pred.shape
    lengths = mask.sum(dim=1)
    partner = (torch.rand(batch, width, num_partners, device=pred.device) * lengths.view(-1, 1, 1)).long()
    partner = partner.clamp(max=width - 1).view(batch, -1)
    pred_j = pred.gather(1, partner).view(batch, width, num_partners)
    target_j = target.gather(1, partner).view(batch, width, num_partners)
    delta_pred = pred.unsqueeze(-1) - pred_j
    delta_target = target.unsqueeze(-1) - target_j
    weight = delta_target.abs().clamp(max=3.0) * (mask.unsqueeze(-1) & (delta_target.abs() > 1e-6))
    loss = F.softplus(-torch.sign(delta_target) * delta_pred) * weight
    return loss.sum() / weight.sum().clamp(min=1.0)


def compute_loss(flat_pred, batch, loss_type, rank_weight):
    pred, mask = to_padded(flat_pred, batch["lengths"])
    target, _ = to_padded(batch["target"], batch["lengths"])
    mse = ((pred - target).square() * mask).sum() / mask.sum()
    if loss_type == "mse":
        return mse
    rank = pairwise_rank_loss(pred, target, mask)
    return rank if loss_type == "rank" else mse + rank_weight * rank


# -----------------------------------------------------------------------------
# Metrics
# -----------------------------------------------------------------------------

def rankdata(values):
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    new_group = np.r_[True, sorted_values[1:] != sorted_values[:-1]]
    group_id = np.cumsum(new_group) - 1
    first = np.flatnonzero(new_group)
    counts = np.diff(np.r_[first, len(values)])
    average = (first + (counts - 1) / 2.0)[group_id]
    ranks = np.empty(len(values))
    ranks[order] = average
    return ranks


def pearson(a, b):
    a, b = a - a.mean(), b - b.mean()
    denominator = math.sqrt(float((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / denominator) if denominator > 0 else float("nan")


def compute_metrics(pred_flat, split, example_ids, target_scale, rank_metrics=True):
    """Metrics from flat predictions (normalized units) ordered like ``example_ids``."""
    pred_flat = np.asarray(pred_flat, dtype=np.float64)
    word_idx = split.word_index(torch.as_tensor(example_ids)).numpy()
    t_norm = split.norm_targets.numpy()[word_idx].astype(np.float64)
    t_orig = split.targets.numpy()[word_idx].astype(np.float64)
    lengths = split.lengths[torch.as_tensor(example_ids)].numpy()
    bounds = np.r_[0, np.cumsum(lengths)]
    n = len(lengths)
    per = {k: np.zeros(n) for k in ("sse_norm", "sse_orig", "spearman", "pearson", "topk")}
    for i in range(n):
        s, e = bounds[i], bounds[i + 1]
        p, tn, to = pred_flat[s:e], t_norm[s:e], t_orig[s:e]
        per["sse_norm"][i] = ((p - tn) ** 2).sum()
        per["sse_orig"][i] = ((p * target_scale - to) ** 2).sum()
        per["spearman"][i] = per["pearson"][i] = per["topk"][i] = float("nan")
        if rank_metrics and e - s >= 3:
            per["pearson"][i] = pearson(p, tn)
            per["spearman"][i] = pearson(rankdata(p), rankdata(tn))
            k = min(5, e - s)
            per["topk"][i] = len(set(np.argsort(-np.abs(p))[:k]) & set(np.argsort(-np.abs(tn))[:k])) / k
    per["words"] = lengths.astype(np.float64)
    return aggregate(per, target_scale)


def aggregate(per, target_scale, index=None):
    sel = slice(None) if index is None else index
    words = per["words"][sel].sum()
    out = {
        "nmse": per["sse_norm"][sel].sum() / words,            # per-example normalized; zero predictor = 1
        "nmse_orig": per["sse_orig"][sel].sum() / (words * target_scale ** 2),  # comparable with the old NMSE
        "words": int(words),
        "examples": int(len(per["words"][sel])),
    }
    for key in ("spearman", "pearson", "topk"):
        values = per[key][sel]
        out[key] = float(np.nanmean(values)) if np.isfinite(values).any() else float("nan")
    out["per_example"] = per
    return out


def bootstrap_ci(metrics, n_bootstrap, confidence_level, seed, target_scale):
    per = metrics["per_example"]
    rng = np.random.default_rng(seed)
    n = len(per["words"])
    keys = ("nmse", "nmse_orig", "spearman", "pearson", "topk")
    draws = np.empty((n_bootstrap, len(keys)))
    for b in range(n_bootstrap):
        agg = aggregate(per, target_scale, rng.integers(0, n, size=n))
        draws[b] = [agg[k] for k in keys]
    alpha = (1.0 - confidence_level) / 2.0
    low = np.nanpercentile(draws, 100 * alpha, axis=0)
    high = np.nanpercentile(draws, 100 * (1 - alpha), axis=0)
    return {k: [float(low[i]), float(high[i])] for i, k in enumerate(keys)}


def fmt(metrics):
    return (f"NMSE {metrics['nmse']:.4f} | NMSE(orig) {metrics['nmse_orig']:.4f} | "
            f"Spearman {metrics['spearman']:.4f} | Pearson {metrics['pearson']:.4f} | top5 {metrics['topk']:.3f}")


# -----------------------------------------------------------------------------
# Baselines
# -----------------------------------------------------------------------------

def gather_flat(split, example_ids, extra_mean, extra_std):
    word_idx = split.word_index(torch.as_tensor(example_ids))
    x = ((split.extras[word_idx] - extra_mean) / extra_std).numpy().astype(np.float64)
    y = split.norm_targets[word_idx].numpy().astype(np.float64)
    return x, y


def clean_key(word):
    return word.strip(".,;:!?\"'()[]{}“”‘’").lower()


def run_baselines(train, train_ids, evals, extra_names, extra_mean, extra_std, target_scale):
    results = {}
    x_train, y_train = gather_flat(train, train_ids, extra_mean, extra_std)

    def ridge(columns, lam=100.0):
        design = np.c_[x_train[:, columns], np.ones(len(x_train))]
        gram = design.T @ design + lam * np.eye(design.shape[1])
        weights = np.linalg.solve(gram, design.T @ y_train)
        return lambda x: np.c_[x[:, columns], np.ones(len(x))] @ weights

    static_cols = [i for i, n in enumerate(extra_names) if not n.startswith("dyn_")]
    all_cols = list(range(len(extra_names)))
    predictors = {
        "ridge_lexical_only": ridge(static_cols),
        "ridge_lexical_plus_dynamic": ridge(all_cols),
    }

    sums, counts = {}, {}
    for i in train_ids:
        s, e = int(train.offsets[i]), int(train.offsets[i + 1])
        for word, value in zip(train.words[i], train.norm_targets[s:e].tolist()):
            key = clean_key(word)
            sums[key] = sums.get(key, 0.0) + value
            counts[key] = counts.get(key, 0) + 1

    for name, (split, ids) in evals.items():
        x, _ = gather_flat(split, ids, extra_mean, extra_std)
        flat = {}
        flat["zero_predictor"] = np.zeros(len(x))
        word_pred = []
        for i in ids:
            for word in split.words[i]:
                key = clean_key(word)
                word_pred.append(sums.get(key, 0.0) / (counts.get(key, 0) + 5.0))
        flat["word_identity_mean"] = np.asarray(word_pred)
        for pname, predictor in predictors.items():
            flat[pname] = predictor(x)
        for bname, pred in flat.items():
            results.setdefault(bname, {})[name] = compute_metrics(pred, split, ids, target_scale)

    print("\nBaselines (per-example normalized targets)")
    for bname, per_split in results.items():
        for name, metrics in per_split.items():
            print(f"  {bname:<28} {name:<5} | {fmt(metrics)}")
    return {b: {n: {k: v for k, v in m.items() if k != "per_example"} for n, m in s.items()} for b, s in results.items()}


# -----------------------------------------------------------------------------
# Training / evaluation
# -----------------------------------------------------------------------------

@torch.no_grad()
def predict(model, split, example_ids, extra_mean, extra_std, device, batch_size):
    model.eval()
    chunks = []
    for start in range(0, len(example_ids), batch_size):
        batch = make_batch(split, example_ids[start:start + batch_size], extra_mean, extra_std, device)
        chunks.append(model(batch["word_states"], batch["answer"], batch["example_index"], batch["extras"]).float().cpu())
    return torch.cat(chunks).numpy()


def evaluate(model, split, example_ids, extra_mean, extra_std, device, batch_size, target_scale, rank_metrics=True):
    pred = predict(model, split, example_ids, extra_mean, extra_std, device, batch_size)
    return compute_metrics(pred, split, example_ids, target_scale, rank_metrics)


def train_epoch(model, optimizer, split, train_ids, extra_mean, extra_std, device, args):
    model.train()
    order = list(train_ids)
    random.shuffle(order)
    total, steps = 0.0, 0
    for start in range(0, len(order), args.batch_size):
        batch = make_batch(split, order[start:start + args.batch_size], extra_mean, extra_std, device)
        optimizer.zero_grad(set_to_none=True)
        pred = model(batch["word_states"], batch["answer"], batch["example_index"], batch["extras"]).float()
        loss = compute_loss(pred, batch, args.loss, args.rank_weight)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        total += loss.item()
        steps += 1
    return total / max(1, steps)


def build_model(args, train, device, dropout):
    # Hidden size and number of cached layers come from the cache, not from the model name,
    # so Gemma (1152), Qwen2.5-0.5B (896), Qwen3-0.6B (1024) etc. all work unchanged.
    hidden = train.word_states.shape[-1]
    return SimpleLimeHead(
        gemma_hidden_size=hidden,
        num_layers=train.word_states.shape[1],
        num_extra=0 if args.no_extras else len(train.extra_names),
        hidden_dim=args.hidden_dim,
        dropout=dropout,
        use_states=not args.no_states,
    ).to(device)


def sanity_overfit(args, train, train_ids, extra_mean, extra_std, device):
    ids = train_ids[: args.sanity_overfit]
    model = build_model(args, train, device, dropout=0.0)
    optimizer = AdamW(model.parameters(), lr=args.sanity_lr, weight_decay=0.0)
    print(f"\nSANITY: overfitting {len(ids)} training examples (dropout 0, lr {args.sanity_lr:g})")
    target_scale = float(torch.sqrt(train.targets.square().mean()))
    local = argparse.Namespace(**{**vars(args), "batch_size": len(ids)})
    for epoch in range(1, args.sanity_epochs + 1):
        train_epoch(model, optimizer, train, ids, extra_mean, extra_std, device, local)
        if epoch % 50 == 0 or epoch == args.sanity_epochs:
            m = evaluate(model, train, ids, extra_mean, extra_std, device, len(ids), target_scale)
            print(f"  epoch {epoch:4d} | {fmt(m)}")
    verdict = "PASS" if m["nmse"] < 0.1 else "FAIL"
    print(f"SANITY {verdict}: NMSE {m['nmse']:.4f} (< 0.1 expected if alignment/masks are correct and the head can memorize)")


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", default=None,
                        help="Folder name of the model under --base_dir (e.g. gemma3-1b, qwen25-05b, qwen3-06b). "
                             "Selects <base_dir>/<model_name>/feature_cache and .../lime_regressor_v2.")
    parser.add_argument("--base_dir", default=DEFAULT_BASE_DIR)
    parser.add_argument("--cache_dir", default=None, help="Override the feature-cache directory.")
    parser.add_argument("--output_dir", default=None, help="Override the output directory.")
    parser.add_argument("--tensorboard_dir", default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--learning_rate", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--patience", type=int, default=20, help="Early-stopping patience (epochs).")
    parser.add_argument("--lr_patience", type=int, default=5)
    parser.add_argument("--min_lr", type=float, default=1e-5)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--loss", choices=["mse", "rank", "mse+rank"], default="mse+rank")
    parser.add_argument("--rank_weight", type=float, default=1.0)
    parser.add_argument("--select_metric", choices=["auto", "nmse", "spearman"], default="auto")
    parser.add_argument("--no_states", action="store_true", help="Ablation: features only, ignore LM hidden states.")
    parser.add_argument("--no_extras", action="store_true", help="Ablation: hidden states only.")
    parser.add_argument("--skip_baselines", action="store_true")
    parser.add_argument("--sanity_overfit", type=int, default=0, help="Overfit N training examples and exit.")
    parser.add_argument("--sanity_epochs", type=int, default=400)
    parser.add_argument("--sanity_lr", type=float, default=1e-3)
    parser.add_argument("--bootstrap_samples", type=int, default=2000)
    parser.add_argument("--confidence_level", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.no_states and args.no_extras:
        parser.error("--no_states and --no_extras cannot be combined.")

    if args.cache_dir is None or args.output_dir is None:
        if not args.model_name:
            parser.error("Give --model_name (e.g. gemma3-1b or qwen3-06b), or both --cache_dir and --output_dir.")
        model_dir = os.path.join(args.base_dir, args.model_name)
        if args.cache_dir is None:
            args.cache_dir = os.path.join(model_dir, "feature_cache")
        if args.output_dir is None:
            args.output_dir = os.path.join(model_dir, "lime_regressor_v2")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    print(f"Model: {args.model_name or '(custom paths)'}")
    print(f"Cache : {args.cache_dir}")
    print(f"Output: {args.output_dir}")
    print("Loading cache...")
    train = Split(args.cache_dir, "train")
    test = Split(args.cache_dir, "test")
    if train.extra_names != test.extra_names:
        raise RuntimeError("Train and test caches were built with different feature sets.")
    if train.word_states.shape[1:] != test.word_states.shape[1:]:
        raise RuntimeError(
            f"Train/test hidden-state shapes differ: {tuple(train.word_states.shape[1:])} vs "
            f"{tuple(test.word_states.shape[1:])}. Were they extracted with different models?"
        )
    print(f"Hidden states: {train.word_states.shape[1]} cached layers x {train.word_states.shape[2]} dims "
          f"| selected layers {train.selected_layers}")
    if args.no_extras:
        train.extras = train.extras[:, :0]
        test.extras = test.extras[:, :0]
        train.extra_names = test.extra_names = []

    # Same seeded 90/10 split call as before (identical when no record was skipped).
    val_size = max(1, round(train.num_examples * 0.10))
    parts = random_split(range(train.num_examples), [train.num_examples - val_size, val_size],
                         generator=torch.Generator().manual_seed(args.seed))
    train_ids = train.valid_subset(parts[0].indices)
    val_ids = train.valid_subset(parts[1].indices)
    test_ids = test.valid_subset(list(range(test.num_examples)))
    dropped = (len(parts[0]) - len(train_ids)) + (len(parts[1]) - len(val_ids)) + (test.num_examples - len(test_ids))
    print(f"Examples | train {len(train_ids):,} | internal val {len(val_ids):,} | test {len(test_ids):,} "
          f"| dropped (all-zero targets) {dropped}")

    train_words = train.word_index(torch.as_tensor(train_ids))
    feat = train.extras[train_words]
    extra_mean = feat.mean(0) if feat.numel() else torch.zeros(0)
    extra_std = feat.std(0).clamp(min=1e-6) if feat.numel() else torch.ones(0)
    target_scale = float(torch.sqrt(train.targets[train_words].square().mean()))
    print(f"Train words {len(train_words):,} | features {len(train.extra_names)} | target RMS {target_scale:.4e}")

    if args.sanity_overfit:
        sanity_overfit(args, train, train_ids, extra_mean, extra_std, device)
        return

    os.makedirs(args.output_dir, exist_ok=True)
    tb_dir = args.tensorboard_dir or os.path.join(args.output_dir, "tensorboard")
    try:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(os.path.join(tb_dir, datetime.now().strftime("%Y%m%d-%H%M%S")))
    except Exception:
        writer = None

    baselines = {}
    if not args.skip_baselines and not args.no_extras:
        baselines = run_baselines(
            train, train_ids, {"val": (train, val_ids), "test": (test, test_ids)},
            train.extra_names, extra_mean, extra_std, target_scale,
        )

    model = build_model(args, train, device, args.dropout)
    print(f"\nHead parameters: {sum(p.numel() for p in model.parameters()):,} "
          f"| states {'off' if args.no_states else 'on'} | extras {'off' if args.no_extras else 'on'} | loss {args.loss}")
    optimizer = AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=args.lr_patience, min_lr=args.min_lr)
    select = args.select_metric
    if select == "auto":
        select = "nmse" if args.loss == "mse" else "spearman"

    best_path = os.path.join(args.output_dir, "best_model.pt")
    best, no_improvement, history, start = float("inf"), 0, [], time.time()
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = train_epoch(model, optimizer, train, train_ids, extra_mean, extra_std, device, args)
        train_m = evaluate(model, train, train_ids, extra_mean, extra_std, device, args.batch_size, target_scale, rank_metrics=False)
        val_m = evaluate(model, train, val_ids, extra_mean, extra_std, device, args.batch_size, target_scale)
        monitor = val_m["nmse"] if select == "nmse" else -val_m["spearman"]
        scheduler.step(monitor)
        lr = optimizer.param_groups[0]["lr"]
        print(f"Epoch {epoch:3d}/{args.epochs} | {time.time() - t0:5.1f}s | lr {lr:.1e} | loss {train_loss:.4f}\n"
              f"   train NMSE {train_m['nmse']:.4f} | val {fmt(val_m)}")
        history.append({"epoch": epoch, "train_loss": train_loss, "train_nmse": train_m["nmse"], "lr": lr,
                        **{f"val_{k}": v for k, v in val_m.items() if k != "per_example"}})
        if writer:
            writer.add_scalar("Train/NMSE", train_m["nmse"], epoch)
            for k in ("nmse", "nmse_orig", "spearman", "pearson", "topk"):
                writer.add_scalar(f"Validation/{k}", val_m[k], epoch)
        if monitor < best - 1e-5:
            best, no_improvement = float(monitor), 0
            torch.save({
                "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "epoch": epoch, "select_metric": select, "best_monitor": float(best),
                "extra_names": train.extra_names, "extra_mean": extra_mean, "extra_std": extra_std,
                "target_scale": target_scale, "selected_layers": train.selected_layers,
                "hidden_dim": args.hidden_dim, "dropout": args.dropout,
                "use_states": not args.no_states, "no_extras": args.no_extras,
                "loss": args.loss, "target_normalization": "per_example_rms",
                "model_name": args.model_name,
                "lm_hidden_size": int(train.word_states.shape[-1]),
            }, best_path)
            print(f"   saved best ({select}) -> {best_path}")
        else:
            no_improvement += 1
        with open(os.path.join(args.output_dir, "history.json"), "w") as f:
            json.dump(history, f, indent=2)
        if no_improvement >= args.patience:
            print(f"Early stopping at epoch {epoch}.")
            break

    checkpoint = torch.load(best_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_m = evaluate(model, test, test_ids, extra_mean, extra_std, device, args.batch_size, target_scale)
    ci = bootstrap_ci(test_m, args.bootstrap_samples, args.confidence_level, args.seed + 1, target_scale)
    print(f"\nFINAL TEST (best epoch {checkpoint['epoch']}, selected by val {select})")
    for key in ("nmse", "nmse_orig", "spearman", "pearson", "topk"):
        print(f"  {key:<10}: {test_m[key]:.5f}  [{args.confidence_level:.0%} CI {ci[key][0]:.5f}, {ci[key][1]:.5f}]")
    print("  NMSE: per-example-normalized targets, zero predictor = 1.  NMSE(orig): old definition "
          "(pred * train RMS vs raw LIME), directly comparable with the previous 1.0107.")

    report = {
        "args": vars(args), "best_epoch": checkpoint["epoch"], "training_minutes": (time.time() - start) / 60,
        "test_examples": test_m["examples"], "test_words": test_m["words"], "target_scale": target_scale,
        "metrics": {k: {"estimate": test_m[k], "confidence_interval": ci[k]}
                    for k in ("nmse", "nmse_orig", "spearman", "pearson", "topk")},
        "baselines": baselines,
    }
    with open(os.path.join(args.output_dir, "test_metrics.json"), "w") as f:
        json.dump(report, f, indent=2)
    if writer:
        writer.close()
    print(f"Report: {os.path.join(args.output_dir, 'test_metrics.json')}")


if __name__ == "__main__":
    main()