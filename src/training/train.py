"""Training loop: teacher forcing, AdamW, LR schedule, grad clipping, AMP on CUDA,
atomic checkpoints, exact resume, per-run JSONL logging, throughput benchmark.

Run:
    python -m src.training.train --config configs/scratch.yaml
    python -m src.training.train --config configs/scratch.yaml --standin      # no real data/model needed
    python -m src.training.train --config configs/scratch.yaml --resume       # continue after a disconnect
    python -m src.training.train --config configs/scratch.yaml --benchmark 100
"""
import argparse
import inspect
import json
import math
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import DataLoader

from src.data.batch import collate_fn
from src.data.tokenizer import LatexTokenizer
from src.training import checkpoint as ckpt_lib
from src.training.loss import sequence_loss, token_accuracy_counts
from src.utils import (apply_overrides, count_parameters, ensure_dir, get_device,
                       load_config, set_seed)

DEFAULTS = {
    "seed": 0,
    "device": "auto",
    "vocab_path": "configs/vocab.json",
    "init_from": None,          # weights-only start (e.g. synthetic-pretrained -> human fine-tune)
    "train": {
        "epochs": 10, "batch_size": 16, "grad_accum_steps": 1,
        "lr": 3e-4, "weight_decay": 0.01, "betas": [0.9, 0.98],
        "schedule": "cosine",   # cosine | linear | constant
        "warmup_steps": 500, "min_lr_ratio": 0.05, "grad_clip": 1.0,
        "amp": True,            # only active on CUDA
        "num_workers": 0, "save_every_steps": 500, "log_every": 50,
        "max_steps": None,      # stop early (benchmarks / interruption tests)
        "max_val_batches": None,
    },
}


def merge_defaults(cfg: dict) -> dict:
    out = {**DEFAULTS, **cfg}
    out["train"] = {**DEFAULTS["train"], **cfg.get("train", {})}
    return out


# ----------------------------------------------------------------------- data
class EpochBatchSampler:
    """Seeded shuffling that is a pure function of (seed, epoch), so a resumed run sees
    exactly the batches it would have seen. ``start_batch`` skips batches already consumed."""

    def __init__(self, n: int, batch_size: int, seed: int, shuffle: bool = True):
        self.n, self.batch_size, self.seed, self.shuffle = n, batch_size, seed, shuffle
        self.epoch, self.start_batch = 0, 0

    def set_epoch(self, epoch: int, start_batch: int = 0) -> None:
        self.epoch, self.start_batch = epoch, start_batch

    def __len__(self):
        return math.ceil(self.n / self.batch_size) - self.start_batch

    def num_batches(self) -> int:
        return math.ceil(self.n / self.batch_size)

    def __iter__(self):
        if self.shuffle:
            g = torch.Generator().manual_seed(self.seed * 100_003 + self.epoch)
            idx = torch.randperm(self.n, generator=g).tolist()
        else:
            idx = list(range(self.n))
        batches = [idx[i:i + self.batch_size] for i in range(0, self.n, self.batch_size)]
        yield from batches[self.start_batch:]


def make_loader(dataset, sampler, cfg_t, device) -> DataLoader:
    w = int(cfg_t["num_workers"])
    return DataLoader(dataset, batch_sampler=sampler, collate_fn=collate_fn, num_workers=w,
                      pin_memory=device.type == "cuda", persistent_workers=w > 0)


def build_datasets(cfg: dict, vocab_size: int):
    """-> (train_set, val_set or None). ``data.source: fake`` gives the stand-in data;
    otherwise ``build_dataset`` is used (``data.split`` = train | synthetic)."""
    d = cfg.get("data", {})
    if d.get("source") == "fake":
        from src.training.standin import FakeDataset
        return (FakeDataset(d.get("train_size", 64), vocab_size, seed=cfg["seed"]),
                FakeDataset(d.get("val_size", 16), vocab_size, seed=cfg["seed"] + 1))
    from src.data.dataset import build_dataset
    kw = {k: d[k] for k in ("processed_dir", "mathwriting_root") if d.get(k)}
    kw.update(vocab_path=d.get("vocab_path") or cfg["vocab_path"], seed=d.get("seed", 0),
              max_tokens=d.get("max_tokens"))
    augment = None
    if d.get("augment"):                             # training set only, never validation
        from src.data.augmentations import build_augmentation
        augment = build_augmentation(**(d.get("augment_options") or {}))
    train = build_dataset(d["split"], d["n"], augment=augment, **kw)
    val = build_dataset("valid", d["val_n"], **kw) if d.get("val_n") else None
    return train, val


def build_model(cfg: dict, vocab_size: int) -> torch.nn.Module:
    m = dict(cfg.get("model", {}))
    name = m.pop("name", "hmer")
    if name == "standin":
        from src.training.standin import StandinModel
        cls = StandinModel
    else:
        from src.models.model import HMERModel
        cls = HMERModel
    accepted = inspect.signature(cls.__init__).parameters
    kwargs = {k: v for k, v in m.items() if k in accepted}
    return cls(vocab_size, **kwargs)


# ------------------------------------------------------------------ utilities
def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def _autocast(device, cfg_t):
    """(context manager, GradScaler). bf16 needs no scaler; fp16 does. CUDA only."""
    if device.type != "cuda" or not cfg_t["amp"]:
        return nullcontext(), torch.amp.GradScaler("cuda", enabled=False)
    if torch.cuda.is_bf16_supported():
        return torch.autocast("cuda", dtype=torch.bfloat16), torch.amp.GradScaler("cuda", enabled=False)
    return torch.autocast("cuda", dtype=torch.float16), torch.amp.GradScaler("cuda", enabled=True)


def build_optimizer(model, cfg_t):
    decay, no_decay = [], []
    for p in model.parameters():
        if p.requires_grad:
            (no_decay if p.ndim < 2 else decay).append(p)   # no decay on biases / norms
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": cfg_t["weight_decay"]},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=cfg_t["lr"], betas=tuple(cfg_t["betas"]))


def build_scheduler(optimizer, cfg_t, total_steps: int):
    warm, floor, kind = cfg_t["warmup_steps"], cfg_t["min_lr_ratio"], cfg_t["schedule"]

    def factor(step):
        if warm > 0 and step < warm:
            return (step + 1) / warm
        if kind == "constant":
            return 1.0
        prog = min(1.0, (step - warm) / max(1, total_steps - warm))
        decay = 0.5 * (1 + math.cos(math.pi * prog)) if kind == "cosine" else 1 - prog
        return floor + (1 - floor) * decay

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


@torch.no_grad()
def evaluate(model, loader, device, amp_ctx, max_batches: Optional[int] = None) -> dict:
    """Teacher-forced validation loss (per non-pad token) and next-token accuracy."""
    model.eval()
    tot_loss, tot_tok, correct = 0.0, 0, 0
    for i, b in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        images, widths, tokens = (b.images.to(device), b.image_widths.to(device),
                                  b.tokens.to(device))
        with amp_ctx:
            logits = model(images, widths, tokens)
        tot_loss += sequence_loss(logits, tokens, reduction="sum").item()
        c, n = token_accuracy_counts(logits, tokens)
        correct, tot_tok = correct + c, tot_tok + n
    model.train()
    return {"val_loss": tot_loss / max(1, tot_tok), "val_token_acc": correct / max(1, tot_tok)}


class RunLog:
    """Append-only JSONL log (steps, losses, lr, throughput, cumulative wall-clock)."""

    def __init__(self, path):
        self.path = Path(path)

    def write(self, **rec):
        with open(self.path, "a") as f:
            f.write(json.dumps(rec) + "\n")


# ---------------------------------------------------------------------- train
def train(cfg: dict, model, train_set, val_set=None, vocab: Optional[dict] = None,
          resume: bool = False, device: Optional[torch.device] = None, verbose: bool = True) -> dict:
    cfg = merge_defaults(cfg)
    t = cfg["train"]
    seed = cfg["seed"]
    device = device or get_device(cfg["device"])
    set_seed(seed)
    out_dir = ensure_dir(cfg.get("out_dir", f"checkpoints/{cfg.get('run_name', 'run')}"))
    log = RunLog(out_dir / "train_log.jsonl")
    model.to(device).train()

    sampler = EpochBatchSampler(len(train_set), t["batch_size"], seed)
    accum = int(t["grad_accum_steps"])
    n_batches = sampler.num_batches()
    steps_per_epoch = math.ceil(n_batches / accum)
    total_steps = t["epochs"] * steps_per_epoch

    optimizer = build_optimizer(model, t)
    scheduler = build_scheduler(optimizer, t, total_steps)
    amp_ctx, scaler = _autocast(device, t)

    epoch, batches_done, global_step, elapsed0, best_val = 0, 0, 0, 0.0, float("inf")
    last = ckpt_lib.last_checkpoint_path(out_dir)
    if resume and last.exists():
        c = ckpt_lib.load_checkpoint(last, model=model, optimizer=optimizer, scheduler=scheduler,
                                     scaler=scaler, map_location=device)
        ckpt_lib.check_vocab_compatible(c, vocab)
        epoch, batches_done, global_step = c["epoch"], c["batches_done"], c["global_step"]
        elapsed0, best_val = c["elapsed_seconds"], c["best_val_loss"]
        log.write(type="resume", epoch=epoch, batches_done=batches_done, step=global_step)
        if verbose:
            print(f"Resumed from {last}: epoch {epoch}, step {global_step}")
    elif cfg["init_from"]:
        c = ckpt_lib.load_weights_only(cfg["init_from"], model, map_location=device)
        ckpt_lib.check_vocab_compatible(c, vocab)
        if verbose:
            print(f"Initialised weights from {cfg['init_from']} (fresh optimizer/scheduler)")
    model.to(device)

    val_loader = None
    if val_set is not None:
        val_loader = DataLoader(val_set, batch_size=t["batch_size"], shuffle=False,
                                collate_fn=collate_fn, num_workers=int(t["num_workers"]))

    t_start = time.time()
    elapsed = lambda: elapsed0 + (time.time() - t_start)          # noqa: E731
    save_cfg = lambda **kw: ckpt_lib.save_checkpoint(                   # noqa: E731
        last, model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler,
        config=cfg, vocab=vocab, seed=seed, elapsed_seconds=elapsed(), best_val_loss=best_val, **kw)

    if verbose:
        print(f"device={device} params={count_parameters(model):,} train={len(train_set)} "
              f"steps/epoch={steps_per_epoch} total_steps={total_steps}")
    max_steps = t["max_steps"]
    win_loss, win_n, win_samples, win_t0 = 0.0, 0, 0, time.time()
    stopped_early = False

    while epoch < t["epochs"] and not stopped_early:
        if max_steps is not None and global_step >= max_steps:
            stopped_early = True
            break
        sampler.set_epoch(epoch, batches_done)
        loader = make_loader(train_set, sampler, t, device)
        ep_loss, ep_n = 0.0, 0
        for local_i, b in enumerate(loader):
            micro = batches_done                              # index of this micro-batch in the epoch
            group_start = (micro // accum) * accum
            group_size = min(accum, n_batches - group_start)
            images, widths, tokens = (b.images.to(device), b.image_widths.to(device),
                                      b.tokens.to(device))
            with amp_ctx:
                logits = model(images, widths, tokens)
            loss = sequence_loss(logits, tokens)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at step {global_step}: {loss.item()}")
            scaler.scale(loss / group_size).backward()
            batches_done += 1
            ep_loss, ep_n = ep_loss + loss.item(), ep_n + 1
            win_loss, win_n, win_samples = win_loss + loss.item(), win_n + 1, win_samples + images.size(0)

            if batches_done % accum == 0 or batches_done == n_batches:   # optimizer step
                scaler.unscale_(optimizer)
                gnorm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), t["grad_clip"] if t["grad_clip"] else float("inf")).item()
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1

                if global_step % t["log_every"] == 0:
                    _sync(device)
                    dt = time.time() - win_t0
                    rec = dict(type="step", step=global_step, epoch=epoch,
                               loss=win_loss / win_n, lr=scheduler.get_last_lr()[0],
                               grad_norm=gnorm, samples_per_sec=win_samples / dt,
                               elapsed_seconds=elapsed())
                    log.write(**rec)
                    if verbose:
                        print(f"step {global_step} ep {epoch} loss {rec['loss']:.4f} "
                              f"lr {rec['lr']:.2e} gnorm {gnorm:.2f} {rec['samples_per_sec']:.0f} img/s")
                    win_loss, win_n, win_samples, win_t0 = 0.0, 0, 0, time.time()

                if t["save_every_steps"] and global_step % t["save_every_steps"] == 0 \
                        and batches_done < n_batches:
                    save_cfg(epoch=epoch, batches_done=batches_done, global_step=global_step)
                if max_steps is not None and global_step >= max_steps:
                    stopped_early = True
                    break

        if stopped_early:
            if batches_done >= n_batches and batches_done:                 # stopped exactly at an epoch end
                epoch, batches_done = epoch + 1, 0
            save_cfg(epoch=epoch, batches_done=batches_done, global_step=global_step)
            break

        # ---- epoch finished
        rec = dict(type="epoch", epoch=epoch, step=global_step, train_loss=ep_loss / max(1, ep_n))
        if val_loader is not None:
            rec.update(evaluate(model, val_loader, device, amp_ctx, t["max_val_batches"]))
            if rec["val_loss"] < best_val:
                best_val = rec["val_loss"]
                ckpt_lib.save_weights(ckpt_lib.best_model_path(out_dir), model=model, config=cfg,
                                      vocab=vocab, metrics={"epoch": epoch, **rec})
        epoch, batches_done = epoch + 1, 0
        rec["elapsed_seconds"] = elapsed()
        log.write(**rec)
        save_cfg(epoch=epoch, batches_done=0, global_step=global_step)
        if verbose:
            print("epoch done:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()})

    _sync(device)
    return {"global_step": global_step, "epoch": epoch, "best_val_loss": best_val,
            "elapsed_seconds": elapsed(), "out_dir": str(out_dir)}


# ------------------------------------------------------------------ benchmark
def benchmark(cfg: dict, model, dataset, steps: int, full_train_size: Optional[int] = None,
              device: Optional[torch.device] = None) -> dict:
    """Time ``steps`` optimizer steps (after 5 warm-up steps) without touching any checkpoint.
    Reports images/sec, peak CUDA memory and a projected time per epoch."""
    cfg = merge_defaults(cfg)
    t = cfg["train"]
    device = device or get_device(cfg["device"])
    model.to(device).train()
    opt = build_optimizer(model, t)
    amp_ctx, scaler = _autocast(device, t)
    sampler = EpochBatchSampler(len(dataset), t["batch_size"], cfg["seed"])
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    done, imgs, t0, epoch = 0, 0, None, 0
    while done < steps + 5:
        sampler.set_epoch(epoch)
        for b in make_loader(dataset, sampler, t, device):
            images, widths, tokens = (b.images.to(device), b.image_widths.to(device),
                                      b.tokens.to(device))
            with amp_ctx:
                loss = sequence_loss(model(images, widths, tokens), tokens)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            done += 1
            if done == 5:
                _sync(device)
                t0 = time.time()
            elif done > 5:
                imgs += images.size(0)
            if done >= steps + 5:
                break
        epoch += 1
    _sync(device)
    dt = time.time() - t0
    ips = imgs / dt
    n = full_train_size or len(dataset)
    res = {"device": str(device), "steps": steps, "batch_size": t["batch_size"],
           "images_per_sec": ips, "sec_per_step": dt / steps,
           "peak_cuda_mem_gb": torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else None,
           "projected_epoch_minutes": n / ips / 60, "projected_for_n_images": n}
    return res


# ------------------------------------------------------------------------ CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--override", nargs="*", default=[], help="key.sub=value, e.g. train.epochs=2")
    ap.add_argument("--resume", action="store_true", help="continue from <out_dir>/last_checkpoint.pth")
    ap.add_argument("--standin", action="store_true", help="tiny stand-in model + fake data")
    ap.add_argument("--benchmark", type=int, default=0, metavar="STEPS")
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)

    cfg = apply_overrides(load_config(args.config), args.override)
    if args.device:
        cfg["device"] = args.device
    if args.standin:
        cfg.setdefault("model", {})["name"] = "standin"
        cfg.setdefault("data", {})["source"] = "fake"
    cfg = merge_defaults(cfg)

    tok = LatexTokenizer.load(cfg["vocab_path"])
    vocab = {"tokens": tok.id_to_token[4:]}
    model = build_model(cfg, tok.vocab_size)
    train_set, val_set = build_datasets(cfg, tok.vocab_size)

    if args.benchmark:
        print(json.dumps(benchmark(cfg, model, train_set, args.benchmark,
                                   cfg.get("data", {}).get("n")), indent=2))
        return
    print(json.dumps(train(cfg, model, train_set, val_set, vocab, resume=args.resume), indent=2))


if __name__ == "__main__":
    main()
