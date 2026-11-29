"""Train one world-model ensemble member (Exp 4, Phase B).

    python -m world_model.train --model d --member 0            # Model D, member 0 (seed 0)
    python -m world_model.train --model s --member 2 --frac 0.3 # Model S on 30% of the episodes

Early stopping on the model-validation episodes (data/wm_val_*, maps from seeds.WM_VAL, never
trained on). The best epoch is saved to checkpoints/world_model/{model}_m{member}{tag}.pt with
its hyperparameters, the env config, the data files and the training log. Members differ by
seed: weight init, data shuffle and (with --frac < 1) the episode subsample.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .dataset import TransitionData
from .models import build, n_params, save_checkpoint

DEFAULT_TRAIN = ["data/wm_train_default_8x8.npz"]
DEFAULT_VAL = ["data/wm_val_default_8x8.npz"]
DEFAULT_LR = {"d": 1e-3, "s": 5e-4}


def pick_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


@torch.no_grad()
def evaluate_loss(model, data: TransitionData, batch_size: int = 1024, seed: int = 12345) -> dict:
    """Mean loss parts over a dataset. Model S samples latents, so the RNG is fixed for comparability."""
    model.eval()
    devices = [data.device] if data.device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        tot, parts_sum, n = 0.0, {}, 0
        for b in data.batches(batch_size, shuffle=False):
            loss, parts = model.loss(b, data.cfg)
            k = len(b)
            tot += float(loss) * k
            for key, v in parts.items():
                parts_sum[key] = parts_sum.get(key, 0.0) + v * k
            n += k
    model.train()
    return {"loss": tot / n, **{k: v / n for k, v in parts_sum.items()}}


def _ramp(step: int, warmup_steps: int) -> float:
    return 1.0 if warmup_steps <= 0 else min(1.0, step / warmup_steps)


def train(kind: str, member: int = 0, train_files=None, val_files=None, frac: float = 1.0,
          epochs: int = 60, batch_size: int = 256, lr: float | None = None, patience: int = 6,
          max_minutes: float = 20.0, device: str = "auto", out: str | None = None, tag: str = "",
          hparams: dict | None = None, verbose: bool = True, train_data: TransitionData | None = None,
          val_data: TransitionData | None = None, resume: bool = False,
          kl_warmup: float | None = None) -> dict:
    """Train with early stopping. Crash-safe: after every epoch the log (.json) and the full
    training state (<out>_last.pt: weights, optimizer, shuffle RNG, log) are written, and the best
    epoch so far is in <out>. resume=True continues from <out>_last.pt, or, if only a best
    checkpoint exists (older runs), from its weights with a fresh optimizer.

    kl_warmup (Model S): fraction of the epoch budget over which the KL weights ramp linearly from
    0 to their targets (default 0.2 for S). Validation loss always uses the target weights, so
    epochs stay comparable; early stopping only counts epochs after the warm-up."""
    dev = pick_device(device)
    seed = 1000 * member + (0 if kind == "d" else 500)
    torch.manual_seed(seed)
    np.random.seed(seed)
    train_files = [str(f) for f in (train_files or DEFAULT_TRAIN)]
    val_files = [str(f) for f in (val_files or DEFAULT_VAL)]
    tr = train_data or TransitionData.load(train_files, dev, frac=frac, seed=seed)
    va = val_data or TransitionData.load(val_files, dev)
    model = build(kind, **(hparams or {})).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr or DEFAULT_LR[kind], weight_decay=1e-4)
    gen = torch.Generator().manual_seed(seed)
    out = out or f"checkpoints/world_model/{kind}_m{member}{tag}.pt"
    last_path = Path(out).with_name(Path(out).stem + "_last.pt")
    json_path = Path(out).with_suffix(".json")
    if kl_warmup is None:
        kl_warmup = 0.2 if kind == "s" else 0.0
    steps_per_epoch = -(-len(tr) // batch_size)
    warmup_steps = int(round(kl_warmup * epochs * steps_per_epoch)) if kind == "s" else 0
    warmup_epochs = -(-warmup_steps // steps_per_epoch) if warmup_steps else 0
    log, best, best_ep, start_ep, prior_minutes, step = [], float("inf"), -1, 0, 0.0, 0
    resumed_from = None
    if resume and last_path.exists():
        st = torch.load(last_path, map_location=dev, weights_only=False)
        model.load_state_dict(st["state_dict"])
        opt.load_state_dict(st["optim"])
        gen.set_state(st["gen_state"])
        log, best, best_ep = st["log"], st["best_val"], st["best_epoch"]
        start_ep, prior_minutes, step = st["epoch"] + 1, st["minutes"], st["step"]
        resumed_from = str(last_path)
    elif resume and Path(out).exists():
        ck = torch.load(out, map_location=dev, weights_only=False)
        model.load_state_dict(ck["state_dict"])
        log = ck["info"].get("log", [])
        best, best_ep = ck["info"]["best_val"], ck["info"]["best_epoch"]
        start_ep = best_ep + 1            # epochs after the best one were not saved
        log = [r for r in log if r["epoch"] <= best_ep]
        prior_minutes = sum(r["epoch_s"] for r in log) / 60
        step = start_ep * steps_per_epoch
        resumed_from = f"{out} (best-only checkpoint, fresh optimizer)"
    info = {"member": member, "seed": seed, "train_files": train_files, "val_files": val_files, "frac": frac,
            "n_train": len(tr), "n_val": len(va), "params": n_params(model), "batch_size": batch_size,
            "lr": lr or DEFAULT_LR[kind], "device": str(dev), "kl_warmup": kl_warmup,
            "kl_warmup_steps": warmup_steps, "resumed_from": resumed_from}
    if verbose and resumed_from:
        print(f"[{kind} m{member}] resuming at epoch {start_ep} from {resumed_from}", flush=True)
    t0 = time.perf_counter()

    def write_json(done: bool):
        minutes = prior_minutes + (time.perf_counter() - t0) / 60
        summary = {"out": out, "best_epoch": best_ep, "best_val": best, "minutes": minutes,
                   "epochs_run": len(log), "finished": done, **info}
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps({**summary, "log": log}, indent=1))
        return summary

    for ep in range(start_ep, epochs):
        model.train()
        te = time.perf_counter()
        run, nb = 0.0, 0
        for b in tr.batches(batch_size, shuffle=True, generator=gen):
            if kind == "s":
                r = _ramp(step, warmup_steps)
                loss, _ = model.loss(b, tr.cfg, w_dyn=0.5 * r, w_rep=0.1 * r)
            else:
                loss, _ = model.loss(b, tr.cfg)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 100.0)
            opt.step()
            run += float(loss.detach())
            nb += 1
            step += 1
        val = evaluate_loss(model, va)
        rec = {"epoch": ep, "train_loss": run / nb, **{f"val_{k}": v for k, v in val.items()},
               "epoch_s": time.perf_counter() - te, "kl_scale": _ramp(step, warmup_steps) if kind == "s" else None}
        log.append(rec)
        in_warmup = ep < warmup_epochs
        improved = val["loss"] < best - 1e-4
        if improved:
            best, best_ep = val["loss"], ep
            save_checkpoint(out, model, tr.cfg, {**info, "best_epoch": ep, "best_val": best, "log": log})
        minutes = prior_minutes + (time.perf_counter() - t0) / 60
        torch.save({"state_dict": model.state_dict(), "optim": opt.state_dict(), "gen_state": gen.get_state(),
                    "log": log, "best_val": best, "best_epoch": best_ep, "epoch": ep, "minutes": minutes,
                    "step": step}, last_path)
        write_json(False)
        if verbose:
            print(f"[{kind} m{member}] ep {ep:2d} train {run / nb:8.3f} val {val['loss']:8.3f}"
                  f"{' *' if improved else ''}{' (kl warm-up)' if in_warmup else ''} ({rec['epoch_s']:.1f}s)",
                  flush=True)
        ref = max(best_ep, warmup_epochs - 1)      # patience starts counting after the warm-up
        if ep - ref >= patience or minutes > max_minutes:
            break
    ck = torch.load(out, map_location="cpu", weights_only=False)
    minutes = prior_minutes + (time.perf_counter() - t0) / 60
    ck["info"].update({"log": log, "train_minutes": minutes, "epochs_run": len(log)})
    torch.save(ck, out)
    return write_json(True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["d", "s"])
    ap.add_argument("--member", type=int, default=0)
    ap.add_argument("--data", nargs="+", default=None, help="training .npz files (same grid size)")
    ap.add_argument("--val", nargs="+", default=None, help="model-validation .npz files")
    ap.add_argument("--frac", type=float, default=1.0, help="fraction of training episodes (data-size ablation)")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--max-minutes", type=float, default=20.0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--tag", default="", help="checkpoint name suffix, e.g. _f30")
    ap.add_argument("--out", default=None)
    ap.add_argument("--resume", action="store_true", help="continue from <out>_last.pt (or the best checkpoint)")
    ap.add_argument("--kl-warmup", type=float, default=None, help="Model S: KL ramp as a fraction of the epoch budget")
    args = ap.parse_args()
    s = train(args.model, args.member, args.data, args.val, args.frac, args.epochs, args.batch, args.lr,
              args.patience, args.max_minutes, args.device, args.out, args.tag, resume=args.resume,
              kl_warmup=args.kl_warmup)
    print(f"best epoch {s['best_epoch']} val {s['best_val']:.4f}, {s['minutes']:.1f} min, "
          f"{s['n_train']} transitions, {s['params']} params -> {s['out']}")


if __name__ == "__main__":
    main()
