"""Evaluate an agent headless on a fixed seed split and write a CSV.

    python -m experiments.run_benchmark --agent astar                       # Exp 1, val split
    python -m experiments.run_benchmark --agent astar --split test
    python -m experiments.run_benchmark --agent astar --split shifted --config infection_2p
    python -m experiments.run_benchmark --agent astar --config no_coord     # coordination ablation
    python -m experiments.run_benchmark --agent mpc --exp exp3 --agent-kwargs "n_samples=200,horizon=8" --workers 4

Output: results/{exp}_{agent}_{config}_{split}.csv  (one row per episode) + printed summary.

Crash-safe: maps run in chunks of 20; each finished chunk is written to <out>.parts/ at once, so a
stop loses at most the chunk in progress (one per worker). Rerun the same command with --resume to
play only the missing chunks (the settings must match <out>.parts/manifest.json). The merged CSV is
written when every chunk is done, and the .parts folder is then removed. --stop-file PATH: if that
file exists, the run stops cleanly after the chunk in progress (exit code 3).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

from agents import AGENTS, make_agent
from env import DEFAULT_CONFIG, NO_COORD_CONFIG, SHIFTED_CONFIGS
from experiments.harness import evaluate, summarize, write_csv
from experiments.seeds import SPLITS

CONFIGS = {"default": DEFAULT_CONFIG, "no_coord": NO_COORD_CONFIG, **SHIFTED_CONFIGS,
           # zero-shot bigger maps (Exp 6; added 2026-11-29)
           "grid10": DEFAULT_CONFIG.with_(grid_size=10), "grid12": DEFAULT_CONFIG.with_(grid_size=12),
           # Exp 6 scaled 10x10 (rule fixed 2026-12-03, before any result): zombie density per cell
           # (3 x 100/64 = 4.7 -> 5) and max_steps with the corner-to-corner route (100 x 18/14 = 129 -> 130)
           "grid10_scaled": DEFAULT_CONFIG.with_(grid_size=10, n_zombies=5, max_steps=130)}


def parse_kwargs(text: str | None) -> dict:
    """'n_samples=200,leaf=false,p_hint=0.5' -> {'n_samples': 200, 'leaf': False, 'p_hint': 0.5}."""
    out = {}
    for item in filter(None, (t.strip() for t in (text or "").split(","))):
        key, _, val = item.partition("=")
        low = val.strip().lower()
        if low in ("true", "false"):
            v = low == "true"
        elif low in ("none", "null"):
            v = None
        else:
            try:
                v = int(val)
            except ValueError:
                try:
                    v = float(val)
                except ValueError:
                    v = val.strip()
        out[key.strip()] = v
    return out


#: maps per chunk file: a stop loses at most the chunk in progress (one per worker)
CHUNK_MAPS = 20


class StopRequested(Exception):
    """A --stop-file appeared: finished chunks are saved, rerun with --resume to continue."""


def _eval_chunk(job: tuple) -> list[dict]:
    """One worker: build the agent fresh and evaluate a chunk of map seeds."""
    agent_name, agent_kw, config_name, seeds, extra, k, crash = job
    if crash is not None and k == crash:              # tests only: simulate a stop inside this chunk
        raise RuntimeError(f"simulated stop in chunk {k}")
    agent = make_agent(agent_name, **agent_kw)
    extra = {**extra, **getattr(agent, "csv_extra", {})}
    return evaluate(agent, CONFIGS[config_name], seeds, label=agent_name, **extra)


def _parse(v: str):
    """CSV text back to the value evaluate() produced (int, float or str), so a resumed chunk
    writes the same text as a fresh one."""
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    return v


def _write_chunk(path: Path, rows: list[dict]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    write_csv(rows, tmp)
    os.replace(tmp, path)                     # a chunk file is either complete or absent


def run(agent_name: str, agent_kw: dict, config_name: str, seeds, workers: int = 1,
        chunk_dir: str | Path | None = None, resume: bool = False, chunk_maps: int = CHUNK_MAPS,
        verbose: bool = False, stop_file: str | Path | None = None, _crash_in_chunk: int | None = None,
        **extra) -> list[dict]:
    """Evaluate on `seeds` in chunks of `chunk_maps` maps, spread over `workers` spawn-safe processes.
    Rows are sorted by seed, so the result matches workers=1 (agents reseed from the map seed in
    reset()). With chunk_dir, each finished chunk is written there at once, so a stop loses at most
    the chunk in progress; resume=True reuses the finished chunks (the run settings must match the
    manifest) and plays only the missing ones."""
    seeds = list(seeds)
    workers = max(1, min(int(workers), len(seeds)))
    chunks = [seeds[k:k + chunk_maps] for k in range(0, len(seeds), chunk_maps)]
    done: dict[int, list[dict]] = {}
    if chunk_dir is not None:
        chunk_dir = Path(chunk_dir)
        manifest = json.loads(json.dumps({"agent": agent_name, "agent_kw": agent_kw, "config": config_name,
                                          "seeds": seeds, "chunk_maps": chunk_maps, "extra": extra}))
        mpath = chunk_dir / "manifest.json"
        if chunk_dir.exists() and any(chunk_dir.glob("chunk_*.csv")):
            if not resume:
                raise FileExistsError(f"{chunk_dir} has finished chunks: pass --resume, or delete it to start over")
            old = json.loads(mpath.read_text())
            if old != manifest:
                raise ValueError(f"--resume with different settings than {mpath}")
            for f in sorted(chunk_dir.glob("chunk_*.csv")):
                with f.open(newline="") as fh:
                    done[int(f.stem.split("_")[1])] = [{k: _parse(v) for k, v in r.items()} for r in csv.DictReader(fh)]
        chunk_dir.mkdir(parents=True, exist_ok=True)
        mpath.write_text(json.dumps(manifest, indent=1))
    extra = {**extra, "workers": workers}
    todo = [k for k in range(len(chunks)) if k not in done]
    jobs = [(agent_name, agent_kw, config_name, chunks[k], extra, k, _crash_in_chunk) for k in todo]
    t0 = time.perf_counter()

    def finish(k: int, rows: list[dict]) -> None:
        done[k] = rows
        if chunk_dir is not None:
            _write_chunk(chunk_dir / f"chunk_{k:04d}.csv", rows)
        if verbose:
            print(f"  chunk {k + 1}/{len(chunks)} done ({len(done)}/{len(chunks)} finished, "
                  f"{time.perf_counter() - t0:.0f}s)", flush=True)

    def stop_requested() -> bool:
        return stop_file is not None and Path(stop_file).exists()

    if workers == 1:
        for job in jobs:
            if stop_requested():
                raise StopRequested(f"stop file {stop_file} found: {len(done)}/{len(chunks)} chunks saved")
            finish(job[5], _eval_chunk(job))
    else:
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            futs = {pool.submit(_eval_chunk, job): job[5] for job in jobs}
            for fut in as_completed(futs):
                finish(futs[fut], fut.result())
                if stop_requested():            # running chunks finish and are saved; queued ones are dropped
                    for f in futs:
                        f.cancel()
            if stop_requested() and len(done) < len(chunks):
                raise StopRequested(f"stop file {stop_file} found: {len(done)}/{len(chunks)} chunks saved")
    rows = [r for k in sorted(done) for r in done[k]]
    return sorted(rows, key=lambda r: r["seed"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", default="astar", choices=sorted(AGENTS))
    ap.add_argument("--split", default="val", choices=sorted(SPLITS))
    ap.add_argument("--config", default="default", choices=sorted(CONFIGS))
    ap.add_argument("--episodes", type=int, default=None, help="limit number of seeds")
    ap.add_argument("--exp", default="exp1")
    ap.add_argument("--out", default=None)
    ap.add_argument("--checkpoint", default=None, help="trained agent file (e.g. Q-tables)")
    ap.add_argument("--agent-seed", type=int, default=0)
    ap.add_argument("--agent-kwargs", default="", help='constructor kwargs, e.g. "n_samples=200,horizon=8,iters=1"')
    ap.add_argument("--workers", type=int, default=1, help="processes; map seeds are split across them")
    ap.add_argument("--resume", action="store_true", help="reuse the finished chunks in <out>.parts/")
    ap.add_argument("--chunk-maps", type=int, default=CHUNK_MAPS, help="maps per chunk file")
    ap.add_argument("--stop-file", default=None,
                    help="if this file exists, stop after the chunk in progress (exit code 3; rerun with --resume)")
    args = ap.parse_args()

    seeds = SPLITS[args.split][: args.episodes]
    t0 = time.perf_counter()
    kw = {"seed": args.agent_seed, **parse_kwargs(args.agent_kwargs)}
    if args.checkpoint:
        kw["checkpoint"] = args.checkpoint
    suffix = f"_seed{args.agent_seed}" if args.checkpoint or args.agent_seed else ""
    out = Path(args.out or f"results/{args.exp}_{args.agent}_{args.config}_{args.split}{suffix}.csv")
    parts = out.with_name(out.stem + ".parts")
    try:
        rows = run(args.agent, kw, args.config, seeds, args.workers, chunk_dir=parts, resume=args.resume,
                   chunk_maps=args.chunk_maps, verbose=True, stop_file=args.stop_file,
                   condition=args.config, split=args.split, agent_seed=args.agent_seed,
                   checkpoint=args.checkpoint or "")
    except StopRequested as e:
        print(f"stopped: {e}. Rerun the same command with --resume to continue.", flush=True)
        sys.exit(3)
    _write_chunk(out, rows)                   # the merged CSV, written atomically
    shutil.rmtree(parts)                      # merged; the chunk files are no longer needed

    s = summarize(rows)
    print(f"{args.agent} | config={args.config} split={args.split} | {s['n']} episodes "
          f"in {time.perf_counter() - t0:.1f}s -> {out}")
    for k in ("success", "partial", "lost", "truncated"):
        print(f"  {k:<18} {s[k + '_mean']:7.1%}")
    for k in ("return", "steps", "deaths", "damage", "kills", "pickups", "mean_partner_dist", "ms_per_decision"):
        print(f"  {k:<18} {s[k + '_mean']:7.2f} +/- {s[k + '_std']:.2f}")


if __name__ == "__main__":
    main()
