"""Collect world-model transitions headless (Exp 4, Phase A).

    python -m experiments.collect_data --split wm_train --transitions 60000 --workers 6
    python -m experiments.collect_data --split wm_val --transitions 8000 --workers 6
    python -m experiments.collect_data --split wm_train --config infection_2p --transitions 10000   # ablation data
    python -m experiments.collect_data --split wm_train --grid-size 10 --transitions 10000          # ablation data

Round 2 (--mix "mpc_learned=1"): planner v3 on the learned Model D (states that planner visits).

Policy mix (round 1, shares of transitions): random, A* with per-episode epsilon noise
(epsilon ~ U[0.1, 0.3], each survivor's action replaced by a uniform one with probability
epsilon), and the final planner (v3 rules: reactive shot + dynamic hint) at a cheap setting
(N=32, H=4) on the true simulator. Seeds come from experiments.seeds (WM_TRAIN / WM_VAL); the
episodes cycle over the split's seeds, so every map is played by several policies.

Crash-safe: finished chunks (20 episodes each) are written to <out>.parts/ as they finish, so a
stop loses at most the chunk in progress; rerun the same command with --resume to play only the
missing chunks. Mixes that load torch (mpc_learned) are limited to one worker.

Output: one compressed .npz in the frozen dataset format (docs/interfaces.md §6) plus these
added fields: episode_id, epsilon, surv_pos, next_surv_pos (raw positions; the grid drops a
survivor once it dies or evacuates) and file-level metadata (config_name, grid_size, the
EnvConfig as JSON). terminated and truncated are kept separate.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from env import DEFAULT_CONFIG, NO_COORD_CONFIG, SHIFTED_CONFIGS, OutbreakEnv
from env.config import N_ACTIONS
from env.state_encoding import grid_tensor, scalar_vector, zombie_array
from experiments.seeds import WM_TRAIN, WM_VAL

CONFIGS = {"default": DEFAULT_CONFIG, "no_coord": NO_COORD_CONFIG, **SHIFTED_CONFIGS}
SPLIT_SEEDS = {"wm_train": WM_TRAIN, "wm_val": WM_VAL}
#: share of transitions per policy and a rough episode length used to schedule work
POLICY_MIX = {"random": 0.2, "astar": 0.45, "mpc": 0.35}
EP_LEN_GUESS = {"random": 27, "astar": 23, "mpc": 37, "mpc_learned": 33}
CHEAP_PLANNER = dict(n_samples=32, horizon=4, reactive_shoot=True, dynamic_hint=True)
#: round 2: planner v3 on the learned model (Model D ensemble, member 0 rolls out); lam = 0, so the
#: disagreement pass is skipped (it cannot change a decision)
#: pinned to the round-1 checkpoints (copied to d_round1/), so retraining cannot change a resumed run
LEARNED_PLANNER = dict(model="d", compute_disagreement=False,
                       checkpoint="checkpoints/world_model/d_round1/d_m{member}.pt")


class EpsilonAgent:
    """Wraps an agent: each survivor's action is replaced by a uniform one with prob. epsilon."""

    def __init__(self, agent, epsilon: float, seed: int):
        self.agent, self.epsilon = agent, float(epsilon)
        self.rng = np.random.default_rng(seed)

    def reset(self, seed=None):
        self.agent.reset(seed)

    def act(self, obs, env):
        a = list(self.agent.act(obs, env))
        for i in (0, 1):
            if self.rng.random() < self.epsilon:
                a[i] = int(self.rng.integers(N_ACTIONS))
        return a[0], a[1]


def make_policy(policy: str, episode_id: int, epsilon: float):
    from agents import AStarAgent, MPCAgent, RandomAgent
    if policy == "random":
        return RandomAgent(seed=episode_id)
    if policy == "astar":
        return EpsilonAgent(AStarAgent(seed=episode_id), epsilon, seed=(episode_id, 7))
    if policy == "mpc":
        return MPCAgent(seed=episode_id, **CHEAP_PLANNER)
    if policy == "mpc_learned":
        from agents import MPCLearnedAgent
        return MPCLearnedAgent(seed=episode_id, **LEARNED_PLANNER)
    raise ValueError(policy)


def run_episodes(job) -> dict:
    """Worker: play a list of (episode_id, seed, policy, epsilon) and return stacked arrays."""
    cfg_name, grid_size, episodes = job
    cfg = CONFIGS[cfg_name]
    if grid_size:
        cfg = cfg.with_(grid_size=int(grid_size))
    env = OutbreakEnv(cfg)
    cols = {k: [] for k in ("grid", "next_grid", "scalars", "next_scalars", "zombies", "next_zombies",
                            "action", "zombie_moves", "reward", "terminated", "truncated", "episode_seed",
                            "t", "policy", "episode_id", "epsilon", "surv_pos", "next_surv_pos")}
    for ep_id, seed, policy, eps in episodes:
        agent = make_policy(policy, ep_id, eps)
        obs, _ = env.reset(seed=seed)
        agent.reset(seed)
        done = False
        while not done:
            s = env.state
            g, sc, z, pos, t = grid_tensor(s), scalar_vector(s, cfg), zombie_array(s), s.surv_pos.copy(), s.t
            a = agent.act(obs, env)
            obs, r, term, trunc, info = env.step(a)
            s2 = env.state
            cols["grid"].append(g)
            cols["next_grid"].append(grid_tensor(s2))
            cols["scalars"].append(sc)
            cols["next_scalars"].append(scalar_vector(s2, cfg))
            cols["zombies"].append(z)
            cols["next_zombies"].append(zombie_array(s2))
            cols["action"].append(a)
            cols["zombie_moves"].append(info["events"]["zombie_moves"])
            cols["reward"].append(r)
            cols["terminated"].append(term)
            cols["truncated"].append(trunc)
            cols["episode_seed"].append(seed)
            cols["t"].append(t)
            cols["policy"].append(policy)
            cols["episode_id"].append(ep_id)
            cols["epsilon"].append(eps)
            cols["surv_pos"].append(pos)
            cols["next_surv_pos"].append(s2.surv_pos.copy())
            done = term or trunc
    return {k: np.asarray(v) for k, v in cols.items()}


DTYPES = {"grid": np.uint8, "next_grid": np.uint8, "scalars": np.float32, "next_scalars": np.float32,
          "zombies": np.int8, "next_zombies": np.int8, "action": np.int8, "zombie_moves": np.int8,
          "reward": np.float32, "terminated": bool, "truncated": bool, "episode_seed": np.int32,
          "t": np.int32, "policy": "U11", "episode_id": np.int32, "epsilon": np.float32,
          "surv_pos": np.int8, "next_surv_pos": np.int8}


def schedule(seeds, n_transitions: int, mix: dict, first_id: int, rng) -> list[tuple]:
    """Episode list (episode_id, seed, policy, epsilon) aiming at n_transitions in the given mix."""
    out, ep = [], first_id
    for k, (policy, share) in enumerate(mix.items()):
        n_ep = max(1, int(np.ceil(share * n_transitions / EP_LEN_GUESS[policy])))
        for j in range(n_ep):
            seed = seeds[(j * len(mix) + k) % len(seeds)]     # cycle seeds, interleaving policies
            eps = float(rng.uniform(0.1, 0.3)) if policy == "astar" else 0.0
            out.append((ep, int(seed), policy, eps))
            ep += 1
    return out


#: policies that load torch / a world model on the GPU: about 1.4 GB of RAM per process, so any
#: mix containing one runs with a single worker (2 workers ran the machine low on memory, 2026-11-29)
TORCH_POLICIES = {"mpc_learned"}
CHUNK_EPISODES = 20


def check_workers(mix: dict, workers: int) -> int:
    if workers > 1 and TORCH_POLICIES & set(mix):
        raise ValueError(f"policies {sorted(TORCH_POLICIES & set(mix))} load torch: use --workers 1 "
                         "(each process needs ~1.4 GB of RAM)")
    return max(1, int(workers))


def make_chunks(episodes: list, chunk_episodes: int) -> list[list]:
    """Deterministic chunks of the schedule (interleaved, so every chunk mixes the policies)."""
    n = max(1, -(-len(episodes) // max(1, chunk_episodes)))
    return [episodes[k::n] for k in range(n)]


def _save_atomic(path: Path, arrays: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, path)                      # a chunk file is either complete or absent


def _merge(parts: list[dict]) -> dict:
    data = {k: np.concatenate([p[k] for p in parts]).astype(DTYPES[k]) for k in DTYPES}
    order = np.lexsort((data["t"], data["episode_id"]))     # episode-major, time-ordered
    return {k: v[order] for k, v in data.items()}


def collect(split: str, n_transitions: int, cfg_name: str = "default", grid_size: int | None = None,
            workers: int = 1, mix: dict | None = None, seed: int = 0, chunk_dir: str | Path | None = None,
            resume: bool = False, chunk_episodes: int = CHUNK_EPISODES, _crash_in_chunk: int | None = None) -> dict:
    """Play the schedule and return the stacked dataset.

    With chunk_dir, every finished chunk (chunk_episodes episodes) is written there atomically, so
    a stop loses at most the chunk in progress (one per worker). resume=True reuses the chunk files
    already there (the run settings must match the manifest) and plays only the missing chunks.
    _crash_in_chunk (tests only) raises inside that chunk to simulate a stop."""
    mix = mix or POLICY_MIX
    workers = check_workers(mix, workers)
    rng = np.random.default_rng(seed)
    episodes = schedule(SPLIT_SEEDS[split], n_transitions, mix, first_id=0, rng=rng)
    chunks = make_chunks(episodes, chunk_episodes)
    done: dict[int, dict] = {}
    if chunk_dir is not None:
        chunk_dir = Path(chunk_dir)
        manifest = {"split": split, "transitions": n_transitions, "config": cfg_name, "grid_size": grid_size,
                    "mix": mix, "seed": seed, "chunk_episodes": chunk_episodes, "n_chunks": len(chunks)}
        mpath = chunk_dir / "manifest.json"
        if chunk_dir.exists() and any(chunk_dir.glob("chunk_*.npz")):
            if not resume:
                raise FileExistsError(f"{chunk_dir} has finished chunks: pass --resume, or delete it to start over")
            old = json.loads(mpath.read_text())
            if old != json.loads(json.dumps(manifest)):
                raise ValueError(f"--resume with different settings than {mpath}: {old} vs {manifest}")
            for f in sorted(chunk_dir.glob("chunk_*.npz")):
                with np.load(f) as d:
                    done[int(f.stem.split("_")[1])] = {k: d[k] for k in DTYPES}
        chunk_dir.mkdir(parents=True, exist_ok=True)
        mpath.write_text(json.dumps(manifest, indent=1))
    todo = [k for k in range(len(chunks)) if k not in done]
    jobs = [(cfg_name, grid_size, chunks[k], k, _crash_in_chunk) for k in todo]

    def finish(k: int, part: dict) -> None:
        done[k] = part
        if chunk_dir is not None:
            _save_atomic(chunk_dir / f"chunk_{k:04d}.npz", part)

    if workers == 1:
        for job in jobs:
            finish(job[3], _run_chunk(job))
    else:
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            futs = {pool.submit(_run_chunk, job): job[3] for job in jobs}
            for fut in as_completed(futs):
                finish(futs[fut], fut.result())
    return _merge([done[k] for k in sorted(done)])


def _run_chunk(job) -> dict:
    cfg_name, grid_size, episodes, k, crash = job
    if crash is not None and k == crash:
        run_episodes((cfg_name, grid_size, episodes[:1]))       # some work happens, then the "stop"
        raise RuntimeError(f"simulated stop in chunk {k}")
    return run_episodes((cfg_name, grid_size, episodes))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="wm_train", choices=sorted(SPLIT_SEEDS))
    ap.add_argument("--transitions", type=int, default=60000, help="approximate target")
    ap.add_argument("--config", default="default", choices=sorted(CONFIGS),
                    help="non-default configs are for the ablation only")
    ap.add_argument("--grid-size", type=int, default=None, help="e.g. 10 (ablation only)")
    ap.add_argument("--mix", default=None, help='e.g. "random=0.2,astar=0.45,mpc=0.35"')
    ap.add_argument("--workers", type=int, default=1,
                    help="processes (forced to 1 when the mix loads torch, e.g. mpc_learned)")
    ap.add_argument("--resume", action="store_true", help="reuse the finished chunks in <out>.parts/")
    ap.add_argument("--chunk-episodes", type=int, default=CHUNK_EPISODES)
    ap.add_argument("--seed", type=int, default=0, help="schedule RNG (epsilon draws)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    mix = None
    if args.mix:
        mix = {k: float(v) for k, v in (item.split("=") for item in args.mix.split(","))}
    t0 = time.perf_counter()
    cfg = CONFIGS[args.config]
    if args.grid_size:
        cfg = cfg.with_(grid_size=args.grid_size)
    size = cfg.grid_size
    out = Path(args.out or f"data/{args.split}_{args.config}_{size}x{size}.npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        check_workers(mix or POLICY_MIX, args.workers)
    except ValueError as e:
        ap.error(str(e))
    parts_dir = out.with_name(out.stem + ".parts")
    data = collect(args.split, args.transitions, args.config, args.grid_size, args.workers, mix, args.seed,
                   chunk_dir=parts_dir, resume=args.resume, chunk_episodes=args.chunk_episodes)
    _save_atomic(out, {**data, "config_name": np.array(args.config), "grid_size": np.array(size),
                       "config_json": np.array(json.dumps(asdict(cfg)))})
    shutil.rmtree(parts_dir)                   # merged file written; the chunks are no longer needed
    n = len(data["reward"])
    print(f"{n} transitions, {len(np.unique(data['episode_id']))} episodes in {time.perf_counter() - t0:.0f}s -> {out}")
    for p in np.unique(data["policy"]):
        m = data["policy"] == p
        print(f"  {p:<7} {m.sum():6d} transitions ({m.mean():.0%}), "
              f"terminated {data['terminated'][m].sum()}, truncated {data['truncated'][m].sum()}")


if __name__ == "__main__":
    main()
