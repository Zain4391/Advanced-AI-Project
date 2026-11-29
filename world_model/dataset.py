"""Load world-model datasets (docs/interfaces.md §6) into batched torch tensors.

    data = TransitionData.load(["data/wm_train_default_8x8.npz"], device="cuda")
    for b in data.batches(256, shuffle=True, generator=g): ...

Targets follow docs/interfaces.md §7: supply drops are excluded, so the next-state item maps are
"items at t minus the items picked up this step" (next_nodrop), never the observed next maps.
terminated and truncated stay separate; the models learn `terminated` only (truncation is the
step limit, which the planner applies itself).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from env.config import EnvConfig

from .tensors import TState, from_arrays

FIELDS = ("grid", "next_grid", "scalars", "next_scalars", "zombies", "next_zombies", "action",
          "zombie_moves", "reward", "terminated", "truncated", "episode_seed", "t", "policy")
EXTRA_FIELDS = ("episode_id", "epsilon", "surv_pos", "next_surv_pos")


def load_npz(paths) -> tuple[dict, EnvConfig]:
    """Concatenate one or more dataset files of the same grid size. Episode ids are made unique."""
    paths = [paths] if isinstance(paths, (str, Path)) else list(paths)
    parts, cfg, offset = [], None, 0
    for p in paths:
        with np.load(p) as d:
            arr = {k: d[k] for k in FIELDS + EXTRA_FIELDS}
            c = EnvConfig(**json.loads(str(d["config_json"])))
        arr["episode_id"] = arr["episode_id"].astype(np.int64) + offset
        offset = int(arr["episode_id"].max()) + 1
        if cfg is not None and c.grid_size != cfg.grid_size:
            raise ValueError("load files of one grid size at a time")
        cfg = cfg or c
        parts.append(arr)
    return {k: np.concatenate([a[k] for a in parts]) for k in parts[0]}, cfg


@dataclass
class Batch:
    s: TState              # state at t
    s1: TState             # next state with supply drops removed (the target)
    action: torch.Tensor   # [B, 2] long
    zmove: torch.Tensor    # [B, Z] long, realized move 0..4 (first sub-step)
    killed: torch.Tensor   # [B, Z] bool, alive at t and shot this step
    reward: torch.Tensor   # [B] float
    terminated: torch.Tensor  # [B] bool
    truncated: torch.Tensor   # [B] bool

    def __len__(self):
        return len(self.reward)


class TransitionData:
    def __init__(self, arr: dict, cfg: EnvConfig, device="cpu"):
        self.cfg, self.device = cfg, torch.device(device)
        self.arr = arr
        self.n = len(arr["reward"])
        s = from_arrays(arr["grid"], arr["scalars"], arr["zombies"], arr["surv_pos"], cfg, device)
        s1 = from_arrays(arr["next_grid"], arr["next_scalars"], arr["next_zombies"], arr["next_surv_pos"], cfg, device)
        # supply drops excluded: next items = items at t minus pickups by survivors active at t
        h, w = s.HW
        idx = s1.surv_pos[..., 0] * w + s1.surv_pos[..., 1]
        picked = torch.zeros(self.n, h * w, device=self.device)
        picked.scatter_add_(1, idx.clamp(0, h * w - 1), s.active.float())
        picked = picked.view(self.n, h, w) > 0
        s1.medkit = s.medkit & ~picked
        s1.ammo_map = s.ammo_map & ~picked
        self.s, self.s1 = s, s1
        self.action = torch.as_tensor(arr["action"], dtype=torch.long, device=self.device)
        self.zmove = torch.as_tensor(arr["zombie_moves"][:, 0], dtype=torch.long, device=self.device)
        self.killed = s.zombie_alive & ~s1.zombie_alive
        self.reward = torch.as_tensor(arr["reward"], dtype=torch.float32, device=self.device)
        self.terminated = torch.as_tensor(arr["terminated"], dtype=torch.bool, device=self.device)
        self.truncated = torch.as_tensor(arr["truncated"], dtype=torch.bool, device=self.device)
        self.episode_id = arr["episode_id"]

    @classmethod
    def load(cls, paths, device="cpu", frac: float = 1.0, seed: int = 0) -> "TransitionData":
        arr, cfg = load_npz(paths)
        if frac < 1.0:
            arr = subsample_episodes(arr, frac, seed)
        return cls(arr, cfg, device)

    def __len__(self):
        return self.n

    def get(self, idx) -> Batch:
        idx = torch.as_tensor(idx, device=self.device)
        return Batch(self.s.index(idx), self.s1.index(idx), self.action[idx], self.zmove[idx],
                     self.killed[idx], self.reward[idx], self.terminated[idx], self.truncated[idx])

    def batches(self, batch_size: int, shuffle: bool = True, generator: torch.Generator | None = None):
        order = (torch.randperm(self.n, generator=generator) if shuffle else torch.arange(self.n))
        for k in range(0, self.n, batch_size):
            yield self.get(order[k:k + batch_size].to(self.device))


def subsample_episodes(arr: dict, frac: float, seed: int = 0) -> dict:
    """Keep a random `frac` of the episodes (whole episodes, so k-step structure survives)."""
    eps = np.unique(arr["episode_id"])
    rng = np.random.default_rng(seed)
    keep = rng.choice(eps, size=max(1, int(round(frac * len(eps)))), replace=False)
    m = np.isin(arr["episode_id"], keep)
    return {k: v[m] for k, v in arr.items()}
