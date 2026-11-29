"""Batched torch state shared by both world models, the trainer, the evaluator and the planner
backend (Exp 4).

TState holds the decoded game state as arrays (the same arrays the planner rules read):

    walls, exit, infection, medkit, ammo_map   [B, H, W] bool
    surv_pos                                   [B, 2, 2] long (row, col)
    hp, ammo                                   [B, 2]    long
    evac                                       [B, 2]    bool
    gate                                       [B]       bool
    zombie_pos                                 [B, Z, 2] long (slot identity kept by Model D only)
    zombie_alive                               [B, Z]    bool
    t                                          [B]       long

Model input planes mirror env.state_encoding.wm_state_planes / wm_action_planes exactly (tested).
"""
from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np
import torch
import torch.nn.functional as F

from env.config import CH_AMMO, CH_EXIT, CH_INFECTION, CH_MEDKIT, CH_WALL, EnvConfig
from env.state import EnvState
from env.state_encoding import WM_ACTION_PLANES, WM_STATE_PLANES

__all__ = ["TState", "from_arrays", "from_envstates", "state_planes", "action_planes", "static_planes",
           "occ_to_slots", "gather_at", "WM_STATE_PLANES", "WM_ACTION_PLANES", "N_STATIC_PLANES"]

N_STATIC_PLANES = 3     # walls, exit, ones


@dataclass
class TState:
    walls: torch.Tensor
    exit: torch.Tensor
    infection: torch.Tensor
    medkit: torch.Tensor
    ammo_map: torch.Tensor
    surv_pos: torch.Tensor
    hp: torch.Tensor
    ammo: torch.Tensor
    evac: torch.Tensor
    gate: torch.Tensor
    zombie_pos: torch.Tensor
    zombie_alive: torch.Tensor
    t: torch.Tensor

    @property
    def B(self) -> int:
        return self.walls.shape[0]

    @property
    def HW(self) -> tuple[int, int]:
        return tuple(self.walls.shape[1:])

    @property
    def device(self):
        return self.walls.device

    @property
    def active(self) -> torch.Tensor:
        return (self.hp > 0) & ~self.evac

    def _map(self, fn) -> "TState":
        return TState(**{f.name: fn(getattr(self, f.name)) for f in fields(self)})

    def index(self, idx) -> "TState":
        return self._map(lambda x: x[idx])

    def to(self, device) -> "TState":
        return self._map(lambda x: x.to(device))

    def clone(self) -> "TState":
        return self._map(lambda x: x.clone())

    def repeat(self, n: int) -> "TState":
        """Repeat every row n times (row-major: b0, b0, ..., b1, ...)."""
        return self._map(lambda x: x.repeat_interleave(n, dim=0))

    def zombie_occ(self) -> torch.Tensor:
        """[B, H, W] bool: cells holding an alive zombie."""
        b, (h, w) = self.B, self.HW
        idx = (self.zombie_pos[..., 0] * w + self.zombie_pos[..., 1]).clamp(0, h * w - 1)
        # scatter_add, not scatter: a dead slot sharing a cell with an alive one must not clear it
        occ = torch.zeros(b, h * w, device=self.device).scatter_add_(1, idx, self.zombie_alive.float())
        return (occ > 0).view(b, h, w)

    def surv_planes(self) -> torch.Tensor:
        """[B, 2, H, W] float: one-hot cell of each *active* survivor (grid channels 5, 6)."""
        b, (h, w) = self.B, self.HW
        idx = self.surv_pos[..., 0] * w + self.surv_pos[..., 1]
        out = F.one_hot(idx.clamp(0, h * w - 1), h * w).float() * self.active[..., None].float()
        return out.view(b, 2, h, w)


def _t(x, dtype, device):
    if isinstance(x, torch.Tensor):
        return x.to(device=device, dtype=dtype)
    return torch.as_tensor(np.asarray(x), dtype=dtype, device=device)


def from_arrays(grid, scalars, zombies, surv_pos, cfg: EnvConfig, device="cpu") -> TState:
    """Build a TState from dataset arrays: grid [B,8,H,W], scalars [B,8], zombies [B,Z,3], surv_pos [B,2,2]."""
    g = _t(grid, torch.float32, device) > 0.5
    sc = _t(scalars, torch.float32, device)
    z = _t(zombies, torch.long, device)
    return TState(
        walls=g[:, CH_WALL], exit=g[:, CH_EXIT], infection=g[:, CH_INFECTION],
        medkit=g[:, CH_MEDKIT], ammo_map=g[:, CH_AMMO],
        surv_pos=_t(surv_pos, torch.long, device),
        hp=sc[:, [0, 2]].round().long(), ammo=sc[:, [1, 3]].round().long(),
        evac=sc[:, [4, 5]] > 0.5, gate=sc[:, 6] > 0.5,
        zombie_pos=z[..., :2].contiguous(), zombie_alive=z[..., 2] > 0,
        t=(sc[:, 7] * cfg.max_steps).round().long(),
    )


def from_envstates(states: list[EnvState], device="cpu") -> TState:
    """Stack EnvStates (same grid size) into a TState."""
    def st(fn, dtype):
        return torch.as_tensor(np.stack([fn(s) for s in states]), dtype=dtype, device=device)
    h, w = states[0].walls.shape

    def exit_map(s):
        m = np.zeros((h, w), bool)
        m[s.exit_pos[0], s.exit_pos[1]] = True
        return m
    return TState(
        walls=st(lambda s: s.walls, torch.bool), exit=st(exit_map, torch.bool),
        infection=st(lambda s: s.infection, torch.bool), medkit=st(lambda s: s.medkits, torch.bool),
        ammo_map=st(lambda s: s.ammo_crates, torch.bool), surv_pos=st(lambda s: s.surv_pos, torch.long),
        hp=st(lambda s: s.health, torch.long), ammo=st(lambda s: s.ammo, torch.long),
        evac=st(lambda s: s.evacuated, torch.bool), gate=st(lambda s: s.gate_open, torch.bool),
        zombie_pos=st(lambda s: s.zombie_pos, torch.long), zombie_alive=st(lambda s: s.zombie_alive, torch.bool),
        t=st(lambda s: s.t, torch.long),
    )


def state_planes(ts: TState, cfg: EnvConfig) -> torch.Tensor:
    """[B, WM_STATE_PLANES, H, W] float, identical to env.state_encoding.wm_state_planes."""
    b, (h, w) = ts.B, ts.HW
    sp = ts.surv_planes()
    grid = torch.stack([ts.walls.float(), ts.infection.float(), ts.zombie_occ().float(), ts.medkit.float(),
                        ts.ammo_map.float(), sp[:, 0], sp[:, 1], ts.exit.float()], 1)
    sc = torch.stack([ts.hp[:, 0] / cfg.max_health, ts.ammo[:, 0] / cfg.max_ammo,
                      ts.hp[:, 1] / cfg.max_health, ts.ammo[:, 1] / cfg.max_ammo,
                      ts.evac[:, 0].float(), ts.evac[:, 1].float(), ts.gate.float()], 1).float()
    ones = torch.ones(b, 1, h, w, device=ts.device)
    return torch.cat([grid, sc[:, :, None, None].expand(b, 7, h, w), ones], 1)


def static_planes(ts: TState) -> torch.Tensor:
    """[B, 3, H, W]: walls, exit, ones (static per map; known to the planner)."""
    b, (h, w) = ts.B, ts.HW
    return torch.stack([ts.walls.float(), ts.exit.float(), torch.ones(b, h, w, device=ts.device)], 1)


def action_planes(a: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """a [B, 2] long -> [B, 12, H, W], identical to env.state_encoding.wm_action_planes."""
    v = torch.cat([F.one_hot(a[:, 0].long(), 6), F.one_hot(a[:, 1].long(), 6)], 1).float()
    return v[:, :, None, None].expand(-1, WM_ACTION_PLANES, h, w)


def occ_to_slots(occ: torch.Tensor, z: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Occupancy [B,H,W] bool -> (pos [B,Z,2], alive [B,Z]) in row-major cell order. Cells beyond Z dropped."""
    b, h, w = occ.shape
    flat = occ.reshape(b, -1).float()
    key = flat * (h * w - torch.arange(h * w, device=occ.device, dtype=torch.float32))
    k = min(z, h * w)
    val, idx = key.topk(k, dim=1)
    pos = torch.stack([idx // w, idx % w], -1)
    alive = val > 0
    if k < z:
        pos = torch.cat([pos, pos.new_zeros(b, z - k, 2)], 1)
        alive = torch.cat([alive, alive.new_zeros(b, z - k)], 1)
    return pos, alive


def gather_at(feat: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """feat [B,C,H,W], pos [B,K,2] long -> [B,K,C] features at those cells (positions clamped inside)."""
    b, c, h, w = feat.shape
    r = pos[..., 0].clamp(0, h - 1)
    cc = pos[..., 1].clamp(0, w - 1)
    idx = (r * w + cc)[:, None, :].expand(b, c, -1)
    return feat.reshape(b, c, h * w).gather(2, idx).transpose(1, 2)
