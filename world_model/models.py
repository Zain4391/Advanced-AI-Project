"""World models for Exp 4. Both are fully convolutional: every layer is a conv or acts on
features gathered at cells / pooled over the grid, so the same weights run on any grid size.

Model D ("direct", our variant): s_t + a_t -> next state arrays, no latent bottleneck.
  Stage 1 (trunk on state + action planes): next survivor cells (spatial softmax), per-zombie
  shot-dead flag and 5-way move (features gathered at the zombie's cell; slot identity kept),
  per-cell new-infection probability.
  Stage 2 (small conv on trunk features + the next-cell planes from stage 1): hp change, ammo
  change, evacuated flag per survivor, gate, reward (sum of a per-cell reward map + bias, so it
  scales to bigger grids) and termination. Stage 2 is conditioned on the sampled zombie moves and
  infection, so damage, reward and termination agree with the sampled future. Training uses the
  true next planes (teacher forcing).

Model S ("STORM adapted to a grid game"): per-cell categorical latents (G groups x C classes),
  straight-through sampling with 1% unimix.
  encoder q(z_t | s_t): conv -> [G, C] logits per cell
  dynamics p(z_{t+1} | z_t, a_t): conv on one-hot latents + static map planes + action planes
      -> next-latent logits, reward (per-cell map + bias), termination
  decoder: conv on latents + static planes -> state arrays (cell maps, survivor cells, hp, ammo,
      evac, gate)
  loss = reconstruction(s_t) + reconstruction(s_{t+1}) + reward MSE + termination BCE
         + 0.5 * max(1, KL(sg(q) || p)) + 0.1 * max(1, KL(q || sg(p)))   (KL summed per sample)

Common rollout interface (used by experiments/eval_world_model.py and, in Phase D, the planner):
    carry = model.init_carry(s, noise, stochastic)
    s1, carry, reward, term = model.step(s, carry, a, noise, stochastic)
`noise` is a dict of uniforms (model.noise_shapes) so callers get common random numbers.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from env.config import SHOOT, EnvConfig

from .tensors import (
    N_STATIC_PLANES, WM_ACTION_PLANES, WM_STATE_PLANES, TState, action_planes, gather_at,
    occ_to_slots, state_planes, static_planes,
)

DELTAS = torch.tensor([[-1, 0], [1, 0], [0, -1], [0, 1], [0, 0]])


# ------------------------------------------------------------------ blocks ---
def conv(cin: int, cout: int, k: int = 3, d: int = 1) -> nn.Conv2d:
    return nn.Conv2d(cin, cout, k, padding=d * (k // 2), dilation=d)


class ResBlock(nn.Module):
    """x + conv(silu(conv(silu(x)))), last conv zero-initialized (starts as identity). No
    normalization layer, so nothing depends on grid-size statistics."""

    def __init__(self, c: int, d: int):
        super().__init__()
        self.c1, self.c2 = conv(c, c, 3, d), conv(c, c, 3, d)
        nn.init.zeros_(self.c2.weight)
        nn.init.zeros_(self.c2.bias)

    def forward(self, x):
        return x + self.c2(F.silu(self.c1(F.silu(x))))


class Trunk(nn.Module):
    def __init__(self, cin: int, c: int, dilations):
        super().__init__()
        self.stem = conv(cin, c)
        self.blocks = nn.Sequential(*[ResBlock(c, d) for d in dilations])

    def forward(self, x):
        return F.silu(self.blocks(self.stem(x)))


def mlp(cin: int, cout: int, hidden: int = 64) -> nn.Sequential:
    return nn.Sequential(nn.Linear(cin, hidden), nn.SiLU(), nn.Linear(hidden, cout))


def sample_cat(probs: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Inverse-CDF sample of the last axis of probs with uniforms u (shape probs.shape[:-1])."""
    cdf = probs.cumsum(-1)
    return (cdf < u[..., None]).sum(-1).clamp(max=probs.shape[-1] - 1)


def masked_mean(x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    m = m.float()
    return (x * m).sum() / m.sum().clamp(min=1.0)


def bce(logit, target, mask=None):
    loss = F.binary_cross_entropy_with_logits(logit, target.float(), reduction="none")
    return loss.mean() if mask is None else masked_mean(loss, mask)


def cell_bce_sum(logit, target, mask):
    """BCE over [B, H, W] cells, summed over the masked cells of each sample, mean over the batch."""
    loss = F.binary_cross_entropy_with_logits(logit, target.float(), reduction="none") * mask.float()
    return loss.sum((1, 2)).mean()


def ce(logits, target, mask=None):
    """logits [..., K], target [...] long."""
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1), reduction="none")
    loss = loss.view(target.shape)
    return loss.mean() if mask is None else masked_mean(loss, mask)


def cell_index(pos: torch.Tensor, w: int) -> torch.Tensor:
    return pos[..., 0] * w + pos[..., 1]


def surv_cells(pos: torch.Tensor, show: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """[B, 2, H, W] one-hot survivor cells where show[B, 2]."""
    oh = F.one_hot(cell_index(pos, w).clamp(0, h * w - 1), h * w).float() * show[..., None].float()
    return oh.view(pos.shape[0], 2, h, w)


def apply_zombie_moves(zpos, alive, moves, walls, blocked):
    """Apply 0..4 moves in slot order; a move into the edge, a wall, a blocked cell (survivors)
    or another alive zombie's current cell becomes STAY (the env's own validity rule, used here
    only to keep sampled states consistent). The order-independent checks run for all slots at
    once; only the zombie-zombie check is sequential (a zombie may enter a cell vacated earlier)."""
    b, z = alive.shape
    h, w = walls.shape[1:]
    tgt_all = zpos + DELTAS.to(zpos.device)[moves]                    # [B, Z, 2]
    inside = (tgt_all[..., 0] >= 0) & (tgt_all[..., 0] < h) & (tgt_all[..., 1] >= 0) & (tgt_all[..., 1] < w)
    r, c = tgt_all[..., 0].clamp(0, h - 1), tgt_all[..., 1].clamp(0, w - 1)
    ar = torch.arange(b, device=zpos.device)[:, None]
    free = inside & ~walls[ar, r, c] & ~blocked[ar, r, c] & alive & (moves != 4)
    pos = zpos.clone()
    eye = torch.eye(z, dtype=torch.bool, device=zpos.device)
    for k in range(z):
        tgt = tgt_all[:, k]
        same = ((pos == tgt[:, None, :]).all(-1) & alive & ~eye[k]).any(1)
        ok = free[:, k] & ~same
        pos[:, k] = torch.where(ok[:, None], tgt, pos[:, k])
    return pos


def shooters(s: TState, a: torch.Tensor) -> torch.Tensor:
    """[B] number of survivors that fire this step: active, SHOOT, ammo >= 1 (each can kill at most one)."""
    return ((a == SHOOT) & s.active & (s.ammo > 0)).sum(1)


def topk_cells(logit: torch.Tensor, k: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
    """[B,H,W] bool: the k[b] highest-logit allowed cells of each map."""
    b = logit.shape[0]
    flat = torch.where(allowed, logit, torch.full_like(logit, -1e9)).reshape(b, -1)
    rank = flat.argsort(1, descending=True).argsort(1)
    return (rank < k[:, None]).view_as(logit)


def infection_mask(s: TState) -> torch.Tensor:
    """Cells that can become infected this step: clean, not a wall, not the exit."""
    return ~s.infection & ~s.walls & ~s.exit


# ------------------------------------------------------------------ model D ---
class ModelD(nn.Module):
    kind = "d"

    def __init__(self, c: int = 64, dilations=(1, 2, 4, 1, 2, 4), c2: int = 32, max_zombies: int = 6):
        super().__init__()
        self.hparams = dict(c=c, dilations=tuple(dilations), c2=c2, max_zombies=max_zombies)
        self.trunk = Trunk(WM_STATE_PLANES + WM_ACTION_PLANES, c, dilations)
        self.pos_head = nn.Conv2d(c, 2, 1)
        self.inf_head = nn.Conv2d(c, 1, 1)
        self.zom_head = mlp(c, 6)                       # [shot dead, 5 moves] at the zombie's cell
        self.s2 = Trunk(c + 4, c2, (1, 2, 1))
        self.surv_head = mlp(2 * c2 + 4, 5 + 3 + 1)     # hp change -2..2, ammo change -1..1, evacuates
        self.rew_map = nn.Conv2d(c2, 1, 1)
        self.rew_bias = nn.Parameter(torch.tensor(-0.1))
        self.glob_head = mlp(3 * c2, 2)                 # gate opens, terminated

    # -- forward pieces
    def stage1(self, s: TState, a: torch.Tensor, cfg: EnvConfig):
        h, w = s.HW
        x = torch.cat([state_planes(s, cfg), action_planes(a, h, w)], 1)
        f = self.trunk(x)
        pos_logits = self.pos_head(f).flatten(2)                     # [B, 2, HW]
        inf_logit = self.inf_head(f)[:, 0]                           # [B, H, W]
        zom = self.zom_head(gather_at(f, s.zombie_pos))              # [B, Z, 6]
        return f, pos_logits, inf_logit, zom

    def stage2(self, f, s: TState, cfg: EnvConfig, next_pos, zocc_next, inf_next):
        h, w = s.HW
        act = s.active
        planes = torch.cat([surv_cells(next_pos, act, h, w), zocc_next[:, None].float(), inf_next[:, None].float()], 1)
        g = self.s2(torch.cat([f, planes], 1))
        gmax = g.amax((2, 3))                                        # [B, c2]
        at = gather_at(g, next_pos)                                  # [B, 2, c2]
        b = s.B
        ident = torch.eye(2, device=g.device).expand(b, 2, 2)
        own = torch.stack([s.hp / cfg.max_health, s.ammo / cfg.max_ammo], -1).float()
        sv = self.surv_head(torch.cat([at, gmax[:, None].expand(b, 2, -1), ident, own], -1))
        hp_logits, ammo_logits, evac_logit = sv[..., :5], sv[..., 5:8], sv[..., 8]
        reward = self.rew_map(g).sum((1, 2, 3)) + self.rew_bias
        gl = self.glob_head(torch.cat([gmax, at.flatten(1)], -1))
        return hp_logits, ammo_logits, evac_logit, gl[:, 0], reward, gl[:, 1]

    # -- training
    def loss(self, batch, cfg: EnvConfig):
        s, s1 = batch.s, batch.s1
        h, w = s.HW
        act = s.active
        f, pos_logits, inf_logit, zom = self.stage1(s, batch.action, cfg)
        alive = s.zombie_alive
        parts = {
            "pos": ce(pos_logits, cell_index(s1.surv_pos, w), act),
            "kill": bce(zom[..., 0], batch.killed, alive),
            "zmove": ce(zom[..., 1:], batch.zmove, alive & ~batch.killed),
            # summed over cells per sample (as in Model S), not a mean over cells: a mean made the
            # gradient ~60x smaller than the other terms and left the head blurry (2026-11-29)
            "infection": cell_bce_sum(inf_logit, s1.infection & ~s.infection, infection_mask(s)),
        }
        hp_l, am_l, ev_l, gate_l, rew, term_l = self.stage2(f, s, cfg, s1.surv_pos, s1.zombie_occ(), s1.infection)
        parts["hp"] = ce(hp_l, (s1.hp - s.hp + 2).clamp(0, 4), act)
        parts["ammo"] = ce(am_l, (s1.ammo - s.ammo + 1).clamp(0, 2), act)
        parts["evac"] = bce(ev_l, s1.evac, act)
        parts["gate"] = bce(gate_l, s1.gate, ~s.gate)
        parts["reward"] = F.mse_loss(rew, batch.reward)
        parts["term"] = bce(term_l, batch.terminated)
        return sum(parts.values()), {k: float(v.detach()) for k, v in parts.items()}

    # -- rollouts
    def noise_shapes(self, s: TState) -> dict:
        return {"zombie": (s.zombie_alive.shape[1],), "infection": s.HW}

    def init_carry(self, s: TState, noise=None, stochastic: bool = True, cfg: EnvConfig = None):
        return None

    @torch.no_grad()
    def step(self, s: TState, carry, a: torch.Tensor, noise: dict, stochastic: bool = True, cfg: EnvConfig = None,
             zombie_rule: bool = False):
        h, w = s.HW
        act = s.active
        f, pos_logits, inf_logit, zom = self.stage1(s, a, cfg)
        idx = pos_logits.argmax(-1)
        next_pos = torch.where(act[..., None], torch.stack([idx // w, idx % w], -1), s.surv_pos)
        alive = s.zombie_alive & ~(zom[..., 0] > 0)
        mp = zom[..., 1:].softmax(-1)
        moves = sample_cat(mp, noise["zombie"]) if stochastic else mp.argmax(-1)
        moves = torch.where(alive, moves, torch.full_like(moves, 4))
        blocked = surv_cells(next_pos, act, h, w).sum(1) > 0
        zpos = apply_zombie_moves(s.zombie_pos, alive, moves, s.walls, blocked)
        p_inf = torch.sigmoid(inf_logit) * infection_mask(s)
        inf = s.infection | (noise["infection"] < p_inf)
        s1 = TState(walls=s.walls, exit=s.exit, infection=inf, medkit=s.medkit, ammo_map=s.ammo_map,
                    surv_pos=next_pos, hp=s.hp, ammo=s.ammo, evac=s.evac, gate=s.gate, zombie_pos=zpos,
                    zombie_alive=alive, t=s.t + 1)
        hp_l, am_l, ev_l, gate_l, rew, term_l = self.stage2(f, s, cfg, next_pos, s1.zombie_occ(), inf)
        s1.hp = torch.where(act, (s.hp + hp_l.argmax(-1) - 2).clamp(0, cfg.max_health), s.hp)
        s1.ammo = torch.where(act, (s.ammo + am_l.argmax(-1) - 1).clamp(0, cfg.max_ammo), s.ammo)
        s1.evac = s.evac | (act & (ev_l > 0))
        s1.gate = s.gate | (gate_l > 0)
        picked = surv_cells(next_pos, act, h, w).sum(1) > 0
        s1.medkit, s1.ammo_map = s.medkit & ~picked, s.ammo_map & ~picked
        return s1, None, rew, term_l > 0

    @torch.no_grad()
    def marginals(self, s: TState, a: torch.Tensor, cfg: EnvConfig) -> dict:
        """Predicted next-state probabilities (for ensemble disagreement)."""
        h, w = s.HW
        act = s.active
        f, pos_logits, inf_logit, zom = self.stage1(s, a, cfg)
        pos_p = pos_logits.softmax(-1).view(s.B, 2, h, w) * act[..., None, None]
        p_alive = torch.sigmoid(-zom[..., 0]) * s.zombie_alive
        mp = zom[..., 1:].softmax(-1)                                     # [B, Z, 5]
        tgt = s.zombie_pos[:, :, None, :] + DELTAS.to(s.device)[None, None]  # [B, Z, 5, 2]
        inside = (tgt[..., 0] >= 0) & (tgt[..., 0] < h) & (tgt[..., 1] >= 0) & (tgt[..., 1] < w)
        cell = (tgt[..., 0].clamp(0, h - 1) * w + tgt[..., 1].clamp(0, w - 1)).flatten(1)
        wgt = (mp * p_alive[..., None] * inside).flatten(1)
        zocc = torch.zeros(s.B, h * w, device=s.device).scatter_add_(1, cell, wgt).view(s.B, h, w)
        inf_p = s.infection.float() + torch.sigmoid(inf_logit) * infection_mask(s)
        # stage 2 on the modal next planes
        idx = pos_logits.argmax(-1)
        next_pos = torch.where(act[..., None], torch.stack([idx // w, idx % w], -1), s.surv_pos)
        hp_l, am_l, ev_l, gate_l, rew, term_l = self.stage2(f, s, cfg, next_pos, zocc > 0.5, inf_p > 0.5)
        hp_exp = (hp_l.softmax(-1) * torch.arange(-2, 3, device=s.device)).sum(-1) + s.hp
        return {"pos": pos_p, "zocc": zocc.clamp(max=1), "infection": inf_p, "hp": hp_exp * act,
                "reward": rew, "term": torch.sigmoid(term_l)}


# ------------------------------------------------------------------ model S ---
class ModelS(nn.Module):
    kind = "s"

    def __init__(self, groups: int = 4, classes: int = 16, c: int = 64, enc_dil=(1, 2, 1),
                 dyn_dil=(1, 2, 4, 1, 2, 4), dec_dil=(1, 2, 1), unimix: float = 0.01,
                 max_health: int = 5, max_ammo: int = 3, max_zombies: int = 6):
        super().__init__()
        self.hparams = dict(groups=groups, classes=classes, c=c, enc_dil=tuple(enc_dil), dyn_dil=tuple(dyn_dil),
                            dec_dil=tuple(dec_dil), unimix=unimix, max_health=max_health, max_ammo=max_ammo,
                            max_zombies=max_zombies)
        self.G, self.C, self.unimix = groups, classes, unimix
        self.n_hp, self.n_ammo, self.max_zombies = max_health + 1, max_ammo + 1, max_zombies
        lat = groups * classes
        self.enc = Trunk(WM_STATE_PLANES, c, enc_dil)
        self.enc_out = nn.Conv2d(c, lat, 1)
        self.dyn = Trunk(lat + N_STATIC_PLANES + WM_ACTION_PLANES, c, dyn_dil)
        self.dyn_out = nn.Conv2d(c, lat, 1)
        self.rew_map = nn.Conv2d(c, 1, 1)
        self.rew_bias = nn.Parameter(torch.tensor(-0.1))
        self.term_head = mlp(c, 1)
        self.dec = Trunk(lat + N_STATIC_PLANES, c, dec_dil)
        self.dec_cell = nn.Conv2d(c, 6, 1)              # infection, zombie, medkit, ammo crate, surv1, surv2
        self.dec_surv = nn.ModuleList([mlp(2 * c, self.n_hp + self.n_ammo + 1) for _ in range(2)])
        self.dec_gate = mlp(c, 1)

    # -- latent helpers: logits/probs are [B, G, C, H, W]
    def _probs(self, logits):
        p = logits.softmax(2)
        return (1 - self.unimix) * p + self.unimix / self.C

    def _lat(self, flat_logits):
        b, _, h, w = flat_logits.shape
        return flat_logits.view(b, self.G, self.C, h, w)

    @staticmethod
    def _flat(z):
        return z.flatten(1, 2)

    def _sample(self, probs, u=None, st: bool = False):
        """One-hot sample [B, G, C, H, W]; u [B, G, H, W] uniforms (random if None).
        st=True adds the straight-through gradient."""
        if u is None:
            u = torch.rand(probs.shape[:2] + probs.shape[3:], device=probs.device)
        idx = sample_cat(probs.movedim(2, -1), u)
        oh = F.one_hot(idx, self.C).movedim(-1, 2).float()
        return oh + probs - probs.detach() if st else oh

    def _mode(self, probs):
        return F.one_hot(probs.argmax(2), self.C).movedim(-1, 2).float()

    def encode(self, s: TState, cfg: EnvConfig):
        return self._lat(self.enc_out(self.enc(state_planes(s, cfg))))

    def dynamics(self, z, static, a):
        h, w = z.shape[-2:]
        f = self.dyn(torch.cat([self._flat(z), static, action_planes(a, h, w)], 1))
        prior = self._lat(self.dyn_out(f))
        reward = self.rew_map(f).sum((1, 2, 3)) + self.rew_bias
        term = self.term_head(f.amax((2, 3)))[:, 0]
        return prior, reward, term

    def decode(self, z, static) -> dict:
        f = self.dec(torch.cat([self._flat(z), static], 1))
        cell = self.dec_cell(f)
        b, _, h, w = cell.shape
        pos_logits = cell[:, 4:6].flatten(2)                           # [B, 2, HW]
        att = pos_logits.softmax(-1)
        ff = f.flatten(2)                                              # [B, c, HW]
        fmax = f.amax((2, 3))
        sv = [self.dec_surv[i](torch.cat([(ff * att[:, i:i + 1]).sum(-1), fmax], -1)) for i in (0, 1)]
        sv = torch.stack(sv, 1)
        return {"infection": cell[:, 0], "zombie": cell[:, 1], "medkit": cell[:, 2], "ammo_map": cell[:, 3],
                "pos": pos_logits, "hp": sv[..., :self.n_hp], "ammo": sv[..., self.n_hp:self.n_hp + self.n_ammo],
                "evac": sv[..., -1], "gate": self.dec_gate(fmax)[:, 0]}

    def recon_loss(self, d: dict, s: TState) -> torch.Tensor:
        """Per-sample summed reconstruction NLL, averaged over the batch."""
        h, w = s.HW
        floor = ~s.walls
        def cell_bce(logit, target, mask=None):
            l = F.binary_cross_entropy_with_logits(logit, target.float(), reduction="none")
            if mask is not None:
                l = l * mask.float()
            return l.sum((1, 2)).mean()
        act = s.active.float()
        pos = F.cross_entropy(d["pos"].reshape(-1, h * w), cell_index(s.surv_pos, w).reshape(-1),
                              reduction="none").view(-1, 2)
        return (cell_bce(d["infection"], s.infection, floor) + cell_bce(d["zombie"], s.zombie_occ(), floor)
                + cell_bce(d["medkit"], s.medkit, floor) + cell_bce(d["ammo_map"], s.ammo_map, floor)
                + (pos * act).sum(1).mean()
                + ce(d["hp"], s.hp.clamp(0, self.n_hp - 1)) * 2 + ce(d["ammo"], s.ammo.clamp(0, self.n_ammo - 1)) * 2
                + bce(d["evac"], s.evac) * 2 + bce(d["gate"], s.gate))

    @staticmethod
    def kl(p, q):
        """KL(p || q) summed over groups and cells -> [B]. p, q: probs [B, G, C, H, W]."""
        return (p * (p.clamp_min(1e-8).log() - q.clamp_min(1e-8).log())).sum((1, 2, 3, 4))

    def loss(self, batch, cfg: EnvConfig, free_bits: float = 1.0, w_dyn: float = 0.5, w_rep: float = 0.1):
        s, s1 = batch.s, batch.s1
        static = static_planes(s)
        q0, q1 = self._probs(self.encode(s, cfg)), self._probs(self.encode(s1, cfg))
        z0, z1 = self._sample(q0, st=True), self._sample(q1, st=True)
        prior_logits, rew, term = self.dynamics(z0, static, batch.action)
        p = self._probs(prior_logits)
        kl_dyn = self.kl(q1.detach(), p)
        kl_rep = self.kl(q1, p.detach())
        parts = {
            "recon0": self.recon_loss(self.decode(z0, static), s),
            "recon1": self.recon_loss(self.decode(z1, static), s1),
            "reward": F.mse_loss(rew, batch.reward),
            "term": bce(term, batch.terminated),
            "kl_dyn": w_dyn * kl_dyn.clamp(min=free_bits).mean(),
            "kl_rep": w_rep * kl_rep.clamp(min=free_bits).mean(),
        }
        out = {k: float(v.detach()) for k, v in parts.items()}
        out["kl_raw"] = float(kl_dyn.detach().mean())
        return sum(parts.values()), out

    # -- rollouts
    def noise_shapes(self, s: TState) -> dict:
        return {"latent": (self.G, *s.HW)}

    def decode_state(self, d: dict, prev: TState, zombie_count: torch.Tensor | None = None) -> TState:
        """Decoded arrays -> TState. Walls and exit are copied from the root (static).
        zombie_count [B] (zombie-count rule): keep exactly that many zombies, the highest-logit
        floor cells, instead of thresholding the occupancy map at 0.5."""
        h, w = prev.HW
        idx = d["pos"].argmax(-1)
        if zombie_count is None:
            occ = d["zombie"] > 0
        else:
            occ = topk_cells(d["zombie"], zombie_count, ~prev.walls)
        zpos, zalive = occ_to_slots(occ, self.max_zombies)
        return TState(walls=prev.walls, exit=prev.exit, infection=(d["infection"] > 0) & ~prev.walls,
                      medkit=(d["medkit"] > 0) & ~prev.walls, ammo_map=(d["ammo_map"] > 0) & ~prev.walls,
                      surv_pos=torch.stack([idx // w, idx % w], -1), hp=d["hp"].argmax(-1),
                      ammo=d["ammo"].argmax(-1), evac=d["evac"] > 0, gate=d["gate"] > 0,
                      zombie_pos=zpos, zombie_alive=zalive, t=prev.t)

    @torch.no_grad()
    def init_carry(self, s: TState, noise=None, stochastic: bool = True, cfg: EnvConfig = None):
        q = self._probs(self.encode(s, cfg))
        if not stochastic:
            return self._mode(q)
        return self._sample(q, None if noise is None else noise["latent"])

    @torch.no_grad()
    def step(self, s: TState, carry, a: torch.Tensor, noise: dict, stochastic: bool = True, cfg: EnvConfig = None,
             zombie_rule: bool = False):
        static = static_planes(s)
        prior_logits, rew, term = self.dynamics(carry, static, a)
        p = self._probs(prior_logits)
        z1 = self._sample(p, noise["latent"]) if stochastic else self._mode(p)
        d = self.decode(z1, static)
        count = None
        if zombie_rule:     # zombies only leave the board when shot: count = previous - min(drop, shooters)
            prev_n = s.zombie_alive.sum(1)
            drop = (prev_n - (d["zombie"] > 0).flatten(1).sum(1)).clamp(min=0)
            count = prev_n - torch.minimum(drop, shooters(s, a))
        s1 = self.decode_state(d, s, count)
        s1.t = s.t + 1
        return s1, z1, rew, term > 0

    @torch.no_grad()
    def marginals(self, s: TState, a: torch.Tensor, cfg: EnvConfig) -> dict:
        """Decoded next-state probabilities from the soft prior (for ensemble disagreement)."""
        static = static_planes(s)
        z0 = self._mode(self._probs(self.encode(s, cfg)))
        prior_logits, rew, term = self.dynamics(z0, static, a)
        d = self.decode(self._probs(prior_logits), static)
        h, w = s.HW
        pos = d["pos"].softmax(-1).view(s.B, 2, h, w)
        hp = (d["hp"].softmax(-1) * torch.arange(self.n_hp, device=s.device)).sum(-1)
        act = (hp > 0.5) & ~(d["evac"] > 0)
        return {"pos": pos * act[..., None, None], "zocc": torch.sigmoid(d["zombie"]) * ~s.walls,
                "infection": torch.sigmoid(d["infection"]) * ~s.walls, "hp": hp * act,
                "reward": rew, "term": torch.sigmoid(term)}


MODELS = {"d": ModelD, "s": ModelS}


def build(kind: str, **hparams) -> nn.Module:
    return MODELS[kind](**hparams)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def save_checkpoint(path, model: nn.Module, cfg: EnvConfig, info: dict) -> None:
    from dataclasses import asdict
    from pathlib import Path
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"kind": model.kind, "hparams": model.hparams, "state_dict": model.state_dict(),
                "config": asdict(cfg), "info": info}, path)


def load_checkpoint(path, device="cpu") -> tuple[nn.Module, dict]:
    """-> (model in eval mode on `device`, checkpoint dict without the weights)."""
    ck = torch.load(path, map_location=device, weights_only=False)
    model = build(ck["kind"], **ck["hparams"]).to(device)
    model.load_state_dict(ck.pop("state_dict"))
    model.eval()
    return model, ck
