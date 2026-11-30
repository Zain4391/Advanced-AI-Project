"""Exp 5 uncertainty measure: generalized Jensen-Shannon divergence across ensemble members.

IPD-inspired: at every imagined step all K members predict their categorical heads on the *same*
imagined state and action, and

    u_t = generalized JSD = mean_k KL(p_k || p_mix),   p_mix = mean_k p_k,

computed per entity and averaged over the entities of each head, then over the heads present.
The next state itself is sampled from one member per rollout row (trajectory sampling), so the
measure does not change the rollout.

Heads (entities):
  Model D  pos      [B, 2, H*W]  next cell of each active survivor
           zombie   [B, Z, 6]    [shot dead, UP, DOWN, LEFT, RIGHT, STAY] per alive zombie slot
           hp       [B, 2, 5]    hp change -2..2 per active survivor; stage 2 conditions on the
                                 shared sampled next state s1 (same planes for every member)
           evac     [B, 2, 2]    evacuates (Bernoulli) per active survivor
           infection[B, HW, 2]   new infection (Bernoulli) per clean floor cell
  Model S  the decoder's heads under each member's soft prior from the same state: pos, hp
           (absolute, per active survivor), evac, zombie occupancy and infection per floor cell.

A head with no entity in a row (no alive zombie, ...) is left out of that row's average.
Identical members give u = 0 exactly (KL(p || p) = 0).
"""
from __future__ import annotations

import torch

from .models import infection_mask
from .tensors import TState, static_planes

EPS = 1e-8


def _bern(p: torch.Tensor) -> torch.Tensor:
    return torch.stack([1 - p, p], -1)


@torch.no_grad()
def member_heads(model, s: TState, a: torch.Tensor, cfg, s1: TState | None = None) -> dict:
    """{head: (probs [B, E, C], mask [B, E] bool)} for one member on state s and joint action a."""
    act = s.active
    if model.kind == "d":
        f, pos_logits, inf_logit, zom = model.stage1(s, a, cfg)
        p_dead = torch.sigmoid(zom[..., 0])
        zcat = torch.cat([p_dead[..., None], (1 - p_dead)[..., None] * zom[..., 1:].softmax(-1)], -1)
        heads = {"pos": (pos_logits.softmax(-1), act),
                 "zombie": (zcat, s.zombie_alive),
                 "infection": (_bern(torch.sigmoid(inf_logit).flatten(1)), infection_mask(s).flatten(1))}
        if s1 is not None:
            hp_l, _, ev_l, *_ = model.stage2(f, s, cfg, s1.surv_pos, s1.zombie_occ(), s1.infection)
            heads["hp"] = (hp_l.softmax(-1), act)
            heads["evac"] = (_bern(torch.sigmoid(ev_l)), act)
        return heads
    if model.kind == "s":
        static = static_planes(s)
        z0 = model._mode(model._probs(model.encode(s, cfg)))
        prior_logits, _, _ = model.dynamics(z0, static, a)
        d = model.decode(model._probs(prior_logits), static)
        floor = ~s.walls.flatten(1)
        return {"pos": (d["pos"].softmax(-1), act),
                "hp": (d["hp"].softmax(-1), act),
                "evac": (_bern(torch.sigmoid(d["evac"])), act),
                "zombie": (_bern(torch.sigmoid(d["zombie"]).flatten(1)), floor),
                "infection": (_bern(torch.sigmoid(d["infection"]).flatten(1)), floor & ~s.infection.flatten(1))}
    raise ValueError(f"unknown model kind {model.kind!r}")


def gjsd(probs: torch.Tensor) -> torch.Tensor:
    """probs [K, B, E, C] -> [B, E] generalized JSD (mean KL of each member to the mixture), >= 0."""
    p = probs.float().clamp_min(EPS)
    mix = p.mean(0, keepdim=True)
    return (p * (p.log() - mix.log())).sum(-1).mean(0).clamp_min(0.0)


def ensemble_jsd(heads: list[dict]) -> torch.Tensor:
    """heads: one member_heads dict per member -> u [B]: per-head mean JSD over its entities,
    averaged over the heads that have at least one entity in the row."""
    total, count = None, None
    for name in heads[0]:
        probs = torch.stack([h[name][0] for h in heads])
        mask = heads[0][name][1].float()
        j = gjsd(probs)
        n = mask.sum(1)
        mean = (j * mask).sum(1) / n.clamp_min(1.0)
        has = (n > 0).float()
        total = mean * has if total is None else total + mean * has
        count = has if count is None else count + has
    return total / count.clamp_min(1.0)


@torch.no_grad()
def step_disagreement(models, s: TState, a: torch.Tensor, cfg, s1: TState | None = None) -> torch.Tensor:
    """u_t [B] for one imagined step: every member on the same (s, a), hp/evac heads on the shared s1."""
    return ensemble_jsd([member_heads(m, s, a, cfg, s1) for m in models])
