"""The game's team reward and termination rule, in one pure function (docs/interfaces.md §4, step 9).

Shared by the simulator (OutbreakEnv.step) and the planner's learned backend
(world_model.rollout, reward="events"), so imagined rewards follow exactly the same rules.

    reward, terminated, won, lost, partial, died = step_outcome(
        cfg, prev_active, next_health, next_evacuated, damage, kills, pickups)

Inputs (per transition; scalars / 1-D sequences for one step, or batched arrays with a leading
batch axis; numpy or torch: only &, |, ~, comparisons, arithmetic and .sum/.any/.all are used):
    prev_active     [.., 2] bool   survivors active at the start of the step
    next_health     [.., 2] int    hp after the step
    next_evacuated  [.., 2] bool   evacuated flags after the step
    damage          [..]    int    hp lost this step (both survivors; healing not netted out)
    kills           [..]    int    zombies shot dead this step
    pickups         [..]    int    items picked up this step

The order of the float additions is the simulator's original order, so the reward is
bit-for-bit identical to what OutbreakEnv.step computed before this function existed (tested).
Truncation is not part of it: the caller applies t >= max_steps.
"""
from __future__ import annotations

from .config import EnvConfig


def _sum(x):
    """Sum over the survivor axis for arrays; plain sum for Python sequences."""
    return x.sum(-1) if hasattr(x, "sum") else sum(x)


def _all(x):
    return x.all(-1) if hasattr(x, "all") else all(x)


def _any(x):
    return x.any(-1) if hasattr(x, "any") else any(x)


def step_outcome(cfg: EnvConfig, prev_active, next_health, next_evacuated, damage, kills, pickups):
    """-> (reward, terminated, won, lost, partial, died). died[.., 2]: active at the start, hp <= 0 now."""
    died = prev_active & (next_health <= 0)
    next_active = ~next_evacuated & (next_health > 0)
    reward = cfg.r_step + cfg.r_damage * damage + cfg.r_kill * kills + cfg.r_pickup * pickups
    won = _all(next_evacuated)
    if cfg.end_on_first_death:
        lost = _any(died)
        terminated = won | lost
        partial = won & ~won                                   # always False, same type as won
        reward = reward + cfg.r_lose * lost
    else:
        reward = reward + cfg.r_death * _sum(died)
        nobody_left = ~_any(next_active)
        terminated = nobody_left
        lost = nobody_left & ~_any(next_evacuated)             # everyone died
        partial = nobody_left & ~won & ~lost                   # one out, one dead
        reward = reward + cfg.r_partial_win * partial
    reward = reward + cfg.r_win * won
    return reward, terminated, won, lost, partial, died
