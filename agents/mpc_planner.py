"""Sampling-based MPC over joint actions (agents 3, 4 and 5 in Requirements.md §4).

One planner serves Exp 3, 4 and 5; only the dynamics backend changes:

    Exp 3: TrueSimDynamics          (a clone of the real simulator)
    Exp 4: a learned world model    (same Dynamics protocol, filled in later)
    Exp 5: the learned ensemble     (also fills RolloutBatch.disagreement; lam > 0 or beta > 0)

Every step the planner samples N joint-action sequences of horizon H from a
per-(step, survivor) categorical, rolls each one out with the backend, scores the
resulting RolloutBatch, executes the first joint action of the best sequence and
replans at the next step. iters > 1 refits the categoricals to the elite sequences
between rounds (the CEM option).

All sequences of one decision are evaluated under the same n_futures dynamics
seeds (common random numbers), so differences in score come from the actions, not
from luckier futures.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from env.config import MOVE_DELTAS, N_ACTIONS, SHOOT, WAIT
from env.map_gen import INF
from env.state import EnvState
from env.state_encoding import exit_hint

from .base import Agent


# ------------------------------------------------------------ rollout data ---
@dataclass
class RolloutBatch:
    """What a dynamics backend returns for N sequences of horizon H.

    rewards[n, t] is the team reward of step t (0 after the rollout ended), and
    dones[n, t] is True from the step on which the rollout ended (terminated or
    truncated) onwards. The final_* fields describe the last state reached.
    """
    rewards: np.ndarray           # [N, H] float
    dones: np.ndarray             # [N, H] bool
    final_pos: np.ndarray         # [N, 2, 2] int (row, col) per survivor
    final_hp: np.ndarray          # [N, 2] int
    final_evacuated: np.ndarray   # [N, 2] bool
    final_done: np.ndarray        # [N] bool: rollout ended (terminated or truncated) within H
    disagreement: np.ndarray      # [N] float: ensemble disagreement (zeros for the true simulator)
    #: optional [N, H, 2, 2] survivor positions after each step (for drawing the plan)
    pos: np.ndarray | None = field(default=None, repr=False)
    #: optional final EnvState per row (needed by leaf_cost="astar": infection, zombies, gate).
    #: A learned backend builds these from its predictions; walls and exit are static.
    final_states: list | None = field(default=None, repr=False)

    def __len__(self) -> int:
        return len(self.rewards)


class Dynamics(Protocol):
    """A dynamics backend. Must not mutate the live env."""

    def rollout(self, env, sequences: np.ndarray, seeds: np.ndarray,
                reactive_shoot: bool = False) -> RolloutBatch:
        """Roll out sequences[N, H, 2] (joint actions) from the env's current state.

        seeds[N] picks the sampled future of each row; rows with the same seed and
        the same actions must give the same result (common random numbers).
        reactive_shoot: at every rollout step, an active survivor with ammo and a zombie
        in its line of fire SHOOTs instead of its sampled action (see reactive_actions).
        Hint tokens (action values >= HINT, only sampled with dynamic_hint) must be resolved
        at every step from the current (simulated or predicted) positions with
        resolve_hints(), before the reactive shot rule."""
        ...


class TrueSimDynamics:
    """Rollouts in a clone of the real simulator (Exp 3). Only this backend may use
    env.clone(), get_state() and reseed_dynamics()."""

    name = "true"

    def rollout(self, env, sequences: np.ndarray, seeds: np.ndarray,
                reactive_shoot: bool = False) -> RolloutBatch:
        n, h = sequences.shape[:2]
        cfg = env.config
        sim = env.clone()                       # the live env is never touched
        snap = sim.get_state()
        rewards = np.zeros((n, h), np.float64)
        dones = np.zeros((n, h), bool)
        pos = np.zeros((n, h, 2, 2), np.int64)
        final_pos = np.zeros((n, 2, 2), np.int64)
        final_hp = np.zeros((n, 2), np.int64)
        final_evac = np.zeros((n, 2), bool)
        final_done = np.zeros(n, bool)
        finals = [None] * n
        seqs = sequences.tolist()
        for k in range(n):
            sim.set_state(snap)
            sim.reseed_dynamics(int(seeds[k]))
            s = sim.state
            for t in range(h):
                a1, a2 = seqs[k][t]
                if a1 >= HINT or a2 >= HINT:
                    a1, a2 = resolve_hints(s.surv_pos, s.active, s.walls, s.exit_dist, (a1, a2))
                if reactive_shoot:
                    a1, a2 = reactive_actions(s, cfg, (a1, a2))
                _, r, term, trunc, _ = sim.step((a1, a2), build_obs=False)
                s = sim.state
                rewards[k, t] = r
                pos[k, t] = s.surv_pos
                if term or trunc:
                    dones[k, t:] = True
                    pos[k, t + 1:] = s.surv_pos
                    final_done[k] = True
                    break
            final_pos[k] = s.surv_pos
            final_hp[k] = s.health
            final_evac[k] = s.evacuated
            finals[k] = s        # set_state() gives every row a fresh state object, so no copy needed
        return RolloutBatch(rewards, dones, final_pos, final_hp, final_evac, final_done,
                            np.zeros(n), pos, finals)


_LINES = ((-1, 0), (1, 0), (0, -1), (0, 1))

#: Hint token: a sequence entry HINT + r (0 <= r < HINT_TIES) means "the move that lowers
#: exit_dist from the survivor's current position", tie r % (number of such moves). The tie
#: index lives in the token, so a sequence stays a fixed int array (dedup and common random
#: numbers stay valid). 12 = lcm(1, 2, 3, 4) makes every tie equally likely.
HINT = N_ACTIONS
HINT_TIES = 12


def hint_move(pos, active_i: bool, walls: np.ndarray, exit_dist: np.ndarray, tie: int = 0) -> int:
    """Move (0..3) to a neighbour with lower exit_dist than pos, choosing tie % n among the n
    such moves (order UP, DOWN, LEFT, RIGHT); WAIT if none (on the exit, inactive, unreachable).
    Pure array function: positions, static walls and the static exit-distance field."""
    if not active_i:
        return WAIT
    h, w = walls.shape
    r, c = int(pos[0]), int(pos[1])
    d0 = exit_dist[r, c]
    best, best_d = [], d0
    for a, (dr, dc) in enumerate(MOVE_DELTAS[:4]):
        nr, nc = r + dr, c + dc
        if 0 <= nr < h and 0 <= nc < w and not walls[nr, nc]:
            d = exit_dist[nr, nc]
            if d < best_d:
                best, best_d = [a], d
            elif d == best_d and d < d0:
                best.append(a)
    return best[int(tie) % len(best)] if best else WAIT


def resolve_hints(surv_pos, active, walls, exit_dist, actions) -> tuple[int, int]:
    """Replace hint tokens in a joint action by hint_move() at the current positions."""
    out = [int(a) for a in actions]
    for i in (0, 1):
        if out[i] >= HINT:
            out[i] = hint_move(surv_pos[i], bool(active[i]), walls, exit_dist, out[i] - HINT)
    return out[0], out[1]


def bump_mask(surv_pos, active, walls: np.ndarray, i: int) -> np.ndarray:
    """[6] bool for survivor i: False for moves off the grid, into a wall, or onto the active
    partner's current tile (all of which leave the survivor where it is). Pure array function."""
    ok = np.ones(N_ACTIONS, bool)
    h, w = walls.shape
    r, c = int(surv_pos[i][0]), int(surv_pos[i][1])
    j = 1 - i
    for a, (dr, dc) in enumerate(MOVE_DELTAS[:4]):
        nr, nc = r + dr, c + dc
        if not (0 <= nr < h and 0 <= nc < w) or walls[nr, nc]:
            ok[a] = False
        elif active[j] and (nr, nc) == (int(surv_pos[j][0]), int(surv_pos[j][1])):
            ok[a] = False
    return ok


def zombie_in_line(surv_pos: np.ndarray, active: np.ndarray, zombie_pos: np.ndarray, zombie_alive: np.ndarray,
                   walls: np.ndarray, i: int, shoot_range: int, cover_fire: bool = False) -> bool:
    """True if survivor i has an alive zombie in a straight line (U, D, L, R) within range,
    with no wall in between. Range + 1 with cover_fire when the active partner is within
    Manhattan distance 2. Pure array function (no simulator), so it runs on a learned model's
    predicted state too; it agrees with env.outbreak_env.shot_target(...) is not None."""
    rng_i = shoot_range
    j = 1 - i
    if cover_fire and active[j] and abs(surv_pos[j][0] - surv_pos[i][0]) + abs(surv_pos[j][1] - surv_pos[i][1]) <= 2:
        rng_i += 1
    zs = {(int(r), int(c)) for (r, c), a in zip(zombie_pos, zombie_alive) if a}
    if not zs:
        return False
    h, w = walls.shape
    r0, c0 = int(surv_pos[i][0]), int(surv_pos[i][1])
    for dr, dc in _LINES:
        r, c = r0, c0
        for _ in range(rng_i):
            r, c = r + dr, c + dc
            if not (0 <= r < h and 0 <= c < w) or walls[r, c]:
                break
            if (r, c) in zs:
                return True
    return False


def reactive_actions(s: EnvState, cfg, actions: tuple[int, int]) -> tuple[int, int]:
    """Rollout policy rule (A*'s reactive shot): an active survivor with ammo and a zombie
    in its line of fire SHOOTs; otherwise the given action. Uses only state arrays
    (zombie_in_line) and two game constants (cfg.shoot_range, cfg.cover_fire), and depends
    only on the current state, so the planner applies the same rule at the root."""
    out = list(actions)
    active = s.active
    for i in (0, 1):
        if active[i] and s.ammo[i] > 0 and zombie_in_line(
                s.surv_pos, active, s.zombie_pos, s.zombie_alive, s.walls, i, cfg.shoot_range, cfg.cover_fire):
            out[i] = SHOOT
    return int(out[0]), int(out[1])


# ----------------------------------------------------------------- scoring ---
def cost_to_go(cost: np.ndarray, goals: np.ndarray) -> np.ndarray:
    """Cheapest path cost from every tile to the goal set, for a stack of maps.

    cost[M, H, W] = cost of entering a tile (inf = impassable), goals[M, H, W] bool. A path's
    cost is the sum over the tiles entered after the start, as in agents.astar_agent.astar,
    so D[start] equals the cost of A*'s path. Vectorized Bellman-Ford; inf where unreachable."""
    goals = goals & np.isfinite(cost)
    d = np.where(goals, 0.0, np.inf)
    for _ in range(cost.shape[1] * cost.shape[2]):
        e = d + cost                        # enter q, then go on from q
        best = np.full_like(d, np.inf)
        np.minimum(best[:, 1:, :], e[:, :-1, :], out=best[:, 1:, :])   # neighbour above
        np.minimum(best[:, :-1, :], e[:, 1:, :], out=best[:, :-1, :])  # below
        np.minimum(best[:, :, 1:], e[:, :, :-1], out=best[:, :, 1:])   # left
        np.minimum(best[:, :, :-1], e[:, :, 1:], out=best[:, :, :-1])  # right
        new = np.minimum(d, best)
        new[goals] = 0.0
        if np.array_equal(new, d):
            break
        d = new
    return d


def astar_leaf_costs(batch: RolloutBatch, exit_dist: np.ndarray) -> np.ndarray:
    """[N, 2] hazard-weighted cost to the exit at each final state, using A*'s cost field
    (agents.astar_agent.hazard_cost_map / exit_goals): partner tile blocking first, and
    without it if that leaves no path, as A* does. Evacuated = 0; dead and unreachable =
    the fixed cap max_exit_dist * (1 + infection_cost + 4 * zombie_adjacent_cost)."""
    from .astar_agent import INFECTION_COST, ZOMBIE_ADJACENT_COST, exit_goals, hazard_cost_map

    if batch.final_states is None:
        raise ValueError('leaf_cost="astar" needs RolloutBatch.final_states')
    cap = float(exit_dist[exit_dist < INF].max()) * (1 + INFECTION_COST + 4 * ZOMBIE_ADJACENT_COST)
    n = len(batch)
    out = np.zeros((n, 2))
    rows = []
    for k in range(n):
        for i in (0, 1):
            if batch.final_evacuated[k, i]:
                continue
            if batch.final_hp[k, i] <= 0:
                out[k, i] = cap
            else:
                rows.append((k, i))
    if not rows:
        return out
    shape = exit_dist.shape
    cb = np.empty((len(rows), *shape))
    cf = np.empty((len(rows), *shape))
    gl = np.zeros((len(rows), *shape), bool)
    for m, (k, i) in enumerate(rows):
        st = batch.final_states[k]
        cb[m] = hazard_cost_map(st, i, partner_blocks=True)
        cf[m] = hazard_cost_map(st, i, partner_blocks=False)
        for g in exit_goals(st, i):
            gl[m][g] = True
    d = cost_to_go(np.concatenate([cb, cf]), np.concatenate([gl, gl]))
    m_idx = np.arange(len(rows))
    pr = np.array([batch.final_pos[k, i, 0] for k, i in rows])
    pc = np.array([batch.final_pos[k, i, 1] for k, i in rows])
    blocked, free = d[m_idx, pr, pc], d[len(rows) + m_idx, pr, pc]
    c = np.minimum(np.where(np.isfinite(blocked), blocked, free), cap)
    for m, (k, i) in enumerate(rows):
        out[k, i] = c[m]
    return out


def leaf_value(batch: RolloutBatch, exit_dist: np.ndarray, dist_weight: float = 0.5,
               dead_dist: str | None = None, leaf_cost: str | None = None) -> np.ndarray:
    """-dist_weight * (d1 + d2) + 2 * (hp1 + hp2) at the final state (spec: dist_weight = 0.5).

    d is the BFS distance to the exit, 0 once evacuated. A dead survivor has hp 0 and
    d = 0 with dead_dist=None (leaf v1: letting a far-away survivor die removes its
    distance penalty), or d = the largest finite exit distance on the map with
    dead_dist="max" (leaf v2: a dead survivor never scores better than a live one)."""
    if leaf_cost == "astar":        # hazard-weighted A* cost instead of BFS distance (dead = cap)
        if dead_dist != "max":
            raise ValueError('leaf_cost="astar" requires dead_dist="max"')
        hp_a = np.clip(batch.final_hp, 0, None)
        return -dist_weight * astar_leaf_costs(batch, exit_dist).sum(1) + 2.0 * hp_a.sum(1)
    if leaf_cost is not None:
        raise ValueError(f"leaf_cost must be None or 'astar', got {leaf_cost!r}")
    r, c = batch.final_pos[..., 0], batch.final_pos[..., 1]
    d = exit_dist[r, c].astype(np.float64)
    dead = batch.final_hp <= 0
    if dead_dist is None:
        d[dead] = 0.0
    elif dead_dist == "max":
        d[dead] = float(exit_dist[exit_dist < INF].max())
    else:
        raise ValueError(f"dead_dist must be None or 'max', got {dead_dist!r}")
    d[batch.final_evacuated] = 0.0
    hp = np.clip(batch.final_hp, 0, None)
    return -dist_weight * d.sum(1) + 2.0 * hp.sum(1)


def score_rollouts(batch: RolloutBatch, exit_dist: np.ndarray, gamma: float = 0.98,
                   leaf: bool = True, lam: float = 0.0, leaf_dist_weight: float = 0.5,
                   dead_dist: str | None = None, leaf_cost: str | None = None) -> np.ndarray:
    """[N] scores: sum_t gamma^t r_t, + leaf value if the rollout did not end, - lam * disagreement."""
    h = batch.rewards.shape[1]
    score = (batch.rewards * gamma ** np.arange(h)).sum(1)
    if leaf:
        score = score + np.where(batch.final_done, 0.0, leaf_value(batch, exit_dist, leaf_dist_weight, dead_dist, leaf_cost))
    if lam:
        score = score - lam * batch.disagreement
    return score


def shrink_scores(scores: np.ndarray, disagreement: np.ndarray, baseline: float, beta: float) -> np.ndarray:
    """Exp 5 variant B, confidence shrinkage (a WIMLE-inspired adaptation, not their method):
    c_i = exp(-beta * u_i), score_i' = b + c_i * (score_i - b), where b is the score of the exit-hint
    baseline sequence under the same model and future. beta = 0 returns the scores unchanged."""
    if not beta:
        return scores
    return baseline + np.exp(-beta * disagreement) * (scores - baseline)


def baseline_sequence(s: EnvState, horizon: int, dynamic_hint: bool = False) -> np.ndarray:
    """[H, 2] the exit-hint baseline: step 0 the root exit-hint move; later steps the hint token
    (dynamic_hint, tie 0) or the root hint again; inactive survivors WAIT."""
    seq = np.full((horizon, 2), WAIT, np.int64)
    for i in (0, 1):
        if s.active[i]:
            seq[0, i] = exit_hint(s, i)
            seq[1:, i] = HINT if dynamic_hint else seq[0, i]
    return seq


# ----------------------------------------------------------------- sampler ---
def action_mask(s: EnvState, mask_bumps: bool = False) -> np.ndarray:
    """[2, 6] bool: actions worth sampling at the root. Inactive survivors only WAIT;
    SHOOT needs ammo (with 0 ammo it is just a WAIT). mask_bumps also removes moves off
    the grid, into a wall or onto the partner's tile (bump_mask)."""
    mask = np.ones((2, N_ACTIONS), bool)
    for i in (0, 1):
        if not s.active[i]:
            mask[i] = False
            mask[i, WAIT] = True
        else:
            if s.ammo[i] <= 0:
                mask[i, SHOOT] = False
            if mask_bumps:
                mask[i] &= bump_mask(s.surv_pos, s.active, s.walls, i)
    return mask


def _hint_rows(s: EnvState, mask: np.ndarray, p_hint: float) -> np.ndarray:
    """[2, 6]: p_hint on the root exit-hint direction, the rest uniform over the other
    allowed actions (uniform over all allowed ones if the hint is WAIT or not allowed)."""
    probs = np.zeros((2, N_ACTIONS))
    for i in (0, 1):
        allowed = mask[i].astype(float)
        hint = exit_hint(s, i)
        if s.active[i] and hint != WAIT and mask[i, hint] and allowed.sum() > 1:
            others = allowed.copy()
            others[hint] = 0.0
            probs[i] = (1.0 - p_hint) * others / others.sum()
            probs[i, hint] = p_hint
        else:
            probs[i] = allowed / allowed.sum()
    return probs


def sampling_mask(s: EnvState, horizon: int, dynamic_hint: bool = False, mask_bumps: bool = False) -> np.ndarray:
    """[H, 2, K] bool support of initial_probs (K = 7 with dynamic_hint: column HINT is the
    hint token). Step 0 uses the root mask (with bumps removed if mask_bumps); later steps
    use the plain mask, since the survivor's position there is not known when sampling."""
    k = N_ACTIONS + int(dynamic_hint)
    out = np.zeros((horizon, 2, k), bool)
    out[0, :, :N_ACTIONS] = action_mask(s, mask_bumps)
    out[1:, :, :N_ACTIONS] = action_mask(s)
    if dynamic_hint:
        out[1:, :, HINT] = np.asarray(s.active, bool)
    return out


def initial_probs(s: EnvState, horizon: int, p_hint: float, dynamic_hint: bool = False,
                  mask_bumps: bool = False) -> np.ndarray:
    """[H, 2, K] categoricals. Default (planner v1/v2): every step puts p_hint on the
    exit-hint direction measured at the root, the rest uniform over the other allowed actions.

    dynamic_hint: steps t >= 1 put p_hint on the hint token (resolved in the rollout from the
    survivor's current simulated position) and 1 - p_hint uniform over the allowed actions;
    step 0 keeps the root hint. mask_bumps: step 0 never samples a bumping move."""
    if not dynamic_hint and not mask_bumps:
        return np.broadcast_to(_hint_rows(s, action_mask(s), p_hint), (horizon, 2, N_ACTIONS)).copy()
    k = N_ACTIONS + int(dynamic_hint)
    probs = np.zeros((horizon, 2, k))
    probs[0, :, :N_ACTIONS] = _hint_rows(s, action_mask(s, mask_bumps), p_hint)
    if dynamic_hint:
        plain = action_mask(s).astype(float)
        for i in (0, 1):
            if s.active[i]:
                probs[1:, i, :N_ACTIONS] = (1.0 - p_hint) * plain[i] / plain[i].sum()
                probs[1:, i, HINT] = p_hint
            else:
                probs[1:, i, WAIT] = 1.0
    else:
        probs[1:, :, :N_ACTIONS] = _hint_rows(s, action_mask(s), p_hint)
    return probs


def sample_sequences(probs: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Draw n sequences [n, H, 2] from per-(step, survivor) categoricals probs[H, 2, 6]."""
    cdf = np.cumsum(probs, axis=-1)
    cdf[..., -1] = 1.0                                  # guard against rounding
    u = rng.random((n, *probs.shape[:2]))
    a = (cdf[None] <= u[..., None]).sum(-1)             # a zero-probability action is never picked
    return np.minimum(a, probs.shape[-1] - 1).astype(np.int64)


def refit_probs(probs: np.ndarray, elites: np.ndarray, mask: np.ndarray, smoothing: float) -> np.ndarray:
    """CEM update: mix the elite action frequencies with the old categoricals.

    new = smoothing * old + (1 - smoothing) * freq(elites), then re-mask and renormalize."""
    freq = np.zeros_like(probs)
    h = probs.shape[0]
    for i in (0, 1):
        for t in range(h):
            freq[t, i] = np.bincount(elites[:, t, i], minlength=probs.shape[-1])
    freq /= max(len(elites), 1)
    new = smoothing * probs + (1.0 - smoothing) * freq
    new = new * (mask if mask.ndim == 3 else mask[None])
    return new / new.sum(-1, keepdims=True)


# ------------------------------------------------------------------- agent ---
#: Frozen planner versions, selected with MPCAgent(preset=...) or --agent-kwargs "preset=v2".
#: v1 = the defaults (Exp 3 first result); v2 = v1 + reactive rollouts (adopted 2026-11-28);
#: v3 = v2 + dynamic_hint (adopted 2026-11-29 on val_large).
PLANNER_PRESETS: dict[str, dict] = {
    "v1": dict(n_samples=200, horizon=8, iters=1, n_futures=1, p_hint=0.5, gamma=0.98, leaf=True,
               leaf_dist_weight=0.5, dead_dist=None, leaf_cost=None, lam=0.0, reactive_shoot=False,
               dynamic_hint=False, mask_bumps=False),
    "v2": dict(n_samples=200, horizon=8, iters=1, n_futures=1, p_hint=0.5, gamma=0.98, leaf=True,
               leaf_dist_weight=0.5, dead_dist=None, leaf_cost=None, lam=0.0, reactive_shoot=True,
               dynamic_hint=False, mask_bumps=False),
    "v3": dict(n_samples=200, horizon=8, iters=1, n_futures=1, p_hint=0.5, gamma=0.98, leaf=True,
               leaf_dist_weight=0.5, dead_dist=None, leaf_cost=None, lam=0.0, reactive_shoot=True,
               dynamic_hint=True, mask_bumps=False),
}

class MPCAgent(Agent):
    """Centralized sampling-based MPC for both survivors (Exp 3; Exp 4/5 swap `dynamics`)."""

    name = "mpc"
    observes = "full state + dynamics model"

    def __init__(self, n_samples: int = 200, horizon: int = 8, iters: int = 1, elite_frac: float = 0.1,
                 p_hint: float = 0.5, gamma: float = 0.98, n_futures: int = 1, leaf: bool = True,
                 lam: float = 0.0, smoothing: float = 0.3, leaf_dist_weight: float = 0.5,
                 dead_dist: str | None = None, reactive_shoot: bool = False, leaf_cost: str | None = None,
                 dynamic_hint: bool = False, mask_bumps: bool = False, seed: int = 0,
                 dynamics: Dynamics | None = None, preset: str | None = None, beta: float = 0.0):
        if preset is not None:     # fill in the preset; an explicit, different, non-default value is an error
            if preset not in PLANNER_PRESETS:
                raise ValueError(f"unknown preset {preset!r}; choose from {sorted(PLANNER_PRESETS)}")
            import inspect
            given, defaults = locals(), inspect.signature(MPCAgent.__init__).parameters
            for k, v in PLANNER_PRESETS[preset].items():
                if given[k] != defaults[k].default and given[k] != v:
                    raise ValueError(f"{k}={given[k]!r} conflicts with preset {preset!r} ({k}={v!r})")
            n_samples, horizon, iters, n_futures = (PLANNER_PRESETS[preset][k] for k in
                                                    ("n_samples", "horizon", "iters", "n_futures"))
            p_hint, gamma, leaf, leaf_dist_weight = (PLANNER_PRESETS[preset][k] for k in
                                                     ("p_hint", "gamma", "leaf", "leaf_dist_weight"))
            dead_dist, leaf_cost, lam, reactive_shoot = (PLANNER_PRESETS[preset][k] for k in
                                                         ("dead_dist", "leaf_cost", "lam", "reactive_shoot"))
            dynamic_hint, mask_bumps = (PLANNER_PRESETS[preset][k] for k in ("dynamic_hint", "mask_bumps"))
        self.preset = preset
        self.n_samples, self.horizon, self.iters = int(n_samples), int(horizon), int(iters)
        self.elite_frac, self.p_hint, self.gamma = float(elite_frac), float(p_hint), float(gamma)
        self.n_futures, self.leaf, self.lam = int(n_futures), bool(leaf), float(lam)
        self.smoothing = float(smoothing)
        self.beta = float(beta)        # Exp 5 confidence shrinkage (0 = off, Exp 3/4 behaviour)
        self.leaf_dist_weight = float(leaf_dist_weight)   # spec value 0.5; tuned in Exp 3
        if dead_dist not in (None, "max"):
            raise ValueError(f"dead_dist must be None or 'max', got {dead_dist!r}")
        self.dead_dist = dead_dist                          # None = leaf v1, "max" = leaf v2
        self.reactive_shoot = bool(reactive_shoot)          # off = open-loop rollouts (planner v1)
        if leaf_cost not in (None, "astar"):
            raise ValueError(f"leaf_cost must be None or 'astar', got {leaf_cost!r}")
        if leaf_cost == "astar" and dead_dist != "max":
            raise ValueError('leaf_cost="astar" requires dead_dist="max"')
        self.leaf_cost = leaf_cost                          # None = BFS distance, "astar" = hazard cost
        self.dynamic_hint = bool(dynamic_hint)  # hint re-measured at every rollout step (hint tokens)
        self.mask_bumps = bool(mask_bumps)      # never sample/execute a root move that cannot move
        self.seed = int(seed)
        self.dynamics: Dynamics = dynamics or TrueSimDynamics()
        self.rng = np.random.default_rng(self.seed)
        self.paths: list[list[tuple[int, int]] | None] = [None, None]  # best plan, for scripts/watch.py
        self.last_score: float = 0.0

    @property
    def csv_extra(self) -> dict:
        """Planner settings recorded as extra CSV columns."""
        return {"preset": self.preset or "none", "N": self.n_samples, "H": self.horizon, "iters": self.iters, "lam": self.lam,
                "beta": self.beta, "p_hint": self.p_hint, "n_futures": self.n_futures, "leaf": int(self.leaf), "leaf_dist_weight": self.leaf_dist_weight,
                "dead_dist": self.dead_dist or "none", "reactive_shoot": int(self.reactive_shoot),
                "leaf_cost": self.leaf_cost or "bfs", "dynamic_hint": int(self.dynamic_hint),
                "mask_bumps": int(self.mask_bumps),
                "dynamics": getattr(self.dynamics, "name", type(self.dynamics).__name__)}

    def reset(self, seed: int | None = None) -> None:
        self.rng = np.random.default_rng(self.seed if seed is None else (self.seed, int(seed)))
        self.paths = [None, None]

    def _evaluate(self, env, seqs: np.ndarray, future_seeds: np.ndarray, exit_dist):
        """Average score of each sequence over the shared futures. Identical sequences are
        rolled out once (under common random numbers they give identical results)."""
        flat = seqs.reshape(len(seqs), -1)
        uniq, inv = np.unique(flat, axis=0, return_inverse=True)
        uniq = uniq.reshape(-1, *seqs.shape[1:])
        total = np.zeros(len(uniq))
        best_batch = None
        if self.beta:      # Exp 5 shrinkage: the exit-hint baseline is rolled out with the same future
            base = baseline_sequence(env.state, seqs.shape[1], self.dynamic_hint)
            rows = np.concatenate([uniq, base[None].astype(uniq.dtype)])
        else:
            rows = uniq
        for fs in future_seeds:
            if self.reactive_shoot:
                batch = self.dynamics.rollout(env, rows, np.full(len(rows), fs), reactive_shoot=True)
            else:
                batch = self.dynamics.rollout(env, rows, np.full(len(rows), fs))
            if self.beta:
                raw = score_rollouts(batch, exit_dist, self.gamma, self.leaf, 0.0, self.leaf_dist_weight,
                                     self.dead_dist, self.leaf_cost)
                u = batch.disagreement[:-1]
                total += shrink_scores(raw[:-1], u, float(raw[-1]), self.beta) - self.lam * u
            else:
                total += score_rollouts(batch, exit_dist, self.gamma, self.leaf, self.lam, self.leaf_dist_weight,
                                        self.dead_dist, self.leaf_cost)
            if best_batch is None:
                best_batch = batch
        return (total / len(future_seeds))[inv.reshape(-1)], best_batch, inv.reshape(-1)

    def act(self, obs, env) -> tuple[int, int]:
        s = env.state                                    # read only
        if self.dynamic_hint or self.mask_bumps:
            mask = sampling_mask(s, self.horizon, self.dynamic_hint, self.mask_bumps)
        else:
            mask = action_mask(s)                        # planner v1/v2 path, unchanged
        probs = initial_probs(s, self.horizon, self.p_hint, self.dynamic_hint, self.mask_bumps)
        future_seeds = self.rng.integers(2**31 - 1, size=self.n_futures)
        n_elite = max(1, int(round(self.elite_frac * self.n_samples)))
        best_seq, best_score, best_pos = None, -np.inf, None
        for it in range(self.iters):
            cats = sample_sequences(probs, self.n_samples, self.rng)
            seqs = cats
            if self.dynamic_hint:                        # category HINT -> token HINT + random tie
                seqs = cats.copy()
                hit = cats == HINT
                seqs[hit] = HINT + self.rng.integers(HINT_TIES, size=int(hit.sum()))
            scores, batch, inv = self._evaluate(env, seqs, future_seeds, s.exit_dist)
            k = int(np.argmax(scores))
            if scores[k] > best_score:
                best_seq, best_score = seqs[k], float(scores[k])
                best_pos = None if batch.pos is None else batch.pos[inv[k]]
            if it + 1 < self.iters:
                elites = cats[np.argsort(-scores, kind="stable")[:n_elite]]
                probs = refit_probs(probs, elites, mask, self.smoothing)
        self.last_score = best_score
        self._set_paths(s, best_seq, best_pos)
        root = (int(best_seq[0, 0]), int(best_seq[0, 1]))
        if self.reactive_shoot:            # execute what the rollouts simulated at t = 0
            root = reactive_actions(s, env.config, root)
        return root

    def _set_paths(self, s: EnvState, seq, pos) -> None:
        self.paths = [None, None]
        if pos is None:
            return
        for i in (0, 1):
            if s.active[i]:
                pts = [tuple(int(x) for x in s.surv_pos[i])]
                for p in pos[:, i]:
                    q = (int(p[0]), int(p[1]))
                    if q != pts[-1]:
                        pts.append(q)
                self.paths[i] = pts
