"""LearnedDynamics: the Exp 4 / 5 backend for the one MPC planner (agents/mpc_planner.py).

    dyn = LearnedDynamics(["checkpoints/world_model/d_m0.pt", ".../d_m1.pt", ".../d_m2.pt"])
    agent = MPCAgent(..., dynamics=dyn)

Implements the Dynamics protocol (docs/interfaces.md §7b) and returns a RolloutBatch:
- One batched forward pass per rollout step for all N sequences (torch, GPU if available).
- Fairness: reads env.state and env.config at the root only (like any planner). Never calls
  env.clone(), get_state() or reseed_dynamics(), and never mutates the live env. Walls and
  the exit-distance field are static per map, so they come from the root state and are reused
  for every imagined state (hint tokens, reactive shot).
- Planner rules run on the predicted (Model D) or decoded (Model S) state, as batched torch
  versions of mpc_planner.hint_move / resolve_hints / zombie_in_line / reactive_actions
  (tested for identical decisions in tests/test_world_model.py).
- Common random numbers: the model's uniforms come from a generator seeded by the row's
  seed, so rows with the same seed share the same noise and the same actions give the same
  result.
- Reward (reward="events", default): each imagined step's reward and termination come from the
  game's own rule, env.rewards.step_outcome (the function the simulator uses), applied to the
  previous and the predicted next state with the events rebuilt from them (events_from_states:
  damage, kills, pickups); truncation is t >= max_steps. reward="learned" uses the model's reward
  and termination heads instead (ablation). Kill rule: an imagined kill needs a survivor that fires
  (at most one per shooter). zombie_rule (Model S decoding, default on): the next zombie count is
  the previous count minus those kills, kept as the highest-logit cells (Model S's decoder made
  zombies vanish: 77% of its imagined kills had no shot). Deviation from STORM, which learns its reward: the
  learned reward head's errors (noisy quiet steps, deaths under-predicted by ~3 points) were
  exploited by the argmax over 200 sequences (go/no-go on val: 6% both escape, 2026-11-29).
- Exp 4 rolls out with ensemble member 0 only (members="0"); disagreement[N] is still filled
  for Exp 5 (lam > 0 or beta > 0 in the planner). dis_measure="jsd" (default, Exp 5): the
  discounted sum over steps of gamma^t * u_t / dis_scale, where u_t is the generalized
  Jensen-Shannon divergence of the members' categorical heads on the same imagined state
  (world_model/uncertainty.py) and dis_scale normalises it (median over held-out root states, so
  lam is in score units per "typical" disagreement). dis_measure="variance": the Exp 4 measure,
  the undiscounted sum of the across-member variance of the predicted next-state probabilities
  (as in experiments/eval_world_model.py).
  members="all" rolls out the mean prediction of all members instead (ablation): each member
  steps from the same state and the next state is the member-0 sample, with reward and
  termination averaged.
"""
from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np
import torch

from env.config import SHOOT, WAIT

from .models import load_checkpoint
from .tensors import TState, from_envstates
from .uncertainty import step_disagreement

HINT = 6            # mpc_planner.HINT (kept equal by a test; importing agents here would be circular)
BIG = 1 << 30
_DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))


# ------------------------------------------------------- batched planner rules ---
def hint_moves_t(pos: torch.Tensor, active: torch.Tensor, walls: torch.Tensor, exit_dist: torch.Tensor,
                 tie: torch.Tensor) -> torch.Tensor:
    """Batched mpc_planner.hint_move. pos [N,2,2], active [N,2], walls/exit_dist [H,W] (static),
    tie [N,2] -> move [N,2]: among the neighbours with the lowest exit_dist (if lower than here),
    the tie % n-th in the order UP, DOWN, LEFT, RIGHT; WAIT if none or inactive."""
    h, w = walls.shape
    r, c = pos[..., 0], pos[..., 1]
    d0 = exit_dist[r.clamp(0, h - 1), c.clamp(0, w - 1)]
    nds = []
    for dr, dc in _DIRS:
        nr, nc = r + dr, c + dc
        inside = (nr >= 0) & (nr < h) & (nc >= 0) & (nc < w)
        rr, cc = nr.clamp(0, h - 1), nc.clamp(0, w - 1)
        ok = inside & ~walls[rr, cc]
        nds.append(torch.where(ok, exit_dist[rr, cc], torch.full_like(d0, BIG)))
    nd = torch.stack(nds, -1)                                   # [N, 2, 4]
    m = nd.min(-1).values
    cand = (nd == m[..., None]) & (m < d0)[..., None]
    n = cand.sum(-1)
    k = tie % n.clamp(min=1)
    rank = cand.long().cumsum(-1) - 1
    pick = (cand & (rank == k[..., None])).float().argmax(-1)
    return torch.where((n > 0) & active, pick, torch.full_like(pick, WAIT))


def resolve_hints_t(a: torch.Tensor, ts: TState, walls, exit_dist) -> torch.Tensor:
    """Replace hint tokens (>= HINT) in joint actions a [N,2] by hint_moves_t at the current positions."""
    tok = a >= HINT
    if not bool(tok.any()):
        return a
    mv = hint_moves_t(ts.surv_pos, ts.active, walls, exit_dist, (a - HINT).clamp(min=0))
    return torch.where(tok, mv, a)


def zombie_in_line_t(ts: TState, walls: torch.Tensor, shoot_range: int, cover_fire: bool) -> torch.Tensor:
    """Batched mpc_planner.zombie_in_line for both survivors -> [N, 2] bool. All 4 lines x range
    cells are gathered at once; a wall or the edge blocks the rest of its line (cumulative max)."""
    h, w = walls.shape
    dev = walls.device
    n = ts.B
    reach = shoot_range + int(cover_fire)
    d = torch.arange(1, reach + 1, device=dev)
    offs = torch.tensor(_DIRS, device=dev)[:, None, :] * d[None, :, None]       # [4, R, 2]
    cells = ts.surv_pos[:, :, None, None, :] + offs                            # [N, 2, 4, R, 2]
    r, c = cells[..., 0], cells[..., 1]
    inside = (r >= 0) & (r < h) & (c >= 0) & (c < w)
    rr, cc = r.clamp(0, h - 1), c.clamp(0, w - 1)
    blocked = (~inside | walls[rr, cc]).long().cummax(-1).values.bool()
    zocc = ts.zombie_occ()
    ar = torch.arange(n, device=dev).view(n, 1, 1, 1)
    z = zocc[ar, rr, cc]
    rng_i = torch.full((n, 2), shoot_range, device=dev)
    if cover_fire:
        near = (ts.surv_pos[:, 1] - ts.surv_pos[:, 0]).abs().sum(-1) <= 2
        rng_i = rng_i + (ts.active.flip(1) & near[:, None]).long()             # partner j = 1 - i active
    within = d.view(1, 1, 1, -1) <= rng_i[:, :, None, None]
    return (~blocked & within & z).flatten(2).any(-1)


def reactive_actions_t(ts: TState, a: torch.Tensor, walls, shoot_range: int, cover_fire: bool) -> torch.Tensor:
    """Batched mpc_planner.reactive_actions: active survivor with ammo and a zombie in line SHOOTs."""
    shoot = ts.active & (ts.ammo > 0) & zombie_in_line_t(ts, walls, shoot_range, cover_fire)
    return torch.where(shoot, torch.full_like(a, SHOOT), a)


# ------------------------------------------------- reward from predicted events ---
def events_from_states(prev: TState, nxt: TState, cfg, actions: torch.Tensor | None = None):
    """Rebuild this step's events from two consecutive states, following the simulator's rules
    (docs/interfaces.md §4): pickups = items at t under the next cell of a survivor active at t;
    healing = medkit +medkit_heal (capped), partner too with coop_medkit if within 1, in survivor
    order; damage = hp after healing - hp at t+1 (survivors active at t); kills = drop in the alive
    zombie count (zombies only die from shots). -> (damage, kills, pickups), float64 [N]."""
    h, w = prev.HW
    act = prev.active
    idx = (nxt.surv_pos[..., 0] * w + nxt.surv_pos[..., 1]).clamp(0, h * w - 1)
    med = prev.medkit.flatten(1).gather(1, idx) & act
    amm = prev.ammo_map.flatten(1).gather(1, idx) & act
    pickups = med.sum(1) + amm.sum(1)
    hp = prev.hp.clone()
    for i in (0, 1):
        j = 1 - i
        healed = torch.clamp(hp[:, i] + cfg.medkit_heal, max=cfg.max_health)
        hp[:, i] = torch.where(med[:, i], healed, hp[:, i])
        if cfg.coop_medkit:
            near = (nxt.surv_pos[:, j] - nxt.surv_pos[:, i]).abs().sum(-1) <= 1
            healed_j = torch.clamp(hp[:, j] + cfg.medkit_heal, max=cfg.max_health)
            hp[:, j] = torch.where(med[:, i] & act[:, j] & near, healed_j, hp[:, j])
    damage = ((hp - nxt.hp).clamp(min=0) * act).sum(1)
    kills = (prev.zombie_alive.sum(1) - nxt.zombie_alive.sum(1)).clamp(min=0)
    if actions is not None:     # kill rule: at most one kill per survivor that fires (active, SHOOT, ammo)
        from .models import shooters
        kills = torch.minimum(kills, shooters(prev, actions))
    return damage.double(), kills.double(), pickups.double()


def event_reward(prev: TState, nxt: TState, cfg, actions: torch.Tensor | None = None):
    """Reward and termination of an imagined step with the game's own rule (env.rewards.step_outcome).
    With the executed actions, kills are capped by the number of survivors that fired (kill rule)."""
    from env.rewards import step_outcome
    damage, kills, pickups = events_from_states(prev, nxt, cfg, actions)
    reward, terminated, *_ = step_outcome(cfg, prev.active, nxt.hp, nxt.evac, damage, kills, pickups)
    return reward, terminated


# ---------------------------------------------------------------- helpers ---
def _select(mask: torch.Tensor, a, b):
    """Row-wise where(mask, a, b) for tensors or TStates (mask [N] bool)."""
    if a is None:
        return None
    if isinstance(a, TState):
        return TState(**{k: _select(mask, getattr(a, k), getattr(b, k)) for k in a.__dataclass_fields__})
    m = mask.view(-1, *([1] * (a.dim() - 1)))
    return torch.where(m, a, b)


def _cat(states: list) -> TState:
    """Concatenate TStates along the batch dimension."""
    if len(states) == 1:
        return states[0]
    return TState(**{k: torch.cat([getattr(x, k) for x in states]) for k in states[0].__dataclass_fields__})


def disagreement_t(margs: list[dict]) -> torch.Tensor:
    """[N] across-member variance of the predicted next-state probabilities (same definition
    as experiments/eval_world_model.disagreement_stats)."""
    st = {k: torch.stack([m[k] for m in margs]).float() for k in margs[0]}
    var = {k: v.var(0, unbiased=False) for k, v in st.items()}
    return (var["pos"].sum((1, 2, 3)) + var["zocc"].sum((1, 2)) + var["infection"].sum((1, 2))
            + var["hp"].sum(1) + var["reward"] / 25.0 + var["term"])


def default_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------- backend ---
class LearnedDynamics:
    """Dynamics protocol backed by a learned world model (Model D or Model S)."""

    def __init__(self, checkpoints, members: str = "0", head: str = "stochastic", device=None,
                 compute_disagreement: bool = True, reward: str = "events", zombie_rule: bool = True,
                 dis_measure: str = "jsd", dis_gamma: float = 0.98, dis_scale: float = 1.0):
        if isinstance(checkpoints, (str, Path)):
            checkpoints = [checkpoints]
        members = str(members)
        if members not in ("all", "trajectory-sample") and not members.isdigit():
            raise ValueError("members must be a member index ('0', '1', ...), 'all' or 'trajectory-sample'")
        if head not in ("stochastic", "deterministic"):
            raise ValueError("head must be 'stochastic' or 'deterministic'")
        if reward not in ("events", "learned"):
            raise ValueError("reward must be 'events' or 'learned'")
        self.reward = reward
        if dis_measure not in ("jsd", "variance"):
            raise ValueError("dis_measure must be 'jsd' or 'variance'")
        if not dis_scale > 0:
            raise ValueError("dis_scale must be > 0")
        self.dis_measure, self.dis_gamma, self.dis_scale = dis_measure, float(dis_gamma), float(dis_scale)
        # zombie-count rule (Model S decoding): zombies only leave the board when shot
        self.zombie_rule = zombie_rule
        self.device = torch.device(device) if device else default_device()
        # cudnn.benchmark stays off: batch sizes change every decision (de-duplicated sequences,
        # trajectory-sample groups), and re-tuning for every new shape cost seconds per decision
        self.models, self.ckpts = [], []
        for p in checkpoints:
            m, ck = load_checkpoint(p, self.device)
            self.models.append(m)
            self.ckpts.append(str(p))
        if members.isdigit() and int(members) >= len(self.models):
            raise ValueError(f"members={members} but only {len(self.models)} checkpoints were given")
        kinds = {m.kind for m in self.models}
        if len(kinds) != 1:
            raise ValueError("all members must be the same model kind")
        self.kind = kinds.pop()
        self.members, self.head = members, head
        self.stochastic = head == "stochastic"
        self.compute_disagreement = compute_disagreement and len(self.models) > 1
        self.name = f"learned_{self.kind}"
        self._static_key, self._static = None, None

    def _statics(self, s):
        key = id(s.walls)                      # walls / exit_dist objects are shared for a whole episode
        if key != self._static_key:
            self._static_key = key
            self._static = (torch.as_tensor(s.walls, dtype=torch.bool, device=self.device),
                            torch.as_tensor(s.exit_dist, dtype=torch.long, device=self.device))
        return self._static

    def _noise(self, model, ts: TState, seeds: np.ndarray, steps: int) -> list[dict]:
        """Per-step uniforms; rows with the same seed get the same values (common random numbers)."""
        shapes = model.noise_shapes(ts)
        uniq, inv = np.unique(np.asarray(seeds, np.int64), return_inverse=True)
        tables = {k: [] for k in shapes}
        for sd in uniq:
            g = torch.Generator().manual_seed(int(sd) % (2 ** 63))
            for k, shp in shapes.items():
                tables[k].append(torch.rand((steps, *shp), generator=g))
        inv_t = torch.as_tensor(inv, device=self.device)
        stacked = {k: torch.stack(v).to(self.device) for k, v in tables.items()}   # [U, steps, *shape]
        return [{k: v[inv_t, t] for k, v in stacked.items()} for t in range(steps)]

    @torch.no_grad()
    def rollout(self, env, sequences: np.ndarray, seeds: np.ndarray, reactive_shoot: bool = False):
        from agents.mpc_planner import RolloutBatch      # local import: agents imports this module lazily
        s_root, cfg = env.state, env.config               # root read only (fairness rule)
        sequences, seeds = np.asarray(sequences), np.asarray(seeds)
        n, h = sequences.shape[:2]
        groups = self._member_groups(sequences, seeds)
        parts, traces = {}, []
        for k, rows in groups:
            res = self._rollout_member(k, s_root, cfg, sequences[rows], seeds[rows], reactive_shoot)
            traces.append((rows, res.pop("trace")))
            parts[k] = (rows, res)
        out = {f: np.zeros((n, *v.shape[1:]), v.dtype) for f, v in next(iter(parts.values()))[1].items()}
        for rows, res in parts.values():
            for f, v in res.items():
                out[f][rows] = v
        if self.compute_disagreement and self.dis_measure == "jsd":
            out["dis"] = self._jsd_pass(traces, n, h, cfg)
        return RolloutBatch(rewards=out["rewards"], dones=out["dones"], final_pos=out["final_pos"],
                            final_hp=out["final_hp"], final_evacuated=out["final_evac"], final_done=out["final_done"],
                            disagreement=out["dis"], pos=out["pos"])

    def _jsd_pass(self, traces, n: int, h: int, cfg) -> np.ndarray:
        """The JSD disagreement for all rows at once: per step, the (state, action, sampled next state)
        of every member group are concatenated and each member runs once on all N rows (instead of
        once per group). Rows that had already ended contribute 0. Rollouts are not affected."""
        order = np.concatenate([rows for rows, _ in traces])
        total = torch.zeros(n, device=self.device)
        for t in range(h):
            steps = [tr[t] for _, tr in traces]
            live = torch.cat([st[3] for st in steps])
            if not bool(live.any()):
                continue
            ts = _cat([st[0] for st in steps])
            a = torch.cat([st[1] for st in steps])
            s1 = _cat([st[2] for st in steps])
            d = step_disagreement(self.models, ts, a, cfg, s1) * (self.dis_gamma ** t / self.dis_scale)
            total = total + torch.where(live, d, torch.zeros_like(d))
        out = np.zeros(n)
        out[order] = total.cpu().numpy().astype(np.float64)
        return out

    def _member_groups(self, sequences: np.ndarray, seeds: np.ndarray) -> list[tuple[int, np.ndarray]]:
        """Which member rolls out which rows. "trajectory-sample": a member per row from a hash of
        (seed, the row's actions), so identical rows under the same seed get the same member (common
        random numbers stay valid) while different sequences sample members independently."""
        n = len(sequences)
        if self.members == "trajectory-sample" and len(self.models) > 1:
            flat = np.ascontiguousarray(sequences.reshape(n, -1).astype(np.int64))
            # stable across processes (Python's hash() of bytes is randomized per process)
            keys = [zlib.crc32(row.tobytes(), int(sd) & 0xFFFFFFFF) for sd, row in zip(seeds, flat)]
            member = np.array([int(np.random.default_rng(k).integers(len(self.models))) for k in keys])
            return [(k, np.flatnonzero(member == k)) for k in range(len(self.models)) if (member == k).any()]
        k = 0 if self.members in ("all", "trajectory-sample") else int(self.members)
        return [(k, np.arange(n))]

    def _rollout_member(self, k: int, s_root, cfg, sequences: np.ndarray, seeds: np.ndarray,
                        reactive_shoot: bool) -> dict:
        n, h = sequences.shape[:2]
        walls, exit_dist = self._statics(s_root)
        ts = from_envstates([s_root], self.device).repeat(n)
        seq = torch.as_tensor(sequences, dtype=torch.long, device=self.device)
        m0 = self.models[k]
        noise = self._noise(m0, ts, seeds, h + 1)
        carry = m0.init_carry(ts, noise[h], self.stochastic, cfg=cfg)
        rewards = torch.zeros(n, h, device=self.device)
        dones = torch.zeros(n, h, dtype=torch.bool, device=self.device)
        pos = torch.zeros(n, h, 2, 2, dtype=torch.long, device=self.device)
        done = torch.zeros(n, dtype=torch.bool, device=self.device)
        dis = torch.zeros(n, device=self.device)
        trace = []
        for t in range(h):
            a = resolve_hints_t(seq[:, t], ts, walls, exit_dist)
            if reactive_shoot:
                a = reactive_actions_t(ts, a, walls, cfg.shoot_range, cfg.cover_fire)
            s1, carry1, r, term = m0.step(ts, carry, a, noise[t], self.stochastic, cfg=cfg,
                                          zombie_rule=self.zombie_rule)
            if self.members == "all" and len(self.models) > 1:
                rs, terms = [r], [term.float()]
                for m in self.models[1:]:
                    c_m = m.init_carry(ts, noise[t], False, cfg=cfg)
                    _, _, r_m, term_m = m.step(ts, c_m, a, noise[t], self.stochastic, cfg=cfg)
                    rs.append(r_m)
                    terms.append(term_m.float())
                r = torch.stack(rs).mean(0)
                term = torch.stack(terms).mean(0) > 0.5
            if self.reward == "events":            # game reward rule on the predicted state (default)
                r, term = event_reward(ts, s1, cfg, a)
                r = r.float()
            if self.compute_disagreement and self.dis_measure == "jsd":
                trace.append((ts, a, s1, ~done))      # the JSD pass runs once over all groups (_jsd_pass)
            elif self.compute_disagreement:
                d = disagreement_t([m.marginals(ts, a, cfg) for m in self.models])
                dis = dis + torch.where(done, torch.zeros_like(d), d)
            trunc = s1.t >= cfg.max_steps
            live = ~done
            rewards[:, t] = torch.where(live, r, torch.zeros_like(r))
            ts = _select(live, s1, ts)                   # rows that already ended keep their last state
            carry = _select(live, carry1, carry) if carry is not None else None
            done = done | (live & (term | trunc))
            dones[:, t] = done
            pos[:, t] = ts.surv_pos
        cpu = lambda x: x.cpu().numpy()
        return {"rewards": cpu(rewards).astype(np.float64), "dones": cpu(dones),
                "final_pos": cpu(ts.surv_pos).astype(np.int64), "final_hp": cpu(ts.hp).astype(np.int64),
                "final_evac": cpu(ts.evac), "final_done": cpu(done), "dis": cpu(dis).astype(np.float64),
                "pos": cpu(pos).astype(np.int64), "trace": trace}

    @torch.no_grad()
    def predict_next(self, env, action) -> TState:
        """One-step prediction of member 0 from the live state for a concrete joint action (demo log)."""
        s_root, cfg = env.state, env.config
        ts = from_envstates([s_root], self.device)
        a = torch.as_tensor([list(action)], dtype=torch.long, device=self.device)
        noise = self._noise(self.models[0], ts, np.array([0]), 2)
        carry = self.models[0].init_carry(ts, noise[1], self.stochastic, cfg=cfg)
        s1, _, r, term = self.models[0].step(ts, carry, a, noise[0], self.stochastic, cfg=cfg)
        return s1
