"""Tests for the sampling-based MPC planner (Exp 3) and the parallel benchmark runner."""
import numpy as np
import pytest

from agents import MPCAgent, RandomAgent, make_agent
from agents.mpc_planner import (
    RolloutBatch, TrueSimDynamics, action_mask, initial_probs, leaf_value, refit_probs,
    sample_sequences, score_rollouts,
)
from env import DEFAULT_CONFIG, SHOOT, WAIT, EnvState, OutbreakEnv
from env.state_encoding import exit_hint
from experiments.harness import evaluate
from experiments.run_benchmark import parse_kwargs, run
from experiments.seeds import VAL

SMALL = dict(n_samples=24, horizon=4)


def _states_equal(a: EnvState, b: EnvState) -> bool:
    arrays = ("infection", "medkits", "ammo_crates", "surv_pos", "health", "ammo", "evacuated",
              "zombie_pos", "zombie_alive")
    return (all(np.array_equal(getattr(a, k), getattr(b, k)) for k in arrays)
            and (a.gate_open, a.t, a.done) == (b.gate_open, b.t, b.done))


# ------------------------------------------------------------ determinism ---
def test_same_seed_same_actions():
    def play(seed):
        env = OutbreakEnv(DEFAULT_CONFIG)
        obs, _ = env.reset(seed=VAL[0])
        agent = MPCAgent(seed=seed, **SMALL)
        agent.reset(VAL[0])
        actions, done = [], False
        while not done and len(actions) < 30:
            a = agent.act(obs, env)
            actions.append(a)
            obs, _, term, trunc, _ = env.step(a)
            done = term or trunc
        return actions

    assert play(0) == play(0)


def test_act_leaves_live_env_unchanged():
    env = OutbreakEnv(DEFAULT_CONFIG)
    obs, _ = env.reset(seed=VAL[1])
    for _ in range(3):
        obs, *_ = env.step((WAIT, WAIT))
    before = env.get_state()
    agent = MPCAgent(iters=2, n_futures=2, **SMALL)
    agent.reset(VAL[1])
    agent.act(obs, env)
    after = env.get_state()
    assert _states_equal(before, after)
    assert before.rng_state == after.rng_state
    # the live env still continues exactly as an untouched copy would
    twin = OutbreakEnv(DEFAULT_CONFIG)
    twin.reset(seed=VAL[1])
    twin.set_state(before)
    r1 = env.step((WAIT, WAIT))[1]
    r2 = twin.step((WAIT, WAIT))[1]
    assert r1 == r2 and _states_equal(env.state, twin.state)


# ---------------------------------------------------------------- sampler ---
def _quiet_state(**kw):
    s = EnvState.empty(DEFAULT_CONFIG.grid_size, DEFAULT_CONFIG.max_zombies)
    for k, v in kw.items():
        setattr(s, k, v)
    return s


def test_sampler_no_shoot_without_ammo_and_inactive_waits():
    s = _quiet_state(ammo=np.array([0, 2]), evacuated=np.array([False, True]))
    mask = action_mask(s)
    assert not mask[0, SHOOT] and mask[0, :5].all()
    assert mask[1].tolist() == [False, False, False, False, True, False]
    probs = initial_probs(s, horizon=5, p_hint=0.5)
    assert probs.shape == (5, 2, 6)
    np.testing.assert_allclose(probs.sum(-1), 1.0)
    seqs = sample_sequences(probs, 500, np.random.default_rng(0))
    assert seqs.shape == (500, 5, 2) and seqs.dtype == np.int64
    assert not (seqs[:, :, 0] == SHOOT).any()
    assert (seqs[:, :, 1] == WAIT).all()


def test_sampler_hint_gets_p_hint():
    s = _quiet_state()
    probs = initial_probs(s, horizon=3, p_hint=0.7)
    for i in (0, 1):
        h = exit_hint(s, i)
        assert h < 4 and np.allclose(probs[:, i, h], 0.7)
        others = np.delete(probs[0, i], h)
        np.testing.assert_allclose(others, 0.3 / 5)


def test_dead_survivor_waits():
    s = _quiet_state(health=np.array([0, 5]))
    probs = initial_probs(s, horizon=2, p_hint=0.5)
    assert (probs[:, 0, WAIT] == 1.0).all()


def test_refit_moves_toward_elites():
    """Toy problem: score = number of RIGHT actions by survivor 0. CEM should shift mass to RIGHT."""
    rng = np.random.default_rng(0)
    mask = np.ones((2, 6), bool)
    probs = np.full((4, 2, 6), 1 / 6)
    for _ in range(3):
        seqs = sample_sequences(probs, 200, rng)
        score = (seqs[:, :, 0] == 3).sum(1)
        elites = seqs[np.argsort(-score, kind="stable")[:20]]
        new = refit_probs(probs, elites, mask, smoothing=0.3)
        assert (new[:, 0, 3] > probs[:, 0, 3]).all()
        probs = new
    assert (probs[:, 0, 3] > 0.8).all()
    np.testing.assert_allclose(probs.sum(-1), 1.0)


def test_refit_keeps_mask():
    mask = np.ones((2, 6), bool)
    mask[0, SHOOT] = False
    probs = np.full((2, 2, 6), 1 / 6)
    probs[:, 0, SHOOT] = 0
    probs[:, 0] /= probs[:, 0].sum(-1, keepdims=True)
    elites = np.full((5, 2, 2), SHOOT)  # nonsense elites can't revive a masked action
    elites[:, :, 0] = 1
    new = refit_probs(probs, elites, mask, 0.3)
    assert (new[:, 0, SHOOT] == 0).all()


# ---------------------------------------------------------------- scoring ---
def _batch(rewards, final_pos, hp, evac, done, dis=None):
    rewards = np.asarray(rewards, float)
    n = len(rewards)
    return RolloutBatch(rewards, np.zeros_like(rewards, bool), np.asarray(final_pos), np.asarray(hp),
                        np.asarray(evac, bool), np.asarray(done, bool),
                        np.zeros(n) if dis is None else np.asarray(dis, float))


def test_leaf_value_evacuated_and_dead():
    exit_dist = np.arange(64).reshape(8, 8)  # distance of (r, c) = 8r + c
    b = _batch([[0.0]] * 3,
               final_pos=[[[0, 2], [0, 3]], [[0, 2], [0, 3]], [[0, 2], [0, 3]]],
               hp=[[5, 4], [5, 4], [0, 4]],
               evac=[[False, False], [True, False], [False, False]],
               done=[False] * 3)
    v = leaf_value(b, exit_dist)
    assert v[0] == pytest.approx(-0.5 * (2 + 3) + 2 * 9)
    assert v[1] == pytest.approx(-0.5 * 3 + 2 * 9)   # evacuated: d = 0
    assert v[2] == pytest.approx(-0.5 * 3 + 2 * 4)   # dead: no distance, hp 0
    w = leaf_value(b, exit_dist, dist_weight=3.0)
    assert w[0] == pytest.approx(-3.0 * (2 + 3) + 2 * 9)


def test_score_discount_leaf_and_penalty():
    exit_dist = np.ones((8, 8), int)
    b = _batch([[1.0, 1.0], [1.0, 1.0]], final_pos=[[[0, 0], [0, 0]]] * 2, hp=[[1, 1]] * 2,
               evac=[[False, False]] * 2, done=[False, True], dis=[0.5, 0.5])
    s = score_rollouts(b, exit_dist, gamma=0.5, leaf=True, lam=2.0)
    leaf = -0.5 * 2 + 2 * 2
    assert s[0] == pytest.approx(1.5 + leaf - 1.0)
    assert s[1] == pytest.approx(1.5 - 1.0)          # finished rollouts get no leaf
    s = score_rollouts(b, exit_dist, gamma=0.5, leaf=False, lam=0.0)
    np.testing.assert_allclose(s, [1.5, 1.5])


def test_true_sim_rollout_shapes_and_crn():
    env = OutbreakEnv(DEFAULT_CONFIG)
    env.reset(seed=VAL[3])
    seqs = sample_sequences(np.full((5, 2, 6), 1 / 6), 6, np.random.default_rng(1))
    seqs[3] = seqs[0]
    b = TrueSimDynamics().rollout(env, seqs, np.full(6, 7))
    assert b.rewards.shape == (6, 5) and b.final_pos.shape == (6, 2, 2) and b.final_hp.shape == (6, 2)
    assert b.final_evacuated.shape == (6, 2) and b.final_done.shape == (6,) and b.disagreement.shape == (6,)
    assert np.array_equal(b.rewards[0], b.rewards[3])  # same actions + same seed -> same future
    assert (b.disagreement == 0).all()


# ------------------------------------------------------------ smoke + runner ---
def test_mpc_beats_random_quickly():
    seeds = VAL[:5]
    mpc = evaluate(MPCAgent(n_samples=30, horizon=5), DEFAULT_CONFIG, seeds)
    rnd = evaluate(RandomAgent(seed=0), DEFAULT_CONFIG, seeds)
    assert np.mean([r["return"] for r in mpc]) > np.mean([r["return"] for r in rnd])
    assert sum(r["success"] + r["partial"] for r in mpc) > sum(r["success"] + r["partial"] for r in rnd)


def test_parse_kwargs():
    assert parse_kwargs("n_samples=200,leaf=false,p_hint=0.5,name=x") == \
        {"n_samples": 200, "leaf": False, "p_hint": 0.5, "name": "x"}
    assert parse_kwargs("") == {}


def test_workers_match_serial():
    kw = {"seed": 0, "n_samples": 16, "horizon": 3}
    seeds = VAL[:6]
    one = run("mpc", kw, "default", seeds, workers=1)
    two = run("mpc", kw, "default", seeds, workers=2)
    skip = {"ms_per_decision", "workers"}
    strip = lambda rows: [{k: v for k, v in r.items() if k not in skip} for r in rows]  # noqa: E731
    assert [r["seed"] for r in two] == seeds
    assert strip(one) == strip(two)
    assert one[0]["N"] == 16 and one[0]["H"] == 3 and two[0]["workers"] == 2


def test_make_agent_mpc():
    assert isinstance(make_agent("mpc", n_samples=10), MPCAgent)


# ------------------------------------------------- leaf v2: dead_dist="max" ---
def _v1_leaf(b, exit_dist, w):
    """Reference copy of leaf v1 (dead survivors excluded from distance) for the regression test."""
    r, c = b.final_pos[..., 0], b.final_pos[..., 1]
    d = exit_dist[r, c].astype(float)
    d[b.final_evacuated | (b.final_hp <= 0)] = 0.0
    return -w * d.sum(1) + 2.0 * np.clip(b.final_hp, 0, None).sum(1)


def test_dead_dist_none_matches_v1():
    rng = np.random.default_rng(3)
    exit_dist = rng.integers(0, 15, (8, 8))
    n = 50
    b = _batch(rng.normal(size=(n, 4)), final_pos=rng.integers(0, 8, (n, 2, 2)), hp=rng.integers(0, 6, (n, 2)),
               evac=rng.random((n, 2)) < 0.2, done=rng.random(n) < 0.3)
    for w in (0.5, 1.5, 3.0):
        np.testing.assert_allclose(leaf_value(b, exit_dist, w), _v1_leaf(b, exit_dist, w))
        np.testing.assert_allclose(leaf_value(b, exit_dist, w, dead_dist=None), _v1_leaf(b, exit_dist, w))
        v1 = np.where(b.final_done, 0.0, _v1_leaf(b, exit_dist, w)) + (b.rewards * 0.98 ** np.arange(4)).sum(1)
        np.testing.assert_allclose(score_rollouts(b, exit_dist, 0.98, True, 0.0, w), v1)
    assert MPCAgent().dead_dist is None and MPCAgent().csv_extra["dead_dist"] == "none"


def test_dead_dist_max_cases():
    from env.map_gen import INF
    exit_dist = np.arange(64).reshape(8, 8)
    exit_dist[7, 7] = INF                                   # unreachable tile: ignored by "max"
    dmax = 62
    b = _batch([[0.0]] * 4,
               final_pos=[[[0, 2], [0, 3]]] * 4,
               hp=[[3, 4], [0, 4], [3, 4], [0, 0]],
               evac=[[False, False], [False, False], [True, False], [False, False]],
               done=[False] * 4)
    v = leaf_value(b, exit_dist, 1.5, dead_dist="max")
    assert v[0] == pytest.approx(-1.5 * (2 + 3) + 2 * 7)       # both alive
    assert v[1] == pytest.approx(-1.5 * (dmax + 3) + 2 * 4)    # dead: max distance, hp 0
    assert v[2] == pytest.approx(-1.5 * 3 + 2 * 7)             # evacuated: d = 0
    assert v[3] == pytest.approx(-1.5 * 2 * dmax)              # both dead
    with pytest.raises(ValueError):
        leaf_value(b, exit_dist, 1.5, dead_dist="far")
    with pytest.raises(ValueError):
        MPCAgent(dead_dist="far")


@pytest.mark.parametrize("w", [0.5, 1.5, 3.0])
def test_dead_never_beats_alive_with_max(w):
    """Same position and partner: a dead survivor (hp 0) never scores above a live one (hp >= 1)."""
    rng = np.random.default_rng(int(w * 10))
    exit_dist = rng.integers(0, 14, (8, 8))
    for _ in range(200):
        pos = rng.integers(0, 8, (2, 2))
        partner_hp = int(rng.integers(0, 6))
        partner_evac = bool(rng.random() < 0.3)
        alive_hp = int(rng.integers(1, 6))
        b = _batch([[0.0]] * 2, final_pos=[pos, pos], hp=[[alive_hp, partner_hp], [0, partner_hp]],
                   evac=[[False, partner_evac]] * 2, done=[False, False])
        alive, dead = leaf_value(b, exit_dist, w, dead_dist="max")
        assert alive > dead


# ------------------------------------------------------ reactive rollouts ---
def _sniper_env(ammo=1):
    """Survivor 0 at (7, 0) with a zombie 2 tiles above it (in range), survivor 1 at (7, 1)."""
    from env import EnvConfig
    cfg = EnvConfig(infection_prob=0.0, supply_interval=0, n_zombies=0)
    env = OutbreakEnv(cfg)
    env.reset(seed=0)
    s = EnvState.empty(cfg.grid_size, cfg.max_zombies)
    s.ammo = np.array([ammo, 0])
    s.zombie_pos[0] = (5, 0)
    s.zombie_alive[0] = True
    env.set_state(s)
    env.reseed_dynamics(0)
    return env


def test_reactive_actions_rule():
    from agents.mpc_planner import reactive_actions
    env = _sniper_env(ammo=1)
    assert reactive_actions(env.state, env.config, (WAIT, WAIT)) == (SHOOT, WAIT)  # 1 has no ammo
    env0 = _sniper_env(ammo=0)
    assert reactive_actions(env0.state, env0.config, (3, WAIT)) == (3, WAIT)


def test_reactive_rollout_shoots_and_default_unchanged():
    env = _sniper_env(ammo=1)
    seqs = np.full((3, 4, 2), WAIT)
    seeds = np.full(3, 5)
    dyn = TrueSimDynamics()
    plain = dyn.rollout(env, seqs, seeds)
    off = dyn.rollout(env, seqs, seeds, reactive_shoot=False)
    for f in ("rewards", "dones", "final_pos", "final_hp", "final_evacuated", "final_done"):
        assert np.array_equal(getattr(plain, f), getattr(off, f))
    on = dyn.rollout(env, seqs, seeds, reactive_shoot=True)
    assert on.rewards[0, 0] == pytest.approx(-0.1 + 2.0)   # kill reward on the first step
    assert plain.rewards[0, 0] < on.rewards[0, 0]


def test_reactive_agent_shoots_at_root_and_leaves_env_unchanged():
    env = _sniper_env(ammo=1)
    before = env.get_state()
    agent = MPCAgent(n_samples=16, horizon=3, n_futures=2, reactive_shoot=True)
    agent.reset(0)
    a = agent.act(None, env)
    assert a[0] == SHOOT
    after = env.get_state()
    assert _states_equal(before, after) and before.rng_state == after.rng_state
    assert agent.csv_extra["reactive_shoot"] == 1 and MPCAgent().csv_extra["reactive_shoot"] == 0


def test_reactive_agent_deterministic():
    def play():
        env = OutbreakEnv(DEFAULT_CONFIG)
        obs, _ = env.reset(seed=VAL[4])
        agent = MPCAgent(reactive_shoot=True, **SMALL)
        agent.reset(VAL[4])
        acts = []
        for _ in range(15):
            a = agent.act(obs, env)
            acts.append(a)
            obs, _, term, trunc, _ = env.step(a)
            if term or trunc:
                break
        return acts
    assert play() == play()


# ------------------------------------------------- leaf_cost="astar" (2b) ---
def _hazard_state():
    """Hand-built 8x8: walls, infection and two zombies between the survivors and the exit."""
    s = EnvState.empty(DEFAULT_CONFIG.grid_size, DEFAULT_CONFIG.max_zombies)
    s.walls[3, 1:7] = True
    s.walls[5, 0:3] = True
    s.infection[2, 0:4] = True
    s.infection[6, 4:7] = True
    s.zombie_pos[0], s.zombie_alive[0] = (4, 4), True
    s.zombie_pos[1], s.zombie_alive[1] = (1, 6), True
    from env.map_gen import bfs_distances
    s.exit_dist = bfs_distances(s.walls, s.exit_pos)
    return s


def _astar_path_cost(s, i):
    """Cost of the path agents.astar_agent picks (with its partner-blocking fallback)."""
    from agents.astar_agent import AStarAgent, astar
    ag = AStarAgent()
    start = tuple(int(x) for x in s.surv_pos[i])
    goals = ag._goals(s, i)
    for blocks in (True, False):
        cost = ag._cost_map(s, i, partner_blocks=blocks)
        path = astar(start, goals, cost)
        if path is not None:
            return float(sum(cost[p] for p in path))
    return np.inf


def test_shared_cost_map_is_astars():
    from agents.astar_agent import AStarAgent, exit_goals, hazard_cost_map
    s = _hazard_state()
    ag = AStarAgent()
    for i in (0, 1):
        for blocks in (True, False):
            np.testing.assert_array_equal(hazard_cost_map(s, i, blocks), ag._cost_map(s, i, blocks))
        assert exit_goals(s, i) == ag._goals(s, i)


@pytest.mark.parametrize("starts", [((7, 0), (7, 1)), ((4, 0), (6, 6)), ((0, 2), (4, 7)), ((7, 7), (0, 0))])
def test_cost_to_go_matches_astar_path_cost(starts):
    from agents.astar_agent import exit_goals, hazard_cost_map
    from agents.mpc_planner import cost_to_go
    s = _hazard_state()
    s.surv_pos = np.array(starts)
    for i in (0, 1):
        goal = np.zeros((1, 8, 8), bool)
        for g in exit_goals(s, i):
            goal[0][g] = True
        d = cost_to_go(hazard_cost_map(s, i, True)[None], goal)[0]
        if not np.isfinite(d[tuple(starts[i])]):
            d = cost_to_go(hazard_cost_map(s, i, False)[None], goal)[0]
        assert d[tuple(starts[i])] == pytest.approx(_astar_path_cost(s, i))


def test_cost_to_go_on_real_maps():
    from agents.mpc_planner import astar_leaf_costs
    for seed in VAL[:6]:
        env = OutbreakEnv(DEFAULT_CONFIG)
        env.reset(seed=seed)
        for _ in range(4):
            env.step((WAIT, WAIT))
        s = env.state
        b = RolloutBatch(np.zeros((1, 1)), np.zeros((1, 1), bool), s.surv_pos[None].copy(), s.health[None].copy(),
                         s.evacuated[None].copy(), np.zeros(1, bool), np.zeros(1), None, [s])
        c = astar_leaf_costs(b, s.exit_dist)[0]
        for i in (0, 1):
            if s.active[i]:
                ref = _astar_path_cost(s, i)
                assert c[i] == pytest.approx(ref) if np.isfinite(ref) else c[i] > 100


def test_astar_leaf_dead_evacuated_partner_fallback():
    from agents.mpc_planner import astar_leaf_costs
    s = _hazard_state()
    s.surv_pos = np.array([[7, 0], [6, 0]])            # partner (6, 0) blocks the only way out of the corner pocket
    s.walls[7, 1] = True
    from env.map_gen import bfs_distances
    s.exit_dist = bfs_distances(s.walls, s.exit_pos)
    cap = float(s.exit_dist[s.exit_dist < 10_000].max()) * (1 + 6 + 16)
    dead = s.copy()
    dead.health = np.array([0, 5])
    evac = s.copy()
    evac.evacuated = np.array([False, True])
    states = [s, dead, evac]
    b = RolloutBatch(np.zeros((3, 1)), np.zeros((3, 1), bool), np.stack([x.surv_pos for x in states]),
                     np.stack([x.health for x in states]), np.stack([x.evacuated for x in states]),
                     np.zeros(3, bool), np.zeros(3), None, states)
    c = astar_leaf_costs(b, s.exit_dist)
    assert np.isfinite(c[0, 0]) and c[0, 0] == pytest.approx(_astar_path_cost(s, 0))  # fallback without partner
    assert c[1, 0] == pytest.approx(cap)                # dead: fixed cap
    assert c[2, 1] == 0.0                               # evacuated: 0
    alive = leaf_value(b, s.exit_dist, 1.0, dead_dist="max", leaf_cost="astar")
    assert alive[0] > alive[1]                          # a dead survivor never scores better


def test_leaf_cost_default_and_validation():
    assert MPCAgent().leaf_cost is None and MPCAgent().csv_extra["leaf_cost"] == "bfs"
    with pytest.raises(ValueError):
        MPCAgent(leaf_cost="astar")                     # needs dead_dist="max"
    with pytest.raises(ValueError):
        MPCAgent(leaf_cost="manhattan", dead_dist="max")
    env = OutbreakEnv(DEFAULT_CONFIG)
    env.reset(seed=VAL[5])
    b = TrueSimDynamics().rollout(env, np.full((4, 3, 2), WAIT), np.full(4, 1))
    np.testing.assert_allclose(leaf_value(b, env.state.exit_dist, 0.5), leaf_value(b, env.state.exit_dist, 0.5, None, None))


def test_astar_leaf_agent_leaves_env_unchanged():
    env = OutbreakEnv(DEFAULT_CONFIG)
    obs, _ = env.reset(seed=VAL[6])
    before = env.get_state()
    agent = MPCAgent(leaf_cost="astar", dead_dist="max", reactive_shoot=True, **SMALL)
    agent.reset(VAL[6])
    agent.act(obs, env)
    assert _states_equal(before, env.get_state())


# ------------------------------------- planner v2: array-only reactive rule ---
def _random_state(rng, size=8, max_z=6):
    s = EnvState.empty(size, max_z)
    s.walls = rng.random((size, size)) < 0.2
    free = np.argwhere(~s.walls)
    picks = free[rng.choice(len(free), size=2 + max_z, replace=False)]
    s.surv_pos = picks[:2].copy()
    s.zombie_pos = picks[2:].copy()
    s.zombie_alive = rng.random(max_z) < 0.6
    s.ammo = rng.integers(0, 3, 2)
    s.health = np.where(rng.random(2) < 0.15, 0, rng.integers(1, 6, 2))
    s.evacuated = (rng.random(2) < 0.1) & (s.health > 0)
    return s


@pytest.mark.parametrize("cover_fire", [False, True])
def test_reactive_rule_matches_shot_target_on_random_states(cover_fire):
    """The array-only rule must give the same decisions as the old env.shot_target-based rule."""
    from agents.mpc_planner import reactive_actions, zombie_in_line
    from env.outbreak_env import shot_target

    cfg = DEFAULT_CONFIG.with_(cover_fire=cover_fire)

    def old_rule(s, actions):
        out = list(actions)
        for i in (0, 1):
            if s.active[i] and s.ammo[i] > 0 and shot_target(s, cfg, i) is not None:
                out[i] = SHOOT
        return tuple(out)

    rng = np.random.default_rng(7 + cover_fire)
    shots = 0
    for _ in range(200):
        s = _random_state(rng)
        acts = (int(rng.integers(6)), int(rng.integers(6)))
        assert reactive_actions(s, cfg, acts) == old_rule(s, acts)
        for i in (0, 1):
            hit = zombie_in_line(s.surv_pos, s.active, s.zombie_pos, s.zombie_alive, s.walls, i,
                                 cfg.shoot_range, cfg.cover_fire)
            assert hit == (shot_target(s, cfg, i) is not None)
            shots += hit
    assert shots > 20          # the random states actually exercise the shooting branch


def test_presets():
    from agents.mpc_planner import PLANNER_PRESETS
    v2 = make_agent("mpc", preset="v2", seed=3)
    assert v2.reactive_shoot and (v2.n_samples, v2.horizon, v2.iters, v2.n_futures) == (200, 8, 1, 1)
    assert v2.csv_extra["preset"] == "v2" and v2.seed == 3
    v1 = MPCAgent(preset="v1")
    plain = MPCAgent()
    for k in PLANNER_PRESETS["v1"]:
        assert getattr(v1, k) == getattr(plain, k), k        # v1 == the defaults
    assert plain.csv_extra["preset"] == "none"
    assert MPCAgent(preset="v2", reactive_shoot=True).reactive_shoot   # agreeing values are fine
    with pytest.raises(ValueError):
        MPCAgent(preset="v2", horizon=6)
    with pytest.raises(ValueError):
        MPCAgent(preset="v9")


# ---------------------------------------------- dynamic hint / mask_bumps ---
def _old_initial_probs(s, horizon, p_hint):
    """Frozen copy of the planner v1/v2 sampler (before dynamic_hint and mask_bumps)."""
    mask = action_mask(s)
    probs = np.zeros((2, 6))
    for i in (0, 1):
        allowed = mask[i].astype(float)
        hint = exit_hint(s, i)
        if s.active[i] and hint != WAIT and allowed.sum() > 1:
            others = allowed.copy()
            others[hint] = 0.0
            probs[i] = (1.0 - p_hint) * others / others.sum()
            probs[i, hint] = p_hint
        else:
            probs[i] = allowed / allowed.sum()
    return np.broadcast_to(probs, (horizon, 2, 6)).copy()


def test_new_flags_default_off_reproduce_v2():
    rng = np.random.default_rng(11)
    for _ in range(100):
        s = _random_state_with_exit(rng)
        assert np.array_equal(initial_probs(s, 8, 0.5), _old_initial_probs(s, 8, 0.5))
        assert np.array_equal(initial_probs(s, 8, 0.5, False, False), _old_initial_probs(s, 8, 0.5))

    def play(**kw):
        env = OutbreakEnv(DEFAULT_CONFIG)
        obs, _ = env.reset(seed=VAL[2])
        agent = MPCAgent(**kw)
        agent.reset(VAL[2])
        acts = []
        for _ in range(12):
            a = agent.act(obs, env)
            acts.append(a)
            obs, _, term, trunc, _ = env.step(a)
            if term or trunc:
                break
        return acts

    small = dict(n_samples=40, horizon=5)
    assert play(reactive_shoot=True, **small) == play(reactive_shoot=True, dynamic_hint=False, mask_bumps=False, **small)
    v2 = MPCAgent(preset="v2")
    assert not v2.dynamic_hint and not v2.mask_bumps
    assert v2.csv_extra["dynamic_hint"] == 0 and v2.csv_extra["mask_bumps"] == 0


def _random_state_with_exit(rng, size=8, max_z=6):
    from env.map_gen import bfs_distances
    s = _random_state(rng, size, max_z)
    free = np.argwhere(~s.walls)
    s.exit_pos = free[rng.integers(len(free))].copy()
    s.exit_dist = bfs_distances(s.walls, s.exit_pos)
    return s


def _corner_maze():
    """Exit at the bottom-left. The corridor runs right along row 0, down column 4, then left
    along row 4. From (0, 0) the straight-line direction (down) is a wall."""
    from env.map_gen import bfs_distances
    walls = np.ones((5, 5), bool)
    walls[0, :] = False
    walls[:, 4] = False
    walls[4, :] = False
    exit_pos = np.array([4, 0])
    return walls, bfs_distances(walls, exit_pos), exit_pos


def test_hint_follows_the_corridor_round_corners():
    from agents.mpc_planner import hint_move
    from env.config import MOVE_DELTAS
    walls, dist, exit_pos = _corner_maze()
    pos = np.array([0, 0])
    assert hint_move(pos, True, walls, dist) == 3                 # RIGHT, not the wall below
    route = [tuple(pos)]
    for _ in range(int(dist[0, 0])):
        a = hint_move(pos, True, walls, dist)
        pos = pos + MOVE_DELTAS[a]
        assert not walls[pos[0], pos[1]]
        route.append(tuple(int(x) for x in pos))
    assert route[-1] == tuple(exit_pos) and (0, 4) in route and (4, 4) in route
    assert len(route) - 1 == dist[0, 0] == 12
    assert hint_move(exit_pos, True, walls, dist) == WAIT        # on the exit
    assert hint_move(np.array([0, 0]), False, walls, dist) == WAIT   # inactive
    # ties: on an open grid both improving moves are reachable through the tie index
    from env.map_gen import bfs_distances
    open_w = np.zeros((4, 4), bool)
    od = bfs_distances(open_w, (3, 3))
    assert {hint_move(np.array([0, 0]), True, open_w, od, t) for t in range(12)} == {1, 3}


def test_dynamic_hint_rollout_turns_where_root_hint_bumps():
    """With dynamic_hint the hint token is re-measured at every simulated step; repeating the
    root hint instead walks into the corridor end and stops."""
    from agents.mpc_planner import HINT
    env = OutbreakEnv(DEFAULT_CONFIG)
    env.reset(seed=VAL[0])
    s = env.get_state()
    from env.map_gen import bfs_distances
    w5, _, exit_pos = _corner_maze()
    s.walls = np.ones_like(s.walls)                         # embed the maze in the real grid size
    s.walls[:5, :5] = w5
    s.exit_pos = exit_pos
    s.exit_dist = bfs_distances(s.walls, exit_pos)
    s.infection = np.zeros_like(s.walls)
    s.medkits = np.zeros_like(s.walls)
    s.ammo_crates = np.zeros_like(s.walls)
    s.zombie_alive[:] = False
    s.surv_pos = np.array([[0, 0], [0, 1]])
    s.health[:] = 5
    s.evacuated[:] = False
    s.gate_open, s.t, s.done = False, 0, False
    env.set_state(s)
    before = env.get_state()
    dyn = TrueSimDynamics()
    h = 6
    tokens = np.full((1, h, 2), HINT)                       # both survivors follow the live hint
    root = np.full((1, h, 2), 3)                            # the root hint (RIGHT) repeated
    b_tok = dyn.rollout(env, tokens, np.zeros(1, int))
    b_root = dyn.rollout(env, root, np.zeros(1, int))
    assert tuple(b_tok.final_pos[0, 1]) == (3, 4)            # 3 right, round the corner, 3 down
    assert tuple(b_root.final_pos[0, 1]) == (0, 4)          # stuck at the corridor end
    assert _states_equal(before, env.get_state())


def test_mask_bumps_never_samples_or_executes_a_bump():
    from agents.mpc_planner import bump_mask
    rng = np.random.default_rng(5)
    for _ in range(100):
        s = _random_state_with_exit(rng)
        probs = initial_probs(s, 6, 0.5, mask_bumps=True)
        for i in (0, 1):
            if s.active[i]:
                assert (probs[0, i][~bump_mask(s.surv_pos, s.active, s.walls, i)] == 0).all()
            assert probs[0, i].sum() == pytest.approx(1.0)
    for seed in VAL[:3]:
        env = OutbreakEnv(DEFAULT_CONFIG)
        obs, _ = env.reset(seed=seed)
        for kw in (dict(mask_bumps=True), dict(mask_bumps=True, dynamic_hint=True, iters=2)):
            agent = MPCAgent(n_samples=30, horizon=4, reactive_shoot=True, **kw)
            agent.reset(seed)
            e = env.clone()
            o = obs
            for _ in range(15):
                st = e.state
                a = agent.act(o, e)
                for i in (0, 1):
                    if st.active[i] and a[i] < 4:
                        assert bump_mask(st.surv_pos, st.active, st.walls, i)[a[i]], (seed, kw, a)
                o, _, term, trunc, _ = e.step(a)
                if term or trunc:
                    break


@pytest.mark.parametrize("kw", [dict(dynamic_hint=True), dict(mask_bumps=True),
                                dict(dynamic_hint=True, mask_bumps=True, iters=2, n_futures=2)])
def test_new_flags_leave_live_env_unchanged_and_are_deterministic(kw):
    def play():
        env = OutbreakEnv(DEFAULT_CONFIG)
        obs, _ = env.reset(seed=VAL[1])
        agent = MPCAgent(n_samples=30, horizon=5, reactive_shoot=True, **kw)
        agent.reset(VAL[1])
        acts = []
        for _ in range(8):
            before = env.get_state()
            a = agent.act(obs, env)
            after = env.get_state()
            assert _states_equal(before, after) and before.rng_state == after.rng_state
            assert all(0 <= x < 6 for x in a)                    # hint tokens never reach the env
            acts.append(a)
            obs, _, term, trunc, _ = env.step(a)
            if term or trunc:
                break
        return acts
    assert play() == play()
    agent = MPCAgent(**kw)
    assert agent.csv_extra["dynamic_hint"] == int(kw.get("dynamic_hint", False))
    assert agent.csv_extra["mask_bumps"] == int(kw.get("mask_bumps", False))


def test_hint_and_bump_rules_same_from_tensors_and_state():
    """The rules read only positions, walls and the static exit-distance field, so a learned
    backend that sees the encoded tensors (grid_tensor + scalar_vector) gets the same decisions."""
    from agents.mpc_planner import HINT, bump_mask, hint_move, resolve_hints
    from env.config import CH_EXIT, CH_SURV1, CH_SURV2, CH_WALL
    from env.map_gen import bfs_distances
    from env.state_encoding import grid_tensor, scalar_vector
    rng = np.random.default_rng(23)
    checked = 0
    for _ in range(200):
        s = _random_state_with_exit(rng)
        g, v = grid_tensor(s), scalar_vector(s, DEFAULT_CONFIG)
        walls = g[CH_WALL] > 0.5
        exit_pos = np.argwhere(g[CH_EXIT] > 0.5)[0]
        exit_dist = bfs_distances(walls, exit_pos)
        active = np.array([v[0] > 0 and v[4] < 0.5, v[2] > 0 and v[5] < 0.5])
        pos = np.zeros((2, 2), int)
        for i, ch in ((0, CH_SURV1), (1, CH_SURV2)):
            if active[i]:
                pos[i] = np.argwhere(g[ch] > 0.5)[0]
        assert np.array_equal(active, s.active)
        for i in (0, 1):
            for tie in range(4):
                assert (hint_move(pos[i], active[i], walls, exit_dist, tie)
                        == hint_move(s.surv_pos[i], s.active[i], s.walls, s.exit_dist, tie))
            if s.active[i]:
                assert np.array_equal(bump_mask(pos, active, walls, i), bump_mask(s.surv_pos, s.active, s.walls, i))
                assert hint_move(s.surv_pos[i], True, s.walls, s.exit_dist) == exit_hint(s, i) or \
                    s.exit_dist[tuple(s.surv_pos[i])] >= 10_000
                checked += 1
        acts = (HINT + int(rng.integers(12)), int(rng.integers(6)))
        assert resolve_hints(pos, active, walls, exit_dist, acts) == resolve_hints(
            s.surv_pos, s.active, s.walls, s.exit_dist, acts)
    assert checked > 200


def test_preset_v3_is_v2_plus_dynamic_hint():
    from agents.mpc_planner import PLANNER_PRESETS
    v2, v3 = PLANNER_PRESETS["v2"], PLANNER_PRESETS["v3"]
    assert {k for k in v2 if v2[k] != v3[k]} == {"dynamic_hint"} and v3["dynamic_hint"]
    a = MPCAgent(preset="v3")
    assert a.dynamic_hint and a.reactive_shoot and not a.mask_bumps and a.csv_extra["preset"] == "v3"
    with pytest.raises(ValueError):
        MPCAgent(preset="v3", mask_bumps=True)
