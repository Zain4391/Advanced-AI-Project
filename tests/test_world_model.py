"""World-model tests (Exp 4): data, encoding, both models, training harness.

Planner-backend tests (LearnedDynamics protocol, rule parity) are added with Phase D.
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from env import DEFAULT_CONFIG, OutbreakEnv  # noqa: E402
from env.state_encoding import (  # noqa: E402
    grid_tensor, scalar_vector, wm_action_planes, wm_state_planes, zombie_array,
)
from experiments.seeds import TRAIN, WM_TRAIN, WM_VAL  # noqa: E402
from world_model.dataset import TransitionData, subsample_episodes  # noqa: E402
from world_model.models import ModelD, ModelS, load_checkpoint  # noqa: E402
from world_model.tensors import action_planes, from_envstates, state_planes  # noqa: E402

CFG = DEFAULT_CONFIG
SMALL_D = dict(c=32, dilations=(1, 2, 4), c2=16)
SMALL_S = dict(c=32, enc_dil=(1, 2), dyn_dil=(1, 2, 4), dec_dil=(1, 2))


@pytest.fixture(scope="module")
def tiny_npz(tmp_path_factory):
    """~300 transitions from the real collector (all three policies), saved like the CLI does."""
    import json
    from dataclasses import asdict
    from experiments.collect_data import collect
    data = collect("wm_train", 300, workers=1)
    path = tmp_path_factory.mktemp("wm") / "tiny.npz"
    np.savez_compressed(path, **data, config_name=np.array("default"), grid_size=np.array(8),
                        config_json=np.array(json.dumps(asdict(CFG))))
    return path


@pytest.fixture(scope="module")
def tiny(tiny_npz):
    return TransitionData.load([tiny_npz])


def random_states(n, seed=0, size=8):
    """Real states from short random-policy episodes."""
    rng = np.random.default_rng(seed)
    env = OutbreakEnv(CFG.with_(grid_size=size))
    out = []
    ep = 0
    while len(out) < n:
        env.reset(seed=int(rng.integers(10_000)) + ep)
        ep += 1
        done = False
        while not done and len(out) < n:
            out.append(env.get_state())
            _, _, te, tr, _ = env.step(tuple(int(x) for x in rng.integers(6, size=2)))
            done = te or tr
    return out


# ------------------------------------------------------------------ data ---
def test_wm_seed_split_partitions_train():
    assert WM_TRAIN + WM_VAL == TRAIN
    assert not set(WM_TRAIN) & set(WM_VAL) and len(WM_VAL) == 100


def test_dataset_fields_shapes_and_done_split(tiny_npz, tiny):
    d = np.load(tiny_npz)
    n = len(d["reward"])
    h = w = CFG.grid_size
    assert d["grid"].shape == (n, 8, h, w) and d["grid"].dtype == np.uint8
    assert d["next_grid"].shape == (n, 8, h, w)
    assert d["scalars"].shape == (n, 8) and d["scalars"].dtype == np.float32
    assert d["zombies"].shape == (n, CFG.max_zombies, 3) and d["zombies"].dtype == np.int8
    assert d["action"].shape == (n, 2) and d["action"].dtype == np.int8
    assert d["zombie_moves"].shape == (n, CFG.zombie_moves_per_step, CFG.max_zombies)
    assert d["terminated"].dtype == bool and d["truncated"].dtype == bool
    assert set(np.unique(d["policy"])) == {"random", "astar", "mpc"}
    assert not (d["terminated"] & d["truncated"]).any()
    # each episode ends exactly once, on its last row, with either flag
    for ep in np.unique(d["episode_id"]):
        m = d["episode_id"] == ep
        ends = d["terminated"][m] | d["truncated"][m]
        assert ends.sum() == 1 and ends[-1]
        assert (np.diff(d["t"][m]) == 1).all()
        # truncated only at the step limit
        if d["truncated"][m][-1]:
            assert d["t"][m][-1] + 1 == CFG.max_steps
    assert set(np.unique(d["episode_seed"])) <= set(WM_TRAIN)
    eps = d["epsilon"][d["policy"] == "astar"]
    assert ((eps >= 0.1) & (eps <= 0.3)).all()
    # loader tensors
    assert len(tiny) == n
    b = tiny.get(np.arange(5))
    assert b.s.walls.shape == (5, h, w) and b.s.surv_pos.shape == (5, 2, 2)
    assert b.zmove.shape == (5, CFG.max_zombies) and b.action.shape == (5, 2)
    assert int(tiny.terminated.sum()) == int(d["terminated"].sum())
    assert int(tiny.truncated.sum()) == int(d["truncated"].sum())


def test_dataset_next_items_exclude_supply_drops(tiny):
    s, s1 = tiny.s, tiny.s1
    # next item maps never gain an item (drops excluded): subset of the items at t
    assert not (s1.medkit & ~s.medkit).any()
    assert not (s1.ammo_map & ~s.ammo_map).any()


def test_subsample_keeps_whole_episodes(tiny_npz):
    from world_model.dataset import load_npz
    arr, _ = load_npz([tiny_npz])
    sub = subsample_episodes(arr, 0.5, seed=1)
    for ep in np.unique(sub["episode_id"]):
        assert (sub["episode_id"] == ep).sum() == (arr["episode_id"] == ep).sum()


def test_torch_planes_match_state_encoding():
    states = random_states(64, seed=3)
    ts = from_envstates(states)
    ref = wm_state_planes(np.stack([grid_tensor(s) for s in states]),
                          np.stack([scalar_vector(s, CFG) for s in states]), CFG)
    assert np.array_equal(state_planes(ts, CFG).numpy(), ref)
    a = np.random.default_rng(0).integers(6, size=(64, 2))
    assert np.array_equal(action_planes(torch.as_tensor(a), 8, 8).numpy(), wm_action_planes(a[:, 0], a[:, 1], 8, 8))
    # zombie slots survive the round trip
    assert np.array_equal(np.concatenate([ts.zombie_pos.numpy(), ts.zombie_alive.numpy()[..., None]], -1),
                          np.stack([zombie_array(s) for s in states]))


# ---------------------------------------------------------------- models ---
@pytest.mark.parametrize("kind", ["d", "s"])
@pytest.mark.parametrize("size", [8, 10, 12])
def test_fully_convolutional_forward_on_three_sizes(kind, size):
    torch.manual_seed(0)
    model = ModelD(**SMALL_D) if kind == "d" else ModelS(**SMALL_S)
    states = random_states(6, seed=size, size=size)
    s = from_envstates(states)
    a = torch.randint(0, 6, (6, 2))
    noise = {k: torch.rand(6, *v) for k, v in model.noise_shapes(s).items()}
    carry = model.init_carry(s, noise, True, cfg=CFG)
    s1, carry, r, term = model.step(s, carry, a, noise, True, cfg=CFG)
    assert s1.walls.shape == (6, size, size) and s1.infection.shape == (6, size, size)
    assert s1.surv_pos.shape == (6, 2, 2) and r.shape == (6,) and term.shape == (6,)
    assert (s1.surv_pos >= 0).all() and (s1.surv_pos < size).all()


@pytest.mark.parametrize("kind", ["d", "s"])
def test_deterministic_given_seed(kind, tiny):
    def run():
        torch.manual_seed(7)
        m = ModelD(**SMALL_D) if kind == "d" else ModelS(**SMALL_S)
        b = tiny.get(np.arange(32))
        g = torch.Generator().manual_seed(11)
        noise = {k: torch.rand((32, *v), generator=g) for k, v in m.noise_shapes(b.s).items()}
        carry = m.init_carry(b.s, noise, True, cfg=CFG)
        s1, _, r, term = m.step(b.s, carry, b.action, noise, True, cfg=CFG)
        return s1, r
    (a, ra), (b2, rb) = run(), run()
    assert torch.equal(ra, rb)
    for f in ("surv_pos", "hp", "infection", "zombie_pos", "zombie_alive", "evac"):
        assert torch.equal(getattr(a, f), getattr(b2, f)), f


def _fit(model, batch, steps, lr=3e-3):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    first = None
    for _ in range(steps):
        loss, _ = model.loss(batch, CFG)
        first = first if first is not None else float(loss.detach())
        opt.zero_grad()
        loss.backward()
        opt.step()
    return first, float(loss.detach())


def test_model_d_overfits_100_transitions(tiny):
    torch.manual_seed(0)
    m = ModelD(**SMALL_D)
    b = tiny.get(np.arange(100))
    first, last = _fit(m, b, 600)
    assert last < 0.05 * first
    m.eval()
    noise = {k: torch.rand(100, *v) for k, v in m.noise_shapes(b.s).items()}
    s1, _, r, term = m.step(b.s, None, b.action, noise, True, cfg=CFG)
    act = b.s.active
    assert (s1.surv_pos == b.s1.surv_pos).all(-1)[act].float().mean() > 0.97
    assert (s1.hp == b.s1.hp)[act].float().mean() > 0.9
    assert (term == b.terminated).float().mean() > 0.95


def test_model_s_overfits_100_transitions(tiny):
    torch.manual_seed(0)
    m = ModelS(**SMALL_S)
    b = tiny.get(np.arange(100))
    first, last = _fit(m, b, 300)
    assert last < 0.25 * first


def test_training_smoke(tiny_npz, tmp_path):
    from world_model.train import train
    out = tmp_path / "d.pt"
    s = train("d", 0, [tiny_npz], [tiny_npz], epochs=2, batch_size=64, device="cpu", out=str(out),
              hparams=SMALL_D, verbose=False)
    assert out.exists() and s["best_epoch"] >= 0 and s["n_train"] > 0
    model, ck = load_checkpoint(out)
    assert ck["kind"] == "d" and isinstance(model, ModelD) and len(ck["info"]["log"]) == 2


def test_training_is_crash_safe_and_resumes(tiny_npz, tmp_path):
    import json
    from world_model.train import train
    out = tmp_path / "s.pt"
    kw = dict(batch_size=64, device="cpu", out=str(out), hparams=SMALL_S, verbose=False, patience=10,
              epochs=3, kl_warmup=0.9)
    train("s", 0, [tiny_npz], [tiny_npz], max_minutes=0.0, **kw)            # "crashes" after epoch 0
    last = tmp_path / "s_last.pt"
    assert last.exists() and json.loads(out.with_suffix(".json").read_text())["epochs_run"] == 1
    s = train("s", 0, [tiny_npz], [tiny_npz], resume=True, **kw)            # continues at epoch 1
    log = json.loads(out.with_suffix(".json").read_text())["log"]
    assert [r["epoch"] for r in log] == [0, 1, 2] and s["resumed_from"].endswith("s_last.pt")
    assert log[0]["kl_scale"] < 1.0 and log[-1]["kl_scale"] == 1.0       # KL warm-up ramps to the target


# ---------------------------------------------------------------- model S ---
def test_model_s_straight_through_sampling_shapes_and_gradient():
    torch.manual_seed(0)
    m = ModelS(**SMALL_S)
    logits = torch.randn(4, m.G, m.C, 8, 8, requires_grad=True)
    p = m._probs(logits)
    assert torch.allclose(p.sum(2), torch.ones(4, m.G, 8, 8))
    assert (p >= m.unimix / m.C - 1e-7).all()                     # 1% unimix floor
    z = m._sample(p, st=True)
    assert z.shape == (4, m.G, m.C, 8, 8)
    assert torch.allclose(z.detach().sum(2), torch.ones(4, m.G, 8, 8))
    zd = z.detach()
    assert torch.allclose(zd, zd.round(), atol=1e-5)               # forward value is one-hot
    (z * torch.randn_like(z)).sum().backward()
    assert logits.grad is not None and logits.grad.abs().sum() > 0  # straight-through gradient
    # common random numbers: the same uniforms give the same sample
    u = torch.rand(4, m.G, 8, 8)
    assert torch.equal(m._sample(p.detach(), u), m._sample(p.detach(), u))


def test_model_s_kl_zero_when_q_equals_p():
    m = ModelS(**SMALL_S)
    p = m._probs(torch.randn(3, m.G, m.C, 8, 8))
    assert torch.allclose(m.kl(p, p), torch.zeros(3), atol=1e-6)
    q = m._probs(torch.randn(3, m.G, m.C, 8, 8))
    assert (m.kl(q, p) > 0).all()


def test_model_s_decode_encode_reconstruction(tiny):
    """Encoder + decoder trained on 100 states reconstruct them through sampled latents."""
    torch.manual_seed(0)
    m = ModelS(**SMALL_S)
    from world_model.tensors import static_planes
    b = tiny.get(np.arange(100))
    s = b.s
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    for _ in range(600):
        z = m._sample(m._probs(m.encode(s, CFG)), st=True)
        loss = m.recon_loss(m.decode(z, static_planes(s)), s)
        opt.zero_grad()
        loss.backward()
        opt.step()
    m.eval()
    with torch.no_grad():
        z = m._mode(m._probs(m.encode(s, CFG)))
        r = m.decode_state(m.decode(z, static_planes(s)), s)
    act = s.active
    assert (r.surv_pos == s.surv_pos).all(-1)[act].float().mean() > 0.97
    assert (r.hp == s.hp).float().mean() > 0.97
    assert (r.evac == s.evac).float().mean() > 0.97
    assert (r.infection == s.infection).float().mean() > 0.99
    assert (r.zombie_occ() == s.zombie_occ()).float().mean() > 0.99


# ------------------------------------------------- Phase D: planner backend ---
from agents.mpc_planner import (  # noqa: E402
    HINT, HINT_TIES, hint_move, reactive_actions, zombie_in_line,
)


def test_hint_constant_matches_planner():
    from world_model import rollout
    assert rollout.HINT == HINT


@pytest.mark.parametrize("cover_fire", [False, True])
def test_batched_rules_match_planner_rules_on_200_states(cover_fire):
    from world_model.rollout import hint_moves_t, reactive_actions_t, zombie_in_line_t
    cfg = CFG.with_(cover_fire=cover_fire)
    states = random_states(200, seed=5)
    ts = from_envstates(states)
    rng = np.random.default_rng(1)
    ties = rng.integers(HINT_TIES, size=(200, 2))
    sampled = rng.integers(6, size=(200, 2))
    for k, s in enumerate(states):
        walls = torch.as_tensor(s.walls)
        ed = torch.as_tensor(s.exit_dist, dtype=torch.long)
        one = ts.index(slice(k, k + 1))
        mv = hint_moves_t(one.surv_pos, one.active, walls, ed, torch.as_tensor(ties[k:k + 1]))[0].tolist()
        assert mv == [hint_move(s.surv_pos[i], bool(s.active[i]), s.walls, s.exit_dist, ties[k, i]) for i in (0, 1)]
        zl = zombie_in_line_t(one, walls, cfg.shoot_range, cfg.cover_fire)[0].tolist()
        assert zl == [zombie_in_line(s.surv_pos, s.active, s.zombie_pos, s.zombie_alive, s.walls, i,
                                     cfg.shoot_range, cfg.cover_fire) for i in (0, 1)]
        ra = reactive_actions_t(one, torch.as_tensor(sampled[k:k + 1]), walls, cfg.shoot_range, cfg.cover_fire)
        assert tuple(ra[0].tolist()) == reactive_actions(s, cfg, tuple(int(x) for x in sampled[k]))


def test_rules_on_model_s_decoded_states_match_envstate():
    """Real states encoded and decoded by the trained Model S give the same rule decisions."""
    import os
    from world_model.rollout import hint_moves_t, reactive_actions_t
    from world_model.tensors import static_planes
    path = "checkpoints/world_model/s_m0.pt"
    if not os.path.exists(path):
        pytest.skip("trained Model S checkpoint not available")
    m, _ = load_checkpoint(path)
    states = random_states(200, seed=9)
    ts = from_envstates(states)
    with torch.no_grad():
        z = m._mode(m._probs(m.encode(ts, CFG)))
        dec = m.decode_state(m.decode(z, static_planes(ts)), ts)
    rng = np.random.default_rng(2)
    ties = torch.as_tensor(rng.integers(HINT_TIES, size=(200, 2)))
    sampled = torch.as_tensor(rng.integers(6, size=(200, 2)))
    same = []
    for k, s in enumerate(states):
        walls = torch.as_tensor(s.walls)
        ed = torch.as_tensor(s.exit_dist, dtype=torch.long)
        a, b = ts.index(slice(k, k + 1)), dec.index(slice(k, k + 1))
        same.append(torch.equal(hint_moves_t(a.surv_pos, a.active, walls, ed, ties[k:k + 1]),
                                hint_moves_t(b.surv_pos, b.active, walls, ed, ties[k:k + 1]))
                    and torch.equal(reactive_actions_t(a, sampled[k:k + 1], walls, CFG.shoot_range, CFG.cover_fire),
                                    reactive_actions_t(b, sampled[k:k + 1], walls, CFG.shoot_range, CFG.cover_fire)))
    assert np.mean(same) >= 0.98


@pytest.fixture(scope="module")
def tiny_ckpts(tmp_path_factory):
    from world_model.models import save_checkpoint
    d = tmp_path_factory.mktemp("ck")
    out = {}
    for kind, hp in (("d", SMALL_D), ("s", SMALL_S)):
        paths = []
        for k in range(2):
            torch.manual_seed(k)
            m = ModelD(**hp) if kind == "d" else ModelS(**hp)
            p = d / f"{kind}_m{k}.pt"
            save_checkpoint(p, m, CFG, {"best_epoch": 0, "best_val": 0.0})
            paths.append(str(p))
        out[kind] = paths
    return out


@pytest.mark.parametrize("kind", ["d", "s"])
def test_learned_dynamics_protocol_crn_and_no_mutation(kind, tiny_ckpts, monkeypatch):
    from world_model.rollout import LearnedDynamics
    dyn = LearnedDynamics(tiny_ckpts[kind], device="cpu")
    env = OutbreakEnv(CFG)
    env.reset(seed=3)
    before = env.get_state()
    monkeypatch.setattr(env, "clone", lambda: (_ for _ in ()).throw(AssertionError("clone used")))
    monkeypatch.setattr(env, "get_state", lambda: (_ for _ in ()).throw(AssertionError("get_state used")))
    monkeypatch.setattr(env, "reseed_dynamics", lambda k: (_ for _ in ()).throw(AssertionError("reseed used")))
    rng = np.random.default_rng(0)
    seqs = rng.integers(6, size=(12, 5, 2))
    seqs[:, 1:][rng.random((12, 4, 2)) < 0.3] = HINT + 3        # some hint tokens
    seqs[6:] = seqs[:6]                                          # duplicated rows
    batch = dyn.rollout(env, seqs, np.full(12, 77), reactive_shoot=True)
    assert batch.rewards.shape == (12, 5) and batch.dones.shape == (12, 5)
    assert batch.final_pos.shape == (12, 2, 2) and batch.final_hp.shape == (12, 2)
    assert batch.final_evacuated.shape == (12, 2) and batch.final_done.shape == (12,)
    assert batch.disagreement.shape == (12,) and (batch.disagreement >= 0).all()
    assert batch.pos.shape == (12, 5, 2, 2)
    np.testing.assert_array_equal(batch.rewards[:6], batch.rewards[6:])     # same seed + actions -> same result
    np.testing.assert_array_equal(batch.final_pos[:6], batch.final_pos[6:])
    again = dyn.rollout(env, seqs, np.full(12, 77), reactive_shoot=True)
    np.testing.assert_array_equal(batch.rewards, again.rewards)
    s = env.state                                                # live env untouched
    for f in ("surv_pos", "health", "ammo", "infection", "zombie_pos", "zombie_alive", "evacuated"):
        assert np.array_equal(getattr(s, f), getattr(before, f)), f
    assert s.t == before.t and env._rng.bit_generator.state == before.rng_state


@pytest.mark.parametrize("kind", ["d", "s"])
def test_mpc_learned_agent_plays(kind, tiny_ckpts):
    from agents import make_agent
    from experiments.harness import evaluate
    pattern = tiny_ckpts[kind][0].replace("_m0.pt", "_m{member}.pt")
    agent = make_agent("mpc_learned", model=kind, checkpoint=pattern, ensemble=2, device="cpu",
                       n_samples=16, horizon=3)
    rows = evaluate(agent, CFG, [1000], label="mpc_learned")
    assert rows[0]["steps"] > 0
    extra = agent.csv_extra
    assert extra["dynamics"] == f"learned_{kind}" and extra["wm_ensemble"] == 2 and extra["preset"] == "v3_N16_H3"


def test_disagreement_does_not_change_decisions_when_lam_is_zero(tiny_ckpts):
    """Exp 4 runs may skip the disagreement pass (lam = 0): the chosen actions must be identical."""
    from agents import make_agent
    pattern = tiny_ckpts["d"][0].replace("_m0.pt", "_m{member}.pt")
    acts = []
    for flag in (True, False):
        agent = make_agent("mpc_learned", model="d", checkpoint=pattern, ensemble=2, device="cpu",
                           n_samples=24, horizon=3, compute_disagreement=flag)
        env = OutbreakEnv(CFG)
        obs, _ = env.reset(seed=1001)
        agent.reset(1001)
        seq = []
        for _ in range(6):
            a = agent.act(obs, env)
            seq.append(a)
            obs, _, te, tr, _ = env.step(a)
            if te or tr:
                break
        acts.append(seq)
    assert acts[0] == acts[1]


# ------------------------------------------------ crash-safe data collection ---
def test_collect_stop_loses_at_most_one_chunk_and_resume_is_identical(tmp_path):
    from experiments.collect_data import collect
    kw = dict(workers=1, chunk_episodes=1, seed=3)
    clean = collect("wm_val", 90, **kw)
    parts = tmp_path / "run.parts"
    with pytest.raises(RuntimeError, match="simulated stop in chunk 2"):
        collect("wm_val", 90, chunk_dir=parts, _crash_in_chunk=2, **kw)
    saved = sorted(int(f.stem.split("_")[1]) for f in parts.glob("chunk_*.npz"))
    assert saved == [0, 1]                                  # only the chunk in progress was lost
    assert not list(parts.glob("*.tmp"))                    # no half-written files
    with pytest.raises(FileExistsError):                    # never silently mixes two runs
        collect("wm_val", 90, chunk_dir=parts, **kw)
    with pytest.raises(ValueError, match="different settings"):
        collect("wm_val", 90, chunk_dir=parts, resume=True, workers=1, chunk_episodes=1, seed=4)
    resumed = collect("wm_val", 90, chunk_dir=parts, resume=True, **kw)
    assert len(list(parts.glob("chunk_*.npz"))) >= 4
    for k in clean:
        np.testing.assert_array_equal(clean[k], resumed[k], err_msg=k)


def test_collect_caps_workers_for_torch_policies():
    from experiments.collect_data import check_workers
    with pytest.raises(ValueError, match="load torch"):
        check_workers({"mpc_learned": 1.0}, 2)
    with pytest.raises(ValueError):
        check_workers({"astar": 0.5, "mpc_learned": 0.5}, 3)
    assert check_workers({"mpc_learned": 1.0}, 1) == 1
    assert check_workers({"random": 0.2, "astar": 0.45, "mpc": 0.35}, 6) == 6



# ------------------------------------------------ reward from predicted events ---
def test_events_from_consecutive_states_reproduce_simulator_reward_exactly():
    """The planner's event reconstruction + the shared reward rule give the simulator's reward and
    termination exactly, from the two states alone, on >= 5,000 real transitions."""
    from agents import AStarAgent, RandomAgent
    from world_model.rollout import event_reward
    n = 0
    for cfg in (CFG, CFG.with_(coop_medkit=False, coop_gate=False), CFG.with_(supply_interval=3)):
        env = OutbreakEnv(cfg)
        prev, nxt, rew, term, acts = [], [], [], [], []
        for k in range(120):
            agent = RandomAgent(seed=k) if k % 2 else AStarAgent(seed=k)
            obs, _ = env.reset(seed=500 + k)
            agent.reset(k)
            done = False
            while not done:
                p = env.state.copy()
                a = agent.act(obs, env)
                obs, r, te, tr, _ = env.step(a)
                prev.append(p); nxt.append(env.state.copy()); rew.append(r); term.append(te); acts.append(a)
                done = te or tr
        for with_actions in (False, True):        # the kill rule (needs actions) never binds on real data
            a = torch.as_tensor(np.array(acts)) if with_actions else None
            r_hat, t_hat = event_reward(from_envstates(prev), from_envstates(nxt), cfg, a)
            assert r_hat.dtype == torch.float64
            np.testing.assert_array_equal(r_hat.numpy(), np.array(rew))
            np.testing.assert_array_equal(t_hat.numpy(), np.array(term))
        n += len(rew)
    assert n >= 5000


@pytest.mark.parametrize("reward", ["events", "learned"])
def test_learned_dynamics_reward_modes(reward, tiny_ckpts):
    from world_model.rollout import LearnedDynamics
    dyn = LearnedDynamics(tiny_ckpts["d"], device="cpu", reward=reward, compute_disagreement=False)
    env = OutbreakEnv(CFG)
    env.reset(seed=4)
    seqs = np.full((3, 4, 2), 4)                                 # WAIT, WAIT
    b = dyn.rollout(env, seqs, np.zeros(3, int))
    if reward == "events":                                       # an untrained model still gets the rule
        assert set(np.round(b.rewards[~b.dones], 6).tolist()) <= {-0.1, -1.1, -2.1, -3.1, -4.1}
    with pytest.raises(ValueError):
        LearnedDynamics(tiny_ckpts["d"], device="cpu", reward="bogus")



def test_kill_rule_and_model_s_zombie_count_rule(tiny_ckpts):
    """No shot -> no imagined kill and (Model S, zombie_rule) the zombie count never changes."""
    from world_model.rollout import LearnedDynamics, event_reward
    from world_model.models import shooters
    env = OutbreakEnv(CFG)
    env.reset(seed=6)
    n0 = int(env.state.zombie_alive.sum())
    rng = np.random.default_rng(0)
    seqs = rng.integers(5, size=(16, 6, 2))                     # moves and WAIT only, never SHOOT
    for rule in (True, False):
        dyn = LearnedDynamics(tiny_ckpts["s"], device="cpu", compute_disagreement=False, zombie_rule=rule)
        m = dyn.models[0]
        ts = from_envstates([env.state]).repeat(16)
        noise = dyn._noise(m, ts, np.full(16, 3), 7)
        carry = m.init_carry(ts, noise[6], True, cfg=CFG)
        counts = []
        for t in range(6):
            a = torch.as_tensor(seqs[:, t])
            s1, carry, _, _ = m.step(ts, carry, a, noise[t], True, cfg=CFG, zombie_rule=rule)
            _, kills, _ = __import__("world_model.rollout", fromlist=["events_from_states"]).events_from_states(ts, s1, CFG, a)
            assert (kills == 0).all()                           # kill rule: nobody fired
            counts.append(s1.zombie_alive.sum(1))
            ts = s1
        if rule:
            assert all((c == n0).all() for c in counts)          # zombies never vanish or appear
    # with one shooter, at most one kill
    ts = from_envstates([env.state])
    ts.ammo[:] = 1
    a = torch.tensor([[SHOOT_A, 4]])
    assert int(shooters(ts, a)[0]) == 1


SHOOT_A = 5



def test_member_choice_and_trajectory_sample(tiny_ckpts):
    """members="1" rolls out member 1; "trajectory-sample" fixes a member per row from (seed, actions):
    identical rows under the same seed agree, it is reproducible, and both members get used."""
    from world_model.rollout import LearnedDynamics
    env = OutbreakEnv(CFG)
    env.reset(seed=8)
    rng = np.random.default_rng(1)
    seqs = rng.integers(6, size=(40, 4, 2))
    seqs[20:] = seqs[:20]
    seeds = np.full(40, 5)
    kw = dict(device="cpu", compute_disagreement=False)
    one = {k: LearnedDynamics(tiny_ckpts["d"], members=str(k), **kw).rollout(env, seqs, seeds) for k in (0, 1)}
    assert not np.array_equal(one[0].rewards, one[1].rewards) or not np.array_equal(one[0].final_pos, one[1].final_pos)
    ts = LearnedDynamics(tiny_ckpts["d"], members="trajectory-sample", **kw)
    groups = ts._member_groups(seqs, seeds)
    assert len(groups) == 2 and sum(len(r) for _, r in groups) == 40
    b1, b2 = ts.rollout(env, seqs, seeds), ts.rollout(env, seqs, seeds)
    np.testing.assert_array_equal(b1.rewards, b2.rewards)
    np.testing.assert_array_equal(b1.rewards[:20], b1.rewards[20:])        # identical rows agree
    member = {int(r): k for k, rows in groups for r in rows}
    for r in range(20):                                                     # each row matches its member's rollout
        np.testing.assert_array_equal(b1.final_pos[r], one[member[r]].final_pos[r])
    with pytest.raises(ValueError):
        LearnedDynamics(tiny_ckpts["d"], members="5", **kw)
