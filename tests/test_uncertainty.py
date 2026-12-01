"""Exp 5: ensemble-disagreement measure (generalized JSD), lam penalty and confidence shrinkage."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from env import DEFAULT_CONFIG, OutbreakEnv  # noqa: E402
from world_model.models import ModelD, ModelS, save_checkpoint  # noqa: E402

CFG = DEFAULT_CONFIG
SMALL = {"d": dict(c=32, dilations=(1, 2, 4), c2=16), "s": dict(c=32, enc_dil=(1, 2), dyn_dil=(1, 2, 4), dec_dil=(1, 2))}


@pytest.fixture(scope="module")
def ckpts(tmp_path_factory):
    """Per kind: two different members (seeds 0, 1) and a copy of member 0 (identical member)."""
    d = tmp_path_factory.mktemp("ck5")
    out = {}
    for kind, hp in SMALL.items():
        paths = []
        for k, seed in enumerate((0, 1, 0)):
            torch.manual_seed(seed)
            m = ModelD(**hp) if kind == "d" else ModelS(**hp)
            p = d / f"{kind}_m{k}.pt"
            save_checkpoint(p, m, CFG, {"best_epoch": 0, "best_val": 0.0})
            paths.append(str(p))
        out[kind] = paths
    return out


def _env(seed=1001):
    env = OutbreakEnv(CFG)
    obs, _ = env.reset(seed=seed)
    return env, obs


def _seqs(n=16, h=4, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(6, size=(n, h, 2))


# ----------------------------------------------------------------- measure ---
def test_gjsd_zero_for_identical_and_grows_with_disagreement():
    from world_model.uncertainty import gjsd
    p = torch.tensor([0.7, 0.2, 0.1])
    same = torch.stack([p, p, p])[:, None, None]                       # [K=3, B=1, E=1, C=3]
    assert float(gjsd(same)) == 0.0
    q = torch.tensor([0.1, 0.2, 0.7])
    mild = torch.stack([p, p, (p + q) / 2])[:, None, None]
    strong = torch.stack([p, p, q])[:, None, None]
    assert 0 < float(gjsd(mild)) < float(gjsd(strong)) <= np.log(3) + 1e-6
    one_hot = torch.eye(3)[:, None, None]                              # maximal: each member certain, all differ
    assert float(gjsd(one_hot)) == pytest.approx(np.log(3), rel=1e-4)


def test_ensemble_jsd_masks_entities_and_heads():
    from world_model.uncertainty import ensemble_jsd
    p = torch.tensor([[[0.5, 0.5], [0.9, 0.1]]])                        # [B=1, E=2, C=2]
    q = torch.tensor([[[0.5, 0.5], [0.1, 0.9]]])
    m_all = torch.tensor([[True, True]])
    m_first = torch.tensor([[True, False]])
    a = ensemble_jsd([{"h": (p, m_all)}, {"h": (q, m_all)}])
    b = ensemble_jsd([{"h": (p, m_first)}, {"h": (q, m_first)}])      # only the agreeing entity
    assert a.shape == (1,) and float(a) > 0 and float(b) == 0.0
    empty = torch.tensor([[False, False]])                             # head with no entity is left out
    c = ensemble_jsd([{"h": (p, m_all), "e": (q, empty)}, {"h": (q, m_all), "e": (p, empty)}])
    assert float(c) == pytest.approx(float(a))


@pytest.mark.parametrize("kind", ["d", "s"])
def test_step_disagreement_identical_members_zero(kind, ckpts):
    from world_model.models import load_checkpoint
    from world_model.tensors import from_envstates
    from world_model.uncertainty import step_disagreement
    env, _ = _env()
    m0 = load_checkpoint(ckpts[kind][0], "cpu")[0]
    m0c = load_checkpoint(ckpts[kind][2], "cpu")[0]
    m1 = load_checkpoint(ckpts[kind][1], "cpu")[0]
    ts = from_envstates([env.state] * 5)
    a = torch.as_tensor(_seqs(5, 1)[:, 0])
    s1, *_ = m0.step(ts, m0.init_carry(ts, None, True, cfg=CFG), a,
                     {k: torch.rand(5, *v) for k, v in m0.noise_shapes(ts).items()}, True, cfg=CFG)
    same = step_disagreement([m0, m0c], ts, a, CFG, s1)
    diff = step_disagreement([m0, m1], ts, a, CFG, s1)
    assert same.shape == (5,) and diff.shape == (5,)
    assert torch.all(same == 0)
    assert torch.all(diff > 0)


@pytest.mark.parametrize("kind", ["d", "s"])
def test_rollout_disagreement_shapes_zero_and_scale(kind, ckpts):
    from world_model.rollout import LearnedDynamics
    env, _ = _env()
    seqs, seeds = _seqs(), np.full(16, 5)
    same = LearnedDynamics([ckpts[kind][0], ckpts[kind][2]], device="cpu", members="trajectory-sample")
    diff = LearnedDynamics(ckpts[kind][:2], device="cpu", members="trajectory-sample")
    half = LearnedDynamics(ckpts[kind][:2], device="cpu", members="trajectory-sample", dis_scale=0.5)
    b_same, b_diff, b_half = (d.rollout(env, seqs, seeds, reactive_shoot=True) for d in (same, diff, half))
    assert b_same.disagreement.shape == (16,) and np.all(b_same.disagreement == 0)
    assert np.all(b_diff.disagreement > 0)
    np.testing.assert_allclose(b_half.disagreement, 2 * b_diff.disagreement, rtol=1e-5)
    np.testing.assert_array_equal(b_half.rewards, b_diff.rewards)       # the measure never changes the rollout
    # discounting: gamma = 1 gives at least the discounted sum
    flat = LearnedDynamics(ckpts[kind][:2], device="cpu", members="trajectory-sample", dis_gamma=1.0)
    assert np.all(flat.rollout(env, seqs, seeds, reactive_shoot=True).disagreement >= b_diff.disagreement - 1e-9)


# ------------------------------------------------------- planner variants ---
def _agent(ckpts, kind="d", **kw):
    from agents import make_agent
    pattern = ckpts[kind][0].replace("_m0.pt", "_m{member}.pt")
    kw = {"ensemble": 2, "device": "cpu", "n_samples": 24, "horizon": 3, "members": "trajectory-sample", **kw}
    return make_agent("mpc_learned", model=kind, checkpoint=pattern, **kw)


def _scores(agent, seed=1001):
    env, _ = _env(seed)
    agent.reset(seed)
    seqs = _seqs(24, 3, seed=2)
    return agent._evaluate(env, seqs, np.array([123]), env.state.exit_dist)[0]


def test_lam_zero_beta_zero_reproduce_exp4_scores(ckpts):
    exp4 = _scores(_agent(ckpts, compute_disagreement=False))          # the Exp 4 headline path
    on = _scores(_agent(ckpts, compute_disagreement=True, lam=0.0, beta=0.0))
    np.testing.assert_array_equal(exp4, on)


def test_lam_zero_beta_zero_reproduce_exp4_decisions(ckpts):
    acts = []
    for kw in (dict(compute_disagreement=False), dict(compute_disagreement=True, lam=0.0, beta=0.0)):
        agent = _agent(ckpts, **kw)
        env, obs = _env()
        agent.reset(1001)
        seq = []
        for _ in range(5):
            a = agent.act(obs, env)
            seq.append((a, agent.last_score))
            obs, _, te, tr, _ = env.step(a)
            if te or tr:
                break
        acts.append(seq)
    assert acts[0] == acts[1]


def test_penalty_subtracts_lam_times_u(ckpts):
    from world_model.rollout import LearnedDynamics
    base = _scores(_agent(ckpts))
    pen = _scores(_agent(ckpts, lam=0.7))
    env, _ = _env()
    dyn = LearnedDynamics(ckpts["d"][:2], device="cpu", members="trajectory-sample",
                          dis_scale=_agent(ckpts).dynamics.dis_scale)
    seqs = _seqs(24, 3, seed=2)
    uniq, inv = np.unique(seqs.reshape(24, -1), axis=0, return_inverse=True)
    b = dyn.rollout(env, uniq.reshape(-1, 3, 2), np.full(len(uniq), 123), reactive_shoot=True)
    np.testing.assert_allclose(base - pen, 0.7 * b.disagreement[inv.reshape(-1)], rtol=1e-9, atol=1e-12)
    assert np.any(base != pen)


def test_shrinkage_formula_and_baseline():
    from agents.mpc_planner import HINT, baseline_sequence, shrink_scores
    s = np.array([5.0, -3.0, 1.0])
    u = np.array([0.0, 1.0, 2.0])
    assert shrink_scores(s, u, 1.0, 0.0) is s
    out = shrink_scores(s, u, 1.0, 0.5)
    np.testing.assert_allclose(out, 1.0 + np.exp(-0.5 * u) * (s - 1.0))
    assert out[0] == 5.0 and -3.0 < out[1] < 1.0                     # shrunk toward the baseline
    env, _ = _env()
    seq = baseline_sequence(env.state, 4, dynamic_hint=True)
    assert seq.shape == (4, 2) and np.all(seq[1:] == HINT)
    from env.state_encoding import exit_hint
    assert tuple(seq[0]) == (exit_hint(env.state, 0), exit_hint(env.state, 1))


def test_shrinkage_with_identical_members_is_a_no_op(ckpts, tmp_path):
    """u = 0 for identical members, so c = 1 and the shrunk scores equal the raw ones."""
    import shutil
    for k, src in enumerate((ckpts["d"][0], ckpts["d"][2])):
        shutil.copy(src, tmp_path / f"d_m{k}.pt")
    from agents import make_agent
    kw = dict(model="d", checkpoint=str(tmp_path / "d_m{member}.pt"), ensemble=2, device="cpu",
              n_samples=24, horizon=3, members="trajectory-sample")
    raw = _scores(make_agent("mpc_learned", **kw))
    shr = _scores(make_agent("mpc_learned", beta=3.0, **kw))
    np.testing.assert_allclose(raw, shr, rtol=1e-12, atol=1e-12)


def test_shrinkage_changes_scores_with_disagreeing_members(ckpts):
    base = _scores(_agent(ckpts))
    shr = _scores(_agent(ckpts, beta=2.0))
    assert shr.shape == base.shape and np.any(shr != base)


def test_variants_do_not_mutate_live_env(ckpts, monkeypatch):
    agent = _agent(ckpts, lam=0.5, beta=1.0)
    env, obs = _env()
    agent.reset(1001)
    before = env.get_state()
    monkeypatch.setattr(env, "clone", lambda: (_ for _ in ()).throw(AssertionError("clone used")))
    monkeypatch.setattr(env, "get_state", lambda: (_ for _ in ()).throw(AssertionError("get_state used")))
    monkeypatch.setattr(env, "reseed_dynamics", lambda k: (_ for _ in ()).throw(AssertionError("reseed used")))
    a = agent.act(obs, env)
    assert len(a) == 2
    s = env.state
    for f in ("surv_pos", "health", "ammo", "infection", "zombie_pos", "zombie_alive", "evacuated"):
        assert np.array_equal(getattr(s, f), getattr(before, f)), f
    assert s.t == before.t and env._rng.bit_generator.state == before.rng_state


def test_penalty_requires_disagreement_pass(ckpts):
    with pytest.raises(ValueError):
        _agent(ckpts, lam=0.5, compute_disagreement=False)
    extra = _agent(ckpts, beta=0.5).csv_extra
    assert extra["beta"] == 0.5 and extra["wm_dis_measure"] == "jsd"


def test_batched_jsd_pass_is_row_independent(ckpts):
    """The JSD pass runs once over all member groups; a row's u must not depend on the other rows."""
    from world_model.rollout import LearnedDynamics
    env, _ = _env()
    dyn = LearnedDynamics([ckpts["d"][0], ckpts["d"][1], ckpts["d"][2]], device="cpu", members="trajectory-sample")
    seqs = _seqs(20, 4, seed=7)
    full = dyn.rollout(env, seqs, np.full(20, 9), reactive_shoot=True)
    part = dyn.rollout(env, seqs[5:12], np.full(7, 9), reactive_shoot=True)
    np.testing.assert_allclose(part.disagreement, full.disagreement[5:12], rtol=1e-5, atol=1e-7)
    np.testing.assert_array_equal(part.rewards, full.rewards[5:12])
