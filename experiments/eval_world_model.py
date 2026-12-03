"""World-model evaluation against the real simulator (Exp 4, Phase C).

    python -m experiments.eval_world_model --models d s --maps 50 --workers 6
    python -m experiments.eval_world_model --models d --conditions model_val --ckpt-pattern "checkpoints/world_model/{model}_m{member}_f10.pt" --label d_f10

For each condition, real episodes are recorded with two policies (A*, and the planner with the v3
rules at the cheap collection setting N=32, H=4). From every step tau of every episode, the model
rolls out the recorded actions open loop for k = 1..8 steps and is compared with the real state
at tau + k (only where the real episode lasted that long):

    surv_match     survivor status (active / evacuated / dead) and, if active, cell both right,
                   over survivors active at tau
    hp_mae         |hp error| over survivors active at tau
    inf_f1         infection-map F1 over floor cells (full map; dominated by already-infected cells)
    inf_new_f1     F1 over cells that were clean at tau (the part that has to be predicted)
    zombie_f1      zombie-occupancy F1 over cells; zombie_exact: all zombie cells right
    reward_mae     |error| of the k-th step reward; return_mae: of the k-step sum
    term_f1        "episode terminated within k steps", predicted vs real

Reference row `sim_resample`: the real simulator from the same state with a different random
future. The game is stochastic, so this is the error floor a perfect model would still show.

Ensemble disagreement (k = 1, all K members): disagreement = sum over cells of the across-member
variance of the predicted survivor-cell, zombie-occupancy and infection probabilities, plus the
variance of expected hp, reward / 5 and termination probability. Its Spearman correlation is
taken with member 0's error of the same quantities (squared error of its probabilities against
the real next state), per condition.

Output: results/exp4_model_eval.csv (one row per model, head, condition, policy, k).
"""
from __future__ import annotations

import argparse
import csv
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from env import DEFAULT_CONFIG, SHIFTED_CONFIGS, OutbreakEnv
from env.config import WAIT
from experiments.seeds import SHIFTED, WM_VAL

KMAX = 8
KS = (1, 2, 4, 8)
#: condition -> (config overrides on top of the named config, seeds)
CONDITIONS = {
    "model_val": ("default", {}, WM_VAL),
    "unseen_maps": ("unseen_maps", {}, SHIFTED),
    "infection_2p": ("infection_2p", {}, SHIFTED),
    "more_zombies": ("more_zombies", {}, SHIFTED),
    "faster_zombies": ("faster_zombies", {}, SHIFTED),
    "fewer_supplies": ("fewer_supplies", {}, SHIFTED),
    "dense_walls": ("dense_walls", {}, SHIFTED),
    "grid10": ("default", {"grid_size": 10}, SHIFTED),
    "grid12": ("default", {"grid_size": 12}, SHIFTED),
    # Exp 6 scaled 10x10 (same as run_benchmark.CONFIGS["grid10_scaled"])
    "grid10_scaled": ("default", {"grid_size": 10, "n_zombies": 5, "max_steps": 130}, SHIFTED),
}
POLICIES = ("astar", "planner")
#: also available: "planner_learned" (planner v3 on the round-1 Model D; the states the learned planner visits)


def condition_config(name: str):
    base, over, _ = CONDITIONS[name]
    cfg = DEFAULT_CONFIG if base == "default" else SHIFTED_CONFIGS[base]
    return cfg.with_(**over) if over else cfg


# ------------------------------------------------------------ trajectories ---
def _record(job) -> list[dict]:
    cond, policy, seeds = job
    from agents import AStarAgent, MPCAgent
    from experiments.collect_data import CHEAP_PLANNER
    cfg = condition_config(cond)
    env = OutbreakEnv(cfg)
    out = []
    for seed in seeds:
        if policy == "astar":
            agent = AStarAgent(seed=0)
        elif policy == "planner_learned":
            from agents import MPCLearnedAgent
            agent = MPCLearnedAgent(seed=0, model="d", compute_disagreement=False,
                                    checkpoint="checkpoints/world_model/d_round1/d_m{member}.pt")
        else:
            agent = MPCAgent(seed=0, **CHEAP_PLANNER)
        obs, _ = env.reset(seed=seed)
        agent.reset(seed)
        states, actions, rewards = [env.get_state()], [], []
        term = trunc = False
        while not (term or trunc):
            a = agent.act(obs, env)
            obs, r, term, trunc, _ = env.step(a)
            states.append(env.get_state())
            actions.append(a)
            rewards.append(r)
        out.append({"seed": seed, "states": states, "actions": np.array(actions), "rewards": np.array(rewards),
                    "terminated": bool(term)})
    return out


def trajectories(cond: str, policy: str, n_maps: int, workers: int, cache_dir: Path) -> list[dict]:
    path = cache_dir / f"traj_{cond}_{policy}_{n_maps}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    seeds = list(CONDITIONS[cond][2][:n_maps])
    workers = max(1, min(workers, len(seeds)))
    jobs = [(cond, policy, seeds[k::workers]) for k in range(workers)]
    if workers == 1:
        eps = _record(jobs[0])
    else:
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            eps = [e for part in pool.map(_record, jobs) for e in part]
    eps.sort(key=lambda e: e["seed"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(eps))
    return eps


def start_points(eps: list[dict]):
    """Flatten (episode, tau) start points; actions padded with WAIT past the episode end."""
    rows = []
    for e_i, e in enumerate(eps):
        T = len(e["actions"])
        for tau in range(T):
            rows.append((e_i, tau, T))
    acts = np.full((len(rows), KMAX, 2), WAIT, np.int64)
    for n, (e_i, tau, T) in enumerate(rows):
        a = eps[e_i]["actions"][tau:tau + KMAX]
        acts[n, :len(a)] = a
    return rows, acts


# ----------------------------------------------------------------- metrics ---
def _status(hp, evac):
    return np.where(evac, 1, np.where(hp <= 0, 2, 0))


def _f1(tp, fp, fn):
    return 2 * tp / max(2 * tp + fp + fn, 1)


class Acc:
    """Accumulates metric numerators/denominators for one (k)."""

    def __init__(self):
        self.v = {}

    def add(self, key, num, den=1.0):
        a, b = self.v.get(key, (0.0, 0.0))
        self.v[key] = (a + float(num), b + float(den))

    def get(self, key):
        a, b = self.v.get(key, (0.0, 0.0))
        return a / b if b else float("nan")


def compare(acc: Acc, pred: dict, real: dict, act0: np.ndarray, clean0: np.ndarray, floor: np.ndarray,
            pred_done: np.ndarray, real_done: np.ndarray, r_pred, r_real, ret_pred, ret_real):
    """pred/real: dicts of numpy arrays (surv_pos [B,2,2], hp, evac [B,2], infection, zocc [B,H,W])."""
    st_p, st_r = _status(pred["hp"], pred["evac"]), _status(real["hp"], real["evac"])
    same_pos = (pred["surv_pos"] == real["surv_pos"]).all(-1)
    match = (st_p == st_r) & ((st_r != 0) | same_pos)
    acc.add("surv_match", (match & act0).sum(), act0.sum())
    acc.add("hp_mae", (np.abs(pred["hp"] - real["hp"]) * act0).sum(), act0.sum())
    ip, ir = pred["infection"] & floor, real["infection"] & floor
    for key, m in (("inf", floor), ("inf_new", floor & clean0)):
        acc.add(key + "_tp", (ip & ir & m).sum())
        acc.add(key + "_fp", (ip & ~ir & m).sum())
        acc.add(key + "_fn", (~ip & ir & m).sum())
    zp, zr = pred["zocc"], real["zocc"]
    acc.add("z_tp", (zp & zr).sum())
    acc.add("z_fp", (zp & ~zr).sum())
    acc.add("z_fn", (~zp & zr).sum())
    acc.add("zombie_exact", (zp == zr).all((1, 2)).sum(), len(zp))
    acc.add("reward_mae", np.abs(r_pred - r_real).sum(), len(r_pred))
    acc.add("return_mae", np.abs(ret_pred - ret_real).sum(), len(r_pred))
    acc.add("t_tp", (pred_done & real_done).sum())
    acc.add("t_fp", (pred_done & ~real_done).sum())
    acc.add("t_fn", (~pred_done & real_done).sum())
    acc.add("n", len(r_pred), 1.0)


def finish(acc: Acc) -> dict:
    g = lambda k: acc.v.get(k, (0.0, 0.0))[0]
    return {"n": int(g("n")), "surv_match": acc.get("surv_match"), "hp_mae": acc.get("hp_mae"),
            "inf_f1": _f1(g("inf_tp"), g("inf_fp"), g("inf_fn")),
            "inf_new_f1": _f1(g("inf_new_tp"), g("inf_new_fp"), g("inf_new_fn")),
            "zombie_f1": _f1(g("z_tp"), g("z_fp"), g("z_fn")), "zombie_exact": acc.get("zombie_exact"),
            "reward_mae": acc.get("reward_mae"), "return_mae": acc.get("return_mae"),
            "term_f1": _f1(g("t_tp"), g("t_fp"), g("t_fn")), "term_pos": int(g("t_tp") + g("t_fn"))}


def env_arrays(states) -> dict:
    zocc = []
    for s in states:
        m = np.zeros(s.walls.shape, bool)
        zp = s.zombie_pos[s.zombie_alive]
        m[zp[:, 0], zp[:, 1]] = True
        zocc.append(m)
    return {"surv_pos": np.stack([s.surv_pos for s in states]), "hp": np.stack([s.health for s in states]),
            "evac": np.stack([s.evacuated for s in states]), "infection": np.stack([s.infection for s in states]),
            "zocc": np.stack(zocc)}


def real_targets(eps, rows, k):
    """Indices of rows valid at k, real arrays at tau+k, real done-by-k, k-th reward and k-step return."""
    valid = [n for n, (e, tau, T) in enumerate(rows) if tau + k <= T]
    st = [eps[rows[n][0]]["states"][rows[n][1] + k] for n in valid]
    done = np.array([rows[n][1] + k == rows[n][2] and eps[rows[n][0]]["terminated"] for n in valid])
    r = np.array([eps[rows[n][0]]["rewards"][rows[n][1] + k - 1] for n in valid])
    ret = np.array([eps[rows[n][0]]["rewards"][rows[n][1]:rows[n][1] + k].sum() for n in valid])
    return np.array(valid, int), env_arrays(st), done, r, ret


def eval_rollouts(eps, rows, pred_at, pred_done_by, pred_r, pred_ret) -> dict:
    """pred_at(k, idx) -> dict of arrays; pred_done_by[k] [N]; pred_r[k] [N]; pred_ret[k] [N]."""
    starts = [eps[e]["states"][tau] for e, tau, T in rows]
    s0 = env_arrays(starts)
    floor_all = np.stack([~s.walls for s in starts])
    out = {}
    for k in KS:
        valid, real, done, r, ret = real_targets(eps, rows, k)
        if not len(valid):
            continue
        acc = Acc()
        compare(acc, pred_at(k, valid), real, (s0["hp"][valid] > 0) & ~s0["evac"][valid],
                ~s0["infection"][valid], floor_all[valid], pred_done_by[k][valid], done,
                pred_r[k][valid], r, pred_ret[k][valid], ret)
        out[k] = finish(acc)
    return out


# ------------------------------------------------------------ predictors ---
def sim_resample(eps, rows, acts, cfg, seed=777):
    """Reference: the true simulator with a different random future."""
    n = len(rows)
    per_k = {k: [None] * n for k in range(1, KMAX + 1)}
    done_by = {k: np.zeros(n, bool) for k in range(1, KMAX + 1)}
    rew = {k: np.zeros(n) for k in range(1, KMAX + 1)}
    ret = {k: np.zeros(n) for k in range(1, KMAX + 1)}
    env = OutbreakEnv(cfg)
    for i, (e, tau, T) in enumerate(rows):
        env.set_state(eps[e]["states"][tau])
        env.reseed_dynamics(seed * 1_000_003 + i)
        total, ended = 0.0, False
        for k in range(1, KMAX + 1):
            if not ended:
                _, r, term, trunc, _ = env.step(tuple(acts[i, k - 1]), build_obs=False)
                total += r
                rew[k][i] = r
                if term:
                    done_by[k][i] = True
                ended = term or trunc
            else:
                done_by[k][i] = done_by[k - 1][i]
            ret[k][i] = total
            per_k[k][i] = env.state.copy()

    def pred_at(k, idx):
        return env_arrays([per_k[k][i] for i in idx])
    return pred_at, done_by, rew, ret


def model_rollout(model, eps, rows, acts, cfg, device, stochastic=True, seed=0, batch=4096):
    import torch
    from world_model.tensors import from_envstates
    n = len(rows)
    keep = {k: {} for k in range(1, KMAX + 1)}
    done_by = {k: np.zeros(n, bool) for k in range(1, KMAX + 1)}
    rew = {k: np.zeros(n) for k in range(1, KMAX + 1)}
    ret = {k: np.zeros(n) for k in range(1, KMAX + 1)}
    gen = torch.Generator().manual_seed(seed)
    for lo in range(0, n, batch):
        idx = list(range(lo, min(n, lo + batch)))
        s = from_envstates([eps[rows[i][0]]["states"][rows[i][1]] for i in idx], device)
        a_all = torch.as_tensor(acts[idx], device=device)

        def noise():
            return {k: torch.rand((len(idx), *v), generator=gen).to(device) for k, v in model.noise_shapes(s).items()}
        carry = model.init_carry(s, noise(), stochastic, cfg=cfg)
        ended = torch.zeros(len(idx), dtype=torch.bool, device=device)
        total = torch.zeros(len(idx), device=device)
        for k in range(1, KMAX + 1):
            s, carry, r, term = model.step(s, carry, a_all[:, k - 1], noise(), stochastic, cfg=cfg)
            ended = ended | term
            total = total + r
            rew[k][idx] = r.cpu().numpy()
            ret[k][idx] = total.cpu().numpy()
            done_by[k][idx] = ended.cpu().numpy()
            zocc = s.zombie_occ()
            for key, v in (("surv_pos", s.surv_pos), ("hp", s.hp), ("evac", s.evac), ("infection", s.infection),
                           ("zocc", zocc)):
                keep[k].setdefault(key, []).append(v.cpu().numpy())
    keep = {k: {key: np.concatenate(v) for key, v in d.items()} for k, d in keep.items()}

    def pred_at(k, idx):
        return {key: v[idx] for key, v in keep[k].items()}
    return pred_at, done_by, rew, ret


def disagreement_stats(members, eps, rows, acts, cfg, device, batch=4096) -> dict:
    """k=1 ensemble disagreement and member-0 probability error per start; Spearman between them."""
    import torch
    from world_model.tensors import from_envstates
    dis, err = [], []
    nxt = env_arrays([eps[e]["states"][tau + 1] for e, tau, T in rows])
    r_real = np.array([eps[e]["rewards"][tau] for e, tau, T in rows])
    t_real = np.array([tau + 1 == T and eps[e]["terminated"] for e, tau, T in rows], float)
    for lo in range(0, len(rows), batch):
        idx = list(range(lo, min(len(rows), lo + batch)))
        s = from_envstates([eps[rows[i][0]]["states"][rows[i][1]] for i in idx], device)
        a = torch.as_tensor(acts[idx, 0], device=device)
        ms = [m.marginals(s, a, cfg) for m in members]
        st = {key: torch.stack([m[key] for m in ms]).float() for key in ms[0]}
        var = {key: v.var(0, unbiased=False) for key, v in st.items()}
        d = (var["pos"].sum((1, 2, 3)) + var["zocc"].sum((1, 2)) + var["infection"].sum((1, 2))
             + var["hp"].sum(1) + var["reward"] / 25.0 + var["term"])
        dis.append(d.cpu().numpy())
        m0 = {key: v[0].cpu().numpy() for key, v in st.items()}
        h, w = s.HW
        act = (nxt["hp"][idx] > 0) & ~nxt["evac"][idx]
        pos_oh = np.zeros((len(idx), 2, h, w))
        for j, i in enumerate(idx):
            for q in (0, 1):
                if act[j, q]:
                    pos_oh[j, q, nxt["surv_pos"][i, q, 0], nxt["surv_pos"][i, q, 1]] = 1.0
        e = (((m0["pos"] - pos_oh) ** 2).sum((1, 2, 3)) + ((m0["zocc"] - nxt["zocc"][idx]) ** 2).sum((1, 2))
             + ((m0["infection"] - nxt["infection"][idx]) ** 2).sum((1, 2))
             + ((m0["hp"] - nxt["hp"][idx] * act) ** 2).sum(1)
             + ((m0["reward"] - r_real[idx]) / 5.0) ** 2 + (m0["term"] - t_real[idx]) ** 2)
        err.append(e)
    dis, err = np.concatenate(dis), np.concatenate(err)
    return {"disagreement": float(dis.mean()), "member0_prob_err": float(err.mean()),
            "spearman_dis_err": spearman(dis, err)}


def _rank(x):
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[order] = np.arange(len(x))
    xs = x[order]
    i = 0
    while i < len(x):                       # average ranks over ties
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return r


def spearman(a, b) -> float:
    if len(a) < 3:
        return float("nan")
    ra, rb = _rank(np.asarray(a, float)), _rank(np.asarray(b, float))
    ra, rb = ra - ra.mean(), rb - rb.mean()
    den = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / den) if den else float("nan")


# ------------------------------------------------------------------- main ---
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["d", "s"])
    ap.add_argument("--members", type=int, default=3)
    ap.add_argument("--ckpt-pattern", default="checkpoints/world_model/{model}_m{member}.pt")
    ap.add_argument("--label", default=None, help="model name in the CSV (default: d / s)")
    ap.add_argument("--label-suffix", default="", help="appended to the model name, e.g. _r1")
    ap.add_argument("--heads", nargs="+", default=["stochastic"], choices=["stochastic", "deterministic"])
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    ap.add_argument("--policies", nargs="+", default=list(POLICIES), choices=["astar", "planner", "planner_learned"])
    ap.add_argument("--maps", type=int, default=50)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--no-reference", action="store_true", help="skip the sim_resample rows")
    ap.add_argument("--no-disagreement", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--cache", default="results/scratch/exp4_traj")
    ap.add_argument("--out", default="results/exp4_model_eval.csv")
    ap.add_argument("--append", action="store_true")
    args = ap.parse_args()

    import torch
    from world_model.models import load_checkpoint
    from world_model.train import pick_device
    dev = pick_device(args.device)
    models = {}
    for kind in args.models:
        ms = []
        for m in range(args.members):
            path = Path(args.ckpt_pattern.format(model=kind, member=m))
            if path.exists():
                ms.append(load_checkpoint(path, dev)[0])
        if not ms:
            raise FileNotFoundError(args.ckpt_pattern.format(model=kind, member=0))
        models[kind] = ms
    rows_out = []
    t0 = time.perf_counter()
    for cond in args.conditions:
        cfg = condition_config(cond)
        for pol in args.policies:
            eps = trajectories(cond, pol, args.maps, args.workers, Path(args.cache))
            rows, acts = start_points(eps)
            base = {"condition": cond, "policy": pol, "grid": cfg.grid_size, "maps": len(eps)}
            if not args.no_reference:
                res = eval_rollouts(eps, rows, *sim_resample(eps, rows, acts, cfg))
                rows_out += [{"model": "sim_resample", "members": 0, "head": "-", **base, "k": k, **v}
                             for k, v in res.items()]
            for kind, ms in models.items():
                label = (args.label or kind) + args.label_suffix
                extra = {}
                if not args.no_disagreement and len(ms) > 1:
                    extra = disagreement_stats(ms, eps, rows, acts, cfg, dev)
                for head in args.heads:
                    torch.manual_seed(0)
                    res = eval_rollouts(eps, rows, *model_rollout(ms[0], eps, rows, acts, cfg, dev,
                                                                  head == "stochastic"))
                    for k, v in res.items():
                        rows_out.append({"model": label, "members": len(ms), "head": head, **base, "k": k, **v,
                                         **(extra if k == 1 else {})})
            one = [r for r in rows_out if r["condition"] == cond and r["policy"] == pol and r["k"] == 1]
            print(f"{cond:<15} {pol:<8} " + " | ".join(
                f"{r['model']}/{r['head'][:3]} pos {r['surv_match']:.3f} term {r['term_f1']:.2f} "
                f"zf1 {r['zombie_f1']:.2f}" for r in one) + f"  ({time.perf_counter() - t0:.0f}s)", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    old = []
    if args.append and out.exists():
        with out.open() as f:
            old = list(csv.DictReader(f))
    allrows = old + rows_out
    keys = list(dict.fromkeys(k for r in allrows for k in r))
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(allrows)
    print(f"{len(rows_out)} rows -> {out}")


if __name__ == "__main__":
    main()
