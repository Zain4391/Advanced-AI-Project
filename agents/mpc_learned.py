"""Agent 4 (Exp 4): the same MPCAgent with a learned world model as its dynamics backend.

    make_agent("mpc_learned", model="d")                       # planner v3, Model D ensemble, member 0 rolls out
    --agent mpc_learned --agent-kwargs "model=s,n_samples=200,horizon=8,head=stochastic"

Nothing about planning is overridden: this class only builds the backend
(world_model.rollout.LearnedDynamics) and the planner settings (preset v3 unless told
otherwise; n_samples and horizon may be changed for the N/H tuning) and adds CSV columns.
reward="events" (default) scores imagined steps with the game's reward rule on the predicted
state; reward="learned" uses the model's reward and termination heads (ablation).
torch is imported lazily, so the other agents do not need it.
"""
from __future__ import annotations

from .mpc_planner import PLANNER_PRESETS, MPCAgent

DEFAULT_PATTERN = "checkpoints/world_model/{model}_m{member}.pt"


class MPCLearnedAgent(MPCAgent):
    name = "mpc_learned"
    observes = "full state at the root + learned world model"

    def __init__(self, model: str = "d", checkpoint: str | None = None, ensemble: int = 3, members: str = "0",
                 head: str = "stochastic", device: str | None = None, compute_disagreement: bool = True,
                 reward: str = "events", zombie_rule: bool = True,
                 preset: str = "v3", n_samples: int | None = None, horizon: int | None = None, seed: int = 0,
                 **planner_kw):
        from world_model.rollout import LearnedDynamics
        pattern = checkpoint or DEFAULT_PATTERN
        if "{member}" in pattern:
            ckpts = [pattern.format(model=model, member=k) for k in range(int(ensemble))]
        else:
            ckpts = [pattern]
        dyn = LearnedDynamics(ckpts, members=str(members), head=head, device=device,
                              compute_disagreement=compute_disagreement, reward=reward,
                              zombie_rule=zombie_rule)
        settings = dict(PLANNER_PRESETS[preset])
        if n_samples is not None:
            settings["n_samples"] = int(n_samples)
        if horizon is not None:
            settings["horizon"] = int(horizon)
        settings.update(planner_kw)
        super().__init__(seed=seed, dynamics=dyn, **settings)
        base = PLANNER_PRESETS[preset]
        same = all(settings[k] == base[k] for k in base)
        self.preset = preset if same else f"{preset}_N{self.n_samples}_H{self.horizon}"
        self.wm = {"wm_model": dyn.kind, "wm_checkpoint": ckpts[0], "wm_ensemble": len(ckpts),
                   "wm_members": members, "wm_head": head,
                   "wm_disagreement": int(dyn.compute_disagreement), "wm_reward": reward,
                   "wm_zombie_rule": int(zombie_rule and dyn.kind == "s")}

    @property
    def csv_extra(self) -> dict:
        return {**super().csv_extra, **self.wm}
