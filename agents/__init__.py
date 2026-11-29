from .astar_agent import AStarAgent
from .base import Agent
from .mpc_learned import MPCLearnedAgent
from .mpc_planner import MPCAgent
from .qlearning_agent import QLearningAgent
from .random_agent import RandomAgent

# name -> class; used by experiments/run_benchmark.py and scripts/watch.py
AGENTS: dict[str, type[Agent]] = {
    "random": RandomAgent,
    "astar": AStarAgent,
    "qlearning": QLearningAgent,
    "mpc": MPCAgent,
    "mpc_learned": MPCLearnedAgent,
}


def make_agent(name: str, **kwargs) -> Agent:
    if name not in AGENTS:
        raise KeyError(f"unknown agent {name!r}; choose from {sorted(AGENTS)}")
    return AGENTS[name](**kwargs)


__all__ = ["Agent", "RandomAgent", "AStarAgent", "QLearningAgent", "MPCAgent", "MPCLearnedAgent", "AGENTS", "make_agent"]
