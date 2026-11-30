"""run_benchmark is crash-safe: a stop loses at most the chunk in progress, and --resume gives
exactly the rows of an uninterrupted run (timing columns aside)."""
import csv
import subprocess
import sys

import pytest

from experiments.run_benchmark import run
from experiments.seeds import VAL

TIMING = {"ms_per_decision"}


def _same(a: list[dict], b: list[dict]) -> None:
    assert [r["seed"] for r in a] == [r["seed"] for r in b]
    for ra, rb in zip(a, b):
        keys = (set(ra) | set(rb)) - TIMING
        assert {k: str(ra.get(k)) for k in keys} == {k: str(rb.get(k)) for k in keys}, ra["seed"]


@pytest.mark.parametrize("agent,kw,n,chunk", [
    ("astar", {"seed": 0}, 30, 8),
    ("mpc", {"seed": 3, "n_samples": 8, "horizon": 2, "reactive_shoot": True, "dynamic_hint": True}, 6, 2),
])
def test_stop_then_resume_gives_identical_rows(tmp_path, agent, kw, n, chunk):
    seeds = VAL[:n]
    extra = dict(condition="default", split="val", agent_seed=kw["seed"], checkpoint="")
    clean = run(agent, kw, "default", seeds, chunk_maps=chunk, **extra)
    parts = tmp_path / "out.parts"
    with pytest.raises(RuntimeError, match="simulated stop in chunk 2"):
        run(agent, kw, "default", seeds, chunk_dir=parts, chunk_maps=chunk, _crash_in_chunk=2, **extra)
    saved = sorted(int(f.stem.split("_")[1]) for f in parts.glob("chunk_*.csv"))
    assert saved == [0, 1]                                   # only the chunk in progress was lost
    assert not list(parts.glob("*.tmp"))                     # no half-written files
    with pytest.raises(FileExistsError):                     # never silently mixes two runs
        run(agent, kw, "default", seeds, chunk_dir=parts, chunk_maps=chunk, **extra)
    with pytest.raises(ValueError, match="different settings"):
        run(agent, {**kw, "seed": kw["seed"] + 1}, "default", seeds, chunk_dir=parts, chunk_maps=chunk,
            resume=True, **extra)
    resumed = run(agent, kw, "default", seeds, chunk_dir=parts, chunk_maps=chunk, resume=True, **extra)
    _same(clean, resumed)


def test_cli_writes_merged_csv_and_removes_parts(tmp_path):
    out = tmp_path / "astar.csv"
    cmd = [sys.executable, "-m", "experiments.run_benchmark", "--agent", "astar", "--split", "val",
           "--episodes", "25", "--chunk-maps", "10", "--out", str(out)]
    subprocess.run(cmd, check=True, capture_output=True)
    assert out.exists() and not (tmp_path / "astar.parts").exists()
    with out.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert [int(r["seed"]) for r in rows] == VAL[:25]


def test_stop_file_stops_after_current_chunk_and_resume_completes(tmp_path):
    from experiments.run_benchmark import StopRequested
    seeds = VAL[:12]
    extra = dict(condition="default", split="val", agent_seed=0, checkpoint="")
    clean = run("astar", {"seed": 0}, "default", seeds, chunk_maps=4, **extra)
    parts, stop = tmp_path / "o.parts", tmp_path / "STOP"
    stop.write_text("")
    with pytest.raises(StopRequested):
        run("astar", {"seed": 0}, "default", seeds, chunk_dir=parts, chunk_maps=4, stop_file=stop, **extra)
    assert not list(parts.glob("chunk_*.csv"))               # stopped before starting any chunk
    stop.unlink()
    resumed = run("astar", {"seed": 0}, "default", seeds, chunk_dir=parts, chunk_maps=4, resume=True,
                  stop_file=stop, **extra)
    _same(clean, resumed)
