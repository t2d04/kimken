# Original template provided by ML for Microscopy Hackathon 3
# Original author: Roberto Reis (@rmsreis)
# Source: https://github.com/Advanced-EM/TEM-view-hackathon-2026/blob/8cc3755640e0c2b881a4c56113390a2a989ed2cc/challenges/02-auto-alignment/evaluate.py


"""Score a Challenge 2 submission.

    python evaluate.py my_submission.py                      # development seeds 1-10, both tasks
    python evaluate.py my_submission.py --seeds 1-30 --task tem-focus-stig
    python evaluate.py my_submission.py --seeds-file SECRET  # organizers: the final, secret seeds

Each episode: 200 kV, a seeded hidden misalignment, then your align(tem, task) with the restricted microscope
(no score, reveal or hidden values), a budget of acquisitions and a time limit. Your code runs in its own
process and reaches the microscope only through a proxy: the simulator stays in the scorer's process. The score (0-100) and the
residual errors come from the true optics, as in TEM-view's training tasks. Prints a table and writes
results.json; the leaderboard is the mean score over both tasks.
"""
import argparse
import importlib.util
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "kit"))
import temview_kit as tk  # noqa: E402

TASKS = ("tem-focus-stig", "corrector-ronch")
BUDGET = {"tem-focus-stig": 60, "corrector-ronch": 150}   # acquisitions + analyses per episode
TIME_S = {"tem-focus-stig": 120, "corrector-ronch": 300}  # wall-clock limit per episode


def seeds(spec: str) -> list[int]:
    out = []
    for part in spec.split(","):
        a, _, b = part.strip().partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def load(path: str):
    spec = importlib.util.spec_from_file_location("submission", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "align"):
        raise SystemExit(f"{path} has no align(tem, task)")
    return mod.align


ALLOWED = ("set", "command", "aberrations", "acquire", "analyze", "state", "step")


class Proxy:
    """The microscope a submission gets: each call goes to the scorer's process, which applies tk.Sealed."""

    def __init__(self, conn):
        self._c = conn

    def _call(self, name, *args, **kw):
        self._c.send((name, args, kw))
        ok, val = self._c.recv()
        if not ok:
            raise val
        return val

    def __getattr__(self, name):
        if name not in ALLOWED:
            raise PermissionError(f"{name} is not available to a submission")
        return lambda *a, **k: self._call(name, *a, **k)


def _child(path, task, conn):
    """Runs in the submission's own process."""
    try:
        load(path)(Proxy(conn), task)
        conn.send(("__done__", (None,), {}))
    except Exception as e:  # the parent records it; the optics as they stand are scored
        conn.send(("__done__", (f"{type(e).__name__}: {e}"[:200],), {}))


def run_episode(m, path, task, budget, limit_s):
    """One episode: the submission in a child process, served here through tk.Sealed. Returns (used, error)."""
    import multiprocessing as mp

    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    p = ctx.Process(target=_child, args=(path, task, child), daemon=True)
    p.start()
    tem = tk.Sealed(m, budget=budget, knob_cs_um=0.0 if task["id"] == "corrector-ronch" else None)
    t_end, err = time.time() + limit_s, None
    try:
        while True:
            left = t_end - time.time()
            if left <= 0:
                err = "time limit"
                break
            if not parent.poll(min(left, 1.0)):
                if not p.is_alive():
                    err = "submission process ended without finishing"
                    break
                continue
            name, args, kw = parent.recv()
            if name == "__done__":
                err = args[0]
                break
            try:
                parent.send((True, getattr(tem, name)(*args, **kw)))
            except tk.OverBudget:
                err = "over budget"
                parent.send((False, RuntimeError("over budget")))
                break
            except Exception as e:  # the submission's mistake: report it back, keep serving
                parent.send((False, type(e)(*e.args) if isinstance(e, (ValueError, PermissionError)) else RuntimeError(str(e))))
    finally:
        p.terminate()
        p.join(5)
    return tem.used, err


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("submission")
    ap.add_argument("--task", action="append", choices=TASKS)
    ap.add_argument("--seeds", default="1-10")
    ap.add_argument("--seeds-file", help="one seed per line (organizers' secret seeds)")
    ap.add_argument("--out", default="results.json")
    a = ap.parse_args(argv)
    load(a.submission)  # fail early on a broken file
    sd = [int(x) for x in Path(a.seeds_file).read_text().split()] if a.seeds_file else seeds(a.seeds)
    m = tk.connect()
    rows = []
    for task in a.task or TASKS:
        for s in sd:
            m.set(kV=200)
            info = m.challenge(task, seed=s)
            public = {"id": task, "target": info["target"], "task": info["task"], "budget": BUDGET[task]}
            t0 = time.time()
            used, err = run_episode(m, str(Path(a.submission).resolve()), public, BUDGET[task], TIME_S[task])
            sc = m.score()
            m.end_challenge()
            rows.append({"task": task, "seed": s, "score": sc["score"], "success": sc["success"], "used": used,
                         "seconds": round(time.time() - t0, 1), "error": err, "metrics": sc})
            print(f"{task:16s} seed {s:6d}  score {sc['score']:3d}  used {used:3d}  {time.time() - t0:6.1f}s  {err or ''}", flush=True)
    m.close()
    by = {t: [r["score"] for r in rows if r["task"] == t] for t in (a.task or TASKS)}
    summary = {t: {"mean": round(statistics.mean(v), 1), "success": round(sum(r["success"] for r in rows if r["task"] == t) / len(v), 2)}
               for t, v in by.items()}
    summary["leaderboard"] = round(statistics.mean(x["mean"] for x in summary.values()), 1)
    print(json.dumps(summary, indent=1))
    Path(a.out).write_text(json.dumps({"summary": summary, "episodes": rows}, indent=1))


if __name__ == "__main__":
    main()
