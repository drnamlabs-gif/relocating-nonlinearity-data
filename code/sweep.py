"""Parallel driver: run every (problem, method, seed) cell of the design."""
import argparse, itertools, os, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from paths import RESULTS
PY_EXE = sys.executable
METHODS = ["gp", "lr", "ridge", "tree", "rf", "gb", "mlp"]


def job(args):
    problem, method, seed, ngen, pop, n_points, out = args
    dest = os.path.join(out, problem, method, f"seed{seed}.json")
    if os.path.exists(dest):
        return f"skip {problem}/{method}/{seed}"
    cmd = [PY_EXE, os.path.join(HERE, "run.py"),
           "--problem", problem, "--method", method, "--seed", str(seed),
           "--ngen", str(ngen), "--pop", str(pop),
           "--n_points", str(n_points), "--out", out]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        return f"FAIL {problem}/{method}/{seed}: {r.stderr.strip().splitlines()[-1:]}"
    return r.stdout.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problems", nargs="+", required=True)
    ap.add_argument("--methods", nargs="+", default=METHODS)
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--ngen", type=int, default=100)
    ap.add_argument("--pop", type=int, default=100)
    ap.add_argument("--n_points", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", default=RESULTS)
    a = ap.parse_args()

    jobs = [(p, m, s, a.ngen, a.pop, a.n_points, a.out)
            for p, m, s in itertools.product(a.problems, a.methods, range(a.seeds))]
    # expensive learners first so the tail of the run is cheap
    order = {m: i for i, m in enumerate(["rf", "gb", "mlp", "tree", "ridge", "lr", "gp"])}
    jobs.sort(key=lambda j: order.get(j[1], 99))

    print(f"{len(jobs)} jobs on {a.workers} workers -> {a.out}", flush=True)
    t0, done = time.time(), 0
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(job, j) for j in jobs]
        for f in as_completed(futs):
            done += 1
            res = f.result()
            if res.startswith("FAIL"):
                print(res, flush=True)
            if done % 25 == 0 or done == len(jobs):
                el = time.time() - t0
                eta = el / done * (len(jobs) - done)
                print(f"  {done}/{len(jobs)}  elapsed {el/60:.1f}m  eta {eta/60:.1f}m", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
