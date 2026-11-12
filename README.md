# Data and code for "Relocating Nonlinearity"

Supporting data and code for the paper *Relocating Nonlinearity: How a
Downstream Learner Reshapes What Genetic Programming Must Evolve* (Nam H.
Le, submitted to Swarm and Evolutionary Computation).

- `code/` — experiment scripts (`run.py`, `sweep.py`, `multifeature.py`),
  the GP engine (`gpcore.py`), the lifetime learners (`learners.py`),
  benchmark and order-of-nonlinearity definitions (`benchmarks.py`), and
  analysis/figure scripts.
- `results/` — raw output, one JSON file per (problem, method, seed), 6120
  runs in total: the 1890-run main grid plus the revision experiments
  (five random 4-juntas, multi-feature `*_d{1,2,3}`, the full Nguyen suite,
  the 11-multiplexer, and two UCI regression datasets).
- `data_real/` — the two UCI datasets (airfoil self-noise, yacht
  hydrodynamics), from https://archive.ics.uci.edu, included for exact
  reproducibility.

## Reproducing a run

```
pip install -r code/requirements.txt
python code/run.py --problem parity4 --method rf --seed 0 --out results
```

## License

MIT.
