# Data and code for "Relocating Nonlinearity"

Supporting data and code for the paper *Relocating Nonlinearity: How a
Downstream Learner Reshapes What Genetic Programming Must Evolve* (Nam H.
Le, submitted to Swarm and Evolutionary Computation).

- `code/` — experiment scripts (`run.py`, `sweep.py`), the GP engine
  (`gpcore.py`), the lifetime learners (`learners.py`), benchmark and
  order-of-nonlinearity definitions (`benchmarks.py`), and analysis/figure
  scripts.
- `results/` — raw output, one JSON file per (problem, method, seed), 1890
  runs in total.

## Reproducing a run

```
pip install -r code/requirements.txt
python code/run.py --problem parity4 --method rf --seed 0 --out results
```

## License

MIT.
