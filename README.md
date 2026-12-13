# Data and code for "Relocating Nonlinearity"

Supporting data and code for the paper *Relocating Nonlinearity: How a
Downstream Learner Reshapes What Genetic Programming Must Evolve* (Nam H.
Le, accepted in Swarm and Evolutionary Computation, 2026).

- `code/`: experiment scripts (`run.py`, `sweep.py`, `multifeature.py`,
  `srbench_run.py`), the GP engine (`gpcore.py`), the lifetime learners
  (`learners.py`), benchmark and order-of-nonlinearity definitions
  (`benchmarks.py`), and analysis and figure scripts.
- `results/`: raw output, one JSON file per (problem, method, seed), 7,800
  runs in total:
  - Boolean targets, 3,180 runs: the 1,470-run main grid (`parity1`
    to `parity6`, `mux6`), five random 4-juntas (`junta4_*`), the
    multi-feature runs (`parity4_d*`, `parity6_d*`) and the 11-multiplexer
    (`mux11`);
  - SRBench, 4,620 runs (`srbench_aq/{dataset}/{method}_d{d}/seed{s}.json`):
    fourteen black-box regression sets, eleven learner conditions, thirty
    seeds, multi-tree GP with epsilon-lexicase selection and the analytic
    quotient.
- `results/srbench_aq_onl/`: the order of nonlinearity of every evolved
  SRBench program, computed by `code/recompute_onl.py` (Definition 1 applied
  to the program on a 20,000-point probe).
- `results/srbench_direct/`: the direct baselines on the same splits (each
  learner on the raw inputs, and a polynomial at the cross validated order),
  with their timings.

SRBench data are fetched through PMLB (`pip install pmlb`) and cached
locally on first use; they are not redistributed here.

## Reproducing a run

```
pip install -r code/requirements.txt
python code/run.py --problem parity4 --method rf --seed 0 --out results
python code/srbench_run.py --dataset 557_analcatdata_apnea1 --method lr --d 1 --seed 0
```

`code/srbench_tables.py` regenerates Table 7 and every SRBench number in the
paper from the files in `results/`.

## License

MIT.
