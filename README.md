# Revised simulation study (v2.0.0)

**Start with [r1/README.md](r1/README.md)** for the revised methods, results, verification scripts and [data inventory](r1/DATA.tsv). The [replication protocol](r1/experiments/R1_VALIDATION.md) distinguishes the development samples from the separate replication. The code and results for this version are self-contained under r1/. Large data files are distributed separately.

## Original submission (v1.2)

The following documentation, including dataset links, refers to the original submission. To reproduce it use the [v1.2 snapshot](https://github.com/ismailguzel/tda-nonstationarity-code/tree/v1.2).

# Detecting co-occurring causes of non-stationarity with statistical and topological features

Code, data pipeline, run logs and results of the paper

> İ. Güzel and C. Yozgatlıgil, *Detecting co-occurring causes of non-stationarity with statistical and topological features*, submitted.

The paper casts the diagnosis of non-stationarity as multi-label detection — one binary
detector per cause: stochastic trend, volatility, linear trend, trend shift, mean shift,
variance shift, point anomaly, collective anomaly — and compares a set of 90 topological
features (TDA-90) with statistical feature sets when several causes act on one series.
Every number, table and figure of the paper can be regenerated from this repository.

## The experiment in brief

- **Data.** 72 classes — the stationary class and every combination of the eight causes that
  the generator [betise](https://pypi.org/project/betise/) 0.6.0 lists with at most one
  structural break and at most one anomaly per series — 500 series each, length 500
  (36 000 series). A series' *level* is the number of causes it carries (0-5).
- **Task.** Eight binary detectors, one per cause, each trained on all levels at once and
  scored separately at each level.
- **Features.** TDA-90 (90 features): Rips persistence of delay-embedded sliding windows,
  windowed sublevel persistence and sublevel persistence of the whole series. Compared with
  TSFresh-774, catch22 and MiniRocket, alone, added to TSFresh-774, and at an equal budget
  of 100 features.
- **Classifiers and inference.** Logistic regression and histogram gradient boosting, both
  class-weighted; MiniRocket with its ridge classifier; one stratified 5-fold
  cross-validation (seed 42); balanced accuracy and ROC AUC; Nadeau–Bengio corrected
  resampled t-tests. The hypotheses H1-H15 are those listed in the paper.

## Reproducing

```bash
python -m venv .venv && . .venv/bin/activate          # Python 3.11
pip install -r environment/requirements.txt
PAPER_PYTHON=$(which python) MODELS=lr bash experiments/run_all.sh smoke 10   # every step, minutes
PAPER_PYTHON=$(which python) bash experiments/run_all.sh paper                # the paper's numbers
python figures/make_figures.py                                               # figures and LaTeX tables
```

`run_all.sh` produces the analyses of hypotheses H1-H11. The other analyses of the paper are
run separately, on the data of the paper's run in `data/paper/`, and write into
`results/paper/`:

```bash
# windowed statistical control WS-24, hypotheses H12-H15 -> results/paper/ws24/ (about 2 hours)
for step in features detectors stats; do python experiments/checks/ws24_2026-11-05.py $step; done
# TSFresh without its three non-invariant columns -> results/paper/sensitivity_tsfresh771/
python experiments/checks/tsfresh_leak_scan_2026-10-22.py
for step in main complementarity budget; do python experiments/checks/tsfresh771_sensitivity_2026-10-22.py $step; done
python experiments/checks/tsfresh771_compare_2026-10-22.py
# series from an independent generator (GutenTAG) -> results/paper/xgen/
# generation needs timeeval-gutentag 1.5.0 (numpy >= 2), in its own environment
for step in params gutentag combine; do python experiments/checks/xgen_generate_2026-11-15.py $step; done
python experiments/checks/xgen_2026-11-15.py
python experiments/checks/xgen_rtest_2026-11-15.py
```

The full run takes about 10 hours on 12 cores, most of it MiniRocket. Data go to
`data/<tag>/`, outputs to `runs/<tag>/` (both git-ignored); `results/paper/` is the output
of the paper's run. Each run writes a manifest (commit, versions, host, times), the full
`pip freeze`, the configs it used and one log per step. `figures/make_figures.py` reads only
`results/paper/` and `figures/data/` and writes `figures/*.pdf` and the LaTeX tables
(`paper/tables/`). Instead of regenerating the data, the series and features of the
paper's run can be downloaded from Zenodo (see Data availability) into `data/paper/`.

## Layout

| Path | Role |
|---|---|
| `configs/` | Generation configs of the dataset (built by `src/make_configs.py`; the run checks it rebuilds them identically) |
| `src/make_configs.py`, `validate.py`, `generate.py` | The design from betise's list of combinations; checks of the configs against betise; generation |
| `src/topology.py`, `features.py` | TDA-90; the three feature families of each part, on the same series |
| `src/detectors.py`, `detectors_budget.py` | The detectors for every feature set and classifier; the equal-budget variant |
| `src/stats_main.py`, `stats_complementarity.py`, `stats_budget.py` | Tables and Nadeau–Bengio tests of the three comparisons (H1-H4, H5-H8, H9-H11) |
| `src/interpret.py`, `diagnose.py` | Feature-group ablation and set-level diagnosis (exploratory) |
| `experiments/run_all.sh` | The run, end to end |
| `experiments/exploratory/` | Classical tests as an exploratory reference (Python) and their independent R cross-check |
| `experiments/checks/` | Scripts and outputs behind individual statements of the paper (generator settings, GARCH persistence, TSFresh imputation and the refit without its three non-invariant columns, selection of the series of Figure 2, the windowed statistical control WS-24 of H12-H15, the series from an independent generator) |
| `figures/` | `make_figures.py` and the input of Figure 2 (`figures/data/fig1_data.npz`) |
| `results/paper/` | Output of the paper's run: fold scores, out-of-fold predictions, tables, test statistics (`*/stats.txt`), run logs (`logs/`), manifest and environment |

## Data availability

The dataset is fully determined by `configs/`, betise 0.6.0 and the fixed seeds, and is
regenerated by the run. The generated series and extracted features of the paper's run are
archived on Zenodo: https://doi.org/10.5281/zenodo.24283224. The code is archived on Zenodo
through the GitHub releases of this repository: https://doi.org/10.5281/zenodo.23535918 (all versions; the paper uses v1.2).

## Citation and license

See [`CITATION.cff`](CITATION.cff). Code under the [MIT license](LICENSE).
