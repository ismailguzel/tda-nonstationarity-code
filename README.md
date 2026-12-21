# Detecting co-occurring causes of non-stationarity with statistical and topological features

İsmail Güzel and Ceylan Yozgatlıgil

How much do topological features add to statistical features when several causes of non-stationarity occur in the same time series? We evaluate eight binary detectors on simulated series, comparing TDA-90 with TSFresh-771 and controls computed on the same windows.

**[Browse the results](r1/results/r1/) · [Reproduce the study](r1/README.md) · [Cite the archived code](https://doi.org/10.5281/zenodo.25495799)**

## Check the reported numbers

Run these commands from the repository root in a Python 3.11 environment. This check uses the saved results and requires only SciPy. It does not download data or train models.

```sh
cd r1
python -m pip install scipy==1.17.1
python verify_tables.py
```

The script checks the replication contrasts, hypothesis summaries, block ablation and calibration tables. For the full analysis, follow the [reproduction guide](r1/README.md). All analysis commands use `r1/` as their working directory.

## Find the evidence

| Question | Files |
|---|---|
| How accurate are the detectors as more causes co-occur? | [Main sample, seed 2027](r1/results/r1/d2027sp/tables/T1_mean_of_eight_bal_acc.csv) · [Second development sample, seed 42](r1/results/r1/d42sp/tables/T1_mean_of_eight_bal_acc.csv) |
| Which comparisons replicated on seed 726041? | [Prespecified protocol](r1/experiments/R1_VALIDATION.md) · [Fold differences, intervals and adjusted p-values](r1/results/r1/d726041sp/tables/replication.csv) |
| How often is the whole set of causes identified? | [Set-level scores](r1/results/r1/d2027sp/tables/setlevel.csv) · [Calibration and thresholds](r1/results/r1/d2027sp/calib/pooled.csv) |
| What happens when event positions or generating mechanisms change? | [Position test](r1/results/r1/position_sp/stats.txt) · [Synthetic transfer](r1/results/r1/transfer_d42sp/stats.txt) |

## Data and versions

The [data inventory](r1/DATA.tsv) lists the separately distributed files and their paths relative to `r1/`. The [simulation settings](r1/configs/) and [generation instructions](r1/README.md#pipeline-for-a-separate-reproduction) describe how to recreate the samples.

The analysis matches [v2.0.0](https://github.com/ismailguzel/tda-nonstationarity-code/tree/v2.0.0/r1). The [original submission](https://github.com/ismailguzel/tda-nonstationarity-code/tree/original-submission) is preserved on a separate branch at tag `v1.2`, with its own code, instructions and data links.

[How to cite](CITATION.cff) · [MIT license](LICENSE)
