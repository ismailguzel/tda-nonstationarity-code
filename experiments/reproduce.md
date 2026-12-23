# Reproducing the study

Run commands from the repository root. Use Python 3.11 on Linux for the full analysis. The [archived code](https://doi.org/10.5281/zenodo.25497753) includes the scripts and saved results.

## Inspect saved results

| Sample | Role |
|---|---|
| [2027](../results/d2027sp/) | Main development sample |
| [42](../results/d42sp/) | Second development sample, classical tests and training for position and transfer checks |
| [726041](../results/d726041sp/) | Separate simulation replication under the [frozen protocol](protocol.md) |

The development comparisons are exploratory. In H1–H15 and H12′–H15′, “primary” marks the focal comparison within a group.

The [replication results](../results/d726041sp/tables/replication.csv) report six confirmatory contrasts under two classifiers. Holm corrections cover 12 primary tests and four secondary tests separately, with a sensitivity analysis across all 16. [Figure 5](../results/d2027sp/tables/fig5_per_detector_holm32.csv) uses a separate family of 32 tests per classifier.

```sh
python -m pip install scipy==1.17.1
python verify_tables.py
python experiments/fixed_c/summarize.py
```

These checks use stored summaries. The models use [771 TSFresh features](../configs/tsfresh771_columns.txt). The [column diagnostic](../results/preprocessing/columns.txt) uses a separate sample. The block ablation uses WS-24. C3 and C4 use WS-48.

## Use the data

Download all eight TAR files from the [Zenodo dataset (10.5281/zenodo.25496345)](https://doi.org/10.5281/zenodo.25496345) into one folder. Leave them packed. In a fresh copy of the repository, replace `/path/to/archives` with that folder. The installer verifies the [checksums](../configs/archives.sha256) and places the 291 files at the paths in [DATA.tsv](../DATA.tsv).

```sh
python -m pip install -r configs/requirements.txt
python src/unpack.py /path/to/archives
python experiments/verify_replication.py
python figures/build.py
patch -p1 < figures/layout.patch
```

The replication check reconstructs the scores from predictions. The figure script uses the main raw series and saved summaries. Apply the patch once after rebuilding for the manuscript formatting and captions. The committed tables already include those edits. The 25 tables follow the manuscript layout. The replication results are in [Table 5](../tables/table_replication.tex). Calibration results appear in [Table 9](../tables/table_calib.tex) and fixed specificity targets in [Table G.2, panel (d)](../tables/tableA11_setlevel_full.tex). Figure 1 is a TikZ source and Figure 2 is a supplied illustration.

## Refit in a separate working copy

Each sample has six partitions, a–f. For example, the first main partition uses

```sh
python src/generate.py configs/d2027/all72a-config.json --seeds unique --point-spike --out data/d2027sp/raw
python src/featurize.py data/d2027sp/raw/all72a.parquet --out data/d2027sp/features
```

For seeds 42 and 726041 use the base configurations in `configs/` with `--seed 42` or `--seed 726041`. For the matched position samples use seed 2031 and `--location beginning`, `middle` or `end`. Keep both generation flags above. Use the corresponding dataset directories in the inventory.

1. Supply the four tab-separated fields in [development tasks](../configs/tasks_sp.tsv) or [replication tasks](../configs/tasks_validation.tsv) to `src/unit.py` as `--dataset`, `--set`, `--model`, and `--fold`. Preserve spaces in feature set names.
2. Run `src/collect.py` then `src/stats.py` with the dataset name. For the development samples run `src/setlevel.py`. Use [calibration tasks](../configs/tasks_calib_sp.tsv) with `src/calib_inner.py` before running `src/calib.py`. Keep the per-unit metadata for fixed-C and calibration fits.
3. For the seed-42 checks use `src/ctests.py d42sp`, `src/position.py`, `src/xgen.py` and `src/transfer.py`. The archived external series are the inputs. The [GutenTAG environment](../configs/gutentag.txt) is only for regenerating external series. To regenerate the volatility simulations, download the [stationary coefficient pool](https://doi.org/10.5281/zenodo.24283224). Save `raw_all72a.parquet` through `raw_all72f.parquet` in `data/d42/raw/` and remove the `raw_` prefix from each filename.
