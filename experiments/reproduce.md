# Reproducing the study

Run commands from the repository root. Use Python 3.11 on Linux for the full pipeline. The [archived release](https://doi.org/10.5281/zenodo.25495799) has the same numerical results in its original directory layout. Use the instructions in the copy you downloaded.

## Inspect saved results

| Sample | Role |
|---|---|
| [2027](../results/d2027sp/) | Main development sample |
| [42](../results/d42sp/) | Second development sample, classical tests and training for position and transfer checks |
| [726041](../results/d726041sp/) | Separate simulation replication under the [frozen protocol](protocol.md) |

The development comparisons are exploratory. The label “primary” in the historical H1–H15 and H12′–H15′ outputs identifies focal comparisons within groups. Only the replication uses the confirmatory family of six contrasts under two classifiers. The [replication CSV](../results/d726041sp/tables/replication.csv) gives Holm adjustments over 12 primary and four secondary tests, plus a sensitivity analysis over all 16. [Figure 5](../results/d2027sp/tables/fig5_per_detector_holm32.csv) uses a separate family of 32 per classifier.

```sh
python -m pip install scipy==1.17.1
python verify_tables.py
python experiments/fixed_c/summarize.py
```

These checks use stored summaries. The [column diagnostic](../results/preprocessing/columns.txt) concerns the original sample. The revised models use TSFresh-771. The block ablation uses WS-24, while C3 and C4 use WS-48.

## Use the data

The corresponding author can supply the eight archives listed in [archives.sha256](../configs/archives.sha256). In a fresh copy, replace the example path with the directory containing the TAR files. The installer verifies checksums and maps the archived paths to [DATA.tsv](../DATA.tsv).

```sh
python -m pip install -r configs/requirements.txt
python src/unpack.py /path/to/archives
python experiments/verify_replication.py
python figures/build.py
patch -p1 < figures/layout.patch
```

The replication check reconstructs the scores from predictions. The figure script uses the main raw series and saved summaries. Apply the patch once after rebuilding for the manuscript formatting and captions. The committed tables already include those edits. Figure 1 is a TikZ source and Figure 2 is a supplied illustration.

## Refit in a separate working copy

Each sample has six partitions, a–f. For example, the first main partition uses

```sh
python src/generate.py configs/d2027/all72a-config.json --seeds unique --point-spike --out data/d2027sp/raw
python src/featurize.py data/d2027sp/raw/all72a.parquet --out data/d2027sp/features
```

For seeds 42 and 726041 use the base configurations in `configs/` with `--seed 42` or `--seed 726041`. For the matched position samples use seed 2031 and `--location beginning`, `middle` or `end`. Keep both generation flags above. Use the corresponding dataset directories in the inventory.

1. Supply the four tab-separated fields in [development tasks](../configs/tasks_sp.tsv) or [replication tasks](../configs/tasks_validation.tsv) to `src/unit.py` as `--dataset`, `--set`, `--model`, and `--fold`. Preserve spaces in feature set names.
2. Run `src/collect.py` then `src/stats.py` with the dataset name. For the development samples run `src/setlevel.py`. Use [calibration tasks](../configs/tasks_calib_sp.tsv) with `src/calib_inner.py` before running `src/calib.py`. Keep the per-unit metadata for fixed-C and calibration fits.
3. For the seed-42 checks use `src/ctests.py d42sp`, `src/position.py`, `src/xgen.py` and `src/transfer.py`. The archived external series are the inputs. The [GutenTAG environment](../configs/gutentag.txt) is only for regenerating external series. Recreating the volatility arm also requires the [original stationary coefficient pool](https://doi.org/10.5281/zenodo.24283224) under `data/d42/raw/` as all72a.parquet through all72f.parquet.
