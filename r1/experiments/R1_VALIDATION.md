# R1 independent replication, 2026-12-20

Frozen before generating d726041sp. Base 48803fc, v13. The d2027u pilot
was inspected before v13 and shares scenario seeds with d2027sp.
Treat both v13 datasets as prior evidence for this replication.

One new master seed 726041, configs/all72[a-f], unique scenario seeds,
point spikes, default central events, 72 classes of 500, length 500.
No seed replacement based on results. Stop on failed integrity checks.
Check v13 G1/G2, prior data overlap and finite feature counts.
Keep v13 training, outer five folds stratified by class (split seed 42),
inner LR C tuning, top-100 selection on the outer training set, HGB and
balanced accuracy unchanged. Fit within the new simulation sample only.
No refitting choices based on this sample. A new simulation replication
does not establish performance for a different generator or real data.

The frozen task file specifies 8 representations × LR/HGB × 5 folds.
Primary family per v13 section 5, C1–C6 under each classifier, level 4,
paired fold differences, two-sided corrected t (df 4, SE = SD × sqrt(0.45)),
Holm across 12 at 0.05. C1 adds TDA to TSFresh, C2 compares union vs TSFresh
top-100, C3 adds TDA above TSFresh + WS-48, C4 compares TSFresh + TDA
vs TSFresh + WS-48, all averaged over eight detectors. C5 and C6 are
the C1 differences for V and M. Report all signs, intervals (95% marginal)
and adjusted p values. Separately report original WS-24 H12/H13 for
both classifiers (secondary Holm over 4), plus sensitivity Holm over all 16.
Other generated summaries are descriptive. Do not pool seeds, change
families or add training regimes in response to outcomes.
