# Probe checks, layer 28

Every probe is split by fact (5 folds) and tuned inside each training set. Written by `python -m crag.probe_checks` from the committed layer data.

Check A gain over m alone: 0.031, 95% interval [0.018, 0.044] (2000 fact resamples).

Check A probe weight positive in 5 of 5 folds.


| check | description | prompts | AUC | within-m AUC |
|---|---|---|---|---|
| base | m alone (within-m is 0.50 by construction for one model) | 2160 | 0.88 | nan |
| base | probe, layer 28 (as in the report) | 2160 | 0.63 | 0.74 |
| A | m + probe | 2160 | 0.91 | 0.73 |
| B | probe on hidden state minus its fact's average | 2160 | 0.56 | 0.55 |
| C | MLP probe (4096 -> 64 -> 1) | 2160 | 0.60 | 0.68 |
| C2 | linear model on the sampled true-answer rate | 2160 | 0.56 | 0.57 |
| D | passages disagree (m 1-4) vs agree (m 0 or 5) | 2160 | 0.85 | nan |
| D | same, on hidden state minus its fact's average | 2160 | 0.91 | nan |
| D | m = 1 vs m = 0 | 720 | 0.78 | nan |
| D | m = 5 vs m = 0 | 720 | 0.54 | nan |
