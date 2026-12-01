# Probe pilot: colab-l4-full

2160 RAG prompts from 120 facts; target = greedy answer labelled true (1059 of 2160). 5 folds split by fact; every prompt is predicted by a probe that never saw its fact. Adam, learning rate 0.01. In each training set, one fold of training facts is held out to choose the weight decay (from [0.01, 0.1, 1.0, 10.0]) and the number of full-batch steps (up to 500); the probe is then trained on the whole training set. Written by `python -m crag.probes`.

m-only baseline (not tuned: weight decay 0.01, 500 steps): accuracy 0.81, AUC 0.88, within-m AUC 0.50 (by construction).

Best layer by within-m AUC: layer 28 (accuracy 0.59, AUC 0.63, within-m AUC 0.74).

m = 0 control (parametric vs extractive, 303 clean prompts, chance about 0.51): best accuracy 0.88 at layer 13.

Diagnostic, random prompt split (facts shared between training and test, so NOT a result): best AUC 0.84 at layer 31.

How far the layer-16 vector moves (mean distance; mean vector length 9.8): editing all 5 passages 0.7, another wording of the same question 3.0, another fact 4.6.

| layer | accuracy | AUC | within-m AUC | control accuracy | leaky AUC (diagnostic) | median steps | weight decay |
|---|---|---|---|---|---|---|---|
| 1 | 0.54 | 0.54 | 0.58 | 0.75 | 0.57 | 27 | 0.10 |
| 2 | 0.55 | 0.56 | 0.63 | 0.77 | 0.60 | 31 | 10.00 |
| 3 | 0.54 | 0.56 | 0.63 | 0.83 | 0.59 | 32 | 10.00 |
| 4 | 0.55 | 0.58 | 0.69 | 0.86 | 0.59 | 44 | 1.00 |
| 5 | 0.55 | 0.55 | 0.63 | 0.82 | 0.59 | 34 | 10.00 |
| 6 | 0.56 | 0.57 | 0.65 | 0.78 | 0.60 | 55 | 10.00 |
| 7 | 0.57 | 0.58 | 0.69 | 0.77 | 0.60 | 20 | 10.00 |
| 8 | 0.56 | 0.60 | 0.73 | 0.83 | 0.59 | 47 | 10.00 |
| 9 | 0.56 | 0.59 | 0.69 | 0.82 | 0.59 | 27 | 10.00 |
| 10 | 0.56 | 0.57 | 0.65 | 0.84 | 0.59 | 51 | 1.00 |
| 11 | 0.55 | 0.59 | 0.69 | 0.85 | 0.57 | 39 | 10.00 |
| 12 | 0.55 | 0.58 | 0.67 | 0.85 | 0.60 | 23 | 10.00 |
| 13 | 0.56 | 0.59 | 0.66 | 0.88 | 0.65 | 29 | 1.00 |
| 14 | 0.57 | 0.60 | 0.70 | 0.87 | 0.65 | 24 | 10.00 |
| 15 | 0.57 | 0.60 | 0.65 | 0.87 | 0.66 | 47 | 1.00 |
| 16 | 0.58 | 0.61 | 0.63 | 0.86 | 0.65 | 382 | 1.00 |
| 17 | 0.60 | 0.62 | 0.68 | 0.88 | 0.66 | 159 | 10.00 |
| 18 | 0.59 | 0.62 | 0.69 | 0.84 | 0.72 | 35 | 1.00 |
| 19 | 0.58 | 0.59 | 0.70 | 0.85 | 0.72 | 32 | 1.00 |
| 20 | 0.57 | 0.60 | 0.70 | 0.84 | 0.70 | 43 | 10.00 |
| 21 | 0.57 | 0.59 | 0.67 | 0.81 | 0.71 | 58 | 1.00 |
| 22 | 0.58 | 0.61 | 0.72 | 0.81 | 0.72 | 31 | 10.00 |
| 23 | 0.57 | 0.59 | 0.69 | 0.80 | 0.76 | 33 | 10.00 |
| 24 | 0.60 | 0.62 | 0.72 | 0.80 | 0.80 | 40 | 10.00 |
| 25 | 0.59 | 0.61 | 0.71 | 0.81 | 0.80 | 43 | 10.00 |
| 26 | 0.58 | 0.61 | 0.72 | 0.80 | 0.81 | 31 | 1.00 |
| 27 | 0.56 | 0.60 | 0.71 | 0.80 | 0.82 | 30 | 1.00 |
| 28 | 0.59 | 0.63 | 0.74 | 0.80 | 0.82 | 28 | 1.00 |
| 29 | 0.59 | 0.61 | 0.68 | 0.81 | 0.83 | 24 | 10.00 |
| 30 | 0.58 | 0.62 | 0.71 | 0.80 | 0.84 | 22 | 10.00 |
| 31 | 0.61 | 0.64 | 0.73 | 0.82 | 0.84 | 30 | 1.00 |
| 32 | 0.58 | 0.63 | 0.71 | 0.82 | 0.84 | 42 | 1.00 |
