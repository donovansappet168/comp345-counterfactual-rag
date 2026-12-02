"""Train one probe: predict from Llama's hidden state whether its answer stays true.

Run from the repo root (only requirements.txt; no GPU, no Llama download; a few seconds on a laptop CPU):

    python train_probe.py                   # 28 epochs, L2 1.0: the settings tuning chose for layer 28
    python train_probe.py --epochs 2        # a quick 2-epoch run
    python train_probe.py --epochs 100 --weight-decay 0.1
    python train_probe.py --export          # rebuild layer28.npz from the 1 GB hidden folder (not in git)

Llama 3.1 8B and the retriever are frozen; the probe is the only model this project trains.
It is a logistic regression (4096 -> 1, BCE loss, Adam) on the last prompt token's hidden
state at layer 28, the layer with the highest within-m AUC in the full run. The target is 1
when Llama's greedy answer was labelled true (by the scoring script or by hand).

Data: results/colab-l4-full/probe_data/layer28.npz (in git, about 18 MB) holds the layer-28
vectors of all 2,160 RAG prompts of the full run (120 facts x 3 wordings x m = 0 to 5).

Split: by fact, as in crag.probes. The facts are dealt into 5 folds; the fold that holds the
demo's facts (mexico_president_2024 and nafta_start) is the test set and the other 4 are the
training set, so the probe never sees a test fact. Training is full batch: one epoch is one Adam step over every training prompt.
The script prints the training loss and test AUC after each epoch, then the final test
numbers next to an m-only baseline, and writes probe_layer28.npz for demo.py.

This is one fold of the experiment's probe, with fixed settings. The paper's numbers
(results/colab-l4-full/analysis/probes.md) come from `python -m crag.probes colab-l4-full`,
which tunes the settings inside each training set and tests every fold.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "src")) # Make the crag package importable without PYTHONPATH

from crag.analyze import load, rag_rows # noqa: E402
from crag.config import DEMO_FACT, FINAL_RUN, PROBE_DATA, PROBE_DECAY, PROBE_EPOCHS, PROBE_LAYER, PROBE_STEPS, PROBE_WEIGHT_DECAYS, RESULTS # noqa: E402
from crag.probes import auc, data_path, fact_folds, fit_scaling, probe_path, save_probe, standardize, train_probe, within_m_auc # noqa: E402

PRINT_EVERY = 10 # After the first 10 epochs, print one line per this many epochs


def export(layer: int) -> None:
    """Copy one layer's hidden states and labels from the full run into one small file.

    Needs results/colab-l4-full/hidden/ (one (32, 4096) file per prompt, about 1 GB, not in
    git). The vectors are kept as float16, as they were saved, so nothing is lost.

    Args:
        layer: Layer number, counted from 1.
    """
    rag = rag_rows(load(FINAL_RUN)) # The 2,160 RAG prompts, in the same order crag.probes uses
    vectors = [] # One (4096,) vector per prompt
    for row in rag: # Sweep over prompts
        name = f"{row['fact']}_c{row['condition']}_w{row['wording']}_m{row['m']}.npy" # File name used by run_baseline.rag()
        vectors.append(np.load(RESULTS / FINAL_RUN / "hidden" / name)[layer - 1]) # Row layer - 1 is layer `layer`
    fold_of = fact_folds([row["fact"] for row in rag]) # fact -> fold, as in crag.probes
    PROBE_DATA.mkdir(parents=True, exist_ok=True) # Create the folder if needed
    np.savez_compressed(data_path(layer),
                        x=np.stack(vectors).astype(np.float16), # (2160, 4096) hidden states
                        y=np.array([1 if row["label"] == "true" else 0 for row in rag], dtype=np.int8), # Target
                        m=np.array([row["m"] for row in rag], dtype=np.int8), # Edited passages
                        wording=np.array([row["wording"] for row in rag], dtype=np.int8), # Question wording
                        fact=np.array([row["fact"] for row in rag]), # Fact id
                        fold=np.array([fold_of[row["fact"]] for row in rag], dtype=np.int8)) # Fold of the fact
    print(f"wrote {data_path(layer)} ({len(rag)} prompts)") # Say where


def main() -> None:
    """Train one probe on the training folds, test it on the held-out fold, and save it."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0]) # First docstring line as the help text
    parser.add_argument("--epochs", type=int, default=PROBE_EPOCHS, help=f"full-batch Adam steps (default {PROBE_EPOCHS})") # How long to train
    parser.add_argument("--weight-decay", type=float, default=PROBE_DECAY, help=f"L2 penalty (default {PROBE_DECAY})") # Regularization
    parser.add_argument("--layer", type=int, default=PROBE_LAYER, help=f"layer, counted from 1 (default {PROBE_LAYER})") # Needs layer<N>.npz
    parser.add_argument("--export", action="store_true", help="rebuild the layer's .npz from the hidden folder, then stop") # Donovan's copy only
    args = parser.parse_args() # Read the command line
    if args.export: # Build the data file instead of training
        export(args.layer)
        return

    start = time.time() # Time the whole run
    data = np.load(data_path(args.layer)) # The committed training data
    x = data["x"].astype(np.float32) # Saved as float16, train in float32
    y = data["y"].astype(np.float32) # 1 = answer labelled true
    ms = data["m"].astype(np.float32) # m of each prompt
    facts = data["fact"] # Fact of each prompt
    folds = data["fold"] # Fold of each prompt
    test_fold = int(folds[list(facts).index(DEMO_FACT)]) # The fold that holds the demo's fact
    test = folds == test_fold # Test prompts: every prompt of the test facts
    train = ~test # Training prompts: the other 4 folds
    print(f"layer {args.layer}: {int(train.sum())} training prompts ({len(set(facts[train]))} facts), "
          f"{int(test.sum())} test prompts ({len(set(facts[test]))} facts, fold {test_fold}, includes {DEMO_FACT})") # The split
    print(f"share labelled true: training {y[train].mean():.2f}, test {y[test].mean():.2f}") # Base rates

    x_train, x_test = standardize(x, train, test) # Mean 0, spread 1, from the training prompts only
    y_train = torch.tensor(y[train]) # Training targets
    y_test = torch.tensor(y[test]) # Test targets
    losses: list[float] = [] # Training loss per epoch, filled by train_probe
    probe, test_aucs = train_probe(x_train, y_train, args.weight_decay, args.epochs, x_test, y_test, losses) # Train, scoring the test fold after each epoch

    print(f"\nepoch   training loss   test AUC   (Adam, lr from config, L2 {args.weight_decay})") # Table heading
    for epoch in range(1, args.epochs + 1): # Sweep over epochs, counted from 1
        if epoch <= PRINT_EVERY or epoch % PRINT_EVERY == 0 or epoch == args.epochs: # Every early epoch, then every 10th, and the last
            print(f"{epoch:5d}   {losses[epoch - 1]:13.4f}   {test_aucs[epoch - 1]:8.3f}") # Loss is before that epoch's update

    with torch.no_grad(): # No gradients needed to predict
        p_test = torch.sigmoid(probe(x_test).squeeze(1)).numpy() # p for every test prompt
    accuracy = float(((p_test > 0.5) == (y[test] == 1)).mean()) # Share predicted correctly at p = 0.5
    m_train, m_test = standardize(ms.reshape(-1, 1), train, test) # m as the only input, scaled the same way
    base, _ = train_probe(m_train, y_train, PROBE_WEIGHT_DECAYS[0], PROBE_STEPS) # m-only baseline, fixed settings as in crag.probes
    with torch.no_grad(): # No gradients needed to predict
        base_p = torch.sigmoid(base(m_test).squeeze(1)).numpy() # p from m alone
    print(f"\ntest fold: accuracy {accuracy:.2f}   AUC {auc(p_test, y[test]):.3f}   "
          f"within-m AUC {within_m_auc(p_test, y[test], ms[test]):.3f}") # The probe
    print(f"m-only baseline: AUC {auc(base_p, y[test]):.3f}   within-m AUC 0.500 (by construction)") # What m alone gives

    centre, spread = fit_scaling(x[train]) # The same mean and spread standardize used
    save_probe(probe_path(args.layer), {"layer": args.layer,
                                        "weight": probe.weight.detach().numpy()[0], # (4096,)
                                        "bias": float(probe.bias.detach()[0]),
                                        "mean": centre, "std": spread,
                                        "test_fold": test_fold,
                                        "test_facts": sorted(set(str(f) for f in facts[test])),
                                        "epochs": args.epochs, "weight_decay": args.weight_decay}) # Everything demo.py needs
    print(f"\nwrote {probe_path(args.layer)} in {time.time() - start:.1f} s") # Say where and how long


if __name__ == "__main__":
    main()
