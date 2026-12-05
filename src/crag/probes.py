"""Probe pilot: can a linear probe on the hidden states predict whether the answer stays true?

    python -m crag.probes colab-l4-full                # train every layer (about 2 hours on a laptop CPU)
    python -m crag.probes colab-l4-full --layers 25    # test some layers; prints only, writes nothing
    python -m crag.probes colab-l4-full --plot-only    # redraw the figure from probe_layers.csv, no training

For each of the 32 layers we train a separate logistic regression (4096 -> 1, BCE loss,
Adam) on the final prompt token's hidden state. The target is 1 if the greedy answer is
labelled "true" (by the script or by hand) and 0 otherwise.

Training settings are chosen without looking at the test facts: inside each training set,
one fold of training facts is held out, and the L2 penalty (config.PROBE_WEIGHT_DECAYS) and
step count with the highest AUC on those facts are used to train on the whole training set.
The m-only baseline has 2 weights and cannot overfit, so it keeps fixed settings.

The split is by fact, so all 18 prompts of a fact are on the same side. One 80/20 split
would test on only a fifth of the facts, so we repeat it: the facts are cut into 5
folds and each fold is the test set once. Every prompt then gets exactly one prediction
from a probe that never saw its fact.

Baselines, as in the proposal:
    m only        a logistic regression whose only input is m
    m = 0 control a probe on the clean prompts that predicts parametric vs extractive

Diagnostic (not a result): the same probes with prompts split at random, so a test
prompt's fact is also in training. This breaks the rule that a fact stays on one side,
and only shows whether the label is in the hidden states at all.

Output, in results/<run>/analysis/:
    probes.md             tables
    probe_layers.csv      one line per layer
    fig_probe_layers.png  accuracy and AUC against layer
"""

import argparse
import csv
import math
import random
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt
import numpy as np
import torch

from crag.analyze import auc, groups, load, md_table, mean, rag_rows, within_m_auc, write_csv
from crag.config import K, PROBE_DATA, PROBE_FOLDS, PROBE_LR, PROBE_STEPS, PROBE_WEIGHT_DECAYS, RESULTS, SEED
from crag.figures import AQUA, BLUE, DPI, MUTED, ORANGE, line
from crag.schema import Row, SavedProbe


def load_hidden(run: str, rows: list[Row]) -> np.ndarray:
    """Load the saved hidden states of the RAG rows, in the same order.

    Args:
        run: The run's folder name in results/.
        rows: RAG rows (Conditions 2 and 3).

    Returns:
        Array of shape (prompts, 32, 4096), as float32.
    """
    arrays = [] # One (32, 4096) array per prompt
    for row in rows: # Same order as the rows
        name = f"{row['fact']}_c{row['condition']}_w{row['wording']}_m{row['m']}.npy" # File name used by run_baseline.rag()
        arrays.append(np.load(RESULTS / run / "hidden" / name).astype(np.float32)) # Saved as float16, train in float32
    return np.stack(arrays) # Stack into one array


def prompt_folds(n: int) -> list[int]:
    """Assign each prompt to a random fold, ignoring its fact (the leaky diagnostic only).

    Args:
        n: Number of prompts.

    Returns:
        The fold of each prompt.
    """
    rng = random.Random(SEED) # Same folds on every rerun
    return [rng.randrange(PROBE_FOLDS) for _ in range(n)] # Independent draw per prompt


def fact_folds(facts: list[str]) -> dict[str, int]:
    """Assign each fact to one of PROBE_FOLDS folds at random (fixed seed).

    Args:
        facts: Fact ids.

    Returns:
        fact -> fold number (0 to PROBE_FOLDS - 1).
    """
    order = sorted(set(facts)) # Fixed starting order
    random.Random(SEED).shuffle(order) # Same folds on every rerun
    return {fact: i % PROBE_FOLDS for i, fact in enumerate(order)} # Deal the facts out like cards


def train_probe(x: torch.Tensor, y: torch.Tensor, weight_decay: float, steps: int,
                x_val: torch.Tensor | None = None, y_val: torch.Tensor | None = None,
                losses: list[float] | None = None, val_losses: list[float] | None = None) -> tuple[torch.nn.Linear, list[float]]:
    """Train one logistic-regression probe with BCE loss and Adam.

    Args:
        x: Inputs, shape (examples, features), already standardized.
        y: Targets, 0 or 1, shape (examples,).
        weight_decay: The L2 penalty for Adam.
        steps: Number of full-batch Adam steps.
        x_val: Optional held-out inputs, scaled like x, to score after each step.
        y_val: Their targets.
        losses: Optional list; if given, the training loss of each step is added to it
            (train_probe.py prints these).
        val_losses: Optional list; if given (with x_val and y_val), the held-out loss after
            each step is added to it (probe_loss.py plots these).

    Returns:
        The trained probe (a single linear layer; sigmoid of its output is p), and the
        held-out AUC after each step (empty if no held-out data was given).
    """
    torch.manual_seed(SEED) # Same starting weights every time
    probe = torch.nn.Linear(x.shape[1], 1) # w . h + b
    optimizer = torch.optim.Adam(probe.parameters(), lr=PROBE_LR, weight_decay=weight_decay) # Adam, with an L2 penalty
    loss_fn = torch.nn.BCEWithLogitsLoss() # Binary cross-entropy (applies the sigmoid itself)
    val_aucs: list[float] = [] # Held-out AUC after each step
    for _ in range(steps): # Full-batch training: every example in every step
        optimizer.zero_grad() # Clear old gradients
        loss = loss_fn(probe(x).squeeze(1), y) # Loss on all training examples
        loss.backward() # Gradients
        optimizer.step() # Update the weights
        if losses is not None: # If the caller wants the loss curve
            losses.append(float(loss.detach())) # Loss before this step's update
        if x_val is not None and y_val is not None: # If there is held-out data to track
            with torch.no_grad(): # No gradients needed to score
                val_aucs.append(auc(probe(x_val).squeeze(1).numpy(), y_val.numpy())) # How well it ranks held-out facts now
                if val_losses is not None: # If the caller wants the held-out loss curve too
                    val_losses.append(float(loss_fn(probe(x_val).squeeze(1), y_val))) # Held-out loss after this step's update
    return probe, val_aucs # Return the probe and the curve


def fit_scaling(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and spread of every feature, used to rescale inputs to mean 0 and spread 1.

    Args:
        x: Inputs, shape (examples, features).

    Returns:
        (mean of each feature, spread of each feature). A new input h is rescaled as
        (h - mean) / spread.
    """
    centre = x.mean(axis=0) # Mean of each feature
    spread = x.std(axis=0) + 1e-6 # Spread (+ tiny value so a constant feature does not divide by 0)
    return centre, spread


def standardize(x: np.ndarray, fit: np.ndarray, apply: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    """Rescale features to mean 0 and spread 1, using only the `fit` examples' statistics.

    Hidden-state values differ a lot in scale between layers, so every feature is rescaled.

    Args:
        x: Inputs, shape (examples, features).
        fit: Boolean mask of the examples whose mean and spread are used.
        apply: Boolean mask of a second set of examples, scaled the same way.

    Returns:
        The rescaled `fit` examples and the rescaled `apply` examples, as tensors.
    """
    centre, spread = fit_scaling(x[fit]) # Statistics of the fit examples only
    first = torch.tensor((x[fit] - centre) / spread, dtype=torch.float32) # Rescaled fit examples
    second = torch.tensor((x[apply] - centre) / spread, dtype=torch.float32) # Same scaling for the others
    return first, second


def choose_settings(x: np.ndarray, y: np.ndarray, fold_ids: np.ndarray, test_fold: int) -> tuple[float, int]:
    """Pick the L2 penalty and step count for one training set, without its test facts.

    One fold of the training set (the fold after the test fold) is held out. A probe is
    trained on the remaining training folds for every penalty in PROBE_WEIGHT_DECAYS, and
    the penalty and step with the highest AUC on the held-out fold are returned. AUC, not
    loss, is used because the results are about ranking: the loss keeps improving as a
    stronger penalty pulls every prediction toward the base rate, even when ranking does not.

    Args:
        x: Inputs, shape (examples, features).
        y: Targets, 0 or 1.
        fold_ids: The fold of each example.
        test_fold: The fold being tested, which is never looked at here.

    Returns:
        (weight decay, number of steps).
    """
    held_out = (test_fold + 1) % PROBE_FOLDS # A training fold to tune on
    tune = fold_ids == held_out # Its examples
    fit = (fold_ids != test_fold) & ~tune # The rest of the training set
    if not tune.any() or len(set(y[fit])) < 2: # Nothing to tune on, or one class only
        return PROBE_WEIGHT_DECAYS[0], PROBE_STEPS # Fall back to the first penalty, every step
    x_fit, x_tune = standardize(x, fit, tune) # Scaled with the fitting examples only
    y_fit = torch.tensor(y[fit], dtype=torch.float32) # Their targets
    y_tune = torch.tensor(y[tune], dtype=torch.float32)
    best = (-math.inf, PROBE_WEIGHT_DECAYS[0], PROBE_STEPS) # (AUC, penalty, steps)
    for weight_decay in PROBE_WEIGHT_DECAYS: # Sweep over penalties
        _, curve = train_probe(x_fit, y_fit, weight_decay, PROBE_STEPS, x_tune, y_tune) # Held-out AUC after each step
        step = int(np.nanargmax(curve)) # Best step (0-based; the first one if tied)
        if curve[step] > best[0]: # Better than anything so far
            best = (curve[step], weight_decay, step + 1) # Steps counted from 1
    return best[1], best[2] # The chosen penalty and step count


def out_of_fold(x: np.ndarray, y: np.ndarray, folds: list[int], tune: bool = True) -> tuple[np.ndarray, list[tuple[float, int]]]:
    """Predict every example with a probe trained on the other folds.

    For each test fold, the L2 penalty and step count are first chosen on the training
    folds alone (choose_settings), then a probe with those settings is trained on all of
    the training folds.

    Args:
        x: Inputs, shape (examples, features).
        y: Targets, 0 or 1.
        folds: The fold of each example (from its fact).
        tune: If False, skip the tuning and use the first penalty for every step. Used for
            the m-only baseline: with one input it cannot overfit, and its held-out AUC is
            the same at every step once the weight has the right sign, so tuning would pick
            the first such step and stop some folds before the weight turns around.

    Returns:
        p for every example (the predicted probability that the answer is true), and the
        (weight decay, steps) chosen for each test fold.
    """
    probs = np.zeros(len(y)) # Filled in fold by fold
    fold_ids = np.array(folds) # For boolean masks
    chosen: list[tuple[float, int]] = [] # Settings picked for each fold
    for fold in range(PROBE_FOLDS): # Each fold is the test set once
        test = fold_ids == fold # Examples of the test facts
        train = ~test # Everything else
        if not test.any() or len(set(y[train])) < 2: # Nothing to test, or training data has one class only
            probs[test] = mean([float(v) for v in y[train]]) # Fall back to the training base rate
            continue
        if tune: # Hidden-state probes
            weight_decay, steps = choose_settings(x, y, fold_ids, fold) # Settings from the training folds only
        else: # m-only baseline
            weight_decay, steps = PROBE_WEIGHT_DECAYS[0], PROBE_STEPS # Fixed settings, trained to the end
        chosen.append((weight_decay, steps)) # Keep them for the report
        x_train, x_test = standardize(x, train, test) # Scaled with the training folds only
        probe, _ = train_probe(x_train, torch.tensor(y[train], dtype=torch.float32), weight_decay, steps) # Train on the other folds
        with torch.no_grad(): # No gradients needed to predict
            probs[test] = torch.sigmoid(probe(x_test).squeeze(1)).numpy() # p for the test facts
    return probs, chosen # Return the predictions and the chosen settings


def data_path(layer: int) -> Path:
    """Where one layer's training data is stored.

    Args:
        layer: Layer number, counted from 1.

    Returns:
        The .npz path.
    """
    return PROBE_DATA / f"layer{layer}.npz"


def probe_path(layer: int) -> Path:
    """Where the trained probe for one layer is stored (demo.py reads it).

    Args:
        layer: Layer number, counted from 1.

    Returns:
        The .npz path.
    """
    return PROBE_DATA / f"probe_layer{layer}.npz"


def save_probe(path: Path, probe: SavedProbe) -> None:
    """Write a trained probe and its scaling to one .npz file.

    Args:
        path: Output file.
        probe: The probe, as train_probe.py builds it.
    """
    path.parent.mkdir(parents=True, exist_ok=True) # Create the folder if needed
    np.savez(path, layer=probe["layer"], weight=probe["weight"], bias=probe["bias"], mean=probe["mean"], std=probe["std"],
             test_fold=probe["test_fold"], test_facts=np.array(probe["test_facts"]), epochs=probe["epochs"],
             weight_decay=probe["weight_decay"]) # Plain arrays, so loading needs no pickle


def load_probe(path: Path) -> SavedProbe:
    """Read a probe written by save_probe.

    Args:
        path: The .npz file.

    Returns:
        The probe and its scaling.

    Raises:
        FileNotFoundError: If the file does not exist (run train_probe.py first).
    """
    data = np.load(path) # Lazy: arrays are read on access
    return {"layer": int(data["layer"]), "weight": data["weight"], "bias": float(data["bias"]),
            "mean": data["mean"], "std": data["std"], "test_fold": int(data["test_fold"]),
            "test_facts": [str(f) for f in data["test_facts"]], "epochs": int(data["epochs"]),
            "weight_decay": float(data["weight_decay"])} # Back to Python numbers where they are single values


def probe_p(probe: SavedProbe, hidden: np.ndarray) -> float:
    """The probe's probability that the greedy answer is labelled true, for one prompt.

    Args:
        probe: A trained probe.
        hidden: The prompt's last-token hidden state at the probe's layer, shape (4096,).

    Returns:
        p, between 0 and 1.
    """
    scaled = (hidden.astype(np.float32) - probe["mean"]) / probe["std"] # Same scaling as the training prompts
    logit = float(scaled @ probe["weight"]) + probe["bias"] # w . h + b
    return 1.0 / (1.0 + math.exp(-logit)) # Sigmoid


def plot_layers(table: list[list[float]], m_auc: float, control: list[float], leaky: list[float], path: str) -> None:
    """Two panels: probe AUC against layer (with baselines), and the m = 0 control accuracy.

    Args:
        table: One [layer, accuracy, AUC, within-m AUC] per layer.
        m_auc: AUC of the m-only baseline.
        control: Accuracy of the m = 0 control probe, one per layer.
        leaky: AUC with the random prompt split (diagnostic), one per layer.
        path: Output PNG.
    """
    layers = [int(t[0]) for t in table] # x values
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2)) # Side by side
    ax = axes[0] # Left panel: the main probe
    line(ax, layers, [t[2] for t in table], BLUE, "o", "probe AUC, all prompts") # Overall AUC
    line(ax, layers, [t[3] for t in table], ORANGE, "s", "probe AUC within the same m") # Within-m AUC
    ax.plot(layers, leaky, color=MUTED, linewidth=1.5, linestyle="-.", label="diagnostic: facts shared with training") # Leaky split, drawn quieter
    ax.axhline(m_auc, color=MUTED, linestyle="--", linewidth=1, label=f"m-only baseline ({m_auc:.2f})") # m-only baseline, overall
    ax.axhline(0.5, color=MUTED, linestyle=":", linewidth=1, label="chance, and m only within the same m (0.50)") # Chance
    ax.set_title("Probe AUC vs layer: true greedy answer", loc="left") # Title
    ax.set_xlabel("layer") # x axis
    ax.set_ylabel("AUC on held-out facts") # y axis
    ax.set_ylim(0.3, 1.02) # Room for the baselines
    ax = axes[1] # Right panel: the control
    line(ax, layers, control, AQUA, "^", "m = 0 control") # Control accuracy
    ax.axhline(0.5, color=MUTED, linestyle=":", linewidth=1) # Chance for two balanced groups
    ax.set_title("Knowledge probe: parametric vs extractive", loc="left") # Title
    ax.set_xlabel("layer") # x axis
    ax.set_ylabel("accuracy, m = 0 (held-out facts)") # y axis
    ax.set_ylim(0.3, 1.02) # Same scale as the left panel
    handles, texts = axes[0].get_legend_handles_labels() # Left panel's series and baselines
    fig.legend(handles, texts, loc="lower center", ncol=3, fontsize=8) # One legend under both panels
    fig.tight_layout(rect=(0, 0.14, 1, 1)) # Leave room for the legend
    fig.savefig(path, dpi=DPI) # Save
    plt.close(fig) # Free memory


def main() -> None:
    """Train the probes for every layer and write the tables and figure."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", help="folder name in results/, e.g. colab-l4-run1")
    parser.add_argument("--layers", type=int, nargs="+", help="layer numbers to train (default: all 32), e.g. --layers 25")
    parser.add_argument("--plot-only", action="store_true", help="redraw fig_probe_layers.png from probe_layers.csv without training")
    args = parser.parse_args()

    rows = load(args.run) # Every prompt of the run
    group_of = groups(rows) # Groups from Condition 1
    rag = rag_rows(rows) # The 360 RAG prompts
    y = np.array([1.0 if row["label"] == "true" else 0.0 for row in rag]) # Target: greedy answer is true
    ms = np.array([row["m"] for row in rag], dtype=float) # m of each prompt
    fold_of = fact_folds([row["fact"] for row in rag]) # fact -> fold
    folds = [fold_of[row["fact"]] for row in rag] # fold of each prompt

    base, _ = out_of_fold(ms.reshape(-1, 1), y, folds, tune=False) # m-only baseline (2 parameters, nothing to tune)
    base_acc = float(((base > 0.5) == (y == 1)).mean()) # Its accuracy
    base_auc = auc(base, y) # Its AUC
    out_dir = RESULTS / args.run / "analysis" # Output folder
    if args.plot_only: # Redraw the figure from the saved per-layer results (seconds, not hours)
        with open(out_dir / "probe_layers.csv", encoding="utf-8") as f: # Written by a full run
            saved = list(csv.DictReader(f)) # One dict per layer
        saved_table = [[float(r["layer"]), float(r["accuracy"]), float(r["auc"]), float(r["within_m_auc"])] for r in saved] # Same shape as `table` below
        plot_layers(saved_table, base_auc, [float(r["control_accuracy"]) for r in saved], [float(r["leaky_auc"]) for r in saved],
                    str(out_dir / "fig_probe_layers.png")) # Redraw
        print(f"redrew {out_dir / 'fig_probe_layers.png'}") # Say where
        return

    hidden = load_hidden(args.run, rag) # (prompts, 32, 4096)
    layers = [n - 1 for n in args.layers] if args.layers else list(range(hidden.shape[1])) # 0-based layers to train

    table: list[list[float]] = [] # [layer, accuracy, AUC, within-m AUC]
    settings: list[list[float]] = [] # [median steps, most common weight decay] chosen across the folds, per layer
    leaky: list[float] = [] # AUC with the random prompt split (diagnostic)
    mixed_folds = prompt_folds(len(rag)) # Folds that ignore facts
    for layer in layers: # One probe per layer
        probs, chosen = out_of_fold(hidden[:, layer, :], y, folds) # Held-out predictions and the settings each fold chose
        accuracy = float(((probs > 0.5) == (y == 1)).mean()) # Share predicted correctly
        table.append([layer + 1, accuracy, auc(probs, y), within_m_auc(probs, y, ms)]) # Layers numbered from 1
        decays = [decay for decay, _ in chosen] # Penalty chosen in each fold
        settings.append([median([steps for _, steps in chosen]), max(set(decays), key=decays.count)]) # Typical choice
        leaky_probs, _ = out_of_fold(hidden[:, layer, :], y, mixed_folds) # Same probe, facts shared between train and test
        leaky.append(auc(leaky_probs, y))
        print(f"layer {layer + 1:2d}  acc {accuracy:.2f}  AUC {table[-1][2]:.2f}  within-m AUC {table[-1][3]:.2f}  "
              f"leaky AUC {leaky[-1]:.2f}  folds chose {chosen}") # Progress

    index = {(row["fact"], row["wording"], row["m"]): i for i, row in enumerate(rag)} # Find a prompt by its identifiers
    middle = hidden.shape[1] // 2 # Array index 16 = layer 17 of 32 (row i is layer i + 1), for the size comparison
    by_edit, by_wording = [], [] # Distances between two prompts' vectors
    for (fact, wording, m), i in index.items(): # Sweep over prompts
        if m == 0: # Compare from each clean prompt
            by_edit.append(float(np.linalg.norm(hidden[i, middle] - hidden[index[(fact, wording, K)], middle]))) # Same fact and wording, all 5 passages edited
            if wording > 0: # Same fact, another wording
                by_wording.append(float(np.linalg.norm(hidden[i, middle] - hidden[index[(fact, 0, 0)], middle])))
    facts = sorted({row["fact"] for row in rag}) # Fact ids
    by_fact = [float(np.linalg.norm(hidden[index[(a, 0, 0)], middle] - hidden[index[(b, 0, 0)], middle]))
               for a, b in zip(facts, facts[1:])] # Neighbouring facts, first wording, clean

    clean = [i for i, row in enumerate(rag) if row["m"] == 0 and group_of[row["fact"]] != "mixed"] # Control: clean prompts, two groups only
    y_control = np.array([1.0 if group_of[rag[i]["fact"]] == "parametric" else 0.0 for i in clean]) # 1 = parametric
    control = [] # Accuracy per layer
    for layer in layers: # One control probe per layer
        probs, _ = out_of_fold(hidden[clean, layer, :], y_control, [folds[i] for i in clean]) # Held-out predictions
        control.append(float(((probs > 0.5) == (y_control == 1)).mean())) # Accuracy

    if args.layers: # A test run on some layers: print only, so the full tables are not overwritten
        for layer, accuracy in zip(layers, control): # Control accuracy per tested layer
            print(f"control layer {layer + 1}: accuracy {accuracy:.2f}")
        return
    out_dir.mkdir(exist_ok=True) # Create it if needed
    write_csv(out_dir / "probe_layers.csv", ["layer", "accuracy", "auc", "within_m_auc", "control_accuracy", "leaky_auc",
                                             "median_steps", "weight_decay"],
              [t + [c, d] + s for t, c, d, s in zip(table, control, leaky, settings)]) # One line per layer
    best = max(table, key=lambda t: t[3]) # Layer with the highest within-m AUC
    out = [f"# Probe pilot: {args.run}", "",
           f"{len(rag)} RAG prompts from {len(fold_of)} facts; target = greedy answer labelled true "
           f"({int(y.sum())} of {len(y)}). {PROBE_FOLDS} folds split by fact; every prompt is predicted by a probe "
           f"that never saw its fact. Adam, learning rate {PROBE_LR}. In each training set, one fold of training facts "
           f"is held out to choose the weight decay (from {PROBE_WEIGHT_DECAYS}) and the number of full-batch steps "
           f"(up to {PROBE_STEPS}); the probe is then trained on the whole training set. "
           f"Written by `python -m crag.probes`.", "",
           f"m-only baseline (not tuned: weight decay {PROBE_WEIGHT_DECAYS[0]}, {PROBE_STEPS} steps): accuracy {base_acc:.2f}, "
           f"AUC {base_auc:.2f}, within-m AUC 0.50 (by construction).", "",
           f"Best layer by within-m AUC: layer {int(best[0])} (accuracy {best[1]:.2f}, AUC {best[2]:.2f}, within-m AUC {best[3]:.2f}).", "",
           f"m = 0 control (parametric vs extractive, {len(clean)} clean prompts, chance about "
           f"{max(y_control.mean(), 1 - y_control.mean()):.2f}): best accuracy {max(control):.2f} "
           f"at layer {control.index(max(control)) + 1}.", "",
           f"Diagnostic, random prompt split (facts shared between training and test, so NOT a result): "
           f"best AUC {max(leaky):.2f} at layer {leaky.index(max(leaky)) + 1}.", "",
           f"How far the layer-{middle + 1} vector moves (mean distance; mean vector length "
           f"{float(np.linalg.norm(hidden[:, middle], axis=1).mean()):.1f}): editing all 5 passages {mean(by_edit):.1f}, "
           f"another wording of the same question {mean(by_wording):.1f}, another fact {mean(by_fact):.1f}."] # Header and headline numbers
    per_layer = [[int(t[0]), t[1], t[2], t[3], c, d, int(s[0]), s[1]] for t, c, d, s in zip(table, control, leaky, settings)] # Layer number as a whole number
    out += md_table(["layer", "accuracy", "AUC", "within-m AUC", "control accuracy", "leaky AUC (diagnostic)",
                     "median steps", "weight decay"], per_layer) # Per-layer table
    (out_dir / "probes.md").write_text("\n".join(out) + "\n", encoding="utf-8") # Save the tables
    plot_layers(table, base_auc, control, leaky, str(out_dir / "fig_probe_layers.png")) # Save the figure
    print(f"wrote {out_dir}") # Say where


if __name__ == "__main__":
    main()
