"""Loss curves of the layer-28 probe (Figure 5 of the report): why the strong L2 penalty?

    PYTHONPATH=src python -m crag.probe_loss     # about a minute on a laptop CPU, from committed data only

The data is results/colab-l4-full/probe_data/layer28.npz (in git), so the hidden-state folder
is not needed. For test fold config.LOSS_FOLD, choose_settings() picks the L2 penalty and step
count on held-out training facts, exactly as crag.probes does (the test facts are never looked
at). The probe is then trained on the 4 training folds for PROBE_STEPS steps, once with the
chosen penalty and once with the weakest penalty tried (0.01), recording the binary
cross-entropy loss on the training facts and on the test facts at every step. The weak penalty
lets the probe memorize its training facts: its training loss falls far below the tuned
probe's while its test loss climbs above 2. Always predicting 50% gives a loss of ln 2 = 0.69.

Output, in results/colab-l4-full/analysis/:
    fig_probe_loss.png   loss against Adam step at the chosen penalty, chosen step marked
    probe_loss.csv       training and test loss at the chosen step and at the last step, for
                         both penalties (results.py prints it)
"""

import matplotlib

matplotlib.use("Agg") # Draw to files only, no window
import matplotlib.pyplot as plt
import numpy as np
import torch

from crag.analyze import write_csv
from crag.config import FINAL_RUN, LOSS_FOLD, PROBE_LAYER, PROBE_STEPS, PROBE_WEIGHT_DECAYS, RESULTS
from crag.figures import BLUE, DPI, MUTED, ORANGE
from crag.probes import choose_settings, data_path, standardize, train_probe


def loss_curves(x: np.ndarray, y: np.ndarray, fold_ids: np.ndarray, weight_decay: float) -> tuple[list[float], list[float]]:
    """Train on every fold but LOSS_FOLD for PROBE_STEPS steps and record both losses.

    Args:
        x: Hidden states, shape (prompts, 4096).
        y: Targets, 1 if the greedy answer is labelled true.
        fold_ids: The fold of each prompt (split by fact).
        weight_decay: The L2 penalty.

    Returns:
        The training loss and the test-fold loss at each step. The training loss is
        measured before the step's update and the test loss after the update, as in
        crag.probes.train_probe.
    """
    test = fold_ids == LOSS_FOLD # The test facts' prompts
    train = ~test # The other 4 folds
    x_train, x_test = standardize(x, train, test) # Scaled with the training prompts only
    y_train = torch.tensor(y[train], dtype=torch.float32) # Training targets
    y_test = torch.tensor(y[test], dtype=torch.float32) # Test targets
    train_loss: list[float] = [] # Filled by train_probe
    test_loss: list[float] = [] # Filled by train_probe
    train_probe(x_train, y_train, weight_decay, PROBE_STEPS, x_test, y_test, train_loss, test_loss) # Same training as the report's probes
    return train_loss, test_loss


def plot(train_loss: list[float], test_loss: list[float], weight_decay: float, steps: int, path: str) -> None:
    """Draw the training and test loss against Adam step, with the chosen step marked.

    Args:
        train_loss: Training loss at each step.
        test_loss: Test-fold loss at each step.
        weight_decay: The L2 penalty, for the title.
        steps: The step count chosen on held-out training facts.
        path: Where to save the PNG.
    """
    fig, ax = plt.subplots(figsize=(6.4, 3.6)) # One panel
    steps_axis = range(1, len(train_loss) + 1) # Steps counted from 1
    ax.plot(steps_axis, train_loss, color=BLUE, lw=2, label="training facts (4 folds)") # Training loss
    ax.plot(steps_axis, test_loss, color=ORANGE, lw=2, label="held-out facts (1 fold)") # Test-fold loss
    ax.axvline(steps, color=MUTED, lw=1, ls="--") # The step chosen on the validation fold
    ax.text(steps + 6, 0.7, f"chosen stop: step {steps}", color=MUTED, fontsize=8, transform=ax.get_xaxis_transform()) # Label below the legend
    ax.set_xlabel("Adam step") # x axis
    ax.set_ylabel("BCE loss") # y axis
    ax.set_title(f"Layer-{PROBE_LAYER} probe loss vs Adam step (L2 {weight_decay:g}, fold {LOSS_FOLD})", loc="left") # Title
    ax.legend(fontsize=8) # Legend
    fig.tight_layout() # Fit the labels
    fig.savefig(path, dpi=DPI) # Save
    plt.close(fig) # Free the figure


def main() -> None:
    """Choose the penalty for one fold, record both loss curves, and write the figure and CSV."""
    data = np.load(data_path(PROBE_LAYER)) # Committed layer-28 data
    x = data["x"].astype(np.float32) # Hidden states (stored as 16-bit)
    y = data["y"].astype(float) # Greedy answer labelled true (1) or not (0)
    fold_ids = data["fold"].astype(int) # Fold of each prompt (split by fact)
    weight_decay, steps = choose_settings(x, y, fold_ids, LOSS_FOLD) # Chosen on training facts only
    print(f"fold {LOSS_FOLD}: chose L2 {weight_decay:g} and {steps} steps on held-out training facts") # The tuned setting

    lines: list[list[object]] = [] # (setting, L2, step, training loss, test loss)
    curves: dict[float, tuple[list[float], list[float]]] = {} # L2 -> (training loss, test loss)
    for name, decay in [("tuned", weight_decay), ("weak", PROBE_WEIGHT_DECAYS[0])]: # The chosen penalty, then the weakest
        curves[decay] = loss_curves(x, y, fold_ids, decay) # Both curves for this penalty
        for step in [steps, PROBE_STEPS]: # At the chosen step and at the last step
            train_loss, test_loss = curves[decay] # This penalty's curves
            lines.append([name, decay, step, round(train_loss[step - 1], 3), round(test_loss[step - 1], 3)]) # Steps counted from 1
            print(f"  L2 {decay:g} ({name}), step {step}: training loss {train_loss[step - 1]:.3f}, "
                  f"test-fold loss {test_loss[step - 1]:.3f}") # The numbers the report quotes

    out_dir = RESULTS / FINAL_RUN / "analysis" # Output folder
    write_csv(out_dir / "probe_loss.csv", ["setting", "weight_decay", "step", "training_loss", "test_loss"], lines) # For results.py
    plot(curves[weight_decay][0], curves[weight_decay][1], weight_decay, steps, str(out_dir / "fig_probe_loss.png")) # Figure 5
    print(f"wrote {out_dir / 'probe_loss.csv'} and fig_probe_loss.png") # Say where


if __name__ == "__main__":
    main()
