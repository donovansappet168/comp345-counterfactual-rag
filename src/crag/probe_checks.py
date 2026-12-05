"""Checks on the layer-28 probe: what did it learn, and is logistic regression the limit?

    python -m crag.probe_checks          # about 22 minutes on a laptop CPU, from committed data only

Every probe here is split by fact (5 folds) and tuned inside each training set, exactly like
crag.probes. The data is results/colab-l4-full/probe_data/layer28.npz, which is in git, so the
hidden-state folder is not needed.

Checks (Section 7.6 of the report):
    A  m + probe     a logistic regression on [m, the probe's score]: does the hidden state add
                     anything beyond m? The probe scores it learns from are themselves out of fold
                     (an inner split), so no fact's label leaks. A 95% interval on the gain over
                     m alone comes from resampling facts.
    B  minus fact    the probe on each hidden state minus its fact's average (no labels used):
                     how much of what the probe knows is about the fact?
    C  MLP           a network with one hidden layer (4096 -> 64 -> 1): is linearity the limit?
    C2 soft target   a linear model trained on the sampled true-answer rate (squared error)
                     instead of the greedy label.
    D  conflict      probes that predict the passages instead of the answer: passages disagree
                     (m = 1 to 4) vs agree (m = 0 or 5), one edit vs none, five edits vs none.

Output, in results/<run>/analysis/:
    probe_checks.csv    one line per check (results.py prints it)
    probe_checks.md     the same table, with the A interval
"""

import time

import numpy as np
import torch

from crag.analyze import auc, load, md_table, rag_rows, within_m_auc, write_csv
from crag.config import (BOOTSTRAP_ROUNDS, FINAL_RUN, MLP_HIDDEN, MLP_LR, PROBE_DATA, PROBE_DECAY, PROBE_EPOCHS,
                         PROBE_FOLDS, PROBE_LAYER, PROBE_LR, PROBE_STEPS, PROBE_WEIGHT_DECAYS, RESULTS, SEED)
from crag.probes import data_path, out_of_fold, standardize, train_probe


def subtract_fact_means(x: np.ndarray, facts: np.ndarray) -> np.ndarray:
    """Subtract each fact's average hidden state from its prompts, which removes what makes facts differ.

    Uses no labels: the average is over all 18 prompts of the fact.

    Args:
        x: Hidden states, shape (prompts, 4096).
        facts: The fact of each prompt.

    Returns:
        The centred hidden states, same shape.
    """
    centred = x.copy() # Leave the input as it is
    for fact in np.unique(facts): # Sweep over facts
        rows = facts == fact # The fact's prompts
        centred[rows] -= x[rows].mean(axis=0) # Remove the fact's average vector
    return centred # Return the centred states


def make_model(kind: str, n_inputs: int) -> torch.nn.Module:
    """Build the model for a check: "mlp" (one hidden layer) or "linear" (for the soft target).

    Args:
        kind: "mlp" or "linear".
        n_inputs: Number of input features.

    Returns:
        The untrained model, with the same starting weights every time.
    """
    torch.manual_seed(SEED) # Same starting weights every time
    if kind == "mlp": # Nonlinear probe
        return torch.nn.Sequential(torch.nn.Linear(n_inputs, MLP_HIDDEN), torch.nn.ReLU(), torch.nn.Linear(MLP_HIDDEN, 1))
    return torch.nn.Linear(n_inputs, 1) # Linear model


def train_model(kind: str, x: torch.Tensor, target: torch.Tensor, weight_decay: float, steps: int,
                x_val: torch.Tensor | None = None, labels_val: np.ndarray | None = None) -> tuple[torch.nn.Module, list[float]]:
    """Train an MLP probe (BCE on the label) or a linear model (squared error on the true-answer rate).

    Args:
        kind: "mlp" or "linear".
        x: Inputs, already standardized.
        target: 0/1 labels for "mlp"; true-answer rates (0 to 1) for "linear".
        weight_decay: The L2 penalty for Adam.
        steps: Number of full-batch Adam steps.
        x_val: Optional held-out inputs, to score after each step.
        labels_val: Their greedy labels (0 or 1), used for the held-out AUC.

    Returns:
        The trained model, and the held-out AUC after each step (empty without held-out data).
    """
    model = make_model(kind, x.shape[1]) # Fresh model
    lr = MLP_LR if kind == "mlp" else PROBE_LR # The MLP has far more weights, so it takes smaller steps
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay) # Adam with an L2 penalty
    loss_fn = torch.nn.BCEWithLogitsLoss() if kind == "mlp" else torch.nn.MSELoss() # Label vs rate
    curve: list[float] = [] # Held-out AUC after each step
    for _ in range(steps): # Full-batch training
        optimizer.zero_grad() # Clear old gradients
        loss = loss_fn(model(x).squeeze(1), target) # Loss on all training prompts
        loss.backward() # Gradients
        optimizer.step() # Update the weights
        if x_val is not None and labels_val is not None: # If there is held-out data to track
            with torch.no_grad(): # No gradients needed to score
                curve.append(auc(model(x_val).squeeze(1).numpy(), labels_val)) # How well it ranks held-out facts now
    return model, curve # Return the model and the curve


def tuned_out_of_fold(kind: str, inputs: np.ndarray, target: np.ndarray, labels: np.ndarray, fold_ids: np.ndarray) -> np.ndarray:
    """Score every prompt with a model trained on the other folds, tuned like crag.probes.choose_settings.

    Inside each training set, the fold after the test fold is held out; the L2 penalty and
    step count with the highest held-out AUC (against the greedy label) are then used to train
    on the whole training set.

    Args:
        kind: "mlp" or "linear".
        inputs: Inputs, shape (prompts, features).
        target: What the model is trained on (labels for "mlp", rates for "linear").
        labels: Greedy labels (0 or 1), used to pick the settings.
        fold_ids: The fold of each prompt.

    Returns:
        A score for every prompt (higher = more likely to stay true).
    """
    scores = np.zeros(len(labels)) # Filled in fold by fold
    for fold in range(PROBE_FOLDS): # Each fold is the test set once
        test = fold_ids == fold # The test facts' prompts
        train = ~test # Everything else
        tune = fold_ids == (fold + 1) % PROBE_FOLDS # A training fold to tune on
        fit = train & ~tune # The rest of the training set
        x_fit, x_tune = standardize(inputs, fit, tune) # Scaled with the fitting prompts only
        best = (-np.inf, PROBE_WEIGHT_DECAYS[0], PROBE_STEPS) # (AUC, penalty, steps)
        for weight_decay in PROBE_WEIGHT_DECAYS: # Sweep over penalties
            _, curve = train_model(kind, x_fit, torch.tensor(target[fit], dtype=torch.float32), weight_decay, PROBE_STEPS,
                                   x_tune, labels[tune]) # Held-out AUC after each step
            step = int(np.nanargmax(curve)) # Best step (0-based)
            if curve[step] > best[0]: # Better than anything so far
                best = (curve[step], weight_decay, step + 1) # Steps counted from 1
        x_train, x_test = standardize(inputs, train, test) # Scaled with the training folds only
        model, _ = train_model(kind, x_train, torch.tensor(target[train], dtype=torch.float32), best[1], best[2]) # Final fit
        with torch.no_grad(): # No gradients needed to score
            scores[test] = model(x_test).squeeze(1).numpy() # Scores for the test facts
    return scores # Return the scores


def fixed_probe_scores(x: np.ndarray, labels: np.ndarray, train: np.ndarray, test: np.ndarray) -> np.ndarray:
    """Train one logistic probe with layer 28's usual settings (PROBE_DECAY, PROBE_EPOCHS) and score the test prompts.

    Args:
        x: Hidden states.
        labels: Greedy labels (0 or 1).
        train: Mask of the training prompts.
        test: Mask of the prompts to score.

    Returns:
        p for the test prompts.
    """
    x_train, x_test = standardize(x, train, test) # Scaled with the training prompts only
    probe, _ = train_probe(x_train, torch.tensor(labels[train], dtype=torch.float32), PROBE_DECAY, PROBE_EPOCHS) # Train
    with torch.no_grad(): # No gradients needed to score
        return torch.sigmoid(probe(x_test).squeeze(1)).numpy() # p for the test prompts


def logit(p: np.ndarray) -> np.ndarray:
    """Turn probabilities into log-odds, so the combiner in check A sees a spread-out input.

    Args:
        p: Probabilities.

    Returns:
        log(p / (1 - p)), with p kept away from 0 and 1.
    """
    p = np.clip(p, 1e-6, 1 - 1e-6) # Avoid log(0)
    return np.log(p / (1 - p)) # Log-odds


def m_plus_probe(x: np.ndarray, labels: np.ndarray, ms: np.ndarray, fold_ids: np.ndarray) -> tuple[np.ndarray, list[float]]:
    """Check A: a logistic regression on [m, probe log-odds], everything out of fold.

    For each test fold, the training prompts' probe scores come from an inner split (each
    training fold scored by a probe trained on the other training folds), so the combiner
    never sees a score from a probe that was trained on those prompts' facts.

    Args:
        x: Hidden states.
        labels: Greedy labels (0 or 1).
        ms: m of each prompt.
        fold_ids: The fold of each prompt.

    Returns:
        The combined model's p for every prompt, and the weight each fold's combiner gives
        the probe score (positive = a higher probe score makes a true answer more likely).
    """
    combined = np.zeros(len(labels)) # Filled in fold by fold
    probe_weights: list[float] = [] # The combiner's weight on the probe score, per fold
    for fold in range(PROBE_FOLDS): # Each fold is the test set once
        test = fold_ids == fold # The test facts' prompts
        train = ~test # Everything else
        inner = np.zeros(len(labels)) # Out-of-fold probe scores for the training prompts
        for other in range(PROBE_FOLDS): # Each training fold in turn
            if other == fold: # Skip the test fold
                continue
            hold = fold_ids == other # This training fold
            inner[hold] = fixed_probe_scores(x, labels, train & ~hold, hold) # Scored by a probe that never saw it
        features = np.zeros((len(labels), 2), dtype=np.float32) # Columns: m, probe log-odds
        features[:, 0] = ms # m
        features[train, 1] = logit(inner[train]) # Training prompts: inner scores
        features[test, 1] = logit(fixed_probe_scores(x, labels, train, test)) # Test prompts: probe trained on all training folds
        f_train, f_test = standardize(features, train, test) # Scaled with the training prompts only
        combiner, _ = train_probe(f_train, torch.tensor(labels[train], dtype=torch.float32), PROBE_WEIGHT_DECAYS[0],
                                  PROBE_STEPS) # Two inputs cannot overfit, so fixed settings
        with torch.no_grad(): # No gradients needed to predict
            combined[test] = torch.sigmoid(combiner(f_test).squeeze(1)).numpy() # p for the test facts
        probe_weights.append(float(combiner.weight.detach()[0, 1])) # Column 1 is the probe score
    return combined, probe_weights # Return the predictions and the weights


def gain_interval(better: np.ndarray, base: np.ndarray, labels: np.ndarray, facts: np.ndarray) -> tuple[float, float]:
    """95% interval on AUC(better) - AUC(base) from resampling facts (BOOTSTRAP_ROUNDS times).

    Args:
        better: Scores of the model being tested.
        base: Scores of the baseline.
        labels: Greedy labels (0 or 1).
        facts: The fact of each prompt.

    Returns:
        (low, high) of the gain.
    """
    rng = np.random.default_rng(SEED) # Same resamples every run
    unique = np.unique(facts) # The facts
    rows_of = {fact: np.where(facts == fact)[0] for fact in unique} # fact -> its prompts
    gains = [] # One gain per resample
    for _ in range(BOOTSTRAP_ROUNDS): # Resample facts with replacement
        rows = np.concatenate([rows_of[fact] for fact in rng.choice(unique, len(unique))]) # Their prompts
        gains.append(auc(better[rows], labels[rows]) - auc(base[rows], labels[rows])) # Gain on this resample
    low, high = np.percentile(gains, [2.5, 97.5]) # Middle 95%
    return float(low), float(high) # Return the interval


def main() -> None:
    """Run every check on layer PROBE_LAYER and write probe_checks.csv and .md."""
    start = time.time() # Time the run
    data = np.load(data_path(PROBE_LAYER)) # Committed layer-28 data
    x = data["x"].astype(np.float32) # Hidden states (stored as 16-bit)
    labels = data["y"].astype(float) # Greedy answer labelled true (1) or not (0)
    ms = data["m"].astype(float) # m of each prompt
    facts = data["fact"] # Fact of each prompt
    fold_ids = data["fold"].astype(int) # Fold of each prompt (split by fact)
    folds = [int(f) for f in fold_ids] # The same folds as a list, for crag.probes
    rate_of = {(row["fact"], row["wording"], row["m"]): row["true_rate"] for row in rag_rows(load(FINAL_RUN))} # Sampled rates
    rates = np.array([rate_of[(str(f), int(w), int(m))] for f, w, m in zip(facts, data["wording"], data["m"])], dtype=float)
    centred = subtract_fact_means(x, facts) # Hidden states minus each fact's average
    lines: list[list[object]] = [] # (check, description, prompts, AUC, within-m AUC)

    def add(check: str, text: str, scores: np.ndarray, target: np.ndarray, keep: np.ndarray | None = None,
            within: bool = True) -> None:
        """Score one check, add it to the table, and print it as it finishes.

        Args:
            check: Short id, e.g. "A".
            text: What the check is.
            scores: The check's score for each prompt it uses.
            target: What the scores should rank (the greedy label, or the passage target).
            keep: Mask of the prompts the check uses (default: all).
            within: Whether a within-m AUC makes sense (only for the greedy label over all m).
        """
        rows = keep if keep is not None else np.ones(len(target), dtype=bool) # Prompts the check uses
        within_value = within_m_auc(scores, target[rows], ms[rows]) if within else float("nan") # Only for the answer label
        lines.append([check, text, int(rows.sum()), auc(scores, target[rows]), within_value]) # The line
        print(f"{check:4s} {text:62s} AUC {lines[-1][3]:.3f}  within-m {within_value:.3f}  [{time.time() - start:.0f} s]", flush=True)

    m_only, _ = out_of_fold(ms.reshape(-1, 1), labels, folds, tune=False) # m-only baseline
    add("base", "m alone (within-m is 0.50 by construction for one model)", m_only, labels, within=False)
    probe, _ = out_of_fold(x, labels, folds) # The report's layer-28 probe
    add("base", f"probe, layer {PROBE_LAYER} (as in the report)", probe, labels)
    combined, probe_weights = m_plus_probe(x, labels, ms, fold_ids) # Check A
    add("A", "m + probe", combined, labels)
    low, high = gain_interval(combined, m_only, labels, facts) # Is the gain real?
    print(f"     gain over m alone: {auc(combined, labels) - auc(m_only, labels):.3f}, 95% interval [{low:.3f}, {high:.3f}]", flush=True)
    positive = sum(1 for weight in probe_weights if weight > 0) # Folds where a higher probe score raises p
    print(f"     probe weight positive in {positive} of {len(probe_weights)} folds", flush=True)
    centred_probe, _ = out_of_fold(centred, labels, folds) # Check B
    add("B", "probe on hidden state minus its fact's average", centred_probe, labels)
    add("C", f"MLP probe (4096 -> {MLP_HIDDEN} -> 1)", tuned_out_of_fold("mlp", x, labels, labels, fold_ids), labels) # Check C
    add("C2", "linear model on the sampled true-answer rate", tuned_out_of_fold("linear", x, rates, labels, fold_ids), labels) # Check C2
    conflict = ((ms >= 1) & (ms <= 4)).astype(float) # Passages disagree (some edited, some not)
    add("D", "passages disagree (m 1-4) vs agree (m 0 or 5)", out_of_fold(x, conflict, folds)[0], conflict, within=False)
    add("D", "same, on hidden state minus its fact's average", out_of_fold(centred, conflict, folds)[0], conflict, within=False)
    for low_m, high_m in [(0, 1), (0, 5)]: # One edit vs none, five edits vs none
        keep = (ms == low_m) | (ms == high_m) # The two doses only
        target = (ms == high_m).astype(float) # 1 = more edits
        scores, _ = out_of_fold(x[keep], target[keep], [f for f, k in zip(folds, keep) if k]) # Probe on those prompts
        add("D", f"m = {high_m} vs m = {low_m}", scores, target, keep=keep, within=False)

    out_dir = RESULTS / FINAL_RUN / "analysis" # Output folder
    header = ["check", "description", "prompts", "AUC", "within-m AUC"] # Column names
    write_csv(out_dir / "probe_checks.csv", header, lines) # For results.py
    text = [f"# Probe checks, layer {PROBE_LAYER}", "",
            "Every probe is split by fact (5 folds) and tuned inside each training set. Written by "
            "`python -m crag.probe_checks` from the committed layer data.", "",
            f"Check A gain over m alone: {auc(combined, labels) - auc(m_only, labels):.3f}, 95% interval "
            f"[{low:.3f}, {high:.3f}] ({BOOTSTRAP_ROUNDS} fact resamples).", "",
            f"Check A probe weight positive in {positive} of {len(probe_weights)} folds.", ""] # Header
    text += md_table(header, lines) # The table
    (out_dir / "probe_checks.md").write_text("\n".join(text) + "\n", encoding="utf-8") # Save
    print(f"wrote {out_dir / 'probe_checks.md'} in {time.time() - start:.0f} s") # Say where


if __name__ == "__main__":
    main()
