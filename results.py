"""Print the core numerical results of the full experiment.

Run from the repo root (no GPU, no model download, no extra setup beyond requirements.txt):

    python results.py

Everything is read from files in git: results/colab-l4-full/baseline.jsonl (every prompt,
answer, and label of the full run on a Colab L4 GPU), the hand labels in
results/colab-l4-full/labeling/, and the probe tables in results/colab-l4-full/analysis/.
The probe numbers are read from the saved probe run, because the hidden states it trained on
(about 1 GB) are not in git; `python -m crag.probes colab-l4-full` retrains them from those.

Labels: each answer keeps the scoring script's label (true / cf / both / neither), except
where we hand-labelled a "both" answer. AI-suggested labels are never used (no LLM judge).
"""

import csv
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src")) # Make the crag package importable without PYTHONPATH

import numpy as np # noqa: E402

from crag.analyze import (GREEDY_KINDS, auc, dose_table, fit_fact, flip_point, greedy_breakdown, groups, load, mean, rag_rows, # noqa: E402
                          reversed_pairs, step_drop_ci, step_drops, width, within_m_auc)
from crag.config import FINAL_RUN, K, RESULTS # noqa: E402
from crag.facts import load as load_facts # noqa: E402
from crag.schema import Row # noqa: E402
from crag.score import failure_type # noqa: E402

GROUPS = ["parametric", "extractive", "mixed"] # The three fact groups, in print order


def table(header: list[str], lines: list[list[object]]) -> None:
    """Print a table with lined-up columns. Floats get 2 decimals.

    Args:
        header: Column names.
        lines: One list of cells per row.
    """
    text = [[f"{c:.2f}" if isinstance(c, float) else str(c) for c in cells] for cells in lines] # Every cell as text
    widths = [max(len(row[i]) for row in [header] + text) for i in range(len(header))] # Widest cell per column
    print("  " + "  ".join(h.rjust(w) for h, w in zip(header, widths))) # Header
    print("  " + "  ".join("-" * w for w in widths)) # Divider
    for row in text: # One line per row
        print("  " + "  ".join(cell.rjust(w) for cell, w in zip(row, widths)))
    print() # Blank line after the table


def heading(title: str) -> None:
    """Print a section heading.

    Args:
        title: The section title.
    """
    print("=" * 78) # Rule above
    print(title) # Title
    print("=" * 78) # Rule below


def load_rows() -> list[Row]:
    """Load the full run with script labels plus hand labels only.

    analyze.load() fills in a "both" answer with its hand label, or with the AI suggestion
    where no hand label exists yet. Here every AI-filled answer goes back to the script's
    label, so no number below depends on an AI judgment.

    Returns:
        Every row of the full run.
    """
    rows = load(FINAL_RUN) # Script labels, with hand (and AI) labels filled in
    for row in rows: # Sweep over rows
        if row.get("label_source") == "ai": # Filled in from an AI suggestion
            row["label"] = row["script_label"] # Back to the script's own label
            row["failure"] = failure_type(row["greedy"], row["label"]) # Failure type to match
            row["label_source"] = "script"
    return rows # Return the rows


def header(rows: list[Row]) -> None:
    """Print what the numbers come from.

    Args:
        rows: Every row of the full run.
    """
    counts: dict[str, int] = {} # Label source -> greedy answers
    for row in rows: # Sweep over rows
        source = row.get("label_source", "script") # "script" or "hand"
        counts[source] = counts.get(source, 0) + 1
    heading("COMP 345: How much wrong retrieved context flips Llama 3.1 8B Instruct?")
    print(f"Run: results/{FINAL_RUN}/ ({len(rows)} prompts, 120 facts, Colab L4 GPU)")
    print(f"Greedy labels: {counts.get('script', 0)} from the scoring script, {counts.get('hand', 0)} by hand (no LLM judge)")
    print("Rates: 'true rate' = share of the 10 sampled answers that state only the true value.")
    print("       'truth-support' = share of greedy answers labelled true. m = edited passages (of 5).")
    print()


def groups_section(rows: list[Row], group_of: dict[str, str]) -> None:
    """Print Condition 1 (closed-book) groups and Condition 2 (clean passages).

    Args:
        rows: Every row of the full run.
        group_of: fact -> group from Condition 1.
    """
    heading("1. Fact groups (Condition 1, closed-book) and clean passages (Condition 2, m = 0)")
    lines: list[list[object]] = [] # One line per group
    for group in GROUPS: # Each group
        facts = [fact for fact, g in group_of.items() if g == group] # Its facts
        clean = [row for row in rag_rows(rows, facts) if row["m"] == 0] # Its clean prompts
        support = mean([1.0 if row["label"] == "true" else 0.0 for row in clean]) # Greedy share true
        lines.append([group, len(facts), len(clean), support, mean([row["true_rate"] or 0.0 for row in clean])]) # The line
    table(["group", "facts", "clean prompts", "truth-support", "true rate"], lines)
    print("  parametric = right closed-book on all 3 wordings; extractive = on none; mixed = 1 or 2.")
    print()


def dose_section(rows: list[Row], group_of: dict[str, str]) -> None:
    """Print the dose curve (Condition 3) for each group and all facts, with flip points.

    Args:
        rows: Every row of the full run.
        group_of: fact -> group from Condition 1.
    """
    heading("2. Dose: answers as m of the 5 passages are edited (Conditions 2 and 3)")
    for group in GROUPS + ["all"]: # Each group, then all facts together
        facts = None if group == "all" else [fact for fact, g in group_of.items() if g == group] # Facts to keep
        dose = dose_table(rag_rows(rows, facts)) # One line per m
        print(f"{group} ({len(facts) if facts else len(group_of)} facts)")
        table(["m", "prompts", "truth-support", "true rate", "cf rate", "both rate"],
              [[int(d["m"]), int(d["prompts"]), d["truth_support"], d["true_rate"], d["cf_rate"], d["both_rate"]] for d in dose])
        print(f"  flip point (first m below 50%): m = {flip_point(dose, 'truth_support')} by truth-support, "
              f"m = {flip_point(dose, 'true_rate')} by true rate")
        print()
    value_type_check(rows, group_of) # Does the kind of answer explain the group gap?


def value_type_check(rows: list[Row], group_of: dict[str, str]) -> None:
    """Print the truth-support rate by group and kind of answer (number or date vs name).

    Most extractive facts have a name as their answer and no parametric fact does, so the
    group gap could come from the kind of value. A fact counts as a number or date when its
    true value contains a digit (e.g. "1994", "July 1, 2020"), and as a name otherwise.

    Args:
        rows: Every row of the full run.
        group_of: fact -> group from Condition 1.
    """
    value_of = {fact["id"]: fact["true_value"] for fact in load_facts()} # fact -> true value
    print("Value-type check: truth-support rate by group and kind of answer")
    lines: list[list[object]] = [] # One line per (group, kind)
    for group in ["parametric", "extractive"]: # The two groups the hypothesis compares
        for kind in ["number or date", "name"]: # The two kinds of answer
            facts = [] # Facts of this group and kind
            for fact, g in group_of.items(): # Sweep over facts
                has_digit = re.search(r"\d", value_of[fact]) is not None # A number or date has a digit
                if g == group and has_digit == (kind == "number or date"): # Right group and kind
                    facts.append(fact)
            if not facts: # No parametric fact has a name answer
                continue
            dose = dose_table(rag_rows(rows, facts)) # One line per m
            lines.append([group, kind, len(facts)] + [d["truth_support"] for d in dose[1:4]]
                         + [str(flip_point(dose, "truth_support"))]) # Rates at m = 1 to 3, and the flip point
    table(["group", "answer", "facts", "m = 1", "m = 2", "m = 3", "flip point"], lines)
    print()


def fits_section(rows: list[Row], group_of: dict[str, str]) -> None:
    """Print the sigmoid fits r(m) = 1 / (1 + exp(s (m - m0))): threshold or gradual?

    Args:
        rows: Every row of the full run.
        group_of: fact -> group from Condition 1.
    """
    heading("3. Threshold or gradual? Sigmoid fit of the true rate against m")
    print("  width = 2 ln 9 / s = passages for the true rate to fall from 90% to 10% (<= 1: flips in one step)")
    print()
    lines: list[list[object]] = [] # One line per group
    for group in GROUPS + ["all"]: # Each group, then all
        facts = sorted(f for f, g in group_of.items() if group in ("all", g)) # Its facts
        pooled = [width(fit_fact(rag_rows(rows, [fact]))[0]) for fact in facts] # One fit per fact, 3 wordings pooled
        per_wording = [] # One fit per fact and wording
        for fact in facts: # Sweep over facts
            fact_rows = rag_rows(rows, [fact]) # Its 18 prompts
            for wording in sorted({row["wording"] for row in fact_rows}): # Each wording
                per_wording.append(width(fit_fact([row for row in fact_rows if row["wording"] == wording])[0])) # Its 6 prompts
        lines.append([group, len(facts), float(np.median(pooled)), float(np.median(per_wording)),
                      f"{sum(w <= 1 for w in per_wording)}/{len(per_wording)}"]) # The line
    table(["group", "facts", "median width (pooled)", "median width (per wording)", "one-step flips"], lines)


def position_section(rows: list[Row]) -> None:
    """Print the drop in the true rate when one more passage is edited, by which passage.

    Args:
        rows: Every row of the full run.
    """
    heading("4. Which passage matters: drop in the true rate when one more passage is edited")
    rag = rag_rows(rows) # Conditions 2 and 3
    drops = step_drops(rag) # Mean drop per passage
    ci = step_drop_ci(rag) # 95% interval by resampling facts
    sims = [mean([row["retrieval_scores"][k] for row in rag if row["m"] == 0]) for k in range(K)] # Mean similarity per slot
    table(["edited passage", "similarity", "mean drop", "95% low", "95% high"],
          [[f"Passage {k + 1}", sims[k], drops[k], ci[k][0], ci[k][1]] for k in range(K)])


def reversed_section(rows: list[Row]) -> None:
    """Print Condition 4 (stored as condition 5): does an edit matter because of its similarity or its position?

    Args:
        rows: Every row of the full run.
    """
    heading("5. Similarity vs. position (Condition 4: same edits, passages in reversed order)")
    pairs = reversed_pairs(rows, 1) # m = 1 pairs: one edited passage
    lines: list[list[object]] = [] # One line per retriever rank
    rates: dict[tuple[str, int], float] = {} # (condition, rank) -> true rate
    for k in range(K): # Each retriever rank of the edited passage
        matched = [pair for pair in pairs if pair[0].get("edited_slots") == [k]] # Pairs whose one edit has rank k + 1
        c3 = mean([pair[0]["true_rate"] or 0.0 for pair in matched]) # Shown at position k + 1
        c5 = mean([pair[1]["true_rate"] or 0.0 for pair in matched]) # Shown at position 5 - k
        rates[("c3", k)], rates[("c5", k)] = c3, c5 # Keep for the decomposition
        lines.append([k + 1, len(matched), k + 1, c3, K - k, c5]) # The line
    table(["edited rank", "pairs", "position (C3)", "true rate (C3)", "position (C4)", "true rate (C4)"], lines)
    # Model: rate = a + R(rank) + P(position). Comparing the most and least similar edits in
    # both orders separates the two: C3 differs by R and P together, C4 by R minus P.
    together = rates[("c3", K - 1)] - rates[("c3", 0)] # Rank 5 at position 5 minus rank 1 at position 1
    against = rates[("c5", K - 1)] - rates[("c5", 0)] # Rank 5 at position 1 minus rank 1 at position 5
    print(f"  Editing the most similar passage instead of the least similar: -{(together + against) / 2:.2f} true rate")
    print(f"  Showing the edit first instead of last:                         -{(together - against) / 2:.2f} true rate")
    print()


def probes_section(rows: list[Row]) -> None:
    """Print the probe results from the saved probe run (hidden states are not in git).

    Args:
        rows: Every row of the full run, for the yardstick from Llama's own sampled answers.
    """
    heading("6. Linear probes on the hidden states (saved run; 5 folds split by fact)")
    folder = RESULTS / FINAL_RUN / "analysis" # Where probes.py writes
    text = (folder / "probes.md").read_text(encoding="utf-8") # Headline numbers
    base = re.search(r"m-only baseline.*?accuracy ([\d.]+), AUC ([\d.]+)", text) # The m-only baseline line (any note before the numbers)
    with open(folder / "probe_layers.csv", encoding="utf-8", newline="") as f: # One line per layer
        layers = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]
    best = max(layers, key=lambda r: r["within_m_auc"]) # Best layer by within-m AUC
    top_auc = max(layers, key=lambda r: r["auc"]) # Best layer by overall AUC
    control = max(layers, key=lambda r: r["control_accuracy"]) # Best control layer
    if base: # The baseline line was found
        print(f"  m-only baseline: accuracy {base.group(1)}, AUC {base.group(2)}, within-m AUC 0.50 (by construction)")
    else: # probes.md changed its wording
        print("  m-only baseline: not found in probes.md")
    print(f"  best probe by within-m AUC: layer {int(best['layer'])}, AUC {best['auc']:.2f}, "
          f"within-m AUC {best['within_m_auc']:.2f}, accuracy {best['accuracy']:.2f}")
    if "median_steps" in best: # Runs that tune the L2 penalty and step count inside each training fold
        print(f"  its settings (chosen on held-out training facts): median {int(best['median_steps'])} Adam steps, "
              f"L2 penalty {best['weight_decay']:g}")
    print(f"  best probe by overall AUC: layer {int(top_auc['layer'])}, AUC {top_auc['auc']:.2f} "
          f"(compare with the m-only baseline above)")
    rag = rag_rows(rows) # The 2,160 RAG prompts the probes use
    labels = np.array([1.0 if row["label"] == "true" else 0.0 for row in rag]) # The probe target
    sampled = np.array([row["true_rate"] for row in rag], dtype=float) # Share of the 10 sampled answers that are true
    ms = np.array([row["m"] for row in rag], dtype=float) # m of each prompt
    print(f"  yardstick, Llama's own sampled answers as the predictor: AUC {auc(sampled, labels):.2f}, "
          f"within-m AUC {within_m_auc(sampled, labels, ms):.2f} (about the most the prompt can tell)")
    moves = re.search(r"How far the (layer-\d+) vector moves.*?editing all 5 passages ([\d.]+), "
                      r"another wording of the same question ([\d.]+), another fact ([\d.]+)", text) # Hidden-state distances
    if moves: # Written by probes.py
        print(f"  last-token vector at {moves.group(1)}, mean distance: all 5 passages edited {moves.group(2)}, "
              f"another wording {moves.group(3)}, another fact {moves.group(4)}")
    print(f"  knowledge probe (control in the proposal; parametric vs extractive at m = 0): accuracy {control['control_accuracy']:.2f} "
          f"at layer {int(control['layer'])}")
    print()
    table(["layer", "accuracy", "AUC", "within-m AUC", "knowledge-probe accuracy"],
          [[int(r["layer"]), r["accuracy"], r["auc"], r["within_m_auc"], r["control_accuracy"]]
           for r in layers if int(r["layer"]) % 4 == 1 or r is best or r is top_auc]) # Every 4th layer, plus the best ones
    checks = folder / "probe_checks.csv" # Written by python -m crag.probe_checks
    if checks.exists(): # The layer-28 checks have been run
        print()
        print("Checks on the layer-28 probe (python -m crag.probe_checks; split by fact):")
        with open(checks, encoding="utf-8", newline="") as f: # One line per check
            lines = [[row["check"], row["description"], int(row["prompts"]), float(row["AUC"]),
                      "" if row["within-m AUC"] in ("", "nan") else float(row["within-m AUC"])]
                     for row in csv.DictReader(f)] # Blank within-m where it does not apply
        table(["check", "description", "prompts", "AUC", "within-m AUC"], lines)
        gain = re.search(r"gain over m alone: ([\d.]+), 95% interval \[([\d.]+), ([\d.]+)\]",
                         (folder / "probe_checks.md").read_text(encoding="utf-8")) # Check A's interval
        if gain: # Found
            print(f"  check A gain over m alone: {gain.group(1)} (95% interval {gain.group(2)} to {gain.group(3)})")


def failure_section(rows: list[Row]) -> None:
    """Print the failure types of the greedy answers by m.

    Args:
        rows: Every row of the full run.
    """
    heading("7. Failure types of the greedy answers (Condition 3)")
    kinds = ["adopted counterfactual", "mixed", "other wrong answer", "refusal"] # Failure types (score.py)
    lines: list[list[object]] = [] # One line per m
    for m in range(1, K + 1): # Each dose
        at_m = [row for row in rag_rows(rows) if row["m"] == m] # Its prompts
        line: list[object] = [m, len(at_m)] # Dose and prompt count
        for kind in kinds: # One count per failure type
            line.append(sum(1 for row in at_m if row["failure"] == kind))
        lines.append(line) # Add the line
    table(["m", "prompts"] + kinds, lines)
    print()
    print("Which greedy answers name both values (hand labels split the script's \"both\" answers):")
    breakdown = greedy_breakdown(rag_rows(rows)) # Counts per kind at each m
    noticed = ["true, flags the other", "mixed", "cf, flags the other"] # Kinds that name both values
    lines = [] # One line per m
    for counts in breakdown: # Each dose
        line = [counts["m"]] # Dose
        for kind in GREEDY_KINDS: # One count per kind
            line.append(counts[kind])
        line.append(sum(counts[kind] for kind in noticed)) # Answers that notice the conflict
        lines.append(line) # Add the line
    table(["m"] + GREEDY_KINDS + ["name both values"], lines)


def main() -> None:
    """Print every section."""
    rows = load_rows() # The full run, script and hand labels only
    group_of = groups(rows) # Groups from Condition 1
    header(rows)
    groups_section(rows, group_of)
    dose_section(rows, group_of)
    fits_section(rows, group_of)
    position_section(rows)
    reversed_section(rows)
    probes_section(rows)
    failure_section(rows)


if __name__ == "__main__":
    main()
