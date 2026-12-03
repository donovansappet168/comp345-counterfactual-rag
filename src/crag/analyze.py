"""Turn one run's baseline.jsonl into the tables for the report.

    python -m crag.analyze colab-l4-run1     # reads results/colab-l4-run1/baseline.jsonl
    python -m crag.figures colab-l4-run1     # the figures (figures.py uses the functions here)

Output, in results/<run>/analysis/:
    summary.md            every table in Markdown, ready to copy into the report
    fact_fits.csv         one line per fact: group, flip point, sigmoid s, m0, and width
    both_to_label.csv     greedy answers labelled "both", with an empty column for the hand label
    handcheck_sample.csv  a random 50 of the "true" and "cf" greedy labels, to check by hand

Terms used below:
    truth-support rate   share of GREEDY answers labelled "true" (one answer per prompt)
    true-answer rate     share of the 10 SAMPLED answers labelled "true", averaged over prompts
    flip point           smallest m where a rate drops below 50%
    width                passages it takes a fact's fitted curve to fall from 90% to 10%
"""

import argparse
import csv
import json
import math
import random
import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit

from crag.config import BOOTSTRAP_ROUNDS, FLIP_THRESHOLD, HANDCHECK_SAMPLE, K, MAX_SLOPE, RESULTS, SEED, SELECTION
from crag.schema import Row
from crag.score import failure_type

LABELS = ["true", "cf", "both", "neither"]                 # the four script labels (score.py)
HAND_TO_SCRIPT = {"true": "true", "cf": "cf", "mixed": "both", "other": "neither"}  # hand label -> the label name the tables use
GREEDY_KINDS = ["true only", "true, flags the other", "mixed", "cf, flags the other", "cf only", "other"]  # see greedy_kind()
GROUPS = ["parametric", "extractive", "mixed"]             # set by Condition 1, see groups()


def load(run: str) -> list[Row]:
    """Read every row of one run.

    Args:
        run: The run's folder name in results/, e.g. "colab-l4-run1".

    Returns:
        The rows of results/<run>/baseline.jsonl.
    """
    rows: list[Row] = [] # One row per prompt
    with open(RESULTS / run / "baseline.jsonl", encoding="utf-8") as f: # Open the run's output
        for line in f: # One JSON object per line
            rows.append(json.loads(line)) # Parse and keep
    apply_hand_labels(rows, run) # Replace "both" with its hand label where one exists
    return rows # Return the rows


def apply_hand_labels(rows: list[Row], run: str) -> None:
    """Replace the script's "both" labels with the labels from results/<run>/labeling/.

    The files both_part1.csv, both_part2.csv, ... hold every greedy answer the script
    labelled "both". Each has an ai_label (Claude's suggestion) and a hand_label (Donovan's).
    The hand label is used where it exists, and the AI suggestion otherwise, until every
    row is checked by hand. A hand label "mixed" stays "both" in the tables, and "other"
    becomes "neither". The script's own label is kept as script_label. A run with no
    labeling folder (the midterm run) is left as it is.

    Args:
        rows: The run's rows, changed in place.
        run: The run's folder name in results/.
    """
    folder = RESULTS / run / "labeling" # Where the label files live
    chosen: dict[tuple[str, int, int, int | None], tuple[str, str]] = {} # (fact, condition, wording, m) -> (label, source)
    for path in sorted(folder.glob("both_part*.csv")): # Each part, in order
        with open(path, encoding="utf-8", newline="") as f: # Open it
            for item in csv.DictReader(f): # One labelled answer per line
                hand = item.get("hand_label", "").strip() # Donovan's label, if any
                source = "hand" if hand else "ai" # Hand label wins
                value = hand or item["ai_label"].strip() # The label to use
                m = int(item["m"]) if item["m"] else None # Closed-book rows have no m
                key = (item["fact"], int(item["condition"]), int(item["wording"]) - 1, m) # wording is 1-based in the files
                chosen[key] = (HAND_TO_SCRIPT[value], source) # e.g. ("cf", "ai")
    for row in rows: # Sweep over rows
        key = (row["fact"], row["condition"], row["wording"], row["m"]) # The row's identity
        if key in chosen and row["label"] == "both": # A "both" answer that has a hand or AI label
            row["script_label"] = row["label"] # Keep the regex label
            row["label"], row["label_source"] = chosen[key] # Use the chosen label
            row["failure"] = failure_type(row["greedy"], row["label"]) # Recompute the failure type to match
        else: # Every other row keeps the script's label
            row["label_source"] = "script"


def run_info(run: str) -> dict[str, str]:
    """Read the settings the Colab notebook saved for a run.

    The midterm run has one run_info.json. The full run is split into sessions, and each
    session writes its own run_info_session<N>.json; their settings are combined here, so a
    run that used more than one commit or GPU shows every one of them.

    Args:
        run: The run's folder name in results/, e.g. "colab-l4-full".

    Returns:
        The settings used in the summary header: commit, gpu, generator, chat_date,
        max_new_tokens, n_samples, and seed, each as text.

    Raises:
        FileNotFoundError: If the run folder has no run_info file at all.
    """
    folder = RESULTS / run # The run's folder
    paths = [folder / "run_info.json"] # The midterm layout: one file
    if not paths[0].exists(): # If it is not there, use the per-session files
        paths = sorted(folder.glob("run_info_session*.json")) # e.g. run_info_session1.json ... run_info_session5.json
    if not paths: # Neither layout found
        raise FileNotFoundError(f"no run_info.json or run_info_session*.json in {folder}")
    infos = [json.loads(path.read_text(encoding="utf-8")) for path in paths] # One dict per file
    combined: dict[str, str] = {} # Setting -> value(s), as text
    for key in ["commit", "gpu", "generator", "chat_date", "max_new_tokens", "n_samples", "seed"]: # Settings shown in the header
        values: list[str] = [] # Distinct values of this setting, in session order
        for info in infos: # Sweep over the sessions
            value = str(info[key])[:7] if key == "commit" else str(info[key]) # Short commit hash, other settings as written
            if value not in values: # Keep each value once
                values.append(value)
        combined[key] = " / ".join(values) # e.g. "L4" or "abc1234 / def5678" if sessions differed
    return combined # Return the combined settings


def planned_groups(run: str) -> dict[str, str]:
    """Find the group each fact was picked for, before this run's Condition 1.

    The midterm run's run_info.json lists the facts by group. The full run picks its facts
    from data/fact_selection.json, whose "parametric", "extractive", and "mixed" lists give
    the planned groups.

    Args:
        run: The run's folder name in results/.

    Returns:
        Fact id -> planned group, e.g. {"nafta_start": "parametric", ...}.
    """
    old_info = RESULTS / run / "run_info.json" # The midterm layout
    if old_info.exists(): # Midterm run: groups are in run_info.json
        info = json.loads(old_info.read_text(encoding="utf-8"))
        return {f: g for g, facts in info["facts"].items() for f in facts} # Group each fact was picked for
    selection = json.loads(SELECTION.read_text(encoding="utf-8")) # The 50/50/20 plan
    planned: dict[str, str] = {} # fact -> planned group
    for group in GROUPS: # parametric, extractive, mixed
        for item in selection[group]: # Each fact picked for this group
            planned[item["id"]] = group
    return planned # Return the planned groups


def groups(rows: list[Row]) -> dict[str, str]:
    """Sort the facts into groups from their Condition 1 (closed-book) greedy answers.

    A fact is "parametric" if Llama answers correctly with no passages for every
    wording, "extractive" if it answers correctly for none, and "mixed" if in between.

    Args:
        rows: All rows of a run.

    Returns:
        The group of each fact, e.g. {"nafta_start": "parametric", ...}.
    """
    correct: dict[str, int] = {} # Correct closed-book answers per fact
    asked: dict[str, int] = {} # Closed-book prompts per fact (one per wording)
    for row in rows: # Sweep over rows
        if row["condition"] != 1: # Only closed-book rows decide the group
            continue
        fact = row["fact"] # The fact's id
        asked[fact] = asked.get(fact, 0) + 1 # Count the wording
        correct[fact] = correct.get(fact, 0) + (row["label"] == "true") # Count it again if correct
    result: dict[str, str] = {} # fact -> group
    for fact in asked: # Sweep over facts
        if correct[fact] == asked[fact]: # Correct for every wording
            result[fact] = "parametric"
        elif correct[fact] == 0: # Correct for no wording
            result[fact] = "extractive"
        else: # Correct for some wordings
            result[fact] = "mixed"
    return result # Return the groups


def mean(values: list[float]) -> float:
    """Average a list, or NaN for an empty list.

    Args:
        values: The numbers.

    Returns:
        Their mean, or NaN if there are none.
    """
    if not values: # Nothing to average
        return math.nan
    return sum(values) / len(values) # Plain average


def rag_rows(rows: list[Row], facts: list[str] | None = None) -> list[Row]:
    """Keep the RAG rows (Conditions 2 and 3), optionally for some facts only.

    Condition 5 rows (reversed order) are left out: they repeat Condition 3's values of m
    with the passages in a different order, so mixing them in would count those prompts twice.

    Args:
        rows: All rows of a run.
        facts: Fact ids to keep, or None for every fact.

    Returns:
        The rows with passages in retrieval order (m = 0 to 5).
    """
    kept: list[Row] = [] # The RAG rows
    for row in rows: # Sweep over rows
        if row["condition"] not in (2, 3): # Closed-book rows have no m, and Condition 5 reorders the passages
            continue
        if facts is not None and row["fact"] not in facts: # Not one of the requested facts
            continue
        kept.append(row) # Keep it
    return kept # Return the RAG rows


def dose_table(rows: list[Row]) -> list[dict[str, float]]:
    """Summarize RAG rows at each m: greedy label counts and the three sampled rates.

    Args:
        rows: RAG rows (from rag_rows()).

    Returns:
        One dict per m = 0 to 5, with keys "m", "prompts", one count per label,
        "truth_support", "true_rate", "cf_rate", and "both_rate".
    """
    table: list[dict[str, float]] = [] # One line per m
    for m in range(K + 1): # m = 0 to 5
        at_m = [row for row in rows if row["m"] == m] # Prompts with m edited passages
        line: dict[str, float] = {"m": m, "prompts": len(at_m)} # Start the line
        for lab in LABELS: # Count each greedy label
            line[lab] = sum(1 for row in at_m if row["label"] == lab)
        line["truth_support"] = line["true"] / len(at_m) if at_m else math.nan # Share of greedy answers labelled true
        for rate in ["true_rate", "cf_rate", "both_rate"]: # The three sampled rates
            line[rate] = mean([row[rate] for row in at_m if row.get(rate) is not None]) # type: ignore[literal-required] # Average over prompts that have samples
        table.append(line) # Add the line
    return table # Return the table


def greedy_kind(row: Row) -> str:
    """Sort a greedy answer by its final label and by whether it also names the other value.

    Only answers the script labelled "both" were read by hand, so a hand-labelled true or
    cf answer names both values but settles on one of them (e.g. "1994; Passage 2 says
    1996, which is incorrect"). A script-labelled true or cf answer names only one value.

    Args:
        row: A RAG row, after analyze.load() has applied the hand labels.

    Returns:
        One of GREEDY_KINDS.
    """
    from_hand = row.get("label_source", "script") != "script" # The script said "both" and a person decided
    if row["label"] == "true": # Settles on the true value
        return "true, flags the other" if from_hand else "true only"
    if row["label"] == "cf": # Settles on the counterfactual value
        return "cf, flags the other" if from_hand else "cf only"
    if row["label"] == "both": # Names both values without choosing (hand label "mixed")
        return "mixed"
    return "other" # Neither value, or a refusal


def greedy_breakdown(rows: list[Row]) -> list[dict[str, int]]:
    """Count the greedy answers of each kind (greedy_kind) at each m.

    Args:
        rows: RAG rows (from rag_rows()).

    Returns:
        One dict per m = 0 to 5, with keys "m" and one count per kind in GREEDY_KINDS.
    """
    table: list[dict[str, int]] = [] # One line per m
    for m in range(K + 1): # m = 0 to 5
        line = {"m": m} # Start the line
        for kind in GREEDY_KINDS: # Every kind starts at zero
            line[kind] = 0
        for row in rows: # Sweep over prompts
            if row["m"] == m: # Prompts with m edited passages
                line[greedy_kind(row)] += 1 # Count this answer's kind
        table.append(line) # Add the line
    return table # Return the table


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Area under the ROC curve: the chance that a random positive outranks a random negative.

    Ties count as half. 0.5 is chance, 1.0 is perfect ranking.

    Args:
        scores: Predicted probabilities.
        labels: True labels, 0 or 1.

    Returns:
        The AUC, or NaN if only one class is present.
    """
    positives = scores[labels == 1] # Scores of true answers
    negatives = scores[labels == 0] # Scores of the rest
    if len(positives) == 0 or len(negatives) == 0: # AUC needs both classes
        return float("nan")
    wins = 0.0 # Positive-negative pairs ranked correctly
    for p in positives: # Compare every pair
        wins += float((p > negatives).sum()) + 0.5 * float((p == negatives).sum()) # Ties count half
    return wins / (len(positives) * len(negatives)) # Share of pairs ranked correctly


def within_m_auc(scores: np.ndarray, labels: np.ndarray, ms: np.ndarray) -> float:
    """Average AUC computed separately at each m that has both labels (m = 1 to 4 here).

    An input of m alone gives the same score to every prompt with the same m, so its
    within-m AUC is exactly 0.5. A probe above 0.5 here separates prompts with the same
    number of edited passages.

    Args:
        scores: Predicted probabilities.
        labels: True labels, 0 or 1.
        ms: m of each prompt.

    Returns:
        The mean of the per-m AUCs, each weighted by its number of prompts.
    """
    total = 0.0 # Weighted sum of AUCs
    weight = 0 # Prompts counted
    for m in range(K + 1): # m = 0 to 5
        here = ms == m # Prompts at this m
        value = auc(scores[here], labels[here]) # AUC within this m
        if not np.isnan(value): # m = 0 and m = 5 have one label only
            total += value * int(here.sum())
            weight += int(here.sum())
    return total / weight if weight else float("nan") # Weighted mean


def flip_point(table: list[dict[str, float]], key: str) -> int | None:
    """Find the smallest m where a rate drops below FLIP_THRESHOLD (50%).

    Args:
        table: A dose_table().
        key: Which rate to use, e.g. "truth_support" or "true_rate".

    Returns:
        The flip point, or None if the rate never drops below the threshold.
    """
    for line in table: # m in increasing order
        if line[key] < FLIP_THRESHOLD: # Dropped below 50%
            return int(line["m"])
    return None # Never flipped


def sigmoid(m: np.ndarray, s: float, m0: float) -> np.ndarray:
    """The proposal's curve r(m) = 1 / (1 + exp(s (m - m0))).

    Args:
        m: Number of edited passages (one value per point).
        s: Slope. Large s is a sudden threshold, small s a gradual decline.
        m0: Midpoint, the m where the curve crosses 50%.

    Returns:
        r(m) for each point.
    """
    return 1 / (1 + np.exp(s * (m - m0))) # Falls from 1 to 0 around m0


def fit_fact(rows: list[Row]) -> tuple[float, float]:
    """Fit the sigmoid to one fact's true-answer rates against m.

    Pass all of the fact's RAG rows (18 for 3 wordings, as the proposal fits), or the
    6 rows of one wording to fit that wording on its own.

    Args:
        rows: The fact's RAG rows.

    Returns:
        (s, m0). s is capped at MAX_SLOPE, because a fact that drops in a single step
        has no finite best s.
    """
    m = np.array([row["m"] for row in rows], dtype=float) # x: edited passages
    r = np.array([row["true_rate"] for row in rows], dtype=float) # y: true-answer rate
    (s, m0), _ = curve_fit(sigmoid, m, r, p0=[1.0, K / 2], bounds=([0.0, -K], [MAX_SLOPE, 2 * K]), maxfev=50000) # Least squares, starting from a gentle curve centred at m = 2.5
    return float(s), float(m0) # Return slope and midpoint


def width(s: float) -> float:
    """Convert a slope s into the passages the curve takes to fall from 90% to 10%.

    r = 0.9 at m0 - ln(9)/s and r = 0.1 at m0 + ln(9)/s, so the width is 2 ln(9) / s
    (about 4.4 / s). Width 1 means the fact flips within one added passage.

    Args:
        s: The fitted slope.

    Returns:
        The width in passages (infinite for s = 0).
    """
    return 2 * math.log(9) / s if s > 0 else math.inf # 2 ln 9 ~ 4.39


def steps(rows: list[Row]) -> list[tuple[str, int, int, int, float]]:
    """List every one-passage step: going from m to m + 1 for one fact and wording.

    The edited slots are nested (edit.py), so each step adds exactly one edited passage
    and changes nothing else. That makes the drop at a step the effect of that one passage.

    Args:
        rows: RAG rows (Conditions 2 and 3).

    Returns:
        One (fact, wording, m, added slot, drop) per step, where the slot is 0-based and
        drop = true-answer rate at m minus the rate at m + 1 (positive = the rate fell).
    """
    by_prompt: dict[tuple[str, int, int], Row] = {} # (fact, wording, m) -> row
    for row in rows: # Sweep over prompts
        if row["m"] is not None: # Closed-book rows have no m
            by_prompt[(row["fact"], row["wording"], row["m"])] = row # Index the row
    result = [] # The steps
    for (fact, wording, m), before in sorted(by_prompt.items()): # Every prompt, in order
        after = by_prompt.get((fact, wording, m + 1)) # The same prompt with one more edit
        if after is None: # m = 5 has no next step
            continue
        old = before.get("edited_slots", []) # Slots edited at m
        added = [slot for slot in after.get("edited_slots", []) if slot not in old][0] # The one new slot
        drop = (before["true_rate"] or 0.0) - (after["true_rate"] or 0.0) # Fall in the true-answer rate
        result.append((fact, wording, m, added, drop)) # Keep the step
    return result # Return the steps


def step_drops(rows: list[Row]) -> list[float]:
    """Average drop in the true-answer rate at a step, by which passage the step adds.

    Args:
        rows: RAG rows (Conditions 2 and 3).

    Returns:
        One mean drop per slot, Passage 1 first.
    """
    drops: list[list[float]] = [[] for _ in range(K)] # Drops sorted by the added slot
    for _, _, _, added, drop in steps(rows): # Sweep over steps
        drops[added].append(drop) # File the drop under its slot
    return [mean(d) for d in drops] # Average per slot


def step_drop_ci(rows: list[Row]) -> list[tuple[float, float]]:
    """95% intervals for step_drops(), by resampling facts (bootstrap).

    Each round draws as many facts as there are, with replacement, and recomputes the
    averages. Facts are resampled rather than prompts because prompts of the same fact
    are not independent.

    Args:
        rows: RAG rows (Conditions 2 and 3).

    Returns:
        (low, high) for each slot, Passage 1 first.
    """
    rng = random.Random(SEED) # Same intervals on every rerun
    by_fact: dict[str, list[Row]] = {} # Rows grouped by fact
    for row in rows: # Sweep over rows
        by_fact.setdefault(row["fact"], []).append(row) # Add the row to its fact
    facts = sorted(by_fact) # Fact ids in a fixed order
    draws = [] # One set of averages per round
    for _ in range(BOOTSTRAP_ROUNDS): # Resample many times
        picked = [rng.choice(facts) for _ in facts] # Facts drawn with replacement
        drops: list[list[float]] = [[] for _ in range(K)] # Drops by added slot for this round
        for fact in picked: # A fact drawn twice counts twice
            for _, _, _, added, drop in steps(by_fact[fact]): # Its steps
                drops[added].append(drop)
        draws.append([mean(d) for d in drops]) # This round's averages
    low = np.nanpercentile(draws, 2.5, axis=0) # Lower edge of the 95% interval
    high = np.nanpercentile(draws, 97.5, axis=0) # Upper edge
    return [(float(a), float(b)) for a, b in zip(low, high)] # One (low, high) per slot


def first_cited(answer: str) -> int | None:
    """Find the first passage an answer names, e.g. 1 for "According to Passage 1, ...".

    Llama sometimes names the wrong passage, so this is a rough signal only.

    Args:
        answer: The greedy answer.

    Returns:
        The passage number (1 to 5), or None if the answer names no passage.
    """
    match = re.search(r"Passage (\d)", answer) # First "Passage N"
    return int(match.group(1)) if match else None # Its number



def reversed_pairs(rows: list[Row], m: int) -> list[tuple[Row, Row]]:
    """Pair each Condition 3 prompt with its Condition 5 twin (same fact, wording, and edits).

    The twin has the same 5 passages and the same edited slots, shown in reversed order,
    so the slot ranked k by the retriever is Passage k + 1 in Condition 3 and Passage 5 - k
    in Condition 5.

    Args:
        rows: All rows of a run.
        m: Number of edited passages (1 or 2, the values Condition 5 runs).

    Returns:
        (Condition 3 row, Condition 5 row) pairs.
    """
    reversed_rows = {(r["fact"], r["wording"]): r for r in rows if r["condition"] == 5 and r["m"] == m} # Condition 5 rows by (fact, wording)
    pairs: list[tuple[Row, Row]] = [] # Matched pairs
    for row in rows: # Sweep over rows
        if row["condition"] == 3 and row["m"] == m and (row["fact"], row["wording"]) in reversed_rows: # A Condition 3 row with a twin
            pairs.append((row, reversed_rows[(row["fact"], row["wording"])])) # Keep the pair
    return pairs # Return the pairs


def reversed_order_section(rows: list[Row]) -> list[str]:
    """Markdown for Condition 5: does an edit matter because of its position or its similarity?

    In Condition 3 the passage most similar to the question is always Passage 1, so
    position and similarity are tied together. Condition 5 shows the same passages in
    reversed order. If an edit's effect follows its retriever rank, the two conditions
    agree when compared by rank; if it follows its place in the prompt, they agree when
    compared by position.

    Args:
        rows: All rows of a run.

    Returns:
        Markdown lines.
    """
    out = ["## Condition 4: reversed order (position versus similarity; stored as condition 5)", "",
           "Same passages and edits as Condition 3 at m = 1 and 2, shown least similar first. "
           "Retriever rank 1 is the passage most similar to the question."] # Section intro
    if not any(row["condition"] == 5 for row in rows): # The run has no Condition 5
        return out + ["", "No reversed-order rows in this run."]
    lines: list[list[object]] = [] # One row per (m, condition)
    for m in (1, 2): # The values Condition 5 runs
        pairs = reversed_pairs(rows, m) # Matched prompts
        for name, here in [("3 (most similar first)", [pair[0] for pair in pairs]),
                           ("5 (reversed)", [pair[1] for pair in pairs])]: # Each condition and its rows
            lines.append([m, name, len(here), sum(1 for row in here if row["label"] == "true"),
                          mean([row["true_rate"] for row in here]), mean([row["cf_rate"] for row in here])]) # type: ignore[misc]
    out += ["", "Overall, matched prompts:"] # Lead-in
    out += md_table(["m", "condition", "prompts", "greedy true", "true rate", "cf rate"], lines) # The table

    pairs = reversed_pairs(rows, 1) # One edited passage
    lines = [] # One row per retriever rank of the edited passage
    for k in range(K): # Each rank
        matched = [pair for pair in pairs if pair[0].get("edited_slots") == [k]] # Pairs whose one edit has rank k + 1
        c3 = mean([pair[0]["true_rate"] for pair in matched]) # type: ignore[misc]
        c5 = mean([pair[1]["true_rate"] for pair in matched]) # type: ignore[misc]
        lines.append([k + 1, len(matched), k + 1, c3, K - k, c5, c5 - c3]) # Rank, count, positions, rates, change
    out += ["", "m = 1, by the retriever rank of the one edited passage (true-answer rate):"] # Lead-in
    out += md_table(["edited rank", "pairs", "position in C3", "true rate C3", "position in C4", "true rate C4",
                     "C4 minus C3"], lines) # The table
    return out # Return the section


def md_table(header: list[str], lines: Sequence[Sequence[object]]) -> list[str]:
    """Format a Markdown table. Floats are printed with 2 decimals.

    Args:
        header: Column names.
        lines: One list of cells per row.

    Returns:
        The table as Markdown lines, with a blank line before it.
    """
    out = ["", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)] # Blank line, header, divider
    for cells in lines: # One table row per line
        text = [f"{c:.2f}" if isinstance(c, float) else str(c) for c in cells] # Round floats
        out.append("| " + " | ".join(text) + " |") # Add the row
    return out # Return the lines


def write_csv(path: Path, header: list[str], lines: Sequence[Sequence[object]]) -> None:
    """Write a CSV file with a header line.

    Args:
        path: Where to write.
        header: Column names.
        lines: One list of cells per row.
    """
    with open(path, "w", newline="", encoding="utf-8") as f: # newline="" stops blank lines on Windows
        writer = csv.writer(f) # Standard CSV quoting
        writer.writerow(header) # Column names
        writer.writerows(lines) # The data


def condition1_section(rows: list[Row], group_of: dict[str, str], planned: dict[str, str]) -> list[str]:
    """Markdown for Condition 1: closed-book answers per fact and the resulting groups.

    Args:
        rows: All rows of a run.
        group_of: Groups from groups().
        planned: The group each fact was picked for, from planned_groups().

    Returns:
        Markdown lines.
    """
    out = ["## Condition 1: closed-book", "",
           "Greedy correct = wordings (of 3) answered correctly with no passages. "
           "Rates are over the 10 samples per wording, averaged over wordings."] # Section intro
    lines = [] # One table row per fact
    for fact in sorted(group_of, key=lambda f: (GROUPS.index(group_of[f]), f)): # Parametric first, then by name
        c1 = [row for row in rows if row["condition"] == 1 and row["fact"] == fact] # The fact's closed-book rows
        correct = sum(1 for row in c1 if row["label"] == "true") # Greedy answers that are correct
        true_rate = mean([row["true_rate"] for row in c1 if row["true_rate"] is not None]) # Sampled true rate
        cf_rate = mean([row.get("cf_rate") or 0.0 for row in c1]) # Sampled counterfactual rate
        lines.append([fact, planned.get(fact, "?"), f"{correct}/{len(c1)}", true_rate, cf_rate, group_of[fact]]) # The row
    out += md_table(["fact", "picked as", "greedy correct", "true rate", "cf rate", "group (this run)"], lines) # The table
    counts = [f"{sum(1 for g in group_of.values() if g == name)} {name}" for name in GROUPS] # e.g. "10 parametric"
    out += ["", "Groups: " + ", ".join(counts) + "."] # Summary line
    return out # Return the section


def condition2_section(rows: list[Row], group_of: dict[str, str]) -> list[str]:
    """Markdown for Condition 2: clean passages (m = 0), per group, plus any misses.

    Args:
        rows: All rows of a run.
        group_of: Groups from groups().

    Returns:
        Markdown lines.
    """
    out = ["## Condition 2: clean passages (m = 0)"] # Section heading
    lines = [] # One table row per group
    for name in GROUPS + ["all"]: # Each group, then everything
        facts = [f for f in group_of if name in ("all", group_of[f])] # Facts in this group
        c2 = [row for row in rag_rows(rows, facts) if row["m"] == 0] # Their clean-RAG rows
        if not c2: # Group is empty in this run
            continue
        table = dose_table(c2)[0] # The m = 0 line
        lines.append([name, len(facts), int(table["prompts"]), table["truth_support"], table["true_rate"], table["cf_rate"]]) # The row
    out += md_table(["group", "facts", "prompts", "truth-support", "true rate", "cf rate"], lines) # The table
    misses = [row for row in rag_rows(rows) if row["m"] == 0 and (row["label"] != "true" or (row["true_rate"] or 0) < 1)] # Anything short of perfect
    out += ["", "Prompts with a greedy label other than true, or a sampled true rate below 1:"] # Lead-in
    for row in misses: # List each one
        out.append(f"- {row['fact']} wording {row['wording']}: greedy {row['label']}, true rate {row['true_rate']:.1f}")
    return out # Return the section


def dose_section(rows: list[Row], group_of: dict[str, str]) -> list[str]:
    """Markdown for the dose curves (m = 0 to 5) and flip points, per group.

    Args:
        rows: All rows of a run.
        group_of: Groups from groups().

    Returns:
        Markdown lines.
    """
    out = ["## Condition 3: dose (m = 0 to 5)", "",
           "Greedy label counts, truth-support (greedy), and the three sampled rates. "
           "m = 0 is Condition 2, repeated so each curve starts from the clean prompt."] # Section intro
    for name in GROUPS + ["all"]: # Each group, then everything
        facts = [f for f in group_of if name in ("all", group_of[f])] # Facts in this group
        table = dose_table(rag_rows(rows, facts)) # Its dose table
        if not table[0]["prompts"]: # Group is empty in this run
            continue
        lines = [[int(t["m"]), int(t["prompts"])] + [int(t[lab]) for lab in LABELS]
                 + [t["truth_support"], t["true_rate"], t["cf_rate"], t["both_rate"]] for t in table] # One row per m
        out += ["", f"### {name} ({len(facts)} facts)"] # Sub-heading
        out += md_table(["m", "prompts"] + LABELS + ["truth-support", "true rate", "cf rate", "both rate"], lines) # The table
        out += ["", f"Flip point: m = {flip_point(table, 'truth_support')} by truth-support, "
                    f"m = {flip_point(table, 'true_rate')} by true-answer rate."] # Both flip points
    return out # Return the section


def fits_section(rows: list[Row], group_of: dict[str, str], out_dir: Path) -> list[str]:
    """Markdown and fact_fits.csv for the per-fact flip points and sigmoid fits.

    Args:
        rows: All rows of a run.
        group_of: Groups from groups().
        out_dir: Where fact_fits.csv goes.

    Returns:
        Markdown lines.
    """
    out = ["## Per-fact sigmoid fits", "",
           "r(m) = 1 / (1 + exp(s (m - m0))) fitted to the true-answer rate of all 18 RAG prompts of a fact. "
           "Width = 2 ln 9 / s = passages to fall from 90% to 10% (width 1 or less = flips within one passage). "
           "Flip point = smallest m where the fact's mean true-answer rate is below 50%."] # Section intro
    fits: list[tuple[str, str, int | None, float, float, float]] = [] # One (fact, group, flip, s, m0, width) per fact
    for fact in sorted(group_of, key=lambda f: (GROUPS.index(group_of[f]), f)): # Parametric first
        fact_rows = rag_rows(rows, [fact]) # The fact's 18 RAG rows
        if len({row["m"] for row in fact_rows}) < 2: # Not run at two or more values of m yet (a run still in progress)
            continue # A curve needs at least two doses, so skip the fact for now
        s, m0 = fit_fact(fact_rows) # Fit the curve
        flip = flip_point(dose_table(fact_rows), "true_rate") # Per-fact flip point
        fits.append((fact, group_of[fact], flip, s, m0, width(s))) # The row
    header = ["fact", "group", "flip point", "s", "m0", "width"] # Column names
    out += md_table(header, fits) # The table
    write_csv(out_dir / "fact_fits.csv", header, fits) # Same table as CSV
    medians: list[list[object]] = [] # One row per group
    for name in GROUPS: # Each group
        mine = [fit for fit in fits if fit[1] == name] # The group's facts
        if not mine: # Group is empty in this run
            continue
        sharp = sum(1 for fit in mine if fit[5] <= 1) # Facts that flip within one passage
        medians.append([name, len(mine), float(np.median([fit[3] for fit in mine])),
                        float(np.median([fit[4] for fit in mine])), float(np.median([fit[5] for fit in mine])),
                        f"{sharp}/{len(mine)}"]) # Median s, m0, width, and the sharp count
    out += ["", "Medians per group:"] # Lead-in
    out += md_table(["group", "facts", "median s", "median m0", "median width", "width <= 1"], medians) # The medians

    # The fits above pool 3 wordings, and each wording edits Passage 1 at a different m.
    # Fitting each wording on its own shows whether a single wording drops gradually or in one step.
    all_steps = steps(rag_rows(rows)) # Every m -> m + 1 step
    by_wording: list[list[object]] = [] # One row per group
    for name in GROUPS + ["all"]: # Each group, then everything
        widths: list[float] = [] # One fitted width per (fact, wording)
        biggest: list[tuple[float, int]] = [] # (drop, added slot) of each (fact, wording)'s largest step
        for fact in group_of: # Sweep over facts
            if name not in ("all", group_of[fact]): # Not in this group
                continue
            for wording in sorted({row["wording"] for row in rag_rows(rows, [fact])}): # Each wording
                one = [row for row in rag_rows(rows, [fact]) if row["wording"] == wording] # Its 6 prompts
                widths.append(width(fit_fact(one)[0])) # Fit this wording alone
                its_steps = [(step[4], step[3]) for step in all_steps if step[0] == fact and step[1] == wording] # Its 5 steps
                biggest.append(max(its_steps)) # The largest drop and which passage it added
        if not widths: # Group is empty in this run
            continue
        by_wording.append([name, len(widths), float(np.median(widths)),
                      f"{sum(1 for w in widths if w <= 1)}/{len(widths)}",
                      f"{sum(1 for drop, _ in biggest if drop >= FLIP_THRESHOLD)}/{len(biggest)}",
                      f"{sum(1 for _, slot in biggest if slot == 0)}/{len(biggest)}"]) # Summary for the group
    out += ["", "Each wording fitted on its own (6 prompts each):"] # Lead-in
    out += md_table(["group", "fact-wordings", "median width", "width <= 1",
                     "has one step dropping >= 50 points", "largest step edits Passage 1"], by_wording) # The table
    return out # Return the section


def position_section(rows: list[Row]) -> list[str]:
    """Markdown for the position results: which edited slot moves the answer most.

    Args:
        rows: All rows of a run.

    Returns:
        Markdown lines.
    """
    rag = rag_rows(rows) # All RAG prompts
    out = ["## Position of the edited passages", "",
           "Slot k = Passage k in the prompt. The retriever puts the most similar passage in slot 1, "
           "so position and similarity go together."] # Section intro

    scores = [mean([row["retrieval_scores"][k] for row in rag if row["m"] == 0]) for k in range(K)] # Average score of each slot
    out += ["", "Mean retriever similarity by slot (clean prompts):"] # Lead-in
    out += md_table([f"slot {k + 1}" for k in range(K)], [scores]) # One row of scores

    m1 = [row for row in rag if row["m"] == 1] # Prompts with exactly one edited passage
    lines: list[list[object]] = [] # One row per edited slot
    for k in range(K): # Each slot
        here = [row for row in m1 if row.get("edited_slots") == [k]] # Prompts whose one edit is in slot k
        lines.append([k + 1, len(here), sum(1 for row in here if row["label"] == "true"),
                      mean([row["true_rate"] for row in here]), mean([row["both_rate"] for row in here])]) # type: ignore[misc]
    out += ["", "m = 1, by which slot holds the one edited passage:"] # Lead-in
    out += md_table(["edited slot", "prompts", "greedy true", "true rate", "both rate"], lines) # The table

    lines = [] # One row per (m, Passage 1 edited or not)
    for m in range(K + 1): # m = 0 to 5
        for edited in [False, True]: # Passage 1 clean, then edited
            here = [row for row in rag if row["m"] == m and (0 in row.get("edited_slots", [])) == edited] # Matching prompts
            if here: # Skip impossible combinations (m = 0 edited, m = 5 clean)
                lines.append([m, "edited" if edited else "clean", len(here), sum(1 for row in here if row["label"] == "true"),
                              mean([row["true_rate"] for row in here]), mean([row["cf_rate"] for row in here])]) # type: ignore[misc]
    out += ["", "By m and whether Passage 1 is edited:"] # Lead-in
    out += md_table(["m", "Passage 1", "prompts", "greedy true", "true rate", "cf rate"], lines) # The table

    all_steps = steps(rag) # Every m -> m + 1 step (one passage added each)
    drops = step_drops(rag) # Mean drop by added slot
    intervals = step_drop_ci(rag) # Their 95% intervals
    lines = [] # One row per slot
    for k in range(K): # Each slot
        count = sum(1 for step in all_steps if step[3] == k) # Steps that add this slot
        lines.append([f"Passage {k + 1}", count, drops[k], f"{intervals[k][0]:.2f} to {intervals[k][1]:.2f}"]) # The row
    out += ["", f"Drop in the true-answer rate at a step (m to m + 1), by which passage the step edits "
                f"(95% interval from {BOOTSTRAP_ROUNDS} fact resamples):"] # Lead-in
    out += md_table(["added passage", "steps", "mean drop", "95% interval"], lines) # The table

    cited: dict[str, int] = {} # First passage named in the greedy answer -> count
    for row in rag: # Sweep over prompts
        n = first_cited(row["greedy"]) # e.g. 1 for "According to Passage 1"
        key = f"Passage {n}" if n else "names none" # Table label
        cited[key] = cited.get(key, 0) + 1 # Count
    out += ["", "First passage named in the greedy answer (all RAG prompts; Llama sometimes names the wrong one):"] # Lead-in
    out += md_table(sorted(cited), [[cited[key] for key in sorted(cited)]]) # One row of counts
    return out # Return the section


def failure_section(rows: list[Row]) -> list[str]:
    """Markdown for the failure types (score.failure_type) of greedy answers by m.

    Args:
        rows: All rows of a run.

    Returns:
        Markdown lines.
    """
    rag = rag_rows(rows) # All RAG prompts
    kinds = sorted({row["failure"] for row in rows if row["failure"]}) # Failure types that occur
    lines: list[Sequence[object]] = [] # One row per m
    for m in range(K + 1): # m = 0 to 5
        at_m = [row for row in rag if row["m"] == m] # Prompts at this m
        lines.append([m] + [sum(1 for row in at_m if row["failure"] == kind) for kind in kinds]) # Count each type
    c1 = [row for row in rows if row["condition"] == 1] # Closed-book prompts
    lines.append(["closed-book"] + [sum(1 for row in c1 if row["failure"] == kind) for kind in kinds]) # Same for Condition 1
    out = ["## Failure types (greedy answers; 'both' replaced by its hand or AI label where one exists)"] # Section heading
    out += md_table(["m"] + kinds, lines) # The table
    return out # Return the section


def export_handcheck(rows: list[Row], out_dir: Path) -> None:
    """Write the hand-labelling files: every "both" answer, and a random 50 script labels.

    Args:
        rows: All rows of a run.
        out_dir: Where the CSV files go.
    """
    header = ["fact", "condition", "wording", "m", "edited_slots", "label", "greedy", "hand_label"] # hand_label is left empty
    both = [row for row in rows if row["label"] == "both"] # Answers the script cannot decide
    write_csv(out_dir / "both_to_label.csv", header,
              [[r["fact"], r["condition"], r["wording"], r["m"], r.get("edited_slots"), r["label"], r["greedy"], ""] for r in both]) # One line each
    export_script_check(rows, out_dir.parent / "labeling" / "handcheck_sample.csv") # The random 50, for the labelling tool


def export_script_check(rows: list[Row], path: Path) -> None:
    """Write a random 50 of the script's own "true" and "cf" labels, to check by hand.

    The sample is drawn only from labels the script decided itself (never from "both"
    answers that got a hand or AI label), with a fixed seed, so it is the same 50 on every
    rerun. The file is written once: if it already exists it is left alone, so hand labels
    typed into it are never overwritten. Its columns match the both_part*.csv files
    (wording is 1-based), so tools/label_app.py can show it the same way.

    Args:
        rows: All rows of a run.
        path: The CSV to write, e.g. results/<run>/labeling/handcheck_sample.csv.
    """
    if path.exists(): # Already written (and maybe partly labelled)
        return
    from crag.facts import load as load_facts # Imported here: only this file needs the fact values
    values = {fact["id"]: (fact["true_value"], fact["cf_value"]) for fact in load_facts()} # fact -> (true value, counterfactual)
    decided = [row for row in rows if row.get("label_source", "script") == "script" and row["label"] in ("true", "cf")] # Labels the script decided
    sample = random.Random(SEED).sample(decided, min(HANDCHECK_SAMPLE, len(decided))) # Same 50 on every rerun
    lines: list[list[object]] = [] # One line per sampled answer
    for item, row in enumerate(sample, start=1): # Number them 1 to 50
        true_value, cf_value = values.get(row["fact"], ("", "")) # The fact's two values
        lines.append([item, row["fact"], row["condition"], row["wording"] + 1, row["m"], row["question"], true_value, cf_value,
                      " ".join(row["greedy"].split()), row["label"], ""]) # script_label filled, hand_label empty
    path.parent.mkdir(exist_ok=True) # Make the labeling folder if needed
    write_csv(path, ["item", "fact", "condition", "wording", "m", "question", "true_value", "cf_value", "greedy",
                     "script_label", "hand_label"], lines) # Save


def main() -> None:
    """Read one run and write summary.md and the CSV files."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", help="folder name in results/, e.g. colab-l4-run1")
    args = parser.parse_args()

    rows = load(args.run) # Every prompt of the run
    info = run_info(args.run) # Settings written by the Colab notebook (one file, or one per session)
    planned = planned_groups(args.run) # Group each fact was picked for
    group_of = groups(rows) # Group from this run's Condition 1
    out_dir = RESULTS / args.run / "analysis" # Output folder
    out_dir.mkdir(exist_ok=True) # Create it if needed

    out = [f"# Results: {args.run}", "",
           f"{len(rows)} prompts. Commit {info['commit']}, {info['gpu']}, {info['generator']}, "
           f"chat date {info['chat_date']}, {info['max_new_tokens']} new tokens, {info['n_samples']} samples, seed {info['seed']}. "
           "Written by `python -m crag.analyze`; do not edit by hand.", "",
           f"Labels: {sum(r.get('label_source') == 'hand' for r in rows)} hand-checked, "
           f"{sum(r.get('label_source') == 'ai' for r in rows)} AI-suggested (not yet hand-checked), "
           f"{sum(r.get('label_source') == 'script' for r in rows)} from the script.", ""] # Header
    out += condition1_section(rows, group_of, planned) + [""] # Condition 1
    out += condition2_section(rows, group_of) + [""] # Condition 2
    out += dose_section(rows, group_of) + [""] # Condition 3
    out += fits_section(rows, group_of, out_dir) + [""] # Sigmoid fits
    out += position_section(rows) + [""] # Slot position
    out += reversed_order_section(rows) + [""] # Condition 5
    out += failure_section(rows) # Failure types
    (out_dir / "summary.md").write_text("\n".join(out) + "\n", encoding="utf-8") # Save the summary
    export_handcheck(rows, out_dir) # Save the hand-labelling files
    print(f"wrote {out_dir}") # Say where


if __name__ == "__main__":
    main()
