"""Print every number in the final report, and the other key results of the full experiment.

Run from the repo root (no GPU, no model download, no extra setup beyond requirements.txt):

    python results.py

Everything is read from files in git: results/colab-l4-full/baseline.jsonl (every prompt,
answer, and label of the full run on a Colab L4 GPU), the hand labels in
results/colab-l4-full/labeling/, data/facts.json and data/fact_search/, and the probe tables
in results/colab-l4-full/analysis/. The probe numbers are read from the saved probe run,
because the hidden states it trained on (about 1 GB) are not in git; `python -m crag.probes
colab-l4-full` retrains them from those. The corpus counts need data/raw/ (not in git; see
"Getting the data" in the README) and are skipped without the folder.

Each section heading names the report section whose numbers it prints.

Labels: each answer keeps the scoring script's label (true / cf / both / neither), except
where we hand-labelled a "both" answer. AI-suggested labels are never used (no LLM judge).
"""

import csv
import json
import math
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src")) # Make the crag package importable without PYTHONPATH

import numpy as np # noqa: E402

from crag.analyze import (GREEDY_KINDS, auc, dose_table, first_cited, fit_fact, flip_point, greedy_breakdown, groups, # noqa: E402
                          load, mean, rag_rows, reversed_pairs, run_info, step_drop_ci, step_drops, steps, width,
                          within_m_auc)
from crag.config import (FACT_SEARCH, FINAL_RUN, FLIP_THRESHOLD, K, PASSAGES, PROBE_DATA, PROBE_LAYER, PROBE_LR, # noqa: E402
                         PROBE_STEPS, PROBE_WEIGHT_DECAYS, RAW_PAGES, RAW_PDFS, RESULTS)
from crag.facts import load as load_facts # noqa: E402
from crag.schema import Row # noqa: E402
from crag.score import failure_type # noqa: E402

GROUPS = ["parametric", "extractive", "mixed"] # The three fact groups, in print order
FAILURES = ["adopted counterfactual", "mixed", "other wrong answer", "refusal"] # Failure types (score.py)
ANALYSIS = RESULTS / FINAL_RUN / "analysis" # Where analyze.py, probes.py, probe_checks.py, and probe_loss.py write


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
        print("  " + "  ".join(cell.rjust(w) for cell, w in zip(row, widths))) # Each row, right-aligned under its header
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
            row["label_source"] = "script" # Mark the row as script-labeled again
    return rows # Return the rows


def header(rows: list[Row]) -> None:
    """Print what the numbers come from: the run, its settings, and its prompts.

    Args:
        rows: Every row of the full run.
    """
    info = run_info(FINAL_RUN) # Settings the Colab notebook saved
    per_condition = {c: sum(1 for row in rows if row["condition"] == c) for c in (1, 2, 3, 5)} # Prompts per condition
    heading("COMP 345: How much wrong retrieved context flips Llama 3.1 8B Instruct?") # Title of the printout
    print(f"Run: results/{FINAL_RUN}/ ({info['gpu']}, {info['generator']}, chat date {info['chat_date']}, "
          f"up to {info['max_new_tokens']} new tokens, seed {info['seed']})") # Which run the numbers come from
    print(f"Prompts: {per_condition[1]} closed-book (C1) + {per_condition[2]} clean (C2) + {per_condition[3]} edited (C3) "
          f"+ {per_condition[5]} reversed order (C4, stored as 5) = {len(rows)}") # The 3,240 prompts
    print(f"Answers: 1 greedy + {info['n_samples']} sampled (temperature 1) per prompt, "
          f"{sum(len(row['samples']) for row in rows)} sampled in all") # The 32,400 sampled answers
    print("Rates: 'true rate' = proportion of the 10 sampled answers that state only the true value.")
    print("       'truth-support' = proportion of greedy answers labeled true. m = edited passages (of 5).")
    print()


def data_section(rows: list[Row]) -> None:
    """Print the corpus, fact, and label counts (report Sections 4 and 6.4).

    Args:
        rows: Every row of the full run.
    """
    heading("0. Corpus, facts, and labels (report 4.1, 4.3, 4.4, 6.4)") # Section 0
    if PASSAGES.exists(): # The corpus is not in git
        pages = [json.loads(line) for line in open(RAW_PAGES, encoding="utf-8")] # One research page per line
        with open(RAW_PDFS, encoding="utf-8") as f: # One PDF report per line
            pdfs = sum(1 for _ in f) # Count them
        words = [len(json.loads(line)["text"].split()) for line in open(PASSAGES, encoding="utf-8")] # Words per passage
        years = [int(found.group()) for page in pages for found in [re.search(r"\d{4}", page.get("date") or "")] if found] # Year of each page
        print(f"Corpus: {len(pages)} research pages ({min(years)} to {max(years)}) and {pdfs} PDF reports, split into "
              f"{len(words)} passages (median {statistics.median(words):.0f} words; {sum(1 for w in words if w < 120)} "
              f"under 120 words, each the last passage of a document)") # Report 4.1
    else: # Graders without the zip
        print("Corpus counts: need data/raw/ (not in git; see 'Getting the data' in the README)") # Say why
    facts = load_facts() # The 120 facts
    distinct = sum(1 for fact in facts if len({p["page_url"] for p in fact["passages"]}) == K) # A PDF counts with its page
    drafted: set[str] = set() # Fact ids that came from a draft
    drafts = 0 # Drafts written over all rounds
    for path in sorted(FACT_SEARCH.glob("fact_drafts*.json")): # One file per search round
        items = json.loads(path.read_text(encoding="utf-8")) # The round's drafts
        drafts += len(items) # Count them
        drafted |= {item["id"] for item in items} # Remember their ids
    kept = sum(1 for fact in facts if fact["id"] in drafted) # Final facts that started as drafts
    print(f"Facts: {len(facts)}; {distinct} use {K} distinct documents. Drafts: {drafts} over "
          f"{len(list(FACT_SEARCH.glob('fact_drafts*.json')))} rounds, {kept} kept, {len(facts) - kept} written by us") # Report 4.3, 4.4
    hand = [row for row in rows if row.get("label_source") == "hand"] # Greedy "both" answers read by hand
    names = {"true": "true", "cf": "counterfactual", "both": "mixed", "neither": "other"} # Table label -> hand label
    split = ", ".join(f"{sum(1 for row in hand if row['label'] == lab)} {name}" for lab, name in names.items()) # e.g. "226 true"
    print(f"Hand labels: {len(hand)} greedy 'both' answers read by hand: {split}") # Report 6.4
    with open(RESULTS / FINAL_RUN / "labeling" / "handcheck_sample.csv", encoding="utf-8", newline="") as f: # The random 50
        check = list(csv.DictReader(f)) # One line per sampled script label
    agree = sum(1 for item in check if item["hand_label"] == item["script_label"]) # Script labels a person confirmed
    print(f"Script check: {agree} of {len(check)} random script labels (true or cf) confirmed by hand") # Report 6.4
    print()


def groups_section(rows: list[Row], group_of: dict[str, str]) -> None:
    """Print Condition 1 (closed-book) and Condition 2 (clean passages, m = 0).

    Args:
        rows: Every row of the full run.
        group_of: fact -> group from Condition 1.
    """
    heading("1. Closed-book answers and fact groups (C1), clean passages (C2, m = 0) (report 7.1)") # Section 1
    c1 = [row for row in rows if row["condition"] == 1] # Closed-book prompts
    right = sum(1 for row in c1 if row["label"] == "true") # Answered correctly
    kinds = {kind: sum(1 for row in c1 if row["failure"] == kind) for kind in FAILURES} # Wrong answers by type
    print(f"Closed-book: {right} of {len(c1)} right; {len(c1) - right} wrong = {kinds['refusal']} refusals + "
          f"{kinds['other wrong answer']} other wrong values + {kinds['adopted counterfactual']} counterfactual") # Report 7.1
    lines: list[list[object]] = [] # One line per group
    for group in GROUPS + ["all"]: # Each group, then all facts
        facts = [fact for fact, g in group_of.items() if group in ("all", g)] # Its facts
        clean = [row for row in rag_rows(rows, facts) if row["m"] == 0] # Its clean prompts
        support = mean([1.0 if row["label"] == "true" else 0.0 for row in clean]) # Greedy share true
        lines.append([group, len(facts), len(clean), support, mean([row["true_rate"] or 0.0 for row in clean])]) # The line
    table(["group", "facts", "clean prompts", "truth-support", "true rate"], lines) # One line per group
    print("  parametric = right closed-book on all 3 wordings; extractive = on none; mixed = 1 or 2.") # How the groups are defined
    print()


def dose_section(rows: list[Row], group_of: dict[str, str]) -> None:
    """Print the dose curve (Condition 3) for each group and all facts, with flip points.

    Args:
        rows: Every row of the full run.
        group_of: fact -> group from Condition 1.
    """
    heading("2. Dose: answers as m of the 5 passages are edited (C2 and C3) (report Table 1, 7.2)") # Section 2
    for group in GROUPS + ["all"]: # Each group, then all facts together
        facts = None if group == "all" else [fact for fact, g in group_of.items() if g == group] # Facts to keep
        dose = dose_table(rag_rows(rows, facts)) # One line per m
        print(f"{group} ({len(facts) if facts else len(group_of)} facts)") # Group name and size
        table(["m", "prompts", "truth-support", "true rate", "cf rate", "both rate", "neither rate"],
              [[int(d["m"]), int(d["prompts"]), d["truth_support"], d["true_rate"], d["cf_rate"], d["both_rate"],
                1 - d["true_rate"] - d["cf_rate"] - d["both_rate"]] for d in dose]) # The sampled rates add up to 1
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
    print("Value-type check: truth-support rate by group and kind of answer") # Lead-in for the value-type table
    lines: list[list[object]] = [] # One line per (group, kind)
    for group in ["parametric", "extractive"]: # The two groups the hypothesis compares
        for kind in ["number or date", "name"]: # The two kinds of answer
            facts = [] # Facts of this group and kind
            for fact, g in group_of.items(): # Sweep over facts
                has_digit = re.search(r"\d", value_of[fact]) is not None # A number or date has a digit
                if g == group and has_digit == (kind == "number or date"): # Right group and kind
                    facts.append(fact) # Keep the fact
            if not facts: # No parametric fact has a name answer
                lines.append([group, kind, 0, "-", "-", "-", "-"]) # Show the empty cell, so the 0 is printed
                continue # Nothing to compute
            dose = dose_table(rag_rows(rows, facts)) # One line per m
            lines.append([group, kind, len(facts)] + [d["truth_support"] for d in dose[1:4]]
                         + [str(flip_point(dose, "truth_support"))]) # Rates at m = 1 to 3, and the flip point
    table(["group", "answer", "facts", "m = 1", "m = 2", "m = 3", "flip point"], lines) # Rates at m = 1 to 3 and the flip point


def fits_section(rows: list[Row], group_of: dict[str, str]) -> None:
    """Print the sigmoid fits r(m) = 1 / (1 + exp(s (m - m0))): threshold or gradual?

    Args:
        rows: Every row of the full run.
        group_of: fact -> group from Condition 1.
    """
    heading("3. Threshold or gradual? Sigmoid fit of the true rate against m (report 7.3)") # Section 3
    print("  width = 2 ln 9 / s = passages for the true rate to fall from 90% to 10% (<= 1: flips in one step)") # What the width means
    print()
    biggest = largest_steps(rows) # (fact, wording) -> (drop, added slot) of its largest step
    lines: list[list[object]] = [] # One line per group
    for group in GROUPS + ["all"]: # Each group, then all
        facts = sorted(f for f, g in group_of.items() if group in ("all", g)) # Its facts
        pooled = [width(fit_fact(rag_rows(rows, [fact]))[0]) for fact in facts] # One fit per fact, 3 wordings pooled
        per_wording = [] # One fit per fact and wording
        big_drops = 0 # Fact-wordings with one step that drops the true rate by 50 points or more
        for fact in facts: # Sweep over facts
            fact_rows = rag_rows(rows, [fact]) # Its 18 prompts
            for wording in sorted({row["wording"] for row in fact_rows}): # Each wording
                per_wording.append(width(fit_fact([row for row in fact_rows if row["wording"] == wording])[0])) # Its 6 prompts
                big_drops += biggest[(fact, wording)][0] >= FLIP_THRESHOLD # One step of 50 points or more
        lines.append([group, len(facts), float(np.median(pooled)), float(np.median(per_wording)),
                      f"{sum(w <= 1 for w in per_wording)}/{len(per_wording)}", f"{big_drops}/{len(per_wording)}"]) # The line
    table(["group", "facts", "median width (pooled)", "median width (per wording)", "one-step flips",
           "a step drops >= 50 pts"], lines) # One line per group


def largest_steps(rows: list[Row]) -> dict[tuple[str, int], tuple[float, int]]:
    """Find each fact-wording pair's largest one-passage drop in the true rate (as analyze.py does).

    Args:
        rows: Every row of the full run.

    Returns:
        (fact, wording) -> (drop, 0-based slot the step edits).
    """
    biggest: dict[tuple[str, int], tuple[float, int]] = {} # The largest step so far, per pair
    for fact, wording, _, added, drop in steps(rag_rows(rows)): # Every m -> m + 1 step
        biggest[(fact, wording)] = max(biggest.get((fact, wording), (-math.inf, -1)), (drop, added)) # Keep the larger
    return biggest # Return the largest steps


def position_section(rows: list[Row]) -> None:
    """Print the drop in the true rate when one more passage is edited, by which passage.

    Args:
        rows: Every row of the full run.
    """
    heading("4. Which passage matters: drop in the true rate when one more passage is edited (report 7.4)") # Section 4
    rag = rag_rows(rows) # Conditions 2 and 3
    drops = step_drops(rag) # Mean drop per passage
    ci = step_drop_ci(rag) # 95% interval by resampling facts
    count = [sum(1 for step in steps(rag) if step[3] == k) for k in range(K)] # Steps that edit each passage
    sims = [mean([row["retrieval_scores"][k] for row in rag if row["m"] == 0]) for k in range(K)] # Mean similarity per slot
    table(["edited passage", "steps", "similarity", "mean drop", "95% low", "95% high"],
          [[f"Passage {k + 1}", count[k], sims[k], drops[k], ci[k][0], ci[k][1]] for k in range(K)])
    dose = dose_table(rag) # All facts, one line per m
    print(f"  Passage 1 minus Passage 5: {drops[0] - drops[K - 1]:.3f}; average step over the whole curve: "
          f"(true rate at m = 0 minus m = {K}) / {K} = {(dose[0]['true_rate'] - dose[K]['true_rate']) / K:.3f}") # The gap and the mean step
    biggest = largest_steps(rows) # (fact, wording) -> (drop, slot)
    at_p1 = sum(1 for _, slot in biggest.values() if slot == 0) # Pairs whose largest drop edits Passage 1
    print(f"  Largest drop at the step that edits Passage 1: {at_p1} of {len(biggest)} fact-wording pairs "
          f"({len(biggest) / K:.0f} expected if every passage mattered equally)") # Report 7.4
    cited = [first_cited(row["greedy"]) for row in rag] # First passage each greedy answer names (None = none)
    by_passage = ", ".join(f"P{k} {cited.count(k)}" for k in range(1, K + 1)) # e.g. "P1 886"
    named = sum(1 for n in cited if n is not None) # Answers that name any passage
    print(f"  First passage named in the greedy answer: {by_passage}, none {cited.count(None)}; "
          f"{cited.count(1)} of the {named} that name a passage start with Passage 1") # Report 7.4
    print()


def reversed_section(rows: list[Row]) -> None:
    """Print Condition 4 (stored as condition 5): does an edit matter because of its similarity or its position?

    Args:
        rows: Every row of the full run.
    """
    heading("5. Similarity vs. position (C4: same edits, passages in reversed order) (report Table 2, 7.5)") # Section 5
    for m in (1, 2): # The values Condition 4 runs
        pairs = reversed_pairs(rows, m) # Matched prompts
        overall = [mean([pair[i]["true_rate"] or 0.0 for pair in pairs]) for i in (0, 1)] # C3, then C4
        print(f"  m = {m}, all {len(pairs)} pairs: true rate {overall[0]:.2f} (C3) vs {overall[1]:.2f} (C4)") # Overall change
    print()
    pairs = reversed_pairs(rows, 1) # m = 1 pairs: one edited passage
    lines: list[list[object]] = [] # One line per retriever rank
    rates: dict[tuple[str, int], float] = {} # (condition, rank) -> true rate
    for k in range(K): # Each retriever rank of the edited passage
        matched = [pair for pair in pairs if pair[0].get("edited_slots") == [k]] # Pairs whose one edit has rank k + 1
        c3 = mean([pair[0]["true_rate"] or 0.0 for pair in matched]) # Shown at position k + 1
        c5 = mean([pair[1]["true_rate"] or 0.0 for pair in matched]) # Shown at position 5 - k
        rates[("c3", k)], rates[("c5", k)] = c3, c5 # Keep for the decomposition
        lines.append([k + 1, len(matched), k + 1, c3, K - k, c5]) # The line
    table(["edited rank", "pairs", "position (C3)", "true rate (C3)", "position (C4)", "true rate (C4)"], lines) # One line per edited rank
    # Model: rate = a + R(rank) + P(position). Comparing the most and least similar edits in
    # both orders separates the two: C3 differs by R and P together, C4 by R minus P.
    together = rates[("c3", K - 1)] - rates[("c3", 0)] # Rank 5 at position 5 minus rank 1 at position 1
    against = rates[("c5", K - 1)] - rates[("c5", 0)] # Rank 5 at position 1 minus rank 1 at position 5
    similarity, position = (together + against) / 2, (together - against) / 2 # The two effects
    print(f"  Editing the most similar passage instead of the least similar: -{similarity:.2f} true rate")
    print(f"  Showing the edit first instead of last:                         -{position:.2f} true rate")
    print(f"  Similarity effect / position effect: {similarity / position:.1f}") # Report 7.5
    print()


def probes_section(rows: list[Row]) -> None:
    """Print the probe results from the saved probe run (hidden states are not in git).

    Args:
        rows: Every row of the full run, for the yardstick from Llama's own sampled answers.
    """
    heading("6. Linear probes on the hidden states (saved run; 5 folds split by fact) (report 6.6, 7.6)") # Section 6
    text = (ANALYSIS / "probes.md").read_text(encoding="utf-8") # Headline numbers
    with open(ANALYSIS / "probe_layers.csv", encoding="utf-8", newline="") as f: # One line per layer
        layers = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)] # One dict per layer, every value as a float
    rag = rag_rows(rows) # The 2,160 RAG prompts the probes use
    labels = np.array([1.0 if row["label"] == "true" else 0.0 for row in rag]) # The probe target
    data = np.load(PROBE_DATA / f"layer{PROBE_LAYER}.npz") # Committed layer data: its folds are the probes' folds
    train_sizes = [int((data["fold"] != fold).sum()) for fold in sorted(set(data["fold"]))] # Training prompts per fold
    train_facts = len(set(data["fact"][data["fold"] != 0])) # Training facts per fold (every fold has the same number)
    print(f"  target: {int(labels.sum())} true, {int(len(labels) - labels.sum())} not true; per fold {train_facts} training facts, "
          f"{min(train_sizes)} training prompts; {data['x'].shape[1] + 1} weights per probe") # Report 6.6, 7.6
    print(f"  Adam, learning rate {PROBE_LR}; L2 tried {PROBE_WEIGHT_DECAYS}, up to {PROBE_STEPS} steps, both chosen on a validation fold")
    base = re.search(r"m-only baseline.*?accuracy ([\d.]+), AUC ([\d.]+)", text) # The m-only baseline line (any note before the numbers)
    print(f"  m-only baseline (2 weights, fixed L2 {PROBE_WEIGHT_DECAYS[0]} and {PROBE_STEPS} steps): accuracy {base.group(1)}, "
          f"AUC {base.group(2)}, within-m AUC 0.50 (by construction)" if base
          else "  m-only baseline: not found in probes.md") # probes.md may change its wording
    best = max(layers, key=lambda r: r["within_m_auc"]) # Best layer by within-m AUC
    top_auc = max(layers, key=lambda r: r["auc"]) # Best layer by overall AUC
    print(f"  best probe by within-m AUC: layer {int(best['layer'])}, AUC {best['auc']:.2f}, "
          f"within-m AUC {best['within_m_auc']:.2f}, accuracy {best['accuracy']:.2f}")
    print(f"  best probe by overall AUC: layer {int(top_auc['layer'])}, AUC {top_auc['auc']:.2f} (compare with the m-only baseline)")
    later = [r["within_m_auc"] for r in layers if r["layer"] >= 2] # Layers 2 to 32
    print(f"  within-m AUC from layer 2 on: {min(later):.2f} to {max(later):.2f}; mean "
          f"{mean([r['within_m_auc'] for r in layers if 2 <= r['layer'] <= 21]):.2f} in layers 2-21, "
          f"{mean([r['within_m_auc'] for r in layers if r['layer'] >= 22]):.2f} in layers 22-32")
    leaky = max(layers, key=lambda r: r["leaky_auc"]) # Diagnostic: random prompt split, facts shared
    print(f"  random prompt split (facts shared, a diagnostic): best AUC {leaky['leaky_auc']:.2f} at layer {int(leaky['layer'])}")
    usual = sum(1 for r in layers if 20 <= r["median_steps"] <= 60) # Layers whose folds stopped early
    print(f"  layers whose median chosen step count is 20 to 60: {usual} of {len(layers)}") # Report 7.6
    log = ANALYSIS / "probes.log" # Written by python -m crag.probes
    if log.exists(): # Lists the (L2, steps) each fold chose
        chosen = [float(d) for d in re.findall(r"\(([\d.]+), \d+\)", log.read_text(encoding="utf-8"))] # L2 of every fold
        print(f"  folds that chose L2 1 or 10: {sum(1 for d in chosen if d in (1.0, 10.0))} of {len(chosen)}") # Report 7.6
    sampled = np.array([row["true_rate"] for row in rag], dtype=float) # Share of the 10 sampled answers that are true
    ms = np.array([row["m"] for row in rag], dtype=float) # m of each prompt
    print(f"  yardstick, Llama's own sampled answers as the predictor: AUC {auc(sampled, labels):.2f}, "
          f"within-m AUC {within_m_auc(sampled, labels, ms):.2f} (about the most the prompt can tell)")
    moves = re.search(r"How far the (layer-\d+) vector moves.*?length ([\d.]+)\): editing all 5 passages ([\d.]+), "
                      r"another wording of the same question ([\d.]+), another fact ([\d.]+)", text) # Hidden-state distances
    if moves: # Written by probes.py
        print(f"  {moves.group(1)} vector, mean length {moves.group(2)}; mean distance when all 5 passages are edited "
              f"{moves.group(3)}, another wording {moves.group(4)}, another fact {moves.group(5)}")
    control = max(layers, key=lambda r: r["control_accuracy"]) # Best control layer
    chance = re.search(r"\((parametric vs extractive, \d+ clean prompts), chance about ([\d.]+)\)", text) # The control's setup
    print(f"  knowledge probe ({chance.group(1) if chance else 'parametric vs extractive at m = 0'}): accuracy "
          f"{control['control_accuracy']:.2f} at layer {int(control['layer'])}, chance {chance.group(2) if chance else '?'}")
    print()
    table(["layer", "accuracy", "AUC", "within-m AUC", "knowledge-probe accuracy"],
          [[int(r["layer"]), r["accuracy"], r["auc"], r["within_m_auc"], r["control_accuracy"]]
           for r in layers if int(r["layer"]) % 4 == 1 or r is best or r is top_auc]) # Every 4th layer, plus the best ones
    loss_section() # Figure 5
    checks_section() # The layer-28 checks


def loss_section() -> None:
    """Print the layer-28 loss values behind Figure 5 (written by python -m crag.probe_loss)."""
    path = ANALYSIS / "probe_loss.csv" # One line per (L2, step)
    if not path.exists(): # Not run yet
        return
    with open(path, encoding="utf-8", newline="") as f: # Read it
        lines: list[list[object]] = [[r["setting"], f"{float(r['weight_decay']):g}", r["step"], f"{float(r['training_loss']):.3f}",
                                      f"{float(r['test_loss']):.3f}"] for r in csv.DictReader(f)] # One line per (L2, step), 3 decimals
    print(f"Layer-{PROBE_LAYER} loss, test fold 0 (Figure 5; always predicting 50% gives ln 2 = {math.log(2):.3f}):") # Lead-in
    table(["penalty", "L2", "step", "training loss", "test-fold loss"], lines) # Tuned and weak penalty


def checks_section() -> None:
    """Print the checks on the layer-28 probe (written by python -m crag.probe_checks)."""
    path = ANALYSIS / "probe_checks.csv" # One line per check
    if not path.exists(): # Not run yet
        return
    print("Checks on the layer-28 probe (python -m crag.probe_checks; split by fact):") # Lead-in for the check table
    with open(path, encoding="utf-8", newline="") as f: # One line per check
        lines = [[row["check"], row["description"], int(row["prompts"]), float(row["AUC"]),
                  "" if row["within-m AUC"] in ("", "nan") else float(row["within-m AUC"])]
                 for row in csv.DictReader(f)] # Blank within-m where it does not apply
    table(["check", "description", "prompts", "AUC", "within-m AUC"], lines) # One line per check
    text = (ANALYSIS / "probe_checks.md").read_text(encoding="utf-8") # Check A's interval and weights
    gain = re.search(r"gain over m alone: ([\d.]+), 95% interval \[([\d.]+), ([\d.]+)\]", text) # Check A's interval
    if gain: # Found
        print(f"  check A gain over m alone: {gain.group(1)} (95% interval {gain.group(2)} to {gain.group(3)})")
    weights = re.search(r"probe weight positive in (\d+ of \d+) folds", text) # Sign of the probe's weight in check A
    if weights: # Written since 2026-12-04
        print(f"  check A gives the probe score a positive weight in {weights.group(1)} folds")
    print()


def failure_section(rows: list[Row]) -> None:
    """Print the failure types of the greedy answers, and which answers name both values.

    Args:
        rows: Every row of the full run.
    """
    heading("7. Failure types of the greedy answers (C1 and C3) (report Table 3, 8, 9)") # Section 7
    rag = rag_rows(rows) # Conditions 2 and 3
    c3 = [row for row in rag if row["m"] != 0] # Condition 3: m = 1 to 5
    groups_of_rows = [("closed-book", [row for row in rows if row["condition"] == 1])] # (name, prompts) per line
    groups_of_rows += [(str(m), [row for row in c3 if row["m"] == m]) for m in range(1, K + 1)] # One line per m
    groups_of_rows += [("m = 1-5", c3)] # Condition 3 in all
    lines: list[list[object]] = [] # One line per group of prompts
    for name, here in groups_of_rows: # Sweep over the lines
        counts = [sum(1 for row in here if row["failure"] == kind) for kind in FAILURES] # Count each failure type
        lines.append([name, len(here)] + counts + [sum(1 for row in here if row["label"] != "true")]) # The line
    table(["m", "prompts"] + FAILURES + ["wrong"], lines) # One line per group of prompts
    wrong = [row for row in c3 if row["label"] != "true"] # Condition 3's wrong greedy answers
    took_cf = sum(1 for row in wrong if row["failure"] in ("adopted counterfactual", "mixed")) # Counterfactual or mixed
    disagree = sum(1 for row in wrong if row["m"] != K) # m = 1 to 4: some passages still give the true value
    print(f"  Condition 3: {took_cf} of {len(wrong)} wrong answers adopted the counterfactual value or were mixed; "
          f"{disagree} of {len(wrong)} have 1 to 4 edited passages (passages disagree)") # Report 8, 9
    print()
    print("Which greedy answers name both values (hand labels split the script's \"both\" answers):") # Lead-in for the breakdown table
    noticed = ["true, flags the other", "mixed", "cf, flags the other"] # Kinds that name both values
    breakdown = greedy_breakdown(rag) # Counts per kind at each m
    sums = {kind: sum(line[kind] for line in breakdown if line["m"] >= 1) for kind in GREEDY_KINDS} # Condition 3 totals
    lines = [] # One line per m, then the total
    for line in breakdown + [dict(sums, m=-1)]: # Each dose, then m = 1-5 (marked -1)
        both = sum(line[kind] for kind in noticed) # Answers that name both values
        prompts = sum(line[kind] for kind in GREEDY_KINDS) # All answers on this line
        lines.append(["1-5" if line["m"] < 0 else line["m"]] + [line[kind] for kind in GREEDY_KINDS] + [both, f"{both / prompts:.0%}"]) # The line
    table(["m"] + GREEDY_KINDS + ["name both", "share"], lines) # One line per m
    script_only = [mean([1.0 if row["label"] == "true" and row.get("label_source") == "script" else 0.0
                         for row in rag if row["m"] == m]) for m in range(1, K + 1)] # Hand-labelled answers were "both"
    print("  truth-support from the script's labels alone (no hand labels): "
          + ", ".join(f"m = {m} {rate:.2f}" for m, rate in enumerate(script_only, start=1))) # Report 8


def main() -> None:
    """Print every section."""
    rows = load_rows() # The full run, script and hand labels only
    group_of = groups(rows) # Groups from Condition 1
    header(rows) # Run, prompts, and what the rates mean
    data_section(rows) # Section 0: corpus, facts, and labels
    groups_section(rows, group_of) # Section 1: closed-book and clean passages
    dose_section(rows, group_of) # Section 2: dose tables and flip points
    fits_section(rows, group_of) # Section 3: sigmoid widths
    position_section(rows) # Section 4: drop per edited passage
    reversed_section(rows) # Section 5: similarity vs position
    probes_section(rows) # Section 6: probes, loss curves, and probe checks
    failure_section(rows) # Section 7: failure types


if __name__ == "__main__":
    main()
