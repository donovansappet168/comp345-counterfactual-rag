"""Write the data file for the "Flip the Fact" web app (webapp/index.html).

    PYTHONPATH=src .venv/Scripts/python webapp/export_data.py    # about 10 minutes on a laptop CPU

The app replays the full run; it never runs Llama. This script reads the run's rows
(with the hand labels applied), the facts, and the layer-28 probe data, and writes
webapp/data.json, then copies it and index.html into webapp/space/ for the Hugging Face Space.

What goes in, per fact:
    a short topic name for the fact picker (from webapp/topics.json, written by hand), the 3 question wordings, the true and counterfactual values, the group from Condition 1,
    and the 5 passages, each split into pieces so the app can draw the value in blue
    (as written) or orange (edited) without redoing the edit itself;
per prompt (fact, wording, m):
    the passage order, retrieval scores, edited slots, Llama's greedy answer and its final
    label, the 10 sampled answers (trimmed) and their labels, and four scores, all
    out of fold (a prompt is scored by models that never saw its fact):
        p         the layer-28 probe alone: chance the greedy answer stays true
        base      the m-only baseline ("counting edits"), same meaning
        combined  a logistic regression on m and the probe's score (crag.probe_checks.m_plus_probe)
        conflict  a layer-28 probe for "the passages disagree" (target: m = 1 to 4, vs m = 0 or 5)
Reversed-order prompts (Condition 4 in the report, condition = 5 in the data) are kept
for m = 1 and 2. No model scored them, so they have no scores.

mypy (the package settings check src/crag only):
    .venv/Scripts/python -m mypy webapp/export_data.py
"""

import json
import re
import shutil
from pathlib import Path
from typing import TypedDict

import numpy as np
import torch  # noqa: F401  (imported before scipy, inside crag.analyze, to avoid an OpenMP crash on Windows)

from crag.analyze import auc, groups, load, mean, within_m_auc
from crag.config import FACTS, FINAL_RUN, K, PROBE_DATA, PROBE_LAYER
from crag.edit import edit_passage
from crag.probe_checks import gain_interval, m_plus_probe
from crag.probes import out_of_fold
from crag.schema import Fact, Row

APP = Path(__file__).resolve().parent             # webapp/
OUT = APP / "data.json"                           # what index.html fetches
TOPICS = APP / "topics.json"                      # fact id -> short topic name, e.g. "NAFTA start year"
SPACE = APP / "space"                             # the Hugging Face Space folder gets a copy
SAMPLE_CHARS = 90                                 # sampled answers are cut to this many characters around the value (hover text only)
GREEDY_CHARS = 900                                # the few very long greedy answers are cut here
LABEL_LETTER = {"true": "t", "cf": "c", "both": "b", "neither": "n"}  # sample labels packed into one short string


class AppPassage(TypedDict):
    """One passage, in the form the app draws.

    "parts" alternates plain text and value spots: ["NAFTA took effect in ", 0, "."]
    means the passage says the value once, using the fact's edit pair 0. The app writes
    the true form there (blue) when the passage is clean and the counterfactual form
    (orange) when it is edited.
    """

    title: str
    url: str
    date: str
    parts: list[str | int]


class AppPrompt(TypedDict):
    """One prompt of the run, packed short (the app has 2,880 of these)."""

    order: list[int]       # fact passage index shown as Passage 1, 2, ..., 5
    score: list[float]     # retrieval score of each shown passage, in the same order
    edited: list[int]      # fact passage indices that were edited
    greedy: str            # Llama's greedy answer
    label: str             # final label: "true", "cf", "both", or "neither"
    source: str            # "hand" if a person labelled this answer, else "script"
    script: str            # the script's own label (differs from label only for hand-labelled answers)
    samples: list[str]     # the 10 sampled answers, trimmed
    marks: str             # their labels, one letter each, e.g. "ttbbc..."
    rate: float            # share of the 10 samples labelled true
    p: float | None        # layer-28 probe: chance the greedy answer stays true (None for reversed order)
    base: float | None     # m-only baseline's chance, same meaning
    combined: float | None  # m + probe model's chance, same meaning
    conflict: float | None  # conflict probe: chance that the passages disagree (1 to 4 of 5 edited)


class AppFact(TypedDict):
    """One fact with all its prompts."""

    id: str
    topic: str                          # short name for the fact picker, unlike any of the 3 wordings
    group: str                          # "parametric", "extractive", or "mixed"
    true: str                           # true value as written for people
    cf: str                             # counterfactual value
    pairs: list[list[str]]              # the edit pairs [true form, counterfactual form]
    questions: list[str]                # the 3 wordings
    passages: list[AppPassage]
    prompts: list[list[AppPrompt]]      # [wording][m], m = 0 to 5, normal order
    reversed: list[dict[str, AppPrompt]]  # [wording]{"1": ..., "2": ...}, least similar passage first


def split_parts(text: str, fact: Fact) -> list[str | int]:
    """Cut a passage into plain text and the spots where it states the fact's value.

    The spots are found with the same rule as crag.edit.edit_passage (a form matches only
    on its own, longest form first). The result is checked against edit_passage, so the
    app's edited text is exactly the text Llama saw.

    Args:
        text: The original passage text.
        fact: The fact, whose "edits" list gives the forms.

    Returns:
        Plain strings and edit-pair indices, in reading order.

    Raises:
        ValueError: If rebuilding the edited text from the parts does not match edit_passage.
    """
    order = sorted(range(len(fact["edits"])), key=lambda i: len(fact["edits"][i][0]), reverse=True) # Longest true form first, as in edit_passage
    alternatives = [re.escape(fact["edits"][i][0]) for i in order] # One regex branch per form
    pattern = r"(?<![\w.])(" + "|".join(alternatives) + r")(?!\w)" # A form standing on its own
    parts: list[str | int] = [] # The pieces, in order
    last = 0 # End of the previous match
    for match in re.finditer(pattern, text): # Each mention of the value
        parts.append(text[last:match.start()]) # Plain text before it
        found = match.group(1) # The form as written
        parts.append(next(i for i in order if fact["edits"][i][0] == found)) # Which edit pair it is
        last = match.end() # Move past it
    parts.append(text[last:]) # Plain text after the last mention
    rebuilt = "".join(p if isinstance(p, str) else fact["edits"][p][1] for p in parts) # Edited text rebuilt from the parts
    if rebuilt != edit_passage(text, fact): # Must match the pipeline's own edit
        raise ValueError(f"parts do not rebuild the edited passage for {fact['id']}")
    return parts # Return the pieces


def trim(text: str, limit: int, patterns: list[str]) -> str:
    """Squeeze runs of spaces and newlines, and keep a short window around the value.

    Sampled answers often start with the same "According to Passage 1, ..." words, so
    the window starts a little before the first mention of either value: that is the part
    a reader needs on hover.

    Args:
        text: An answer from Llama.
        limit: Most characters to keep.
        patterns: The fact's true and counterfactual regexes (score.py's patterns).

    Returns:
        The trimmed text, with an ellipsis wherever something was cut.
    """
    flat = " ".join(text.split()) # One space between words
    if len(flat) <= limit: # Short enough already
        return flat
    first = len(flat) # Position of the first value mention, if any
    for pattern in patterns: # Sweep over the value patterns
        match = re.search(pattern, flat) # First mention of this value
        if match is not None and match.start() < first: # Earlier than any found so far
            first = match.start()
    start = 0 if first == len(flat) else max(0, first - limit // 3) # Start a third of the window before the value
    if start > 0: # Snap to the next word, so no word is cut in half
        start = flat.index(" ", start) + 1 if " " in flat[start:first] else start
    cut = flat[start:start + limit].rstrip() # The window
    head = "…" if start > 0 else "" # Mark a cut at the front
    tail = "…" if start + limit < len(flat) else "" # And at the back
    return head + cut + tail # Return the window


def pack(row: Row, fact: Fact, scores: dict[str, float] | None) -> AppPrompt:
    """Turn one run row into the short record the app reads.

    Args:
        row: One Condition 2, 3, or 5 row.
        fact: The row's fact (its passage ids give the indices, its patterns the hover windows).
        scores: The prompt's out-of-fold scores ("p", "base", "combined", "conflict"), or None
            for a reversed-order prompt, which no probe has scored.

    Returns:
        The packed prompt.
    """
    ids = fact["passage_ids"] # Index order used in the app
    slots = [ids.index(pid) for pid in row["passage_ids"]] # Fact passage index of each slot (slot 0 = most similar)
    shown = row.get("prompt_order", list(range(K))) # Slot shown at each position (reversed rows only differ)
    greedy = row["greedy"].strip() # Drop leading and trailing blank lines
    if len(greedy) > GREEDY_CHARS: # A few answers run long
        greedy = greedy[:GREEDY_CHARS].rstrip() + "…"
    return {
        "order": [slots[s] for s in shown], # Passage shown as Passage 1, 2, ...
        "score": [round(row["retrieval_scores"][s], 3) for s in shown], # Its retrieval score
        "edited": sorted(slots[s] for s in row["edited_slots"]), # Edited passages, by fact index
        "greedy": greedy,
        "label": row["label"], # Hand label where one exists
        "source": row["label_source"], # "hand" or "script"
        "script": row.get("script_label", row["label"]), # The regex label before any hand label
        "samples": [trim(s, SAMPLE_CHARS, fact["true_patterns"] + fact["cf_patterns"]) for s in row["samples"]], # Hover text only
        "marks": "".join(LABEL_LETTER[label] for label in row["sample_labels"]), # e.g. "ttbbbbbbtb"
        "rate": round(float(row["true_rate"] or 0.0), 2), # Share of samples labelled true
        "p": None if scores is None else round(scores["p"], 3), # Probe alone
        "base": None if scores is None else round(scores["base"], 3), # Counting edits
        "combined": None if scores is None else round(scores["combined"], 3), # Counting edits + hidden state
        "conflict": None if scores is None else round(scores["conflict"], 3), # Passages disagree
    }


def probe_scores() -> tuple[dict[tuple[str, int, int], dict[str, float]], dict[str, float]]:
    """Score every Condition 2 and 3 prompt with four out-of-fold models on the layer-28 data.

    The same code as the report: crag.probes.out_of_fold for the probe (tuned), the m-only
    baseline, and the conflict probe, and crag.probe_checks.m_plus_probe for the combined
    model. Each prompt's score comes from models trained on the other 4 folds of facts.

    Returns:
        (fact, wording, m) -> {"p", "base", "combined", "conflict"}, and the headline
        numbers (AUCs, accuracies, and the combined model's gain), to check against the report.
    """
    data = np.load(PROBE_DATA / f"layer{PROBE_LAYER}.npz") # x, y, m, fact, wording, fold
    x = data["x"].astype(np.float32) # Saved as float16, train in float32
    y = data["y"].astype(float) # 1 if the greedy answer is labelled true
    ms = data["m"].astype(float) # Edited passages
    fold_ids = data["fold"].astype(int) # Fold of each prompt's fact
    folds = [int(f) for f in fold_ids] # Same, as a list for out_of_fold
    probe, _ = out_of_fold(x, y, folds) # Tuned probe (about 2 minutes)
    base, _ = out_of_fold(ms.reshape(-1, 1), y, folds, tune=False) # m alone, as in probes.main
    combined, _ = m_plus_probe(x, y, ms, fold_ids) # m and the probe's score together (the slow part); the per-fold weights are not needed here
    disagree = ((ms >= 1) & (ms <= 4)).astype(float) # Conflict target: some passages edited, some not
    conflict, _ = out_of_fold(x, disagree, folds) # Conflict probe, tuned the same way
    low, high = gain_interval(combined, base, y, data["fact"]) # 95% interval on the combined model's gain
    scores: dict[tuple[str, int, int], dict[str, float]] = {} # Keyed by prompt
    for i in range(len(y)): # Sweep over prompts
        key = (str(data["fact"][i]), int(data["wording"][i]), int(data["m"][i])) # The prompt's identity
        scores[key] = {"p": float(probe[i]), "base": float(base[i]), "combined": float(combined[i]),
                       "conflict": float(conflict[i])} # Its four scores
    headline = {
        "probe_auc": auc(probe, y), "probe_within_m_auc": within_m_auc(probe, y, ms), # The probe alone
        "base_auc": auc(base, y), # Counting edits
        "combined_auc": auc(combined, y), # Counting edits + hidden state
        "gain": auc(combined, y) - auc(base, y), "gain_low": low, "gain_high": high, # And its gain over counting edits
        "conflict_auc": auc(conflict, disagree), # The conflict probe, on its own target
        "probe_accuracy": float(((probe > 0.5) == (y == 1)).mean()), # Share right at p = 0.5
        "base_accuracy": float(((base > 0.5) == (y == 1)).mean()),
        "combined_accuracy": float(((combined > 0.5) == (y == 1)).mean()),
    }
    return scores, headline # Return both


def summary(rows: list[Row], group_of: dict[str, str]) -> dict[str, list[float]]:
    """Average curves over all facts, for the grey reference lines in the app.

    Args:
        rows: Every row of the run.
        group_of: Each fact's group.

    Returns:
        Lists over m = 0 to 5: the sampled true-answer rate for all facts, and the share
        of greedy answers labelled true for the parametric and the extractive facts.
    """
    out: dict[str, list[float]] = {"rate_all": [], "greedy_parametric": [], "greedy_extractive": []} # One value per m
    for m in range(K + 1): # m = 0 to 5
        at_m = [r for r in rows if r["condition"] in (2, 3) and r["m"] == m] # Normal-order prompts at this m
        out["rate_all"].append(round(mean([float(r["true_rate"] or 0.0) for r in at_m]), 3)) # Sampled true-answer rate
        for group in ["parametric", "extractive"]: # Greedy truth-support rate by group
            in_group = [r for r in at_m if group_of[r["fact"]] == group] # This group's prompts
            out[f"greedy_{group}"].append(round(mean([float(r["label"] == "true") for r in in_group]), 3))
    return out # Return the curves


def main() -> None:
    """Build data.json from the full run and copy it into the Space folder."""
    rows = load(FINAL_RUN) # Every row, hand labels applied
    group_of = groups(rows) # Groups from Condition 1
    facts: list[Fact] = json.loads(FACTS.read_text(encoding="utf-8")) # The 120 hand-checked facts
    topics: dict[str, str] = json.loads(TOPICS.read_text(encoding="utf-8")) # Picker names, one per fact
    missing = [fact["id"] for fact in facts if fact["id"] not in topics] # Facts without a picker name
    if missing: # Every fact needs one, or the picker shows a blank line
        raise ValueError(f"add these facts to {TOPICS.name}: {missing}")
    scores, headline = probe_scores() # Out-of-fold scores of the four models
    by_key = {(r["fact"], r["condition"], r["wording"], r["m"]): r for r in rows} # Find a row by its identity

    app_facts: list[AppFact] = [] # One entry per fact
    for fact in facts: # Sweep over facts
        passages: list[AppPassage] = [] # The fact's 5 passages
        for passage in fact["passages"]: # Sweep over passages
            passages.append({"title": passage["title"], "url": passage["url"], "date": passage["date"],
                             "parts": split_parts(passage["text"], fact)}) # Text cut at the value
        prompts: list[list[AppPrompt]] = [] # [wording][m]
        flipped: list[dict[str, AppPrompt]] = [] # [wording]{m: reversed prompt}
        for wording in range(len(fact["questions"])): # Sweep over the 3 wordings
            line: list[AppPrompt] = [] # m = 0 to 5
            for m in range(K + 1): # Sweep over m
                condition = 2 if m == 0 else 3 # Clean RAG or counterfactual dose
                line.append(pack(by_key[(fact["id"], condition, wording, m)], fact, scores[(fact["id"], wording, m)])) # Packed prompt
            prompts.append(line)
            backward: dict[str, AppPrompt] = {} # Reversed order, m = 1 and 2
            for m in [1, 2]: # The doses Condition 5 covers
                row = by_key.get((fact["id"], 5, wording, m)) # May be missing for a fact
                if row is not None: # Keep the ones that exist
                    backward[str(m)] = pack(row, fact, None) # No probe scores for reversed prompts
            flipped.append(backward)
        app_facts.append({"id": fact["id"], "topic": topics[fact["id"]], "group": group_of[fact["id"]], "true": fact["true_value"],
                          "cf": fact["cf_value"], "pairs": fact["edits"], "questions": fact["questions"],
                          "passages": passages, "prompts": prompts, "reversed": flipped}) # The fact's record

    payload = {"run": FINAL_RUN, "layer": PROBE_LAYER, "headline": {k: round(v, 3) for k, v in headline.items()},
               "summary": summary(rows, group_of), "facts": app_facts} # Everything the app needs
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":")) # Compact JSON
    OUT.write_text(text, encoding="utf-8") # Write it
    SPACE.mkdir(exist_ok=True) # The Space folder
    shutil.copy(OUT, SPACE / OUT.name) # Same data for the Space
    shutil.copy(APP / "index.html", SPACE / "index.html") # And the same page, so the Space stays in step
    print(f"wrote {OUT} ({len(text.encode('utf-8')) / 1e6:.2f} MB), {len(app_facts)} facts") # Say where and how big
    print("headline:", payload["headline"]) # Compare with the report: probe 0.63 (within m 0.74), m only 0.88, combined 0.91, conflict 0.85


if __name__ == "__main__":
    main()
