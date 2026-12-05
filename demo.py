"""Live inference demo: one fact, any condition, Llama's answer, its label, and the probe's p.

Run from the repo root:

    python demo.py                              # Mexico's president, wording 0, m = 0 and 3 (loads Llama)
    python demo.py --m 0 1 2 3                  # more values of m
    python demo.py --condition 1                # closed-book: the question only, no passages (seconds)
    python demo.py --condition 2                # clean passages, m = 0
    python demo.py --condition 3 --m 1 2        # edited passages at the given m (1 to 5)
    python demo.py --condition 4                # reversed order at m = 1 and 2 (stored as condition 5)
    python demo.py --fact nafta_start           # a held-out fact where the probe is wrong
    python demo.py --fact usmca_start --wording 2
    python demo.py --saved                      # no model: show the answers saved from the GPU run
    python demo.py --condition 4 --saved        # --saved works with every condition
    python demo.py --show-prompt                # also print the full prompt

The four conditions are the report's (Section 6):
    1  closed-book: the question with no passages (ignores --m)
    2  clean RAG: the fact's 5 passages, none edited (m = 0)
    3  dose: m of the 5 passages edited (m = 1 to 5; default 3)
    4  reversed order: Condition 3's edits at m = 1 or 2, with the passages shown least similar
       first (default m = 1 and 2). Rows and files store it as condition 5.
Without --condition, the demo runs the RAG prompts at the given values of m (Condition 2 for
m = 0, Condition 3 otherwise), as it always has.

For each prompt, the script builds the prompt exactly as the experiment did (same 5 passages,
same retriever order, same edited slots, same template), checks it against the prompt saved in
the full run, asks Llama 3.1 8B Instruct for its greedy answer, and labels the answer with the
scoring script (true / cf / both / neither). For Conditions 2 and 3, the trained probe
(results/colab-l4-full/probe_data/probe_layer28.npz, written by train_probe.py) then reads
Llama's layer-28 hidden state for the same prompt and gives p, its predicted probability that
the answer is labelled true. The probe was trained on those two conditions only, so it prints
"n/a" for Conditions 1 and 4. The script then prints the answer, label, and probe p saved from
the full run on the Colab L4 GPU, and the true-answer rate of that run's 10 sampled answers, for
comparison.

The default fact (who became Mexico's president in 2024) is in the fold of facts the probe was
not trained on. We picked it from those held-out facts because the probe gets both prompts
right (p = 0.79 at m = 0, 0.45 at m = 3). The probe is weak on many others: for nafta_start, in the
same held-out fold, p stays near 0.3 at every m, so it calls even the true m = 0 answer wrong.

Llama needs about 16 GB of memory. On a laptop CPU, loading takes about a minute, a closed-book
answer a few seconds, and a RAG answer one to two minutes; on a GPU, a few seconds. --saved
needs no model and takes under a minute: its probe p comes from the hidden states the GPU run
saved (results/colab-l4-full/probe_data/layer28.npz).
A CPU answer can be worded differently from the GPU run's: bf16 rounds slightly differently on the
two, and when two next tokens are nearly tied, that can change which one greedy decoding picks.
"""

import argparse
import sys
import textwrap
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "src")) # Make the crag package importable without PYTHONPATH

from crag import facts # noqa: E402
from crag.analyze import load # noqa: E402
from crag.config import DEMO_FACT, FINAL_RUN, K, PROBE_LAYER, REVERSED_DOSES # noqa: E402
from crag.edit import build_context # noqa: E402
from crag.probes import data_path, load_probe, probe_p, probe_path # noqa: E402
from crag.prompt import closed_book_prompt, rag_prompt # noqa: E402
from crag.run_baseline import top5 # noqa: E402
from crag.schema import Fact, Row, SavedProbe # noqa: E402
from crag.score import label # noqa: E402

WIDTH = 100 # Characters per printed line
SNIPPET = 70 # Characters shown on each side of an edited value
NAMES = {1: "Condition 1, closed-book", 2: "Condition 2, clean passages", 3: "Condition 3, edited passages",
         5: "Condition 4, reversed order (stored as condition 5)"} # Stored condition -> what the report calls it


def show(text: str, indent: str = "    ") -> None:
    """Print text wrapped to WIDTH characters, keeping its line breaks.

    Args:
        text: The text.
        indent: Put in front of every printed line.
    """
    for line in text.strip().split("\n"): # Sweep over the text's own lines
        if not line.strip(): # If the line is blank
            continue # Skip it to keep the output short
        print(textwrap.fill(line, WIDTH, initial_indent=indent, subsequent_indent=indent)) # Wrapped and indented


def snippet(text: str, fact: Fact) -> str:
    """Cut out the part of an edited passage around the counterfactual value.

    Args:
        text: An edited passage.
        fact: The fact, whose "edits" list gives the counterfactual forms.

    Returns:
        About SNIPPET characters on each side of the first counterfactual form, or the
        start of the passage if no form is found.
    """
    for _, cf_form in fact["edits"]: # Sweep over the counterfactual forms
        start = text.find(cf_form) # Where the form first appears (-1 if it does not)
        if start >= 0: # If the form is in the passage
            left = max(0, start - SNIPPET) # Start of the cut
            right = min(len(text), start + len(cf_form) + SNIPPET) # End of the cut
            return "..." + text[left:right].replace("\n", " ") + "..." # The cut, on one line
    return text[:2 * SNIPPET].replace("\n", " ") + "..." # Fallback: the start of the passage


def prompts_to_run(parser: argparse.ArgumentParser, condition: int | None, asked: list[int] | None) -> list[tuple[int, int | None]]:
    """Turn --condition and --m into the prompts to run.

    Args:
        parser: The command-line parser, to report a bad combination.
        condition: The report's condition (1 to 4), or None for the old behavior.
        asked: The values of m given with --m, or None if --m was not given.

    Returns:
        One (stored condition, m) per prompt. The stored condition is the number in the
        run's rows (Condition 4 is stored as 5), and m is None for closed-book.
    """
    if condition is None: # The old behavior: RAG prompts at the given m
        doses = asked if asked is not None else [0, 3] # Default: one clean and one edited prompt
        return [(2 if m == 0 else 3, m) for m in doses] # m = 0 is Condition 2, the rest Condition 3
    if condition == 1: # Closed-book has no passages, so no m
        return [(1, None)]
    if condition == 2: # Clean passages
        return [(2, 0)]
    if condition == 3: # Edited passages
        doses = asked if asked is not None else [3] # Default: the same edited prompt as the old default
        if any(m < 1 or m > K for m in doses): # m = 0 is Condition 2
            parser.error(f"Condition 3 needs --m between 1 and {K}") # Stops the script
        return [(3, m) for m in doses]
    doses = asked if asked is not None else list(REVERSED_DOSES) # Condition 4: m = 1 and 2 by default
    if any(m not in REVERSED_DOSES for m in doses): # The run has the reversed order only at these m
        parser.error(f"Condition 4 runs only at m = {' or '.join(str(m) for m in REVERSED_DOSES)}") # Stops the script
    return [(5, m) for m in doses] # Stored as condition 5


def make_prompt(fact: Fact, wording: int, condition: int, m: int | None) -> tuple[str, list[tuple[int, int, str]]]:
    """Build one prompt exactly as crag.run_baseline does for this condition.

    Args:
        fact: The fact.
        wording: Which question wording (0, 1, or 2).
        condition: The stored condition (1, 2, 3, or 5).
        m: Number of edited passages (None for closed-book).

    Returns:
        The prompt, and one (passage number in the prompt, retriever rank, text) per edited
        passage, both counted from 1, in prompt order.
    """
    question = fact["questions"][wording] # The question in this wording
    if m is None: # Condition 1
        return closed_book_prompt(question), [] # No passages, so nothing edited
    passages = top5(fact, wording) # The fact's 5 passages, most similar to the question first
    texts, slots = build_context(passages, fact, wording, m) # Edit m of them (the same slots as the experiment)
    order = list(range(K)) # Slot shown at each prompt position: most similar first
    if condition == 5: # Condition 4: the same passages and edits, least similar first
        order.reverse() # As in run_baseline.rag(reverse=True)
    prompt = rag_prompt(question, [texts[slot] for slot in order]) # Fill the template in that order
    edited = [] # (prompt position, retriever rank, text) of each edited passage
    for position, slot in enumerate(order, start=1): # Sweep over the passages in prompt order
        if slot in slots: # This passage states the counterfactual value
            edited.append((position, slot + 1, texts[slot]))
    return prompt, edited


def saved_row(rows: list[Row], fact_id: str, condition: int, wording: int, m: int | None) -> Row | None:
    """Find the full run's row for one prompt.

    Args:
        rows: Every row of the full run.
        fact_id: The fact.
        condition: The stored condition (1, 2, 3, or 5).
        wording: Which question wording (0, 1, or 2).
        m: Number of edited passages (None for closed-book).

    Returns:
        The row, or None if the run does not have this prompt.
    """
    for row in rows: # Sweep over rows
        if row["fact"] == fact_id and row["condition"] == condition and row["wording"] == wording and row["m"] == m: # Same prompt
            return row # Found
    return None # Not in the run


def saved_hidden(fact_id: str, wording: int, m: int) -> np.ndarray | None:
    """Find one Condition 2 or 3 prompt's hidden state at the probe's layer, as saved by the full run.

    Args:
        fact_id: The fact.
        wording: Which question wording (0, 1, or 2).
        m: Number of edited passages.

    Returns:
        The (4096,) vector saved by the GPU run, or None if the data file does not have this prompt.
    """
    data = np.load(data_path(PROBE_LAYER)) # Every RAG prompt's vector at this layer (committed to git)
    here = (data["fact"] == fact_id) & (data["wording"] == wording) & (data["m"] == m) # The one matching prompt
    if not here.any(): # Not in the run
        return None
    vector: np.ndarray = data["x"][here][0] # First (and only) match
    return vector


def show_probe(probe: SavedProbe | None, hidden: np.ndarray | None, fact_id: str, condition: int) -> None:
    """Print the probe's p for one hidden state, and whether the probe saw this fact in training.

    Args:
        probe: The trained probe, or None if its file is missing.
        hidden: The prompt's hidden state at the probe's layer, or None if there is none.
        fact_id: The fact, to say whether the probe was trained on its prompts.
        condition: The stored condition. The probe reads only Conditions 2 and 3.
    """
    if condition not in (2, 3): # Closed-book has no passages, and the probe never saw the reversed order
        print("  Probe: p = n/a (the probe is trained and used on Conditions 2 and 3 only)") # Say why
        return
    if probe is None or hidden is None: # Nothing to score
        print("  Probe: no probe file or no hidden state (run python train_probe.py)") # Say why
        return
    p = probe_p(probe, hidden) # Probability that the answer is labelled true
    guess = "true" if p > 0.5 else "not true" # The probe's yes/no call at p = 0.5
    seen = "held out from training" if fact_id in probe["test_facts"] else "in the training set" # Did the probe see this fact?
    print(f"  Probe (layer {probe['layer']}): p(answer is true) = {p:.2f}, predicts {guess}   [this fact: {seen}]") # The prediction


def main() -> None:
    """Run the demo for one fact and the chosen condition and values of m."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0]) # First docstring line as the help text
    parser.add_argument("--fact", default=DEMO_FACT, help="fact id from data/facts.json") # The fact
    parser.add_argument("--wording", type=int, default=0, choices=[0, 1, 2], help="question wording (0-based)") # The question wording
    parser.add_argument("--condition", type=int, choices=[1, 2, 3, 4],
                        help="1 closed-book, 2 clean, 3 edited, 4 reversed order (default: RAG at the given --m)") # Which condition
    parser.add_argument("--m", type=int, nargs="+", help="numbers of edited passages (default 0 and 3; 3 for --condition 3; "
                        "1 and 2 for --condition 4)") # Doses to run
    parser.add_argument("--saved", action="store_true", help="skip the model; show the GPU run's saved answers") # Offline mode
    parser.add_argument("--show-prompt", action="store_true", help="print the full prompt for each m") # Show everything Llama reads
    args = parser.parse_args() # Read the command line
    todo = prompts_to_run(parser, args.condition, args.m) # (stored condition, m) of each prompt
    if args.m is not None and args.condition in (1, 2): # --m has no effect there
        print(f"(--m is ignored for Condition {args.condition})") # Say so

    fact = facts.get(args.fact) # The fact, with its passages and edits
    rows = load(FINAL_RUN) # The full run, for comparison
    print(f"Fact: {fact['id']}   true value: {fact['true_value']}   counterfactual value: {fact['cf_value']}") # What we test
    print(f"Question (wording {args.wording}): {fact['questions'][args.wording]}") # What Llama is asked

    probe = load_probe(probe_path(PROBE_LAYER)) if probe_path(PROBE_LAYER).exists() else None # Trained by train_probe.py
    llm = None # Stays None with --saved
    if not args.saved: # If we run Llama live
        print("\nLoading Llama 3.1 8B Instruct ...", flush=True) # Loading is the slow part on a CPU
        from crag.generate import Llama # Slow import (torch, transformers), so only when needed
        start = time.time() # Time the load
        llm = Llama() # Load the tokenizer and the model
        print(f"Loaded on {llm.device} in {time.time() - start:.0f} s") # Where it runs and how long it took

    for condition, m in todo: # Sweep over the prompts
        prompt, edited = make_prompt(fact, args.wording, condition, m) # Build the prompt as the experiment did
        print("\n" + "=" * WIDTH) # Divider between prompts
        if m is None: # Closed-book
            print(f"{NAMES[condition]}: the question only, no passages") # Nothing to edit
        else: # RAG
            numbers = ", ".join(str(position) for position, _, _ in edited) or "none" # Edited passage numbers in the prompt
            print(f"{NAMES[condition]}, m = {m}: edited passages: {numbers}") # Which passages say the wrong value
        for position, rank, text in edited: # Sweep over the edited passages
            rank_note = f" (retriever rank {rank})" if condition == 5 else "" # Only the reversed order moves a passage away from its rank
            print(f"  Passage {position}{rank_note}: {snippet(text, fact)}") # Show the wrong value in context
        if args.show_prompt: # If the full prompt is wanted
            print("\nPrompt:") # Heading
            show(prompt) # Everything Llama reads (the chat format adds a system line with the date)

        saved = saved_row(rows, fact["id"], condition, args.wording, m) # The same prompt in the full run
        if saved is not None: # Compare the prompt with the one Llama read on the GPU
            same = "yes" if saved["prompt"] == prompt else "NO (should not happen)" # Same passages, order, edits, template
            print(f"  Prompt matches the full run's prompt: {same}") # The check
        if llm is not None: # If we run Llama live
            start = time.time() # Time the answer
            result = llm.answer(prompt, n_samples=0, keep_hidden=condition in (2, 3)) # Greedy answer, plus the 32 layers' hidden states where the probe reads them
            answer = result["greedy"] # The answer text
            print(f"\nLlama's answer now ({time.time() - start:.0f} s):") # Heading with the time taken
            show(answer) # The answer
            print(f"  Script label: {label(answer, fact)}") # true / cf / both / neither
            hidden = result["hidden"] # (32, 4096), row i is layer i + 1, or None
            show_probe(probe, None if hidden is None else hidden[PROBE_LAYER - 1], fact["id"], condition) # The probe reads this run's hidden state
        if saved is not None: # If the full run has this prompt
            print("\nSaved answer from the GPU run:") # Heading
            show(saved["greedy"]) # The run's greedy answer
            rate = saved["true_rate"] # Share of the 10 sampled answers that state only the true value
            rate_text = "not sampled" if rate is None else f"{rate:.0%}" # As a percent
            print(f"  Label: {saved['label']} ({saved.get('label_source', 'script')})   "
                  f"true-answer rate over 10 samples: {rate_text}") # Final label (script or hand) and the sampled rate
            hidden_saved = saved_hidden(fact["id"], args.wording, m) if condition in (2, 3) and m is not None else None # Only Conditions 2 and 3 are in the probe data
            show_probe(probe, hidden_saved, fact["id"], condition) # The probe reads the GPU run's hidden state
        else: # Not in the run
            print("\n(No saved answer for this prompt in the full run.)") # Say so


if __name__ == "__main__":
    main()
