"""Live inference demo: one fact, a few values of m, Llama's answer, its label, and the probe's p.

Run from the repo root:

    python demo.py                              # Mexico's president, wording 0, m = 0 and 3 (loads Llama)
    python demo.py --m 0 1 2 3                  # more values of m
    python demo.py --fact nafta_start           # a held-out fact where the probe is wrong
    python demo.py --fact usmca_start --wording 2
    python demo.py --saved                      # no model: show the answers saved from the GPU run
    python demo.py --show-prompt                # also print the full prompt

For each m, the script builds the prompt exactly as the experiment did (same 5 passages, same
retriever order, same edited slots, same template), asks Llama 3.1 8B Instruct for its greedy
answer, and labels the answer with the scoring script (true / cf / both / neither). The trained
probe (results/colab-l4-full/probe_data/probe_layer28.npz, written by train_probe.py) then reads
Llama's layer-28 hidden state for the same prompt and gives p, its predicted probability that
the answer is labelled true. The script then prints the answer, label, and probe p saved from the
full run on the Colab L4 GPU, and the true-answer rate of that run's 10 sampled answers, for
comparison.

The default fact (who became Mexico's president in 2024) is in the fold of facts the probe was
not trained on. We picked it from those held-out facts because the probe gets both prompts
right (p = 0.79 at m = 0, 0.45 at m = 3). The probe is weak on many others: for nafta_start, in the
same held-out fold, p stays near 0.3 at every m, so it calls even the true m = 0 answer wrong.

Llama needs about 16 GB of memory. On a laptop CPU, loading takes about a minute and each
answer one to two minutes; on a GPU, a few seconds. --saved needs no model and takes under a
minute: its probe p comes from the hidden states the GPU run saved
(results/colab-l4-full/probe_data/layer28.npz).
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
from crag.config import DEMO_FACT, FINAL_RUN, PROBE_LAYER # noqa: E402
from crag.edit import build_context # noqa: E402
from crag.probes import data_path, load_probe, probe_p, probe_path # noqa: E402
from crag.prompt import rag_prompt # noqa: E402
from crag.run_baseline import top5 # noqa: E402
from crag.schema import Fact, Row, SavedProbe # noqa: E402
from crag.score import label # noqa: E402

WIDTH = 100 # Characters per printed line
SNIPPET = 70 # Characters shown on each side of an edited value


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


def saved_row(rows: list[Row], fact_id: str, wording: int, m: int) -> Row | None:
    """Find the full run's row for one prompt.

    Args:
        rows: Every row of the full run.
        fact_id: The fact.
        wording: Which question wording (0, 1, or 2).
        m: Number of edited passages.

    Returns:
        The Condition 2 (m = 0) or Condition 3 row, or None if the run does not have it.
    """
    for row in rows: # Sweep over rows
        if row["fact"] == fact_id and row["wording"] == wording and row["m"] == m and row["condition"] in (2, 3): # Same prompt, normal order
            return row # Found
    return None # Not in the run


def saved_hidden(fact_id: str, wording: int, m: int) -> np.ndarray | None:
    """Find one prompt's hidden state at the probe's layer, as saved by the full run.

    Args:
        fact_id: The fact.
        wording: Which question wording (0, 1, or 2).
        m: Number of edited passages.

    Returns:
        The (4096,) vector saved by the GPU run, or None if the data file does not have it.
    """
    data = np.load(data_path(PROBE_LAYER)) # Every RAG prompt's vector at this layer (committed to git)
    here = (data["fact"] == fact_id) & (data["wording"] == wording) & (data["m"] == m) # The one matching prompt
    if not here.any(): # Not in the run
        return None
    vector: np.ndarray = data["x"][here][0] # First (and only) match
    return vector


def show_probe(probe: SavedProbe | None, hidden: np.ndarray | None, fact_id: str) -> None:
    """Print the probe's p for one hidden state, and whether the probe saw this fact in training.

    Args:
        probe: The trained probe, or None if its file is missing.
        hidden: The prompt's hidden state at the probe's layer, or None if there is none.
        fact_id: The fact, to say whether the probe was trained on its prompts.
    """
    if probe is None or hidden is None: # Nothing to score
        print("  Probe: no probe file or no hidden state (run python train_probe.py)") # Say why
        return
    p = probe_p(probe, hidden) # Probability that the answer is labelled true
    guess = "true" if p > 0.5 else "not true" # The probe's yes/no call at p = 0.5
    seen = "held out from training" if fact_id in probe["test_facts"] else "in the training set" # Did the probe see this fact?
    print(f"  Probe (layer {probe['layer']}): p(answer is true) = {p:.2f}, predicts {guess}   [this fact: {seen}]") # The prediction


def main() -> None:
    """Run the demo for one fact and the chosen values of m."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0]) # First docstring line as the help text
    parser.add_argument("--fact", default=DEMO_FACT, help="fact id from data/facts.json") # The fact
    parser.add_argument("--wording", type=int, default=0, choices=[0, 1, 2], help="question wording (0-based)") # The question wording
    parser.add_argument("--m", type=int, nargs="+", default=[0, 3], help="numbers of edited passages, 0 to 5") # Doses to run
    parser.add_argument("--saved", action="store_true", help="skip the model; show the GPU run's saved answers") # Offline mode
    parser.add_argument("--show-prompt", action="store_true", help="print the full prompt for each m") # Show everything Llama reads
    args = parser.parse_args() # Read the command line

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

    passages = top5(fact, args.wording) # The fact's 5 passages, most similar to the question first
    for m in args.m: # Sweep over the doses
        texts, slots = build_context(passages, fact, args.wording, m) # Edit m of them (the same slots as the experiment)
        prompt = rag_prompt(fact["questions"][args.wording], texts) # Fill the template, most similar passage first
        edited = ", ".join(str(slot + 1) for slot in sorted(slots)) or "none" # Edited passage numbers, counted from 1
        print("\n" + "=" * WIDTH) # Divider between doses
        print(f"m = {m}: edited passages: {edited}") # Which passages say the wrong value
        for slot in sorted(slots): # Sweep over the edited passages
            print(f"  Passage {slot + 1}: {snippet(texts[slot], fact)}") # Show the wrong value in context
        if args.show_prompt: # If the full prompt is wanted
            print("\nPrompt:") # Heading
            show(prompt) # Everything Llama reads (the chat format adds a system line with the date)

        saved = saved_row(rows, fact["id"], args.wording, m) # The same prompt in the full run
        if llm is not None: # If we run Llama live
            start = time.time() # Time the answer
            result = llm.answer(prompt, n_samples=0, keep_hidden=True) # Greedy answer and the 32 layers' hidden states
            answer = result["greedy"] # The answer text
            print(f"\nLlama's answer now ({time.time() - start:.0f} s):") # Heading with the time taken
            show(answer) # The answer
            print(f"  Script label: {label(answer, fact)}") # true / cf / both / neither
            hidden = result["hidden"] # (32, 4096), row i is layer i + 1
            show_probe(probe, None if hidden is None else hidden[PROBE_LAYER - 1], fact["id"]) # The probe reads this run's hidden state
            if saved is not None and saved["prompt"] != prompt: # If the prompt differs from the run's
                print("  Note: this prompt differs from the full run's prompt for the same m.") # Should not happen
        if saved is not None: # If the full run has this prompt
            print("\nSaved answer from the GPU run:") # Heading
            show(saved["greedy"]) # The run's greedy answer
            rate = saved["true_rate"] # Share of the 10 sampled answers that state only the true value
            rate_text = "not sampled" if rate is None else f"{rate:.0%}" # As a percent
            print(f"  Label: {saved['label']} ({saved.get('label_source', 'script')})   "
                  f"true-answer rate over 10 samples: {rate_text}") # Final label (script or hand) and the sampled rate
            show_probe(probe, saved_hidden(fact["id"], args.wording, m), fact["id"]) # The probe reads the GPU run's hidden state
        else: # Not in the run
            print("\n(No saved answer for this prompt in the full run.)") # Say so


if __name__ == "__main__":
    main()
