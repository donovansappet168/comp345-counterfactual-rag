"""Closed-book screen (Condition 1, greedy only) of draft facts that are not in facts.json yet.

    python -m crag.screen_drafts data/fact_search/fact_drafts_round2.json results/screen_c1_cpu_round2

Each draft is asked all 3 wordings with no passages, the same way run_baseline.py runs
Condition 1. This tells us which drafts Llama already knows (parametric) and which it
misses on every wording (extractive), before anyone spends time checking their passages.
The drafts file is only read, and data/facts.json is never touched.

Output:
    <out folder>/baseline.jsonl   one row per (draft, wording), in the run_baseline.py format

If the run stops, start it again: drafts and wordings already in baseline.jsonl are skipped.
"""

import argparse
import json
import time
from pathlib import Path

from crag.run_baseline import closed_book
from crag.schema import Fact


def load_drafts(path: Path) -> list[Fact]:
    """Read the draft facts from a drafts file such as data/fact_search/fact_drafts_round2.json.

    Drafts have every Fact key, plus "likely_group" and "review", which Condition 1 ignores.

    Args:
        path: The drafts JSON file.

    Returns:
        The drafts, in file order.
    """
    with open(path, encoding="utf-8") as f: # Open the drafts file
        drafts: list[Fact] = json.load(f) # Parse the JSON list of drafts
    return drafts # Return the drafts


def already_done(output: Path) -> set[tuple[str, int]]:
    """Find which (draft, wording) pairs are already in the output file.

    Args:
        output: The screen's baseline.jsonl.

    Returns:
        The set of finished (fact id, wording) pairs.
    """
    done = set() # (fact, wording) pairs already saved
    if output.exists(): # If an earlier run left an output file
        with open(output, encoding="utf-8") as f: # Open it
            for line in f: # Sweep over saved rows
                row = json.loads(line) # Parse one row
                done.add((row["fact"], row["wording"])) # Mark this (fact, wording) as done
    return done # Return the finished pairs


def main() -> None:
    """Ask every draft's 3 wordings closed-book and save the greedy answers."""
    parser = argparse.ArgumentParser() # Command-line options
    parser.add_argument("drafts", type=Path) # The drafts JSON file
    parser.add_argument("out", type=Path) # The folder for baseline.jsonl
    parser.add_argument("--facts", nargs="*", help="draft ids to run (default: all)") # --facts a b: only these drafts
    args = parser.parse_args() # Read the options

    from crag.generate import Llama # Imported here because loading torch/transformers is slow

    drafts = load_drafts(args.drafts) # Load the drafts
    if args.facts: # If --facts was given
        drafts = [d for d in drafts if d["id"] in args.facts] # Keep only those drafts
    args.out.mkdir(parents=True, exist_ok=True) # Make the output folder if needed
    output = args.out / "baseline.jsonl" # Where the rows go
    done = already_done(output) # What an earlier run already finished
    llm = Llama() # Load Llama once (~45 s on CPU)

    with open(output, "a", encoding="utf-8") as out: # Append to the screen's baseline.jsonl
        for draft in drafts: # Sweep over drafts
            for wording in range(len(draft["questions"])): # Sweep over the 3 question wordings
                if (draft["id"], wording) in done: # If this one is already saved
                    continue # Skip it (lets a stopped run resume)
                start = time.time() # Start timer
                row = closed_book(llm, draft, wording, 0) # Condition 1, greedy only (no samples)
                out.write(json.dumps(row, ensure_ascii=False) + "\n") # Save the row as one JSON line
                out.flush() # Write it to disk now, so a crash loses at most one row
                seconds = time.time() - start # Time taken for this prompt
                print(f"C1 {draft['id']} w{wording} {row['label']:8} "
                      f"{seconds:5.0f}s  {row['greedy'][:60]!r}") # Progress line: draft, wording, label, time, start of the answer


if __name__ == "__main__":
    main() # Run the closed-book screen
