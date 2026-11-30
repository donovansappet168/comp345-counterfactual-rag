"""Recompute hidden states that are missing for prompts already in results/baseline.jsonl.

    python -m crag.fill_hidden            # fill every missing results/hidden/*.npy file
    python -m crag.fill_hidden --check    # only count what is missing (no model load)

Every Condition 2, 3, and 5 row in baseline.jsonl should have a hidden-state file
results/hidden/<fact>_c<condition>_w<wording>_m<m>.npy (see run_baseline.rag). If a Colab
session ends before Google Drive has saved every file, the row can survive while its file is
lost. The row keeps the exact prompt, so the file can be rebuilt with one forward pass over
that prompt: no answers are generated, so this takes about a second per prompt on a GPU
instead of about 20 seconds for a full row. Run it on the same GPU type as the run itself.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from crag.run_baseline import HIDDEN_DIR, OUTPUT
from crag.schema import Row


def missing_rows() -> list[tuple[Row, Path]]:
    """Find the RAG rows of baseline.jsonl whose hidden-state file does not exist.

    Returns:
        (row, path the file should have) for every missing file, in file order.
    """
    missing: list[tuple[Row, Path]] = [] # Rows that still need their hidden states
    with open(OUTPUT, encoding="utf-8") as f: # Open results/baseline.jsonl
        for line in f: # One row per line
            row: Row = json.loads(line) # Parse the row
            if row["condition"] not in (2, 3, 5): # Closed-book rows have no hidden states
                continue
            path = HIDDEN_DIR / f"{row['fact']}_c{row['condition']}_w{row['wording']}_m{row['m']}.npy" # Same name run_baseline.rag uses
            if not path.exists(): # Lost or never written
                missing.append((row, path))
    return missing # Return the rows to fill


def main() -> None:
    """Recompute and save every missing hidden-state file."""
    parser = argparse.ArgumentParser() # Command-line options
    parser.add_argument("--check", action="store_true", help="only count the missing files") # --check: no model, just count
    args = parser.parse_args() # Read the options

    missing = missing_rows() # What is missing
    print(f"{len(missing)} hidden-state files missing in {HIDDEN_DIR}") # Report the count
    if args.check or not missing: # Nothing more to do
        return

    from crag.generate import Llama # Imported here because loading torch/transformers is slow

    HIDDEN_DIR.mkdir(exist_ok=True) # Make results/hidden/ if needed
    llm = Llama() # Load Llama once
    for i, (row, path) in enumerate(missing, start=1): # Sweep over the missing files
        start = time.time() # Start timer
        hidden = llm.hidden_states(llm.encode(row["prompt"])) # One forward pass over the saved prompt, (32, 4096)
        np.save(path, hidden.astype(np.float16)) # Save as 16-bit, the same format run_baseline uses
        print(f"{i}/{len(missing)} {path.name} {time.time() - start:.1f}s") # Progress line


if __name__ == "__main__":
    main() # Fill the missing files
