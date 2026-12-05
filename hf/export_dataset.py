"""Export the facts, prompts, answers, and hidden states for the Hugging Face dataset repo (hf/dataset/).

Run from the repo root (needs results/colab-l4-full/hidden/, about 1 GB, not in git; under a minute on a laptop CPU):

    PYTHONPATH=src .venv/Scripts/python hf/export_dataset.py

The script writes:

    facts.jsonl                       one line per fact (120): values, questions, edits, and its
                                      5 Baker passages with their source URLs
    prompts.jsonl                     one line per prompt of the full run (3,240): the prompt,
                                      Llama's greedy answer and final label, the 10 sampled answers.
                                      The 2,880 RAG prompts come first, then the 360 closed-book ones
    hidden_states/layer01.safetensors ... layer32.safetensors
                                      the last prompt token's hidden state at that layer for the
                                      2,880 RAG prompts (Conditions 2, 3, and 5), as float16. Row i
                                      belongs to the prompt whose hidden_index is i

Labels are the final ones the report uses: the scoring script's label, replaced by the hand
label where the script said "both" (crag.analyze.load does this). The AI-suggested labels in
the labeling files are not exported.

The dataset card (README.md) and the license files are written by hand.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch # noqa: F401  Imported before scipy (inside crag.analyze) to avoid an OpenMP crash on Windows
from safetensors.numpy import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src")) # Make the crag package importable without PYTHONPATH

from crag.analyze import groups, load # noqa: E402
from crag.config import FINAL_RUN, HF_DATASET_DIR, RESULTS # noqa: E402
from crag.facts import load as load_facts # noqa: E402
from crag.schema import Row # noqa: E402

CONDITION_NAMES = {1: "closed-book", # No passages; sorts the facts into groups
                   2: "clean RAG", # m = 0
                   3: "counterfactual dose", # m = 1 to 5, most similar passage shown first
                   5: "reversed order"} # Condition 4 in the report: m = 1 and 2, least similar passage shown first
PROMPT_KEYS = ["fact", "condition", "wording", "m", "question", "edited_slots", "prompt_order", "passage_ids",
               "retrieval_scores", "prompt", "prompt_tokens", "greedy", "label", "label_source", "script_label",
               "failure", "samples", "sample_labels", "true_rate", "cf_rate", "both_rate"] # Row fields to export, in this order
LIST_KEYS = ["edited_slots", "prompt_order", "passage_ids", "retrieval_scores"] # Written as [] when a row has none (the datasets
                        # library guesses a column's type from the first rows, and null there breaks the later lists)


def write_jsonl(path: Path, records: list[dict[str, object]]) -> None:
    """Write one JSON object per line.

    Args:
        path: Output file.
        records: The objects.
    """
    with open(path, "w", encoding="utf-8", newline="\n") as f: # Same line endings on every machine
        for record in records: # One line each
            f.write(json.dumps(record, ensure_ascii=False) + "\n") # Keep accents (Xóchitl Gálvez) readable
    print(f"wrote {path} ({len(records)} lines)") # Say where


def export_facts(group_of: dict[str, str]) -> None:
    """Write facts.jsonl: every fact with its group and its 5 passages.

    Args:
        group_of: fact -> "parametric", "extractive", or "mixed", from the closed-book answers.
    """
    records: list[dict[str, object]] = [] # One per fact
    for fact in load_facts(): # The 120 hand-checked facts, in file order
        passages = [] # The fact's 5 passages, fields in a fixed order
        for passage in fact["passages"]: # Sweep over its passages
            passages.append({"id": passage["id"], # "<slug>#<n>": the document and the passage's position in it
                             "url": passage["url"], # The page or PDF the text came from
                             "page_url": passage["page_url"], # The page (same as url for a web page)
                             "title": passage["title"], "date": passage["date"],
                             "source": passage["source"], # "page" or "pdf"
                             "text": passage["text"]}) # Unedited text (the edits list says how to edit)
        records.append({"id": fact["id"],
                        "group": group_of[fact["id"]], # From Condition 1 (facts.json may still say null)
                        "true_value": fact["true_value"], "cf_value": fact["cf_value"],
                        "questions": fact["questions"], # 3 wordings
                        "edits": fact["edits"], # [true form, counterfactual form] pairs used to edit the passages
                        "true_patterns": fact["true_patterns"], "cf_patterns": fact["cf_patterns"], # Regexes the scoring script uses
                        "passages": passages})
    write_jsonl(HF_DATASET_DIR / "facts.jsonl", records) # Save


def hidden_name(row: Row) -> str:
    """The file name run_baseline.rag() saved one prompt's hidden states under.

    Args:
        row: A RAG row (Condition 2, 3, or 5).

    Returns:
        The .npy file name inside results/<run>/hidden/.
    """
    return f"{row['fact']}_c{row['condition']}_w{row['wording']}_m{row['m']}.npy"


def export_prompts(rows: list[Row], group_of: dict[str, str]) -> list[Row]:
    """Write prompts.jsonl: every prompt of the full run, with the row of its hidden state.

    Args:
        rows: Every row of the full run, with the final labels.
        group_of: fact -> group.

    Returns:
        The RAG rows, in hidden_index order (the order of the hidden-state files' rows).
    """
    records: list[dict[str, object]] = [] # One per prompt
    with_hidden: list[Row] = [] # RAG rows, in the order their vectors are stacked
    rag_first = [row for row in rows if row["condition"] != 1] + [row for row in rows if row["condition"] == 1] # The datasets
    # library guesses a column's type from the first rows; 360 closed-book rows of null m would break the later numbers.
    # With RAG rows first, a RAG prompt's line number (from 0) is also its hidden_index
    for row in rag_first: # RAG prompts in baseline.jsonl order, then closed-book
        record: dict[str, object] = {key: row.get(key) for key in PROMPT_KEYS} # Missing keys (e.g. m for closed-book) become null
        for key in LIST_KEYS: # A list field missing from this row
            if record[key] is None: # becomes [] rather than null, so readers see one type per column
                record[key] = []
        record["group"] = group_of[row["fact"]] # Handy for filtering
        record["condition_name"] = CONDITION_NAMES[row["condition"]] # Plain name next to the number
        record["hidden_index"] = None # Closed-book prompts have no saved hidden state
        if row["condition"] != 1: # A RAG prompt
            record["hidden_index"] = len(with_hidden) # Its row in every hidden_states/layerNN file
            with_hidden.append(row)
        records.append(record)
    write_jsonl(HF_DATASET_DIR / "prompts.jsonl", records) # Save
    return with_hidden


def export_hidden(rows: list[Row]) -> None:
    """Write one safetensors file per layer, each (prompts, 4096) in float16.

    Args:
        rows: The RAG rows, in hidden_index order.
    """
    folder = HF_DATASET_DIR / "hidden_states" # One file per layer
    folder.mkdir(parents=True, exist_ok=True) # Create it if needed
    stacked = np.stack([np.load(RESULTS / FINAL_RUN / "hidden" / hidden_name(row)) for row in rows]) # (prompts, 32, 4096), float16 as saved
    for layer in range(stacked.shape[1]): # 0-based, so index `layer` is layer layer + 1
        path = folder / f"layer{layer + 1:02d}.safetensors" # layer01 ... layer32, so they sort in order
        x = np.ascontiguousarray(stacked[:, layer, :]).astype(np.float16) # safetensors needs one contiguous block
        save_file({"hidden": x}, str(path), metadata={"layer": str(layer + 1), "rows": "row i is the prompt with hidden_index i"}) # Save
    print(f"wrote {stacked.shape[1]} files to {folder}, each {stacked.shape[0]} x {stacked.shape[2]}") # Say where


def main() -> None:
    """Export the facts, the prompts, and the hidden states."""
    HF_DATASET_DIR.mkdir(parents=True, exist_ok=True) # Create the folder if needed
    rows = load(FINAL_RUN) # Every prompt of the full run, hand labels applied
    group_of = groups(rows) # fact -> group, from the closed-book answers
    export_facts(group_of) # facts.jsonl
    with_hidden = export_prompts(rows, group_of) # prompts.jsonl
    export_hidden(with_hidden) # hidden_states/


if __name__ == "__main__":
    main()
