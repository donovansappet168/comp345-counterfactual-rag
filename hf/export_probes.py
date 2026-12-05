"""Export our trained probes as safetensors files for the Hugging Face model repo (hf/model/).

Run from the repo root (needs results/colab-l4-full/hidden/, about 1 GB, not in git; about 2 minutes on a laptop CPU):

    PYTHONPATH=src .venv/Scripts/python hf/export_probes.py

Llama 3.1 8B Instruct and the MiniLM retriever are frozen, so the probes are the only models
this project trains. A probe is a logistic regression (4096 -> 1) on the last prompt token's
hidden state at one layer. It gives p, the probability that Llama's greedy answer is labelled true.

The script writes three files to hf/model/:

    probe_layer28_heldout.safetensors  the demo probe from train_probe.py: trained on 96 facts and
                                       tested on the other 24, so its test numbers are honest
    probes_all_layers.safetensors      one probe per layer (32), each refit on all 120 facts with the
                                       settings tuning chose for that layer (probe_layers.csv). These
                                       have no held-out test of their own: their held-out numbers are
                                       the 5-fold results in probes.md, which used the same settings
    config.json                        what the numbers mean: layer numbering, sizes, scaling, label,
                                       base model, prompt template

It also copies fig_probe_layers.png from the 5-fold run, for the model card. The card itself
(README.md), LICENSE, and NOTICE are written by hand.

Each probe is stored with the mean and spread used to rescale its inputs, so a user needs
only the hidden state: p = sigmoid(weight . ((h - mean) / std) + bias).
"""

import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src")) # Make the crag package importable without PYTHONPATH

from crag.analyze import auc, load, rag_rows # noqa: E402
from crag.config import (BASE_MODEL, CHAT_DATE, FINAL_RUN, GENERATOR, HF_MODEL_DIR, PROBE_FOLDS, PROBE_LAYER, PROBE_LR, # noqa: E402
                         PROBE_STEPS, PROBE_WEIGHT_DECAYS, RESULTS, SEED)
from crag.probes import fit_scaling, load_hidden, load_probe, probe_path, train_probe # noqa: E402
from crag.prompt import RAG_TEMPLATE # noqa: E402

HELDOUT_FILE = "probe_layer28_heldout.safetensors" # The demo probe, tested on facts it never saw
ALL_LAYERS_FILE = "probes_all_layers.safetensors" # The 32 refit probes
HIDDEN_SIZE = 4096 # Length of one Llama 3.1 8B hidden state
NUM_LAYERS = 32 # Transformer layers in Llama 3.1 8B


def export_heldout() -> dict[str, object]:
    """Copy the layer-28 demo probe (written by train_probe.py) into a safetensors file.

    Returns:
        Its settings and test split, for config.json.

    Raises:
        FileNotFoundError: If probe_layer28.npz is missing (run python train_probe.py first).
    """
    probe = load_probe(probe_path(PROBE_LAYER)) # Weight, bias, scaling, and its test split
    tensors = {"weight": probe["weight"].astype(np.float32), # (4096,)
               "bias": np.array([probe["bias"]], dtype=np.float32), # (1,): safetensors stores arrays, not plain numbers
               "mean": probe["mean"].astype(np.float32), # (4096,) training prompts' mean of each feature
               "std": probe["std"].astype(np.float32)} # (4096,) and spread
    info: dict[str, object] = {"layer": probe["layer"], # Counted from 1
                               "test_fold": probe["test_fold"], # Fold of facts held out
                               "test_facts": probe["test_facts"], # The 24 facts it never saw
                               "epochs": probe["epochs"], # Full-batch Adam steps
                               "weight_decay": probe["weight_decay"]} # L2 penalty
    metadata = {key: json.dumps(value) for key, value in info.items()} # safetensors metadata must be text
    save_file(tensors, str(HF_MODEL_DIR / HELDOUT_FILE), metadata=metadata) # Write the file
    print(f"wrote {HF_MODEL_DIR / HELDOUT_FILE} (layer {probe['layer']}, {len(probe['test_facts'])} held-out facts)") # Say where
    return info


def tuned_settings() -> list[tuple[int, float]]:
    """Read each layer's tuned step count and L2 penalty from the 5-fold probe run.

    Returns:
        One (steps, weight decay) per layer, layer 1 first: the median step count and the
        most common penalty the 5 folds chose (columns of probe_layers.csv).
    """
    path = RESULTS / FINAL_RUN / "analysis" / "probe_layers.csv" # Written by python -m crag.probes
    settings = [] # One pair per layer
    with open(path, encoding="utf-8") as f: # Plain CSV, one line per layer
        for line in csv.DictReader(f): # Sweep over layers, in order
            settings.append((int(float(line["median_steps"])), float(line["weight_decay"]))) # Median can be written as 28.0
    return settings


def refit_all_layers() -> dict[str, np.ndarray]:
    """Train one probe per layer on all 2,160 RAG prompts (all 120 facts), with that layer's tuned settings.

    Returns:
        The stacked arrays to save: weight and scaling (32, 4096), bias, steps, and weight
        decay (32,). Row i is layer i + 1.
    """
    rag = rag_rows(load(FINAL_RUN)) # The 2,160 RAG prompts (Conditions 2 and 3)
    y = np.array([1.0 if row["label"] == "true" else 0.0 for row in rag]) # Target: greedy answer is true
    hidden = load_hidden(FINAL_RUN, rag) # (2160, 32, 4096), float32
    settings = tuned_settings() # (steps, weight decay) per layer
    arrays: dict[str, list[np.ndarray]] = {"weight": [], "bias": [], "mean": [], "std": []} # Filled one layer at a time
    for layer in range(NUM_LAYERS): # 0-based, so row `layer` is layer layer + 1
        steps, weight_decay = settings[layer] # This layer's tuned settings
        centre, spread = fit_scaling(hidden[:, layer, :]) # Mean and spread over every prompt
        x = torch.tensor((hidden[:, layer, :] - centre) / spread, dtype=torch.float32) # Rescaled inputs
        probe, _ = train_probe(x, torch.tensor(y, dtype=torch.float32), weight_decay, steps) # Same training as crag.probes
        with torch.no_grad(): # No gradients needed to predict
            p = torch.sigmoid(probe(x).squeeze(1)).numpy() # p on its own training prompts
        print(f"layer {layer + 1:2d}: {steps:3d} steps, L2 {weight_decay:g}, "
              f"training AUC {auc(p, y):.2f} (seen facts, so not a result)") # Progress
        arrays["weight"].append(probe.weight.detach().numpy()[0]) # (4096,)
        arrays["bias"].append(probe.bias.detach().numpy()) # (1,)
        arrays["mean"].append(centre) # (4096,)
        arrays["std"].append(spread) # (4096,)
    stacked = {name: np.stack(rows).astype(np.float32) for name, rows in arrays.items()} # (32, 4096), bias (32, 1)
    stacked["bias"] = stacked["bias"][:, 0] # (32,)
    stacked["steps"] = np.array([steps for steps, _ in settings], dtype=np.int32) # Adam steps per layer
    stacked["weight_decay"] = np.array([decay for _, decay in settings], dtype=np.float32) # L2 penalty per layer
    return stacked


def write_config(heldout: dict[str, object], n_test: int, n_prompts: int, n_facts: int) -> None:
    """Write config.json: what the files hold and how to apply a probe.

    Args:
        heldout: The demo probe's settings and test split, from export_heldout().
        n_test: Number of facts held out from the demo probe.
        n_prompts: Number of training prompts.
        n_facts: Number of facts they come from.
    """
    config = {
        "model_type": "linear_probe", # Not a transformers model; read the files with safetensors
        "base_model": BASE_MODEL, # The frozen model whose hidden states the probes read
        "base_model_copy_used": GENERATOR, # Same weights, no access request
        "hidden_size": HIDDEN_SIZE,
        "num_layers": NUM_LAYERS,
        "recommended_layer": PROBE_LAYER, # Highest within-m AUC in the 5-fold run
        "layer_numbering": "1 to 32. Layer L is outputs.hidden_states[L] in transformers (with output_hidden_states=True); hidden_states[0] is the embeddings.",
        "token": "the last prompt token: the end of the assistant header added by the chat template (add_generation_prompt=True)",
        "chat_date": CHAT_DATE, # Pinned "Today Date" of Llama 3.1's chat template
        "prompt_template": RAG_TEMPLATE, # Passages are "Passage 1: ...", one blank line apart
        "dtype": "Llama ran in bfloat16; hidden states were saved as float16 and cast to float32 for the probes",
        "scaling": "x = (h - mean) / std, with mean and std stored in each file (std already includes + 1e-6)",
        "output": "p = sigmoid(weight . x + bias)",
        "label": {"1": "Llama's greedy answer gives the true value (labelled by the scoring script, or by hand when it names both values)",
                  "0": "the answer gives the counterfactual value, mixes both values, or gives neither"},
        "training": {"loss": "binary cross-entropy", "optimizer": "Adam, full batch", "learning_rate": PROBE_LR,
                     "weight_decays_tried": PROBE_WEIGHT_DECAYS, "max_steps": PROBE_STEPS, "seed": SEED,
                     "tuning": f"{PROBE_FOLDS} folds split by fact; inside each training set, one fold of training facts "
                               "is held out to choose the L2 penalty and step count by AUC"},
        "files": {
            HELDOUT_FILE: {"layers": [heldout["layer"]], "trained_on": f"{n_facts - n_test} facts ({PROBE_FOLDS - 1} of {PROBE_FOLDS} folds)",
                           "evaluated_on_held_out_facts": True, **heldout},
            ALL_LAYERS_FILE: {"layers": list(range(1, NUM_LAYERS + 1)), "row": "row i is layer i + 1",
                              "trained_on": f"all {n_facts} facts ({n_prompts} prompts)",
                              "evaluated_on_held_out_facts": False,
                              "settings": "steps and weight_decay per layer: the median and most common choice "
                                          "of the 5 folds in probe_layers.csv"},
        },
    }
    path = HF_MODEL_DIR / "config.json" # Next to the weights
    path.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8") # Readable JSON
    print(f"wrote {path}") # Say where


def main() -> None:
    """Export the held-out demo probe, refit and export all 32 layers, and write config.json."""
    HF_MODEL_DIR.mkdir(parents=True, exist_ok=True) # Create the folder if needed
    heldout = export_heldout() # Layer 28, tested on 24 held-out facts
    stacked = refit_all_layers() # 32 probes on all facts
    save_file(stacked, str(HF_MODEL_DIR / ALL_LAYERS_FILE), metadata={"rows": "row i is layer i + 1"}) # Write the file
    print(f"wrote {HF_MODEL_DIR / ALL_LAYERS_FILE}") # Say where
    rag = rag_rows(load(FINAL_RUN)) # Only to count prompts and facts for config.json
    n_test = len(load_probe(probe_path(PROBE_LAYER))["test_facts"]) # Facts the demo probe never saw
    write_config(heldout, n_test, len(rag), len({row["fact"] for row in rag})) # Describe the files
    figure = RESULTS / FINAL_RUN / "analysis" / "fig_probe_layers.png" # Drawn by python -m crag.probes
    shutil.copy(figure, HF_MODEL_DIR / figure.name) # The model card shows this figure
    print(f"copied {figure.name}") # Say what


if __name__ == "__main__":
    main()
