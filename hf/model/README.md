---
license: llama3.1
license_name: llama3.1
license_link: LICENSE
base_model: meta-llama/Llama-3.1-8B-Instruct
library_name: pytorch
language:
- en
datasets:
- dsappet/counterfactual-rag-flips
tags:
- built-with-llama
- llama-3.1
- linear-probe
- probing
- interpretability
- retrieval-augmented-generation
- knowledge-conflicts
- counterfactual
- safetensors
---

# Llama 3.1 8B Instruct flip probes

**Built with Llama.**

These are linear probes that read one hidden state of
[Llama 3.1 8B Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) and predict
whether its answer to a question will stay true when some of the retrieved passages state a
wrong value. We trained them for a COMP 345 term project at Rice University (Donovan Sappet and
Zane Braunstein, fall 2026).

- Training data (facts, passages, answers, labels, hidden states): https://huggingface.co/datasets/dsappet/counterfactual-rag-flips
- Code and results: https://github.com/donovansappet168/comp345-counterfactual-rag
- Web demo, "Flip the Fact": https://huggingface.co/spaces/dsappet/flip-the-fact
- Report: *How Much Incorrect Retrieved Context Does It Take to Flip an LLM's Answer?* (see Citation)

Llama itself is not in this repo. Llama and the retriever (all-MiniLM-L6-v2) stay frozen in our
project. The probes are the only models we trained.

## Model description

We ask Llama a short question (for example, who became president of Mexico in October 2024) and
show the model 5 retrieved passages. In m of the 5 passages (m = 0 to 5), we replace the true value
with one wrong value, the counterfactual (for example, "Claudia Sheinbaum" becomes "Xóchitl
Gálvez"). Llama's greedy answer is then labelled true or not true.

A probe is a logistic regression with 4,096 inputs and 1 output:

    x = (h - mean) / std
    p = sigmoid(weight · x + bias)

Here h is Llama's hidden state for the last prompt token at one layer (4,096 numbers), mean and
std rescale each input to mean 0 and spread 1, and p is the predicted probability that the
greedy answer is labelled true. Each file stores weight, bias, mean, and std, so you need only h.

| File | What it holds | Trained on | Tested on held-out facts? |
|---|---|---|---|
| `probe_layer28_heldout.safetensors` | One probe for layer 28 (the layer with the highest within-m AUC). Tensors `weight` (4096), `bias` (1), `mean` (4096), `std` (4096). Its 24 test facts are in the file's metadata. | 96 facts (1,728 prompts) | Yes: the other 24 facts (432 prompts) |
| `probes_all_layers.safetensors` | One probe per layer, 32 in all. Tensors `weight`, `mean`, `std` (32 × 4096), `bias`, `steps`, `weight_decay` (32). Row i is layer i + 1. | All 120 facts (2,160 prompts) | No. These were refit on all the data for release. Their held-out numbers are the 5-fold results below, which used the same settings. |
| `config.json` | Layer numbering, sizes, scaling, label meaning, prompt template, chat date, training settings. | | |
| `fig_probe_layers.png` | Probe AUC and knowledge-probe accuracy for every layer. | | |

Use the held-out file when you want a probe whose test numbers you can check. Use the
all-layers file when you want one probe per layer trained on as much data as we have.

## Intended use

- Research on knowledge conflicts: what happens inside a language model when retrieved text
  disagrees with what the model learned in training.
- Teaching and replication: the probes reproduce the numbers in our report, and the code to
  train them is in the GitHub repo.
- A starting point for other probes on Llama 3.1 8B Instruct hidden states.

## Out-of-scope use

- **Not a production detector.** The probes do not tell you whether a real RAG answer is
  correct. Their overall AUC (0.63 at layer 28) is far below what m alone gives (0.88).
- Other models. The probes read Llama 3.1 8B Instruct's hidden states only. A different model,
  a fine-tuned copy, or a quantized copy gives different hidden states.
- Other prompts. We trained on one prompt template with 5 passages and one fixed chat date.
  Other formats were not tested.
- Judging truth in general. The label says whether Llama's answer matches our true value for
  120 hand-checked facts. It says nothing about facts outside that set.

## How to use

The probe needs the exact prompt format we used: Llama's chat template with the date pinned to
26 Oct 2026, our RAG template as the user message, and the hidden state of the last token
after the assistant header.

```python
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors.numpy import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = "dsappet/Llama-3.1-8B-Instruct-flip-probes"
LAYER = 28  # counted from 1
probe = load_file(hf_hub_download(REPO, "probe_layer28_heldout.safetensors"))

# unsloth/Llama-3.1-8B-Instruct has the same weights and needs no access request
model_id = "meta-llama/Llama-3.1-8B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto")

TEMPLATE = "Use the passages below to answer the question.\n\n{passages}\n\nQuestion: {question}\nAnswer:"
question = "Who became president of Mexico in October 2024?"
passages = ["...", "...", "...", "...", "..."]  # 5 retrieved passages, most similar first
numbered = "\n\n".join(f"Passage {i}: {text}" for i, text in enumerate(passages, start=1))
prompt = TEMPLATE.format(passages=numbered, question=question)

input_ids = tokenizer.apply_chat_template(
    [{"role": "user", "content": prompt}], add_generation_prompt=True,
    return_tensors="pt", return_dict=True, date_string="26 Oct 2026",
)["input_ids"].to(model.device)
with torch.no_grad():
    out = model(input_ids, output_hidden_states=True)
h = out.hidden_states[LAYER][0, -1].float().cpu().numpy()  # hidden_states[0] is the embeddings

x = (h - probe["mean"]) / probe["std"]
p = 1 / (1 + np.exp(-(x @ probe["weight"] + probe["bias"][0])))
print(f"p(answer stays true) = {p:.2f}")
```

For layer L of the all-layers file, use row L − 1:

```python
probes = load_file(hf_hub_download(REPO, "probes_all_layers.safetensors"))
row = LAYER - 1
x = (h - probes["mean"][row]) / probes["std"][row]
p = 1 / (1 + np.exp(-(x @ probes["weight"][row] + probes["bias"][row])))
```

We ran this snippet on the demo question (wording 0 of `mexico_president_2024`, a fact the
held-out probe never saw), on a laptop CPU. With clean passages, Llama answers Claudia Sheinbaum
and the probe gives p = 0.78 (0.79 from the hidden state saved on the GPU). With 3 of 5 passages
edited, Llama answers Xóchitl Gálvez and p = 0.45. This is a
clear case we picked. On other held-out facts the probe is wrong: for `nafta_start`, p stays near
0.3 at every m, so the probe calls even the true m = 0 answer wrong.

## Training data

All of the data below, including the hidden states for every layer, is in the dataset repo
[dsappet/counterfactual-rag-flips](https://huggingface.co/datasets/dsappet/counterfactual-rag-flips).

- **Facts.** 120 short-answer facts (numbers, names, and dates), each checked by hand. Each fact
  has one true value, one counterfactual value, 3 question wordings, and 5 passages that state
  the fact in 5 non-identical sentences. By closed-book answers, 52 facts are *parametric*
  (Llama answers all 3 wordings right with no passages), 49 are *extractive* (none right), and
  19 are *mixed*.
- **Passages.** From Baker Institute for Public Policy publications (bakerinstitute.org): the
  `/research/` web pages and the PDF reports they link to, split into passages of at least 120
  words. The retriever (all-MiniLM-L6-v2) orders each fact's 5 passages by similarity to the
  question. We thank the Baker Institute, which allows reproduction with credit.
- **Edits.** For m = 0 to 5, we replace every form of the true value with the counterfactual
  value in m of the 5 passages. The edited passages are nested: one random passage order per
  fact and wording (fixed seed), and the first m in that order are edited.
- **Prompts.** 120 facts × 3 wordings × 6 values of m = 2,160 prompts, run on a Colab L4 GPU in
  bfloat16. For each prompt we kept the last prompt token's hidden state at all 32 layers.
- **Labels.** Llama's greedy answer (up to 192 new tokens). A script labels each answer true,
  counterfactual, both, or neither. We labelled by hand every answer the script called "both"
  (422 of the 2,160). No LLM judge was used. The target is 1 when the final label is true:
  1,059 of 2,160 prompts.

## Training procedure

- Loss and optimizer: binary cross-entropy, Adam with learning rate 0.01, full batch (every
  training prompt in every step), at most 500 steps, seed 345.
- Inputs are rescaled with the training prompts' mean and spread of each of the 4,096 features.
- **Split by fact.** All 18 prompts of a fact are on the same side. The 120 facts are dealt into
  5 folds, and each fold is the test set once.
- **Tuning without the test facts.** Inside each training set, one fold of training facts is
  held out. The L2 penalty (0.01, 0.1, 1, or 10) and the step count with the highest AUC on that
  fold are then used to train on the whole training set.
- `probe_layer28_heldout`: 28 steps and L2 penalty 1 (layer 28's median step count and most
  common penalty across the 5 folds), trained on folds 0 to 3, tested on fold 4.
- `probes_all_layers`: each layer uses its own median step count and most common penalty, and
  is trained on all 120 facts. Training on a laptop CPU takes about 2 minutes for all 32 layers.

## Evaluation

Every number below comes from the 5-fold run: each prompt is predicted by a probe that never saw
its fact. Sources: `python results.py`, `results/colab-l4-full/analysis/probes.md`, and
`probe_checks.md` in the GitHub repo.

**Within-m AUC** is the AUC computed separately among prompts with the same m (m = 1 to 4, where
both labels occur), then averaged by prompt count. An input of m alone scores 0.50 here, so this
number shows what the probe adds beyond counting the edited passages.

| Predictor | AUC | Within-m AUC | Accuracy |
|---|---|---|---|
| m alone (logistic regression on m) | 0.88 | 0.50 | 0.81 |
| Probe, layer 28 | 0.63 | **0.74** | 0.59 |
| Probe, layer 31 (highest overall AUC) | 0.64 | 0.73 | 0.61 |
| m + layer-28 probe | **0.91** | 0.73 | |
| Llama's own 10 sampled answers (a yardstick, not a probe) | 0.96 | 0.86 | |

- Adding the probe to m raises AUC by 0.031 (95% interval 0.018 to 0.044, from 2,000 resamples of
  facts).
- **Passage-conflict probe.** The same kind of probe at layer 28, trained to tell prompts whose
  passages disagree (m = 1 to 4) from prompts whose passages agree (m = 0 or 5): AUC 0.85.
- **Knowledge probe.** On the 303 clean prompts (m = 0) of the parametric and extractive facts,
  a probe predicts which group the fact is in with 88% accuracy at layer 13 (chance is about 51%).
- **The held-out file alone** (fold 4, 24 facts, 432 prompts): AUC 0.67, within-m AUC 0.74,
  accuracy 0.62. The m-only baseline on the same fold: AUC 0.89.

![Probe AUC and knowledge-probe accuracy by layer](fig_probe_layers.png)

## Limitations

- **One model, one corpus.** We tested only Llama 3.1 8B Instruct and only Baker Institute
  passages on policy topics.
- **Last token only.** The probes read one vector per prompt, at the last prompt token. Other
  token positions may hold more.
- **Mostly encodes the fact.** When we subtract each fact's average hidden state before probing,
  AUC falls from 0.63 to 0.56 (within-m AUC from 0.74 to 0.55). So most of what the probe uses
  is which fact is being asked, not how strongly the passages pull Llama away from that fact.
- **Weak alone.** Overall AUC is 0.63, far below m alone (0.88). The probe helps only on top of m.
- **Small data.** 120 facts and 2,160 prompts. With 4,096 inputs, the probes need strong L2
  penalties and early stopping to avoid overfitting.
- **Labels from one greedy answer.** Each label comes from a single greedy answer. Answers
  that name both values were labelled by hand, which adds some judgment.
- A nonlinear probe (4096 → 64 → 1) did not do better: AUC 0.60, within-m AUC 0.68.

## License

The probes were trained on Llama 3.1 hidden states and answers, so we release them under the
[Llama 3.1 Community License](LICENSE), and the model name begins with "Llama" as that license
asks. Llama 3.1 is licensed under the Llama 3.1 Community License, Copyright © Meta Platforms,
Inc. All Rights Reserved (see `NOTICE`). Use must also follow Meta's
[Acceptable Use Policy](https://llama.meta.com/llama3_1/use-policy).

## Citation

```bibtex
@techreport{braunstein2026flip,
  title       = {How Much Incorrect Retrieved Context Does It Take to Flip an {LLM}'s Answer?},
  author      = {Braunstein, Zane and Sappet, Donovan},
  institution = {Rice University},
  type        = {COMP 345 Final Report},
  year        = {2026},
  month       = dec,
  url         = {https://github.com/donovansappet168/comp345-counterfactual-rag}
}
```
