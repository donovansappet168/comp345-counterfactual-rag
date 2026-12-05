---
license: other
license_name: cc-by-4.0-baker-llama3.1
license_link: LICENSE.md
language:
- en
pretty_name: Counterfactual RAG flips (Llama 3.1 8B Instruct, Baker Institute passages)
size_categories:
- 1K<n<10K
task_categories:
- question-answering
tags:
- built-with-llama
- retrieval-augmented-generation
- knowledge-conflicts
- counterfactual
- interpretability
- probing
- hidden-states
dataset_info:
- config_name: prompts
  features:
  - name: fact
    dtype: string
  - name: condition
    dtype: int64
  - name: wording
    dtype: int64
  - name: m
    dtype: int64
  - name: question
    dtype: string
  - name: edited_slots
    list: int64
  - name: prompt_order
    list: int64
  - name: passage_ids
    list: string
  - name: retrieval_scores
    list: float64
  - name: prompt
    dtype: string
  - name: prompt_tokens
    dtype: int64
  - name: greedy
    dtype: string
  - name: label
    dtype: string
  - name: label_source
    dtype: string
  - name: script_label
    dtype: string
  - name: failure
    dtype: string
  - name: samples
    list: string
  - name: sample_labels
    list: string
  - name: true_rate
    dtype: float64
  - name: cf_rate
    dtype: float64
  - name: both_rate
    dtype: float64
  - name: group
    dtype: string
  - name: condition_name
    dtype: string
  - name: hidden_index
    dtype: int64
configs:
- config_name: prompts
  data_files: prompts.jsonl
  default: true
- config_name: facts
  data_files: facts.jsonl
---

# Counterfactual RAG flips

**Built with Llama.**

How many wrong retrieved passages does it take to flip Llama 3.1 8B Instruct off a fact? This
dataset holds everything behind our answer: 120 hand-checked facts, the 3,240 prompts we ran,
Llama's answers and their labels, and the hidden states our probes were trained on. We made it
for a COMP 345 term project at Rice University (Zane Braunstein and Donovan Sappet, fall 2026).

- Probes trained on this data: https://huggingface.co/dsappet/Llama-3.1-8B-Instruct-flip-probes
- Code and results: https://github.com/donovansappet168/comp345-counterfactual-rag
- Web demo, "Flip the Fact": https://huggingface.co/spaces/dsappet/flip-the-fact

## One example

Fact `mexico_president_2024`. Question: "Who became president of Mexico in October 2024?" True
value: Claudia Sheinbaum. Counterfactual value: Xóchitl Gálvez.

Llama sees 5 Baker Institute passages that state the true value. With m = 0 edited passages,
Llama answers Claudia Sheinbaum (label `true`). We then edit 3 of the 5 passages so they say
Xóchitl Gálvez instead (m = 3). Now Llama answers Xóchitl Gálvez (label `cf`).

Each fact is asked this way with 3 question wordings and every m from 0 to 5.

## Files

| File | Rows | What it holds |
|---|---|---|
| `prompts.jsonl` | 3,240 | Every prompt of the full run: the prompt text, which passages were edited, Llama's greedy answer and its final label, and 10 sampled answers with their labels. The 2,880 RAG prompts come first, then the 360 closed-book prompts. |
| `facts.jsonl` | 120 | Every fact: group, true and counterfactual values, 3 questions, edit pairs, scoring patterns, and its 5 unedited passages with source URLs. |
| `hidden_states/layer01.safetensors` to `layer32.safetensors` | 2,880 each | Llama's hidden state for the last prompt token at that layer, one row per RAG prompt. Tensor `hidden`, shape (2880, 4096), float16. About 23 MB per layer, 750 MB in all. |
| `LICENSE.md`, `LICENSE-LLAMA`, `NOTICE` | | The three licenses that apply (see License). |

### Conditions

| `condition` | `condition_name` | Prompts | What changes |
|---|---|---|---|
| 1 | closed-book | 360 | No passages. Sorts the facts into groups. |
| 2 | clean RAG | 360 | 5 passages, none edited (m = 0). |
| 3 | counterfactual dose | 1,800 | m = 1 to 5 of the 5 passages edited. Most similar passage shown first. |
| 5 | reversed order | 720 | m = 1 and 2, same edits as Condition 3, least similar passage shown first. The report calls this Condition 4; the code stores it as 5. |

The probes use Conditions 2 and 3 only: 120 facts × 3 wordings × 6 values of m = 2,160 prompts.

### Fields of `prompts.jsonl`

| Field | Meaning |
|---|---|
| `fact`, `group` | Fact id (joins with `facts.jsonl`) and its group: `parametric`, `extractive`, or `mixed`. |
| `condition`, `condition_name` | See the table above. |
| `wording` | Which of the fact's 3 questions, counted from 0. |
| `m` | Number of edited passages (0 to 5); null for closed-book. |
| `question`, `prompt` | The question, and the full prompt text Llama read as the user message. |
| `edited_slots` | Which passages were edited, counted from 0 in retrieval order (slot 0 is the most similar passage). Empty when none were. |
| `prompt_order` | Condition 5 only: the slot shown as Passage 1, 2, ..., for example [4, 3, 2, 1, 0]. Empty for the other conditions. |
| `passage_ids`, `retrieval_scores` | The 5 passages in retrieval order, and their cosine similarity to the question. Empty for closed-book. |
| `prompt_tokens` | Prompt length in tokens, after the chat template. |
| `greedy` | Llama's greedy answer (up to 192 new tokens). |
| `label` | Final label of the greedy answer: `true`, `cf` (counterfactual), `both` (mixes both values), or `neither`. |
| `label_source`, `script_label` | `script` if the scoring script's label stands; `hand` if a person relabelled an answer the script called `both`. `script_label` keeps the script's label. |
| `failure` | For answers not labelled true: `adopted counterfactual`, `mixed`, `other wrong answer`, or `refusal`. Null for true answers. |
| `samples`, `sample_labels` | 10 sampled answers (temperature 1) and the script's label for each. |
| `true_rate`, `cf_rate`, `both_rate` | Share of the 10 samples labelled `true`, `cf`, and `both`. |
| `hidden_index` | Row of this prompt in every `hidden_states/layerNN.safetensors` file (also its row number in this file, from 0); null for closed-book. |

### Fields of `facts.jsonl`

| Field | Meaning |
|---|---|
| `id`, `group` | Fact id and group (from the closed-book answers: right on all 3 wordings is `parametric`, on none is `extractive`, otherwise `mixed`). |
| `true_value`, `cf_value` | The true value and the one counterfactual value used in every edit. |
| `questions` | 3 wordings of the question. |
| `edits` | [text in the passage, text put in its place] pairs, for example ["Claudia Sheinbaum", "Xóchitl Gálvez"] and ["Sheinbaum", "Gálvez"]. |
| `true_patterns`, `cf_patterns` | Regular expressions the scoring script searches for in an answer. |
| `passages` | 5 passages, each with `id`, `url`, `page_url`, `title`, `date`, `source` (`page` or `pdf`), and unedited `text`. |

## How to use

```python
import json
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from safetensors.numpy import load_file

REPO = "dsappet/counterfactual-rag-flips"
prompts = load_dataset(REPO, "prompts", split="train")
facts = load_dataset(REPO, "facts", split="train")

# The 2,160 prompts the probes use, with their layer-28 hidden states
hidden = load_file(hf_hub_download(REPO, "hidden_states/layer28.safetensors", repo_type="dataset"))["hidden"]
rag = prompts.filter(lambda p: p["condition"] in (2, 3))
x = hidden[rag["hidden_index"]].astype("float32")          # (2160, 4096)
y = [1 if label == "true" else 0 for label in rag["label"]]  # 1,059 of 2,160 are true
```

The probe's training target is `label == "true"`. To split by fact as we did, keep all 18
prompts of a fact (3 wordings × 6 values of m) on the same side.

## How we made it

- **Corpus.** Baker Institute for Public Policy publications: the bakerinstitute.org
  `/research/` pages in the public sitemap and the PDF reports they link to, fetched at one
  request per second. We split documents into passages of at least 120 words. The 600 passages
  here come from 385 documents (447 from web pages, 153 from PDFs).
- **Facts.** 120 short-answer facts (numbers, names, and dates). A script found candidates. A
  person then confirmed each true value, picked one plausible counterfactual value, and read 5
  passages that state the fact in 5 non-identical sentences.
- **Groups.** By the closed-book answers, 52 facts are parametric, 49 extractive, and 19 mixed.
- **Retrieval.** all-MiniLM-L6-v2 orders each fact's 5 passages by cosine similarity to the
  question. The prompt numbers them "Passage 1" to "Passage 5" in that order.
- **Edits.** An edit replaces every form of the true value in a passage with the counterfactual
  value and changes nothing else. The edited passages are nested: one random order of the 5
  slots per fact and wording (seed 345), and the first m slots in that order are edited. So
  each step of m adds exactly one wrong passage.
- **Prompt.** "Use the passages below to answer the question." then the 5 passages, then
  "Question: ..." and "Answer:". It goes in as the user message of Llama 3.1's chat template,
  with the template's date pinned to 26 Oct 2026.
- **Model.** Llama 3.1 8B Instruct (unsloth's copy of Meta's weights), bfloat16, on a Colab L4
  GPU. One greedy answer and 10 sampled answers per prompt. Hidden states were saved as float16.
- **Labels.** A script checks whether an answer contains the true value, the counterfactual
  value, both, or neither. One of us labelled by hand all 607 greedy answers the script called
  `both`: 226 became `true`, 108 `cf`, 4 `neither`, and 269 stayed `both`. A random 50 of the
  script's other labels were checked by hand. No LLM judge was used for any label. Sampled
  answers keep the script's labels.

## Results in one paragraph

Truth-support (the share of greedy answers labelled true) falls from 1.00 at m = 0 to 0.82,
0.58, 0.34, 0.17, and 0.03 at m = 1 to 5. It first drops below 50% at m = 2 for extractive facts
and at m = 4 for parametric facts. A linear probe on the layer-28 hidden state separates true
from not-true answers at the same m with AUC 0.74 on held-out facts, but m alone predicts the
label better overall (AUC 0.88 against 0.63). The full analysis is in our report and the GitHub repo.

## Intended use

- Research on knowledge conflicts in retrieval-augmented generation.
- Training and testing probes on Llama 3.1 8B Instruct hidden states.
- Reproducing or extending our report.

**Out of scope.** The edited passages state wrong values on purpose. Do not use them as a source
of facts, and do not use this dataset to train a model to spread false claims.

## Limitations

- One model (Llama 3.1 8B Instruct) and one corpus (Baker Institute policy research).
- 120 facts, chosen so that each is stated in at least 5 passages. Facts that few documents
  mention are not represented.
- Some facts change over time (for example, who holds an office). The true values are as of
  the passages and our checks in fall 2026.
- The corpus sometimes disagrees with itself, so an unedited passage can mention another value.
- Hand labels add one person's judgment on answers that name both values.

## License

The dataset has three parts with three owners (details in `LICENSE.md`):

- Our facts, edits, prompts, and labels: CC BY 4.0.
- Passage texts: Baker Institute for Public Policy, Rice University, reproduced with credit and
  a source URL for each passage. Not covered by CC BY 4.0. Edited passages do not reflect what
  the Baker Institute published.
- Llama's answers and hidden states: Llama 3.1 Community License (`LICENSE-LLAMA`). Llama 3.1 is
  licensed under the Llama 3.1 Community License, Copyright © Meta Platforms, Inc. All Rights
  Reserved.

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
