# Counterfactual RAG: How Much Wrong Context Flips an LLM's Answer?

COMP 345 (Fall 2026) term project by Donovan Sappet (ds168) and Zane Braunstein (zb18).

We measure how much counterfactual (wrong) retrieved context it takes to flip Llama 3.1 8B Instruct off a fact, and we test whether linear probes on its hidden states can predict the flip. We edit $m$ of 5 retrieved passages ($m = 0$ to 5) to state a wrong value and record Llama's answers. For instance, the passages say NAFTA took effect in 1996 instead of 1994. This repository holds the full pipeline: collecting the corpus, building the facts, running Llama, scoring its answers, and training the probes. We built the pipeline to follow our approved project proposal, and every change we made to the proposal's design is listed under "Design decisions" below.

| Deliverable | Where |
|---|---|
| Final report | `docs/final_report.pdf` (also `docs/final_report.docx`) |
| Slides | `docs/final_slides.pptx` |
| Probe weights and model card (extra credit) | https://huggingface.co/dsappet/Llama-3.1-8B-Instruct-flip-probes (Built with Llama), built from `hf/` |
| Web app "Flip the Fact" (extra credit) | https://huggingface.co/spaces/dsappet/flip-the-fact, built from `webapp/` |

The training data behind the probes (facts, prompts, answers, labels, and hidden states) is the dataset https://huggingface.co/datasets/dsappet/counterfactual-rag-flips, built from `hf/dataset/`.

## Quick start for graders

Every command runs from the repo root. Install the packages first (see "Setup" for the virtual environment):

```bash
python -m pip install -r requirements.txt
```

**1. Print the core results** (no GPU, no model download, under a minute):

```bash
python results.py
```

The script reads the full run in `results/colab-l4-full/` and prints every number in the final report, section by section (each heading names the report sections it covers): the corpus, fact, and label counts, the closed-book answers and fact groups, the dose curves and flip points, the sigmoid fits, the effect of each passage, the reversed-order comparison (similarity vs. position), the probe results, loss values, and probe checks, and the failure types. Every label is the scoring script's, or our hand label for a "both" answer; no LLM judge is used. The corpus counts need `data/raw/` (see "Getting the data") and are skipped without the folder.

**2. Train the probe for a couple of epochs** (no GPU and no Llama download; about 15 seconds on a laptop CPU):

```bash
python train_probe.py --epochs 2    # a quick 2-epoch run
python train_probe.py               # 28 epochs, L2 penalty 1.0: the settings our tuning chose for layer 28
```

Llama 3.1 8B Instruct and the MiniLM retriever are used as they are, so the only model this project trains is the probe: a logistic regression (4096 inputs, 1 output, binary cross-entropy loss, Adam) that reads Llama's hidden state at layer 28 for the last prompt token and predicts whether Llama's answer stays true. The training data is `results/colab-l4-full/probe_data/layer28.npz` (in git, 14 MB), which holds the layer-28 hidden state of all 2,160 RAG prompts, with each answer's label, $m$, fact, and fold. The split is by fact. The probe trains on 96 facts and is tested on the other 24, which it never sees. One epoch is one full-batch Adam step over all 1,728 training prompts. The script prints the training loss and test AUC after each epoch, then the test accuracy, AUC, and within-$m$ AUC next to an $m$-only baseline. It saves the probe to `results/colab-l4-full/probe_data/probe_layer28.npz` (a trained copy is already in git). With the defaults, the test fold gives AUC 0.67 and within-$m$ AUC 0.74, against AUC 0.89 for $m$ alone. These are one fold's numbers; the report's numbers come from `python -m crag.probes colab-l4-full`, which tests all 5 folds and needs the 1 GB hidden-state folder, which is not in git. Note that a run with other settings overwrites the saved probe, and running the default command again restores the default probe.

**3. Run inference** (Llama answers one fact at $m = 0$ and $m = 3$, or in any condition):

```bash
python demo.py --saved       # no model: the GPU run's saved answers and probe scores (about 30 seconds)
python demo.py               # live: loads Llama (about 16 GB of memory; 1 to 2 minutes per answer on a CPU, seconds on a GPU)
python demo.py --condition 1             # Condition 1, closed-book: the question only (about 20 seconds per answer on a CPU)
python demo.py --condition 2             # Condition 2, clean passages (m = 0)
python demo.py --condition 3 --m 1 2     # Condition 3, edited passages at the given m (1 to 5; default 3)
python demo.py --condition 4             # Condition 4, reversed order at m = 1 and 2 (stored as condition 5)
python demo.py --condition 4 --saved     # --saved works with every condition
```

For each prompt, the demo prints the edited passages, checks that the prompt it built matches the prompt saved in the full run, and prints Llama's greedy answer, the scoring script's label, and the probe's p (its predicted probability that the answer is labeled true), then the answer, label, and p saved from the GPU run for comparison. The probe was trained on Conditions 2 and 3, so it prints "n/a" for Conditions 1 and 4. In Condition 4, each edited passage also shows its retriever rank, since the reversed order moves the most similar passage to Passage 5. The live run downloads Llama from Hugging Face on first use (about 16 GB, from `unsloth/Llama-3.1-8B-Instruct`, which has Meta's weights and needs no access request or token) and the retriever (about 90 MB). A CPU answer can be worded a little differently from the GPU run's, because bfloat16 rounds differently on the two.

The default fact asks who became Mexico's president in October 2024 (true: Claudia Sheinbaum; edited: Xóchitl Gálvez). This fact is one of the probe's 24 test facts, and the probe gets both of its prompts right: p = 0.79 at $m = 0$, where Llama answers Sheinbaum, and p = 0.45 at $m = 3$, where Llama answers Gálvez. On many other facts the probe is wrong. For instance, `python demo.py --fact nafta_start` shows a test fact where p stays near 0.3 at every $m$. `python demo.py --help` lists the other options (fact, wording, condition, values of $m$, `--show-prompt`).

To run a whole condition on one fact (all 3 wordings, and every $m$ of that condition), as the experiment did, use the pipeline itself. `--samples 0` skips the 10 sampled answers, which take most of the time on a CPU:

```bash
PYTHONPATH=src python -m crag.run_baseline --facts mexico_president_2024 --conditions 1 --samples 0
```

`--conditions` takes 1, 2, 3, or 5 (Condition 4 is stored and selected as 5), and the fact ids are in `data/facts.json`. The rows go to `results/baseline.jsonl` and the hidden states to `results/hidden/`; a prompt already in that file is skipped, so delete the file to run a prompt again. On a laptop CPU, loading Llama takes about a minute, a closed-book answer 15 to 80 seconds (longer answers take longer), and a RAG answer with its hidden states about 80 seconds. One fact therefore takes about 3 minutes for Condition 1 (3 prompts), 5 minutes for Condition 2 (3 prompts), 20 minutes for Condition 3 (15 prompts), and 9 minutes for Condition 4 (6 prompts).

**4. Optional: rerun the probe checks and the loss curves of Section 7.6** (from the committed data; about 22 minutes and 1 minute on a laptop CPU):

```bash
PYTHONPATH=src python -m crag.probe_checks
PYTHONPATH=src python -m crag.probe_loss
```

## Where to start reading

The saved outputs show the whole project without any setup or GPU:

1. `docs/final_report.pdf` is the final report, and `docs/final_slides.pptx` holds the slides we presented.
2. `examples/nafta_start.md` follows one fact (the year NAFTA went into effect) through every step: the question, the 5 passages, the edits, and Llama's answers at each $m$.
3. `results/colab-l4-full/analysis/summary.md` holds the full tables for the final run, and `probes.md` and `probe_checks.md` next to it hold the probe results.
4. `notebooks/demo.ipynb` is the notebook from our midterm demo session (October 28). It covers the corpus, retrieval, the facts, one fact end to end, and NAFTA at $m = 0$ to 5, with saved outputs, so it opens without a GPU.
5. `src/crag/` holds the pipeline code, with one short module for each step (see "How the code fits together").

## Design

The corpus is the Baker Institute's `/research/` pages plus the PDF reports those pages link to. We split these documents into passages of at least 120 words. The retriever (all-MiniLM-L6-v2) orders each fact's 5 passages by similarity to the question, and the generator (Llama 3.1 8B Instruct) answers from them. We use both models as they are and do not train either one.

Each fact is a short answer (a year, name, or number) stated in 5 passages that are not copies of each other, with one counterfactual value. For instance, NAFTA took effect in 1994, and the edited passages say 1996. We test Llama under four conditions, which differ only in the passages placed in the prompt:

* Condition 1 (closed-book) asks the question with no passages and sorts the facts into parametric (Llama knows the fact), extractive (Llama does not), and mixed (Llama knows the fact for only some wordings).
* Condition 2 (clean RAG, $m = 0$) provides the 5 unedited passages.
* Condition 3 (dose, $m = 1$ to 5) edits $m$ of the 5 passages.
* Condition 4 (reversed order, $m = 1$ and 2) makes the same edits as Condition 3 but shows the passages least similar first. In Condition 3, Passage 1 is always the passage most similar to the question, so a passage's position and its similarity cannot be told apart, and reversing the order separates the two. The proposal's corpus-level edits were not run.

For each prompt we save one greedy answer (which sets the label), 10 sampled answers (which give the true-answer rate), and the last prompt token's hidden state at all 32 layers (which the probes use). A regex script labels each answer as true, cf (counterfactual), "both", or "neither", and no LLM judge is used. We read every greedy answer labeled "both" and labeled each one by hand (true, cf, mixed, or other); a mixed answer counts as not true. "Neither" answers and the sampled answers keep the script's label.

## Setup

```bash
python -m venv .venv --system-site-packages
.venv/Scripts/python -m pip install -r requirements.txt
```

`--system-site-packages` lets the environment reuse a PyTorch that is already installed, which saves a large download. On macOS and Linux, use `.venv/bin/python` wherever this README says `.venv/Scripts/python`.

Pipeline modules run from the repo root with `PYTHONPATH=src` set, for instance `PYTHONPATH=src .venv/Scripts/python -m crag.passages`. The scripts at the root (`results.py`, `train_probe.py`, `demo.py`) and in `hf/` find the package on their own; `webapp/export_data.py` needs `PYTHONPATH=src` like the modules. The models download from Hugging Face on first use, and neither needs an access request (see `GENERATOR` in `config.py`).

### Getting the data

`data/raw/` (the corpus and the passage index, about 200 MB) is too large for git. There are two ways to get the folder:

1. Ask Donovan for `crag_corpus.zip` (about 110 MB, shared on Google Drive) and unzip it into `data/raw/`. The zip holds `baker_pages.jsonl`, `baker_pdfs.jsonl`, `passages.jsonl`, and `passage_embeddings.npy`. It leaves out only the PDF files themselves (1.1 GB), which are needed only to rerun `pdfs.py`.
2. Rebuild the folder with the first three pipeline commands below. Scraping and the PDF step fetch one page per second, so a rebuild takes several hours.

`data/facts.json` (the facts and their passage text) is in git, so the experiment itself runs without the zip. The zip is needed only to search the corpus or add facts.

## How the code fits together

```
 Baker website                                   data/facts.json (hand-checked)
      |                                                   |
  scrape.py --> baker_pages.jsonl                         |  fact, its 5+ passages,
  pdfs.py   --> baker_pdfs.jsonl (linked PDF reports)     |  true / counterfactual value
      |                                                   |
  passages.py --> passages.jsonl + embeddings             |
      |   (grep() and search() help us find facts) -------+
      |                                                   |
      |                       run_baseline.py / worked_example.py
      |                            for each fact, wording, m:
      |                              rank()          passages.py   order the 5 passages
      |                              build_context() edit.py       edit m of them
      |                              rag_prompt()    prompt.py     fill the template
      |                              llm.answer()    generate.py   greedy + samples + hidden states
      |                              label()         score.py      true / cf / both / neither
      |                                                   |
      |                                   results/<run>/baseline.jsonl, hidden/*.npy
      |                                                   |
      |    analyze.py, figures.py, probes.py, probe_checks.py, probe_loss.py --> results/<run>/analysis/
```

| File | What it does | Change it when |
|---|---|---|
| `results.py` | Prints every number in the final report from the full run (see "Quick start") | A new run or a new number in the report |
| `train_probe.py` | Trains one layer-28 probe from `results/colab-l4-full/probe_data/layer28.npz` on 4 folds of facts, tests it on the fifth, and saves it for `demo.py`; `--export` rebuilds the data file from the hidden-state folder | Probe demo settings (`PROBE_LAYER`, `PROBE_EPOCHS`, `PROBE_DECAY` in `config.py`) |
| `demo.py` | Runs Llama live on one fact in any condition (`--condition 1` to 4) or at a few values of $m$, labels each answer, runs the trained probe on Llama's hidden state (Conditions 2 and 3), and shows the GPU run's saved answer next to it | You want a different default fact (`DEMO_FACT` in `config.py`) |
| `src/crag/config.py` | Every setting: paths, model names, k, number of samples, seed | You want a different model, k, passage length, ... |
| `src/crag/schema.py` | Typed record shapes: `Document`, `Passage`, `Fact`, `Answer`, `Row`, `SavedProbe` | A record gains a new field |
| `src/crag/scrape.py` | Downloads `/research/` pages from the sitemap and records their PDF links | The site layout changes |
| `src/crag/pdfs.py` | Downloads linked PDFs, strips headers, page numbers, and references, and saves the text | PDF text comes out messy |
| `src/crag/passages.py` | Splits pages into passages, builds the MiniLM embeddings, and provides `search`, `rank`, and `grep` | Changing how passages are cut or ordered |
| `src/crag/mine_facts.py` | Ranks candidate facts (subject and value pairs) by how many non-identical passages state them | Tuning what counts as a candidate |
| `src/crag/find_fact.py` | Lists passages matching a regex, grouped by document, with copies marked, to help pick a fact's passages | |
| `src/crag/facts.py` | Loads `data/facts.json`; `fill` copies in passage text and checks the edits | Adding fields to a fact |
| `src/crag/screen_drafts.py` | Runs the closed-book screen (Condition 1, greedy only) on a drafts file, so a draft's group is known before the draft goes into `facts.json` | Screening new fact drafts |
| `src/crag/edit.py` | Swaps the true value for the counterfactual and picks the edited slots | Changing the edit rule or slot choice |
| `src/crag/prompt.py` | The fixed prompt template | Only if we change the proposal |
| `src/crag/generate.py` | Llama wrapper: `greedy`, `sample`, `hidden_states`, `answer` | Decoding settings, saving more layers or tokens |
| `src/crag/score.py` | Labels an answer true, cf, "both", or "neither", and gives its failure type | Scoring rules |
| `src/crag/run_baseline.py` | Conditions 1 to 4 (Condition 4 is stored and selected as 5). `rag(llm, fact, wording, m, ...)` works for any $m$ (`reverse=True` for Condition 4), and `--conditions` picks which conditions to run | Adding a condition |
| `src/crag/fill_hidden.py` | Rebuilds hidden states that were lost, from the prompts saved in a run | A run's `hidden/` folder is incomplete |
| `src/crag/worked_example.py` | Writes `examples/<fact>.md` for one fact | Changing the worked example |
| `src/crag/analyze.py` | Tables for one run: groups, dose curves, flip points, sigmoid fits, passage effects, the hand labels, and the AUC helpers | Adding a metric |
| `src/crag/figures.py` | Report figures for one run, using the functions in `analyze.py` | Changing a chart |
| `src/crag/probes.py` | The 32 layer probes on the saved hidden states, split by fact and tuned inside each training set, with the $m$-only baseline and the $m = 0$ knowledge probe (called the control probe in the proposal) | Probe settings (in `config.py`) |
| `src/crag/probe_checks.py` | Checks on the layer-28 probe from the committed data: $m$ + probe, the probe minus each fact's mean hidden state, an MLP probe, a soft target, and probes that detect conflicting passages. Writes `probe_checks.csv` and `.md`, which `results.py` prints | `MLP_HIDDEN`, `MLP_LR` (in `config.py`) |
| `src/crag/probe_loss.py` | Figure 5: the layer-28 probe's training and test-fold loss at each Adam step, for one test fold, at the tuned L2 penalty and at the weakest one (0.01). Uses the committed data and writes `fig_probe_loss.png` and `probe_loss.csv`, which `results.py` prints | `LOSS_FOLD` (in `config.py`) |
| `tools/label_app.py` | The local app we used to hand-label the 607 greedy "both" answers | Labeling another run |
| `notebooks/demo.ipynb` | Midterm demo with saved outputs (see "Where to start reading") | |
| `notebooks/colab_run.ipynb` | Runs the full experiment (Conditions 1 to 4 for all 120 facts) on a Colab GPU in 5 sessions and saves the run folder to Google Drive | Starting a new GPU run |
| `webapp/` | The "Flip the Fact" web app (extra credit). `export_data.py` writes `data.json` from the full run, and `space/` holds the files of the Hugging Face Space | Changing the app |
| `hf/` | The Hugging Face upload (extra credit). `export_probes.py` writes the probe weights and `config.json` into `hf/model/`, which holds the model card; `export_dataset.py` writes the dataset files into `hf/dataset/` (the large files are not in git) | Changing the uploaded weights or cards |

## Data files

| File | What it holds |
|---|---|
| `data/facts.json` | The 120 hand-checked facts of the full run: true and counterfactual values, 3 question wordings, and the text and source URL of each passage. Every run reads this file |
| `data/fact_selection.md`, `data/fact_selection.json` | The final 120 facts by planned group (50 parametric, 50 extractive, 20 mixed), with their values and the facts left out |
| `data/fact_candidates.csv` | The ranked candidate facts from `mine_facts.py`, which we used as a starting point |
| `data/fact_search/` | The record of how the facts were found and checked. No code reads these files |
| `data/fact_search/fact_drafts.json`, `fact_review.md` | The 98 facts that Claude drafted from the candidates, each marked `approved` (54) or `dropped` (44, with the reason), and the review sheet with each approved fact's 5 passages. We read every approved fact's passages before adding the fact to `facts.json` |
| `data/fact_search/fact_drafts_round2.json` to `_round5.json`, `fact_review_round2.md` to `_round5.md` | Later search rounds for more facts, mostly extractive (November 2026), with each draft's passages before and after the edit, its closed-book screen answers, and near misses |
| `data/fact_search/fact_audit.md` | A check of the first 62 facts for problems such as edits that break a date range, with the fix for each |
| `data/fact_search/fact_review_selected_drafts.md`, `fact_review_checklist.md` | The 61 drafts chosen for the full run in one sheet, and a second reviewer's list of what to inspect or fix before approving them |

## Pipeline commands

| Step | Command | Output |
|---|---|---|
| Scrape (about 1 hour) | `python -m crag.scrape` | `data/raw/baker_pages.jsonl` |
| PDF reports | `python -m crag.pdfs` | `data/raw/pdfs/`, `data/raw/baker_pdfs.jsonl` |
| Passages and index | `python -m crag.passages` | `data/raw/passages.jsonl`, `passage_embeddings.npy` |
| Rank fact candidates (about 2 min) | `python -m crag.mine_facts` (`--min-passages 3` for a longer list) | `data/fact_candidates.csv` |
| Find a fact's passages | `python -m crag.find_fact "<regex>"` | Printed list of passage ids |
| Add facts | Write them into `data/facts.json`, then run `python -m crag.facts fill` | `data/facts.json` |
| Worked example | `python -m crag.worked_example <fact id> --run` | `examples/<fact id>.md` |
| Conditions 1 and 2 | `python -m crag.run_baseline` | `results/baseline.jsonl`, `results/hidden/` |
| Condition 1 only (fast) | `python -m crag.run_baseline --conditions 1` | `results/baseline.jsonl` |
| Condition 3 ($m = 1$ to 5) | `python -m crag.run_baseline --conditions 3` | `results/baseline.jsonl`, `results/hidden/` |
| Condition 4 (reversed order, $m = 1$ and 2; stored as 5) | `python -m crag.run_baseline --conditions 5` | `results/baseline.jsonl`, `results/hidden/` |
| One condition on one fact, greedy answers only (minutes on a CPU; see "Quick start") | `python -m crag.run_baseline --facts <id> --conditions <1, 2, 3, or 5> --samples 0` | `results/baseline.jsonl`, `results/hidden/` |
| Analyze a run | `python -m crag.analyze <run folder>`, then `python -m crag.figures <run folder>` | `results/<run>/analysis/` |
| Probes (about 2 hours on a laptop CPU; needs the run's `hidden/` folder) | `python -m crag.probes <run folder>` (`--plot-only` redraws the figure in seconds) | `results/<run>/analysis/probes.md`, `probe_layers.csv`, `fig_probe_layers.png` |
| Probe checks (about 22 min on a laptop CPU; committed data only) | `python -m crag.probe_checks` | `results/colab-l4-full/analysis/probe_checks.csv`, `probe_checks.md` |
| Probe loss curves, Figure 5 (about 1 min on a laptop CPU; committed data only) | `python -m crag.probe_loss` | `results/colab-l4-full/analysis/fig_probe_loss.png`, `probe_loss.csv` |

A local run writes to `results/baseline.jsonl` and `results/hidden/`. To keep a run, move both into a folder of its own, such as `results/colab-l4-full/`, which is the folder the analysis commands take. The Colab notebook saves its run folder this way.

## Run folders

Each folder in `results/` holds one run. Every number in the final report comes from `results/colab-l4-full/`.

| Folder | What it holds | Use it for |
|---|---|---|
| `colab-l4-full/` | The full experiment: Conditions 1 to 4 for all 120 facts on a Colab L4 GPU (3,240 prompts). `baseline.jsonl` holds every prompt, answer, and label; `labeling/` holds the hand labels; `probe_data/` holds the layer-28 training data and probe; `analysis/` holds the tables, figures, and probe results; `run_info_session*.json` record the commit and GPU of each of the 5 sessions | Every final-report number |
| `colab-l4-run1/` | Conditions 1 to 3 for the 20-fact midterm sample on a Colab L4 GPU (420 prompts) | Every midterm number |
| `screen_c1_cpu_2026-10-28/` | Closed-book greedy answers for the first 59 facts, run on the laptop CPU | How the midterm sample of facts was picked |
| `screen_c1_cpu_round2/` to `screen_c1_cpu_round5/`, `screen_c1_cpu_fixes_2026-11-28/` | Closed-book greedy answers for each round of fact drafts, and for facts rescreened after a fix, run on the laptop CPU (`screen_drafts.py`) | Which group each new fact was expected to join. The GPU run's Condition 1 sets the final groups |
| `archive_2026-10-25_default-date/` | The first baseline and worked example on 8 facts, run with the default chat date and with slots drawn separately for each $m$ | Evidence for the chat-date and nested-slot decisions. The report does not use its numbers |
| `archive_2026-10-26_partial-64-tokens/` | A rerun with the fixed chat date, nested slots, and a 64-token cap, stopped after 17 of 48 rows | Reference only. The report does not use its numbers |

Hidden-state arrays (the `hidden/` folders) are not in git, because they are large (about 1 GB for the full run) and can be regenerated with `crag.fill_hidden`.

## Design decisions (changes from or additions to the proposal)

We made each of these decisions after reading the code or the results, and each applies to every condition.

| Decision | Why | Where in the code |
|---|---|---|
| Answers may be up to 192 new tokens (the proposal's setup used 32) | With edited passages, Llama often names both values ("... 1994. However, Passage 3 states 1996"), and a short cap cut off the second value and hid mixed answers. In a test of 50 answers with a 512-token cap, a 64-token cap gave 3 wrong labels. From 128 tokens on, every label matched the uncut answer, and by 192 tokens, 96% of answers had ended on their own. One sample ran to 512 tokens of nonsense, so a cap is still needed | `MAX_NEW_TOKENS`, `config.py` |
| The chat template's hidden system message says `Today Date: 26 Oct 2026` (the default was 26 Jul 2024) | With the default date, Llama called 2026 events "hypothetical" while reading 2025 and 2026 passages | `CHAT_DATE`, `config.py` |
| Edited slots are nested: one random slot order per fact and wording, and each $m$ edits the first $m$ slots of that order | Each step of $m$ adds exactly one wrong passage, so the change at each step measures one passage's effect. Position still varies across facts and wordings | `edited_slots`, `edit.py` |
| Each prompt gets three sampled-answer rates: true, counterfactual, and both | Many answers name both values. The true-answer rate keeps the proposal's definition, and the other two rates show where the remaining answers go | `make_row`, `run_baseline.py` |
| A fact's 5 passages must state the fact in 5 non-identical sentences and may come from the same document (was 5 different documents) | This matches the proposal's "at least 5 separate passages". Fewer Baker documents cover recent events, which the extractive group needs, so the old rule left too few extractive facts. A web page often copies sentences from its own PDF, so a copy still counts once: two sentences are copies if 90% of the shorter one's words appear in the other, in order. This rule found the PDF copy for 150 of 178 sampled page sentences, and the rest were page-only text | `near_copy`, `passages.py`; `COPY_SIMILARITY`, `config.py` |
| A fact's passages may be up to 250 words (was 200), as long as the sentence stating the fact starts within the first 200 words | The corpus has few events from 2024 to 2026 stated in 5 non-identical passages of 200 words or less, so the old limit left too few extractive facts. The limit exists because the retriever (MiniLM) reads only about the first 200 words of a passage when it ranks the 5 passages; Llama reads every word either way. Keeping the fact sentence inside those 200 words means the ranking still sees the fact | `MAX_FACT_PASSAGE_WORDS` and `RETRIEVER_WORDS`, `config.py`; the warnings in `facts.fill` |
| Facts fall into three groups, not two: parametric (correct closed-book on all 3 wordings), extractive (correct on none), and mixed (correct on 1 or 2). The selection is 50 parametric, 50 extractive, and 20 mixed, so 120 facts (was about 100 in two groups of 50) | In the closed-book screen, some facts were answered correctly on one wording and wrongly on another. Counting them as extractive would mix facts Llama partly knows with facts it cannot know, so they are kept and reported as their own group. The final groups come from the GPU Condition 1 run (52, 49, and 19) | `data/fact_selection.md` |
| At most 8 of the facts ask who holds a named Baker Institute fellowship or chair | The corpus has many of these name facts, and Llama knows none of them, so without a cap the extractive group would be mostly names of Baker staff. Each one kept has a single holder across the whole corpus | `data/fact_selection.md` |
| Add a reversed-order control: Condition 3's edits at $m = 1$ and 2 with the passages least similar first. The report calls it Condition 4, but rows and files store it as `condition = 5` | In the midterm run, an edit to Passage 1 lowered the true-answer rate 4 times as much as an edit to Passage 5, but Passage 1 is also always the most similar passage, so position and similarity were confounded. Reversing the order puts the most similar passage last. Limiting the control to $m = 1$ and 2 keeps the cost to 720 prompts. The proposal's Condition 4 (corpus-level edits) was not run, so the control takes its number; the stored value stays 5 because `baseline.jsonl`, the hand-label files, and the hidden-state file names all key on it | `REVERSED_DOSES`, `config.py`; `rag(reverse=True)`, `run_baseline.py`; `analyze.reversed_pairs` |
| Only the greedy "both" answers are labeled by hand (the proposal said "both" and "neither"); "neither" answers and all sampled answers keep the script's label | The 607 greedy "both" answers are the ones whose label is unclear; Condition 3 has only 9 greedy "neither" answers. Hand-labeling 32,400 sampled answers was not practical, so the true-answer rate counts a sampled "both" as not true | `apply_hand_labels`, `analyze.py`; `results/colab-l4-full/labeling/` |
| The 607 greedy "both" answers were pre-labeled by Claude (one file of 100 answers at a time, following `results/colab-l4-full/labeling/INSTRUCTIONS.md`), then checked and corrected by hand by Donovan, one by one | The proposal labels "both" answers by hand and uses no LLM judge. Claude's label was only a suggestion, and a person read every answer. The files keep both columns (`ai_label`, `hand_label`); every row now has a hand label, and the analysis uses only the hand labels | `apply_hand_labels`, `analyze.py`; `tools/label_app.py` |
| The probes' L2 penalty and number of Adam steps are chosen inside each training set: one fold of training facts is the validation fold, and the penalty (0.01, 0.1, 1, or 10) and step count (up to 500) with the highest validation AUC are used to train on the whole training set. The $m$-only baseline keeps 0.01 and 500 steps | With a fixed 0.01 penalty and 500 steps, the held-out loss was lowest after a few steps and the probes overfit (best within-$m$ AUC 0.68; tuned, 0.74). The baseline has 2 weights and a much lower risk of overfitting. Choosing the settings on training facts only keeps the test facts unseen. AUC rather than loss picks the settings, because loss keeps improving as a stronger penalty pulls every prediction toward the base rate | `PROBE_WEIGHT_DECAYS`, `config.py`; `choose_settings`, `probes.py` |

## Type checking

Every function has type hints and a docstring, so a reader can see what each function takes and returns without reading its body. mypy checks the hints against how each function is called, which catches mistakes such as passing a passage where a fact is expected. To check the whole package, run

```bash
.venv/Scripts/python -m mypy
```

## Compute

Llama runs on a CUDA GPU if one is available and on the CPU otherwise. Each prompt produces one greedy answer, 10 sampled answers, and the hidden states. On a Google Colab L4 GPU, a closed-book prompt takes about 10 seconds, a clean RAG prompt about 15 seconds, and an edited RAG prompt about 19 seconds. The full experiment (120 facts: 360 closed-book, 360 clean RAG, 1,800 edited RAG, and 720 reversed-order prompts, 3,240 in all) therefore ran in 5 Colab sessions (`notebooks/colab_run.ipynb`). On a laptop CPU, one RAG prompt with all 10 samples takes about 13 minutes, so the CPU is practical only for testing one or two facts. For the same reason, `demo.py` asks for a greedy answer only, which takes 1 to 2 minutes on a CPU.
