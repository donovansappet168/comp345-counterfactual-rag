---
title: Flip the Fact
emoji: 🔀
colorFrom: blue
colorTo: yellow
sdk: static
app_file: index.html
pinned: false
short_description: How many wrong passages flip Llama 3.1 8B off a fact?
models:
  - dsappet/Llama-3.1-8B-Instruct-flip-probes
datasets:
  - dsappet/counterfactual-rag-flips
---

# Flip the Fact

An interactive replay of our COMP 345 term project at Rice University (Donovan Sappet and Zane Braunstein).

We asked Llama 3.1 8B Instruct 120 short questions, each with the 5 passages a retriever ranked highest, and planted one wrong value in m of the passages (m = 0 to 5). The page shows Llama's saved answers from that run, so no model runs here:

- **Explorer.** Pick a fact, a wording, and m. See the passages (edited ones in orange), Llama's greedy answer and its label, its 10 sampled answers, and what probes on Llama's layer-28 hidden state show.
- **Experiments to try.** Six guided setups: watching one fact flip, what the hidden state notices, the Passage 1 effect, similarity vs position, known vs unknown facts, and answers that name both values.
- **Beat the model.** Guess whether Llama keeps the true value, against a rule that only counts the edits and a model that also reads the hidden state.

Passages come from publications of the Baker Institute for Public Policy at Rice University (bakerinstitute.org), reproduced with credit. The planted values are false and were added by us for the experiment.

- Code and report: https://github.com/donovansappet168/comp345-counterfactual-rag
- Probe weights and model card: https://huggingface.co/dsappet/Llama-3.1-8B-Instruct-flip-probes
- Dataset: https://huggingface.co/datasets/dsappet/counterfactual-rag-flips

**Built with Llama.** Llama 3.1 is licensed under the Llama 3.1 Community License, Copyright © Meta Platforms, Inc. All Rights Reserved.
