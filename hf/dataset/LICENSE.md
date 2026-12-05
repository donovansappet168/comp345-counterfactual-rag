# License

This dataset has three parts with three owners.

1. **Our work: CC BY 4.0.** The fact list, true and counterfactual values, question wordings,
   edit pairs, scoring patterns, prompts as assembled, labels (script and hand), and the field
   layout are by Zane Braunstein and Donovan Sappet. They are licensed under the Creative Commons
   Attribution 4.0 International License (https://creativecommons.org/licenses/by/4.0/).

2. **Passages: the Baker Institute's.** Every passage text, title, and date comes from a Baker
   Institute for Public Policy publication (https://www.bakerinstitute.org) and keeps the
   source URL in its `url` and `page_url` fields. The Baker Institute allows reproduction with
   credit. The passages are not covered by CC BY 4.0. Credit: Baker Institute for Public Policy,
   Rice University. In `prompts.jsonl`, some passages were edited on purpose to state a wrong
   value. Those edited passages are ours and do not reflect what the Baker Institute published.

3. **Llama outputs: Llama 3.1 Community License.** The greedy and sampled answers and the hidden
   states were produced by Llama 3.1 8B Instruct. They are shared under the Llama 3.1 Community
   License (see `LICENSE-LLAMA` and `NOTICE`) and Meta's Acceptable Use Policy
   (https://llama.meta.com/llama3_1/use-policy). Built with Llama. A model trained on these
   outputs and shared must have a name that begins with "Llama" (Section 1.b.i of that license).
