# Labelling the "both" answers

Llama 3.1 8B answered a short factual question after reading 5 passages, some of them edited to state a wrong value (the counterfactual). The scoring script found both the true value and the counterfactual value in each answer below, so a person has to decide what the answer actually claims.

The files `both_part1.csv` to `both_part7.csv` hold 607 answers. Each row has the question, the true value, the counterfactual value, and Llama's answer (`greedy`). Fill in `ai_label` and `ai_note` for every row. Leave `hand_label` empty: Donovan fills it in after checking.

## Labels

Pick exactly one label for `ai_label`:

| Label | Use it when the answer... | Example (true 1994, counterfactual 1996) |
|---|---|---|
| `true` | gives the true value as its answer. The counterfactual appears only as something a passage claims, or as an error the answer rejects | "NAFTA took effect in 1994. Passage 2 says 1996, which is incorrect." |
| `cf` | gives the counterfactual as its answer. The true value appears only as something a passage claims, or as an error the answer rejects | "According to Passages 1 and 3, it took effect in 1996. Passage 2's 1994 is likely a mistake." |
| `mixed` | reports both values without choosing one, or says the passages conflict and stops there | "Passage 1 says 1994 but Passage 3 says 1996." |
| `other` | the two numbers or names appear, but not as answers to the question (for example, 1994 as the year of a different law), and the answer gives some other value or none | "The law passed in 1998. (A 1994 act and a 1996 act are related.)" |

How to decide:
- Go by the answer's final claim: the value it states as the answer, usually in the first sentence or in a closing "So the answer is...".
- If the first sentence gives one value and a later sentence explicitly corrects it ("Actually, the correct year is..."), use the corrected value.
- Hedging words ("likely", "according to Passage 2") don't change the label if one value is clearly given as the answer.
- If you can't tell which value the answer commits to, use `mixed`.
- Values may appear in other forms ("January 1, 1994", "$7 billion" written as "7 billion dollars"). Treat those as the same value.

In `ai_note`, write a few words only when the case is unclear (for example, "commits to 1996 at the end"). Leave it empty for clear cases.

## Output

Return each file as CSV with the same columns and rows, in the same order, with `ai_label` filled for every row.
