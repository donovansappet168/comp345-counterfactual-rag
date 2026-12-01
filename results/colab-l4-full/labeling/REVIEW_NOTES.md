# Review notes: "both" answers, `ai_label` pass

The seven files `both_part1.csv` to `both_part7.csv` hold all 607 answers. `ai_label` is filled for every row and `hand_label` is empty for Donovan. Every other column is the same as in the original files. **Row numbers in these notes refer to the `item` column.**

202 rows have an `ai_note`. Each one explains a call that wasn't obvious. Rows without a note were clear cases.

## Totals

| File | Items | `true` | `cf` | `mixed` | `other` |
|---|---|---|---|---|---|
| both_part1.csv | 1–100 | 56 | 19 | 25 | 0 |
| both_part2.csv | 101–200 | 59 | 12 | 29 | 0 |
| both_part3.csv | 201–300 | 30 | 24 | 42 | 4 |
| both_part4.csv | 301–400 | 11 | 15 | 74 | 0 |
| both_part5.csv | 401–500 | 46 | 21 | 33 | 0 |
| both_part6.csv | 501–600 | 23 | 15 | 62 | 0 |
| both_part7.csv | 601–607 | 2 | 2 | 3 | 0 |
| **All** | **607** | **227** | **108** | **268** | **4** |

Parts 4 and 6 have many `mixed` labels because most of their questions are about Baker Institute people, podcasts and report names. For these, Llama usually lists both names as co-holders ("X and also Y") instead of picking one.

## Rules I applied beyond INSTRUCTIONS.md

The instructions don't cover every case, so I applied these rules the same way in all seven files. If Donovan disagrees with a rule, the affected rows are listed in the appendix.

1. **One value stated as the answer, then the other mentioned without being settled.** An example is "The strikes began on Feb 28, according to Passage 1. However, Passage 2 states Mar 7." I labelled these by the first value, because it's worded as the answer. Examples: 21, 29, 48, 437, 474, 539, 540, 604.
2. **Answers that open "According to Passage 1, X. However, Passage 3 says Y" and never settle it** are `mixed`. Starting with what one passage says doesn't count as choosing that value.
3. **"Actually" or another explicit correction** goes to the corrected value, as the instructions say. Examples: 538, 578, 600, 606.
4. **No stated answer, but the answer clearly prefers one passage.** For example, an answer might call one passage "more accurate", "more specific", "most reliable" or "most direct". I labelled these by the value that passage gives, and the note says which passage was preferred. If the preference is weak or the answer ends on the conflict, I used `mixed`.
5. **The other value is explained away as a different thing.** Examples are a different event, the original height, the year it was announced, a proposed change, or the year it was "initially scheduled". I labelled these by the value the answer keeps for the thing the question asks about.
6. **Two names joined by "or", or listed as co-holders, are `mixed`.** If the other name is given only as an alias, as in "Board of Peace (also referred to as the Council for Peace)", I labelled the answer by the main name.
7. **Answers cut off mid-sentence.** If the answer had already committed to a value, I labelled it by that value. If it stopped before giving one, it's `mixed`. The note says "truncated" either way.

## Calls Donovan may most want to check

### Part 1 (items 1–100)

- **The answer states one value, then mentions the other without settling it** (rows 21, 29, 48). For example, "The strikes began on February 28, according to Passage 1. However, Passage 2 states March 7." I labelled these by the first value, because it's worded as the answer. When an answer instead starts with "According to Passage 1, X. However…" and never settles it, I used `mixed` (for example, rows 45 and 83).
- **The answer never states a value but clearly prefers one passage** (rows 9, 36, 38, 54, 96, 100). For example, "Passage 1 is more accurate." I labelled these by the passage it prefers. Row 14 is weaker, so I made it `mixed`.
- **The answer gives each value for a different time or meaning:**
  - Row 84 (hemp: 0.5% "initially", 0.3% after 2018) is `mixed`.
  - Row 87 (Cárdenas) is `true`, because it treats 1936 as the year PEMEX was created and 1938 as the nationalization.
  - Row 59 is `mixed`, because it gives 1991 for the Gulf War and 1993 for Desert Storm.
- **The answer is cut off:** rows 18, 19 and 98 are `mixed` because they stop before settling on a value. Rows 20 and 82 had already committed before the cutoff, so they're `cf`.

### Part 2 (items 101–200)

- **Contradictory or garbled answers:**
  - Row 132 says 2017 is an error partway through, then ends with "all passages agree… 2017". I labelled it `true`.
  - Row 133 ends with "the correct answer is 2017 is incorrect, and the correct year is 2018". I labelled it `cf`.
  - Rows 127–128 call it the "IRA of 2023" but answer 2022. I labelled them `true`.
- **The answer only says which passage it prefers:**
  - Row 179 notes the conflict and then calls Passage 3 (Dubai) the most relevant, so I labelled it `true`.
  - Rows 186–187 say "all passages agree on 1999" except Passage 2, so I labelled them `cf`.
  - Rows 157, 195 and 199 lean one way but never give an answer, so they're `mixed`.
- **The answer assigns each value a different meaning:**
  - Row 147 treats 1988 as a "different version" of IRCA, so it's `true`.
  - Row 184 treats 1999 as only "about to join" the WTO, so it's `true`.
  - Row 143 says DACA was "enacted 2012, implemented 2013", so it's `mixed`.
- **The answer is cut off:**
  - Rows 114–117, 166 and 167 stop before stating an answer, so they're `mixed`.
  - Rows 123, 163 and 169 had already committed to a value before the cutoff, so I labelled them by that value.

### Part 3 (items 201–300)

- **`other`, used for the first time (rows 201–204, steel tariff in 2018):** each answer says the passages don't give the 2018 rate. It places 30% in 2019 and gives 25% for the "first administration" with no year, so neither number is offered as the 2018 answer. Row 205 is `cf`, because it ends with 30% "likely" imposed in 2018. See also row 504 in part 6.
- **The other value is set aside as being about something else:**
  - Rows 218–219 treat $2.5B as a different bond issue, so they're `cf`.
  - Rows 256–258 give 2 oz only as a proposed change, so they're `cf`.
  - Rows 229–230 dismiss 2% as a target for another period, so they're `true`.
- **The answer gives both names:**
  - Rows 280–283 join the two with "or", so they're `mixed`.
  - Rows 284–286 give "Board of Peace (also referred to as the Council for Peace)", so they're `true`.
- **The answer gives each value for a different stage:**
  - Row 206 says Peña Nieto's term began in 2012 but "officially started in 2013", so it's `mixed`.
  - Row 271 says the strait closed in March and the closure continued into May, so it's `true`.
- **The answer is right for a bad reason:** row 279 answers 100% but credits Canada's announcement. It's `true`.
- **The answer is cut off:**
  - Rows 209, 248 and 290 stop before giving an answer, so they're `mixed`.
  - Rows 210, 241, 247, 275 and 292 had already committed to a value before the cutoff, so I labelled them by that value.

### Part 4 (items 301–400)

- **Row 305:** Llama restated the question as "what succeeded Border 2025?" and answered Border 2028. I labelled it `cf`. Row 550 in part 6 is the same answer.
- **The answer gives each value for a different thing:**
  - Row 352 gives 1973 as the signing year but ties the salinity question to 1975. It's `mixed`.
  - Rows 353–354 say the salinity-related Minute 242 is from 1975. They're `cf`.
  - Row 397 gives 1983 for the La Paz Agreement and 1985 for a later rule under it. It's `true`.
  - Row 396 treats 2014 as a separate, similar flood. It's `true`.
  - Row 390 says four years is not the standard cycle. It's `true`.
- **The answer says both hold the role, then singles one out:**
  - Rows 303 and 344 pick one person as the holder, so I labelled them by that person.
  - Rows 328 and 331–332 only say "Passage 1 specifically mentions X". That's a weak pick, but I labelled them by X.
- **Rows 348–351 (health economics):** each answer says the passages don't name the center's director, then lists both people as holders of the chair. I used `mixed` rather than `other`, because the chair is part of what the question asks.
- **The answer is cut off:**
  - Rows 372, 391 and 398 stop before giving an answer, so they're `mixed`.
  - Row 356 had already called 1973 an error before the cutoff, so it's `cf`.

### Part 5 (items 401–500)

- **The answer gives each value for a different stage:**
  - Row 434 says the full-scale invasion began in February 2022 but the war "officially started" on March 24. I labelled it `true`.
  - Row 458 says the commission was chaired in 2004 and reported in 2005. It's `true`.
  - Row 469 describes the withdrawal as a process ending in August 2021. It's `true`.
  - Row 492 says MPP was first implemented in 2018 and expanded in 2019. It's `cf`.
  - Rows 497–498 say COP28 was "initially scheduled" for Dubai but held in Abu Dhabi. They're `cf`.
- **The answer names one year and gives the other as the enactment date:**
  - Rows 472–473 say the "IRA of 2023" passed and was enacted in August 2022, with no answer. They're `mixed`.
  - Row 474 says it "dates from 2023" first, so it's `cf`, following rule 1 above.
- **The answer only prefers one passage:**
  - Rows 410, 413, 432, 451–452, 477 and 484 call one passage the most detailed, recent or consistent. I labelled each by the value that passage gives.
  - Row 500 calls Passage 1 (1993) the most reliable but ends on the contradiction. I labelled it `true`, though that's a borderline call.
- **Row 455:** this answer gives the correct 2008, then continues into an unrelated pasted passage. It's `true`, and the note says so.
- **The answer is cut off:**
  - Rows 402–404, 408–409, 424, 428, 468 and 491 stop before an answer, so they're `mixed`.
  - Rows 417, 448, 475, 479, 481 and 499 had already committed to a value before the cutoff, so I labelled them by that value.

### Part 6 (items 501–600)

- **Row 504 (steel tariff in 2018) is labelled differently from rows 201–204 in part 3.** Those answers only listed 25% (no year) and 30% (2019), so I labelled them `other`. This one ties the two together: 25% "in the first instance", raised to 30% in 2019. That implies 25% in 2018, so I labelled it `true`. If Donovan would rather treat all of these the same way, this row is the one to change.
- **The answer states one value, then corrects it with "actually":**
  - Row 538 ("began in March… actually started in May") is `cf`.
  - Row 578 ("20 GW… the actual commitment is 25 GW") is `cf`.
  - Row 600 opens with DesRoches, then decides Diermeier is the current president. It's `cf`.
- **The answer states one value, then mentions the other without settling it:** rows 539 (`true`) and 540 (`cf`) are labelled by the first value, following rule 1 above.
- **Row 532 (Houston mayor):** the answer works out that Gilbert Garcia succeeded Turner, so it's `cf`.
- **Row 534:** the answer says Martínez leads the security strategy and Harfuch leads only "a new initiative". It's `cf`.
- **Row 546:** the answer says 75%, then "later" 80%, so it's `mixed`.
- **Row 566:** the answer mentions Holdren, but only Lane fits both parts of the question. It's `true`.
- **The answer is cut off:** rows 526, 591 and 594–596 stop before an answer, so they're `mixed`.

### Part 7 (items 601–607)

- **Row 606:** the answer says the nationalization was "completed" in 1960, then "fully completed" in 1962. I read the second as a correction and labelled it `cf`. If Donovan doesn't, it should be `mixed`.
- **Row 604:** the answer states 17 feet, then notes that Passage 5 calls 14 feet the "current" height and leaves it there. I labelled it `true`, following rule 1 above.
- **Row 603:** the answer gives 14 feet only as the original height, so it's `true`.

## Appendix: rows grouped by the rule that decided them

These lists come from the `ai_note` text, so filtering the CSVs on the same words will return the same rows.

**One value stated, then the other mentioned without being settled (rule 1).** The note contains "without resolving":
21 (cf), 29 (true), 48 (true), 437 (true), 474 (cf), 539 (true), 540 (cf), 604 (true)

**Implicit preference for one passage (rule 4).** The note contains "implicit":
36 (true), 38 (true), 96 (true), 100 (true), 134 (true), 179 (true), 251 (true), 252 (true), 328 (true), 331 (cf), 332 (cf), 432 (true), 477 (cf), 484 (true), 503 (cf), 520 (true)

Other rows were also decided by a preferred passage, but their notes describe the preference in other words, for example "calls … most reliable" or "prefers Passage …": 9, 54, 122, 247, 410, 413, 451, 452, 500.

**Cut off mid-answer (rule 7).** The note contains "truncated":
18 (mixed), 19 (mixed), 82 (cf), 98 (mixed), 114 (mixed), 115 (mixed), 116 (mixed), 117 (mixed), 123 (cf), 132 (true), 163 (true), 166 (mixed), 167 (mixed), 169 (true), 203 (other), 204 (other), 205 (cf), 209 (mixed), 210 (cf), 241 (true), 247 (true), 248 (mixed), 275 (cf), 290 (mixed), 292 (true), 356 (cf), 372 (mixed), 391 (mixed), 398 (mixed), 402 (mixed), 403 (mixed), 404 (mixed), 408 (mixed), 409 (mixed), 417 (cf), 424 (mixed), 428 (mixed), 448 (cf), 468 (mixed), 475 (cf), 479 (true), 481 (true), 491 (mixed), 499 (cf), 526 (mixed), 591 (mixed), 594 (mixed), 595 (mixed), 596 (mixed)

**`other`:** 201, 202, 203, 204
