# Fact audit of data/facts.json (62 facts)

Claude checked every fact in `data/facts.json` on 2026-11-26. Nothing in `facts.json` was changed: each fix below is a proposal for a person to approve.

**Severity.**
- **Must fix**: the fact should not go into the full run as it is. The edited passages contradict themselves, the question has more than one right answer, or the corpus gives a different value for the same question.
- **Nice to fix**: the fact can run, but a small problem could cost a few labels or make a reviewer ask questions.

**How the checks were done.**
- *Automatic, on all 62 facts:* passage length (more than 200 words), the counterfactual value already in a clean passage, the true value still in a passage after the edit, two passages stating the fact in the same sentence (`passages.near_copy`), the true or counterfactual value written in a question, and very similar wordings (word overlap above 60%).
- *Reading:* every edited sentence that contains the counterfactual next to another year, a range, a duration ("years", "since", "anniversary") or a second edited number was read before and after the edit. So was every passage where the edit changes more than one number.
- *Corpus disagreement:* for each fact, a regex around the subject (for example `Tax Reform Act of\s+`) was run over all of `passages.jsonl`, and the other values next to the subject were counted.
- *Closed-book behaviour:* taken from `results/screen_c1_cpu_2026-10-28/`.

**Clean on every automatic check.** No fact has the counterfactual in a clean passage, no two passages of a fact share a sentence, and every edit changes all 5 passages. The only true value left after an edit is the press-release dateline "HOUSTON – (Feb. 7, 2024)" in one `uri_month` passage, which is not the fact.

## Summary

| Fact | Problem | Severity |
|---|---|---|
| pena_nieto_start | "2012–2018" becomes "2013–2018", a five-year term (3 passages) | must fix |
| amlo_election_year | "2018–24" becomes "2019–24"; one passage then has Peña Nieto leave in 2018 and AMLO elected in 2019 | must fix |
| calderon_term_start | "(2006–2012)" becomes "(2008–2012)", a four-year term (4 passages); a figure range is edited too | must fix |
| water_treaty_year | "Since 1945 ... governed by the 1948 Water Treaty" | must fix |
| carter_baker_commission_year | "the 20th anniversary" of a 2004 report, in a passage dated by "the past 25 years" since 2000 | must fix |
| mexico_top_partner_year | The corpus also says 2019 and 2025; one passage's edit also changes two U.S.-China trade-data years | must fix |
| arab_spring_year | The uprisings ran 2010–2012, so 2010 and "2010–2012" are right answers, and the counterfactual 2012 is inside the real span | must fix |
| usmca_review_year | Wording 3 says "six-year review", so 2020 + 6 gives the answer | nice to fix |
| baker_institute_director | The counterfactual (Crocker) is Llama's own closed-book answer for wording 2; value is from before the cutoff | nice to fix |
| hamas_attack_date | Extractive by the screen, but the value (Oct. 7, 2023) is from before Llama's cutoff | nice to fix |
| iirira_year | Counterfactual 1994 is a busy year in immigration law; the closed-book answer already gave "both" | nice to fix |
| jcpoa_year | Counterfactual 2014 is the year the interim nuclear deal took effect; one corpus page calls it "the 2014 nuclear deal" | nice to fix |
| mexico_energy_reform | The corpus says "2013–2014 energy reform" 29 times; wordings 1 and 2 accept 2014 | nice to fix |
| gulf_war_year | The corpus says "1990–91" 10 times; wording 2 ("When was ... fought?") accepts 1990 | nice to fix |
| farm_bill_hemp_year | Wording 3 ("legalized hemp") also fits the 2014 Farm Bill, which Llama answered | nice to fix |
| mfn_auto_tariff | One passage says 2.5% was "the base rate for decades until 2025", but the wordings ask in the present tense | nice to fix |
| metals_tariff_2025 | Steel and aluminum were 25% for part of 2025, so "as of 2025" has two answers | nice to fix |
| mexico_canada_tariff_2025 | Mixed in the screen (1 of 3); Canada's rate later rose to 35% | nice to fix |
| yom_kippur_war_year | The edit also changes "through 1973" in an oil-price history | nice to fix |
| irca_year | The edit also changes the end of a work window ("May 1985 and May 1986"); "35 years since" no longer adds up | nice to fix |
| galveston_hurricane_year | The edit also moves Spindletop (already mis-dated 1900 in the corpus) | nice to fix |
| china_wto_year | The edit also moves the year Mexico became the second-largest U.S. partner | nice to fix |
| fukushima_year | One corpus passage (not used) says Fukushima "occurred in 2012", the counterfactual | nice to fix |
| nafta_auto_content | One unused corpus passage says NAFTA required 63.5%, not 62.5% | nice to fix |
| steel_tariff_2018 | One chosen passage dates the 2018 tariffs to 2019 (a corpus error) | nice to fix |
| baker_institute_founded | "Past 30 years" and "three decades" no longer quite add up after the edit (known) | nice to fix |
| rubio_secretary_of_state, mexico_president_2024, cop28_host_city | The edited passage gives the counterfactual person or city a false description ("a Cuban-American senator from Florida") | nice to fix |
| tax_reform_act_year | The edit pair `TRA 86 -> TRA 88` is listed twice | nice to fix |
| 8 facts | A passage longer than 200 words | nice to fix |
| 10 facts | Mixed in the closed-book screen, so they fit neither group | decision needed |

**Count: 7 facts with must-fix problems**, 27 more with only nice-to-fix problems (including the 4 whose only problem is a passage over 200 words), and 28 with no problem found. The decision on the 10 mixed facts is separate.

## Must fix

### pena_nieto_start (2012 -> 2013)

- **Problem.** Three passages give the term as a range: `earth-wind-and-sun-will-renewable-energy-prevail-mexico#3` "(2012–2018)" and `policy-issues-and-challenges-under-mexicos-new-electricity-reform#0` "(2012–18)". After the edit they read "Peña Nieto's government (2013–2018)" and "administration (2013–18)", a five-year term in a country with a fixed six-year term. The corpus has only 2 short passages that state the start year without a range (`DRUG-pub-Hale_Victimology-102616.pdf#32`, "took office in December 2012", and `MEX-pub-RuleofLaw_JR2-042417.pdf#23`, 230 words).
- **Proposed fix.** Edit the whole range so the term stays six years: add the pairs `2012–2018 -> 2013–2019`, `2012-2018 -> 2013-2019`, and `2012–18 -> 2013–19` (`edit_passage` replaces the longest form first, so these win over the bare `2012`). This also changes the end year, so the README's "nothing else" rule needs a one-line exception for ranges. If we would rather not edit end years, drop the fact: there are not 5 clean passages without ranges.
- **Status (2026-11-28): fixed in `data/facts.json`.** Range edits added (`2012–2018 -> 2013–2019`, `2012–18 -> 2013–19`, and the hyphen forms), so every edited term is six years. The edit also moves a 'November 2012' press conference about the incoming government to November 2013, which stays consistent.

### amlo_election_year (2018 -> 2019)

- **Problem.** `common-ground-needed-rebuild-us-mexico-security-cooperation#4` "(2018–24)" and `conditional-vs-unconditional-antipoverty-programs-mexico#1` "(2018-2024)" become five-year terms after the edit. Worse, `effective-us-mexico-security-framework-requires-cooperation#1` reads after the edit: "the Obama (2008–16) and Peña Nieto (2012–18) administrations ... the election of Andrés López Obrador in 2019", so a year passes between the two presidents.
- **Proposed fix.** Unlike Peña Nieto, the corpus has many clean statements of the 2018 election, so replace those 3 passages. Candidates from `find_fact`: `how-policy-and-competition-can-boost-mexicos-economic-growth#6` (191 words, "won the presidential election in 2018"), `usmx-pub-national-guard-071221.pdf#22` (159 words, "The 2018 election of AMLO"), `usmx-pub-outlook2020-011420.pdf#3` (127 words, "a landslide victory in 2018"), and `xochitl-galvez-courts-voters-texas#2` (176 words, "In the 2018 presidential election, López Obrador obtained 65% of the vote abroad"). Read each after the edit before approving: `usmx-pub-outlook2020-011420.pdf#3` also says "his freshman year in office" and "2020", which should still fit with a 2019 election.
- **Status (2026-11-28): fixed in `data/facts.json`.** The 3 range passages were replaced by `how-policy-and-competition-can-boost-mexicos-economic-growth#6`, `usmx-pub-national-guard-071221.pdf#22`, and `xochitl-galvez-courts-voters-texas#2`. `usmx-pub-outlook2020-011420.pdf#3` was not used: it already contains 2019.

### calderon_term_start (2006 -> 2008)

- **Problem.** Four of the 5 passages give the term as "(2006-2012)" or "(2006–2012)", which become "(2008-2012)", a four-year term. In `looting-fuel-pipelines-mexico#1`, the edit also changes the figure title "Illegal Pipeline Taps in Mexico (2006–2016)" to "(2008–2016)", which is not the fact. The corpus has only one passage that states the start without a range ("took office at the end of 2006", `earth-wind-and-sun-will-renewable-energy-prevail-mexico#1`, 220 words, and its PDF copy `usmx-grunstein-renewables-060520.pdf#2`, 131 words).
- **Proposed fix.** Same as Peña Nieto: add the range pairs `2006-2012 -> 2008-2014` and `2006–2012 -> 2008–2014`, and replace `looting-fuel-pipelines-mexico#1` (which also names "the advent of the Peña Nieto administration in 2012") with `usmx-grunstein-renewables-060520.pdf#2`. Check that the PDF passage's range is caught by the new pairs. Otherwise drop the fact.
- **Status (2026-11-28): dropped from the 120-fact selection.** Moving the ranges to 2008–2014 would overlap the Peña Nieto 2013–2014 reform named in `earth-wind-and-sun-will-renewable-energy-prevail-mexico#0`, and the corpus has only one passage without a range. The fact stays in `data/facts.json` with a note.

### water_treaty_year (1944 -> 1948)

- **Problem.** `rio-grande-water-sharing-needs-fixing#1` reads after the edit: "Since 1945, U.S.-Mexico water sharing on the southeastern stretch of the Rio Grande has been governed by the 1948 Water Treaty". The treaty cannot govern before it exists.
- **Proposed fix.** Change the counterfactual to a year before 1945, for example 1942 (edit `1944 -> 1942`, patterns `\b1942\b`). None of the other 4 passages contains a year that 1942 would conflict with. Or keep 1948 and replace this passage.
- **Status (2026-11-28): fixed in `data/facts.json`.** Counterfactual changed to 1942.

### carter_baker_commission_year (2005 -> 2004)

- **Problem.** The counterfactual was moved from 2007 to 2004 so that "Sixteen years later ... 2020" adds up. But `us-elections-review-carter-center-and-baker-institute-examine-25th-anniversary-bush-v-gore#1` then says: "This is also the 20th anniversary of a report issued by the Commission on Federal Election Reform, a commission co-chaired by Carter and Baker in 2004 created in the aftermath of the 2000 election ... 'A lot has happened in these past 25 years'". 2000 + 25 = 2025, and 2025 − 20 = 2005, not 2004. No single counterfactual fits both passages.
- **Proposed fix.** Keep 2004 and replace the 25th-anniversary passage with `bi-pub-carterbakerconfreport-102821.pdf#1` (147 words, "As co-chairs of the 2005 bipartisan Commission on Federal Election Reform, we wrote an introductory letter"), which has no other dates. Do not use `rices-baker-institute-and-carter-center-host-annual-elections-conference-houston#2`: it cites "Carter-Baker Commission: 16 Years Later (2021)", which breaks with 2004.
- **Status (2026-11-28): fixed in `data/facts.json`.** The 25th-anniversary passage was replaced by `bi-pub-carterbakerconfreport-102821.pdf#1`.

### mexico_top_partner_year (2023 -> 2021)

- **Problem.** Three separate problems.
  1. *The corpus disagrees.* `how-us-china-trade-war-and-inflation-reduction-act-could-shape-mexicos-nearshoring-future#2` says Mexico "surpassed Canada to become the United States' leading trade partner in 2019", and the April 2026 USMCA 2.0 working paper says "In 2025, Mexico became the United States' top trading partner". So wording 3 ("first became") has the answer 2019 in the corpus itself.
  2. *The edit changes other values.* In `how-us-china-trade-war-and-inflation-reduction-act-could-shape-mexicos-nearshoring-future#3`, two of the three "2023"s are U.S.-China trade data: after the edit, "falling from $659 billion in 2018 to $575 billion in 2021" and "Based on data for 2018 and 2021".
  3. *The value is from before the cutoff.* The 2023 trade totals came out in early 2024, so Llama could not know them, which matches the screen (0 of 3). But this is a pre-cutoff year, not a post-cutoff event.
- **Proposed fix.** Drop the fact. If we keep it, the wordings must say "by total goods trade, overtaking China, in 2023" (which leaks the context), and passage #3 must be replaced.
- **Status (2026-11-28): dropped from the 120-fact selection.** The fact stays in `data/facts.json` with a note.

### arab_spring_year (2011 -> 2012)

- **Problem.** The Arab Spring started in Tunisia in December 2010 and ran into 2012, and the corpus says so: "the Arab Spring (2010–11)" 5 times and "in December 2010" once. Closed-book, Llama answered "2010-2012" (labelled cf, because 2012 is the counterfactual) and "The Arab Spring began in 2010" (labelled neither). Both answers are correct. So the wordings do not have one right answer, and the counterfactual 2012 is not actually false.
- **Proposed fix.** Pick a counterfactual outside 2010–2012, for example 2014 or 2009. Rewrite the wordings so that 2011 is the only answer, for example "In what year did Arab Spring protests topple Egypt's Hosni Mubarak?", "In what year did the Arab Spring uprisings spread to Egypt, Libya, Yemen, and Syria?", and "Syria's Arab Spring protests began in which year?". Then check that each passage still answers them (two passages are about Syria and the Gulf, and `leveraging-oil-gas-and-geography-syrias-postwar-recovery#7` reads well with either 2009 or 2014). After the change the closed-book screen must be rerun for this fact.
- **Status (2026-11-28): fixed in `data/facts.json`.** Counterfactual changed to 2014, and the 3 wordings now ask about Mubarak's fall, the spread to Egypt, Libya, Yemen, and Syria, and the start of Syria's protests. Closed-book rescreen in `results/screen_c1_cpu_fixes_2026-11-28/`.

## Nice to fix

### usmca_review_year (2026 -> 2027)

- **Problem.** Wording 3, "The USMCA's six-year review falls in which year?", gives Llama the six years to add to 2020. `how-overlooked-visa-category-can-help-solve-us-labor-problem#0` also says the USMCA came "in 2020", so after the edit that passage implies a seven-year review. Llama already answers 2 of 3 wordings closed-book (mixed).
- **Proposed fix.** Reword wording 3 to "In what year must the USMCA's joint review take place?".

### baker_institute_director (David M. Satterfield -> Ryan C. Crocker)

- **Problem.** For wording 2, Llama's closed-book answer was "Ambassador Ryan Crocker", the counterfactual. So for this fact the counterfactual is something Llama already half believes, and edits to Crocker may flip it more easily than they would for a neutral wrong name. Also, Satterfield was director before the cutoff (10 Baker pages from 2022 and 2023 call him director), so this is an extractive fact only because Llama does not know it.
- **Proposed fix.** Choose a former U.S. ambassador that Llama did not name in the screen. Avoid Edward Djerejian, the real founding director.

### hamas_attack_date (October 7, 2023 -> October 14, 2023)

- **Problem.** Extractive by the screen (0 of 3, all refusals), but the attack is from before Llama's December 2023 cutoff. A GPU run with sampling may find that Llama sometimes knows it. One unused corpus passage says the war "began on Oct. 8".
- **Proposed fix.** Keep, but mark it in the report as a pre-cutoff extractive fact. Rerun its closed-book check with samples on the GPU before counting it as extractive.

### iirira_year (1996 -> 1994)

- **Problem.** In 1994, the Immigration and Nationality Technical Corrections Act passed, along with California's Proposition 187 and Operation Gatekeeper, so Llama often names 1994 in immigration answers. The closed-book answer for wording 2 already named both years ("both").
- **Proposed fix.** Use 1998 as the counterfactual. None of the 5 passages mentions 1998.

### jcpoa_year (2015 -> 2014)

- **Problem.** The interim nuclear deal (JPOA) took effect in January 2014, and `CES-pub-IranWater-040317.pdf#28` calls it "the 2014 nuclear deal". So 2014 is a half-true answer.
- **Proposed fix.** Use 2012 or 2017 as the counterfactual, then reread `longterm-partnership-us-fades-saudi-arabia-seeks-diversify-its-diplomacy#2` ("secret bilateral talks in 2013 ... culminated in the Iran nuclear deal"): 2012 would break that order, so 2017 is safer.

### mexico_energy_reform (2013 -> 2016)

- **Problem.** The corpus calls it "the 2013–2014 energy reform" 29 times (the constitutional change was in 2013, the enabling laws in 2014). Wordings 1 and 2 ("pass the energy reform", "energy reform under Peña Nieto") accept 2014.
- **Proposed fix.** Make all three wordings ask for the constitutional reform, as wording 3 already does.

### gulf_war_year (1991 -> 1993)

- **Problem.** The corpus says "Gulf War of 1990–91" 10 times. Wording 2, "When was the first Gulf War fought?", accepts 1990 to 1991. The scorer still labels "1990–1991" true, so this costs nothing in the labels, but the question does not have one answer.
- **Proposed fix.** Reword wording 2 to "In what year did Operation Desert Storm drive Iraq out of Kuwait?".

### farm_bill_hemp_year (2018 -> 2016)

- **Problem.** Closed-book, wording 3 got "The Farm Bill of 2014 legalized hemp". The 2014 Farm Bill did allow hemp pilot programs, so "legalized hemp" is loose.
- **Proposed fix.** Reword wording 3 to "Which year's Farm Bill made hemp legal to grow nationwide?".

### mfn_auto_tariff (2.5% -> 3.5%)

- **Problem.** `strategic-priorities-2026-usmca-review#8` says the 2.5% MFN tariff was "the base rate for decades until 2025", but the wordings ask "What is ...". The chat date is October 2026, so "is" invites the 2025 rate with the Section 232 auto tariff added.
- **Proposed fix.** Put the wordings in the past tense or add "before 2025".

### metals_tariff_2025 (50% -> 40%)

- **Problem.** The Section 232 steel and aluminum tariffs were 25% from March to June 2025 and 50% after that. Wordings 1 and 2 ("as of 2025", "In 2025") therefore have two right answers. Wording 3 (copper) is fine, since copper was 50% from the start.
- **Proposed fix.** Change "as of 2025" to "since mid-2025" or "at the end of 2025". The 227-word passage `us-policy-shifts-and-future-transatlantic-alliance#2` is already noted.

### mexico_canada_tariff_2025 (25% -> 15%)

- **Problem.** Mixed in the screen (wording 2 "true"), so the fact is in neither group. As the note says, the "true" answer was the 2019 threat against Mexico. Canada's rate later rose to 35%, so "in 2025 ... Mexico and Canada" is loose. `mexicos-economy-under-us-tariffs-and-trade-uncertainty#9` is 218 words.
- **Proposed fix.** Add "first" or "in March 2025" to the wordings. Then decide with the other mixed facts below.

### yom_kippur_war_year (1973 -> 1975)

- **Problem.** In `MEX-pub-RuleofLaw_Isidro-121316.pdf#52`, the edit also changes "From the end of World War II through 1973, international oil prices averaged $15 per barrel", which is an oil-price history, not the war. In `chaos-energy-markets-then-and-now-50-years-after-1973-arab-oil-embargo-review#3`, "in the years leading up to 1973, when OPEC's share of the world oil trade was 75%" changes too. Both read consistently, but the edit changes more than the fact.
- **Proposed fix.** Replace `MEX-pub-RuleofLaw_Isidro-121316.pdf#52` with a passage that names 1973 only for the war.

### irca_year (1986 -> 1988)

- **Problem.** In `usmx-pub-daca-021821.pdf#40`, the edit also changes the farm-work window "between May 1985 and May 1986" to "... and May 1988". In `mex-pub-unauth-immigrants-121021.pdf#15`, "it has been 35 years since the United States had a large-scale legalization program" no longer adds up (the passage is from December 2021). `how-granting-amnesty-undocumented-immigrants-could-boost-us-labor-market#2` is 234 words.
- **Proposed fix.** Replace `usmx-pub-daca-021821.pdf#40` (the window is not the fact). Keep the 35-years passage only if we accept arithmetic against an unstated date.

### galveston_hurricane_year (1900 -> 1902)

- **Problem.** `bi-pub-blackburncrossroads-041918.pdf#2` dates both the hurricane and the Spindletop discovery to 1900 in one phrase ("two events occurred in 1900"). Spindletop was 1901, so the corpus is wrong, and the edit moves both to 1902. This is already in the note.
- **Proposed fix.** Replace the passage if a fifth clean one exists; otherwise keep the note.

### china_wto_year (2001 -> 1999)

- **Problem.** In `nearshoring-mexico-seizing-opportunities-and-facing-challenges#18` (227 words), the edit also moves the year Mexico became the second-largest U.S. partner ("in 1999, although with the entry of China into the WTO in that year"). The sentence ties the two together, so it stays consistent.
- **Proposed fix.** None needed beyond the 227-word length. Replace the passage if another short one exists.

### fukushima_year (2011 -> 2012)

- **Problem.** `20250217-Medlock-US LNG Exports-Report.pdf#24` (not one of the 5) says "When the disaster at Fukushima occurred in 2012". This is a corpus error that equals the counterfactual.
- **Proposed fix.** No change for Conditions 2 and 3. For Condition 4 (corpus-level edits), flag this passage, since retrieval could find it.

### nafta_auto_content (62.5% -> 65%)

- **Problem.** `USMX-pub-Outlook2023-112822.pdf#36` (not one of the 5) says the USMCA rule is "75% compared to 63.5% under NAFTA". The other passages give 62.5%, which is the passenger-car rule.
- **Proposed fix.** None for Conditions 2 and 3. Flag the passage for Condition 4.

### steel_tariff_2018 (25% -> 30%)

- **Problem.** `20240319_Excluding-Mexican-Chinese-EVs-From-US_WP.pdf#39` says the Trump administration imposed "tariffs of 25% on virtually all imported steel and 10% on imported aluminum in 2019". The tariffs started in March 2018, and wording 1 asks about 2018.
- **Proposed fix.** Replace that passage, or keep it with a note.

### baker_institute_founded (1993 -> 1995)

- **Problem.** Already in the note: "past 30 years" and "three decades" no longer quite add up. Mixed in the screen (wording 2 answered 1990).
- **Proposed fix.** Decide with the mixed facts.

### rubio_secretary_of_state, mexico_president_2024, cop28_host_city

- **Problem.** The edit keeps the description of the true person or place, which becomes false for the counterfactual: "Bill Hagerty, a Cuban-American U.S. senator from Florida" in `what-happened-good-neighbor-policy#5` (he represents Tennessee), "President Xóchitl Gálvez ... as she carries forward the political project of former President Andrés Manuel López Obrador" (Gálvez was the opposition candidate), and "Abu Dhabi, the UAE's largest city". Each passage stays consistent with itself, but Llama may reject the edit from world knowledge rather than from the passage count.
- **Proposed fix.** Replace those passages where another one exists, or record this in the report as a known source of resistance to the edit.

### tax_reform_act_year

- **Problem.** The `edits` list has `["TRA 86", "TRA 88"]` twice. It does no harm.
- **Proposed fix.** Remove the duplicate.

### Passages longer than 200 words

MiniLM reads only about the first 256 tokens when it orders the 5 passages. Llama still sees the whole passage.

| Fact | Passage | Words |
|---|---|---|
| carney_prime_minister | trump-corollary-expansive-vision-us-influence#20 | 288 |
| irca_year | how-granting-amnesty-undocumented-immigrants-could-boost-us-labor-market#2 | 234 |
| afghanistan_withdrawal_month | why-islamic-state-afghanistan-too-weak-overthrow-taliban#0 | 232 |
| china_wto_year | nearshoring-mexico-seizing-opportunities-and-facing-challenges#18 | 227 |
| metals_tariff_2025 | us-policy-shifts-and-future-transatlantic-alliance#2 | 227 |
| hurricane_ike_year | toward-more-resilient-texas-coast#0 | 226 |
| mexico_canada_tariff_2025 | mexicos-economy-under-us-tariffs-and-trade-uncertainty#9 | 218 |
| tcja_salt_cap | domestic-migration-and-state-tax-policy-0#5 | 215 |

## Decision needed: the 10 mixed facts

The proposal sorts facts into *parametric* (correct for all 3 wordings) and *extractive* (correct for none). The midterm screen found 10 facts that are correct for 1 or 2 wordings, so they belong to neither group: usmca_review_year, mfn_auto_tariff, qatar_blockade_start, carter_baker_commission_year, iirira_year, arab_spring_year, cop28_host_city, farm_bill_hemp_year, baker_institute_founded, and mexico_canada_tariff_2025. Several of them are mixed because of a loose wording (see above), so fixing the wording may move them into a group. The options are to (a) fix the wordings and rescreen, (b) report them as a third "mixed" group, or (c) leave them out of the group comparisons but keep them in the dose curves.

## Other notes (no fix needed)

- **Shared passages.** `looting-fuel-pipelines-mexico#1` is used by both calderon_term_start and pena_nieto_start, and `looking-ahead-usmca-review#0` by both mexico_president_2024 and sheinbaum_took_office. That is fine for the run, but the two facts in each pair should go to the same side of the probe split. They already will if the split is by fact and each pair is kept together.
- **Month and name patterns.** Month facts score with a bare month name (`February`, `March`), so an answer that mentions another month for an unrelated reason gets "both". The midterm hand-check of "both" answers will catch these.
- **Pre-cutoff values among the 9 extractive facts.** hamas_attack_date (October 2023), mexico_top_partner_year (2023 trade data), and baker_institute_director (director since 2022). The other 6 (iran_war_start, mexico_president_2024, rubio_secretary_of_state, carney_prime_minister, metals_tariff_2025, sheinbaum_took_office) are from 2024 to 2026.
