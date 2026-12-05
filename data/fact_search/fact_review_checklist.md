# Second review of the 61 selected drafts: what Donovan must look at

Second reviewer's pass over every draft in `data/fact_search/fact_review_selected_drafts.md` (7 parametric, 43 extractive, 11 mixed), 2026-11-28. Nothing here is approved and `data/facts.json` was not touched. Sections A to D are ordered by how much they matter. Section G lists the drafts that look ready.

## Summary

- **33 drafts look ready to approve** as they are (5 of them after a mechanical fix I made). See section G.
- **28 drafts need a decision or a fix** from you: 15 in section A (wrong passages, a wrong counterfactual, edits that leave a contradiction, or a corpus that disagrees with itself), 9 passage swaps in section B, 2 rewordings in section C, and 2 more covered only by the round-4 mechanical fixes in section D.
- **8 drafts got mechanical fixes** (patterns, missed surface forms, one note typo), listed with before and after under "Fixes made". All 8 were re-checked with `crag.edit.edit_passage`, `crag.score.found` and `crag.score.clean`.
- **Recommended drops: 5** (`ercot_price_cap_uri`, `houthi_attacks_start`, `saudi_renewable_tender_gw`, `crez_completion_year`, `harris_county_watersheds`). If you drop all 5, the selection becomes 49 parametric, 47 extractive and 19 mixed. Item A2 names a parametric replacement.
- **The 3 to 5 most important items:** A1 (`usmca_extension_term` has 2 passages about something else), A2 (`ercot_price_cap_uri`: same problem, and the corpus has no replacements), A3 (`boundary_treaty_year`: the counterfactual 1972 is the treaty's real ratification year, and the corpus says so), A4 (`marijuana_schedule_iii`: one passage is about dronabinol, not marijuana), and the mixed-group decision in section E.

Every proposed swap below was run through the same checks `facts.fill` makes: the edit changes the passage, the passage is at most 250 words, the fact sentence starts within the first 200 words, the counterfactual is not already in the clean passage, no true form is left after the edit, and no two fact sentences are near copies (`passages.near_copy`). Each one passed unless I say otherwise.

## A. Decide before the run

### A1. `usmca_extension_term` (mixed, round 3): 2 of the 5 passages are not about the USMCA

- **Problem.** The passage search matched the string "16 years" in two unrelated passages:
  - `why-confidential-contraception-matters-texas-teens#0`: "typically between 12 and 16 years old" (age of consent for contraception).
  - `20250411-Safeguard%20Seaborne%20Energy%20and%20Goods%20Trade-WP.pdf#23`: "steadily been increasing in the last 16 years" (arms sales).
  After the edit these read "12 and 12 years old" and "the last 12 years", so the fact has only 3 real passages.
- **Action: fix as proposed.** Swap in `us-mexico-trade-deal-much-ado-about-very-little#3` ("the agreement is valid for 16 years but must be reviewed every six years starting in 2024") and `new-chapter-trade-preparing-landmark-review-usmca#2` ("If all three parties do so, the agreement gets extended for another 16-year term."). Both pass. Minor: `how-connected-vehicle-regulations-may-impact-us-automotive-imports#14` keeps "until 2036" (2020 + 16), which no longer matches a 12-year term; acceptable.

### A2. `ercot_price_cap_uri` (parametric, round 3): 2 of the 5 passages are not about ERCOT, and the corpus has no replacements

- **Problem.** Same search error as A1, on "$9,000":
  - `Prospective-Costs-and-Consequences-of-Insufficient-Water-Infrastructure-Investment-in-Texas_11182024_FinalCover.pdf#73`: "delivered water costs stay at or below $9,000 per acre-foot".
  - `two-years-of-business-experience-in-state-unemployment#2`: "taxable wages up to $9,000 per employee".
  Only 3 corpus passages state the cap (`lets-mess-with-texas-power-market-and-make-it-stronger#4`, `resource-adequacy-ercot-how-long-term-market-design-reforms-could-enhance-reliability#3`, `BIPP-CES-ERCOT-Reliability-020724.pdf#19`). A fourth (`lets-mess-with-texas...#5`) proposes a $9,000/MWh penalty, which is a different thing.
- **Action: drop.** To keep 50 parametric facts, the excluded round-2 draft `fed_inflation_target` (2% → 3%, screened 3 of 3 correct, passed my mechanical checks) is not a year, which was the reason for the earlier cut. Caveat: it mirrors `banxico_target` (3% → 2%); each prompt sees only one fact, so this is a cosmetic concern. `drought_of_record_decade` (1950s) is the other non-year option.

### A3. `boundary_treaty_year` (extractive, round 2): the counterfactual is the treaty's real ratification year

- **Problem.** The counterfactual 1972 is true for a closely related question. The corpus says so twice: `troubled-waters-recent-challenges-1970-us-mexico-boundary-treaty#4` ("the 1970 Boundary Treaty ... ratified in 1972") and `troubled-waters-recent-challenges-1970-us-mexico-boundary-treaty#8` ("Ratified in 1972, with its specified boundary rectifications completed by 1977"). Wording 3 asks which year the treaty "dates from", so a model that answers 1972 is not plainly wrong.
- **Action: fix as proposed.** Change the counterfactual to 1968: `cf_value` "1968", `cf_patterns` `\b1968\b`, `edits` `[["1970", "1968"]]`. Tested: every passage changes and none already contains 1968. Llama's closed-book answers were 1884, 1853 and 1884, so no rescreen is needed.

### A4. `marijuana_schedule_iii` (mixed, round 3): one passage is about dronabinol

- **Problem.** `marijuana-medicine#8` (2019) says "dronabinol (Marinol), the synthetic form of THC ... is in Schedule III". It does not state the rescheduling fact; the value just matched.
- **Action: fix as proposed.** Swap in `rice-baker-institute-expert-available-explain-dea-cannabis-decision#0` ("the DEA's recommendation to move cannabis from Schedule I to Schedule III") and add the edit `["Schedule I to III", "Schedule I to IV"]`, because its first sentence says "reschedule cannabis from Schedule I to III" without the word Schedule before III. Tested with the extra edit: passes.

### A5. `houthi_attacks_start` (extractive, round 3): the April 2024 counterfactual contradicts dates left in 3 passages

- **Problem.** After the edit, the first attack is in April 2024, but:
  - `20260316-Maritime%20Chokepoints.pdf#19` still says "Attacks by the Houthis on shipping since the start of the Gaza War in October 2023".
  - `20260316-Maritime%20Chokepoints.pdf#20` still says "The attacks peaked between December 2023 and February 2024".
  - `blowback-gaza-geopolitics-houthi-red-sea-campaign#8` still says the attacks since then resulted "in the deaths of three crewmen in March 2024".
  Every month before November 2023 contradicts the Gaza timeline, and December 2023 and January 2024 already appear in the clean passages. The value is also from before Llama's cutoff.
- **Action: drop.**

### A6. `harris_county_watersheds` (mixed, round 3): the corpus disagrees with itself (22 or 23)

- **Problem.** The draft's passages say 22, but three other Baker passages say 23: `houston-plan-flood-damage-reduction#0` and `bi-brief-111218-flooddamagereduction.pdf#0` ("Houston/ Harris County is made up of 23 watersheds"), and `bi-pub-yearafterharvey1.pdf#30` ("Harris County has 23 watersheds").
- **Action: drop.** (If you keep it, flag it in the report as a fact where the corpus disagrees.)

### A7. `crez_completion_year` (extractive, round 4): the corpus disagrees (2013 or 2014), and an edit breaks a duration

- **Problem.** `energyeconomics-electricity-reform-in-texas-jan-2019.pdf#28` says "About 2400 miles of new transmission lines were completed in 2013", and `ces-pub-texascrez-111720.pdf#20` gives the build period as "(2009-2013)". Llama answered 2013 on 2 of 3 wordings, so it may know the 2013 date. Separately, `texas-crez-lines-how-stakeholders-shape-major-energy-infrastructure-projects#1` says "begun in 2005 and completed in 2014 ... Over the course of the next nine years", which becomes 2005 to 2012 in nine years.
- **Action: drop.** This also leaves 2 CREZ facts instead of 3 (see section F).

### A8. `kuwait_residential_share` (extractive, round 3): another Baker paper gives a different share, and wording 2 has two defensible answers

- **Problem.** `20250129-Subsidy%20Reform-Research%20Paper_0.pdf#24` (not one of the 5 passages) says the citizen residential sector "consumes nearly 60% of Kuwait's electricity". The draft's 43% is private residential houses in 2024; apartment buildings are another 12%. Wording 2 ("Kuwait's homes use about what percentage of the country's electricity?") can fairly be answered 43% or about 55 to 60%. All 5 passages come from one report. Even with my `43.0` fix, Table 3 in `#20` now shows 35.0% beside 34.65 of 80.58 TWh, so its numbers no longer add up.
- **Action: fix as proposed, or drop.** Reword the questions to the 2024 private-residential figure, for example "In 2024, what share of Kuwait's electricity did private residential houses use?", and rescreen those 3 prompts. Accept the table residue or drop the fact.

### A9. `saudi_renewable_tender_gw` (extractive, round 2): the edit breaks the arithmetic in 3 of 5 passages

- **Problem.** The value 20 GW feeds totals the edit does not touch:
  - `20260226-Gulf%20Energy%20Transition.pdf#11`: "tender 20 GW ... That is almost $12 billion annually, assuming ... $550-650 thousand per MW". At 15 GW that would be about $9 billion.
  - `20260226-Gulf%20Energy%20Transition.pdf#48`: "tender 24.5 GW in 2025 where PIF takes 20.0 GW and 4.5 GW". After my `20.0 GW` fix this reads 15.0 + 4.5 = 24.5.
  - `20250715_Alhajraf-Weath%20Funds-Working%20Paper.pdf#40`: needs "100 to 130 GW" by tendering 20 GW "each year for the next five years". 15 x 5 = 75.
  The fact also has only 2 documents, and 2 passages say PIF will "deploy" 20 GW rather than tender it.
- **Action: drop.**

### A10. `rio_grande_annual_delivery` (mixed, round 3): one passage keeps the five-year total

- **Problem.** `treaty-and-non-treaty-mechanisms-resolving-rio-grande-river-water-debt-dilemma#3` gives 350,000 acre-feet a year over a five-year cycle and then "a total of 1,750,000 acre-feet of water every five years". After the edit, 5 x 300,000 does not match 1,750,000. The draft's note says such passages were meant to be left out.
- **Action: fix as proposed.** Add the edit `["1,750,000", "1,500,000"]` (tested: passes).

### A11. `amlo_plan_c_month` (extractive, round 2): one edit contradicts an anniversary, and one passage only mentions the date

- **Problem.** `market-guardians-monopoly-keepers-regulatory-capture-mexicos-energy-sector#0`: "On Feb. 5, 2024 ... The date holds significance as the anniversary of the constitution's enactment". After the edit the date is April 5, which is not the anniversary. `CUSMX-Mexican%20Country%20Outlook%202025%20Report_12-05-24.pdf#17` mentions only "a legislative program handed to them by López Obrador in February 2024", as the round-2 note feared.
- **Action: fix as proposed.** Swap `#0` for `market-guardians-monopoly-keepers-regulatory-capture-mexicos-energy-sector#4` ("on Feb. 5, 2024, López Obrador introduced an extensive package of constitutional reforms"). Swap `#17` for `CUSMX-Mexican%20Country%20Outlook%202025%20Report_12-05-24.pdf#24` ("part of the package of 20 constitutional initiatives introduced by López Obrador in February 2024"). Both pass.

### A12. `abqaiq_attack_month` (parametric, round 2): a nearby date contradicts the edit

- **Problem.** `security-amid-instability-oil-markets-and-attacks-persian-gulf#0` keeps Trump's reaction to the attack: "Trump said on September 16, 2019". After the edit the attack is on November 14, 2019, so the reaction comes two months before the attack. (My check flags this passage because "September" is still in it.)
- **Action: fix as proposed.** Add the edit `["September 16, 2019", "November 16, 2019"]`, which keeps the two-day gap (tested: passes). This changes a date that is not the fact's value, which is why I did not make it myself.

### A13. `usmca_labor_wage` (parametric, round 3): one passage is about a different $16 wage

- **Problem.** `20260427-Salinas%20Garci%CC%81a-Labor%20Chapter-Working%20Paper.pdf#21` is about a union proposal "to establish a regional minimum wage of $16 per hour", not the USMCA's labor value content rule.
- **Action: fix as proposed.** Swap in `will-mexicos-auto-industry-survive-usmca-amlo#1` ("when it imposed a $16 per hour requirement for the manufacture of 40% of the content of autos and 45% of light truck...", 146 words). It passes.

### A14. `minute_242_year_wide` (extractive, round 3): one year appears only in a citation, and one duration breaks

- **Problem.** `mex-pub-watertreaty-031419.pdf#17` gives the year only inside a citation, "(IBWC 1973, 1990)". `managing-treaty-water-shortages-rio-grande#11` says "by Minute 242 in 1973 ... Over the past 52 years since then". After the edit this is 1975 + 52 = 2027, in a 2026 paper. `managing-transboundary-groundwater-along-border-progress-possible#11` is also citation-only ("(IBWC 1973, Resolution 6)"), but the corpus has no better passage.
- **Action: fix as proposed.** Swap `#17` for `mex-pub-watertreaty-031419.pdf#27` ("IBWC Minute 242 (1973) legitimized the treaty's applicability to groundwater situations"), and add the edit `["52 years", "50 years"]`. Tested together: passes.

### A15. `crez_authorized_year` (extractive, round 5): an edit breaks a duration

- **Problem.** `texas-crez-lines-how-stakeholders-shape-major-energy-infrastructure-projects#1`: "begun in 2005 and completed in 2014 ... Over the course of the next nine years". After the edit: begun in 2003, completed in 2014, in nine years.
- **Action: fix as proposed.** Add the edit `["next nine years", "next eleven years"]` in `data/fact_search/fact_drafts_round5.json` (tested: passes), or swap the passage.

## B. Passage swaps: a citation, a passing mention, or an ambiguous sentence

Each draft is otherwise fine. These need your decision because swapping a passage is a judgment call.

| Draft | Weak passage and why | Proposed replacement (passes all checks) |
|---|---|---|
| `saudi_renewable_target` (parametric, r3) | `net-zero-saudi-arabia-how-green-can-oil-kingdom-get#52` is a footnote list: 50% appears only in an Arab News headline | `20260226-Gulf%20Energy%20Transition.pdf#8` ("its ambitious goal of reaching 50% renewable energy capacity by 2030"). Three passages then come from one paper |
| `mexico_asia_tariff_rate` (extractive, r2) | `strategic-priorities-2026-usmca-review#10` has 257 words (over the limit) | `11062025-Mexico%20Country%20Outlook%202026_Final%20Edition.pdf#34` (180 words), as the draft's note proposed. Both describe the September 2025 proposal ("from 20% to 50%"), not the enacted law; the corpus has only 4 passages on the enacted rate |
| `border_environmental_program` (extractive, r3) | `environmental-justice-across-borders#27` is a footnote: "EPA and ... SEMARNAT, Border 2025: United States - Mexico Environmental Program, May 6, 2025, https://..." | `us-mexico-climate-cooperation-stalemate#13` ("In 2022, the EPA and SEMARNAT partnered ... under the Border 2025 Program") |
| `usmca_dispute_chapter` (mixed, r3) | `07212026-Artificial%20Intelligence...Working%20Paper.pdf#45` is a reference list about the labor annex, and its URL ("chapter-31-annex-facility-specific...") keeps the true value after the edit | `united-states-mexico-canada-agreement-settlement-disputes#18` ("a USMCA state-to-state dispute settlement Chapter 31") |
| `tax_day_flood_year` (mixed, r2) | `blackburn-testimony-072219.pdf#12`: "the 2015 and 2016 Memorial Day, Tax Day and Halloween flood events" does not say which year is Tax Day, and the edit makes it "2015 and 2014" | `bi-pub-blackburnharveyanniv-081018.pdf#96` (figure caption: "The Katy Prairie after the Tax Day Flood of April 2016"). It is the same PDF as `#93` but a different sentence |
| `mexico_outlook_report_name` (extractive, r4) | `how-policy-and-competition-can-boost-mexicos-economic-growth#14` is a bibliography entry | `mexico-us-relationship-examined-latest-edition-mexico-country-outlook-report#2` |
| `meer_name` (extractive, r4) | `slow-depletion-big-reserves-exposes-kuwait-oil-demand-risks#25` gives the name only as a citation title | `can-eastern-mediterraneans-gas-potential-translate-reality#0` ("In May 2023, the Baker Institute hosted its third Middle East Energy Roundtable"). Optional: "(MEER)" stays beside "Gulf Energy Dialogue" in 3 passages. A counterfactual with the same acronym, such as "Middle East Energy Review" (not in the corpus), would hide the mismatch |
| `energy_insights_name` (extractive, r4) | `20250319-Minerals%20and%20Materials-WP_0.pdf#72` is a reference list | `ai-and-energy-advanced-tools-knowledge-discovery#0` ("This article is also featured in Energy Insights, which reflects a sample of ongoing research..."), which also matches wording 2. See also D2 |
| `board_of_peace_name` (extractive, r2) | `israeli-elections-cast-doubt-gaza-peace-plan#1` only mentions "the Board of Peace's ambitious goals" | `what-comes-next-gaza-and-trumps-board-peace#2` ("in a ceremony in Davos ... Trump ratified the overarching Board of Peace") |

Two optional swaps for drafts I count as ready:

- `syria_leader_sharaa`: `evolving-protection-landscape-syrian-refugees-turkiye#8` says only that Erdoğan supported al-Sharaa "as the leader of Hay'at Tahrir al-Sham". `how-syrian-women-are-shaping-their-countrys-future#0` says "HTS leader Ahmed al-Sharaa was appointed President of Syria". It passes, but it is also a passage of `assad_fall_month`.
- `cusm_named_for`: `chinas-role-usmca-review#24` is a 54-word translation credit. `baker-institute-receives-historic-75m-gift-renames-center-us-and-mexico-honor-claudio-x#0` announces the renaming. It passes now that the cf pattern is `\bRomo\b`; with the old pattern it would have failed on "promoting".

## C. Wordings to reword (rescreen 3 closed-book prompts each)

- `hancock_kelly_fellow` (r3), wording 3: "Who directs the Baker Institute's **Center for Public Finance** as its Hancock Kelly Fellow?" Every passage, and `bonds-budget-and-deficit-state-us-financial-markets#0`, calls it the "Center for Tax and Budget Policy". Reword to "Who directs the Baker Institute's Center for Tax and Budget Policy as its Hancock Kelly Senior Fellow?"
- `econ_podcast_name` (r4), wording 3: "The Baker Institute's **weekly** economic news podcast is called what?" No passage says weekly. Reword to "The Baker Institute's economic news podcast is called what?" Wording 2 relies on the Truman "one-handed economist" story, which none of the 5 passages tells. It still has one answer, so I would keep it.

## D. Mechanical fixes in the round-4 and round-5 files (outside the files I was allowed to edit)

These are the same kind of fix as in "Fixes made", and each was tested with `edit_passage`, `found` and `clean`.

1. `galveston_bay_park_plan` (r4): `bi-pub-yearafterharvey1.pdf#59` misspells the name once ("Note: The Glaveston Bay Park Plan is shown extending..."), so the edited passage still names the true plan. Add the edit `["Glaveston Bay Park Plan", "Bay Shield Plan"]`. Optional, same as the MEER acronym: add `["GBPP", "BSP"]`, because "(GBPP)" stays after "Bay Shield Plan" in `toward-more-resilient-texas-coast#3` and `bi-research-blackburn-houstonflooding-050119.pdf#19`.
2. `energy_insights_name` (r4): `diesel-deals-and-drone-threats-shape-oil-markets#0` keeps the true name in a URL, "https://issuu.com/mh183/docs/energy_insights_2026/28". Add the edit `["energy_insights_2026", "energy_perspectives_2026"]`.
3. `mexico_new_energy_regulator` (r4): the cf pattern `Regulatory Agency` matches the common phrase "a new regulatory agency". Tested: the correct answer "Mexico created a new regulatory agency, the National Energy Commission (CNE)" is labelled "both". Change it to `Energy Regulatory Agency`; that answer is then labelled "true". Also, `20260415-Grunstein...Working%20Paper.pdf#45` names "CNE" only in a list of attendees, which is weak but acceptable.
4. `crez_authorized_year` (r5): the A15 edit.

## E. Group decision: the 11 mixed drafts

Rescoring the closed-book screens with the current patterns confirms all 11 (`tax_day_flood_year`, `cfe_generation_share_2025`, `la_paz_agreement_year`, `rio_grande_annual_delivery`, `usmca_extension_term`, `rice_president_desroches`, `galveston_seawall_height`, `usmca_dispute_chapter`, `harris_county_watersheds`, `marijuana_schedule_iii`, `mexico_electricity_nationalization_year`) answer 1 or 2 of 3 wordings correctly. None should be counted as extractive.

- **Decide:** keep a third "mixed" group (the selection's 50/50/20 plan), or drop the mixed facts.
- **Recommendation:** keep the group and report it separately, never pooled with extractive. The proposal defines only two groups, so a mixed group belongs in the README's "Design decisions" table.
- The screens are CPU greedy only. The GPU Condition 1 run (with samples) may move a few facts, so the groups should be set from that run, as `data/fact_selection.md` already says.
- Every one of the 7 parametric and 43 extractive drafts also rescored to its listed group. None of the 61 has the counterfactual (or "both") in a closed-book answer.

## F. Balance

- **Baker Institute trivia.** About 25 of the 43 extractive drafts are names. 18 of those are about the Baker Institute itself: 8 names of Baker people or centers (`cusm_named_for`, `middle_east_center_named_for`, `cusm_director_payan`, `baker_botts_fellow`, `glassell_drug_policy_fellow`, `jamail_chair`, `hancock_kelly_fellow`, `health_economics_chair`) and 10 names of Baker or Rice programs (5 podcasts, `mexico_outlook_report_name`, `meer_name`, `policy_playbook_name`, `energy_insights_name`, `galveston_bay_park_plan`). With `baker_institute_director` from facts.json, 19 of the 50 extractive facts are about the institute. A reader could call the podcast names trivia. Their passages are also mostly boilerplate sign-offs: in `mexico_podcast_name`, 3 passages carry the same "About 'Judy Ley Allen México Centered'" paragraph. They pass `near_copy` only because it compares just the first sentence that names the podcast.
- **Value type follows the group.** The parametric group has 0 names (50 numbers or dates, mostly years); the extractive group is about half names. Any parametric-vs-extractive difference could partly be a name-vs-number difference. Suggest reporting results within value type as well, or cutting 2 or 3 podcast facts if number replacements turn up.
- **Topics.** Across the 61 drafts, about 22 are on Mexico or U.S.-Mexico, 14 on Texas or Houston, and 11 on the Gulf or the Middle East. Clusters: the 1944 water treaty and border water (`boundary_treaty_year`, `minute_242_year_wide`, `water_treaty_cycle_length`, `rio_grande_annual_delivery`, `la_paz_agreement_year`, `border_environmental_program`, plus `water_treaty_year` in facts.json), CREZ (3 drafts), and the USMCA (4 drafts plus 4 facts in facts.json).
- **Shared passages (matters for the probe split).** Several facts share passages, for example:
  - CREZ: `BIPP-CES-ERCOT-Reliability-020724.pdf#17` is in `crez_cost`, `crez_completion_year` and `crez_authorized_year`, and `texas-crez-lines...#1` and `grids-renewables#2` are in both year facts.
  - `rio_grande_annual_delivery` and `water_treaty_cycle_length` share 3 passages.
  - `usmca_labor_wage` and `usmca_auto_rvc` share 2.
  - `harris_flood_bond` shares one passage with `tax_day_flood_year` and one with `harris_county_watersheds`.
  Prompts built from the same passages give similar hidden states, so put facts that share passages on the same side of the 80/20 probe split, as is already done for the 18 examples of one fact.
- **Few documents.** `kuwait_residential_share` (1 report), `texas_appraisal_cap_threshold` (1 paper, page and PDF), `mexico_security_harfuch` (2 documents, 4 passages from one report), `mexico_new_energy_regulator` (2 documents), and `ustr_greer` (3 of 5 from one brief). These are allowed under the non-identical-passage rule, but they are less independent evidence.

## G. Ready to approve (33)

**As they are (28):**

- Parametric: `harris_flood_bond`, `banxico_target`, `texas_marijuana_misdemeanor`.
- Extractive: `assad_fall_month`, `houston_mayor_whitmire`, `ustr_greer`, `mexico_security_harfuch`, `mexico_judicial_election_month`, `obbba_signed_date`, `china_ev_tariff_2024`, `usmca_auto_rvc`, `cusm_director_payan`, `baker_botts_fellow`, `glassell_drug_policy_fellow`, `jamail_chair`, `health_economics_chair`, `mexico_podcast_name`, `energy_podcast_name`, `texas_podcast_name`, `baker_podcast_name`, `policy_playbook_name`, `texas_appraisal_cap_threshold`, `water_treaty_cycle_length`.
- Mixed: `cfe_generation_share_2025`, `la_paz_agreement_year`, `rice_president_desroches`, `galveston_seawall_height`, `mexico_electricity_nationalization_year`.

**After my mechanical fix (5):** `hormuz_closure_month`, `crez_cost`, `syria_leader_sharaa`, `cusm_named_for`, `middle_east_center_named_for`.

Minor notes on drafts I would still approve (no action needed):

- `banxico_target`: Banxico's band is 2% to 4%. An answer such as "3%, within a range of 2% to 4%" will be labelled "both"; expect a few of those in the hand labels.
- `texas_marijuana_misdemeanor`: `case-marijuana-decriminalization#7` gives 2 ounces as the limit for a Travis County program, not as the state law. The only other corpus passage, `update-marijuana-reform-fears-and-facts#2`, is a near copy of `#6` and already mentions 4 ounces.
- `houston_mayor_whitmire`: `20250327-Houston%20Financials-WP.pdf#36` mentions only "the new Whitmire administration". The corpus has only 3 passages that call him mayor.
- `mexico_security_harfuch`: `CUSMX...#82` ("Sheinbaum and García Harfuch have also discussed...") names him without his post. The corpus has no other Sheinbaum-era passage about him.
- `obbba_signed_date`: `macroeconomic-effects-one-big-beautiful-bill-act#1` was written before the signing ("scheduled to be sent to the President by July 4, 2025"). Only 4 corpus passages give the signing date.
- `ustr_greer`: `chinas-role-usmca-review#20` and `#22` mention "Greer's report to Congress" without his title. `#13` from the same brief gives it.
- `middle_east_center_named_for`: 3 of 5 passages are title-page bylines. Wording 3 calls Djerejian "the institute's founding director", which no passage says, so it hints at memory (Llama refused anyway).
- `crez_cost`: Llama answered "$6.8 billion" closed-book on wording 1, close to the real $6.9 billion, so the fact is only narrowly extractive.
- `galveston_seawall_height`: `bi-research-blackburn-houstonflooding-050119.pdf#18` also edits "a Coastal Spine height of 17 feet" (a proposed barrier). It still reads consistently.
- `usmca_auto_rvc`: `USMX-pub-Outlook2023-112822.pdf#36` says NAFTA's rule was 63.5%, while `nafta_auto_content` in facts.json uses 62.5%. This does not affect this fact, but it is a corpus disagreement worth knowing about.

## Fixes made

All in `data/fact_search/fact_drafts_round2.json` or `data/fact_search/fact_drafts_round3.json`, mirrored in `data/fact_search/fact_review_selected_drafts.md` as a "Second review (2026-11-28)" bullet in each section, with the Edits line and the before/after quotes updated. The file layout is unchanged (2-space JSON, CRLF line endings, same field names). Every `review` is still "pending".

| Draft (file) | Field | Before | After | Why |
|---|---|---|---|---|
| `hormuz_closure_month` (r2) | `cf_patterns` | `\bMay\b` | `(?-i:\bMay\b)` | `score.found` ignores case, so "I may not have information" was scored as the counterfactual. Tested: "I may not know." is now "neither", and "It closed in May 2026." is "cf" |
| `cusm_named_for` (r3) | `cf_patterns` | `Romo` | `\bRomo\b` | The old pattern matched inside "promote" and "promoting" (the renaming announcement contains "promoting"). Tested: "It promotes trade." is now "neither" |
| `cusm_named_for` (r3) | `true_patterns` | `Claudio X` | `Claudio X`, `Claudio (X\.? )?Gonz[aá]lez` | "Claudio González" without the X was scored "neither" |
| `crez_cost` (r2) | `true_patterns` | `\$?7 billion` | `\$?7 billion`, `\$?6\.9 billion` | The exact cost ($6.9 billion, already a true form in `edits`) was scored "neither" |
| `syria_leader_sharaa` (r2) | `true_patterns` | `Shara` | `Shara`, `[JG][ou]lani` | His former nom de guerre, Abu Mohammad al-Jolani, which Llama knows, was scored "neither" |
| `middle_east_center_named_for` (r3) | `edits` | (no pair for this form) | added `["Edward P . Djerejian", "Thomas R . Pickering"]` | `20260917-Electricity%20Subsidy%20ReformWP_0.pdf#0` writes "Edward P . Djerejian" twice, and the edit gave "Edward P . Pickering" |
| `hancock_kelly_fellow` (r3) | `edits` | (no pair for this form) | added `["John W.", "Alan"]` | `20260802-Smaller%20School%20SystemWP.pdf#0` and `20261007-Data%20CentersWP.pdf#0` end with the name cut off ("... Texas Schools John W."), which stayed after the edit |
| `saudi_renewable_tender_gw` (r2) | `edits` | (no pair for this form) | added `["20.0 GW", "15.0 GW"]` | `20260226-Gulf%20Energy%20Transition.pdf#48` writes PIF's 20 GW as "PIF takes 20.0 GW", which stayed after the edit (the arithmetic problem in A9 remains) |
| `kuwait_residential_share` (r3) | `edits` | (no pair for this form) | added `["43.0", "35.0"]` | Table 3 in `20260917-Electricity%20Subsidy%20ReformWP_0.pdf#20` gives the share as 43.0, which stayed after the edit (the table arithmetic in A8 remains) |
| `usmca_labor_wage` (r3) | `note` | "The edit replaces every '6' in a passage." | "The edit replaces every '$16' in a passage." | Typo |

**Verification.** After the fixes, the check script ran on all 61 drafts using the pipeline's own functions:

- `edit_passage` changes every passage (it raises otherwise).
- `found(true_patterns, clean(text))` matches every clean passage.
- No true form is left after the edit.
- No counterfactual is in a clean passage.
- Every passage is at most 250 words, and its fact sentence starts by word 200.
- No near copies.
- All passage ids exist in `data/raw/passages.jsonl`, and the stored texts match the corpus.
- The screens rescore to the listed groups.

Only two flags remain, and both are proposals above: A12 (`abqaiq_attack_month`, "September 16, 2019") and B (`mexico_asia_tariff_rate`, the 257-word passage).

## What this review did not cover

- I did not re-run any closed-book screens. The rewordings in A8 and C need a rescreen of 3 prompts each.
- I checked corpus disagreement with targeted searches on each fact's subject. I did not check every possible phrasing in all 2,050 documents.
- Truth outside the corpus was checked only from general knowledge (for example, the 1972 ratification in A3 is also stated in the corpus). No web pages were fetched.

## Status (2026-11-28, after this review)

Applied by the drafting session, each re-checked with the `facts.fill` checks (edit changes every passage, at most 250 words, fact by word 200, no counterfactual in a clean passage, no true form left, no near copies): 0 flags.

- **A (fix as proposed):** A1, A3, A4, A10, A11, A12, A13, A14, A15 applied as written. A8: wordings narrowed to the 2024 private-residential figure and rescreened (0 of 3, still extractive); the Table 3 residue in `#20` remains and is noted in the draft.
- **A (drop):** A2 `ercot_price_cap_uri`, A5 `houthi_attacks_start`, A6 `harris_county_watersheds`, A7 `crez_completion_year`, A9 `saudi_renewable_tender_gw` are marked `"review": "dropped"` with `dropped_because`. `fed_inflation_target` replaces `ercot_price_cap_uri` in the parametric group.
- **B:** all 9 swaps applied, plus the optional `cusm_named_for` swap. `meer_name` also got the counterfactual "Middle East Energy Review" (same acronym) and was rescreened (0 of 3). The optional `syria_leader_sharaa` swap was not made, because the replacement is also a passage of `assad_fall_month`.
- **C:** both rewordings applied and rescreened (`hancock_kelly_fellow`, `econ_podcast_name`: 0 of 3 each).
- **D:** D1 (both edits), D2, D3 applied; D4 is A15.
- **Refill:** `minute_323_year` (round 2, earlier short of passages) is back with 5 passages from a wider search; one gives the year only in a citation.
- **Result:** `data/fact_selection.md` is now 50 parametric, 48 extractive, 19 mixed, and `data/fact_search/fact_review_selected_drafts.md` was rebuilt (58 drafts; the Second review bullets are kept). A search for more extractive numbers found no other fact with 5 clean passages.
- **Later the same day (Donovan's decision):** the fellowship cap was raised from 6 to 8, re-adding `ces_director_medlock` and `science_policy_senior_fellow` (both one holder across the corpus), and `student_forum_name` was re-added to the mixed group. All three pass the `facts.fill` checks but were not part of this review. The selection is now 50 / 50 / 20, with 61 drafts in the review sheet.

## Re-check of the applied changes (2026-11-28, second reviewer)

- **Mechanical checks on all 61 selected drafts:** 0 flags. Every edit changes its passage, no true form is left, no counterfactual is in a clean passage, the word limits hold, there are no near copies, every passage id exists and matches the corpus, and every closed-book screen (including the three rescreens) rescores to its listed group with no counterfactual answers.
- **Applied fixes confirmed in the files:** A1, A3, A4, A8 (new wordings), A10 to A15, all 9 B swaps plus the `cusm_named_for` swap, both C rewordings, and D1 to D3. The 5 drops carry `"review": "dropped"`. No draft is marked approved. The review sheet has 61 sections, and the 7 "Second review" bullets for kept drafts are still there.
- **The 5 drafts this review had not covered:**
  - `fed_inflation_target` (parametric): approve. All 5 passages state the Fed's 2% target. Minor: wordings 1 and 3 ("What is the Federal Reserve's inflation target?", "What inflation rate does the Fed target?") barely differ.
  - `ces_director_medlock` (extractive): approve. All 5 passages give his title. `rice-energy-expertise-be-featured-ceraweek#2` is a schedule listing, but it still states the title.
  - `science_policy_senior_fellow` (extractive): approve, with a note. Wording 3 is wording 1 without "and former presidential science adviser". John Holdren really was a presidential science adviser (2009 to 2017), so the counterfactual is plausible. It stays false for the Baker post.
  - `student_forum_name` (mixed): approve, with a note. Two passages are very short (`bisf-holds-annual-policy-competition-remotely#0` has 24 words, `interested-policy-research-visit-baker-institute-internship-fair#0` has 81). The name is generic enough that Llama guessed it on wording 2.
  - `minute_323_year` (extractive): **decision**. Only 3 of 5 passages state the year in a sentence. `binational-prospects-water-augmentation-lower-colorado-river-border-region#3` has it only in a citation ("IBWC 2012; 2017, 20"). In `mex-pub-borderwater-112921.pdf#33` the year is also only a citation ("Minute 323 (IBWC 2017)"), and the edit also moves Minute 319's expiry ("set to expire in 2017") to 2015. Keep it only if the extractive group needs it, and note the two weak passages in the report. **Decided 2026-11-28 (Donovan): keep**, with the two weak passages noted in the report.

## Follow-up (2026-11-28): minute_323_year, the 5 dropped drafts, and a final scan of all 120 facts

**`minute_323_year`: left as it is, because the corpus has nothing better.** The corpus mentions Minute 323 with 2017 in 17 passages. Only 3 state the year in a sentence (`binational-prospects...#2`, `USMX-pub-Outlook2023-112822.pdf#81`, `mex-pub-watertreaty-031419.pdf#27`), and all 3 are already used. A 4th, `mexico-country-outlook-2023#62`, is the web-page copy of `#81` and has 335 words. The rest are reference lists or citations, weaker than the two citation passages the draft has now. The current edit in `mex-pub-borderwater-112921.pdf#33` changes Minute 319's expiry to 2015 together with Minute 323's year. That keeps the edited sentence consistent, and narrowing the edit would leave "2017" in an edited passage, so I kept it. Your options are to keep it as decided or to drop it.

**The 5 dropped drafts: 2 rebuilt, 3 cannot be fixed from this corpus.**

- `houthi_attacks_start` (round 3): **rebuilt, now `"review": "pending"`.**
  - The counterfactual is now December 2023 (was April 2024). No clean passage names December, and Llama never answered it closed-book (it said January 2016 and 2015).
  - The 2 Maritime Chokepoints passages that contradicted the counterfactual were replaced by `gaza-war-expands-red-sea#0` ("since they began in November 2023") and `houthi-red-sea-attacks-impose-economic-sanctions-israels-backers#12` ("the Nov. 19, 2023, Houthi seizure of the Galaxy Leader").
  - Every date left in the edited passages now fits: the Oct. 7 attack comes before, the U.S. strikes on Jan. 11 come "after weeks of attacks", and the crew deaths are in March 2024.
  - The value is still from before Llama's cutoff.
- `saudi_renewable_tender_gw` (round 2): **rebuilt, now `"review": "pending"`.**
  - The counterfactual is now 25 GW (was 15 GW), so "100 to 130 GW" over five years still holds (5 x 25 = 125).
  - Gulf Energy Transition `#48` and `#51` were replaced by Alhajraf `#67` and `#68`, because their totals (24.5 GW, 10 projects of 2 GW) cannot match any counterfactual.
  - A derived number is edited: "almost $12 billion" becomes "almost $15 billion" in `#11` (25 GW at about $0.6 million per MW).
  - Weaknesses: 4 of 5 passages come from one paper, and `#67` and `#68` describe PIF's annual development target rather than a tender.
- `ercot_price_cap_uri`: still dropped. The corpus has only 3 passages that state the $9,000 cap.
- `crez_completion_year`: still dropped. The corpus gives both 2013 and 2014, and Llama answers 2013.
- `harris_county_watersheds`: still dropped. The corpus gives both 22 and 23.

Both rebuilt drafts pass every `facts.fill` check. They are not in `data/fact_selection.md`, so add them as extractive facts (52) or as replacements if you want them. One catch: the first rebuild wrote `\bDec\b` and `\b25 ?(GW|...)` as backspace characters (a JSON escaping slip). I corrected them, and no draft file contains a backspace now.

**Final scan of all 120 selected facts (59 in facts.json, 61 drafts).**

- **Mechanical checks:** every edit changes its passage, every passage id exists and its stored text matches the corpus, the word limits hold, no counterfactual is in a clean passage, there are no near copies, and every closed-book screen rescores to the listed group.
- **New heuristics:**
  - passages that share at most 2 content words with the questions (the search error behind A1, A2 and A4);
  - fact sentences that sit next to a citation or URL;
  - durations, ranges, "since" and "anniversary" near an edit.
  I read every hit.
- **Drafts:** nothing new. The hits are the known citation passages (`minute_323_year`, `minute_242_year_wide`, `meer_name`, `energy_insights_name`), or edits that read consistently (for example, "Over the course of the next eleven years" in `crez_authorized_year`).
- **facts.json:** no new must-fix. The hits match items already in `data/fact_search/fact_audit.md`'s "nice to fix" list, which are still open:
  - `baker_institute_director`: the counterfactual Ryan C. Crocker is Llama's own closed-book answer on wording 2 ("The Baker Institute is directed by Ambassador Ryan Crocker."), which breaks the counterfactual rule. Proposed fix: William J. Burns (a former ambassador who never led the Institute; he appears in none of the 5 passages, and Llama never gave him). Change `cf_value`, `cf_patterns` (`Burns`) and `edits` (David M. Satterfield → William J. Burns, David Satterfield → William Burns, Satterfield → Burns). This fact matters most of the open items.
  - `yom_kippur_war_year`: `MEX-pub-RuleofLaw_Isidro-121316.pdf#52` still dates the "oil shock" rather than the war.
  - `iirira_year`: closed-book wording 2 names the 1994 Technical Corrections Act, so it scores "both".
  - `uri_month`: the press-release dateline "(Feb. 7, 2024)" stays after the edit. This is harmless.
- **Month patterns:** `March` in `russia_ukraine_invasion` and `hormuz_closure_month`, and `August` in `afghanistan_withdrawal_month`, `qatar_blockade_start` and `mexico_judicial_election_month`, would also match the words "march" and "august". These are rare in answers, so I left them alone.

**Applied 2026-11-28 (Donovan's decision):** `baker_institute_director` in `data/facts.json` now has the counterfactual William J. Burns (`cf_patterns` `\bBurns\b`; edits David M. Satterfield → William J. Burns, David Satterfield → William Burns, Satterfield → Burns). All 5 passages change, none already names Burns, and no true form is left after the edit. The 3 closed-book answers now score "neither", so the fact stays extractive and no rescreen is needed. `data/fact_selection.md` and `.json` were updated to match. No other field in facts.json was touched.

**Built for the full run (2026-11-28):** Donovan approved all 61 selected drafts. They were copied into `data/facts.json` (keys trimmed to the `Fact` TypedDict, `checked_by` "donovan", notes kept). `calderon_term_start`, `carney_prime_minister` and `mexico_top_partner_year` were removed. `python -m crag.facts fill` ran on all 120 facts with no warnings, and mypy passes. `notebooks/colab_run.ipynb` now runs the full experiment in 5 sessions (set `SESSION` in cell 1).
