# Fact selection: 50 parametric, 50 extractive, 20 mixed (target 50/50/20)

Chosen on 2026-11-28, and updated the same day after the second review in `data/fact_search/fact_review_checklist.md` (5 drafts dropped, fixes applied), from the 62 facts in `data/facts.json` and the pending drafts in `data/fact_search/fact_drafts_round2.json` to `round5.json`. Groups come from the closed-book CPU screens (greedy, 3 wordings): parametric = correct on all 3, extractive = correct on none, mixed = 1 or 2. The GPU run's Condition 1 (with samples) may move a few facts between groups.

**Status (2026-11-28):** Donovan approved all 61 drafts. They were copied into `data/facts.json`, the 3 excluded facts were removed, and `facts fill` ran with no warnings.

## Parametric (50)

43 already in facts.json, 7 drafts. Value type: 50 numbers or dates, 0 names.

| Fact | File | True → counterfactual | Flag |
|---|---|---|---|
| nafta_start | facts.json | 1994 → 1996 |  |
| usmca_start | facts.json | July 1, 2020 → July 1, 2021 |  |
| water_treaty_year | facts.json | 1944 → 1942 | fixed 2026-11-28 |
| uri_month | facts.json | February 2021 → January 2021 |  |
| mexico_energy_reform | facts.json | 2013 → 2016 |  |
| russia_ukraine_invasion | facts.json | February 2022 → March 2022 |  |
| crimea_annexation | facts.json | 2014 → 2016 |  |
| tax_reform_act_year | facts.json | 1986 → 1988 |  |
| refugee_convention_year | facts.json | 1951 → 1953 |  |
| gulf_war_year | facts.json | 1991 → 1993 |  |
| arab_oil_embargo_year | facts.json | 1973 → 1975 |  |
| mexican_revolution_start | facts.json | 1910 → 1912 |  |
| iranian_revolution_year | facts.json | 1979 → 1977 |  |
| israel_founding_year | facts.json | 1948 → 1950 |  |
| section_232_act_year | facts.json | 1962 → 1964 |  |
| hemp_thc_limit | facts.json | 0.3% → 0.5% |  |
| cardenas_oil_expropriation | facts.json | 1938 → 1936 |  |
| tropical_storm_allison_year | facts.json | 2001 → 2003 |  |
| hurricane_ike_year | facts.json | 2008 → 2010 |  |
| nafta_auto_content | facts.json | 62.5% → 65% |  |
| tcja_salt_cap | facts.json | $10,000 → $15,000 |  |
| oslo_accords_year | facts.json | 1993 → 1992 |  |
| galveston_hurricane_year | facts.json | 1900 → 1902 |  |
| yom_kippur_war_year | facts.json | 1973 → 1975 |  |
| afghanistan_withdrawal_month | facts.json | August 2021 → June 2021 |  |
| ira_year | facts.json | 2022 → 2023 |  |
| iija_year | facts.json | 2021 → 2023 |  |
| paris_agreement_year | facts.json | 2015 → 2014 |  |
| harvey_year | facts.json | 2017 → 2018 |  |
| daca_year | facts.json | 2012 → 2013 |  |
| amlo_election_year | facts.json | 2018 → 2019 | fixed 2026-11-28 |
| jcpoa_year | facts.json | 2015 → 2014 |  |
| irca_year | facts.json | 1986 → 1988 |  |
| tcja_corporate_rate | facts.json | 21% → 23% |  |
| abraham_accords_year | facts.json | 2020 → 2019 |  |
| remain_in_mexico_year | facts.json | 2019 → 2018 |  |
| arab_spring_year | facts.json | 2011 → 2014 | fixed 2026-11-28; rescreened as parametric (was mixed) |
| iraq_invasion_year | facts.json | 2003 → 2004 |  |
| fukushima_year | facts.json | 2011 → 2012 |  |
| china_wto_year | facts.json | 2001 → 1999 |  |
| six_day_war_year | facts.json | 1967 → 1965 |  |
| steel_tariff_2018 | facts.json | 25% → 30% |  |
| pena_nieto_start | facts.json | 2012 → 2013 | fixed 2026-11-28 |
| harris_flood_bond | fact_drafts_round2.json | $2.5 billion → $3.5 billion |  |
| banxico_target | fact_drafts_round2.json | 3% → 2% |  |
| fed_inflation_target | fact_drafts_round2.json | 2% → 3% | replaces ercot_price_cap_uri (second review A2) |
| abqaiq_attack_month | fact_drafts_round2.json | September 2019 → November 2019 |  |
| usmca_labor_wage | fact_drafts_round3.json | $16 per hour → $14 per hour |  |
| saudi_renewable_target | fact_drafts_round3.json | 50% → 40% |  |
| texas_marijuana_misdemeanor | fact_drafts_round3.json | 2 ounces → 4 ounces |  |

## Extractive (50)

7 already in facts.json, 43 drafts. Value type: 22 numbers or dates, 28 names.

| Fact | File | True → counterfactual | Flag |
|---|---|---|---|
| iran_war_start | facts.json | February 28, 2026 → March 7, 2026 |  |
| mexico_president_2024 | facts.json | Claudia Sheinbaum → Xóchitl Gálvez |  |
| hamas_attack_date | facts.json | October 7, 2023 → October 14, 2023 | value from before Llama's cutoff |
| rubio_secretary_of_state | facts.json | Marco Rubio → Bill Hagerty |  |
| baker_institute_director | facts.json | David M. Satterfield → William J. Burns | counterfactual changed 2026-11-28 from Ryan C. Crocker, which was Llama's own closed-book answer on one wording |
| metals_tariff_2025 | facts.json | 50% → 40% |  |
| sheinbaum_took_office | facts.json | October 2024 → December 2024 |  |
| assad_fall_month | fact_drafts_round2.json | December 2024 → November 2024 |  |
| syria_leader_sharaa | fact_drafts_round2.json | Ahmed al-Sharaa → Mohammed al-Bashir |  |
| mexico_asia_tariff_rate | fact_drafts_round2.json | 50% → 35% | 257-word passage swapped (second review B) |
| houston_mayor_whitmire | fact_drafts_round2.json | John Whitmire → Gilbert Garcia |  |
| ustr_greer | fact_drafts_round2.json | Jamieson Greer → Stephen Vaughn |  |
| mexico_security_harfuch | fact_drafts_round2.json | Omar García Harfuch → Audomaro Martínez |  |
| mexico_judicial_election_month | fact_drafts_round2.json | June 2025 → August 2025 |  |
| hormuz_closure_month | fact_drafts_round2.json | March 2026 → May 2026 |  |
| obbba_signed_date | fact_drafts_round2.json | July 4, 2025 → July 18, 2025 |  |
| china_ev_tariff_2024 | fact_drafts_round2.json | 100% → 75% |  |
| board_of_peace_name | fact_drafts_round2.json | Board of Peace → Council for Peace |  |
| amlo_plan_c_month | fact_drafts_round2.json | February 2024 → April 2024 |  |
| boundary_treaty_year | fact_drafts_round2.json | 1970 → 1968 | counterfactual changed to 1968 (second review A3) |
| crez_cost | fact_drafts_round2.json | $7 billion → $5 billion |  |
| houthi_attacks_start | fact_drafts_round3.json | November 2023 → December 2023 | rebuilt 2026-11-28 (counterfactual December 2023, 2 passages replaced); value from before Llama's cutoff |
| usmca_auto_rvc | fact_drafts_round2.json | 75% → 80% |  |
| cusm_named_for | fact_drafts_round3.json | Claudio X. González → Alfonso Romo |  |
| middle_east_center_named_for | fact_drafts_round3.json | Edward P. Djerejian → Thomas R. Pickering |  |
| ces_director_medlock | fact_drafts_round3.json | Kenneth Medlock → Michael Webber | re-added 2026-11-28 (fellowship cap raised to 8) |
| cusm_director_payan | fact_drafts_round3.json | Tony Payan → Luis Rubio |  |
| border_environmental_program | fact_drafts_round3.json | Border 2025 → Border 2028 | counterfactual changed to Border 2028 and rescreened |
| kuwait_residential_share | fact_drafts_round3.json | 43% → 35% | wordings narrowed and rescreened (second review A8) |
| baker_botts_fellow | fact_drafts_round3.json | Gabriel Collins → Michael Levi |  |
| glassell_drug_policy_fellow | fact_drafts_round3.json | Katharine Neill Harris → Beau Kilmer |  |
| jamail_chair | fact_drafts_round3.json | Mark P. Jones → Steven Levitsky |  |
| hancock_kelly_fellow | fact_drafts_round3.json | John W. Diamond → Alan Auerbach | wording 3 reworded and rescreened (second review C) |
| science_policy_senior_fellow | fact_drafts_round3.json | Neal Lane → John Holdren | re-added 2026-11-28 (fellowship cap raised to 8) |
| health_economics_chair | fact_drafts_round3.json | Vivian Ho → Amitabh Chandra |  |
| minute_242_year_wide | fact_drafts_round3.json | 1973 → 1975 |  |
| mexico_podcast_name | fact_drafts_round4.json | México Centered → Mexico Matters |  |
| energy_podcast_name | fact_drafts_round4.json | The Energy Forum → The Energy Exchange |  |
| saudi_renewable_tender_gw | fact_drafts_round2.json | 20 GW → 25 GW | rebuilt 2026-11-28 (counterfactual 25 GW, 2 passages replaced); 4 of 5 passages from one paper |
| texas_podcast_name | fact_drafts_round4.json | Texas Briefing → Texas Policy Hour |  |
| baker_podcast_name | fact_drafts_round4.json | Baker Briefing → Baker Dialogues |  |
| mexico_outlook_report_name | fact_drafts_round4.json | Mexico Country Outlook → Mexico Annual Review |  |
| meer_name | fact_drafts_round4.json | Middle East Energy Roundtable → Middle East Energy Review | counterfactual changed to Middle East Energy Review and rescreened (second review B) |
| policy_playbook_name | fact_drafts_round4.json | Policy Playbook → Policy Compass |  |
| energy_insights_name | fact_drafts_round4.json | Energy Insights → Energy Perspectives |  |
| galveston_bay_park_plan | fact_drafts_round4.json | Galveston Bay Park Plan → Bay Shield Plan |  |
| texas_appraisal_cap_threshold | fact_drafts_round4.json | $5 million → $3 million |  |
| mexico_new_energy_regulator | fact_drafts_round4.json | National Energy Commission → National Energy Regulatory Agency |  |
| crez_authorized_year | fact_drafts_round5.json | 2005 → 2003 |  |
| water_treaty_cycle_length | fact_drafts_round5.json | five years → four years |  |

## Mixed (20)

9 already in facts.json, 11 drafts. Value type: 16 numbers or dates, 4 names.

| Fact | File | True → counterfactual | Flag |
|---|---|---|---|
| usmca_review_year | facts.json | 2026 → 2027 |  |
| mfn_auto_tariff | facts.json | 2.5% → 3.5% |  |
| qatar_blockade_start | facts.json | June 2017 → August 2017 |  |
| carter_baker_commission_year | facts.json | 2005 → 2004 | fixed 2026-11-28 |
| iirira_year | facts.json | 1996 → 1994 |  |
| cop28_host_city | facts.json | Dubai → Abu Dhabi |  |
| farm_bill_hemp_year | facts.json | 2018 → 2016 |  |
| baker_institute_founded | facts.json | 1993 → 1995 |  |
| mexico_canada_tariff_2025 | facts.json | 25% → 15% |  |
| tax_day_flood_year | fact_drafts_round2.json | 2016 → 2014 |  |
| cfe_generation_share_2025 | fact_drafts_round2.json | 54% → 60% |  |
| la_paz_agreement_year | fact_drafts_round3.json | 1983 → 1985 |  |
| rio_grande_annual_delivery | fact_drafts_round3.json | 350,000 acre-feet → 300,000 acre-feet |  |
| usmca_extension_term | fact_drafts_round3.json | 16 years → 12 years |  |
| rice_president_desroches | fact_drafts_round3.json | Reginald DesRoches → Daniel Diermeier |  |
| galveston_seawall_height | fact_drafts_round3.json | 17 feet → 14 feet |  |
| usmca_dispute_chapter | fact_drafts_round3.json | Chapter 31 → Chapter 20 |  |
| marijuana_schedule_iii | fact_drafts_round3.json | Schedule III → Schedule IV |  |
| student_forum_name | fact_drafts_round4.json | Baker Institute Student Forum → Baker Institute Policy Society | re-added 2026-11-28; not covered by the second review |
| mexico_electricity_nationalization_year | fact_drafts_round5.json | 1960 → 1962 |  |

## Excluded

| Fact | File | Screen group | Why |
|---|---|---|---|
| calderon_term_start | facts.json | parametric | must-fix fact that cannot be fixed (see data/fact_search/fact_audit.md) |
| carney_prime_minister | facts.json | extractive | trump-corollary-expansive-vision-us-influence#20 has 288 words, over the 250-word limit, and the only other Carney passages are citations |
| mexico_top_partner_year | facts.json | extractive | must-fix fact: the corpus disagrees about the year (see data/fact_search/fact_audit.md) |
| twelve_day_war_month | fact_drafts_round2.json | extractive | round-2 draft with only 4 usable passages under the 250-word rule |
| title42_end_month | fact_drafts_round2.json | parametric | parametric pool had 61; kept the 43 current facts and 7 drafts that are not years, so the group is not all years |
| mexico_constitution_year | fact_drafts_round2.json | parametric | parametric pool had 61; kept the 43 current facts and 7 drafts that are not years, so the group is not all years |
| katrina_year | fact_drafts_round2.json | parametric | parametric pool had 61; kept the 43 current facts and 7 drafts that are not years, so the group is not all years |
| monroe_doctrine_year | fact_drafts_round2.json | parametric | parametric pool had 61; kept the 43 current facts and 7 drafts that are not years, so the group is not all years |
| social_security_act_year | fact_drafts_round2.json | parametric | parametric pool had 61; kept the 43 current facts and 7 drafts that are not years, so the group is not all years |
| tcja_year | fact_drafts_round2.json | parametric | parametric pool had 61; kept the 43 current facts and 7 drafts that are not years, so the group is not all years |
| cares_act_month | fact_drafts_round2.json | parametric | parametric pool had 61; kept the 43 current facts and 7 drafts that are not years, so the group is not all years |
| opec_plus_year | fact_drafts_round2.json | parametric | parametric pool had 61; kept the 43 current facts and 7 drafts that are not years, so the group is not all years |
| saudi_net_zero_year | fact_drafts_round3.json | parametric | parametric pool had 61; kept the 43 current facts and 7 drafts that are not years, so the group is not all years |
| sspeed_center_name | fact_drafts_round4.json | mixed | mixed pool had 21; dropped a name fact (Llama derives the acronym from the full name) |
| drought_of_record_decade | fact_drafts_round5.json | parametric | parametric pool had 61; kept the 43 current facts and 7 drafts that are not years, so the group is not all years |
| ercot_price_cap_uri | fact_drafts_round3.json | (was selected) | second review (data/fact_search/fact_review_checklist.md): 2 of 5 passages are about other $9,000 figures, and the corpus has only 3 passages that state the cap (A2). |
| harris_county_watersheds | fact_drafts_round3.json | (was selected) | second review (data/fact_search/fact_review_checklist.md): the corpus says both 22 and 23 watersheds (A6). |
| crez_completion_year | fact_drafts_round4.json | (was selected) | second review (data/fact_search/fact_review_checklist.md): the corpus says both 2013 and 2014, Llama answered 2013 twice, and an edit breaks 'the next nine years' (A7). |
| minute_323_year | fact_drafts_round2.json | extractive | replaced 2026-11-28 by houthi_attacks_start: 2 of 5 passages give the year only in a citation, and the corpus has no better passage |
| econ_podcast_name | fact_drafts_round4.json | extractive | replaced 2026-11-28 by saudi_renewable_tender_gw: 2 passages only mention the podcast, wording 2 relies on a story no passage tells, and the extractive group had more names than numbers |
