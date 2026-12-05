Closed-book screen (Condition 1, greedy only, no samples) of the 34 round-3 drafts in
data/fact_search/fact_drafts_round3.json, run on the laptop CPU on 2026-11-26 with the 192-token cap and the
pinned chat date. Command: python -m crag.screen_drafts data/fact_search/fact_drafts_round3.json results/screen_c1_cpu_round3
The drafts are not in facts.json; this screen only says which group each would join.
Result: 21 drafts correct for none of the 3 wordings (extractive), 5 for all 3 (parametric), 8 for 1 or 2 (mixed).
Extractive: houthi_attacks_start (fixed counterfactual, replaces the round-2 draft), cusm_named_for,
middle_east_center_named_for, ces_director_medlock, cusm_director_payan, border_environmental_program,
kuwait_residential_share, will_clayton_fellow, wallace_wilson_fellow, baker_botts_fellow,
glassell_drug_policy_fellow, energy_global_oil_fellow, jamail_chair, hancock_kelly_fellow,
science_policy_senior_fellow, health_economics_chair, brochstein_fellow, emmett_baker_fellow,
minute_242_year_wide, middle_east_fellow_ulrichsen, bonner_means_baker_fellow.
Parametric: usmca_labor_wage, saudi_renewable_target, saudi_net_zero_year, ercot_price_cap_uri, texas_marijuana_misdemeanor.
Mixed: la_paz_agreement_year, rio_grande_annual_delivery, usmca_extension_term, rice_president_desroches,
galveston_seawall_height, usmca_dispute_chapter, harris_county_watersheds, marijuana_schedule_iii.
Caveat: border_environmental_program was answered "Border 2030" (its counterfactual) on wording 2.

Rescreen, 2026-11-26 (rescreen_border_2028/): border_environmental_program got the counterfactual Border 2028
(Llama had guessed the old one, Border 2030). Same command with --facts border_environmental_program, into the
subfolder so the first screen's rows stay as they were. Result: 0 of 3 correct, all "neither" (Llama answered
Border 2020, Border 2030, and BECC/NADBank), so the draft is still extractive and the counterfactual is not Llama's guess.
Cap, same day: 9 of the 15 fellowship-holder drafts are now marked "dropped" in data/fact_search/fact_drafts_round3.json, so the
pending round-3 drafts screen as 12 extractive, 5 parametric, 8 mixed.
