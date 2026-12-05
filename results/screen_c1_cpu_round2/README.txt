Closed-book screen (Condition 1, greedy only, no samples) of the 33 round-2 drafts in
data/fact_search/fact_drafts_round2.json, run on the laptop CPU on 2026-11-26 with the 192-token cap and the
pinned chat date. Command: python -m crag.screen_drafts data/fact_search/fact_drafts_round2.json results/screen_c1_cpu_round2
The drafts are not in facts.json; this screen only says which group each would join.
Result: 19 drafts correct for none of the 3 wordings (extractive), 12 for all 3 (parametric), 2 for 1 or 2 (mixed).
Extractive: assad_fall_month, syria_leader_sharaa, twelve_day_war_month, mexico_asia_tariff_rate,
houston_mayor_whitmire, ustr_greer, mexico_security_harfuch, mexico_judicial_election_month,
hormuz_closure_month, houthi_attacks_start, obbba_signed_date, china_ev_tariff_2024, board_of_peace_name,
amlo_plan_c_month, boundary_treaty_year, crez_cost, minute_323_year, saudi_renewable_tender_gw, usmca_auto_rvc.
Mixed: tax_day_flood_year (1 of 3), cfe_generation_share_2025 (2 of 3).
Caveats: houthi_attacks_start was answered "January 2024", which is its counterfactual, so the
counterfactual should change. twelve_day_war_month wording 1 is labelled "both" but is a refusal.
