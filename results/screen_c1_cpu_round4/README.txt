Closed-book screen (Condition 1, greedy only, no samples) of the 15 round-4 drafts in
data/fact_search/fact_drafts_round4.json, run on the laptop CPU on 2026-11-26 with the 192-token cap and the
pinned chat date. Command: python -m crag.screen_drafts data/fact_search/fact_drafts_round4.json results/screen_c1_cpu_round4
The first run stopped after 25 rows when the session ended; the same command resumed it and skipped the saved rows.
Result: 13 drafts correct for none of the 3 wordings (extractive), 0 for all 3, 2 for 1 or 2 (mixed).
Extractive: mexico_podcast_name, energy_podcast_name, econ_podcast_name, texas_podcast_name, baker_podcast_name,
mexico_outlook_report_name, meer_name, policy_playbook_name, energy_insights_name, galveston_bay_park_plan,
texas_appraisal_cap_threshold, crez_completion_year, mexico_new_energy_regulator.
Mixed: sspeed_center_name (2 of 3), student_forum_name (1 of 3).
