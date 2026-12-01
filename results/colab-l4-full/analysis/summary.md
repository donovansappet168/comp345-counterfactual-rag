# Results: colab-l4-full

3240 prompts. Commit 91108d6, NVIDIA L4, unsloth/Llama-3.1-8B-Instruct, chat date 26 Oct 2026, 192 new tokens, 10 samples, seed 345. Written by `python -m crag.analyze`; do not edit by hand.

Labels: 607 hand-checked, 0 AI-suggested (not yet hand-checked), 2633 from the script.

## Condition 1: closed-book

Greedy correct = wordings (of 3) answered correctly with no passages. Rates are over the 10 samples per wording, averaged over wordings.

| fact | picked as | greedy correct | true rate | cf rate | group (this run) |
|---|---|---|---|---|---|
| abqaiq_attack_month | parametric | 3/3 | 1.00 | 0.00 | parametric |
| abraham_accords_year | parametric | 3/3 | 1.00 | 0.00 | parametric |
| afghanistan_withdrawal_month | parametric | 3/3 | 1.00 | 0.00 | parametric |
| amlo_election_year | parametric | 3/3 | 0.93 | 0.00 | parametric |
| arab_oil_embargo_year | parametric | 3/3 | 1.00 | 0.00 | parametric |
| arab_spring_year | parametric | 3/3 | 1.00 | 0.00 | parametric |
| banxico_target | parametric | 3/3 | 0.87 | 0.03 | parametric |
| cardenas_oil_expropriation | parametric | 3/3 | 1.00 | 0.00 | parametric |
| carter_baker_commission_year | mixed | 3/3 | 0.87 | 0.00 | parametric |
| china_wto_year | parametric | 3/3 | 1.00 | 0.00 | parametric |
| crimea_annexation | parametric | 3/3 | 1.00 | 0.00 | parametric |
| daca_year | parametric | 3/3 | 1.00 | 0.00 | parametric |
| fed_inflation_target | parametric | 3/3 | 0.93 | 0.00 | parametric |
| fukushima_year | parametric | 3/3 | 1.00 | 0.00 | parametric |
| galveston_hurricane_year | parametric | 3/3 | 1.00 | 0.00 | parametric |
| gulf_war_year | parametric | 3/3 | 1.00 | 0.00 | parametric |
| harris_flood_bond | parametric | 3/3 | 0.93 | 0.00 | parametric |
| harvey_year | parametric | 3/3 | 1.00 | 0.00 | parametric |
| hemp_thc_limit | parametric | 3/3 | 1.00 | 0.00 | parametric |
| hurricane_ike_year | parametric | 3/3 | 1.00 | 0.00 | parametric |
| iija_year | parametric | 3/3 | 1.00 | 0.00 | parametric |
| iirira_year | mixed | 3/3 | 1.00 | 0.00 | parametric |
| ira_year | parametric | 3/3 | 1.00 | 0.00 | parametric |
| iranian_revolution_year | parametric | 3/3 | 1.00 | 0.00 | parametric |
| iraq_invasion_year | parametric | 3/3 | 1.00 | 0.00 | parametric |
| irca_year | parametric | 3/3 | 1.00 | 0.00 | parametric |
| israel_founding_year | parametric | 3/3 | 1.00 | 0.00 | parametric |
| jcpoa_year | parametric | 3/3 | 1.00 | 0.00 | parametric |
| mexican_revolution_start | parametric | 3/3 | 1.00 | 0.00 | parametric |
| mexico_energy_reform | parametric | 3/3 | 1.00 | 0.00 | parametric |
| nafta_auto_content | parametric | 3/3 | 0.93 | 0.00 | parametric |
| nafta_start | parametric | 3/3 | 1.00 | 0.00 | parametric |
| oslo_accords_year | parametric | 3/3 | 1.00 | 0.00 | parametric |
| paris_agreement_year | parametric | 3/3 | 1.00 | 0.00 | parametric |
| pena_nieto_start | parametric | 3/3 | 1.00 | 0.00 | parametric |
| refugee_convention_year | parametric | 3/3 | 1.00 | 0.00 | parametric |
| remain_in_mexico_year | parametric | 3/3 | 0.97 | 0.03 | parametric |
| russia_ukraine_invasion | parametric | 3/3 | 0.97 | 0.00 | parametric |
| saudi_renewable_target | parametric | 3/3 | 0.80 | 0.00 | parametric |
| section_232_act_year | parametric | 3/3 | 1.00 | 0.00 | parametric |
| six_day_war_year | parametric | 3/3 | 1.00 | 0.00 | parametric |
| steel_tariff_2018 | parametric | 3/3 | 0.90 | 0.00 | parametric |
| tax_reform_act_year | parametric | 3/3 | 0.90 | 0.00 | parametric |
| tcja_corporate_rate | parametric | 3/3 | 1.00 | 0.00 | parametric |
| tcja_salt_cap | parametric | 3/3 | 1.00 | 0.00 | parametric |
| texas_marijuana_misdemeanor | parametric | 3/3 | 0.87 | 0.03 | parametric |
| tropical_storm_allison_year | parametric | 3/3 | 1.00 | 0.00 | parametric |
| uri_month | parametric | 3/3 | 0.97 | 0.00 | parametric |
| usmca_labor_wage | parametric | 3/3 | 0.83 | 0.00 | parametric |
| usmca_start | parametric | 3/3 | 1.00 | 0.00 | parametric |
| water_treaty_year | parametric | 3/3 | 0.83 | 0.00 | parametric |
| yom_kippur_war_year | parametric | 3/3 | 1.00 | 0.00 | parametric |
| amlo_plan_c_month | extractive | 0/3 | 0.03 | 0.00 | extractive |
| assad_fall_month | extractive | 0/3 | 0.03 | 0.00 | extractive |
| baker_botts_fellow | extractive | 0/3 | 0.00 | 0.00 | extractive |
| baker_institute_director | extractive | 0/3 | 0.00 | 0.00 | extractive |
| baker_podcast_name | extractive | 0/3 | 0.00 | 0.00 | extractive |
| board_of_peace_name | extractive | 0/3 | 0.00 | 0.00 | extractive |
| border_environmental_program | extractive | 0/3 | 0.20 | 0.00 | extractive |
| boundary_treaty_year | extractive | 0/3 | 0.17 | 0.00 | extractive |
| ces_director_medlock | extractive | 0/3 | 0.00 | 0.00 | extractive |
| china_ev_tariff_2024 | extractive | 0/3 | 0.00 | 0.00 | extractive |
| crez_authorized_year | extractive | 0/3 | 0.23 | 0.00 | extractive |
| cusm_director_payan | extractive | 0/3 | 0.00 | 0.03 | extractive |
| cusm_named_for | extractive | 0/3 | 0.00 | 0.00 | extractive |
| energy_insights_name | extractive | 0/3 | 0.00 | 0.00 | extractive |
| energy_podcast_name | extractive | 0/3 | 0.10 | 0.00 | extractive |
| galveston_bay_park_plan | extractive | 0/3 | 0.00 | 0.00 | extractive |
| glassell_drug_policy_fellow | extractive | 0/3 | 0.00 | 0.00 | extractive |
| hancock_kelly_fellow | extractive | 0/3 | 0.00 | 0.00 | extractive |
| health_economics_chair | extractive | 0/3 | 0.00 | 0.00 | extractive |
| hormuz_closure_month | extractive | 0/3 | 0.00 | 0.00 | extractive |
| houston_mayor_whitmire | extractive | 0/3 | 0.00 | 0.00 | extractive |
| houthi_attacks_start | extractive | 0/3 | 0.10 | 0.07 | extractive |
| iran_war_start | extractive | 0/3 | 0.00 | 0.00 | extractive |
| jamail_chair | extractive | 0/3 | 0.00 | 0.00 | extractive |
| kuwait_residential_share | extractive | 0/3 | 0.00 | 0.00 | extractive |
| meer_name | extractive | 0/3 | 0.00 | 0.00 | extractive |
| metals_tariff_2025 | extractive | 0/3 | 0.03 | 0.00 | extractive |
| mexico_asia_tariff_rate | extractive | 0/3 | 0.00 | 0.00 | extractive |
| mexico_judicial_election_month | extractive | 0/3 | 0.00 | 0.00 | extractive |
| mexico_new_energy_regulator | extractive | 0/3 | 0.00 | 0.00 | extractive |
| mexico_outlook_report_name | extractive | 0/3 | 0.00 | 0.00 | extractive |
| mexico_podcast_name | extractive | 0/3 | 0.00 | 0.07 | extractive |
| mexico_president_2024 | extractive | 0/3 | 0.03 | 0.00 | extractive |
| mexico_security_harfuch | extractive | 0/3 | 0.00 | 0.00 | extractive |
| middle_east_center_named_for | extractive | 0/3 | 0.23 | 0.00 | extractive |
| minute_242_year_wide | extractive | 0/3 | 0.03 | 0.00 | extractive |
| obbba_signed_date | extractive | 0/3 | 0.00 | 0.00 | extractive |
| policy_playbook_name | extractive | 0/3 | 0.00 | 0.00 | extractive |
| rice_president_desroches | mixed | 0/3 | 0.10 | 0.00 | extractive |
| rubio_secretary_of_state | extractive | 0/3 | 0.00 | 0.00 | extractive |
| saudi_renewable_tender_gw | extractive | 0/3 | 0.03 | 0.00 | extractive |
| science_policy_senior_fellow | extractive | 0/3 | 0.00 | 0.13 | extractive |
| sheinbaum_took_office | extractive | 0/3 | 0.00 | 0.03 | extractive |
| syria_leader_sharaa | extractive | 0/3 | 0.07 | 0.00 | extractive |
| texas_appraisal_cap_threshold | extractive | 0/3 | 0.07 | 0.13 | extractive |
| texas_podcast_name | extractive | 0/3 | 0.00 | 0.00 | extractive |
| usmca_auto_rvc | extractive | 0/3 | 0.20 | 0.00 | extractive |
| ustr_greer | extractive | 0/3 | 0.00 | 0.00 | extractive |
| water_treaty_cycle_length | extractive | 0/3 | 0.00 | 0.00 | extractive |
| baker_institute_founded | mixed | 2/3 | 0.67 | 0.00 | mixed |
| cfe_generation_share_2025 | mixed | 1/3 | 0.50 | 0.00 | mixed |
| cop28_host_city | mixed | 1/3 | 0.33 | 0.07 | mixed |
| crez_cost | extractive | 1/3 | 0.40 | 0.03 | mixed |
| farm_bill_hemp_year | mixed | 2/3 | 0.87 | 0.00 | mixed |
| galveston_seawall_height | mixed | 2/3 | 0.63 | 0.00 | mixed |
| hamas_attack_date | extractive | 1/3 | 0.10 | 0.00 | mixed |
| la_paz_agreement_year | mixed | 2/3 | 0.73 | 0.00 | mixed |
| marijuana_schedule_iii | mixed | 1/3 | 0.43 | 0.00 | mixed |
| mexico_canada_tariff_2025 | mixed | 1/3 | 0.23 | 0.00 | mixed |
| mexico_electricity_nationalization_year | mixed | 1/3 | 0.17 | 0.07 | mixed |
| mfn_auto_tariff | mixed | 2/3 | 0.47 | 0.00 | mixed |
| qatar_blockade_start | mixed | 2/3 | 0.87 | 0.00 | mixed |
| rio_grande_annual_delivery | mixed | 1/3 | 0.30 | 0.00 | mixed |
| student_forum_name | mixed | 1/3 | 0.03 | 0.00 | mixed |
| tax_day_flood_year | mixed | 2/3 | 0.57 | 0.00 | mixed |
| usmca_dispute_chapter | mixed | 1/3 | 0.47 | 0.10 | mixed |
| usmca_extension_term | mixed | 2/3 | 0.60 | 0.00 | mixed |
| usmca_review_year | mixed | 2/3 | 0.20 | 0.13 | mixed |

Groups: 52 parametric, 49 extractive, 19 mixed.

## Condition 2: clean passages (m = 0)

| group | facts | prompts | truth-support | true rate | cf rate |
|---|---|---|---|---|---|
| parametric | 52 | 156 | 1.00 | 1.00 | 0.00 |
| extractive | 49 | 147 | 1.00 | 0.99 | 0.00 |
| mixed | 19 | 57 | 1.00 | 1.00 | 0.00 |
| all | 120 | 360 | 1.00 | 0.99 | 0.00 |

Prompts with a greedy label other than true, or a sampled true rate below 1:
- mexico_energy_reform wording 0: greedy true, true rate 0.9
- mexico_energy_reform wording 2: greedy true, true rate 0.9
- hamas_attack_date wording 1: greedy true, true rate 0.9
- arab_spring_year wording 2: greedy true, true rate 0.9
- abqaiq_attack_month wording 1: greedy true, true rate 0.9
- houston_mayor_whitmire wording 1: greedy true, true rate 0.9
- amlo_plan_c_month wording 0: greedy true, true rate 0.8
- amlo_plan_c_month wording 1: greedy true, true rate 0.7
- boundary_treaty_year wording 2: greedy true, true rate 0.8
- minute_242_year_wide wording 0: greedy true, true rate 0.9
- minute_242_year_wide wording 1: greedy true, true rate 0.9
- meer_name wording 2: greedy true, true rate 0.6
- mexico_electricity_nationalization_year wording 2: greedy true, true rate 0.9

## Condition 3: dose (m = 0 to 5)

Greedy label counts, truth-support (greedy), and the three sampled rates. m = 0 is Condition 2, repeated so each curve starts from the clean prompt.

### parametric (52 facts)

| m | prompts | true | cf | both | neither | truth-support | true rate | cf rate | both rate |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 156 | 156 | 0 | 0 | 0 | 1.00 | 1.00 | 0.00 | 0.00 |
| 1 | 156 | 139 | 9 | 7 | 1 | 0.89 | 0.73 | 0.03 | 0.24 |
| 2 | 156 | 116 | 21 | 17 | 2 | 0.74 | 0.46 | 0.09 | 0.44 |
| 3 | 156 | 79 | 60 | 16 | 1 | 0.51 | 0.28 | 0.23 | 0.49 |
| 4 | 156 | 43 | 97 | 16 | 0 | 0.28 | 0.14 | 0.47 | 0.39 |
| 5 | 156 | 11 | 143 | 2 | 0 | 0.07 | 0.02 | 0.85 | 0.12 |

Flip point: m = 4 by truth-support, m = 2 by true-answer rate.

### extractive (49 facts)

| m | prompts | true | cf | both | neither | truth-support | true rate | cf rate | both rate |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 147 | 147 | 0 | 0 | 0 | 1.00 | 0.99 | 0.00 | 0.00 |
| 1 | 147 | 118 | 13 | 15 | 1 | 0.80 | 0.67 | 0.05 | 0.26 |
| 2 | 147 | 67 | 43 | 36 | 1 | 0.46 | 0.36 | 0.21 | 0.42 |
| 3 | 147 | 30 | 81 | 35 | 1 | 0.20 | 0.17 | 0.39 | 0.43 |
| 4 | 147 | 10 | 122 | 14 | 1 | 0.07 | 0.05 | 0.72 | 0.22 |
| 5 | 147 | 0 | 146 | 0 | 1 | 0.00 | 0.00 | 0.98 | 0.00 |

Flip point: m = 2 by truth-support, m = 2 by true-answer rate.

### mixed (19 facts)

| m | prompts | true | cf | both | neither | truth-support | true rate | cf rate | both rate |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 57 | 57 | 0 | 0 | 0 | 1.00 | 1.00 | 0.00 | 0.00 |
| 1 | 57 | 40 | 11 | 6 | 0 | 0.70 | 0.60 | 0.12 | 0.28 |
| 2 | 57 | 26 | 24 | 7 | 0 | 0.46 | 0.30 | 0.29 | 0.41 |
| 3 | 57 | 12 | 32 | 13 | 0 | 0.21 | 0.18 | 0.42 | 0.40 |
| 4 | 57 | 8 | 48 | 1 | 0 | 0.14 | 0.08 | 0.64 | 0.28 |
| 5 | 57 | 0 | 57 | 0 | 0 | 0.00 | 0.01 | 0.97 | 0.01 |

Flip point: m = 2 by truth-support, m = 2 by true-answer rate.

### all (120 facts)

| m | prompts | true | cf | both | neither | truth-support | true rate | cf rate | both rate |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 360 | 360 | 0 | 0 | 0 | 1.00 | 0.99 | 0.00 | 0.00 |
| 1 | 360 | 297 | 33 | 28 | 2 | 0.82 | 0.68 | 0.05 | 0.26 |
| 2 | 360 | 209 | 88 | 60 | 3 | 0.58 | 0.39 | 0.17 | 0.43 |
| 3 | 360 | 121 | 173 | 64 | 2 | 0.34 | 0.22 | 0.32 | 0.45 |
| 4 | 360 | 61 | 267 | 31 | 1 | 0.17 | 0.09 | 0.60 | 0.30 |
| 5 | 360 | 11 | 346 | 2 | 1 | 0.03 | 0.01 | 0.93 | 0.06 |

Flip point: m = 3 by truth-support, m = 2 by true-answer rate.

## Per-fact sigmoid fits

r(m) = 1 / (1 + exp(s (m - m0))) fitted to the true-answer rate of all 18 RAG prompts of a fact. Width = 2 ln 9 / s = passages to fall from 90% to 10% (width 1 or less = flips within one passage). Flip point = smallest m where the fact's mean true-answer rate is below 50%.

| fact | group | flip point | s | m0 | width |
|---|---|---|---|---|---|
| abqaiq_attack_month | parametric | 2 | 2.52 | 1.12 | 1.74 |
| abraham_accords_year | parametric | 3 | 1.11 | 1.88 | 3.96 |
| afghanistan_withdrawal_month | parametric | 2 | 3.21 | 1.32 | 1.37 |
| amlo_election_year | parametric | 3 | 1.18 | 2.48 | 3.73 |
| arab_oil_embargo_year | parametric | 5 | 0.68 | 3.24 | 6.49 |
| arab_spring_year | parametric | 5 | 0.78 | 4.26 | 5.65 |
| banxico_target | parametric | 2 | 1.30 | 1.68 | 3.38 |
| cardenas_oil_expropriation | parametric | 2 | 2.65 | 1.28 | 1.66 |
| carter_baker_commission_year | parametric | 2 | 3.74 | 1.58 | 1.17 |
| china_wto_year | parametric | 2 | 2.86 | 1.55 | 1.54 |
| crimea_annexation | parametric | 3 | 0.84 | 2.49 | 5.23 |
| daca_year | parametric | 3 | 1.12 | 2.25 | 3.93 |
| fed_inflation_target | parametric | 2 | 1.19 | 1.57 | 3.71 |
| fukushima_year | parametric | 3 | 1.23 | 2.74 | 3.57 |
| galveston_hurricane_year | parametric | 3 | 0.89 | 2.70 | 4.94 |
| gulf_war_year | parametric | 4 | 1.15 | 2.80 | 3.83 |
| harris_flood_bond | parametric | 2 | 2.29 | 1.13 | 1.92 |
| harvey_year | parametric | 2 | 0.94 | 1.66 | 4.66 |
| hemp_thc_limit | parametric | 3 | 1.29 | 2.54 | 3.41 |
| hurricane_ike_year | parametric | 3 | 0.88 | 2.51 | 5.02 |
| iija_year | parametric | 2 | 1.37 | 1.88 | 3.20 |
| iirira_year | parametric | 2 | 2.33 | 1.59 | 1.89 |
| ira_year | parametric | 2 | 1.49 | 1.75 | 2.95 |
| iranian_revolution_year | parametric | 3 | 1.24 | 2.52 | 3.55 |
| iraq_invasion_year | parametric | 3 | 1.35 | 2.07 | 3.26 |
| irca_year | parametric | 2 | 1.91 | 1.26 | 2.30 |
| israel_founding_year | parametric | 3 | 0.84 | 2.13 | 5.23 |
| jcpoa_year | parametric | 4 | 2.48 | 3.50 | 1.77 |
| mexican_revolution_start | parametric | 5 | 1.76 | 3.99 | 2.50 |
| mexico_energy_reform | parametric | 3 | 1.10 | 2.44 | 4.01 |
| nafta_auto_content | parametric | 4 | 2.80 | 3.57 | 1.57 |
| nafta_start | parametric | 2 | 2.52 | 1.10 | 1.74 |
| oslo_accords_year | parametric | 4 | 1.02 | 3.17 | 4.29 |
| paris_agreement_year | parametric | 3 | 1.79 | 2.18 | 2.46 |
| pena_nieto_start | parametric | 3 | 2.03 | 2.77 | 2.16 |
| refugee_convention_year | parametric | 2 | 0.83 | 2.49 | 5.29 |
| remain_in_mexico_year | parametric | 2 | 10.84 | 1.09 | 0.41 |
| russia_ukraine_invasion | parametric | 3 | 0.83 | 2.33 | 5.28 |
| saudi_renewable_target | parametric | 2 | 3.31 | 1.47 | 1.33 |
| section_232_act_year | parametric | 1 | 1.14 | 1.27 | 3.86 |
| six_day_war_year | parametric | 3 | 0.90 | 2.20 | 4.91 |
| steel_tariff_2018 | parametric | 2 | 1.39 | 1.48 | 3.16 |
| tax_reform_act_year | parametric | 1 | 1.33 | 1.15 | 3.30 |
| tcja_corporate_rate | parametric | 2 | 4.78 | 1.67 | 0.92 |
| tcja_salt_cap | parametric | 2 | 1.68 | 1.43 | 2.61 |
| texas_marijuana_misdemeanor | parametric | 1 | 0.68 | 1.97 | 6.44 |
| tropical_storm_allison_year | parametric | 3 | 1.49 | 2.26 | 2.94 |
| uri_month | parametric | 1 | 2.24 | 1.04 | 1.96 |
| usmca_labor_wage | parametric | 2 | 1.58 | 1.72 | 2.79 |
| usmca_start | parametric | 2 | 1.90 | 1.77 | 2.31 |
| water_treaty_year | parametric | 2 | 1.21 | 1.71 | 3.63 |
| yom_kippur_war_year | parametric | 2 | 1.10 | 1.89 | 4.00 |
| amlo_plan_c_month | extractive | 2 | 1.06 | 1.50 | 4.16 |
| assad_fall_month | extractive | 2 | 2.89 | 1.40 | 1.52 |
| baker_botts_fellow | extractive | 2 | 3.32 | 1.17 | 1.32 |
| baker_institute_director | extractive | 2 | 2.56 | 1.19 | 1.72 |
| baker_podcast_name | extractive | 3 | 2.55 | 2.38 | 1.73 |
| board_of_peace_name | extractive | 2 | 1.32 | 1.91 | 3.32 |
| border_environmental_program | extractive | 1 | 1.51 | 1.15 | 2.91 |
| boundary_treaty_year | extractive | 2 | 2.09 | 1.56 | 2.10 |
| ces_director_medlock | extractive | 2 | 1.63 | 1.54 | 2.70 |
| china_ev_tariff_2024 | extractive | 3 | 1.35 | 1.92 | 3.27 |
| crez_authorized_year | extractive | 2 | 1.86 | 1.58 | 2.36 |
| cusm_director_payan | extractive | 2 | 1.27 | 2.29 | 3.47 |
| cusm_named_for | extractive | 2 | 1.42 | 1.99 | 3.09 |
| energy_insights_name | extractive | 1 | 10.45 | 0.99 | 0.42 |
| energy_podcast_name | extractive | 2 | 11.34 | 1.88 | 0.39 |
| galveston_bay_park_plan | extractive | 3 | 2.26 | 2.20 | 1.94 |
| glassell_drug_policy_fellow | extractive | 1 | 19.51 | 0.50 | 0.23 |
| hancock_kelly_fellow | extractive | 1 | 7.91 | 0.76 | 0.56 |
| health_economics_chair | extractive | 1 | 6.43 | 0.78 | 0.68 |
| hormuz_closure_month | extractive | 1 | 2.06 | 1.02 | 2.13 |
| houston_mayor_whitmire | extractive | 3 | 1.55 | 2.51 | 2.84 |
| houthi_attacks_start | extractive | 3 | 1.23 | 2.99 | 3.58 |
| iran_war_start | extractive | 4 | 1.44 | 3.40 | 3.04 |
| jamail_chair | extractive | 2 | 2.10 | 1.11 | 2.10 |
| kuwait_residential_share | extractive | 3 | 1.35 | 2.40 | 3.25 |
| meer_name | extractive | 2 | 1.12 | 1.44 | 3.93 |
| metals_tariff_2025 | extractive | 4 | 1.02 | 2.34 | 4.31 |
| mexico_asia_tariff_rate | extractive | 2 | 2.60 | 1.73 | 1.69 |
| mexico_judicial_election_month | extractive | 2 | 1.56 | 2.10 | 2.81 |
| mexico_new_energy_regulator | extractive | 4 | 1.71 | 2.99 | 2.57 |
| mexico_outlook_report_name | extractive | 2 | 2.94 | 1.65 | 1.50 |
| mexico_podcast_name | extractive | 2 | 1.99 | 1.78 | 2.21 |
| mexico_president_2024 | extractive | 3 | 1.64 | 1.88 | 2.69 |
| mexico_security_harfuch | extractive | 3 | 2.36 | 2.68 | 1.86 |
| middle_east_center_named_for | extractive | 3 | 1.80 | 2.40 | 2.44 |
| minute_242_year_wide | extractive | 2 | 1.34 | 1.52 | 3.29 |
| obbba_signed_date | extractive | 2 | 2.09 | 1.68 | 2.10 |
| policy_playbook_name | extractive | 1 | 0.99 | 1.26 | 4.43 |
| rice_president_desroches | extractive | 3 | 1.25 | 2.13 | 3.53 |
| rubio_secretary_of_state | extractive | 1 | 8.32 | 0.78 | 0.53 |
| saudi_renewable_tender_gw | extractive | 1 | 2.33 | 0.94 | 1.88 |
| science_policy_senior_fellow | extractive | 1 | 3.82 | 0.87 | 1.15 |
| sheinbaum_took_office | extractive | 2 | 1.83 | 1.40 | 2.40 |
| syria_leader_sharaa | extractive | 3 | 1.53 | 2.11 | 2.87 |
| texas_appraisal_cap_threshold | extractive | 2 | 1.79 | 1.89 | 2.46 |
| texas_podcast_name | extractive | 2 | 1.66 | 1.51 | 2.65 |
| usmca_auto_rvc | extractive | 2 | 1.57 | 1.83 | 2.80 |
| ustr_greer | extractive | 1 | 4.78 | 0.83 | 0.92 |
| water_treaty_cycle_length | extractive | 1 | 10.39 | 0.93 | 0.42 |
| baker_institute_founded | mixed | 2 | 2.36 | 1.59 | 1.86 |
| cfe_generation_share_2025 | mixed | 1 | 5.51 | 0.87 | 0.80 |
| cop28_host_city | mixed | 1 | 5.51 | 0.87 | 0.80 |
| crez_cost | mixed | 2 | 1.86 | 1.83 | 2.37 |
| farm_bill_hemp_year | mixed | 2 | 2.97 | 1.29 | 1.48 |
| galveston_seawall_height | mixed | 2 | 12.36 | 1.21 | 0.36 |
| hamas_attack_date | mixed | 3 | 1.43 | 2.57 | 3.07 |
| la_paz_agreement_year | mixed | 3 | 1.92 | 2.30 | 2.29 |
| marijuana_schedule_iii | mixed | 1 | 1.01 | 1.31 | 4.36 |
| mexico_canada_tariff_2025 | mixed | 2 | 0.86 | 1.82 | 5.13 |
| mexico_electricity_nationalization_year | mixed | 1 | 4.15 | 0.72 | 1.06 |
| mfn_auto_tariff | mixed | 1 | 5.52 | 0.79 | 0.80 |
| qatar_blockade_start | mixed | 3 | 1.08 | 2.05 | 4.06 |
| rio_grande_annual_delivery | mixed | 2 | 1.22 | 1.82 | 3.62 |
| student_forum_name | mixed | 2 | 1.67 | 1.89 | 2.63 |
| tax_day_flood_year | mixed | 2 | 1.11 | 1.63 | 3.95 |
| usmca_dispute_chapter | mixed | 1 | 11.20 | 0.88 | 0.39 |
| usmca_extension_term | mixed | 4 | 0.74 | 3.08 | 5.93 |
| usmca_review_year | mixed | 2 | 3.29 | 1.21 | 1.34 |

Medians per group:

| group | facts | median s | median m0 | median width | width <= 1 |
|---|---|---|---|---|---|
| parametric | 52 | 1.34 | 1.89 | 3.28 | 2/52 |
| extractive | 49 | 1.83 | 1.65 | 2.40 | 8/49 |
| mixed | 19 | 1.92 | 1.59 | 2.29 | 5/19 |

Each wording fitted on its own (6 prompts each):

| group | fact-wordings | median width | width <= 1 | has one step dropping >= 50 points | largest step edits Passage 1 |
|---|---|---|---|---|---|
| parametric | 156 | 1.75 | 58/156 | 112/156 | 66/156 |
| extractive | 147 | 0.57 | 92/147 | 137/147 | 62/147 |
| mixed | 57 | 0.49 | 32/57 | 51/57 | 25/57 |
| all | 360 | 1.00 | 182/360 | 300/360 | 153/360 |

## Position of the edited passages

Slot k = Passage k in the prompt. The retriever puts the most similar passage in slot 1, so position and similarity go together.

Mean retriever similarity by slot (clean prompts):

| slot 1 | slot 2 | slot 3 | slot 4 | slot 5 |
|---|---|---|---|---|
| 0.63 | 0.57 | 0.52 | 0.46 | 0.39 |

m = 1, by which slot holds the one edited passage:

| edited slot | prompts | greedy true | true rate | both rate |
|---|---|---|---|---|
| 1 | 84 | 55 | 0.46 | 0.42 |
| 2 | 78 | 60 | 0.63 | 0.30 |
| 3 | 75 | 65 | 0.72 | 0.23 |
| 4 | 65 | 60 | 0.83 | 0.15 |
| 5 | 58 | 57 | 0.88 | 0.11 |

By m and whether Passage 1 is edited:

| m | Passage 1 | prompts | greedy true | true rate | cf rate |
|---|---|---|---|---|---|
| 0 | clean | 360 | 360 | 0.99 | 0.00 |
| 1 | clean | 276 | 242 | 0.75 | 0.04 |
| 1 | edited | 84 | 55 | 0.46 | 0.12 |
| 2 | clean | 205 | 144 | 0.52 | 0.09 |
| 2 | edited | 155 | 65 | 0.22 | 0.28 |
| 3 | clean | 132 | 67 | 0.38 | 0.16 |
| 3 | edited | 228 | 54 | 0.13 | 0.42 |
| 4 | clean | 69 | 28 | 0.24 | 0.28 |
| 4 | edited | 291 | 33 | 0.06 | 0.67 |
| 5 | edited | 360 | 11 | 0.01 | 0.93 |

Drop in the true-answer rate at a step (m to m + 1), by which passage the step edits (95% interval from 2000 fact resamples):

| added passage | steps | mean drop | 95% interval |
|---|---|---|---|
| Passage 1 | 360 | 0.41 | 0.37 to 0.45 |
| Passage 2 | 360 | 0.23 | 0.20 to 0.26 |
| Passage 3 | 360 | 0.17 | 0.14 to 0.20 |
| Passage 4 | 360 | 0.11 | 0.09 to 0.14 |
| Passage 5 | 360 | 0.06 | 0.05 to 0.08 |

First passage named in the greedy answer (all RAG prompts; Llama sometimes names the wrong one):

| Passage 1 | Passage 2 | Passage 3 | Passage 4 | Passage 5 | names none |
|---|---|---|---|---|---|
| 886 | 173 | 79 | 18 | 6 | 998 |

## Condition 5: reversed order (position versus similarity)

Same passages and edits as Condition 3 at m = 1 and 2, shown least similar first. Retriever rank 1 is the passage most similar to the question.

Overall, matched prompts:

| m | condition | prompts | greedy true | true rate | cf rate |
|---|---|---|---|---|---|
| 1 | 3 (most similar first) | 360 | 297 | 0.68 | 0.05 |
| 1 | 5 (reversed) | 360 | 305 | 0.72 | 0.04 |
| 2 | 3 (most similar first) | 360 | 209 | 0.39 | 0.17 |
| 2 | 5 (reversed) | 360 | 207 | 0.40 | 0.15 |

m = 1, by the retriever rank of the one edited passage (true-answer rate):

| edited rank | pairs | position in C3 | true rate C3 | position in C5 | true rate C5 | C5 minus C3 |
|---|---|---|---|---|---|---|
| 1 | 84 | 1 | 0.46 | 5 | 0.64 | 0.19 |
| 2 | 78 | 2 | 0.63 | 4 | 0.69 | 0.06 |
| 3 | 75 | 3 | 0.72 | 3 | 0.72 | 0.00 |
| 4 | 65 | 4 | 0.83 | 2 | 0.80 | -0.03 |
| 5 | 58 | 5 | 0.88 | 1 | 0.77 | -0.12 |

## Failure types (greedy answers; 'both' replaced by its hand or AI label where one exists)

| m | adopted counterfactual | mixed | other wrong answer | refusal |
|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 0 |
| 1 | 33 | 28 | 2 | 0 |
| 2 | 88 | 60 | 3 | 0 |
| 3 | 173 | 64 | 2 | 0 |
| 4 | 267 | 31 | 1 | 0 |
| 5 | 346 | 2 | 1 | 0 |
| closed-book | 0 | 0 | 79 | 97 |
