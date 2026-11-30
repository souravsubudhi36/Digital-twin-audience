# Hybrid digital twins on Twin-2K-500: final report

*Can an LLM combined with a statistical model predict individual and segment-level purchase decisions better than either alone, and where does each approach fail?*

All numbers below are produced by `scripts/make_report.py` from saved predictions; nothing in this report is typed in by hand except the wording. Tables with 95% confidence intervals use 1,000 person-level bootstrap resamples.

## Summary in plain language

- **Personal survey data beats the "average shopper" model, modestly.** On new customers, the best statistical twin (S2) is right 75.6% of the time against 74.0% for the average-shopper model (+1.6 points, 95% CI +0.8 to +2.4). The same people agree with their own earlier answers only 84.1% of the time (83.9% across all 2,058), so the best twin reaches 89.9% of that human ceiling.
- **The LLM twin alone is worse than statistics** (72.2% vs 75.6% on known products), under-buys (predicted buy rate 0.38 vs 0.44 observed), makes people too similar, and changes about 1 answer in 4–5 when only the wording or product order of the prompt changes.
- **The LLM adds knowledge about products, not about people.** Every way of feeding the LLM's view of a *person* into the statistical model (H1 traits, H3 stacking, H4 prior, H5 blend) ties with the statistical model alone. The blend gives the LLM a weight of only 0.10 (vs 0.95 for statistics) on known products, and the LLM's implied person effects explain under 2% of real differences between people.
- **For brand-new products the hybrid wins.** Describing products with text embeddings and LLM-rated attributes (H2) is the only hybrid that beats the best single approach with statistical confidence: log loss 0.544 vs 0.559 for S3 (difference -0.0151, 95% CI [-0.0260, -0.0042]); accuracy 72.9% vs 71.9% (not significant, p = 0.156). On new products the blend also shifts weight to the LLM (0.40 vs 0.51).
- **Seeing a few real choices helps more than any LLM signal.** With 10 revealed decisions every good model reaches about 77.5%.
- **Cost.** All LLM work cost $25.40; the statistical models run on a laptop (one S3 fit ≈ 32 min).

![Best model of each family](report/fig1_headline.png)

## 1. Data and design

- **Dataset:** Twin-2K-500 (Toubia et al., 2025): 2,058 US adults, four survey waves. Waves 1–3 (minus holdout items) form each person's *persona*; the pricing study (40 grocery products, each shown at a random price of 0–2× its reference price) is the target; wave 4 repeats the pricing study and gives the human test-retest ceiling.
- **No leakage:** features and prompts use only waves 1–3 non-holdout answers (never `full_persona`, never wave 4, never a test person's pricing answers except the revealed items in regime B). Splits are by person; all tuning uses training persons; combiners use nested out-of-fold predictions. Automated tests check this (`tests/`).
- **Regimes:** **A** new person (survey only); **B** new person plus k = 5/10/20 revealed real decisions; **C** new person *and* new product (8 products held out per fold).
- **Persons:** statistical models are evaluated on all 2,058 persons (appendix); the comparison with LLM and hybrid twins uses a stratified sample of 300 persons (60 per fold, stratified on age × income), so every row in the main table is scored on exactly the same 300 persons.

| Family | Models |
|---|---|
| Baselines | B0 coin flip · B1 population buy rate · B2 average shopper (product + price) · B2s (+ product-specific price slopes) · B2w (+ person offset from revealed choices) |
| Statistical twins | S1 look-alikes (kNN residuals) · S2 gradient-boosted trees · S3 hierarchical Bayes (PyMC/NUTS) |
| LLM twins | L1 Claude Haiku 5.5 with the full persona, one product per call · L2 demographics only · released GPT-4.1 / 4.1-mini twins from the dataset |
| Hybrids | H1 LLM-rated traits → S2 · H2 product embeddings + LLM product attributes → S2 · H3 stacking · H4 LLM as S3 prior · H5 calibrated blend · H6 LLM explanations (not scored) |

## 2. Main results (300 persons, all models × regimes)

Normalized accuracy = accuracy ÷ the same persons' own wave-3 vs wave-4 agreement on the same rows.

| regime                       | family      | model                                     | accuracy             | normalized acc.      | log loss             | Brier                | AUC                  |
|:-----------------------------|:------------|:------------------------------------------|:---------------------|:---------------------|:---------------------|:---------------------|:---------------------|
| A · new person               | Baseline    | B0 coin flip                              | 0.500 [0.500, 0.500] | 0.595 [0.587, 0.603] | 0.693 [0.693, 0.693] | 0.250 [0.250, 0.250] | 0.500 [0.500, 0.500] |
| A · new person               | Baseline    | B1 population buy rate                    | 0.565 [0.545, 0.583] | 0.672 [0.651, 0.691] | 0.685 [0.680, 0.690] | 0.246 [0.243, 0.249] | 0.482 [0.461, 0.503] |
| A · new person               | Baseline    | B2 average shopper                        | 0.739 [0.728, 0.751] | 0.879 [0.867, 0.892] | 0.529 [0.515, 0.544] | 0.176 [0.170, 0.182] | 0.808 [0.796, 0.820] |
| A · new person               | Baseline    | B2s average shopper (product slopes)      | 0.740 [0.729, 0.751] | 0.880 [0.868, 0.892] | 0.525 [0.510, 0.540] | 0.175 [0.169, 0.181] | 0.812 [0.799, 0.824] |
| A · new person               | Statistical | S1 look-alikes (kNN)                      | 0.753 [0.742, 0.763] | 0.895 [0.882, 0.907] | 0.508 [0.494, 0.523] | 0.168 [0.162, 0.174] | 0.827 [0.815, 0.838] |
| A · new person               | Statistical | S2 gradient boosting                      | 0.756 [0.744, 0.767] | 0.899 [0.887, 0.911] | 0.499 [0.484, 0.514] | 0.165 [0.159, 0.171] | 0.832 [0.821, 0.844] |
| A · new person               | Statistical | S3 hierarchical Bayes                     | 0.754 [0.743, 0.765] | 0.897 [0.885, 0.908] | 0.507 [0.492, 0.521] | 0.168 [0.162, 0.174] | 0.827 [0.815, 0.839] |
| A · new person               | LLM         | L1 LLM twin (Haiku 5.5, full persona)     | 0.722 [0.710, 0.733] | 0.859 [0.846, 0.870] | 0.580 [0.560, 0.601] | 0.195 [0.187, 0.203] | 0.776 [0.764, 0.789] |
| A · new person               | LLM         | L2 LLM twin, demographics only            | 0.705 [0.693, 0.716] | 0.839 [0.825, 0.851] | 0.574 [0.558, 0.591] | 0.194 [0.188, 0.201] | 0.769 [0.756, 0.781] |
| A · new person               | LLM         | Released GPT-4.1 twin (JSON persona)      | 0.724 [0.711, 0.736] | 0.861 [0.847, 0.875] | 0.587 [0.575, 0.601] | 0.199 [0.194, 0.205] | 0.709 [0.692, 0.725] |
| A · new person               | LLM         | Released GPT-4.1-mini twin (main release) | 0.669 [0.657, 0.682] | 0.796 [0.781, 0.810] | 0.635 [0.626, 0.644] | 0.222 [0.217, 0.226] | 0.639 [0.621, 0.655] |
| A · new person               | Hybrid      | H1 S2 + LLM traits                        | 0.755 [0.744, 0.767] | 0.898 [0.886, 0.910] | 0.500 [0.485, 0.514] | 0.165 [0.159, 0.171] | 0.832 [0.822, 0.844] |
| A · new person               | Hybrid      | H2 S2 + product embeddings/attributes     | 0.756 [0.744, 0.767] | 0.899 [0.887, 0.911] | 0.499 [0.484, 0.513] | 0.165 [0.159, 0.171] | 0.833 [0.822, 0.843] |
| A · new person               | Hybrid      | H3 stacking (S2 + L1)                     | 0.754 [0.743, 0.765] | 0.897 [0.885, 0.908] | 0.504 [0.490, 0.518] | 0.167 [0.161, 0.172] | 0.829 [0.819, 0.840] |
| A · new person               | Hybrid      | H4 S3 with LLM prior                      | 0.753 [0.742, 0.764] | 0.895 [0.884, 0.907] | 0.508 [0.493, 0.522] | 0.168 [0.162, 0.174] | 0.826 [0.814, 0.838] |
| A · new person               | Hybrid      | H5 calibrated blend (S2 + L1)             | 0.756 [0.744, 0.767] | 0.899 [0.887, 0.911] | 0.499 [0.484, 0.514] | 0.165 [0.159, 0.171] | 0.832 [0.821, 0.843] |
| B · +5 choices               | Baseline    | B0 coin flip                              | 0.500 [0.500, 0.500] | 0.594 [0.587, 0.603] | 0.693 [0.693, 0.693] | 0.250 [0.250, 0.250] | 0.500 [0.500, 0.500] |
| B · +5 choices               | Baseline    | B1 population buy rate                    | 0.564 [0.545, 0.582] | 0.670 [0.648, 0.690] | 0.685 [0.680, 0.691] | 0.246 [0.244, 0.249] | 0.484 [0.463, 0.505] |
| B · +5 choices               | Baseline    | B2 average shopper                        | 0.739 [0.727, 0.750] | 0.878 [0.865, 0.891] | 0.530 [0.516, 0.544] | 0.177 [0.171, 0.183] | 0.807 [0.795, 0.819] |
| B · +5 choices               | Baseline    | B2w average shopper + person offset       | 0.758 [0.746, 0.769] | 0.900 [0.889, 0.913] | 0.497 [0.483, 0.512] | 0.164 [0.159, 0.170] | 0.835 [0.823, 0.846] |
| B · +5 choices               | Statistical | S1 look-alikes (kNN)                      | 0.765 [0.754, 0.776] | 0.910 [0.897, 0.922] | 0.490 [0.476, 0.506] | 0.161 [0.156, 0.167] | 0.841 [0.829, 0.852] |
| B · +5 choices               | Statistical | S2 gradient boosting                      | 0.766 [0.755, 0.778] | 0.911 [0.898, 0.923] | 0.484 [0.469, 0.499] | 0.159 [0.153, 0.165] | 0.844 [0.833, 0.855] |
| B · +5 choices               | Statistical | S3 hierarchical Bayes                     | 0.762 [0.750, 0.774] | 0.906 [0.893, 0.919] | 0.487 [0.472, 0.504] | 0.161 [0.155, 0.167] | 0.841 [0.830, 0.852] |
| B · +5 choices               | LLM         | L1 LLM twin (Haiku 5.5, full persona)     | 0.720 [0.708, 0.732] | 0.856 [0.843, 0.868] | 0.584 [0.563, 0.605] | 0.196 [0.189, 0.205] | 0.775 [0.762, 0.787] |
| B · +5 choices               | Hybrid      | H1 S2 + LLM traits                        | 0.765 [0.754, 0.776] | 0.909 [0.897, 0.922] | 0.484 [0.470, 0.500] | 0.159 [0.154, 0.166] | 0.844 [0.833, 0.854] |
| B · +5 choices               | Hybrid      | H3 stacking (S2 + L1)                     | 0.766 [0.755, 0.778] | 0.911 [0.898, 0.923] | 0.487 [0.473, 0.503] | 0.160 [0.155, 0.167] | 0.841 [0.830, 0.852] |
| B · +5 choices               | Hybrid      | H4 S3 with LLM prior                      | 0.763 [0.751, 0.775] | 0.907 [0.894, 0.919] | 0.488 [0.473, 0.504] | 0.161 [0.155, 0.167] | 0.841 [0.830, 0.852] |
| B · +5 choices               | Hybrid      | H5 calibrated blend (S2 + L1)             | 0.766 [0.755, 0.777] | 0.911 [0.898, 0.923] | 0.484 [0.469, 0.500] | 0.159 [0.153, 0.165] | 0.844 [0.833, 0.855] |
| B · +10 choices              | Baseline    | B0 coin flip                              | 0.500 [0.500, 0.500] | 0.595 [0.586, 0.604] | 0.693 [0.693, 0.693] | 0.250 [0.250, 0.250] | 0.500 [0.500, 0.500] |
| B · +10 choices              | Baseline    | B1 population buy rate                    | 0.563 [0.544, 0.582] | 0.670 [0.648, 0.691] | 0.685 [0.680, 0.691] | 0.246 [0.244, 0.249] | 0.482 [0.460, 0.504] |
| B · +10 choices              | Baseline    | B2 average shopper                        | 0.741 [0.730, 0.753] | 0.881 [0.868, 0.895] | 0.529 [0.514, 0.543] | 0.176 [0.170, 0.182] | 0.809 [0.797, 0.821] |
| B · +10 choices              | Baseline    | B2w average shopper + person offset       | 0.767 [0.755, 0.779] | 0.913 [0.901, 0.926] | 0.485 [0.470, 0.500] | 0.159 [0.153, 0.165] | 0.845 [0.833, 0.857] |
| B · +10 choices              | Statistical | S1 look-alikes (kNN)                      | 0.771 [0.759, 0.783] | 0.918 [0.905, 0.930] | 0.480 [0.465, 0.495] | 0.157 [0.151, 0.163] | 0.849 [0.838, 0.860] |
| B · +10 choices              | Statistical | S2 gradient boosting                      | 0.775 [0.764, 0.787] | 0.923 [0.909, 0.936] | 0.473 [0.459, 0.489] | 0.155 [0.149, 0.161] | 0.852 [0.841, 0.863] |
| B · +10 choices              | Statistical | S3 hierarchical Bayes                     | 0.773 [0.761, 0.785] | 0.920 [0.907, 0.932] | 0.474 [0.458, 0.490] | 0.155 [0.149, 0.161] | 0.852 [0.840, 0.862] |
| B · +10 choices              | LLM         | L1 LLM twin (Haiku 5.5, full persona)     | 0.724 [0.711, 0.736] | 0.861 [0.848, 0.875] | 0.579 [0.559, 0.600] | 0.194 [0.186, 0.203] | 0.777 [0.764, 0.790] |
| B · +10 choices              | Hybrid      | H1 S2 + LLM traits                        | 0.774 [0.762, 0.787] | 0.921 [0.908, 0.934] | 0.472 [0.457, 0.487] | 0.155 [0.149, 0.161] | 0.853 [0.841, 0.863] |
| B · +10 choices              | Hybrid      | H3 stacking (S2 + L1)                     | 0.774 [0.762, 0.786] | 0.921 [0.908, 0.934] | 0.477 [0.461, 0.493] | 0.156 [0.150, 0.162] | 0.849 [0.838, 0.860] |
| B · +10 choices              | Hybrid      | H4 S3 with LLM prior                      | 0.773 [0.761, 0.785] | 0.920 [0.907, 0.933] | 0.474 [0.458, 0.490] | 0.155 [0.149, 0.161] | 0.852 [0.840, 0.862] |
| B · +10 choices              | Hybrid      | H5 calibrated blend (S2 + L1)             | 0.776 [0.764, 0.788] | 0.923 [0.911, 0.936] | 0.473 [0.456, 0.490] | 0.155 [0.149, 0.161] | 0.852 [0.841, 0.863] |
| B · +20 choices              | Baseline    | B0 coin flip                              | 0.500 [0.500, 0.500] | 0.596 [0.586, 0.605] | 0.693 [0.693, 0.693] | 0.250 [0.250, 0.250] | 0.500 [0.500, 0.500] |
| B · +20 choices              | Baseline    | B1 population buy rate                    | 0.565 [0.544, 0.585] | 0.673 [0.650, 0.695] | 0.685 [0.679, 0.691] | 0.246 [0.243, 0.249] | 0.483 [0.461, 0.506] |
| B · +20 choices              | Baseline    | B2 average shopper                        | 0.744 [0.731, 0.758] | 0.886 [0.871, 0.903] | 0.527 [0.509, 0.543] | 0.175 [0.168, 0.181] | 0.811 [0.797, 0.825] |
| B · +20 choices              | Baseline    | B2w average shopper + person offset       | 0.773 [0.760, 0.786] | 0.921 [0.905, 0.937] | 0.478 [0.462, 0.496] | 0.157 [0.150, 0.163] | 0.850 [0.837, 0.863] |
| B · +20 choices              | Statistical | S1 look-alikes (kNN)                      | 0.775 [0.763, 0.788] | 0.924 [0.909, 0.939] | 0.474 [0.458, 0.491] | 0.155 [0.149, 0.162] | 0.853 [0.840, 0.865] |
| B · +20 choices              | Statistical | S2 gradient boosting                      | 0.775 [0.761, 0.788] | 0.923 [0.908, 0.939] | 0.470 [0.453, 0.488] | 0.154 [0.147, 0.161] | 0.855 [0.842, 0.867] |
| B · +20 choices              | Statistical | S3 hierarchical Bayes                     | 0.775 [0.762, 0.788] | 0.923 [0.907, 0.939] | 0.468 [0.449, 0.487] | 0.153 [0.146, 0.160] | 0.856 [0.843, 0.868] |
| B · +20 choices              | LLM         | L1 LLM twin (Haiku 5.5, full persona)     | 0.725 [0.712, 0.738] | 0.864 [0.848, 0.880] | 0.573 [0.550, 0.595] | 0.192 [0.183, 0.200] | 0.781 [0.767, 0.796] |
| B · +20 choices              | Hybrid      | H1 S2 + LLM traits                        | 0.776 [0.763, 0.790] | 0.925 [0.909, 0.941] | 0.469 [0.452, 0.487] | 0.154 [0.147, 0.161] | 0.855 [0.842, 0.867] |
| B · +20 choices              | Hybrid      | H3 stacking (S2 + L1)                     | 0.777 [0.763, 0.790] | 0.925 [0.910, 0.940] | 0.473 [0.456, 0.491] | 0.155 [0.148, 0.161] | 0.853 [0.840, 0.865] |
| B · +20 choices              | Hybrid      | H4 S3 with LLM prior                      | 0.774 [0.761, 0.788] | 0.922 [0.907, 0.938] | 0.468 [0.449, 0.486] | 0.153 [0.146, 0.160] | 0.856 [0.843, 0.868] |
| B · +20 choices              | Hybrid      | H5 calibrated blend (S2 + L1)             | 0.779 [0.766, 0.792] | 0.928 [0.912, 0.943] | 0.467 [0.449, 0.486] | 0.153 [0.146, 0.160] | 0.856 [0.843, 0.868] |
| C · new person + new product | Baseline    | B0 coin flip                              | 0.500 [0.500, 0.500] | 0.603 [0.592, 0.617] | 0.693 [0.693, 0.693] | 0.250 [0.250, 0.250] | 0.500 [0.500, 0.500] |
| C · new person + new product | Baseline    | B1 population buy rate                    | 0.558 [0.533, 0.582] | 0.674 [0.644, 0.703] | 0.690 [0.683, 0.697] | 0.248 [0.245, 0.252] | 0.449 [0.420, 0.475] |
| C · new person + new product | Baseline    | B2 average shopper                        | 0.709 [0.689, 0.731] | 0.855 [0.832, 0.880] | 0.582 [0.560, 0.604] | 0.198 [0.188, 0.207] | 0.759 [0.737, 0.782] |
| C · new person + new product | Baseline    | B2s average shopper (product slopes)      | 0.709 [0.689, 0.731] | 0.855 [0.832, 0.880] | 0.582 [0.560, 0.604] | 0.198 [0.188, 0.207] | 0.759 [0.737, 0.782] |
| C · new person + new product | Statistical | S1 look-alikes (kNN)                      | 0.718 [0.699, 0.740] | 0.867 [0.844, 0.890] | 0.573 [0.549, 0.597] | 0.191 [0.182, 0.200] | 0.777 [0.756, 0.798] |
| C · new person + new product | Statistical | S2 gradient boosting                      | 0.713 [0.693, 0.733] | 0.860 [0.836, 0.884] | 0.576 [0.548, 0.603] | 0.192 [0.182, 0.203] | 0.776 [0.754, 0.798] |
| C · new person + new product | Statistical | S3 hierarchical Bayes                     | 0.719 [0.698, 0.740] | 0.868 [0.844, 0.892] | 0.559 [0.537, 0.578] | 0.189 [0.180, 0.197] | 0.782 [0.761, 0.804] |
| C · new person + new product | LLM         | L1 LLM twin (Haiku 5.5, full persona)     | 0.702 [0.682, 0.724] | 0.847 [0.823, 0.871] | 0.601 [0.568, 0.633] | 0.204 [0.191, 0.216] | 0.766 [0.745, 0.789] |
| C · new person + new product | LLM         | L2 LLM twin, demographics only            | 0.692 [0.670, 0.712] | 0.835 [0.809, 0.858] | 0.593 [0.564, 0.621] | 0.202 [0.190, 0.212] | 0.755 [0.734, 0.778] |
| C · new person + new product | LLM         | Released GPT-4.1 twin (JSON persona)      | 0.707 [0.686, 0.727] | 0.853 [0.828, 0.877] | 0.605 [0.585, 0.625] | 0.207 [0.198, 0.216] | 0.690 [0.664, 0.715] |
| C · new person + new product | LLM         | Released GPT-4.1-mini twin (main release) | 0.661 [0.640, 0.682] | 0.798 [0.771, 0.823] | 0.641 [0.625, 0.656] | 0.224 [0.217, 0.232] | 0.635 [0.611, 0.660] |
| C · new person + new product | Hybrid      | H1 S2 + LLM traits                        | 0.711 [0.692, 0.731] | 0.858 [0.834, 0.881] | 0.579 [0.551, 0.607] | 0.193 [0.183, 0.204] | 0.774 [0.753, 0.796] |
| C · new person + new product | Hybrid      | H2 S2 + product embeddings/attributes     | 0.729 [0.708, 0.749] | 0.879 [0.857, 0.903] | 0.544 [0.518, 0.569] | 0.183 [0.172, 0.193] | 0.797 [0.776, 0.818] |
| C · new person + new product | Hybrid      | H3 stacking (S2 + L1)                     | 0.708 [0.688, 0.728] | 0.854 [0.828, 0.878] | 0.557 [0.533, 0.580] | 0.188 [0.178, 0.198] | 0.784 [0.765, 0.805] |
| C · new person + new product | Hybrid      | H4 S3 with LLM prior                      | 0.717 [0.696, 0.738] | 0.865 [0.842, 0.889] | 0.559 [0.539, 0.578] | 0.189 [0.180, 0.197] | 0.782 [0.761, 0.804] |
| C · new person + new product | Hybrid      | H5 calibrated blend (S2 + L1)             | 0.717 [0.697, 0.738] | 0.865 [0.841, 0.888] | 0.550 [0.526, 0.573] | 0.185 [0.175, 0.194] | 0.791 [0.771, 0.812] |

### Are the differences real? (paired person bootstrap, a − b)

Negative log-loss differences and positive accuracy differences favour *a*.

| question                                     | regime                       | a                                     | b                                    | metric   |   a − b | 95% CI             |     p |
|:---------------------------------------------|:-----------------------------|:--------------------------------------|:-------------------------------------|:---------|--------:|:-------------------|------:|
| best hybrid vs best single approach          | A · new person               | H2 S2 + product embeddings/attributes | S2 gradient boosting                 | accuracy | -0.0003 | [-0.0047, 0.0041]  | 0.938 |
| best hybrid vs best single approach          | A · new person               | H2 S2 + product embeddings/attributes | S2 gradient boosting                 | log_loss | -0.0003 | [-0.0032, 0.0027]  | 0.796 |
| best statistical vs average-shopper baseline | A · new person               | S2 gradient boosting                  | B2s average shopper (product slopes) | accuracy |  0.0162 | [0.0082, 0.0237]   | 0     |
| best statistical vs average-shopper baseline | A · new person               | S2 gradient boosting                  | B2s average shopper (product slopes) | log_loss | -0.0256 | [-0.0335, -0.0172] | 0     |
| LLM twin vs best statistical                 | A · new person               | L1 LLM twin (Haiku 5.5, full persona) | S2 gradient boosting                 | accuracy | -0.0339 | [-0.0428, -0.0245] | 0     |
| LLM twin vs best statistical                 | A · new person               | L1 LLM twin (Haiku 5.5, full persona) | S2 gradient boosting                 | log_loss |  0.0812 | [0.0684, 0.0936]   | 0     |
| best hybrid vs best single approach          | B · +5 choices               | H5 calibrated blend (S2 + L1)         | S2 gradient boosting                 | accuracy | -0.0001 | [-0.0025, 0.0022]  | 0.96  |
| best hybrid vs best single approach          | B · +5 choices               | H5 calibrated blend (S2 + L1)         | S2 gradient boosting                 | log_loss |  0.0003 | [-0.0011, 0.0016]  | 0.682 |
| best statistical vs average-shopper baseline | B · +5 choices               | S2 gradient boosting                  | B2w average shopper + person offset  | accuracy |  0.0089 | [0.0018, 0.0153]   | 0.014 |
| best statistical vs average-shopper baseline | B · +5 choices               | S2 gradient boosting                  | B2w average shopper + person offset  | log_loss | -0.0137 | [-0.0192, -0.0080] | 0     |
| LLM twin vs best statistical                 | B · +5 choices               | L1 LLM twin (Haiku 5.5, full persona) | S2 gradient boosting                 | accuracy | -0.0464 | [-0.0568, -0.0360] | 0     |
| LLM twin vs best statistical                 | B · +5 choices               | L1 LLM twin (Haiku 5.5, full persona) | S2 gradient boosting                 | log_loss |  0.1001 | [0.0862, 0.1155]   | 0     |
| best hybrid vs best single approach          | B · +10 choices              | H1 S2 + LLM traits                    | S2 gradient boosting                 | accuracy | -0.001  | [-0.0050, 0.0026]  | 0.666 |
| best hybrid vs best single approach          | B · +10 choices              | H1 S2 + LLM traits                    | S2 gradient boosting                 | log_loss | -0.001  | [-0.0027, 0.0006]  | 0.22  |
| best statistical vs average-shopper baseline | B · +10 choices              | S2 gradient boosting                  | B2w average shopper + person offset  | accuracy |  0.0083 | [0.0028, 0.0141]   | 0.008 |
| best statistical vs average-shopper baseline | B · +10 choices              | S2 gradient boosting                  | B2w average shopper + person offset  | log_loss | -0.0116 | [-0.0157, -0.0073] | 0     |
| LLM twin vs best statistical                 | B · +10 choices              | L1 LLM twin (Haiku 5.5, full persona) | S2 gradient boosting                 | accuracy | -0.0514 | [-0.0628, -0.0407] | 0     |
| LLM twin vs best statistical                 | B · +10 choices              | L1 LLM twin (Haiku 5.5, full persona) | S2 gradient boosting                 | log_loss |  0.1057 | [0.0909, 0.1211]   | 0     |
| best hybrid vs best single approach          | B · +20 choices              | H5 calibrated blend (S2 + L1)         | S3 hierarchical Bayes                | accuracy |  0.0042 | [-0.0017, 0.0102]  | 0.174 |
| best hybrid vs best single approach          | B · +20 choices              | H5 calibrated blend (S2 + L1)         | S3 hierarchical Bayes                | log_loss | -0.0006 | [-0.0054, 0.0051]  | 0.89  |
| best statistical vs average-shopper baseline | B · +20 choices              | S3 hierarchical Bayes                 | B2w average shopper + person offset  | accuracy |  0.0013 | [-0.0038, 0.0070]  | 0.642 |
| best statistical vs average-shopper baseline | B · +20 choices              | S3 hierarchical Bayes                 | B2w average shopper + person offset  | log_loss | -0.0106 | [-0.0149, -0.0058] | 0     |
| LLM twin vs best statistical                 | B · +20 choices              | L1 LLM twin (Haiku 5.5, full persona) | S3 hierarchical Bayes                | accuracy | -0.0498 | [-0.0617, -0.0381] | 0     |
| LLM twin vs best statistical                 | B · +20 choices              | L1 LLM twin (Haiku 5.5, full persona) | S3 hierarchical Bayes                | log_loss |  0.105  | [0.0882, 0.1221]   | 0     |
| best hybrid vs best single approach          | C · new person + new product | H2 S2 + product embeddings/attributes | S3 hierarchical Bayes                | accuracy |  0.0096 | [-0.0038, 0.0229]  | 0.156 |
| best hybrid vs best single approach          | C · new person + new product | H2 S2 + product embeddings/attributes | S3 hierarchical Bayes                | log_loss | -0.0151 | [-0.0260, -0.0042] | 0.004 |
| best statistical vs average-shopper baseline | C · new person + new product | S3 hierarchical Bayes                 | B2 average shopper                   | accuracy |  0.0104 | [-0.0038, 0.0238]  | 0.132 |
| best statistical vs average-shopper baseline | C · new person + new product | S3 hierarchical Bayes                 | B2 average shopper                   | log_loss | -0.0233 | [-0.0337, -0.0135] | 0     |
| LLM twin vs best statistical                 | C · new person + new product | L1 LLM twin (Haiku 5.5, full persona) | S3 hierarchical Bayes                | accuracy | -0.0173 | [-0.0373, 0.0044]  | 0.104 |
| LLM twin vs best statistical                 | C · new person + new product | L1 LLM twin (Haiku 5.5, full persona) | S3 hierarchical Bayes                | log_loss |  0.0425 | [0.0210, 0.0647]   | 0     |

## 3. Demand curves

Share buying by price level for six representative products: observed, average shopper, best statistical twin, LLM twin and best hybrid.

**Regime A (known products):**

![Demand curves A](report/fig2_demand_curves_A.png)

**Regime C (each product is new to every model; ~60 persons per product, so curves are noisy):**

![Demand curves C](report/fig3_demand_curves_C.png)

All statistical twins track the observed market curves closely on known products (demand-curve MAE 0.037 for S2 vs 0.106 for the LLM twin). The LLM twin's curves sit below the observed ones and mis-rank some products (wet cat food, coffee).

## 4. Variety and segments

![Spread](report/fig4_spread_A.png)

![Segments](report/fig5_segments_A.png)

| regime                       | model                                     | mean pred / obs   | free items pred / obs   |   demand-curve MAE |   curves rising | person-rate SD pred / obs   |   person-rate corr |
|:-----------------------------|:------------------------------------------|:------------------|:------------------------|-------------------:|----------------:|:----------------------------|-------------------:|
| A · new person               | B2 average shopper                        | 0.432 / 0.435     | 0.80 / 0.80             |              0.056 |               1 | 0.035 / 0.168               |               0.34 |
| A · new person               | H5 calibrated blend (S2 + L1)             | 0.436 / 0.435     | 0.82 / 0.80             |              0.036 |               1 | 0.094 / 0.168               |               0.58 |
| A · new person               | H2 S2 + product embeddings/attributes     | 0.433 / 0.435     | 0.80 / 0.80             |              0.041 |               0 | 0.098 / 0.168               |               0.59 |
| A · new person               | S2 gradient boosting                      | 0.433 / 0.435     | 0.80 / 0.80             |              0.037 |               1 | 0.097 / 0.168               |               0.58 |
| A · new person               | S3 hierarchical Bayes                     | 0.437 / 0.435     | 0.80 / 0.80             |              0.044 |               1 | 0.098 / 0.168               |               0.55 |
| A · new person               | L1 LLM twin (Haiku 5.5, full persona)     | 0.383 / 0.435     | 0.87 / 0.80             |              0.106 |               3 | 0.047 / 0.168               |               0.4  |
| A · new person               | Released GPT-4.1-mini twin (main release) | 0.431 / 0.435     | 0.45 / 0.80             |              0.167 |              30 | 0.032 / 0.168               |               0.16 |
| A · new person               | Released GPT-4.1 twin (JSON persona)      | 0.432 / 0.435     | 0.65 / 0.80             |              0.108 |               4 | 0.055 / 0.168               |               0.19 |
| C · new person + new product | B2 average shopper                        | 0.439 / 0.442     | 0.81 / 0.80             |              0.138 |               0 | 0.076 / 0.218               |               0.34 |
| C · new person + new product | H5 calibrated blend (S2 + L1)             | 0.444 / 0.442     | 0.86 / 0.80             |              0.126 |               8 | 0.104 / 0.218               |               0.52 |
| C · new person + new product | H2 S2 + product embeddings/attributes     | 0.442 / 0.442     | 0.80 / 0.80             |              0.129 |               9 | 0.125 / 0.218               |               0.55 |
| C · new person + new product | S2 gradient boosting                      | 0.442 / 0.442     | 0.83 / 0.80             |              0.146 |              11 | 0.132 / 0.218               |               0.52 |
| C · new person + new product | S3 hierarchical Bayes                     | 0.449 / 0.442     | 0.80 / 0.80             |              0.14  |               0 | 0.115 / 0.218               |               0.52 |
| C · new person + new product | L1 LLM twin (Haiku 5.5, full persona)     | 0.390 / 0.442     | 0.87 / 0.80             |              0.147 |               7 | 0.104 / 0.218               |               0.38 |
| C · new person + new product | Released GPT-4.1-mini twin (main release) | 0.432 / 0.442     | 0.44 / 0.80             |              0.176 |              29 | 0.061 / 0.218               |               0.25 |
| C · new person + new product | Released GPT-4.1 twin (JSON persona)      | 0.431 / 0.442     | 0.65 / 0.80             |              0.141 |              14 | 0.086 / 0.218               |               0.29 |

Segment fidelity (correlation of predicted with observed values across 13 segment levels: income, spendthrift and green-values tertiles, age band):

| regime                       | model                                     |   segment buy-rate corr |   segment sensitivity corr |
|:-----------------------------|:------------------------------------------|------------------------:|---------------------------:|
| A · new person               | B2 average shopper                        |                    0.08 |                       0.14 |
| A · new person               | H5 calibrated blend (S2 + L1)             |                    0.84 |                       0.91 |
| A · new person               | H2 S2 + product embeddings/attributes     |                    0.87 |                       0.92 |
| A · new person               | S2 gradient boosting                      |                    0.84 |                       0.89 |
| A · new person               | S3 hierarchical Bayes                     |                    0.86 |                       0.67 |
| A · new person               | L1 LLM twin (Haiku 5.5, full persona)     |                    0.41 |                       0.67 |
| A · new person               | Released GPT-4.1-mini twin (main release) |                    0.47 |                       0.2  |
| A · new person               | Released GPT-4.1 twin (JSON persona)      |                    0.41 |                       0.39 |
| C · new person + new product | B2 average shopper                        |                    0.03 |                      -0.47 |
| C · new person + new product | H5 calibrated blend (S2 + L1)             |                    0.88 |                       0.63 |
| C · new person + new product | H2 S2 + product embeddings/attributes     |                    0.88 |                       0.38 |
| C · new person + new product | S2 gradient boosting                      |                    0.83 |                       0.63 |
| C · new person + new product | S3 hierarchical Bayes                     |                    0.89 |                       0.57 |
| C · new person + new product | L1 LLM twin (Haiku 5.5, full persona)     |                    0.22 |                       0.28 |
| C · new person + new product | Released GPT-4.1-mini twin (main release) |                    0.23 |                       0.44 |
| C · new person + new product | Released GPT-4.1 twin (JSON persona)      |                    0.06 |                       0.14 |

- **Every twin compresses variety.** Observed person-level buy rates have SD 0.168; the best twins reach about 0.097, the LLM twin 0.047 and the average shopper 0.035.
- **The best statistical twin reproduces segment differences:** across the 13 segment levels, S2's predicted buy rates correlate 0.84 with the observed ones and its price sensitivities 0.89. The average shopper scores -0.03 / 0.17; the LLM twin 0.41 / 0.67, getting the direction of price-sensitivity differences partly right but their level too low (it under-buys at low prices).

## 5. Calibration

![Calibration A](report/fig6_calibration_A.png)
![Calibration C](report/fig7_calibration_C.png)

Statistical twins are well calibrated (ECE 0.008 for S2). The LLM twin's stated probabilities are not (ECE 0.069); the H5 blend is as well calibrated as statistics alone (ECE 0.006).

## 6. Cost and runtime

| step                                                                     |   API calls |   USD |
|:-------------------------------------------------------------------------|------------:|------:|
| M4 smoke (20 persons, 7 prompt variants, Haiku + Sonnet)                 |        1000 |  3.48 |
| M4 main run (300 persons: L1 + L2, Haiku, one product per call)          |       23221 | 16.24 |
| M5 (H1 traits for 2,058 persons via Batches API, product attributes, H6) |        2122 |  5.68 |

Total LLM spend: **$25.40** (Claude Haiku 5.5 for all bulk work; Claude Sonnet 5.5 only in the 20-person smoke test). Statistical models: S2 fits in ~25 s; S3 needs ≈ 32 min per fit (10 fits, run in parallel). The 300-person LLM run cost about 1.5× its estimate because parallel calls often missed the prompt cache; the trait run used the Batches API (half price) and came in under its estimate.

## 7. Where each approach fails

**Zero-price (free) items.** Real people take a free item 80% of the time. The released GPT twins say yes only 45%–65% of the time, the known LLM-twin failure that makes demand curves non-monotone. Asking about one product per call fixed it for our LLM twin (it takes free items 87% of the time); in the smoke test the 40-products-in-one-prompt version took free items only 48% of the time.

**Specific products (LLM twin).** The LLM applies real-world shopping logic that survey answers do not follow:

| product_id   | category                     |   observed buy rate |   LLM predicted buy rate |   S2 predicted buy rate |   LLM accuracy |   S2 accuracy |
|:-------------|:-----------------------------|--------------------:|-------------------------:|------------------------:|---------------:|--------------:|
| P19          | Ground and Whole Bean Coffee |               0.33  |                    0.617 |                   0.337 |          0.437 |         0.743 |
| P27          | Fruit Drinks                 |               0.323 |                    0.197 |                   0.311 |          0.733 |         0.837 |
| P36          | Cold Remedies - Adult        |               0.537 |                    0.378 |                   0.54  |          0.61  |         0.703 |
| P03          | Cat Food - Wet Type          |               0.433 |                    0.275 |                   0.442 |          0.58  |         0.65  |
| P26          | Bakery - Fresh Cakes         |               0.437 |                    0.337 |                   0.418 |          0.657 |         0.727 |

The largest failure is ground coffee: the LLM said "buy" for 272 of 300 persons (average stated probability 62%), while only 33% of real respondents did; 95% of its buy reasons cite price or value ("good value per cup"). For wet cat food it said no for 250 of 300 persons, and 250 of those reasons say the person has no cat or pet, while 43% of real respondents said yes.

**New products are where the LLM helps.** In regime C the LLM twin beats S3 on 12 of 40 products (60 persons each, so individual products are noisy):

| product_id   | category                     |   observed buy rate |   S3 accuracy |   LLM accuracy |   H2 accuracy |
|:-------------|:-----------------------------|--------------------:|--------------:|---------------:|--------------:|
| P34          | Fresh Eggs                   |               0.767 |         0.633 |          0.8   |         0.7   |
| P18          | Baby Milk and Milk Flavoring |               0.233 |         0.7   |          0.833 |         0.717 |
| P26          | Bakery - Fresh Cakes         |               0.35  |         0.667 |          0.75  |         0.683 |
| P03          | Cat Food - Wet Type          |               0.417 |         0.483 |          0.567 |         0.567 |
| P17          | Toilet Tissue                |               0.783 |         0.65  |          0.717 |         0.733 |

**Statistical twins** are least accurate where a product's purchase is close to a coin flip at most prices: cat food - wet type (65%), cookies (67%), frozen italian entrees (68%) (S2 accuracy, regime A). Whether a person needs the product (a pet, a baby, a habit) is mostly not in the survey. On new products they know only price, reference price and, with H2, the description; and every twin compresses person-to-person variety (section 4).

**Prompt sensitivity (LLM).** On the 20-person smoke sample, changing only the wording or the product order changed 17–25% of the LLM's decisions; asking the same question five times gave the same answer every time for only 72% of items.

**Explanations (H6).** The LLM writes fluent reasons in the person's voice, equally convincing when the prediction is wrong, and sometimes invents habits not in the profile (`results/m5_hybrid/h6_explanations.md`). Use them as illustrations, never as evidence.

## 8. Conclusions

1. **Does personal data beat the average-shopper model (B2)?** Yes, but by 1–2 accuracy points (log loss clearly better). The bigger gain is at the segment level: statistical twins reproduce which groups buy more and which are more price sensitive, and the average-shopper model cannot.
2. **Does the LLM add value over statistics, and where?** Not for people: an LLM reading the persona adds nothing measurable once the same survey answers are used by a statistical model. Yes for products: when a product is new, LLM and text knowledge about the product improves predictions.
3. **Which hybrid strategy is best, and is the gain meaningful?** H2 (product embeddings + LLM attributes) in regime C, with a statistically significant log-loss gain (95% CI [-0.0260, -0.0042]) and a non-significant accuracy gain of 1.0 points. On known products and in the warm-start regime no hybrid differs from the best statistical twin (e.g. regime A log-loss difference -0.0003, CI [-0.0032, 0.0027]).
4. **Implications for a real product, e.g. a new Indian panel survey:**
   - Build the twin **statistics-first** on a rich profile questionnaire (attitude scales, spending habits, demographics) with **randomized prices** in the outcome questions; that is what drives accuracy.
   - Collect a **few real decisions per panelist** (5–10): they add more than any LLM signal.
   - Use the **LLM for products**: embed and rate every new product (category role, necessity vs indulgence, who it is for) so the twin can price products it has never seen.
   - Include a **retest subset** so accuracy can be judged against people's own consistency.
   - Do not use an LLM as a stand-alone twin for pricing decisions; if used for explanations, label them as illustrative.
   - Results come from US respondents; the patterns (not the numbers) are what should transfer, and need checking on Indian data.

## 9. Deviations from the plan and limitations

- **S3 parameterization:** additive person price sensitivity instead of the planned log-normal (the planned version did not converge); about 1.5% of person × product slopes can turn upward.
- **S2:** scikit-learn HistGradientBoosting instead of LightGBM (LightGBM needs `libomp`).
- **LLM sampling:** temperature cannot be set on current Claude models, so "temperature 0" became one sample at the default setting; L1 uses one product per call (more accurate in the smoke test than 40 per call).
- **H3:** stacking on nested out-of-fold S2 predictions rather than retraining S2 with the LLM feature (only 300 persons have LLM outputs). **H4:** reuses S3 posteriors with an LLM-shifted person prior instead of refitting. **S3 + LLM traits** was implemented but not run (S2 + traits showed no gain).
- **Not run:** the Sonnet 5.5 run on 300 persons (smoke test suggested it is better than Haiku; would cost ≈ $33).
- **Sample size:** the LLM/hybrid comparison uses 300 persons; regime C has ~60 persons per product.
- **Population:** US online panel; hypothetical purchase questions, not real transactions.

## Appendix A. Statistical twins on all 2,058 persons (Milestone 3)

| regime                       | model                                | accuracy             | normalized acc.      | log loss             |
|:-----------------------------|:-------------------------------------|:---------------------|:---------------------|:---------------------|
| A · new person               | B2s average shopper (product slopes) | 0.736 [0.732, 0.741] | 0.878 [0.872, 0.883] | 0.532 [0.526, 0.538] |
| A · new person               | S1 look-alikes (kNN)                 | 0.747 [0.743, 0.752] | 0.891 [0.886, 0.896] | 0.513 [0.507, 0.518] |
| A · new person               | S2 gradient boosting                 | 0.751 [0.746, 0.755] | 0.895 [0.890, 0.900] | 0.504 [0.498, 0.510] |
| A · new person               | S3 hierarchical Bayes                | 0.748 [0.744, 0.753] | 0.892 [0.887, 0.897] | 0.511 [0.505, 0.516] |
| B · +5 choices               | B2w average shopper + person offset  | 0.757 [0.753, 0.762] | 0.903 [0.898, 0.908] | 0.499 [0.493, 0.505] |
| B · +5 choices               | S1 look-alikes (kNN)                 | 0.763 [0.759, 0.768] | 0.910 [0.905, 0.915] | 0.491 [0.485, 0.497] |
| B · +5 choices               | S2 gradient boosting                 | 0.763 [0.759, 0.768] | 0.910 [0.905, 0.915] | 0.485 [0.479, 0.491] |
| B · +5 choices               | S3 hierarchical Bayes                | 0.762 [0.757, 0.766] | 0.908 [0.903, 0.914] | 0.489 [0.483, 0.495] |
| B · +10 choices              | B2w average shopper + person offset  | 0.767 [0.762, 0.771] | 0.913 [0.908, 0.919] | 0.487 [0.482, 0.494] |
| B · +10 choices              | S1 look-alikes (kNN)                 | 0.771 [0.766, 0.775] | 0.918 [0.913, 0.923] | 0.482 [0.476, 0.488] |
| B · +10 choices              | S2 gradient boosting                 | 0.771 [0.766, 0.775] | 0.918 [0.913, 0.923] | 0.477 [0.471, 0.483] |
| B · +10 choices              | S3 hierarchical Bayes                | 0.771 [0.767, 0.776] | 0.918 [0.913, 0.924] | 0.477 [0.471, 0.484] |
| B · +20 choices              | B2w average shopper + person offset  | 0.773 [0.768, 0.778] | 0.924 [0.918, 0.931] | 0.478 [0.471, 0.485] |
| B · +20 choices              | S1 look-alikes (kNN)                 | 0.777 [0.772, 0.782] | 0.928 [0.922, 0.935] | 0.473 [0.467, 0.480] |
| B · +20 choices              | S2 gradient boosting                 | 0.778 [0.773, 0.782] | 0.930 [0.923, 0.936] | 0.469 [0.462, 0.475] |
| B · +20 choices              | S3 hierarchical Bayes                | 0.776 [0.771, 0.781] | 0.928 [0.922, 0.934] | 0.465 [0.458, 0.472] |
| C · new person + new product | B2s average shopper (product slopes) | 0.710 [0.703, 0.718] | 0.850 [0.839, 0.859] | 0.578 [0.569, 0.586] |
| C · new person + new product | S1 look-alikes (kNN)                 | 0.717 [0.710, 0.725] | 0.858 [0.848, 0.868] | 0.564 [0.555, 0.572] |
| C · new person + new product | S2 gradient boosting                 | 0.711 [0.703, 0.718] | 0.850 [0.840, 0.860] | 0.572 [0.562, 0.583] |
| C · new person + new product | S3 hierarchical Bayes                | 0.715 [0.707, 0.723] | 0.855 [0.845, 0.865] | 0.558 [0.549, 0.566] |

## Appendix B. Reproduce

```
make data        # M1 download + tidy tables
make baselines   # M2
make stat        # M3 (S3 fits ~30 min each)
make llm         # M4 released outputs + evaluate cached LLM answers
make hybrid      # M5 free steps (paid steps: scripts/run_hybrid.py traits|products --attributes|explain)
make report      # this report
make test
```

Detailed per-milestone results: `results/m2_baselines/`, `results/m3_stat/`, `results/m4_llm*/`, `results/m5_hybrid/`. Design decisions: `docs/DATA_NOTES.md`.

## Citation

Toubia, O., Gui, G. Z., Peng, T., Merlau, D. J., Li, A., & Chen, H. (2025). *Twin-2K-500: A Dataset for Building Digital Twins of 2,000 People.* Hugging Face dataset `LLM-Digital-Twin/Twin-2K-500`; https://arxiv.org/abs/2505.17479
