# Data notes: Twin-2K-500 (Milestone 1)

Everything below was found by inspecting the data, not taken from the plan.

## Source

- Hugging Face dataset `LLM-Digital-Twin/Twin-2K-500`, revision `f883165a3026fde855dfd448e0cd16443ab257b6`, downloaded to `data/raw/Twin-2K-500/` (`make download`). License CC-BY-4.0. Cite: Toubia et al., *Twin-2K-500*, arXiv:2505.17479.
- `full_persona/` is **not downloaded**. It substitutes wave-4 answers where questions repeat, so it must not be used for features.
- The reference repo `tianyipeng-lab/Digital-Twin-Simulation` (commit `f1eed51`) is cloned to `data/raw/Digital-Twin-Simulation/` for reference only. It has **no answer keys or scale-scoring code**. Its `evaluation/pricing_analysis.py` builds demand curves using a per-product *relative price rank*.

## Files used

| File | Use |
|---|---|
| `wave_split/chunks/*.parquet` (2,058 rows: `pid`, `wave1_3_persona_text`, `wave1_3_persona_json`, `wave4_Q_wave1_3_A`, `wave4_Q_wave4_A`) | Persona text, plus per-person pricing conditions and answers (waves 1–3 and wave 4) |
| `question_catalog_and_human_response_csv/question_catalog.json` (256 QIDs) | Item metadata. `source` field splits persona and holdout items |
| `.../wave1_3_response.csv`, `..._label.csv` (2,058 × 761) | Wide numeric and label answers, waves 1–3 (persona + holdout) |
| `.../wave4_response.csv` (2,058 × 127) | Wave-4 retest of the holdout items (H&B tasks only; pricing comes from the JSON) |
| `LLM_simulation_results/` | Released LLM predictions (Milestone 4) |

## Holdout definition

- **Persona (feature) items** = catalog entries with `source == "wave1_3_persona_json"`: 171 QIDs → **634 CSV columns**. Blocks: Demographics, Personality, Cognitive tests, Forward Flow, Economic preferences.
- **Holdout items** = `source == "wave4_Q_wave1_3_A"`: 85 QIDs → 126 columns. They comprise:
  - **Pricing**: 40 columns `QID9_1..QID9_40` (+ descriptive QID8).
  - **Heuristics & biases** (non-experimental and between/within-subject experiments): 86 columns → `hb_tasks`.
- 634 + 40 + 86 = 760 = all non-`pid` columns. The two sets are disjoint (tested).
- `wave1_3_persona_text` contains **no** holdout text. All 2,058 personas were checked against 90+ holdout probe strings and the pricing template (`tests/test_leakage.py`). It is ~95k characters per person (~24k tokens), which matters for LLM cost.

## Pricing study: format and quirks

- Question text template, parsed with a regex (`src/twin/data/pricing.py`):
  `Please consider the following product category: {category}. Suppose you are in a grocery store, and you see the following product in that category: {product}. The product is priced at: ${price}. Would you or would you not purchase this product?`
  Options: `Yes, I would purchase the product` / `No, I would not purchase the product`.
- **`QID9_k` is a display slot, not a product.** Product order was randomized per person, and each QID shows all 40 products across the sample. The catalog text for `QID9_k` reflects one example person only. Product identity is parsed from the text. `product_id` = `P01..P40` in catalog order. The numeric CSV columns `QID9_k` are slot-keyed too (they match the JSON 100%), so the CSV alone cannot identify products.
- **Price = product reference price × one of 11 levels {0, 0.2, 0.4, …, 2.0}**, chosen at random per person × product. All 11 levels occur about equally often (~7.5k rows each), and the structure holds exactly for all 40 products (checked in `add_price_levels`). The reference price (multiplier 1.0) is product-specific: $0.88 for wet cat food up to $29.99 for Goya ham. The `pricing` table stores `price_level` (0–10), `price_ratio` (= level/5) and `ref_price`. *Correction (Milestone 2):* an earlier version of these notes said prices come from one pool regardless of product. That came from grouping by display slot, which mixes products, and it was wrong.
- Buy rate vs relative price is smooth: 80% (free), 70% (0.2×), 55% (0.6×), 40% (1.0×), 27% (1.4×), 17% (2.0×).
- **Wave 4 repeats the identical condition**: same product, slot and price for every person (0 mismatches, checked in the builder).
- **Zero-price items:** 9.1% of rows (7,490). Persons see 0–13 free items (median 3–4). The buy rate at $0 is only **80.3%**, not ~100%: people decline free products they don't use (free light beer 52%, baby milk 64%, wet cat food 64%). For a free item, "buy" therefore measures "would take it at all". The known LLM failure (non-monotone curves at $0) should be checked against this 80% baseline, not 100%.
- `slot` (1–40) is kept as a possible order-effect covariate.

## Sanity checks (`results/m1_data/sanity.md`)

| Check | Value |
|---|---|
| Persons / products / rows per person | 2,058 / 40 / 40 |
| Pricing rows | 82,320 |
| Buy rate, wave 3 (ground truth) / wave 4 | 43.1% / 44.1% |
| **Test-retest agreement (pricing ceiling)** | **83.9%** (balanced accuracy 83.7%) |
| Test-retest at price = 0 / price > 0 | 88.4% / 83.4% |
| Per-person buy rate p10 / median / p90 | 22.5% / 42.5% / 65% |

Buy rate falls monotonically with price (see relative-price levels above). Product buy rates range from 13% (Goya cooked ham) to 82% (Arm & Hammer baking soda). For binary items the Twin-2K-500 accuracy metric is exact match, so the pricing ceiling is 83.9%. That is a bit above the paper's 81.7% across all holdout tasks.

## Tidy tables (`data/processed/`, built by `make data`)

| Table | Grain | Notes |
|---|---|---|
| `persons` | pid | 14 demographics, label + `_code` (1-based option position). Ordinal codes: `age_band`, `education`, `income_band` (1 = <$30k … 5 = $100k+), `ideology` (1 = very conservative … 5 = very liberal), `household_size`. `religious_attendance` runs 1 = most often → 6 = never. The rest are nominal |
| `person_items` | pid × item | 1.17M rows, 634 item columns. `item_id` = catalog CSV column name (unique even where QIDs are reused across blocks, e.g. QID268 MC vs QID268_TEXT). `answer_raw` (label CSV), `answer_numeric` (numeric CSV, coerced) |
| `trait_scores` | pid | 78 scores, see below |
| `persona_text` | pid | Official `wave1_3_persona_text` (non-holdout) |
| `products` | product | `product_id`, `category`, `product_name`, `description` |
| `pricing` | pid × product | `slot`, `price`, `is_free`, `bought_w3` (truth), `bought_w4` (retest) |
| `hb_tasks` | pid × H&B item | `answer_w3`, `answer_w4`, `condition` (= block name; between-subject: one condition per person) |
| `person_folds` | pid | `person_fold` 0–4 (seeded), `smoke` (20-person sample) |
| `product_folds` | product | `product_fold` 0–4, 8 products each (Regime C) |

## Coding conventions in the numeric CSV

- MC / Likert: 1-based option position. Bipolar matrices: **1 = left option, 2 = right option**. Verified by row-wise trends: the share choosing the sooner/sure option rises as its amount rises. MAVR multi-select: 1 if chosen, else NaN. TE: raw text.

## Trait scoring (`src/twin/features/traits.py`)

Published keys were used where the instrument is identifiable:

- **BFI-44** Big Five (John & Srivastava), standard reverse keys. **Need for Cognition** 18-item (reverse 3,4,5,7,8,9,12,16,17). **Minimalism** (Wilson & Bellezza; total + number / sparse / mindful subscales). **Basic Empathy Scale** (reverse 1,6,7,8,13,18,19,20). **GREEN** (Haws et al.). **Saucier conscientiousness markers** (9-pt). **Triandis & Gelfand** H/V individualism–collectivism. **CNFU-S** need for uniqueness. **Revised Self-Monitoring** (reverse 4,6). **Self-Concept Clarity** (higher = clearer; items 6 and 11 forward, the rest reversed). **Need for Closure** 15-item. **Maximization** 6-item. All are means of items.
- **Tightwad–spendthrift** (Rick et al. 2008): QID31 + QID32 + (6 − QID33) + (6 − QID34), range 4–26, higher = spendthrift. Mr. A in QID34 is the spendthrift.
- **Marlowe–Crowne short form C**: count of socially desirable answers (true-keyed 5,7,9,10,13).
- **Beck Anxiety** sum (0–63). **Beck Depression**: 20 MAVR items here, per-item max selected severity (0–3), summed.
- **Cognitive**:
  - CRT (bat-ball accepts 0.05 or 5 cents; widgets 5; lily pads 47) and CRT-2 (Emily, 0 cubic feet, 2nd place, 8 sheep).
  - Lipkus numeracy (500, 10, 20, 0.1, 100).
  - Financial literacy: 7 MC items plus "never" on the credit-card item.
  - Syllogisms/logic: 16 items keyed by validity.
  - Verbal ability: 10 synonyms + 10 antonyms, hand-keyed.
  - Wason selection: correct = A and 7 only (5% correct).
- **Proxy, documented:** the six matrix-reasoning and cube-rotation items (QID56–61) were images described in text, and no key is available. They are scored against the **modal answer across all persons** (`fluid_reasoning_modal`). That score correlates 0.28–0.31 with CRT, numeracy and verbal ability, so the proxy is reasonable.
- **QID28** (10-item work-style scale, instrument not identified): split by content into `workstyle_independence_creativity` (1,4,6,8) and `workstyle_conformity_diligence` (2,3,5R,7,9,10). This is a judgement call.
- **QID29** values (24 items, 9-pt): kept as individual items `value_1..24` (a few NaNs, max 58 for the last item).
- **Economic preferences**:
  - `impatience` = share of sooner choices across all six time-preference lists.
  - `present_bias` = sooner share in the now-vs-later lists minus the share in the later-vs-later lists.
  - `risk_aversion_gains` / `_losses` = share choosing the sure amount over the lottery.
  - `loss_aversion` = share rejecting the mixed lottery (−$8 / +x) for $0.
  - Ultimatum offer and minimum acceptable offer, dictator give, trust send / average return share, and the four mental-accounting choices as raw binaries.
- **Not scored (text only):** Forward Flow word chains, the aspire/ought/actual self essays, and the trust/ultimatum thought listings. They are kept in `person_items` and `persona_text` for LLM use (H1).

## Released LLM outputs (for Milestone 4)

- `LLM_simulation_results/GPT4.1-mini-simulation-llm-vs-human/` has three formatted CSVs (LLM imputed, wave 1–3 and wave 4 human). Row 0 is a description row and `TWIN_ID` = pid. Pricing columns are `{k}_Q295`, mapped to `QID9_k`, i.e. **slot-keyed**. They map to products via `pricing` (pid, slot). Values: 1 = yes, 2 = no.
- `llm_simulations_all_specifications/` has 13 specifications: text/JSON persona, persona summary, demographics-only, fine-tuned, reasoning, default temperature, repeating questions; GPT-4.1, 4.1-mini, Gemini Flash 2.5. They have the same format.

## Leakage safeguards (`tests/test_leakage.py`)

1. Persona and holdout column sets are disjoint.
2. `person_items` contains only persona columns and no pricing block.
3. The trait scorer reads only declared persona columns (`scored_columns`).
4. `persons` / `trait_scores` have no holdout, price or `QID9_*` columns.
5. All 2,058 persona texts are free of holdout question text and the pricing template. A mutation check confirmed an injected pricing question is caught.
6. Product names do not appear in persona text.
7. Person folds are disjoint and deterministic.

## Evaluation design decisions (Milestone 2)

- **Ground truth** = wave-3 decision (`y`). The **ceiling** = wave-3 vs wave-4 agreement computed on exactly the same test rows (`retest ceiling`). Normalized accuracy = accuracy / that ceiling, bootstrapped jointly.
- **Regime A**: 5 person folds. Test = all 40 decisions of the fold's persons.
- **Regime B**: same person folds. For each test person, k ∈ {5, 10, 20} decisions are revealed, stratified by price: the person's 40 items are sorted by price and cut into k equal strata, with one random item per stratum. Metrics use the remaining 40 − k. Reveals for different k are drawn independently (not nested).
- **Regime C**: person fold f is paired with product fold f (8 products). Train = other persons × other products; test = fold-f persons × held-out products. That is a strict cold start on both persons and products, covering 16,464 rows (each person tested on 8 new products, each product on ~412 persons). Later expensive models will reuse the same pairing.
- **Reference price in regime C:** product identity is unavailable for a new product, but its regular (reference) price is treated as a known attribute, since a firm knows its list price. The B2 fallback for new products uses price terms + log(reference price).
- **Accuracy ties:** a prediction of exactly 0.5 counts as half correct (the expected value of a coin flip). Without this, B0 would score 43% (the share of buys).
- **Pooled AUC:** AUC is computed on predictions pooled across folds. For B1, which predicts one constant per fold, this pooling yields AUC slightly below 0.5 (0.43–0.49) rather than exactly 0.5. This is an artifact of between-fold differences in the training rate.
- **Added baselines (beyond the plan):**
  - **B2s** adds product-specific price-ratio slopes to B2. It is a stronger "average shopper" bar.
  - **B2w** (regime B only) is B2s plus a per-person intercept learned from the k revealed decisions. It is a MAP estimate with a Gaussian prior whose scale τ is tuned on training persons with simulated reveals. B2w is the bar for warm-start twins: they must beat "average shopper + this person's general buying tendency".

## Statistical-twin decisions (Milestone 3)

- **Person features** (`src/twin/features/person.py`): 78 trait scores (median-imputed), ordinal demographics (religious attendance reversed so higher = more), and one-hot nominal demographics for categories with ≥20 people. That makes 121 columns, standardized using training persons only. S3 uses a curated subset of 33 columns (`S3_FEATURES`). No pricing, wave-4 or `full_persona` input. This is checked in `tests/test_stat_models.py`.
- **S1 (kNN):** residuals against B2s are averaged over the person's nearest training neighbours, with kernel weights on cosine distance in standardized feature space. K, bandwidth and shrinkage λ are tuned on an inner 80/20 person split of the training persons. In regime C, the neighbours' general residual (their mean over seen products) is used, because their residual on the new product is unknown.
- **S2 (gradient boosting):** uses scikit-learn `HistGradientBoostingClassifier` instead of LightGBM. LightGBM needs `libomp`, which is not installed; `brew install libomp` would allow switching back. The number of trees is set by early stopping on an inner person split. Importance is permutation importance on held-out persons.
  - **In regime C:** the product id and raw log(reference price) are removed, because the raw reference price acted as a proxy for product identity and made S2 worse than B2. They are replaced by one feature with a monotone constraint, `avg_shopper_logit`, the B2 new-product prediction.
- **S3 (hierarchical Bayes):** PyMC model sampled with nutpie (Numba backend), using 4 chains × 500 draws after 500 tuning steps. `PYTENSOR_FLAGS=cxx=` is set because PyTensor's C compiler fails on this macOS (`ld: library 'd64' not found`).
  - **Deviation from the plan:** person price sensitivity is *additive*, not log-normal: `eta = a_j + u_i − (beta_j + b_i)·ratio + c_free·free`, with u_i and b_i drawn from Normal(Z·Γ, σ). The plan's multiplicative, positivity-constrained version did not converge (R-hat up to 4.4, hundreds of divergences, chains stuck), in both non-centered and centered forms. The additive version converges in all 10 fits (R-hat ≤ 1.01, 0 divergences). The cost is that a person×product slope can turn upward. We report how often that happens in the S3 diagnostics.
  - **Simplifications:** product terms depend on log(reference price) through a hierarchy, so new products in regime C are drawn from that hierarchy. No person×product interaction term v_ij is included.
  - **Warm start (regime B):** the posterior predictive over a person is a set of particles from the population model, reweighted by the likelihood of the k revealed decisions (importance sampling). No refit is needed.
  - **Caching:** posteriors are cached in `data/cache/s3/` by train-set signature + settings hash. `scripts/prefit_s3.py` fills the cache in parallel processes.
- **Warm start for S1/S2 (`WarmOffset`):** the base model's logit plus a per-person MAP intercept from the revealed decisions, with τ tuned on an inner split. This is the same mechanism as B2w, so any gain over B2w comes from the better base model.
- **Long runs** use `caffeinate -i` (`make stat`). Without it the Mac slept, and one fit took 10 h of wall time for 34 min of CPU.

## LLM-twin decisions (Milestone 4)

- **Released outputs** (`src/twin/llm/released.py`): pricing answers `{k}_Q295` are keyed by display slot and are mapped to products through `pricing` on (pid, slot). The dataset's own `responses_wave1_3_formatted.csv` agrees 100% with our `bought_w3`, which confirms the mapping. Released LLM answers agree about equally with waves 1–3 and with wave 4, because both waves show the same conditions. We score them against waves 1–3, like every other model. The answers are hard yes/no, so log loss uses an out-of-fold calibrated P(buy | LLM answer). Several specifications are incomplete (e.g. JSON Persona GPT-4.1-mini covers 998 persons; fine-tuning excludes its 500 training persons).
- **Client** (`src/twin/llm/client.py`): every call goes through `CachedLLM`. The cache key is sha256(request + sample index), with one JSON file per response in `data/cache/llm/`. Every live call is written to a ledger (`cost_ledger.jsonl`) with tokens and dollars. Errors, refusals and truncations are recorded and not cached. The API key is read from `.env`.
- **Prompt layout:** a fixed system prompt, then the persona block (prompt-cache breakpoint), then the task. All variants for one person share the cached ~38k-token persona prefix. The persona is the official waves 1–3 non-holdout persona text (`persona_text`); L2 uses demographics only. Prompts see only slot, product, category and price. A test asserts that flipping the answers leaves the prompt unchanged.
- **Wording:** the product, price and question copy the original survey. Answers use JSON structured outputs: `{id, buy, probability, reason}` per product.
- **Sampling deviation from the plan:** `temperature` cannot be set on the current Claude models (the API rejects sampling parameters), so the plan's "temperature 0" decision is replaced by one sample at the default setting. **L1** uses the stated probability. **L1-sampled** asks the same prompt 5 times and uses the share of "buy" answers; we also report the mean stated probability over the 5 samples. Thinking effort is `low` for all runs.
- **Models:** Claude Haiku 5.5 for bulk runs, Claude Sonnet 5.5 for the comparison run.
- **Person sample** (`llm_sample`): 60 persons per person fold, giving 300. It always includes the 20 smoke persons and is stratified on age band × income only (never on outcomes).
- **Regime C for LLM twins:** the LLM is never trained, so its regime C predictions are its regime A predictions on each person's 8 held-out products. They are compared with the statistical twins on exactly those rows.
- **Single-product prompts were chosen for the 300-person run.** On the smoke sample they were more accurate than the 40-products-at-once prompts (66% vs 60%) and took free items at a realistic rate (87% vs 48%). The batched prompt made the twin act like a shopper with a fixed budget.
- **Cost lesson.** Many parallel calls that share a persona prefix often miss the prompt cache, so the ~38k-token persona was re-written about 8 times per person instead of once. The observed cost was $0.00135 per single-product Haiku call (≈$0.054 per person per 40 products), not the ≈$0.0006 assumed. Option A cost $16.24 against a $10.74 estimate; all of Milestone 4 cost $19.73 including the smoke run. Future estimates use the observed per-call costs in the ledgers. Limiting persons in flight did not fix it; sending the first call for a person alone and waiting longer before the rest (or using the Batches API at 50% off) are the next things to try.

## Hybrid-twin decisions (Milestone 5)

- **Same 300 persons as M4.** Statistical bases are trained on all training persons (as in M3). Only the combiners (H3/H5) and the H4 calibration use the 240 training persons of the sample, because only they have L1 outputs.
- **Nested out-of-fold base predictions (H3/H5)** (`nested_s2.parquet`). For outer fold f and each other fold g, S2 is fit on persons outside {f, g} and predicts the sample persons of g:
  - regime A: all products;
  - regime B: WarmOffset with that person's own reveal mask;
  - regime C: products outside product folds {f, g}, predicting fold g's held-out products.
  The combiner for fold f never sees a fold-f outcome, neither directly nor through its base model. `StackHybrid.fit` asserts this.
- **H3 deviation from the plan.** The plan puts the L1 probability into S2 as a feature. Only 300 persons have L1, so that S2 would train on 240 persons instead of ~1,650. H3 instead stacks: a small monotone GBM on [S2 out-of-fold logit, L1 logit, price terms]. H5 is the logistic blend of the two logits.
- **H4.** No S3 refit is needed. Per person, a logistic curve fitted to L1's probabilities (given S3 posterior-mean product parameters) gives LLM-implied (u, b). A linear calibration against MAP (u, b) from the real decisions of training sample persons gives the prior shift and the reduced prior spread. Regime B then updates the prior by importance weighting, as in S3.
- **H1.** One Haiku call per person (all 2,058, Batches API, $5.45) scores 10 traits from 1 to 10, with a justification for each. The traits are appended to the S2 person features. **S3 + traits is implemented but not run** (`h1.s3: false`): it needs 10 new S3 fits (~3–4 h), and the S2 result decides whether that is worthwhile.
- **H2.** Product features: 8 PCA components of all-MiniLM-L6-v2 description embeddings, plus 8 LLM product attributes (Haiku, $0.005), among them `household_specific` and the LLM's typical-price belief. They are used in S2 C-mode next to the monotone average-shopper logit (regime C) and in place of the product id (regime A).
- **H6.** S2 predicts; Haiku writes a 2–3 sentence reason in the person's voice. Examples are in `results/m5_hybrid/h6_explanations.md`. The explanations are fluent even when the prediction is wrong, and they can invent habits that are not in the profile.
