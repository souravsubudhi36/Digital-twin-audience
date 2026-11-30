# Hybrid Digital Twin on Twin-2K-500: Implementation Plan

This file is a build plan for Claude Code. Put it in the root of an empty repo and tell Claude Code:
"Read HYBRID_TWIN_PLAN.md and implement it milestone by milestone. Stop after each milestone, show me the results, and wait for my go-ahead."

---

## 0. Goal

Build and evaluate **hybrid digital twins** on the public Twin-2K-500 dataset that predict each person's **purchase decisions in the pricing study** (buy / no-buy for a product at a given price), and compare them against:

- simple baselines,
- pure statistical twins,
- pure LLM twins,
- the human test-retest ceiling.

The final output is a report answering: **Does combining an LLM with a statistical model predict individual and segment-level purchase behavior better than either alone, and where does each approach fail?**

Secondary goal (stretch): repeat the evaluation on the behavioral-economics (heuristics and biases) holdout tasks.

## 1. Background the agent needs

- Dataset: Hugging Face `LLM-Digital-Twin/Twin-2K-500`. Reference code: https://github.com/tianyipeng-lab/Digital-Twin-Simulation. Paper: arXiv 2505.17479.
- 2,058 US participants, 4 survey waves, 500+ questions (demographics, 19 personality scales, cognitive tests, economic preferences, behavioral experiments, and a pricing study).
- **Pricing study:** each participant made buy / no-buy decisions on 40 products, each shown at a randomly selected price. Asked in wave 3, repeated in wave 4 with the same conditions.
- **Holdout design used by the authors:** twins are built from waves 1–3 *excluding* holdout items. Holdout ground truth = waves 1–3 answers to the heuristics-and-biases tasks and the pricing study. Wave 4 = retest of those same items, used only for the human test-retest ceiling.
- Published reference numbers (across all 17 holdout tasks, not pricing only): random ≈ 59.2%, best LLM twins ≈ 71–72%, human test-retest ≈ 81.7%. Their accuracy metric: binary = exact match; numeric = 1 − |pred − truth| / range.
- Known LLM-twin failure: twins' average demand curves were not fully downward-sloping because of how they answered for **free (price = 0) products**. Check for this explicitly.

## 2. Ground rules for the agent

1. **Inspect before assuming.** Do not hardcode column names, file names or question IDs from this plan. Discover the real schema first (Milestone 1) and record it in `docs/DATA_NOTES.md`.
2. **No leakage, ever.** Features for a person may only come from their waves 1–3 *non-holdout* answers. Never use wave 4 answers, or any pricing-study answers of a test person, as features (except in the explicit "warm-start" regime in §6, and only the revealed items). Note: the `full_persona` subset uses wave 4 answers where questions repeat, so **do not build features from `full_persona`** for evaluation. Use the wave-split files. Write an automated test that fails if any holdout item appears in a person's feature text or feature table.
3. **Splits are by person.** All training and tuning happens on training persons; test persons are never seen during fitting or hyperparameter selection.
4. **Cost control for LLM calls.** All LLM calls go through one cached client (cache key = hash of model + prompt + params). Run every LLM step first on a 20-person smoke sample. Print an estimated cost before any run over 100 persons and **ask me before spending more than $20** in a single run.
5. **Reproducibility.** Fixed random seeds, config in YAML, every experiment writes its config and metrics to `results/<experiment_name>/`.
6. **Stop at the end of each milestone**, summarize results in plain language, and wait for confirmation.

## 3. Tech stack

- Python 3.11+, managed with `uv` or Poetry.
- Data: `datasets` (Hugging Face), `pandas`, `pyarrow`.
- Models: `scikit-learn`, `lightgbm`, `pymc` (+ `arviz`), optionally `pymc-marketing`.
- Embeddings: `sentence-transformers` (local, e.g. `all-MiniLM-L6-v2`).
- LLM: provider-agnostic client wrapper. Default to the Anthropic API with model names set in config (bulk runs on a cheaper model, e.g. `claude-haiku-5-5`; comparison runs on a stronger one, e.g. `claude-sonnet-5-5`). API key from `.env`, never committed.
- Testing: `pytest`. Plots: `matplotlib`. Reports: Markdown.

## 4. Repo structure

```
hybrid-twin/
├── HYBRID_TWIN_PLAN.md
├── configs/                 # YAML configs per experiment
├── data/raw/                # downloaded dataset (gitignored)
├── data/processed/          # tidy parquet tables
├── docs/DATA_NOTES.md       # discovered schema, quirks, decisions
├── src/twin/
│   ├── data/                # download, parse, build tables, splits
│   ├── features/            # person features, product features
│   ├── llm/                 # cached client, prompts, parsers
│   ├── models/              # baselines, statistical, llm, hybrid
│   ├── eval/                # metrics, aggregate checks, bootstrap
│   └── report/              # plots and markdown report
├── scripts/                 # CLI entry points per milestone
├── tests/
└── results/
```

Provide a `Makefile` (or `justfile`) with targets: `data`, `features`, `baselines`, `stat`, `llm`, `hybrid`, `eval`, `report`, `test`, `smoke`.

## 5. Data model (tidy tables to produce)

Build these in `data/processed/` (names are suggestions; adapt to the real data):

- **`persons`**: `pid`, demographics (region, sex, age band, education, race, marital status, religion, party, income band, ideology, household size, employment).
- **`person_items`**: long table of every non-holdout waves 1–3 item: `pid`, `item_id`, `block` (e.g. Big Five, tightwad scale), `question_text`, `answer_raw`, `answer_numeric` (where sensible).
- **`trait_scores`**: per-person scale scores (Big Five, need for cognition, minimalism, green values, tightwad/spendthrift, need for uniqueness, maximization, risk aversion, loss aversion, present bias, financial literacy, numeracy, CRT, etc.). Use the scoring rules in the paper's appendix where possible. Where a score is hard to reconstruct, fall back to averaging the scale's items with reverse-coding, and document the choice.
- **`persona_text`**: per-person text of non-holdout waves 1–3 Q&A (for LLM prompts).
- **`products`**: `product_id`, product description text as shown to participants, and any category info that can be derived.
- **`pricing`**: long table `pid`, `product_id`, `price`, `bought_w3` (ground truth), `bought_w4` (retest).
- (Stretch) **`hb_tasks`**: heuristics-and-biases holdout answers, waves 1–3 and wave 4, with condition assignments.

Sanity checks to print and save: number of persons (expect 2,058), products (expect 40), pricing rows per person (expect 40), price range and number of distinct prices, share of zero-price rows, overall buy rate, buy rate by price bucket, and **wave 3 vs wave 4 agreement rate** (this is the test-retest ceiling for pricing).

## 6. Evaluation regimes

Implement all three. Each answers a different business question.

**Regime A: cold-start twins (main regime).**
5-fold cross-validation **by person**. For test persons, the model sees only their non-holdout waves 1–3 data and must predict all 40 pricing decisions. Business meaning: "a new customer filled in a survey; predict what they'll buy."

**Regime B: warm-start twins.**
For test persons, reveal *k* of their 40 pricing decisions (k ∈ {5, 10, 20}, chosen at random, stratified by price) and predict the remaining 40 − k. Business meaning: "we have a little purchase history for this customer."

**Regime C: new products.**
5-fold cross-validation **by product** (8 products held out per fold), within training persons' data, then predict held-out products for all persons. Product identity can't be used for held-out products; only product features (description embedding, price). Business meaning: "will this brand-new product sell?"

## 7. Models to build

### 7.1 Baselines (Milestone 2)

- **B0 Random:** predict buy with p = 0.5.
- **B1 Population rate:** overall buy rate.
- **B2 Product × price model (no person info):** logistic regression on product fixed effects + price (+ log price, zero-price flag). This is the "average shopper" model. It is the most important baseline: a twin that can't beat it isn't modeling individuals.
- **Ceiling: human test-retest:** wave 3 vs wave 4 agreement (computed, not modeled).

### 7.2 Statistical twins (Milestone 3)

- **S1 k-nearest neighbors:** similarity on standardized trait scores + demographics; predict from neighbors' decisions on the same product, weighted by price proximity. Tune k on training folds.
- **S2 Gradient boosting:** LightGBM on [person features] + [product features] + price, with interaction capacity. Report feature importance.
- **S3 Hierarchical Bayesian logistic choice model (PyMC):**
  - P(buy_ij) = logistic(a_j + u_i + v_ij − b_i × price_ij)
  - a_j: product intercept. u_i: person's general propensity to buy. b_i: person's price sensitivity (constrain positive, e.g. log-normal).
  - Person parameters linked to traits: u_i ~ Normal(Γ_u · z_i, σ_u), log b_i ~ Normal(Γ_b · z_i, σ_b), where z_i = standardized trait + demographic features.
  - Optional v_ij: low-rank person × product interaction (latent factors).
  - Cold-start prediction for a new person uses Γ · z_i and integrates over σ. Warm-start updates with revealed decisions.
  - Use NUTS if feasible; fall back to ADVI for speed and document it. Report convergence diagnostics (R-hat, ESS).
  - Output per person: posterior predictive buy probability per product and price, plus an individual demand curve with credible intervals.

### 7.3 LLM twins (Milestone 4)

- **First, reuse the dataset's released LLM simulation outputs** (GPT-4.1 / 4.1-mini / Gemini predictions on wave 4 questions) as a free LLM baseline. Map them to the pricing items and evaluate before spending on new calls. Document whether they align with the waves 1–3 ground truth or wave 4.
- **L1 LLM twin (own runs):** system prompt modeled on the paper's ("answer as the individual described in the persona profile, consistent with their past answers"). Input: the person's non-holdout persona text + one pricing question (product description, price). Output: strict JSON `{"buy": true|false, "probability": 0.0–1.0, "reason": "<one sentence>"}`. Temperature 0 for the decision; also store the stated probability.
  - Batch all 40 products for a person into one call if accuracy is comparable (test on the smoke sample), to cut cost.
  - Variant **L1-sampled:** temperature ~0.7, 5 samples, use the share of "buy" as the probability. Compare calibration with stated probability.
- **L2 Generic persona (control):** same prompt but with only demographics, no personal answers. Measures how much the real personal data adds.
- Start on a stratified sample of 300 test persons; expand only if results justify the cost.

### 7.4 Hybrid twins (Milestone 5): the core of the project

Implement and compare these strategies. Each is a different way of combining the two worlds.

- **H1 LLM-extracted traits → statistical model.**
  One LLM call per person reads their persona text (including open-ended answers) and outputs a fixed JSON of consumer-relevant latent traits, scored 1–10 with a one-line justification: price consciousness, deal seeking, brand loyalty, novelty seeking, health orientation, environmental concern, impulsiveness, quality focus, convenience focus, social influence. Add these to z_i in S2 and S3. Cheap (one call per person) and works for cold start.
- **H2 Product embeddings → statistical model.**
  Embed each product description (sentence-transformers, optionally plus an LLM-generated attribute JSON per product: category, necessity vs. indulgence, typical price, health/eco claims). Replace product fixed effects with these features. Essential for Regime C (new products).
- **H3 Stacking.**
  Use the L1 probability as an input feature to S2 (and as a covariate in S3). Requires L1 outputs for training persons too, so run on the sampled subset only and compare on the same subset.
- **H4 LLM as Bayesian prior.**
  In S3, center each person's u_i and b_i on values implied by their L1 predictions (fit a person-level logistic curve to L1's 40 probabilities), then update with data. Most useful in Regime B.
- **H5 Calibrated blend.**
  p = σ(w1·logit(p_stat) + w2·logit(p_llm) + c), weights fit on training persons. Report learned weights per regime.
- **H6 Explanation layer (qualitative, not scored).**
  For a sample of persons, the statistical model provides the prediction and the LLM writes the "why" in the person's voice, given their profile and the predicted decision. Save examples for the report.

## 8. Metrics

### Individual level

- Accuracy (threshold 0.5) and **Twin-2K-500's accuracy metric** for comparability.
- **Normalized accuracy** = model accuracy / test-retest accuracy.
- Log loss, Brier score, AUC.
- Calibration: reliability curve and expected calibration error.

### Aggregate (segment and market) level

- **Demand curves:** share buying vs. price per product (bin prices if needed), model vs. ground truth. Report mean absolute error of share, and slope agreement.
- **Downward-sloping check:** flag any product where the predicted curve rises with price, and report behavior at price = 0 separately.
- **Spread check:** compare the distribution across persons of individual buy rates (variance, 10th/90th percentiles). Do twins compress variety?
- **Segment curves:** tertiles of income, tightwad score, green values, and age band. Do twins reproduce real segment differences in price sensitivity?
- **Price elasticity** per segment from S3 vs. empirical.

### Uncertainty and comparison

- Bootstrap (by person, 1,000 resamples) 95% CIs for all headline metrics.
- Paired bootstrap for differences between the best hybrid and the best single approach.

## 9. Tests (pytest)

- **Leakage:** no holdout item IDs or holdout question text in any person's feature table or persona text; test persons absent from training folds.
- **Schema:** expected row counts and value ranges in processed tables.
- **Metrics:** unit tests against hand-computed examples (including the Twin-2K-500 accuracy formula).
- **LLM parser:** handles malformed JSON, retries, and records failures instead of silently dropping them.
- **Determinism:** same config and seed reproduce the same statistical-model metrics.
- **Smoke test:** full pipeline on 20 persons runs end to end in a few minutes.

## 10. Milestones and acceptance criteria

| # | Milestone | Done when |
|---|---|---|
| 1 | **Data discovery & tidy tables** | Dataset downloaded; `DATA_NOTES.md` documents real schema, holdout items, pricing format, zero-price items; tidy tables built; sanity checks printed; leakage test passes; test-retest ceiling for pricing computed. |
| 2 | **Baselines & evaluation harness** | B0–B2 run in Regimes A, B and C; all metrics and bootstrap CIs produced; first results table. |
| 3 | **Statistical twins** | S1–S3 run in all regimes; S3 diagnostics reported; individual demand curves plotted for 5 example persons. |
| 4 | **LLM twins** | Released LLM outputs evaluated; L1 and L2 run on smoke sample, then on 300-person sample after my approval; cost logged. |
| 5 | **Hybrid twins** | H1–H5 implemented and evaluated on the same person sample as Milestone 4; H6 examples saved. |
| 6 | **Report** | `results/REPORT.md` with the results tables, plots and conclusions described below. |
| 7 (stretch) | **Heuristics & biases tasks** | Repeat L1, best statistical and best hybrid on the behavioral-economics holdout tasks; check which classic effects each approach reproduces. |

## 11. Final report contents

`results/REPORT.md` should include:

1. **Main results table:** all models × regimes, with accuracy, normalized accuracy, log loss, Brier, AUC and 95% CIs.
2. **Demand-curve plots:** ground truth vs. B2 vs. best statistical vs. L1 vs. best hybrid, for 6 representative products.
3. **Spread and segment plots:** do the twins preserve variety and segment differences?
4. **Calibration plots.**
5. **Cost and runtime** per approach (LLM spend, compute time).
6. **Where each approach fails:** zero-price items, specific products, specific segments.
7. **Plain-language conclusions:**
   - Does personal data beat the "average shopper" model (B2)?
   - Does the LLM add value over statistics, and in which regime?
   - Which hybrid strategy is best, and is the gain statistically meaningful?
   - What does this imply for a real-world product (e.g. which design to use for a new Indian panel survey)?

## 12. Things to watch for

- **Class imbalance** in buy/no-buy: report balanced metrics alongside accuracy.
- **Product effects dominate:** much of the predictive power may come from product and price alone. That's why B2 is the bar to beat.
- **Prompt sensitivity:** test 2 prompt phrasings and option orderings on the smoke sample; report the variance.
- **LLM positivity bias:** check whether LLM twins systematically overstate buying.
- **Same-model correlation:** many LLM twins from one model are not independent people; the spread check catches this.
- **Dataset license and attribution:** cite the Twin-2K-500 paper in the report.
