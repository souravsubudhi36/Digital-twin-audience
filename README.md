# Hybrid digital twins: LLM + statistics on Twin-2K-500

Can a large language model (LLM), combined with a statistical model, predict whether a specific person will buy a product at a given price better than either approach alone? And where does each approach fail?

This repository answers that question on the public [Twin-2K-500](https://huggingface.co/datasets/LLM-Digital-Twin/Twin-2K-500) dataset (Toubia et al., 2025). The dataset covers 2,058 US adults who answered four survey waves. One wave is a pricing study: 40 grocery products, each shown at a random price between 0 and 2× its reference price, with a buy / don't-buy answer.

**Full report with all tables and figures: [`results/REPORT.md`](results/REPORT.md)**

![Best model of each family](results/report/fig1_headline.png)

## Key findings

| Question | Answer |
|---|---|
| Does personal survey data beat an "average shopper" price model? | **Yes, modestly.** On new customers the best statistical twin (S2) is right **75.6%** of the time vs **74.0%** for the average-shopper model (+1.6 points, 95% CI +0.8 to +2.4). People repeat their own answers only 84% of the time, so S2 reaches about 90% of that human ceiling. |
| Is an LLM twin alone good enough? | **No.** A Claude Haiku 5.5 twin reading each person's full survey profile scores **72.2%**. It buys too rarely (38% vs 44% predicted buy rate), makes people too similar, and changes about 1 answer in 4–5 when only the prompt wording or product order changes. |
| Does the LLM help when combined with statistics? | **Not for people, yes for products.** Every way of feeding the LLM's view of a *person* into the statistical model ties with statistics alone. For a **new product the model has never seen**, describing it with text embeddings and LLM-rated attributes (hybrid H2) is the only combination that beats the best single model with statistical confidence (log loss 0.544 vs 0.559). |
| What helps most? | **A few real choices.** With 10 revealed purchase decisions per person, every good model reaches about 77.5%, more than any LLM signal adds. |
| Cost | All LLM work cost **$25.40**. The statistical models run on a laptop. |

**Practical takeaway:** build the twin with statistics first, on a rich profile questionnaire with randomized prices. Collect 5–10 real decisions per panelist. Use the LLM to describe *products*, not to imitate *people*.

### Where each approach fails
- **LLM twin:** applies real-world logic that survey answers don't follow. It said "buy" ground coffee for 272 of 300 people (33% actually did) and "no" to wet cat food for 250 of 300 because "they have no pet" (43% said yes). Its stated probabilities are poorly calibrated (ECE 0.069 vs 0.008 for S2).
- **Free items:** asking about 40 products in one prompt makes the LLM refuse free items half the time. Asking about one product per call fixes it (87% take free items; real people: 80%).
- **Statistical twins:** weakest on products whose purchase depends on needs the survey doesn't record (pets, babies, habits). Every twin makes people more alike than they really are.

## Comparison with related work

[simulated-crowds-eval](https://github.com/Puneet-Bajaj-IITM/simulated-crowds-eval) studies the same dataset and covers pricing in an exploratory analysis. Where the two projects measure the same thing, the numbers agree closely. That is an independent check on both pipelines.

| Approach | Their result | Ours |
|---|---|---|
| Guess the typical answer | 56.9% | 56.5% (B1) |
| Product + price model | 73.2% | 73.6% (B2) |
| Price model + the person's own pricing answers | 77.0% (32 answers) | 77.5–77.8% (20 answers) |
| Released GPT-4.1-mini digital twin | 66.6% | 67.1% |
| Released GPT-4.1-mini, demographics only | 58.5% | 58.5% |
| Fresh LLM twin, full persona | 71.4% (Gemini, 200 people) | 72.2% (Claude Haiku 5.5, 300 people) |
| Human retest ceiling | 83.9% | 83.9% |

The one apparent difference, their "statistical twin" at 57.5% vs our 75.3–75.6%, is a matter of definition. Theirs matches people on survey answers only and ignores product and price. Ours builds on the price model and adds personal information. Taken together: survey answers alone say almost nothing about pricing decisions, but help on top of a good product-and-price model. Their numbers are taken from their repository and were not rerun. They use wave 4 as the answer key; we use wave 3 (the released twin scores 67.1% vs 66.9% either way).

## How it works

Three evaluation settings, always split **by person** so no test person's answers are seen during training:

| Setting | What the model knows about the test person |
|---|---|
| **A** new person | survey answers only |
| **B** warm start | survey answers + 5 / 10 / 20 of their real pricing decisions |
| **C** new person and new product | survey answers; 8 of the 40 products are also held out |

| Family | Models |
|---|---|
| Baselines | B0 coin flip · B1 population buy rate · B2 average shopper (product + price) · B2s (+ product-specific price slopes) · B2w (+ person offset from revealed choices) |
| Statistical twins | S1 look-alikes (kNN) · S2 gradient-boosted trees · S3 hierarchical Bayes (PyMC / NUTS) |
| LLM twins | L1 Claude Haiku 5.5 with the full persona, one product per call · L2 demographics only · released GPT-4.1 / 4.1-mini twins from the dataset |
| Hybrids | H1 LLM-rated personality traits → S2 · H2 product embeddings + LLM product attributes → S2 · H3 stacking · H4 LLM as Bayesian prior for S3 · H5 calibrated blend · H6 LLM explanations (not scored) |

**No-leakage rules** (checked by automated tests in `tests/`): features and prompts use only waves 1–3 non-holdout answers, never the dataset's `full_persona` text and never wave 4. All tuning uses training persons only. Combiners are trained on nested out-of-fold predictions.

Metrics: accuracy, accuracy normalized by each person's own test–retest agreement, log loss, Brier score, AUC and calibration error, with 95% confidence intervals from 1,000 person-level bootstrap resamples. LLM and hybrid comparisons use a stratified sample of 300 persons; statistical models are also evaluated on all 2,058 (report appendix A).

## Repository layout

```
configs/          YAML configs for each milestone (seeds, folds, model settings, LLM prices)
src/twin/
  data/           download, tidy tables, person-level folds
  features/       person traits, LLM-rated traits, product embeddings / attributes
  models/         baselines, kNN (S1), gradient boosting (S2), Bayes (S3), hybrids (H1–H5)
  llm/            cached Anthropic client (+ Batches API), prompts, parsing, released twin outputs
  eval/           regimes, metrics, bootstrap, aggregate checks
  report/         plots
scripts/          one entry point per milestone (run_baselines, run_stat, run_llm, run_hybrid, make_report)
tests/            leakage, metrics, regimes, models, LLM parsing / cache, hybrid tests
results/          per-milestone results (results.md, metrics.json, figures) and REPORT.md
docs/DATA_NOTES.md  data inspection notes and design decisions per milestone
HYBRID_TWIN_PLAN.md the original project plan
```

## Reproduce

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
make data        # Milestone 1: download Twin-2K-500 and build tidy tables (~700 MB in data/)
make baselines   # Milestone 2
make stat        # Milestone 3 (each S3 hierarchical-Bayes fit takes ~30 min)
make llm         # Milestone 4: score the released GPT twins; evaluate cached LLM answers
make hybrid      # Milestone 5: free steps
make report      # Milestone 6: results/REPORT.md and figures
make test
```

**LLM steps cost money and need an API key.** Copy `.env.example` to `.env` and set `ANTHROPIC_API_KEY` (`.env` is git-ignored). The LLM response cache (`data/cache/`) and the raw/processed data are not in the repository, so the paid steps must be run again:

```bash
uv run python scripts/run_llm.py estimate --variants L1_single L2_single   # prints the expected cost first
uv run python scripts/run_llm.py smoke                                     # 20-person test
uv run python scripts/run_llm.py full --variants L1_single L2_single       # 300-person run (~$16 with Claude Haiku 5.5)
uv run python scripts/run_hybrid.py traits --estimate
uv run python scripts/run_hybrid.py traits --full --yes   # LLM traits for 2,058 persons via the Batches API (~$5.50)
uv run python scripts/run_hybrid.py products --attributes
uv run python scripts/run_hybrid.py explain
```

LLM sampling is not exactly repeatable (current Claude models don't accept a temperature setting), so rerun LLM numbers will differ slightly. All seeds for the statistical models are fixed in the configs.

## Limitations

- US online panel; hypothetical purchase questions, not real transactions.
- LLM and hybrid comparisons use 300 persons; per-product results in setting C rest on ~60 persons each.
- Only Claude Haiku 5.5 was run at scale. A 20-person test suggested Claude Sonnet 5.5 is about 7 points more accurate, but the 300-person run (≈ $33) was not done.
- Other deviations from the plan are listed in section 9 of the report.

## Citation

Dataset: Toubia, O., Gui, G. Z., Peng, T., Merlau, D. J., Li, A., & Chen, H. (2025). *Twin-2K-500: A Dataset for Building Digital Twins of 2,000 People.* Hugging Face dataset `LLM-Digital-Twin/Twin-2K-500`; https://arxiv.org/abs/2505.17479
