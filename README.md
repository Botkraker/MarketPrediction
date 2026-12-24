<p align="center">
  <img src="docs/assets/door/hero.jpg" width="100%" alt="A blue studded Tunisian door with bougainvillea, showing 70.5%: 79 of 112 price moves, 2023-2026. A headline knocks. Which way does the stock go?">
</p>

<h1 align="center">Tunindex News</h1>

<p align="center">
  <em>Does the financial press move the Tunis Stock Exchange? We read 46,000 headlines to find out.</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.12-105cb0?style=flat-square" alt="Python 3.12">
  <img src="https://img.shields.io/badge/tests-153%20passing-105cb0?style=flat-square" alt="153 tests passing">
  <img src="https://img.shields.io/badge/core%20tests-pre--registered-105cb0?style=flat-square" alt="Core tests pre-registered">
  <img src="https://img.shields.io/badge/data-DVC%20on%20DagsHub-105cb0?style=flat-square" alt="Data on DagsHub via DVC">
  <img src="https://img.shields.io/badge/language-French%20news-105cb0?style=flat-square" alt="French news">
</p>

A 2025 study of Borsa Istanbul found that news sentiment helps predict the Turkish market.
This project asks the same question about Tunisia, a much thinner market where trading comes
in bursts and almost all financial news is written in French. If you already know recent
prices, does the news tell you anything more?

## Short answer

For the index, the news adds little or nothing. For single stocks it helps, in two ways: when it comes
out, and what a results title says.

### What the title says: right about 7 times in 10

When a company's results come out while the market is closed, and the title clearly says they
are good or bad, the stock's next move usually follows.

<table>
  <tr>
    <td width="50%"><img src="docs/assets/door/questions.jpg" alt="Four questions each headline must pass: which company, could anyone trade on it yet, is it about results, and did things get better or worse."></td>
    <td width="50%"><img src="docs/assets/door/example.jpg" alt="Example: a Land'Or headline about rising revenue, published before the market opened on 20 October 2026. The call was up and the stock closed 6.0% higher."></td>
  </tr>
</table>

<p align="center">
  <img src="docs/assets/door/mosaic.jpg" width="100%" alt="140 calls from 2023 to 2026 drawn as tiles: 79 right, 33 wrong, 28 where the price did not move.">
</p>

<p align="center">
  <img src="docs/assets/door/first_trade.jpg" width="100%" alt="Share of calls that were right, judged on trades before and after the headline: 70.5% on the first trade after it, between 43% and 56% on every other trade.">
</p>

| | Right |
|---|---|
| 2014-2022, used to build the rule | 65% |
| **2023-2026, tested once** | **70.5%** (79 of 112 moves, 95% interval 62% to 80%) |
| Same titles, judged 10 trades later | 47%, a coin flip |

The rule is a short list of French words. "Bénéfice net en hausse de 12%" means up, "Recul de 9%
du chiffre d'affaires" means down, and anything unclear gets no call. A machine-learning model
reading the same titles did about as well (71%), but not better.

**Why you can trust it**

- The rule and the definition of success were [written down](audit/PREREG_TITLES.md) and tagged
  in git (`prereg-titles-v1`) before 2023-2026 was scored.
- Separately written code gives the same 79 out of 112.
- Removing any single stock leaves the rate between 69% and 72%.
- Dealing the titles out at random did as well in only 4 of 20,000 tries.

**What it can't do**

- It predicts single stocks. For the Tunindex there is a hint, not a result (below).
- The 70.5% counts only days when the price moved. Of 100 calls, about 56 are right, 20 meet an
  unchanged price and 24 are wrong.
- It speaks rarely, about 38 times a year (71 with the extension below).
- It is not a trading strategy or investment advice. One trade later the rate falls to 56%, which
  could be chance, and opening prices and trading costs were not studied.

Read the full story in [title_direction.ipynb](title_direction.ipynb).

**Pushing the limits**

[title_direction_part2.ipynb](title_direction_part2.ipynb) works on each weakness. The new rules
were frozen (`prereg-titles-v2`) before being scored on 2023-2026, a period the original rule had
already been scored on.

| Limit | Result on 2023-2026 |
|---|---|
| Few calls | Adding the text model's confident calls gives 71 a year, still 70.8% right [64%, 77%]. On moves the original rule never called, it was right 71% of 100 times. |
| Unchanged prices | Skipping stocks that rarely move cuts them from 20% to 14%, with a hit rate of 70.9%. |
| Accuracy | With a figure above 30% in the title, 14 of 16 moves were right. Too few to trust the exact number. |
| Catching the move | In 2014-2020, about 60% of it came after the opening price. Later opening prices in the data are unreliable. |
| The index | 74% right on confident days, but always saying "up" on those days gives 71%. Not proven. |

**The fresh test.** Titles from 16 September to 22 December 2026, data nothing here had used, were
run once: the original rule was right on **7 of 9 moves** (supported; 95% interval 50% to 100%).
All nine calls were "up", so it does not yet show that the rule can call a fall on new data.

### When it comes out: bigger moves after the close

When a listed company is in the news after the market closes at 14:10, its next trade moves
more than its recent volatility would predict. The extra movement is about 40% of an average
move. We found it in 2016-2020, confirmed it in 2021-2022, and confirmed it again on
2023-2026 prices whose returns nobody had looked at before the test was written down and
frozen. News
published during trading hours shows no effect we could detect.

| Period | News after the close | News before the close |
|---|---|---|
| 2016-2020 (where the test was designed) | +34% [+25%, +43%] | +4% [−2%, +10%] |
| 2021-2022 (held back, first check) | +47% [+27%, +68%] | +9%, unclear |
| 2023-2026 (new prices, second check) | **+43% [+30%, +56%]** | +6% [−5%, +18%] |

Each number is how much bigger the next move is, as a share of an average move, after
allowing for the stock's own recent swings. Brackets are 95% intervals. Before running
anything we agreed that an effect under 10% would not be worth reporting.

A general tone score is a different story. Sentiment scores from a French language model
never improved a forecast of the index at any horizon we tried, and a word list chosen by
how prices actually reacted did no better for individual stocks.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/h3_effects_dark.svg">
    <img src="docs/assets/h3_effects.svg" width="860" alt="Effect of adding news sentiment on four forecasts, each with a 95% interval. Next session: slightly worse with news. 5 sessions: about zero. 20 sessions: slightly better, with a wide interval. Firm crash warning: slightly better, with an interval that includes zero. Every interval crosses zero.">
  </picture>
</p>

Each dot shows how much a forecast changes when sentiment is added, with its 95% interval.
Every interval crosses zero, and every estimate is smaller than the effect the test could
have detected (the grey tick).

Prices on their own are useful. A model that sees only past prices flags stocks about to
fall more than 12% within 20 trading days at 2 to 2.5 times the base rate, roughly three
weeks ahead. That also held on the 2023-2026 prices.

The full write-up is in [docs/REPORT.md](docs/REPORT.md).

## Forecasting and anomalies from the close alone

[tunindex_forecast_anomalies.ipynb](tunindex_forecast_anomalies.ipynb) is a second, self-contained
look at the same market. It uses only the daily close, fits ARMA, ARIMA, SARIMA, ARCH and GARCH
models, flags the days they did not expect, and checks those days against the news titles. It
is exploratory: unlike the tests below, it was not pre-registered. Details are in AUDIT_REPORT,
section TS.

| Question | Result |
|---|---|
| Next-day return, 2019-2026 | ARMA(1,0) explains about 9% of the variance [4%, 14%]; the more complex models do no better |
| Next-day risk, 2019-2026 | GARCH(1,1) beats a moving-average rule; its 95% range held 94.9% of days |
| Abnormal days since 2014 | 21 of 3,160 sessions at the 1% level |
| Do titles explain them? | No better than chance for the index |
| Single stocks | after company news published once the market has closed, an unusual next move is 4.7 times as common [3.6, 6.0], though about 95% of such news is followed by an ordinary move |

## Turkey and Tunisia side by side

| | Borsa Istanbul (Ibrahim, Khan & Kaplan, 2025) | Tunis Stock Exchange (this project) |
|---|---|---|
| Market | liquid emerging market | thin frontier market, return autocorrelation +0.26 |
| News | domestic and international outlets | about 46,000 headlines, 98% in French |
| Sentiment model | FinBERT (English finance) | CamemBERT fine-tuned on French market headlines |
| Does sentiment help? | yes | no measurable gain |
| Do international outlets matter more? | yes | could not be tested: too few English headlines, and the French model reads English as neutral |
| What else matters | not tested | timing: company news after the close is followed by a bigger next move |

## How the tests were run

Apart from the exploratory notebook above, every test was written down and tagged in git before we looked at the data that would judge
it. Each one was built on an early period and then run once on a later period kept aside
for that purpose. Before a result counted, the code had to recover a fake signal planted in
the data and had to ignore news shifted to the wrong dates. Each test also fixed in advance
the smallest effect worth caring about, so a "no" could be told apart from "too little data
to say".

The plan and every decision along the way are recorded in [audit/AUDIT_REPORT.md](audit/AUDIT_REPORT.md),
with the pre-registrations next to it in [audit/](audit/).

<details>
<summary><strong>Every test and its result</strong></summary>

<br>

| Question | Result | Details |
|---|---|---|
| Does daily sentiment improve next-day up/down prediction of the index? | No. Every sentiment version scored below the price-only model (ROC-AUC 0.607). | AUDIT §8h.7 |
| Do some outlets help more than others? | Unclear. No French outlet helped; the English ones had too few headlines to test. | AUDIT §8i.6 |
| Does sentiment help a drop / flat / rise forecast at 1, 5 or 20 days? | Unclear at every horizon. All intervals cross zero. | AUDIT §H3 |
| Does the amount of news help forecast index volatility? | No effect worth having, in both periods. | AUDIT §P1 |
| Do company news days move that company's next trade more? | Yes, in all three periods (+12%, +18%, +15.5%). | AUDIT §P2, §F2.4 |
| Is that because of news published after the close? | Yes (table above). | AUDIT §P2t, §F2.4 |
| Does a word list learned from price reactions add anything? | No gain worth having. | AUDIT §P3 |
| Does a clear results title predict whether the stock rises or falls next? | Yes, 70.5% of moves when the market was shut. | AUDIT §TD |
| Can past prices alone warn of a big drop in a stock? | Yes, at 2 to 2.5 times the base rate. | AUDIT §W, §F2.4 |

</details>

## Data

| Source | Language | Size |
|---|---|---|
| ilboursa, Kapitalis, L'Economiste Maghrébin, La Presse, TAP | French | 44,977 headlines |
| The Guardian, New York Times, The Economist | English | 1,036 headlines |
| Tunindex daily prices, 2010-2026 | | 4,167 sessions |
| Stock prices, 88 listed companies, 2010-2022 | | 187,987 rows |
| Stock prices from ilboursa, 82 companies, July 2022 to September 2026 | | 59,980 rows |

Only ilboursa publishes the time of each headline, which is what made the after-close test
possible.

Two problems turned up along the way. The scraped "Assabah" was the Moroccan newspaper, not
the Tunisian one, so it was dropped, which leaves no Arabic source. And 19 days in the index
file are copies of the previous day (mostly public holidays), so they are removed.

The data is versioned with DVC on DagsHub rather than stored in git.

<details>
<summary><strong>How the sentiment labels were made</strong></summary>

<br>

Each headline was labelled for its likely effect on Tunisian listed shares, which is not the
same as whether it sounds positive.

- 2,930 headlines were labelled by two local language models (qwen2.5-7b and ministral-8b),
  and their disagreements were resolved.
- 150 were labelled by a person. These are used only to grade the models, never to train
  them.
- 1,800 headlines from 2014-2018 were labelled by a third language model, so that the early
  yearly models had enough examples. It was graded first on the 150 human labels and agreed
  with them more closely than either local model (quadratic κ 0.756 against 0.676). It saw
  neither the date nor the outlet.

A CamemBERT model trained on these labels scores every headline. Each year's scores come
from a model trained only on earlier labels.

</details>

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
dvc pull                          # data from DagsHub
python3 -m pytest preprocessing   # 153 tests
python3 preprocessing/h3.py       # the sentiment forecasts, about 4 minutes on a CPU
OMP_NUM_THREADS=1 python3 preprocessing/f.py --check   # the company-news test, about 3 minutes
```

<details>
<summary><strong>Full pipeline</strong></summary>

<br>

```bash
# corpus
python3 preprocessing/clean.py && python3 preprocessing/relevance.py && python3 preprocessing/dedup.py

# sentiment model (GPU; on Colab use colab/h3_camembert_v3.ipynb, which resumes after a disconnect)
python3 preprocessing/camembert_clf.py --gold data/curated/sentiment_gold_v3.csv \
    --split data/curated/sentiment_gold_v3_split.csv --out data/curated/finetune/eval.json
python3 preprocessing/score_corpus.py --model camembert --min-train 700 \
    --gold data/curated/sentiment_gold_v3.csv --split data/curated/sentiment_gold_v3_split.csv \
    --output data/curated/04_scored_v3_camembert.parquet \
    --metadata data/curated/04_scored_v3_camembert_metadata.json

# hypotheses
python3 preprocessing/hypothesis_tests.py   # H1
python3 preprocessing/outlet_ranking.py     # H2
python3 preprocessing/h3.py                 # H3

# audit and figures
python3 audit/build_audit.py
python3 docs/make_figures.py
```

</details>

A few rules hold everywhere, because breaking any of them gives a result that looks fine and
is wrong:

- News dated on day D only predicts sessions after D, unless its publication time is known.
- Each year's sentiment comes from a model trained only on earlier labels.
- Returns are close to close. In a third of rows the index file's `open` column repeats the
  previous close.
- The 150 human labels are used for grading only.
- Every comparison uses the same trading sessions for both models, with block-bootstrap
  intervals and a correction for running several tests.

## Repository

```
scrapers/        one scraper per outlet, plus Tunindex and stock prices
preprocessing/   corpus, labels, sentiment model, tests of each question, unit tests
audit/           data audit, pre-registrations, AUDIT_REPORT.md
colab/           GPU notebook for training and scoring
docs/            final report, PRD, pipeline reference, README figures and make_door_art.py
title_direction.ipynb   company titles and the direction of the next move
title_direction_part2.ipynb   the same rule, pushed on its limits
tunindex_forecast_anomalies.ipynb   forecasts, anomalies and news titles, in one notebook
TsEDA.ipynb      time-series exploration
```

## Limits

The English outlets could not be tested and there is no Arabic source, so the comparison
the Turkish study cared most about could not be made. Most training labels come from
language models, so the sentiment result is a result for this particular scorer.

The timing result leans on ilboursa. It is the only outlet with publication times, it
carries about 71% of company news, and it also supplied the 2023-2026 stock prices. Stock
prices are not adjusted for dividends; one-day moves beyond ±10% are filtered out instead.
News published during trading hours was never measured precisely enough to rule out a small
effect. More in [docs/REPORT.md](docs/REPORT.md), section 6.

## Reference

Ibrahim, Khan & Kaplan (2025). *Borsa Istanbul Review*, 25.

<p align="center"><sub>Yassine Ben Sassi</sub></p>
