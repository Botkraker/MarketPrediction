# Pre-registration 2: working on the limits of the title rule

Written 2026-12-23, before downloading anything dated after 15 September 2026 for this test
and before scoring R1-R4 on 2023-2026. Tag `prereg-titles-v2`. Code:
`title_direction_part2.ipynb`, which reuses the frozen code of `title_direction.ipynb`.

## Two test periods
- **Fresh:** titles published from 2026-09-16 to 2026-12-22. No model, rule or person in this
  project has used their price reactions. The clean test, but small: about 10 to 20 calls for
  rule A. It can support or contradict the result; it cannot settle it alone.
- **Second look:** 2023-01-01 to 2026-09-15. Rule A was already scored there (70.5%), so R1 to
  R3, which build on A, are not independent of that result.

## Rules, chosen on 2014-2022
| | Limit it addresses | Design result |
|---|---|---|
| A | the original rule, unchanged | 65.2% |
| R1 | accuracy: A, only when the title's figure is above 30% | 74.6% |
| R2 | coverage: A, or the text model's most confident fifth | 65.8%, about 100 calls a year |
| R3 | unchanged prices: A, only stocks unchanged on at most 30% of their last 20 trades | 65.9%, 13% flat |
| R4 | the index: titles and past prices, most confident fifth, next-session direction | 69.4% against 61.5% for past prices only |

These were picked after looking at about 25 cuts of the design data, so their design numbers
are optimistic.

## Decisions
- **A on fresh:** SUPPORTED if the hit rate is at least 60%; CONTRADICTED if below 50%;
  otherwise UNCLEAR. The pooled 2023-2026 number is reported with its interval.
- **R1, R2 on the second look:** HOLDS if the hit rate is at least 55% and the lower ends of the
  hit rate and balanced hit rate are above 50%. R1 improves on A only if its rate is higher.
- **R3:** HOLDS if the share of unchanged calls falls and the hit rate stays at least 60%.
- **R4 on the second look:** HOLDS only if the lower end is above 50%, the hit rate beats the
  best constant guess, and it beats past prices only. Otherwise titles do not predict the index.
- Everything is reported, whatever it shows.

## Opening price (descriptive)
Uses the `open` column for 2014-2020 only, an exception to the project rule against it. From
2021 the column often repeats the close or the previous close, so the question cannot be
studied later.

## Fresh data
Titles and prices come from ilboursa with the repository's scrapers. Companies are matched and
price reports removed with the project's patterns. The tone score is not available for fresh
titles and is set to 0. The pipeline is first checked by rebuilding January-September 2026.
