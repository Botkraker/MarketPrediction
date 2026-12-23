# Pre-registration: do company titles predict the direction of the next move?

Written 2026-12-23, before any 2023-2026 result of this test was computed. Frozen at the tag
`prereg-titles-v1`. The code is `title_direction.ipynb`; the final run changes one line,
`UNLOCK_FINAL_TEST = True`.

## Question
When a title names a listed company, does what it says predict whether that stock's next
trade closes higher or lower?

## Data
- Titles naming a company, 2014-2026, price reports excluded. Each title goes to the first
  trade that closes after it: the same day only if it was published before 09:00, otherwise a
  later date.
- Design: trades up to 2022-12-31. Final test: trades from 2023-01-01 to the end of the data.
- Dropped and counted: no trade within 5 days, moves beyond ±10%, stocks with under 30 trades.

## Tests (one run)
| | Calls |
|---|---|
| **A, primary** | Results titles with a clear direction (keyword rule), published while the market was shut: after 14:10, before 09:00, or on a day off. Good news = up, bad news = down. |
| B | Text model (facts + words), the strongest fifth of events. |
| C | The same model, the strongest tenth of events. |

The model is refitted each January on earlier years. Cut-offs come from earlier years' scores.

## Measure and decision
- Hit rate among trades that moved, with a 95% interval from resampling days. The share of
  calls right, flat and wrong is always shown next to it.
- **CONFIRMED** if the hit rate is at least 55%, and the lower ends of both the hit rate and
  the balanced hit rate (average of up calls and down calls) are above 50%.
- A alone decides the question. B and C are secondary, reported whatever they show.
- Controls: the same calls judged 10 trades later, and a model that sees past prices only.

## What was already known
- Design results: A 65.2% [60.8, 69.5], B 67.5%, C 73.2%. B and C were picked from five
  models and several cut-offs, so their design numbers are optimistic.
- The final period is **held out from model building, not untouched**. Phase F and section TS
  measured the size of moves after 2023-2026 company news, and TS listed a few such titles
  with their moves. The direction rule was never scored on it.

## Deviations from the project rules
- The model uses 13 text-derived features plus words; the project cap is 2. It is secondary
  for that reason. The primary rule uses one.
- The owner asked for this work outside ADR-001 and ADR-002.
