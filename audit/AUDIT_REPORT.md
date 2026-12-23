# Data Audit Report — raw-v1

**Revision 2026-09-30:** §8i added — the fine-tuned CamemBERT and the translation step
now have producing scripts and reproduce the committed outputs within seed noise; the
2016–18 sentiment is shown to come from under-trained yearly models; a per-headline
English series is built; the first per-outlet H2 run is reported; and seven data
defects found by the time-series EDA are recorded. §8h's provenance warning is
narrowed accordingly (see the note at its head).

**Revision 2026-09-28:** §8h added — gold set v2, three-annotator agreement with a
150-row human anchor, the sentiment-instrument bake-off, three macro controls, and the
H1 re-run. §8h is flagged **PROVISIONAL**: its artifacts arrived as a data-only commit
with no producing script, so it is the one section here that `build_audit.py` cannot
regenerate.

**Revision 2026-09-20:** §6b added (wrong-country check — `assabah` is Moroccan, excluded);
§8 and §9 corrected, then §8b added once step 6 was actually implemented and run. Everything else is the original raw-v1 text.

Scope: the 10 scraper outputs currently in `data/raw/`. Produced by `audit/build_audit.py`
(deterministic, re-runnable; outputs live alongside this report in `audit/`). Nothing in
`data/raw/` was edited — every defect below is documented for a scraper fix + re-extract,
per the "never patch raw files by hand" rule.

## 0. How this audit differs from the original plan

The plan this was scoped against assumed per-source JSON with `url, title, body, published_at`
(with time-of-day) plus a BVMT market-data table. The actual raw data is different in three
ways that were confirmed with you before running this:

1. **Headline-only corpus, by design.** Every `data/raw/*.csv` has exactly two columns,
   `headline` and `date` — no article body, no URL. So every body/url-dependent check from the
   original plan (paywall/teaser detection via body length, URL-based dedup, MinHash on
   title+body, "full text extracted correctly") either doesn't apply or was adapted to run on
   the headline text only, which is a weaker signal — flagged inline below wherever it matters.
2. **No time-of-day, audited as-is.** Every source's `date` field is date-only (or worse — see
   §2). Timestamp-quality checks from the plan (midnight fraction, hour-of-day histogram) are
   not computed since they'd be vacuous; documented as a known limitation per source instead,
   to be fixed in a follow-up scraper pass.
3. **No market data.** There is no BVMT price file in the repo. Step 6 (missing sessions, price
   sanity checks) and the step 9 overlap-window / go-no-go decision are **BLOCKED** — not
   computed — pending a market-data source.

## 1. Inventory (step 1)

See `audit/inventory.csv` for the full machine-readable table (file, row count, size,
extraction mtime, scraper script, scraper commit). Two gaps found:

- **No scraper script for `lapresse`** (`lapressheadlines.csv` exists in `data/raw/` but no
  `scrape_lapresse.py` is in the repo) — can't be re-run or reproduced from source.
  `inventory.csv` records this source's `scraper_commit` as `NO_SCRIPT`.
- Every other scraper is already committed at `c1b7b3b` ("first init"), which is what
  `inventory.csv`'s `scraper_commit` column resolves to (computed live via `git log` per
  script, so it stays correct if scrapers are updated later).

## 2. Per-source completeness, coverage, timestamps, duplicates

| source | rows | usable date range | median articles/active day | calendar zero-day share* | dup share (exact, within-source) | cross-source exact-dup headlines | timestamp quality | status |
|---|---:|---|---:|---:|---:|---:|---|---|
| assabah | 56,292 | 2010-10 → 2026-08 | 12.0 | 0.19 | 6.5% | 0 | date field is 99.65% relative/absolute Arabic text resolved via month-name parsing; 0.35% (195 rows) unresolvable relative-only strings, counted as parse failures | **keep, fix scraper first** — see defects below |
| economist_tunisia_all | 1,197 | 1997-04 → 2026-09, but usable window starts **2020-05** (large pre-2020 gaps, see coverage plot) | 1.0 | 0.93 | 2.3% | 739 (100% overlap with `economist_tunisia_economy`) | date-only; 8 rows (0.67%) empty date string | **keep, shorter window (≥2020-05)** |
| economist_tunisia_economy | 746 | same as above | 1.0 | 0.95 | 0.9% | 739 (**= all 746 rows minus 7**, strict subset of `economist_tunisia_all`) | same | **drop / merge** — this file is a redundant derived subset (see §4) |
| guardian_tunisia | 1,204 | 2004-10 → 2026-04, usable window unstable (70 zero-months, many scattered gaps — this is a low-volume topical search, not a full feed) | 1.0 | 0.91 | 0.7% | 0 | date-only, 0% missing | **keep with a shorter/most-recent window**, treat as sparse/topical supplement, not a feed |
| ilboursa | 26,596 | 2014-01 → 2026-09 | 7.0 | 0.17 | 2.1% | 142 | date-only **but the scraper bug below throws away real time-of-day and the article URL that it already parses** | **keep, fix scraper first** |
| kapitalis | 18,000 | 2015-05 → 2026-09 | 4.0 | 0.05 | 0.2% | 49 | date-only, 0% missing | **keep** |
| lapresse | 6,741 | 2019-04 → 2026-09, usable window starts **2024-12** (7 zero-months before that, then a cliff/recovery pattern) | 2.0 | 0.51 | 10.7% | 26 | date-only, 0% missing | **keep, shorter window (≥2024-12)** |
| leconomistmaghrebin | 24,698 | 2013-12 → 2026-09 | 5.0 | 0.09 | 0.4% | 125 | date-only, 0% missing | **keep** |
| nyt_economy | 1,100 | 2024-10 → 2026-09 | 2.0 | 0.33 | 2.0% | 0 | date-only, 0% missing | **keep** (short by construction — recent topical scrape) |
| tap | 283 | 2026-08-16 → 2026-09-15 (**one month**) | 9.0 | 0.0 | 0% | 0 | date-only, 0% missing | **keep, but window is far too short to be useful as a wire-reprint reference** — re-scrape with a wider historical range (the scraper has no date-paging logic, unlike e.g. `scrape_ilboursa.py`) |

\* Calendar-day (not trading-day) share of days with zero articles within each source's own
parsed min–max date range. This is a proxy pending the BVMT trading calendar (see §0.3) — it
is **not** the plan's trading-day-based metric.

Full numbers: `completeness.csv`, `coverage_summary.csv`, `coverage_by_month.csv`,
`coverage_by_month.png` (log-scale, one line per source — gaps/cliffs/spikes are visible
directly), `duplicate_summary.csv`.

## 3. Scraper defects found (fix + re-extract, do not hand-patch)

1. **`scrape_ilboursa.py` drops real data it already has.** — **FIXED 2026-09-20 (re-scrape pending).**
   `parse_rows()` returned `(href, headline, dt)` and `collect()` keyed the dict by
   `href`, but `articles.values()` discarded the key and `main()` wrote only
   `[headline, date]`. The scraper now writes `headline;date;published_at;url`;
   `headline` and `date` stay first and unchanged so `preprocessing/io_raw.py` and
   `audit/build_audit.py` are unaffected (both select columns by name). Guarded by
   `preprocessing/test_scrape_ilboursa.py`.
   **The 26,596 rows currently in `data/raw/ilboursa_headlines.csv` are still
   date-only** — the fix takes effect on the next extraction. Until then
   `features.py` must keep the conservative rule (news dated D predicts sessions
   strictly after D). Once re-scraped, ilboursa headlines can be split around the
   ~14:10 Tunis close and aligned to the same session, recovering intraday signal
   on 35% of the corpus. Original finding follows. `parse_rows()` parses a full
   `datetime` (`%d/%m/%Y %H:%M`) and captures the article `href`, but `main()` only writes
   `[headline, dt.strftime("%Y-%m-%d")]` to the CSV — the time-of-day and the URL are computed
   and then thrown away. This is the single highest-value fix: re-extracting adds real
   timestamps and enables URL-based dedup for this source at zero extra scraping cost.
2. **`scrape_assabah.py`'s date field is not always a real date.** 195 rows (0.35%) are
   unresolvable relative strings (`"منذ 9 ساعات"` / `"منذ أسبوعين"`, i.e. "N hours/weeks ago")
   with no captured scrape timestamp to resolve them against. The other 99.65% are absolute
   Arabic-month-name dates and parse fine. Fix: capture an absolute date at scrape time (the
   site clearly has one, since older items already render as absolute dates) instead of
   relative text.
3. **`scrape_assabah.py` sometimes captures a section/rubric label instead of an article
   headline.** The single most common "headline" value is `مختصرات` ("briefs" — a column
   name), appearing **1,252 times** (2.2% of all rows). Other repeats — `أخبار الحوادث`,
   `شريط الأحداث`, `خارج الحدود`, `متفرقات`, `دليل حقوقك` — are the same pattern: recurring
   section titles, not per-article headlines. See `repeated_headlines.csv`.
4. **`lapresse` shows the identical pattern**: top repeated "headlines" are rubric/column names
   — `Express` (251×), `Des faits et des chiffres` (135×), `Ils ont dit` (77×),
   `Kiosque international` (67×), `EXPRESS` (47×, inconsistent casing with the first) — not
   real article titles. Its scraper script isn't in the repo to fix directly (see §1), but
   whatever produced this file has the same section-label-instead-of-headline bug.
5. **No scraper script for `lapresse`**, and **no scraper was under git version control at
   all** before this commit — both are reproducibility gaps, not data-quality bugs per se.

`ilboursa`'s and `leconomistmaghrebin`'s own repeated headlines (`repeated_headlines.csv`) look
like genuinely recurring generic titles for real weekly recap articles (e.g. "La Bourse de
Tunis débute la semaine dans le rouge") rather than extraction bugs — lower priority.

## 4. `economist_tunisia_economy` is a redundant subset

Checked directly: every one of `economist_tunisia_economy`'s 746 rows (740 with non-empty
headlines) is byte-identical to a row in `economist_tunisia_all`. It is a topic-filtered view
of the same scrape, not an independent source. Recommendation: stop producing this file; if an
"economy-only" view is needed downstream, derive it with a keyword/topic filter over
`economist_tunisia_all` instead of a second scrape that silently duplicates 100% of its rows
into the corpus.

## 5. Duplicates and wire reprints (step 7)

- **Exact duplicates** (`hash(headline)`): within-source rates range from 0% (tap) to 10.7%
  (lapresse, driven by the rubric-label bug in §3.4) — see `duplicate_summary.csv`.
- **Cross-source exact duplicates** (`exact_cross_source_duplicates.csv`): real overlap exists
  between the Tunisian French-language outlets — `ilboursa`↔`leconomistmaghrebin` (80
  identical headlines), `ilboursa`↔`kapitalis` (28), `kapitalis`↔`leconomistmaghrebin` (15),
  `lapresse`↔`leconomistmaghrebin` (12), `ilboursa`↔`lapresse` (12) — consistent with wire
  syndication (verbatim headline + presumably verbatim body) that isn't attributable to our
  `tap` scrape specifically, since `tap` only covers one month (§2).
- **MinHash near-duplicate / TAP-reprint check** (`tap_reprint_share.csv`): ran on headline
  text only (word-3-gram shingles, 64 permutations, Jaccard ≥0.8) restricted to the French
  Tunisian outlets vs. `tap` within a ±2-day window (English sources and `assabah`'s Arabic
  script excluded as structurally unmatchable against `tap`'s French-only portal). **Result:
  0% matches for every source**, despite the exact-hash check above finding real cross-source
  duplication. Conclusion: **headline-only near-dup detection is too weak for wire-reprint
  measurement** — outlets that reprint the same wire body frequently write their own headline
  for it, so body text is needed for this check to mean anything. This step should be re-run
  once article bodies are captured (see §0.1); until then, the exact-hash cross-source numbers
  above are the more reliable (if narrower) signal.

## 6. Language mix (automatic, step 8)

`langdetect` run over the full corpus per source (`language_mix_full_corpus.csv`); a 25-row/
source manual-labeling template with the automatic guess attached is in
`language_relevance_sample.csv` — **the `*_fill_by_hand` columns are intentionally blank and
need your (or a human labeler's) judgment**, per the plan's own point that this comparison
should be human vs. automatic, not automatic vs. itself.

| source | dominant auto-detected language | notes |
|---|---|---|
| assabah | 99.6% Arabic | `langdetect` can't distinguish MSA / Tunisian dialect / Arabizi — that distinction needs the manual pass |
| tap, ilboursa, kapitalis, leconomistmaghrebin | 93–100% French | consistent with francophone Tunisian business press |
| lapresse | 93.4% French, 3.9% "ca" (Catalan) | the Catalan tag is very likely a `langdetect` misfire on short French headlines — check in the manual pass |
| economist_tunisia_all/economy, guardian, nyt | 88–99% English | expected |

## 6b. Topical geography — wrong-country check (added 2026-09-20)

Added after `preprocessing/relevance.py` showed `assabah` losing 99.87% of its rows to the
relevance filter. The cause was not the filter: **`scrape_assabah.py` targets the wrong
country.** Output: `topical_geography.csv` (per-source, regenerated on every audit run).

`BASE_URL` in `scrape_assabah.py:19` is `https://assabah.ma/category/%D8%AD%D9%88%D8%A7%D8%AF%D8%AB/`
— `.ma` is Morocco's ccTLD, and the category decodes to `حوادث` ("accidents/crime").
The intended source is Tunisia's `assabah.com.tn`. The masthead الصباح / "Assabah" belongs to
a well-known daily in **both** countries, which is how the wrong domain was reached.

| source | n | tunisia share | top other country | its share | flagged |
|---|---:|---:|---|---:|---|
| **assabah** | 56,292 | **0.0005** | morocco | **0.2107** | **True** |
| economist_tunisia_all | 1,197 | 0.0326 | morocco | 0.0017 | False |
| economist_tunisia_economy | 746 | 0.0241 | morocco | 0.0013 | False |
| guardian_tunisia | 1,204 | 0.6030 | algeria | 0.0058 | False |
| ilboursa | 26,596 | 0.1891 | morocco | 0.0459 | False |
| kapitalis | 18,000 | 0.5189 | morocco | 0.0130 | False |
| lapresse | 6,741 | 0.4142 | morocco | 0.0178 | False |
| leconomistmaghrebin | 24,698 | 0.2797 | morocco | 0.0128 | False |
| nyt_economy | 1,100 | 0.0000 | morocco | 0.0000 | False |
| tap | 283 | 0.1378 | morocco | 0.0106 | False |

Flag rule: `top_other_n > tunisia_n AND top_other_n >= 0.05 * n`. Both conditions are required
so that a source is not flagged on incidental foreign coverage. Exactly one source fires.

**Corroborating markers** (counts over all 56,292 `assabah` headlines). Morocco uses the
dirham, Tunisia the dinar:

| marker | hits |
|---|---:|
| درهم (dirham, MA currency) | 175 |
| دينار (dinar, TN currency) | **0** |
| مراكش (Marrakech) | 1,621 |
| طنجة (Tangier) | 1,630 |
| أكادير (Agadir) | 546 |
| صفاقس (Sfax, TN 2nd city) | **0** |
| قرطاج (Carthage) | **0** |
| بنزرت (Bizerte) | **0** |
| الملك ("the King") | 239 |

Zero dinar mentions, zero Sfax/Carthage/Bizerte, and 239 references to a monarch in a
republic that has had none since 1957. The `langdetect` pass in §6 reported 99.6% Arabic for
this source and passed it — **language is not provenance**, which is precisely the gap this
check closes.

### Known blind spots of this check

- **Domestic sources under-report their own country.** `ilboursa` shows 18.9% Tunisia against
  4.6% Morocco (1,220 headlines). This is *not* a second wrong-country case: a Tunisian
  financial outlet rarely names Tunisia in a headline while routinely covering Maghreb
  markets. The 5% floor plus the dominance condition is what keeps it unflagged.
- **Uninformative for non-geographic sources.** `nyt_economy` scores 0.0 on every country. It
  is the `global_linked` source, relevant via Fed / oil / ECB keywords, never via geography.
  Read its row as "not applicable", not as "clean".
- Gazetteer matching is substring-based and coarse by design. It answers "is this the wrong
  country entirely", not "is this on-topic".

### Action taken

`assabah` is excluded from the preprocessing pipeline by removing its key from
`config.SOURCE_WINDOWS` (`clean.py` iterates that dict). **Nothing was deleted**:
`data/raw/assabah_headlines.csv`, `scrape_assabah.py` and `io_raw.SOURCES` are all retained so
this audit stays reproducible and this section's evidence can be regenerated. `funnel.csv` now
records `assabah, raw=56292, cleaned=0, relevant=0, canonical=0` — an explicit exclusion, not a
silent absence. Canonical corpus: 42,713 → **42,645** (−68; no other source changed).

Re-add the `SOURCE_WINDOWS` key once `scrape_assabah.py` is retargeted to `assabah.com.tn`.
The Arabic relative-date parsing (`منذ 9 ساعات`) is already written and reusable.

## 7. Spot-check worksheet (step 5)

`spot_check_worksheet.csv` has 10 random rows per source for manual comparison against the
live site (stored date vs. displayed date, and — since there's no URL for most sources — you'll
need to search the headline on-site). This step needs a human with a browser; not automated
here.

## 8. Decisions (step 9)

- **Overlap window / go-no-go (market data)**: ~~**BLOCKED.**~~ **SUPERSEDED 2026-09-20.**
  BVMT data has since been added to the repo (commits `690dc1f`, `2ae3352`) and *is* inventoried
  by this audit: `bvmt/ALL_DATA.csv` (187,987 OHLCV rows), `bvmt/tunindex_2010_today.csv`
  (4,167 sessions, 2010→2026), plus ticker and market-cap tables. See `inventory.csv`.
  Two follow-ups remain, both in `build_audit.py`, neither yet fixed:
  1. **Step 6 is hardcoded to skip** (`build_audit.py:313` prints "no market data file in repo"
     unconditionally). Missing sessions, high<low and stale-price checks are therefore still
     uncomputed even though the inputs are present. The module docstring (lines 6-7) repeats
     the same stale claim.
  2. `BVMT_FILES` inventory rows hardcode `scraper_script = "MISSING (no scraper for BVMT data
     in repo)"` (`build_audit.py:160`) although `scrape_tunindex.py` exists in the repo.
  The trading calendar for news alignment should be derived from `tunindex_2010_today.csv`.
- **Thin-source rule** ("drop/merge if >50% of trading days have no article" — proxied here by
  calendar days, pending the real trading calendar): by the calendar-day proxy, no source
  exceeds 50% zero-days except none currently — `economist_tunisia_all` (93%) and
  `economist_tunisia_economy` (95%) look alarming but are **explained by 1 article/active-day
  median over a 29-year range**, i.e. this is a low-volume topical feed, not a broken scraper;
  same shape for `guardian_tunisia` (91%) and `nyt_economy` (33%, expected — a short recent
  window). None of these should be dropped on this rule; they should just be scoped to their
  usable windows (§2).
- **Source registry update**: mark `economist_tunisia_economy` as `drop` (see §4), `tap` as
  `keep — re-scrape with wider date range before use`, `lapresse` as
  `keep — scraper script missing, headline-extraction bug to fix` (§3.4), all others `keep`
  with the usable windows in §2's table.
- **Tag**: after this report and its outputs are committed, tag the snapshot `raw-v1` per the
  plan (done as part of this same commit — see the commit message for the tag).

## 8b. Market data — step 6, now computed (added 2026-09-20)

Step 6 previously printed "SKIPPED — no market data file in repo" unconditionally, long after
the BVMT files landed. Fixed: it now runs whenever `bvmt/tunindex_2010_today.csv` is present.
Outputs: `market_data_quality.csv`, `trading_calendar.csv`, `market_missing_weekdays.csv`.

| check | value | reading |
|---|---:|---|
| sessions | 4,167 | 2010-01-04 → 2026-09-16 |
| unparseable dates | 0 | clean |
| duplicate sessions | 0 | clean |
| weekdays absent in range | 191 / 4,358 (4.4%) | ≈11/yr — consistent with Tunisian public holidays, **not scrape gaps** |
| high < low | 0 | clean |
| close outside [low, high] | 0 | clean |
| **open outside [low, high]** | **69** | **see below** |
| non-positive close | 0 | clean |
| zero-volume sessions | 56 | flagged, not investigated |
| stale close runs | 20 | consecutive identical closes |
| null OHLCV cells | 0 | clean |

### The `open` column is not an opening price

**1,384 of 4,167 rows (33.2%) have `open` exactly equal to the previous session's `close`**,
and 68 of the 69 range violations are exactly those rows. Example:

```
2010-01-04  open 4291.72  high 4320.55  low 4295.02  close 4320.31   <- open < low
2010-01-05  open 4320.31  ...                                        <- = 2010-01-04 close
2010-01-06  open 4404.72  ...                        close 4404.72   <- = 2010-01-05 close
```

The 69 out-of-range cases are only the detectable tip; the other ~1,315 carried-forward opens
fall inside `[low, high]` by coincidence and are invisible to a range check.

**Consequence for feature engineering:** an intraday return computed as `(close - open)/open`
silently becomes a close-to-close return for a third of sessions — two different quantities in
one column. **Use close-to-close returns.** Do not use `open` as a price feature without
establishing its provenance in the upstream source.

### Trading calendar

`trading_calendar.csv` is the 4,167-session list. News→trading-day alignment must map each
headline to the next session *in this file*, not to the next weekday — 191 weekdays are not
sessions. Headlines on non-session days accumulate to the following session.

## 8c. Corpus/market characteristics that constrain modelling (added 2026-09-20)

Measured while building `preprocessing/features.py` and `preprocessing/baseline.py`.
These are data properties, not results, but each one forecloses a modelling choice.

### Usable study window starts 2014, not 2010

Median relevant headlines per covered day, by year: **1** for 2010-2013, then 6-15
from 2014 onward. A daily news feature built on one headline per day is noise.
`features.py` therefore defaults to `--start 2014-01-01`: 3,179 sessions,
**100% of them with at least one headline**, median 12/session.

Separately, the 2,932-row sentiment gold set spans 2,058 distinct days at a median
of **1 labelled headline per day**. It is stratified for classifier training
(source x language x relevance x year), NOT for time-series construction, and must
not be used to build daily sentiment. Daily features require scoring the full
42,645-headline corpus with a trained model.

### News volume does not move trading volume

| relationship | r | verdict |
|---|---:|---|
| news volume vs \|return\| | +0.095 *** | as expected |
| news volume vs high-low range | +0.140 *** | as expected |
| **news volume vs trading volume** | **+0.018 ns** | **contradicts the developed-market norm** |

Checked and not explained by: the 55 zero-volume sessions (excluding them gives
r=+0.007), or by source mix (all eight sources are individually flat against
volume, including `ilboursa`, the dedicated financial outlet). BVMT volume has
skew **12.5**, with the top 1% of sessions carrying 9.3% of all volume — it is
driven by episodic block trades, not by news-reading flow. **Volume-based
features are not advisable on this market.**

### Return autocorrelation IS directionally exploitable (corrected 2026-09-20)

> **CORRECTION.** This section previously stated the opposite, on the basis of a
> lag-offset bug in `features.py`. Row *i* is session *i* and the target
> `ret_next[i]` is session *i+1*, but lags were counted from the ROW, so
> `ret_lag1[i] = ret[i-1]`. The most recent AVAILABLE return — `ret[i]`, known the
> moment session *i* closes — was in no feature set. The baseline was predicting
> session *i+1* from data ending at *i-1*. Corrected by adding `ret_lag0`; lags are
> now counted from the target and a regression test enforces it
> (`test_features.py::test_most_recent_available_return_is_exposed_as_ret_lag0`).

| feature set | accuracy | OOS R² | McNemar vs always-up |
|---|---:|---:|---:|
| `ret_lag1..3` (buggy) | 0.5564 | +0.0068 | p = 0.418 **ns** |
| `ret_lag0..2` (correct) | **0.5736** | **+0.0645** | **p = 0.028 SIG** |

`corr(ret_t-1, ret_t) = +0.263` and `corr(|ret|, |ret|_{t-1}) = +0.387`, both far
above a liquid-market norm, consistent with thin trading and partial adjustment
(only 20 stale closes, so not an artifact). Unlike the earlier claim, this **does**
translate into directional predictability.

### Superseded text follows (retained for the record)

### Return autocorrelation is real but not directionally exploitable

`corr(ret_t-1, ret_t) = +0.263` and `corr(|ret|_t-1, |ret|_t) = +0.387` — both
far above a liquid-market norm of ~0, and consistent with thin trading and partial
adjustment (only 20 stale closes, so not an artifact).

It does **not** translate into directional predictability. Walk-forward
out-of-sample R^2 on `ret_lag1..3` is **+0.0068** (in-sample +0.0135), and the
best directional accuracy is 0.5564 against an always-up constant of 0.5493 —
McNemar **p = 0.418**. Autocorrelation on the return *level* is swamped by noise
once reduced to a *sign*.

### The pre-registered bar for H1

Always-up constant: **0.5493** over 2,678 walk-forward predictions. No price-only
feature set beats it significantly. Established before any sentiment score exists,
so the H1 comparison is against a bar fixed in advance.

Two incidental findings: regressing the return and taking its sign beats
classifying direction in every feature set (classify ~0.545 vs regress ~0.556),
because a logistic fit on a drift-dominated binary label collapses to "always up"
(it predicted up 77-92% of the time). And adding news *counts* to the price
features makes accuracy slightly worse (0.5538 vs 0.5564) — counting headlines
without reading them carries no signal, which is the control H1 needs.

## 8d. Two threats to the validity of any sentiment result (added 2026-09-20)

Both found by inspecting the LLM annotations and the corpus. Neither is a data-quality
defect in the ordinary sense; both would invalidate an H1 claim if left uncontrolled.

### 1. The annotation prompt does not define the task (construct validity)

The system prompt in `llm_annotate.py` is, in full: a one-line role statement plus
four lines of JSON formatting rules. It never defines what `positive` means, never
says when to use `neutral`, never anchors sentiment to *market impact* rather than
tone, never explains the `relevance_tag` it passes in, and gives no examples to
anchor a five-point ordinal scale.

The resulting labels measure vocabulary, not expected market effect:

| headline | label | model's stated reason |
|---|---|---|
| "un code de l'environnement est **en cours d'élaboration**" | positive | "development of environmental regulations suggests progress" |
| "Les billets et monnaies en circulation **dépassent** 24 milliards de dinars" | positive | restates the headline |
| "Quatre priorités politiques clés en matière d'investissement" | positive | "highlights economic focus" |

A draft regulation scores positive; currency in circulation rising scores positive
(it is neutral at best, inflationary at worst). `neutral` is used almost only for
off-topic items (including a **weather forecast**), questions, and literal
"unchanged" reports — i.e. it means "no sentiment word found", not "market-neutral".

Distribution: positive 58.8%, neutral 9.4%. For financial headlines neutral should
dominate. **Consequence:** a null H1 would be uninterpretable — indistinguishable
from "we measured the wrong construct".

**Action taken.** `llm_annotate.py` now carries versioned prompts. `PROMPT_V1` is kept
byte-for-byte (a test asserts it) so the original 3,000 labels remain attributable;
`PROMPT_V2` is the default for new runs. v2 states the question as expected market
impact on Tunisian listed companies, makes `neutral` the explicit default with the
reasoning that "a label of neutral is a correct and informative answer, not a failure
to decide", defines all five labels by mechanism, names the observed traps (rising
inflation/debt/money supply despite the word *hausse*; draft laws; `inchangé`;
questions; topic-is-not-sentiment), and carries ten worked examples drawn from the
corpus but **excluded from the gold set** so they cannot leak. Every label now records
`annotator_N_prompt`.

**v1 and v2 labels are not comparable and must never be pooled.** The 3,000 existing
labels are v1. Re-annotation under v2 produces a separate annotator column.

**Open question for the smoke test:** v1 gave a 9.4% neutral share. If v2 does not move
that substantially upward on a 50-row trial, the limit is model capability, not prompt
wording, and the remedy is a larger model rather than more instruction.

### 2. Price-report headlines launder momentum into the sentiment channel

**4,244 of 42,645 relevant headlines (10.0%)** report the index's own move:
"Le Tunindex termine sur une note stable (+0,08%)". Concentrated in the three
largest sources — ilboursa 11.9%, kapitalis 11.2%, leconomistmaghrebin 9.3%.

> **Corrected in §8h.7b (2026-09-28):** these are v1-pattern figures. Under the v2 pattern in
> use since §8e S1 the share is **3.74%** (1,722 of 46,013). The original text is kept.

Measured on the 2,356 such headlines carrying an explicit direction word:

| check | r | sign agreement |
|---|---:|---:|
| direction word vs **that day's** return | **+0.519** (p=2e-110) | **84.3%** |
| same feature vs the **next session's** return | +0.133 (p=5e-08) | 56.4% |

These headlines *are* the return, in words. Mapped forward one session as a
feature they still predict at r=0.133 — because return autocorrelation is +0.263
(section 8c). For scale:

| predictor | directional accuracy |
|---|---:|
| always-up constant | 0.5493 |
| best price-only model | 0.5564 |
| **yesterday's price report read as text** | **0.5640** |

> **CORRECTION 2026-09-20.** The comparison above used the buggy baseline
> (§8c). With `ret_lag0` restored the momentum model reaches **0.5736** and beats
> the price-report feature (0.5654 under the tightened v2 regex). The dramatic
> framing — "a no-news feature beats the momentum model" — was an artifact of a
> handicapped control.
>
> **The confound itself is still real and still needs controlling.** Under the v2
> pattern, price-report direction words match the same-day return at **r = +0.629,
> 92.9% sign agreement** (up from 0.519/84.3%, because the pattern is now more
> precise). Sentiment built on them re-encodes `ret_t`, which is exactly what
> `ret_lag0` now controls for. The three-arm design stands; only the motivating
> number changed.

An uncontrolled sentiment model could still report "sentiment improves prediction"
while measuring autocorrelation, which is why the placebo arm exists.

**Control, not removal.** A market report is real news; dropping it by default
would be an unjustified editorial choice. `config.PRICE_REPORT_PATTERN` flags them
and `features.py` emits `n_price_reports`, `n_non_price` and `price_report_share`.
H1 must be reported three ways: all headlines, excluding price reports, and price
reports only — the last as a placebo. If sentiment only works with them included,
it is momentum.

## 8e. Adversarial review, 2026-09-20 — findings and dispositions

An independent adversarial review of the modelling chain was commissioned and its
claims were independently recomputed before being accepted. Two documented findings
were overturned by it; two of its own claims did not survive recomputation. All
numbers below were recomputed from the repo's data.

| # | finding | status |
|---|---|---|
| R1 | Lag-offset bug: the most recent available return was in no feature set | **CONFIRMED — fixed.** §8c, §8d rewritten |
| R2 | Sentiment classifier fitted on a random split spanning 2005-2026 | **CONFIRMED — fixed** |
| R3a | No inter-annotator agreement exists | **CONFIRMED — still open** (needs LM Studio) |
| R3b | Label scale is "not monotone" against returns | **PARTLY REJECTED** — see below |
| R3c | Classifier not distinguishable from a constant | **CONFIRMED — still open** |
| S1 | `PRICE_REPORT_PATTERN` mis-specified; a test certified the bug | **CONFIRMED — fixed** |
| S2 | Placebo arm has no data on ~27% of sessions; harness would crash | **CONFIRMED — fixed** |
| S3 | Underpowered; no power analysis | **CONFIRMED — fixed** (MDE now reported) |
| S4 | Multiple comparisons uncorrected | **CONFIRMED — fixed** (Holm) |
| S5 | No Arabic in the study | **CONFIRMED** — framing corrected |
| S6 | Relevance filter unvalidated, wrong-country false positives | **CONFIRMED — fixed**, plus a larger false-negative mode the review missed |
| M3 | Placebo necessary but not sufficient | **CONFIRMED — fixed** (orthogonalised arm) |
| M6 | H2 would rank coverage length, not contribution | **CONFIRMED — fixed** |

### R3b — partly rejected

The review reported `neutral > positive > very_positive` on **same-day** returns and
concluded the ordinal scale is non-monotone. Recomputed against the **next-session**
return (what H1 actually predicts):

```
very_negative  -4.6 bp  n=86      negative  -1.1 bp  n=668
neutral        +3.6 bp  n=273     positive  +6.1 bp  n=1724
very_positive  +2.5 bp  n=176
```

Monotone for four of five levels; only `very_positive` inverts. That inversion is
**not significant**: Welch p = 0.402, bootstrap 95% CI on (very_positive − positive)
= [−12.3, +4.5] bp, which includes zero. With n=176 the extreme is unpowered, not
inverted. The equal-spacing assumption in `score_corpus.LABEL_SCORE` is therefore
**unvalidated, not contradicted** — a weaker but still real criticism.

What does survive: row-level Spearman(label, next return) = **+0.0517** (p=0.005),
and collapsing to three classes gives **+0.0544**. The five-point scale is not
earning its granularity. `score_corpus.monotonicity_check()` now reports per-label
counts and flags under-populated levels.

### S3 — the design cannot detect the effect it is looking for

Computed by `hypothesis_tests.minimum_detectable_effect()` on the real run:

```
discordant pairs            853
SE of accuracy difference   0.0109
MDE at 80% power            3.06 pp
typical published effect    1-2 pp
adequately_powered          False
```

**"H1 NOT SUPPORTED" is the guaranteed outcome of this design whether or not H1 is
true.** Any null result must be reported as *inconclusive*, not as evidence of
absence. A continuous-outcome test (OOS R² / Diebold-Mariano on returns rather than
signs) would use the magnitude information the sign test discards and should be
added before any claim is made.

### S6 — fixed on both sides, and the larger side was missed

*False positives.* Generic keywords (`inflation`, `croissance`, `growth`, `gdp`)
matched foreign-country headlines: "L'inflation au Maroc recule de 0,6%", "Why
Indians are unhappy about 7.8% economic growth". A country-negation rule
(`preprocessing/relevance_geo.py`) now blocks a generic match when a headline names
a foreign country and no Tunisian entity. Wrong-country rate inside `tunisia_econ`:
**2.80% → 0.00%**; 1,111 rows retagged.

*False negatives — larger, and not in the review.* The keyword lists are TOPIC
words, so a headline about a listed company carries none of them. **7,215 rows
naming a BVMT issuer were being discarded as `other`** — "Le bénéfice net de Land'Or
bondit de 80 %", "MPBS : Le bénéfice semestriel recule de 4%", "Carthage Cement
confirme la consolidation". These are the most index-relevant headlines in the
corpus. `config.KEYWORDS_ISSUERS` now loads the 79 issuer names (≥4 chars) from
`data/raw/bvmt/sotcks_list.csv`, so the list cannot drift from the actual
constituents. Short tickers (AB, BT, CC, SAH) are excluded — they match inside
ordinary words. Country negation still applies on top.

Net corpus effect: relevant 43,184 → **47,784**; canonical **42,645 → 46,013**
(−789 wrong-country, ~+4,400 issuer recoveries, −1,185 absorbed by the template-key
dedup in M5).

Still unvalidated: 3,186 rows (8.25%) match a generic keyword and name no country at
all. Only hand labels settle those. `preprocessing/relevance_validation.py worksheet`
generates a stratified sheet; `audit/language_relevance_sample.csv` remains unfilled.

### S5 — there is no Arabic in this study

`data/curated/03_dedup.parquet` relevant canonical rows: **fr 41,597 / en 1,048 /
ar 0.** The only Arabic source was `assabah`, correctly excluded as Moroccan (§6b),
which also removed all 68 Arabic gold rows. "French/Arabic news sentiment" is not
supportable; the corpus is French with ~2.4% English.

Related: `lang` is **assigned per source** from `config.SOURCE_LANG`
(`relevance.py`), not detected per headline. Every "by language" figure is therefore
a by-source-group figure wearing a language label, and should be described that way.

### M5 — near-duplicate leakage: fixed, but it is NOT the cause of the overfit gap

`dedup.py` clustered by SHA-1 of the raw normalised headline, so template-driven
financial headlines differing only in a number or date formed separate clusters and
could land on opposite sides of the split.

Fixed by hashing a **template key** instead: numbers and percentages masked to `#`
(with the sign preserved), French weekday/month words masked to `@`, punctuation
folded. Deterministic, no threshold, no similarity pass.

Measured on the 47,784-row relevant corpus: clusters **47,198 → 46,013** (−2.51%),
806 merged groups absorbing 1,991 exact clusters, and **2,183 near-identical pairs
that exact hashing had placed in different clusters** are now together. ilboursa is
worst affected at 6.71% of rows, as expected for a template-driven outlet.

**Two merges were deliberately rejected.** A token-sorted key would have collapsed
100 further groups, 98 benign — but two were semantic opposites:

```
"Fitch révise la perspective de la Tunisie de négative à stable"
"Fitch révise la perspective de la Tunisie de stable à négative"

"le dinar s'apprécie vis-à-vis du dollar et se déprécie face à l'euro"
"le dinar se déprécie vis-à-vis du dollar et s'apprécie face à l'euro"
```

A 2% error rate landing exactly on the sentiment-bearing cases is not worth 100
extra merges, so clause order stays significant. The same reasoning preserves the
`+`/`-` sign: stripping it would have merged `à -0,36%` with `à +0,21%`.

**Correcting the premise.** The review offered this as "a plausible contributor to
the 0.893 train / 0.6059 validation gap". Measured against the frozen split, it is
not: **1 of 439 validation rows (0.23%) and 0 of 979 evaluation rows** share a
cluster with a training row, because `gold.py` already samples one row per exact
cluster. M5 moves validation accuracy by at most 0.23pp of a 28.7pp gap.

The overfit is a **capacity/sample-size problem**, not leakage: 1,514 training rows
against a 60k-feature char-ngram space over 5 ordinal classes, held-out accuracy
1.6pp above the majority floor, macro-F1 0.464. M5 should be reported as a
correctness guard — and as a prerequisite for any gold-set expansion, where
collisions grow roughly quadratically — not as the explanation.

### M1 — pre-registration: timestamp fixed, estimator choice still tainted

`hypothesis_tests.py` claims in its docstring to have been written before any
sentiment score existed. **Partly resolved 2026-09-20:** the harness is committed at
`7ed9c0c` and tagged **`prereg-h1-v1`**, so the claim now rests on git history rather
than a file mtime. That is verifiable by an editor.

What is **not** resolved: Worse, `kind="regress"` is the default *because* §8c had
already compared regress against classify across 8 configurations on the same data
H1 is tested on. **The estimator was selected on the outcome.** `min_train=500` and
`refit_every=20` are likewise unjustified free parameters that set the test window.
Disposition: the tag fixes the timestamp, but `kind="regress"` remains
outcome-selected and must be declared as such in the paper — or re-run with
`kind` fixed in advance on data not used for the comparison. `min_train` and
`refit_every` still need a sensitivity analysis.

### M1 follow-up — the momentum result is NOT robust to the test-window start

`preprocessing/sensitivity.py` grids `min_train` × `refit_every` (16 configurations,
`sensitivity_results.json`).

**Accuracy is stable; significance is not.**

| min_train | n | accuracy | constant | lift | McNemar |
|---:|---:|---:|---:|---:|---:|
| 300 | 2,878 | 0.5716 | 0.5431 | +0.0285 | **0.008** |
| 500 | 2,678 | 0.5736 | 0.5493 | +0.0243 | **0.028** |
| 750 | 2,428 | 0.5725 | 0.5540 | +0.0185 | 0.111 |
| 1000 | 2,178 | 0.5721 | 0.5579 | +0.0142 | 0.249 |

Accuracy varies only over 0.5712–0.5750 across all 16 settings and `refit_every`
barely matters (≤0.003 within a `min_train` level). But the result is significant in
**8 of 16 configurations, all at `min_train ≤ 500`**.

The mechanism is in the `constant` column: a later start captures more of the 2025
bull run, so the always-up baseline climbs 0.5410 → 0.5579 while model accuracy
holds. The lift is eaten by the drift, not by the model getting worse.

**This qualifies §8c.** "Return autocorrelation is directionally exploitable
(p = 0.028)" is true at `min_train=500` and false at 750. The honest statement is:
the momentum edge is real in magnitude and stable in accuracy, but its statistical
significance depends on where the test window starts, because the constant baseline
is non-stationary. Report the grid, not the single favourable cell.

This is also why the continuous test matters — OOS R² rises monotonically with
`min_train` (0.058 → 0.068) even as the sign test loses significance, which is the
sign test discarding magnitude exactly as §8e/S3 describes.

### M4 — the gold sample does not match the corpus it scores

`gold.py` takes exactly one row per `source × relevance_tag × year` stratum before
filling at random, which over-weights thin source-years (tap: 6 rows; economist: 15)
relative to their corpus share. The classifier's training prior therefore does not
match the corpus prior, and a daily `sent_mean` is partly driven by *which sources
published that day*. Additionally `split.py` stratifies the evaluation split by
`adjudicated_label`, guaranteeing the held-out label distribution matches training by
construction — so 0.6059 is optimistic relative to deployment.

## 8f. Annotation pilot: the first inter-annotator agreement (2026-09-20)

R3a said no reliability estimate exists and none could be produced without a second
annotator. That was treated as blocked on a local LM Studio server, which turns out
not to be installed on this machine at all. The block was wrong in a simpler way:
**an LLM was available the whole time.** Annotator 2 below is Claude (Opus 5), a
different model family from qwen2.5-7b, which is what a cross-family agreement
statistic requires.

60 headlines, stratified at 12 per annotator-1 label. Artifacts:
`data/curated/annotation_pilot_v2.csv`, `..._agreement.json`.

| metric | value |
|---|---:|
| raw agreement | 48.3% |
| Fleiss κ (nominal) | 0.328 — "fair" |
| **quadratic-weighted Cohen κ** | **0.659 — "substantial"** |
| directional agreement (neg/neutral/pos) | 68.3% |

**The gap between 0.328 and 0.659 is the finding.** The annotators disagree on the
exact level and agree on the direction, which is precisely what an ordinal-weighted
statistic is built to show and what a nominal one hides. Any paper reporting only
Fleiss on this scale would understate agreement by half.

### The disagreements are systematic, not random

Confusion is off-diagonal by exactly one level in a consistent direction:
qwen `very_negative` → Claude `negative` (7), qwen `positive` → Claude `neutral` (7),
qwen `very_positive` → Claude `positive` (5). 17 of 60 moved toward neutral.

The large disagreements reproduce §8d's documented v1 failure mode exactly:

| headline | qwen (v1) | Claude (v2) |
|---|---|---|
| "BCT : refinancement des banques à son **plus haut historique**" | very_positive | **negative** |
| "Le FMI accorde à **l'Ukraine** un plan d'aide de 15,6 Mds$" | very_negative | neutral |
| "signature de la déclaration « The last mile to get a job »" | very_positive | neutral |
| "BNP Paribas réalise un bénéfice record de 11 Mds€" | very_positive | neutral |
| "BIAT sacrée « Meilleure banque sur le marché de change »" | very_positive | neutral |

The first is the clearest case: record bank refinancing means banks cannot fund
themselves — liquidity stress. v1 read "plus haut historique" as a growth phrase and
scored it very_positive. The second scores IMF aid *to Ukraine* as very_negative
*for Tunisia*. Both are independently checkable in the pilot CSV.

### What this pilot does NOT establish

- **n = 60**, stratified to over-sample rare extremes, so raw agreement is deflated
  relative to a natural sample. κ is chance-corrected and less affected.
- **Annotator 2 authored PROMPT_V2.** Applying a rubric one wrote is a genuine
  conflict of interest. The individual disagreements are checkable, but this is not
  a substitute for an independent annotator.
- **The two annotators used different prompts** (v1 vs v2), so this κ measures
  prompt-version difference *confounded with* model difference and cannot separate
  them. To isolate the model, run both under v2.
- The full 2,932-row gold set remains single-annotator v1. Nothing here changes it.

### What it does establish

The agreement machinery works end to end, an ordinal-weighted κ is the right
headline statistic for this scale, and v1's labels carry a **measurable, systematic**
bias rather than random noise — which is consistent with §8e's finding that adding
v1-derived sentiment makes the return forecast significantly worse.

## 8g. Conformance to the architecture blueprint (v1.1) — 2026-09-20

Checked against `Tunindex_Sentiment_Pipeline_Architecture_Blueprint.docx`. Three
items were not gaps but **violations of an explicit instruction**; two are fixed.

### Fixed: §6.2 — raw accuracy was the headline metric, which the blueprint forbids

> "Balanced accuracy, MCC — robust to class imbalance; **replaces raw accuracy as
> headline**." Primary metric: **ROC-AUC**.

Every figure reported before this point (the 0.5736 H1 bar, the 0.5493 constant, the
whole sensitivity grid) was raw accuracy. At a 54.9% base rate that metric is nearly
blind, which is exactly why the blueprint rules it out. `baseline.evaluate()` now
reports ROC-AUC, balanced accuracy, MCC and Brier alongside it.

| feature set | AUC | balAcc | MCC | Brier | acc | const |
|---|---:|---:|---:|---:|---:|---:|
| momentum (ret_lag0) | 0.5880 | 0.5565 | 0.1211 | 0.2897 | 0.5743 | 0.5493 |
| momentum3 | 0.5943 | 0.5571 | 0.1219 | 0.2866 | 0.5743 | 0.5493 |
| momentum3_vol | **0.5979** | **0.5720** | **0.1501** | 0.2848 | 0.5859 | 0.5493 |
| momentum3_news | 0.5954 | 0.5619 | 0.1303 | 0.2861 | 0.5773 | 0.5493 |

**AUC ≈ 0.59 against a 0.5 null is a clearer statement than "0.574 versus 0.549".**
The blueprint's metric choice was correct and the accuracy framing was obscuring the
result in both directions.

A second bug surfaced here: for `kind="classify"` the stored score was the predicted
class, not a probability, so an AUC computed on it would have been meaningless.
`walk_forward` now uses `predict_proba` for classification.

### Fixed: §6.3 — no embargo between train and test

The blueprint requires a **5-session embargo**; `baseline.walk_forward` trained on
`X[:i]` to predict session `i`, gap zero. With `corr(ret_t-1, ret_t) = +0.263` the
adjacent sessions are the ones most correlated with the target.

`EMBARGO_SESSIONS = 5` is now the default. Measured cost:

| embargo | 0 | 1 | 5 | 10 | 20 |
|---|---:|---:|---:|---:|---:|
| AUC | 0.5943 | 0.5942 | **0.5943** | 0.5940 | 0.5942 |

Essentially free, because the model refits every 20 sessions. **That is a result,
not a non-finding:** the momentum edge is not an artifact of training on sessions
adjacent to the target.

### §5.2 F1 — the energy channel is MEASURED and immaterial (2026-09-20)

Before building F1, the premise was tested. Brent daily spot (EIA series RBRTE,
9,087 observations 1987-2026, saved to `data/raw/macro/brent_eia_daily.csv`) matched
to 97.5% of trading sessions:

| relationship | r | |
|---|---:|---|
| Brent move vs same-session Tunindex return | +0.0021 | ns |
| Brent move vs next-session return | +0.0203 | ns |
| Brent move vs \|return\| | +0.0070 | ns |
| R² of Brent alone on next return | **0.00041** | vs 0.06910 for `ret_lag0` — 168× weaker |

Consistent with the `global_linked` news evidence: international headline counts show
no relationship with Tunindex returns or volatility (r ≈ +0.02, ns) while domestic
counts do (r = +0.095 for volatility, p < 0.001). Tunisia's market responds to
domestic news flow and not to international flow — expected for a closed, illiquid
frontier market driven by episodic block trades (§8c).

**Disposition: a measured deviation, not a gap.** H1 is reported against F0, and
§5.2's energy control is documented as tested and immaterial for this market. That
is defensible; an unexplained omission would not be.

**Also a power argument.** The design is underpowered at MDE 3.06pp (§8e/S3). Adding
controls with R² = 0.0004 spends degrees of freedom and makes a true effect *harder*
to detect. Conforming to F1 mechanically would have hurt the study.

### Still untested in F1

Brent is one of three F1 components. **EUR/TND and European index returns were not
tested** — FRED's CSV endpoint timed out repeatedly, Yahoo rate-limits unauthenticated
requests, Stooq serves a JavaScript challenge, and the ECB does not publish a TND
reference rate. The EU takes roughly 70% of Tunisian exports and tourism, so the
demand channel is the more plausible of the two remaining and should be tested before
F1 is closed out. BCT (`bct.gov.tn`) responds and is the authoritative source for
both the dinar and the policy rate.

### Original text: the F1 rung is missing entirely

The feature ladder is F0 (price) → **F1 (+ macro/FX: TND rates, Brent, European
index returns)** → F2 (+ local sentiment) → F3 (+ international sentiment). There is
**no macro or FX data in this repo at all**, so every H1 test so far compares
sentiment against **F0**, not F1 as the blueprint specifies. If Brent or EUR/TND
explains what sentiment appeared to explain, the current design cannot tell.
This is the largest remaining structural gap.

### Other outstanding blueprint items

| § | requirement | status |
|---|---|---|
| 5.2 F0 | lagged returns 1–5, rolling vol, **volume change**, **day-of-week** | partial: 3 lags, no day-of-week, no volume change |
| 5.2 F2 | local sentiment **split FR / AR** | FR only — no Arabic corpus (§8e/S5) |
| 5.2 F3 | international sentiment as its own rung | tagged `global_linked`, not a separate feature set |
| 6.1 | initial training ≈3 years, test blocks of 3 months | `min_train=500` (~2y), refit every 20 sessions |
| 6.2 | block-bootstrap CIs on AUC | absent |
| 6.3 | purged, embargoed k-fold as a diagnostic | absent |
| 6.3 | per-block metrics over time; COVID-2020 examined separately | `by_year` only, no shock analysis |
| 3.1 §6 | MinHash LSH deduplication | deviated to a template key — measured and justified (M5) |
| 3.1 §3 | language ID **per paragraph** | assigned per source (§8e/S5) |
| 1.4 | source registry with [Confirmed] / [To be verified] | not in that form; §1-2 cover the same ground |

**Note on §6.1.** The blueprint's "initial training ≈3 years" is ~750 sessions, and
the sensitivity grid (M1 follow-up) shows the price-only result loses significance at
`min_train=750`. Conforming to the blueprint on this point produces a null on the
sign test. The AUC and the Diebold-Mariano test are the metrics that survive it.

### Where the work exceeds the blueprint

No price-report confound control, orthogonalised arm, Holm correction, power
analysis, Diebold-Mariano test, wrong-country provenance check or parameter
sensitivity grid appears in the blueprint. Each came out of the audit or the
adversarial review, and several caught real defects the blueprint would not have.

## 8h. Gold set v2, the sentiment instrument, and macro controls (2026-09-28)

### Provenance warning — read this before citing anything below

> **Update 2026-09-30 (§8i):** two of the orphaned families now have producing scripts —
> the CamemBERT fine-tune (`preprocessing/camembert_clf.py`, §8i.1) and the translation
> step (`preprocessing/translate_headlines.py`, §8i.4). Both reproduce the committed
> figures within seed noise, not bit-for-bit. Everything else below is still
> provisional in the sense stated here.

Every artifact in this section arrived in commit `f00134c` as a **data-only** change:
`.vscode/settings.json` and `data.dvc`, 42 new files under `data/curated/`, and **no
code**. The metadata records Windows paths (`C:\Users\LENOVO\...`), so the work was done
off this repository and only its outputs were shipped.

**No script in this repository regenerates any of it.** That breaks the rule stated in
§0 — every section here must be reproducible by `python3 audit/build_audit.py` — and so
this section is recorded as **PROVISIONAL**. The figures below are read from the
committed metadata files, not recomputed. Restoring the producing scripts is milestone
M1 in `docs/PRD.md` and blocks every claim downstream of it.

### 8h.1 The v2 gold set

`data/curated/sentiment_gold_v2_full.csv`, 2,930 rows, sampled from a 2,870-row eligible
pool stratified by source × publication year, one row per exact duplicate cluster.

Exclusions applied at sampling:

| Excluded | n | Why |
|---|---|---|
| `not_in_study` | 68 | The Moroccan `assabah::*` rows |
| `annotation_pilot` | 60 | Already used in §8f |
| `prompt_v2_example` | 2 | Worked examples inside `PROMPT_V2`, excluded so they cannot leak |

This **resolves the decision left open on 2026-09-20**. The 68 Moroccan rows that had
leaked into the v1 gold set as its entire `ar` stratum are excluded from v2 by the
eligible-pool filter rather than deleted, which is the cheapest fix that destroys
nothing and was the one recommended.

**The §8d prompt gate is passed.** v1 produced 9.4% `neutral`; v2 produces **52.8%**
(1,546 of 2,930). The gate was explicit: if v2 failed to move the neutral share
substantially upward, the binding constraint was model capability rather than prompt
wording. It moved by 43 percentage points. **The wording was the constraint.**

Final label distribution: neutral 1,546 · positive 916 · negative 439 ·
very_negative 27 · very_positive 2.

The two extreme classes are now so thin that the 5-point scale cannot be estimated.
This is recorded, not fixed: the 3-class collapse loses nothing measurable (§8e, R3b).

### 8h.2 Three annotators, and the first human labels

| Annotator | Model | Rows |
|---|---|---|
| 1 | `qwen2.5-7b-instruct-1m` | 2,930 |
| 2 | `ministral-8b-instruct-2410` | 2,930 |
| 3 | **human** | 150 |

| Pair | n | raw | κ nominal | κ linear | **κ quadratic** |
|---|---|---|---|---|---|
| qwen vs ministral | 1,930 | 0.703 | 0.460 | 0.515 | **0.597** moderate |
| qwen vs human | 150 | 0.713 | 0.545 | 0.608 | **0.689** substantial |
| ministral vs human | 150 | 0.713 | 0.464 | 0.507 | **0.571** moderate |

Fleiss nominal across all three: 0.486, "moderate"; 85 of 150 rows unanimous.

The §8f pattern **reproduces at scale**: the nominal statistic is roughly two-thirds of
the quadratic one in every pair. Disagreement is about *level*, agreement about
*direction*. Report the ordinal-weighted figure; nominal Fleiss understates a gold set
whose scale is ordinal.

Note the ranking: **qwen agrees with the human more than ministral does**, and more than
the two models agree with each other. The smaller model is not the weaker annotator here.

This also supersedes the §8f caveat that the two annotators had used different prompts,
confounding model with prompt. All three v2 annotators work from `PROMPT_V2`.

### 8h.3 Adjudication composition

| Method | n | Share |
|---|---|---|
| majority of the two models | 1,970 | 67.2% |
| **tiebreak by annotator 1 (qwen)** | 810 | **27.6%** |
| human label taken directly | 150 | 5.1% |

**27.6% of the gold set is qwen's opinion with a majority-vote label on it.** Where the
two models split, qwen decides. This is a disclosed weakness of the instrument and must
appear in any write-up of it; it is the single largest reason the labels remain
provisional.

### 8h.4 Frozen split

2,339 train / 441 validation / **150 evaluation**, seed 20260919, fingerprint
`id_sha256 = 5c429fd8aa2e…`.

The evaluation split **is** the human-labelled subset. That is a deliberate design
change from v1's random stratification: the instrument is now graded against humans
rather than against other models. It is the only ground truth in this project and must
never be trained on.

Language: 2,287 fr / 52 en train; 141 fr / 9 en evaluation. Still no Arabic (§8e, S5).

### 8h.5 Model bake-off

Held-out validation, 3-class, n=441, majority floor 0.524.

| Model | QWK | Accuracy | macro F1 | Cost |
|---|---|---|---|---|
| TF-IDF + logistic (the §8e bar) | 0.561 | 0.698 | 0.670 | — |
| FinBERT zero-shot, **raw French** | **0.021** | 0.517 | 0.249 | — |
| FinBERT zero-shot, translated | 0.503 | 0.626 | 0.611 | + translation |
| FinBERT + trained head, translated | 0.604 | 0.669 | 0.664 | + translation |
| XLM-R fine-tuned | 0.589 | 0.705 | 0.698 | 108 min |
| **CamemBERT fine-tuned** | **0.708** | 0.735 | 0.732 | **4.9 min** |

On the human evaluation split (n=150, floor 0.567): CamemBERT QWK **0.635**,
accuracy 0.660, MCC-equivalent κ 0.488, per-seed QWK 0.586 / 0.644 / 0.593.

Three findings worth carrying into the write-up:

1. **FinBERT on raw French is at chance** — κ = 0.0005, macro F1 0.249. A
   finance-domain English encoder reads French headlines as noise. Translation recovers
   it entirely (0.021 → 0.503 zero-shot), so the translation step, not the domain
   pre-training, is doing the work.
2. **Monolingual beats multilingual on a 97%-French corpus.** CamemBERT 0.708 against
   XLM-R 0.589, at **22× less training time**.
3. **The TF-IDF ceiling was capacity, not labels.** §8e left this open: if a transformer
   only matched TF-IDF, the binding constraint was label quality and no GPU would fix
   it. CamemBERT clears it by 0.147 QWK. The labels were good enough to learn from; the
   linear model was not good enough to learn them.

Ensembling TF-IDF with the transformer helps accuracy marginally (0.748) and **hurts**
QWK (0.692). Report the single model.

### 8h.6 Macro controls — three tested, three rejected

Extending the §8g method (next-session OLS, Newey-West 5 lags, from 2014-01-01,
`enters_f1` iff p < 0.05) to the two channels §8g left untested.

| Candidate | Coverage | next-session r | R² | p (HAC) | Enters F1 |
|---|---|---|---|---|---|
| Brent spot (EIA) | 100% | +0.024 | 0.0006 | 0.433 | no |
| EuroStoxx 50 | 100% | +0.062 | 0.0038 | 0.072 | no |
| EUR/TND (BCT) | 100% | +0.004 | 0.00002 | 0.810 | no |

Against `ret_lag0` at R² = 0.0691, the strongest candidate is **18× weaker** and misses
significance. The EU demand channel — §8g's more plausible remaining hypothesis, since
the EU takes ~70% of exports and tourism — comes closest (p = 0.072) but does not clear
the bar, and only on the same session (p = 0.008), which is not usable for prediction.

All three do show a weak link to **volatility**: |next return| p = 0.022 (Brent) and
0.020 (EuroStoxx). Magnitude, not direction. Consistent with §8c.

**Blueprint §5.2's F1 rung is now measured on all three channels and declined on all
three.** This is a documented deviation supported by evidence, not a gap. The power
argument in §8g applies with more force: at MDE 3.2pp, spending degrees of freedom on
R² ≈ 0.0006 controls makes a true effect harder to detect.

### 8h.7 H1 re-run

The baseline **improved** — `vol_chg_lag0` and four day-of-week dummies were added,
closing two of §8g's outstanding F0 gaps:

| | AUC | balAcc | MCC | Brier | Accuracy |
|---|---|---|---|---|---|
| price-only (F0) | **0.6074** | 0.5675 | 0.141 | 0.2801 | 0.5818 |
| + sentiment, `all` | 0.6016 | 0.5632 | 0.133 | 0.2830 | 0.5788 |
| + sentiment, `ex_price` | 0.6026 | 0.5651 | 0.137 | 0.2825 | 0.5807 |
| + sentiment, `placebo` | 0.6036 | 0.5723 | 0.151 | 0.2820 | 0.5863 |
| + sentiment, `orthogonal` | 0.6046 | 0.5609 | 0.128 | 0.2815 | 0.5758 |

**Every arm is below the baseline on AUC.** Holm-adjusted sign tests: nothing
significant (lowest adjusted p = 0.131, `orthogonal`). Diebold-Mariano on squared-error
loss of returns finds the degradation **significant** in 3 of 4 arms — `all` p = 0.039,
`ex_price` p = 0.038, `placebo` p = 0.036 — with `orthogonal` at p = 0.076. OOS R² falls
from 0.0615 to 0.053–0.057 in every arm.

New in this run: **block-bootstrap ΔAUC** (2,000 resamples, block length 20), which
§8g listed as outstanding. For `all`: ΔAUC −0.0058, CI95 [−0.0123, +0.0001],
p = 0.054, Holm 0.216.

Power is unchanged in substance: 933 discordant pairs, MDE at 80% power **3.2pp**,
`adequately_powered: false`.

**Verdict: H1 REJECTED, not merely unsupported.** The sign test is null and the
better-powered continuous test says the sentiment features make the forecast worse.

### 8h.7b Two documented figures corrected on recomputation (2026-09-28)

**The price-report share is 3.74%, not 10%.** §8d states "4,244 of 42,645 relevant
headlines (10.0%)", with ilboursa 11.9%, kapitalis 11.2%, leconomistmaghrebin 9.3%.
Recomputing `config.PRICE_REPORT_PATTERN` against the 46,013 canonical rows gives
**1,722 = 3.74%** — ilboursa 3.30%, kapitalis 4.71%, leconomistmaghrebin 4.62%, French
3.83%, English 0.00%.

The cause is a regex change, not a row-set change. Commit `f1177e0` introduced both the
v1 flat-alternation pattern and the 10% figures; commit `7ed9c0c` ("Address adversarial
methodology review") replaced the pattern with the v2 co-occurrence lookahead — §8e, S1 —
and edited the pattern while leaving the percentages in the comment above it. Running v1
on the pre-dedup, pre-issuer 42,135-row corpus reproduces 10.42% / 11.92% / 12.48% /
9.24%, which is where §8d's numbers come from.

The v2 pattern is the better one — it correctly stopped flagging bond issues, air-traffic
statistics and company earnings that merely contain `en baisse de`. But it under-flags on
brittle literals: `en hausse` misses "en petite hausse", `séance du` misses "séances", and
`démarre`/`évolue` are not in the verb list. 1,565 canonical rows carry an index token
with no move verb. **3.74% is therefore a floor, and the placebo arm is built on fewer
rows than §8d implies.** Zero English rows flagged is correct, not a gap: exactly one of
the 1,036 English canonical rows contains any index token at all.

Stale copies remain in `preprocessing/config.py:136`, `README.md` and §8d above. They are
left in place rather than silently rewritten, per the rule that the evidence chain records
corrections rather than overwriting history.

*2026-10-07 (ADR-002 F1):* `config.py` now quotes 3.74%; §8d carries a correction note
pointing here; `README.md` no longer quotes a share.

**The |return| autocorrelation +0.387 is window-specific.** It holds on the 2014+ sample
(recomputed +0.3868); on the full 4,167-session 2010+ sample it is **+0.4438**. The
signed-return figure +0.263 is robust (+0.2637 vs +0.2732 full-sample).

### 8h.8 What this does and does not establish

**Does:** the v2 prompt fixed the neutral collapse; a fine-tuned monolingual encoder is
a materially better instrument than TF-IDF; agreement is moderate-to-substantial on the
ordinal scale with a human anchor; three macro channels are measured and declined.

**Does not:** that news sentiment cannot predict Tunindex. What is rejected is that
*these daily aggregates, built from this instrument, over this window* add anything to
price lags. Three confounds remain live — 27.6% of labels are a qwen tiebreak, the
daily aggregation discards intra-day ordering, and the design is underpowered on the
sign test.

**Unresolved and blocking:** `hypothesis_results.json` does not record which scored
corpus fed it, and `features.py:46` still defaults to `04_scored.parquet` — the **v1**
file dated 2026-09-20 — while `04_scored_v2.parquet` and `04_scored_v2_camembert.parquet`
sit beside it. Until provenance is recorded, §8h.7 cannot be attributed to a specific
instrument.

## 8i. Instrument and translation reproduced; headline series; per-outlet H2 (2026-09-30)

Every figure in this section comes from a **committed script**, named in each
subsection, and was recomputed on 2026-09-29/30. None of it is regenerated by
`build_audit.py`; the named script is the reproducibility path. Figures credited to
`TsEDA.ipynb` come from the executed time-series EDA notebook at the repo root.

### 8i.1 The CamemBERT fine-tune, reproduced (`preprocessing/camembert_clf.py`)

The recipe is taken from the committed metadata: `almanach/camembert-base`, 3 classes
(`very_*` collapsed into their neighbour), 5 epochs, 3 seeds with probabilities
averaged, 15% of the training rows held out as a dev set. The metadata does **not**
record learning rate, batch size, max length or weight decay; those were set to
2e-5 / 16 / 64 / 0.01 and are written into every output as guesses.

Trained on the 2,339-row train split, graded on the 150-row **human** evaluation split:

| | Original (off-repo) | Reproduced |
|---|---|---|
| QWK | 0.6349 | **0.6178** |
| Accuracy | 0.660 | 0.687 |
| Nominal κ | 0.4876 | 0.4961 |
| Per-seed QWK | 0.586 / 0.644 / 0.593 | 0.589 / 0.617 / 0.544 |
| Majority floor | 0.567 | 0.567 |

The 0.017 QWK gap is inside the seed spread. The reproduced file's `macro_f1`
(0.406) averages over all five `LABELS`, two of them empty after the collapse, so it
is **not** comparable with the original's 0.669. Output:
`data/curated/finetune/camembert_3class_evaluation_repro.json`.

### 8i.2 The yearly models before 2019 are under-trained — 2016–18 is not a measurement

`score_corpus.py --model camembert --mode expanding --min-train 200` reruns the
leakage-free yearly refit: 39,692 of 46,013 headlines scored, 6,321 unscored.
Output: `04_scored_v2_camembert_repro.parquet`.

| Year scored | Gold rows the model saw | negative | positive | neutral |
|---|---|---|---|---|
| 2016 | 298 | 0% | 0% | **100%** |
| 2017 | 441 | 0% | 18% | 82% |
| 2018 | 582 | 0% | 41% | 59% |
| 2019 | 724 | 11% | 32% | 57% |
| 2020–26 | 893–2,128 | 9–22% | 29–35% | remainder |

Below ~700 training rows the model never predicts `negative`. From 2019 the
reproduction agrees with the committed `04_scored_v2_camembert.parquet` on 81–86% of
labels per year (74% overall), which is seed-level agreement.

The committed scores fail in the same years by a different route. On price-report
headlines — which restate the move of the session they describe, so a working
instrument must agree with that move's sign — `TsEDA.ipynb` §B1 finds sign agreement
**0.468** (n=348) in 2016–18 against **0.877** (n=725) from 2019, and a placebo
correlation with `ret_lag1` of ~0.000 against **+0.491**. The 2019 boundary was first
chosen **post hoc** from that table; it is now also motivated independently, as the
first year whose model saw more than 700 gold rows.

**Consequence for §8h.7.** About 28% of H1's 2,678 walk-forward predictions fall in
2016–18, where the sentiment features are noise. H1 has **not** been rerun. Pending
decision: rescore with `--min-train` ≈ 700 (sentiment starts 2019) and rerun H1 on
that window, declared as a post-hoc restriction.

### 8i.3 The saved model and the static fill — descriptive only

`camembert_clf.py --save data/models/camembert_3class` trains on train + validation
(2,780 rows, the 150 evaluation rows asserted absent) and saves 3 seeds (1.3 GB,
DVC). `--score-corpus` scores every relevant headline with it →
`04_scored_v2_camembert_static.parquet`, metadata `leakage_free: false`. That model
saw gold labels up to 2026 and scores ~2,780 headlines in-sample. It exists only to
fill the pre-2019 rows of the headline series (§8i.5), tagged
`sent_source = saved_model`. **It never enters a result.**

### 8i.4 The translation step, reproduced (`preprocessing/translate_headlines.py`)

`finbert_head_results.json` records `translator_revision: c4aed37b…`, which matches
the Hugging Face commit history of **`Helsinki-NLP/opus-mt-fr-en`**; the script pins
that revision. Local GPU, no API.

| Check | Result |
|---|---|
| `--check-gold` vs the committed gold translations | **2,835 / 2,857 identical (99.23%)**; the rest are small wording variants |
| Full corpus | 46,013 rows: 44,977 translated, 1,036 English passed through; 41 min on a GTX 1650 |
| Digits preserved (ordinals excluded) | 99.88% of French rows |
| Degenerate outputs (loops, truncation after `\|`) | 15 detected and retranslated by segment; 1 still flagged `translation_suspect` (a false positive) |

Known limits: French decimal commas are kept verbatim ("un dividende de 4,500 dinars"
= 4.5 dinars reads in English as four thousand five hundred); and `normalize.py` leaves
U+FFFC in 3 `headline_clean` values — an upstream defect, not fixed because it would
move dedup counts. Incremental: the output is its own cache, keyed on model revision.

### 8i.5 The per-headline series (`preprocessing/build_headline_series.py`)

`data/curated/tunindex_headline_series.csv`: 45,706 rows (one per headline), 3,179
sessions, 2014-01-02..2026-09-16. English `headline`, `source`, original `lang`,
CamemBERT `sent_label`/`sent_score`, `sent_source`, and the session's `close`, `ret`,
`ret_next`. Alignment is `map_to_next_session(side="right")`, unchanged.
`sent_source`: `yearly_refit` 30,858 rows (2019+, leakage-free), `saved_model` 14,848
(before 2019, look-ahead). Asserts on every run: headlines per session equal
`n_headlines` in `tunindex_timeseries.csv`; every row has English text; no
`yearly_refit` headline is scored by a model fitted after its publication.

### 8i.6 First per-outlet H2 run (`preprocessing/outlet_ranking.py`)

2019+ only, `yearly_refit` rows only: 1,927 sessions, 1,426 walk-forward predictions
(`min_train` 500, `refit_every` 20, embargo 5). Each outlet enters as its daily mean
score plus a `has_<outlet>` indicator. Tested only with ≥ 100 sessions of news **and**
≥ 10% non-neutral headlines.

Linear model (regress, take the sign); price-only baseline AUC **0.5981**; all outlets
together 0.5969, DM p = 0.57.

| Outlet | Sessions | In-sample weight (HAC t) | ΔAUC add-one | DM p (Holm) | LOO ΔAUC |
|---|---|---|---|---|---|
| leconomistmaghrebin | 1,822 | +0.044 (2.23) | +0.0024 | 1.00 | +0.0036 |
| ilboursa | 1,913 | −0.042 (−2.02) | +0.0013 | 1.00 | +0.0020 |
| lapresse | 448 | +0.089 (2.41) | −0.0022 | 1.00 | −0.0006 |
| kapitalis | 1,839 | +0.004 (0.23) | −0.0042 | **0.036, worse** | −0.0046 |

- **Price reports removed:** the ranking is unchanged; kapitalis is still the worst but
  Holm p = 0.10.
- **Gradient boosting** (`baseline.walk_forward(kind="gbm")`, new): baseline AUC
  0.5695, below the linear model's; no outlet is significant.
- **Not tested:** economist_tunisia_all (89 sessions), tap (20).
- **Not testable — the instrument is blind on English:** in 2019+ CamemBERT scores
  Guardian 162/162, NYT 207/210 and Economist 95/97 headlines `neutral`. Their
  sentiment column is a constant.

**Reading.** No outlet's sentiment adds out of sample, and in-sample weights of
|t| ≈ 2 do not survive the walk-forward. With 1,426 predictions this is
**INCONCLUSIVE**, not evidence that outlets are interchangeable. The one surviving
result is negative: kapitalis degrades the forecast. H2's international-vs-domestic
comparison cannot be run until the English outlets are scored by an English-capable
instrument.

### 8i.7 Data defects found by the time-series EDA (`TsEDA.ipynb`) — recorded, none fixed

1. **Phantom sessions.** The 19 zero-return sessions copy the previous row's close,
   high and low. 12 of them have zero volume, most on Tunisian public holidays, so
   `audit/trading_calendar.csv` still keeps some holidays as sessions, and `ret_next = 0`
   on the row before each is a fake target. (Supersedes "19 sessions are exactly flat"
   in `docs/architecture.md` §8.)
2. **Zero volume is often missing data.** Two contiguous blocks, 2021-09-01..30 and
   2026-04-14..05-06, show zero volume with normal returns. `vol_chg_lag0`, a
   price-only baseline feature, carries a fill value on 73 sessions.
3. **Look-ahead in the orthogonal arm.** `features.py:127–135` fits the residualisation
   coefficients on the whole frame, test period included (4 coefficients).
4. **`sent_resid_price_only_lag1`** is non-zero on 1,507 of 1,508 sessions where the
   placebo has no data: the 0-filled input was residualised. H1's orthogonal arm uses
   `sent_resid_lag1` and is unaffected.
5. **Brent returns on filled sessions** are non-zero on 76 of 80 forward-filled rows,
   74 of them repeating the previous return. (Supersedes "mechanically 0.0" in
   `docs/architecture.md` §8; the macro builder has no committed script.)
6. **Sentiment blackout.** No sentiment before 2016-01-04; the first 500-session
   training window lies entirely inside it, so `has_sent_lag1` acts as a 2016-onward
   dummy in every expanding window.
7. **Weekday effect.** Next-session up-share is 0.609 on Fridays against 0.499 on
   Tuesdays (χ² p ≈ 0.001, uncorrected), partly the 2025 drift. Exploratory.

### 8i.8 What is still orphaned

**Closed in this revision:** the fine-tuned CamemBERT (code exists; the committed
`04_scored_v2_camembert.parquet` is matched within seed noise, not regenerated
bit-for-bit) and the translation step (99.23% identical).

**Still orphaned:** the v2 gold-set construction, the XLM-R fine-tune, the FinBERT
head, the macro controls, the three `sent_resid_*_lag1` columns, and the build that
produced the committed `daily_features.parquet`.

## 9. Explicit blocked/skipped items (for transparency)

- Step 6 (BVMT missing sessions, high<low checks, stale-price runs, 20-date cross-check):
  **still not run — but no longer for the stated reason.** Market data now exists and is
  inventoried; the skip at `build_audit.py:313` is unconditional. See §8. This is now a code
  fix, not a data gap.
- Trading-day-based zero-news-day share and the overlap-window computation in step 9: **not
  run** — same reason; calendar-day proxies were substituted and labeled as such throughout.
- Live-site spot checks (step 5) and hand-labeling (step 8): **template generated, not filled
  in** — these require a human with a browser and judgment calls the audit shouldn't fabricate.

## 8j. Gold v3: Haiku labels for 2014–18, and sentiment usable from 2016 (2026-10-03)

**Why.** §8i.2: the yearly models for 2016–18 saw 298–582 gold rows and collapsed. The
binding constraint was labels before 2019, not the model.

**Annotator check, before any labelling.** Claude Haiku 4.5, run as a Claude Code
subagent under `PROMPT_V2`, labelled the 150 human-evaluation headlines from text alone
(no date, no source). Agreement with the human labels, 3-class quadratic κ, bootstrap
95% CI: **Haiku 0.756 [0.665, 0.831]**, qwen 0.676 [0.563, 0.772], ministral 0.565
[0.413, 0.690]. Haiku caught 36/36 human negatives; its systematic error is
neutral→positive (28 of 85 human-neutral rows, growth vocabulary). Those 150 Haiku
labels were **not** added to the gold set: the evaluation split is never trained on.

**Labelling.** `preprocessing/gold_haiku.py`: 1,800 canonical relevant headlines,
2014: 300 · 2015: 350 · 2016: 400 · 2017: 400 · 2018: 350 (100 of them a pre-2019 pilot),
excluding every duplicate cluster of a v2 gold row. 17 parallel Haiku subagents, 100 rows
each, chunks mixing years. Labels: neutral 917 · positive 520 · negative 323 ·
very_negative 21 · very_positive 19. All Haiku rows go to `train`; validation and the
150-row evaluation split are unchanged. → `sentiment_gold_v3{,_split}.csv`, 4,730 rows.
Raw label files: `data/curated/haiku_labels/`.

**Instrument, graded on the human 150** (`camembert_clf.py --gold sentiment_gold_v3.csv`,
Colab T4):

| CamemBERT trained on | QWK | accuracy | κ nominal | per-seed QWK |
|---|---|---|---|---|
| gold v2 (§8i.1 reproduction) | 0.618 | 0.687 | 0.496 | 0.589 / 0.617 / 0.544 |
| **gold v3** | **0.680** | **0.747** | **0.593** | 0.613 / 0.681 / 0.689 |

Every v3 seed is at or above the best v2 seed. With n = 150 the CI on each QWK is about
±0.08; "at least as good, probably better" is the defensible claim.

**Yearly scoring** (`score_corpus.py --model camembert --min-train 700 --gold
sentiment_gold_v3.csv`, resumable per-year cache) → `04_scored_v3_camembert.parquet`,
with class probabilities `p_negative/p_neutral/p_positive`. 39,692 scored; everything
before 2016 is unscored (the 2015 model would see < 700 rows). 0 headlines scored by a
model whose training cutoff is after their publication date.

| year | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| negative | 17.7% | 18.2% | 18.6% | 17.3% | 25.6% | 21.1% | 21.8% | 19.7% | 13.8% | 11.2% | 11.6% |
| neutral | 58.8% | 51.9% | 52.6% | 54.9% | 48.5% | 51.0% | 51.9% | 52.7% | 59.4% | 63.0% | 59.7% |

The 2016–18 collapse is gone. **Validity check** — price-report headlines restate the
session's own move, so a working instrument must agree with its sign (non-neutral
labels, same-session return, sessions with ret ≠ 0):

| scores | 2016–18 | 2019+ |
|---|---|---|
| v2 CamemBERT, yearly (§8i.2) | 0.532 (n=220) | 0.875 (n=805) |
| **v3 CamemBERT, yearly** | **0.872 (n=392)** | **0.891 (n=814)** |

Agreement with the v2 yearly labels: 0.59–0.72 in 2016–18 (v2 was broken there),
0.81–0.87 from 2019 (seed-level).

**Consequence.** Sentiment is usable from **2016**, not 2019, which adds about 750
sessions to every test. H1 and H2 (§8h.7, §8i.6) were run on v2 scores and have not
been rerun.

**Limits, to be stated in any write-up.** (1) Haiku is a single LLM annotator, and an
LLM knows what happened after 2014. Dates and sources were hidden, but hindsight
cannot be ruled out; robustness: rerun any result with the Haiku years' labels excluded.
(2) Claude wrote `PROMPT_V2`, so Claude-family labels are not independent of the rubric.
(3) Subagent labelling is not regenerable bit-for-bit; the raw files are the record.
(4) Label rates varied across the 17 subagents (positive 12%–46% per chunk); chunks mix
years, so this adds noise rather than year-specific bias.

## H3. Direction (drop / flat / rise) and firm drawdowns (2026-10-03)

Pre-registered in `audit/PREREG_H3.md`, frozen at tag `prereg-h3-v1` before any H3
model was fitted. Code: `preprocessing/h3.py` (committed before the run, tests in
`test_h3.py`). Output: `data/curated/h3_results.json`. Sentiment: v3 CamemBERT
probabilities (§8j). Window 2016-01-04 onward, 500-session warm-up, refit every 20
sessions, embargo max(5, h). The 19 phantom sessions are removed.

### H3a (primary): next-session direction, four arms

Price-only baseline: 2,161 predictions (2018-01 → 2026-09), macro AUC 0.592, log-loss
1.0790, predicted class shares 37 / 34 / 30% (no collapse). Positive Δ log-loss means
news made the forecast worse.

| arm | Δ log-loss [95% CI] | p (block bootstrap) | p (Holm) | MDE (80%) | Δ AUC [95% CI] | DM p |
|---|---|---|---|---|---|---|
| all | +0.0028 [−0.0003, +0.0060] | 0.095 | 0.19 | 0.0046 | −0.004 [−0.010, +0.001] | 0.088 |
| ex_price | +0.0030 [+0.0000, +0.0060] | 0.052 | 0.19 | 0.0044 | −0.005 [−0.010, −0.000] | 0.059 |
| placebo | +0.0030 [−0.0000, +0.0060] | 0.048 | 0.19 | 0.0043 | −0.004 [−0.009, +0.001] | 0.044 |
| orthogonal | +0.0028 [−0.0003, +0.0060] | 0.095 | 0.19 | 0.0046 | −0.004 [−0.010, +0.001] | 0.087 |

**Verdict under the pre-registered rule: INCONCLUSIVE.** No arm passes in either
direction after Holm. Every point estimate says news slightly worsens the forecast,
which is the direction H1 found (§8h.7), but none clears correction.

**Design finding (post hoc).** The `orthogonal` arm reproduces `all` to the fourth
decimal. In a linear model that already contains `ret_lag0`, `ret_lag1` and `log_n`,
residualising tone on those same columns changes almost nothing (Frisch–Waugh). The
arm adds no information here, and the same holds for H1's orthogonal arm. A useful
version would residualise on controls that are *not* in the model.

### H3b (secondary): 5 and 20 sessions

| horizon | Δ log-loss [95% CI] | p (Holm) | MDE | Δ AUC |
|---|---|---|---|---|
| 5 | +0.0016 [−0.004, +0.008] | 0.67 | 0.008 | −0.001 |
| 20 | −0.0055 [−0.017, +0.005] | 0.67 | 0.016 | +0.008 |

Null at both. At h = 20 the model predicts "rise" 52% of the time against balanced
training classes: the 2025 rally, not news.

### H3c (secondary): firm drawdowns > 12% within 20 sessions

77 tickers, 92,380 firm-session predictions (2018–2022), event rate 8.2%.

| | price-only | + news |
|---|---|---|
| PR-AUC | 0.179 | 0.182 |
| recall at the training-set 95th-percentile threshold | 18.1% | 18.9% |
| realised alarm rate | 6.4% | 6.7% |
| median lead time (sessions) | 15 | 16 |

Δ PR-AUC +0.0025 [−0.003, +0.008], p 0.38, MDE 0.008: **null**. The price-only model
itself carries information (PR-AUC 2.2× the event rate, about three weeks of lead).
Probability *levels* are inflated by the balanced class weights (decile means 0.25–0.79
predicted vs 0.04–0.22 observed); the *ranking* is monotone across deciles.

### Robustness (§10 of the pre-registration; uncorrected)

- `all` arm on 2019+ predictions only: Δ log-loss +0.0025, p 0.09. The Haiku-labelled
  years do not drive the result.
- v2 scores (labels, not probabilities), window starting 2019: Δ −0.0030, p 0.14.
  Opposite sign, not significant, and not comparable one-to-one (different window,
  warm-up and tone measure).

### Deviations from the pre-registration

1. The orthogonal arm is redundant by construction (above); it is reported as run.
2. The crash alarm threshold is the 95th percentile of *training-set* probabilities;
   the realised test alarm rate is 6.4–6.7%, not 5%.

### Conclusion

With a better instrument (human-eval QWK 0.680), sentiment usable from 2016, a
probability target and a firm-level crash panel, news tone adds nothing measurable out of
sample at any horizon. Every null is stated with its minimum detectable effect, so none
of this shows that Tunisian news *cannot* predict the market. It shows that daily
headline tone, measured this way, adds nothing that price history does not already
carry. Price history alone gives a working three-week drawdown warning at the firm level.

## P0. Test bench, controls and MDE table (ADR-001, 2026-10-06)

Plan: ADR-001 §8, P0 card. The owner's decisions on ADR Q1–Q4 and on every P0 choice are
in `STATUS.md`. Code: `preprocessing/bench.py`, tests `preprocessing/test_bench.py`
(`python3 -m pytest preprocessing`: 130 passed).
- The harness reproduces `h3.walk_forward_proba` and `baseline.walk_forward` exactly
  (tests). It refits every transform in-fold and uses embargo max(5, h).
- It seals index sessions from 2024-01-01 and firm sessions from 2021-01-01, unless
  `--confirm` finds the tag `prereg-<phase>-v1` (tested).
- Controls ran on the design window 2016-01-04 → 2023-12-29, 1,496 predictions per path.
- Three runs, each in its own file. All are reported.

### Controls (100 runs each; bands fixed by the owner before run 1)

Planted signal found: band 72–88. False finds (either direction): at most 9.

| run | null for log-loss | direction, log-loss: planted / shuffled / stale | next return, Clark-West: planted / shuffled / stale | G0 |
|---|---|---|---|---|
| 1 (`p0_results.json`) | 3 iid N(0,1) features | 86 / 3 / **19** | 87 / 2 / 7 | fail |
| 2 (`p0_results_run2.json`) | phase-randomised surrogates of the news block | 79 / 5 / **10** | 82 / 2 / 7 | fail |
| 3 (`p0_results_run3.json`) | surrogates, scaled by √(spread² + block-bootstrap SE²) | 84 / 0 / 0 | 82 / 2 / 7 | **pass** |

- **Run 1.** Stale news (the real block shifted circularly at least 250 sessions away)
  beat iid noise in 17 of 100 runs: slow-moving series beat white noise by luck. The
  planted-signal calibration (10 runs) overshot: median statistic 4.73 against 2.8.
- **Run 2.** The surrogates keep each news column's spectrum, the cross-correlation and the
  exact values. Stale news still produced 10 false finds (6 better, 4 worse).
  - A planted signal swung 1.76× the surrogate spread (normal approximation).
  - The design-window block-bootstrap SE (0.00212) combined with the surrogate spread
    (0.00142) gives 1.80× that spread.
  - The approved limit of 9 came from a normal approximation; the exact binomial limit for
    100 runs is 10 (P(≥ 10 | calibrated) = 0.028). The owner kept 9 and chose to widen the
    yardstick.
- **Run 3.** The planted signal at the MDE is found 84 times (median statistic 2.99 vs
  target 2.8; spread 1.03 SE). The log-loss test is now conservative under the null: 0
  false finds where a calibrated test shows about 5 (P(0) = 0.006). The cost is a larger
  MDE: 0.0056 log-loss, against 0.0040 for the surrogate spread alone.
- The Clark-West path was the same in every run and passed every time.

Each yardstick change was decided from the control results (the re-read numbers below
were also visible at the time) and fixed before the next run. The owner approved the
MDE table below on 2026-10-06: **G0 passed.**

### "News made the forecast worse", re-read (ADR T2)

| | run 1 yardstick (iid) | run 2 (surrogates) | run 3 (validated) | Clark-West |
|---|---|---|---|---|
| H3a, four arms (stored Δ log-loss +0.0028 to +0.0030) | z 0.08–0.37 | z 0.81–1.09 | z 0.44–0.62, p 0.54–0.66 | not applicable |
| original H1 (v2, 2014+), four arms | z 2.30–8.02 | z 1.91–8.59 | z 0.80–1.05, p 0.29–0.42 | −0.87 to −1.17, p 0.24–0.39 |

Under the validated yardstick and under Clark-West, neither result shows harm: news did
what random series of the same drift do. H1's original Diebold-Mariano "worse" (stored
p 0.036–0.039 in three arms) does not survive the nested-model correction.

**Provenance.** The committed `daily_features.parquet` does not reproduce
`hypothesis_results.json` exactly. Same 2,678 predictions; DM p recomputed
0.027 / 0.032 / 0.036 / 0.071 against stored 0.039 / 0.038 / 0.036 / 0.076
(all / ex_price / placebo / orthogonal). Same verdict. This matches the gap in
`docs/architecture.md` §7 item 3. Recomputed numbers are used from now on (owner,
2026-10-06).

### H1 rerun on v3 scores (P0 gap; a replication, exempt from the seal)

H1 as pre-registered (OLS on the next return, `ret_lag0..2`, four arms), on v3 scores
from 2016, phantom sessions removed. The orthogonal arm is residualised in-fold on
`abs_ret_lag0`, `range_pct_lag0` and `log_headlines_lag0`, none of which is in the model
(owner, 2026-10-05). 2,161 predictions, baseline AUC 0.5927. Clark-West decides (MSE
target); McNemar and DM are H1's original tests.

| arm | k | Δ MSE [95% CI] | Clark-West (p) | Holm (CW) | McNemar p | DM p | Δ AUC |
|---|---|---|---|---|---|---|---|
| all | 4 | −1.39e-08 [−7.78e-08, +4.64e-08] | 1.39 (0.164) | 0.49 | 0.363 | 0.693 | −0.0001 |
| ex_price | 4 | −1.17e-08 [−7.51e-08, +4.68e-08] | 1.33 (0.183) | 0.49 | 0.491 | 0.723 | −0.0006 |
| placebo | 4 | +5.16e-08 [−1.72e-08, +1.32e-07] | −0.70 (0.486) | 0.49 | 0.795 | 0.122 | −0.0050 |
| orthogonal | 1 | −2.37e-08 [−8.99e-08, +3.96e-08] | 1.77 (0.077) | 0.31 | 0.103 | 0.538 | +0.0023 |

- Holm minima: McNemar 0.41, DM 0.49.
- Against surrogates (descriptive for an MSE target): z −1.19, −1.17, −0.18, −1.07.
- Clark-West MDE 9.1e-08 to 1.0e-07 per arm.
- No arm gains more than 0.02 AUC, so the tripwire did not trigger.

**INCONCLUSIVE.** No arm passes, and H1 has no pre-registered smallest effect of
interest. H1's arms carry 4 text-derived columns, more than the ADR's limit of 2 for new
models; they are run as pre-registered.

### MDE table (approved 2026-10-06)

The smallest effect each planned primary test detects 80% of the time. Confirmation MDEs
scale the design SE by √(design units / confirmation units), with units counted from dates
and headline counts. No sealed price was read.

| planned primary test | unit | design (n) | design MDE | confirmation (n) | confirmation MDE |
|---|---|---|---|---|---|
| P1 news block (3 features), Δ QLIKE vs HAR | index session | 1,493 | 0.0054 (1.9% of baseline 0.2866) | 665 | 0.0081 (2.8%) |
| P2 term c, AR over 1 trade | firm trade day | 69,072 (1,243 dates) | 0.083 | 505 dates | 0.131 |
| P2 term c, AR over 5 trades | firm trade day | 68,784 (1,239 dates) | 0.263 | 505 dates | 0.411 |
| P3a word score vs firm reaction, \|r\| | firm event with issuer news | 3,208 | 0.049 | 970 | 0.090 |
| P3b word score vs index move, \|r\| | session with non-price news | 1,997 | 0.063 | 665 | 0.109 |

- **P1.** The target and HAR baseline are provisional, built for the MDE only. The null
  uses surrogates of H3's tone, has_news and log_n as a stand-in until P1 builds its own
  block (novelty). Three zero-range design sessions are not targets; the P1 prereg decides
  how to treat them.
- **P2.** Random news flags at the design rate (4.5%), 100 seeds.
  - The date-clustered SE is smaller than the spread of the estimate across seeds:
    0.030 vs 0.034 (1 trade), 0.094 vs 0.123 (5 trades). P2 inference therefore needs the
    time-block bootstrap the P2 card lists.
  - 957 design events have no trade within 5 sessions and are dropped, as the card asks.
  - The 2021–22 rows carry no price-derived value.
- **P3.** ADR T1's formula for one pre-specified score, |r| ≥ 2.8 / √n.

### Implementation notes

- The installed joblib (1.1.1) deadlocks under Python 3.12. Runs use a stdlib fork pool;
  no dependency was changed.
- Reproduce run 3: `OMP_NUM_THREADS=1 python3 preprocessing/bench.py --jobs 10 --output data/curated/p0_results_run3.json`.

### Conclusion

The bench passes its controls and its detection limits are known. Both "news made it
worse" results were the cost of fitting extra parameters, not harm. H1 on the better v3
sentiment still finds nothing. Next: P1 (index volatility), only after its interview and
pre-registration.

## P1. News flow and the size of the next index move (ADR-001, 2026-10-06)

- **Pre-registration.** `audit/PREREG_P1.md`, frozen at tag `prereg-p1-v1` (commit
  `1851e87`) before the design run.
- **Code.** `preprocessing/p1.py` on `bench.py`; tests in `test_p1.py`
  (`python3 -m pytest preprocessing`: 132 passed).
- **Outputs.** `p1_controls.json`; `p1_design.json` (committed in `34fff98` before the
  sealed run); `p1_confirm.json` (the one sealed run).
- **Target.** Next-session Parkinson variance.
- **Baseline.** HAR on log range, the last |return|, the weekday and the days to the
  session.
- **News block.** log count, v3 negative share, and word-bigram novelty against the
  previous 250 sessions.
- **Test.** QLIKE read against 100 surrogates of the block, scaled with the
  block-bootstrap SE (§P0).
- **SESOI.** 3% of the baseline's mean QLIKE (owner).

**Controls** (design window, before the tag): the planted signal was found in 76 of 100
runs (median statistic 2.68); shuffled labels gave 0 false finds and stale news 1. Pass.

### Primary: headlines without price reports (decides G1)

| run | sessions | baseline QLIKE | effect vs surrogates [95% CI] | share of baseline | MDE | SESOI | verdict |
|---|---|---|---|---|---|---|---|
| design | 1,493 (2018-01-08 → 2023-12-28) | 0.2866 | −0.0007 [−0.0044, +0.0031] | −0.24% | 0.0053 | 0.0086 | NO EFFECT WORTH HAVING |
| **sealed** | 664 (2024-01-02 → 2026-09-15) | 0.3015 | −0.0003 [−0.0040, +0.0035] | −0.08% | 0.0053 | 0.0090 | **NO EFFECT WORTH HAVING** |

**G1 not passed**: the sealed run shows no improvement. Under the ADR, P3 adds no
volatility label and P3's index arm becomes exploratory only.

### Every other arm and family

| | design | sealed |
|---|---|---|
| all headlines | −0.0013 [−0.0053, +0.0026], no effect worth having | +0.0002 [−0.0040, +0.0045], no effect worth having |
| price reports only | −0.0005 [−0.0032, +0.0022], no effect worth having | +0.0016 [−0.0021, +0.0052], no effect worth having |
| S1: count / negative share / novelty alone, Holm p | 1.00 / 1.00 / 1.00 | 0.61 / 0.77 / 0.61 |
| S2: Clark-West on log variance | +0.89 (p 0.38) | −0.51 (p 0.61) |
| S3: next squared return | no effect worth having (Holm p 0.78) | no effect worth having (Holm p 0.81) |
| S3: next 5 squared returns | no effect worth having (Holm p 0.57) | **INCONCLUSIVE**: −0.0096 [−0.0281, +0.0090] against a SESOI of 0.0191 (Holm p 0.62) |

- Zero-range sessions, not targets: 3 in the design window, 0 in the sealed one.
- The sealed run's MDE (0.0053) is smaller than the 0.0081 projected at G0. The
  projection scaled the design SE by the session count, and the sealed window turned out
  less variable.

### Deviations from the pre-registration

None.

### Conclusion

How many headlines a session carries, how negative they are and how unusual they are
add nothing to the forecast of the next session's swing once recent swings are known.
That holds in 2016–2023 and in the sealed 2024–2026 window. Both primary intervals exclude
the smallest gain the owner called worth having, so this is an absence measured at that
size, not only a lack of power. The same-day link between headline counts and price
swings (§8c) does not carry into a forecast beyond the HAR baseline. Next: P2 (firm news
vs no news), after its interview.

## P2. Firm news vs no news (ADR-001, 2026-10-06)

- **Pre-registration.** `audit/PREREG_P2.md`, frozen at tag `prereg-p2-v1` (commit
  `d83223f`) before the design run.
- **Code.** `preprocessing/p2.py` on `bench.py`; tests in `test_p2.py`
  (`python3 -m pytest preprocessing`: 136 passed).
- **Outputs.**
  - `p2_controls_run1.json` (failed) and `p2_controls.json`;
  - `p2_design.json`, committed in `bf6ca98` before the sealed run;
  - `p2_confirm.json`, the one sealed run.
- **Units.** Firm trade days from ALL_DATA.csv, duplicates dropped. A day is kept only if:
  - the stock traded within 5 sessions before and after it;
  - no trade-to-trade move beyond ±10% appears in the move or in its target window. The
    screen was motivated by apparent unadjusted ex-dates, but most of what it removes is
    something else (see "Units and drops").
- **Tests.**
  - c in AR_k = a + c·r·news + b·r + d·news + e·r_m, at 1 and 5 trades;
  - g in |AR_1| on news, with firm intercepts and the firm's HAR;
  - each read against the mean under 100 sets of random flags, with a 20-date block
    bootstrap SE (all firms together), and Holm across the three.
- **SESOI (owner).** c: 0.20 at 1 trade, 0.40 at 5 trades. g: 10% of the mean |AR_1|.

**Controls** (design window, before the tag).
- Run 1 failed on the volatility test. Shuffled targets gave 30 false finds and stale news
  15, all negative. Firms with more news are calmer, and the one-intercept model read that
  as a news effect.
- Owner: firm intercepts in the volatility model only.
- Run 2 passed (c1 / c5 / vol):
  - planted signal found 78 / 82 / 75;
  - shuffled targets, false finds 9 / 4 / 5;
  - stale news, false finds 4 / 6 / 5.

### Units and drops

| window | firm trade days (firms) | previous trade > 5 sessions back | next trade > 5 sessions ahead | move > 10%, 1-trade window | move > 10%, 5-trade window |
|---|---|---|---|---|---|
| design 2016–2020 | 70,435 (76) | 974 (1.4%) | 972 (1.4%) | 454 (0.6%) | 1,126 (1.6%) |
| sealed 2021–2022 | 25,283 (73) | 560 (2.2%) | 625 (2.5%) | 217 (0.9%) | 544 (2.2%) |

- In the sealed window, "next trade" includes each firm's last trade before the data end
  (2022-12-30).
- Firms hit most often:
  - gaps: AST, STIP, STEQ (design); AST, MAG, SMD (sealed);
  - moves beyond 10%: STEQ, SIPHA, STIP (design); UADH, STIP, SERVI (sealed).
- Counts by year and by firm are in the JSON outputs.
- **The ±10% screen is mostly not an ex-date screen.**
  - Of the 243 design-window moves beyond 10%, only 19 came one session after the previous
    trade, the pattern of the ex-dates that motivated the screen.
  - 122 span 2–5 sessions and 102 more than 5. Most are multi-session moves of thinly
    traded stocks, where the ADR expects effects to live.
- **The table is not a full reconciliation.** Its four categories overlap, and they leave
  out rows lost to a missing target or control: last trades cut by the seal, the HAR
  warm-up, a missing index level.
  - Firm trade days minus units: 2,309 / 3,143 / 2,407 in design (c1 / c5 / vol) and
    1,167 / 1,705 / 1,227 sealed.
  - The rest is not itemised; P3's code should count every category.
- **Phantom sessions were not dropped**, against data rule 2. The review found this.
  - `p2.py` keeps firm rows dated on the 19 phantom sessions: 237 design rows (12 sessions,
    every one with volume > 0) and 24 rows in 2021–22.
  - On those dates the index level is mostly copied (r_m = 0 in 210 of the 237).
  - 235 design c1 units have a next trade on a phantom session.
  - Impact (post hoc, design window): the volatility effect moves by −2.2%, and no verdict
    changes (see Post-hoc checks).

### Primary: headlines without price reports (decides G2)

| run | test | units (news days) | effect vs random flags [95% CI] | Holm p | MDE | SESOI | verdict |
|---|---|---|---|---|---|---|---|
| design | c, 1 trade | 68,126 (2,940) | +0.095 [+0.046, +0.145] | < 0.001 | 0.071 | 0.20 | no effect worth having (drift with news) |
| design | c, 5 trades | 67,292 (2,897) | −0.003 [−0.124, +0.118] | 0.96 | 0.173 | 0.40 | no effect worth having |
| design | volatility | 68,028 (2,933) | +0.00158 [+0.00101, +0.00214] | < 0.001 | 0.00081 | 0.00130 | CHANNEL (bigger next move) |
| **sealed** | c, 1 trade | 24,116 (841) | +0.093 [+0.017, +0.168] | 0.033 | 0.108 | 0.20 | **no effect worth having** (drift with news) |
| **sealed** | c, 5 trades | 23,578 (826) | −0.004 [−0.143, +0.136] | 0.96 | 0.200 | 0.40 | **no effect worth having** |
| **sealed** | volatility | 24,056 (837) | +0.00222 [+0.00127, +0.00318] | < 0.0001 | 0.00136 | 0.00121 | **CHANNEL** (bigger next move) |

**G2 passed** on the volatility channel. In the sealed run the effect is 18.4% of the mean
next-trade |AR| (0.01211).
- The interval's lower end is 10.49% against a SESOI of 10%. An SE 6.2% larger would put
  it inside, so "above the SESOI" is thin.
- The CHANNEL verdict needs only a Holm p below 0.05 and an interval not inside ±SESOI, so
  it does not depend on that margin.
- Under the ADR, P3 targets this channel; the G2 review with the owner sets how.

- The sealed volatility MDE (0.00136) came out above the 0.00099 projected in the
  pre-registration, and above the SESOI. The effect cleared it.
  - The projection came from planted iid flags. The real news flags cluster, so their
    bootstrap SE is larger: 1.20 times the random-flag spread in design, 1.06 sealed.
- Centring on iid random flags removes no bias, since their expected coefficient is zero
  by construction. Protection against artefacts from the flags' structure came from the
  stale-news control instead (volatility: 5 of 100).
- Moves with news continue further into the next trade by about the same amount in both
  windows: effect +0.095 design, +0.093 sealed (raw c 0.092 and 0.095). Both intervals stay
  inside ±0.20.
- The sealed interval excludes 0 only with the ±10% screen. Keeping those moves in gives
  +0.147 [−0.014, +0.309], inconclusive (S3 below).
- Without news, the next-trade continuation b is +0.070 in design and −0.014 in the sealed
  run.

### Every other arm and family

| | design | sealed |
|---|---|---|
| all headlines | same verdicts: c 1 trade +0.098 (MDE 0.069); c 5 trades MDE 0.169; volatility +0.00153 (MDE 0.00081), CHANNEL | c 1 trade +0.083 [+0.010, +0.156] (MDE 0.104), no effect worth having; c 5 trades (MDE 0.203) no effect worth having; volatility +0.00221 (MDE 0.00132), CHANNEL |
| price reports only (the rule 6 placebo) | c 5 trades (45 news days) −0.65 [−1.09, −0.21] (MDE 0.632), CHANNEL, Holm 0.012; c 1 trade and volatility (47 news days) inconclusive (MDE 0.361; 0.00543) | 6 news days: **not estimable** (the bootstrap pins the coefficient to 0 in resamples that miss them) |
| S1 Dimson β | same verdicts as the primary (MDE 0.071 / 0.172 / 0.00082) | same verdicts as the primary (MDE 0.109 / 0.198 / 0.00133) |
| S3 moves beyond ±10% kept | same verdicts (MDE 0.080 / 0.262 / 0.00093) | c 1 trade +0.147 [−0.014, +0.309] (MDE 0.231), **inconclusive**; c 5 trades (MDE 0.373) no effect worth having; volatility (MDE 0.00170) CHANNEL |
| S4 leave-one-firm-out (range of the effect) | c1 0.088 to 0.104; c5 −0.025 to +0.026; vol 0.00148 to 0.00168 | c1 0.075 to 0.103; c5 −0.018 to +0.022; vol 0.00196 to 0.00235 |

The volatility channel holds in every family except price reports only, which has too few
news days to read: inconclusive in design, not estimable sealed. The sealed c1 verdict
depends on the ±10% screen.

### Deviations from the pre-registration

None: `git diff prereg-p2-v1 -- preprocessing/p2.py` is empty.

**Departures from the ADR P2 card, and who decided:**

| Departure | Decided by |
|---|---|
| backward 5-session rule as well as forward | owner (T7) |
| ±10% move screen | agent, under the owner's delegation |
| firm intercepts in the volatility model | owner, after controls run 1 |
| block bootstrap only (the card also names date-clustered SE) | owner (clustered SE runs small, §P0) |
| centring on iid random flags | owner |
| c decides; b < 0 is reported, not tested | owner, default stated at the interview |
| news window "after the previous trade" (card: "previous session") | inherited from P0's `bench.firm_panel` |
| \|r_m\| control in the volatility model | owner, default stated at the interview |
| same-session range not conditioned on (T8 asks for it) | **nobody: an omission** |
| phantom sessions kept (data rule 2 says drop them) | **nobody: an omission** |

**Reconciling numbers in PREREG_P2's "What was known":**
- The run counts 974 trade days with a previous trade more than 5 sessions back: 969 real
  gaps plus 5 first-ever trades.
- The probe's 947 came from `bench.firm_panel`, which restarts the gap count in 2016. The
  rest of the difference was not traced.
- The 24 of 3,844 headlines and the 17 drops / 4 rises came from scratch checks run on
  2026-10-06. Those scripts are not kept in the repo.

### Conclusion

**Volatility.** After a day with news about a firm, that firm's next trade moves more than
its recent swings predict. The effect shows in 2016–2020 and again in the sealed 2021–2022
window, where it is 18% of the average next move and clears the 10% the owner called worth
having. This is the daily channel G2 asks for.

**Drift.** Moves with news also carry slightly further into the next trade, by about 0.09
of the move in both windows. That is less than the 0.20 worth having.
- In design the interval excludes 0 with or without the ±10% screen.
- Sealed, it excludes 0 only with the screen (Holm p 0.033); without the screen it is
  inconclusive.

Over five trades there is nothing.

**Caveats** (the second to fourth were raised by the review).
- Headlines are date-only, so part of the volatility effect may be the first reaction to
  news published after the close. D1 would separate the two.
- **Corporate actions.** Prices are not adjusted for them. A dividend, detachment or
  bonus-share headline dated on or before a trade, followed by an ex-date at the next
  trade, gives a large |AR_1| with no reaction to news. Ex-dates below 10% pass the screen.
  - Post hoc (design window): removing those headlines shrinks the volatility effect by
    11.5%. It stays a CHANNEL (see Post-hoc checks).
  - The news main effect on AR_1 is positive in both windows (d +0.00100 design, +0.00153
    sealed), which ex-date drops alone would not produce.
  - Without a check, P3's word list could learn corporate-action words ("dividende",
    "détachement", "AGO") as volatility words.
- **T8.** The same-session range is not conditioned on; only |r_t| enters, linearly. Post
  hoc, adding the range, |r|² and date effects moves the volatility effect by −3.4%.
- **Phantom sessions** are kept (see Units and drops).
- The confirmation window covers two years.

**G2 review (owner, 2026-10-06).**
- P3's firm-event arm targets the volatility channel. Its labels are the size of the next
  move beyond the in-fold firm HAR model, not the sign of the residual return on the P3
  card.
- No new data at this gate (D1, D2 and D3 to be revisited at G3).
- The P3 card adds a volatility label only if G1 passed, and G1 did not. Using one for
  firm events rests on G2 and this review, and PREREG_P3 must record it as such.
- Next: P3, after its interview.

### Review (2026-10-06)

The owner asked for an independent review against the ADR. A subagent ran it, read-only,
with the `engineering:code-review` skill. Findings, with numbers re-checked against the
JSONs:
- **No blocker.** The pre-registered result stands: `p2.py` is unchanged since the tag, the
  verdicts follow PREREG §6, the seal held, and 136 tests passed.
- **Corrected in this section:**
  - the ±10% screen's description;
  - the c1 screen dependence;
  - the "whole interval above the SESOI" wording;
  - news-day counts (45, not 47, for price-only c5);
  - the placebo reading;
  - MDEs added for every secondary family;
  - the departures table;
  - the drop reconciliation;
  - the PREREG number sources.
- **Tests added** (now 141 passed, counting the post-hoc check's own test):
  - the confirm guard now runs with the tag present;
  - the ±10% screen windows;
  - Dimson β is past-only;
  - the verdict order.
- **Post-hoc checks**, approved by the owner and run on 2016–2020 only (below): the T8
  range, corporate-action headlines and phantom sessions.
- **For P3:**
  - `--confirm` should also check that the code matches the tagged code;
  - use an annotated tag (`prereg-p2-v1` is lightweight, `prereg-p1-v1` annotated);
  - nulls should keep the flags' structure;
  - the volatility baseline should include the news flag.

### Post-hoc checks (owner, 2026-10-06; design window 2016–2020 only)

`preprocessing/p2_posthoc.py` writes `data/curated/p2_posthoc.json`. `p2.py` is unchanged;
each check swaps one input or one model piece of it. None of them can change G2.
- **Firm High/Low check** (77,135 design firm days): 0 non-positive lows, 0 highs below the
  low, 1 close outside its range, 17,884 zero-range days. The range is usable.
- **Phantom sessions:** 237 design rows dropped from ALL_DATA, along with the copied index
  rows.
- **Corporate actions:** 254 issuer-headline rows removed. They matched dividende,
  détachement, coupon, mise en paiement, AGO/AGE, assemblée générale, attribution gratuite,
  actions gratuites or augmentation de capital. The volatility units lose 198 news days
  (2,933 → 2,735).

| check | volatility effect (share of mean \|AR_1\|) [95% CI] | change | c, 1 trade | c, 5 trades |
|---|---|---|---|---|
| design, as pre-registered | +0.00158 (12.1%) [+0.00101, +0.00214] | — | +0.095 | −0.003 |
| phantom sessions dropped | +0.00154 (11.8%) [+0.00097, +0.00211] | −2.2% | +0.089 | −0.017 |
| corporate-action headlines removed | +0.00140 (10.7%) [+0.00085, +0.00194] | −11.5% | +0.089 | −0.022 |
| T8: + range and \|r\|² | +0.00154 (11.8%) [+0.00097, +0.00210] | −2.6% | unchanged | unchanged |
| T8 + date effects | +0.00152 (11.7%) [+0.00096, +0.00208] | −3.4% | unchanged | unchanged |
| all three together | +0.00132 (10.2%) [+0.00077, +0.00187] | −16.1% | +0.082 | −0.036 |

**No verdict changes.**
- Volatility is a CHANNEL in every check (Holm p < 0.0001).
- c at 1 trade and at 5 trades stay "no effect worth having".

**Reading.** The volatility channel is not produced by these three mechanisms. But:
- corporate-action headlines carry about 11% of it;
- with all three fixes, the design-window effect sits at the SESOI: 10.2% against 10%,
  with the lower end at 5.9%.

**For P3:**
- mask or exclude the corporate-action vocabulary;
- drop phantom sessions;
- plan around an effect about the size worth having, not comfortably above it.

## P3. A market-labelled word list for firm events (ADR-001, 2026-10-06)

- **Pre-registration.** `audit/PREREG_P3.md`, frozen at the annotated tag `prereg-p3-v1`
  (commit `8c5e854`) before the design run. The sealed run checked the tag, and checked
  that `preprocessing/` was identical to it.
- **Code.** `preprocessing/p3.py`.
  - `p2.panel` gained `start` and `drop_phantoms`. Its default output is unchanged
    (`assert_frame_equal` against a snapshot).
  - Tests: `test_p3.py` (`python3 -m pytest preprocessing`: 146 passed).
- **Outputs.**
  - `p3_controls_run1.json` and `p3_controls_run2.json` (failed), `p3_controls.json`;
  - `p3_power.json`;
  - `p3_design.json`, committed in `351bc03` before the sealed run;
  - `p3_confirm.json`, the one sealed run.
- **Units.** Firm events are P2's volatility units with issuer news, with phantom sessions
  dropped. Test events: 2,302 in design (2017–2020) and 837 sealed (2021–2022).
- **Label and words, from the card.**
  - The label is the next trade's |AR| minus the in-fold firm model's forecast; the top
    and bottom terciles train the words.
  - Words: issuer names masked, corporate-action words removed, single words and pairs.
    A word must appear in 30 or more events across 6 or more quarters, and pass
    Benjamini–Hochberg at 10%.
  - Words are learned from 2014 and refit every 1 January.
- **Test.** Clark-West of F0 + v3 + words against F0 + v3. SESOI: 2.5% of the F0 + v3 MSE
  (owner).

**Controls** (design window, before the tag).
- **Run 1 failed.** The decisive test was then the head-to-head. Stale news gave 16 false
  finds, all "words better": with an empty list the word model skipped the coefficient v3
  must estimate (ADR T2). The owner made Clark-West decisive.
- **Run 2 failed.** Empty lists made the two forecasts differ only by rounding. Fix: a
  score that is 0 in every training row is left out of the model.
- **Run 3:** both negative controls pass (shuffled 4, stale 2). The planted word was found
  in 70 of 100 runs, against a band of 72–88: the yearly screen sometimes drops it. The
  owner accepted this as a power loss.
- **Power curve:** at 80% power the MDE is at most 1.29% of the MSE in design, and about
  2.14% projected for the sealed window.

### Primary: words added to F0 + v3 (decides G3)

| run | events | gain [95% CI] | share of MSE | z (p) | MDE | SESOI | verdict |
|---|---|---|---|---|---|---|---|
| design 2017–2020 | 2,302 | +1.6e-08 [−6.8e-08, +1.0e-07] | +0.009% | +0.38 (0.71) | 1.2e-07 | 4.5e-06 | NO GAIN WORTH HAVING |
| **sealed** 2021–2022 | 837 | +2.1e-09 [−3.1e-08, +3.5e-08] | +0.001% | +0.12 (0.90) | 4.7e-08 | 5.2e-06 | **NO GAIN WORTH HAVING** |

**G3 not passed: Exit (ADR G3).**
- Both intervals lie far inside ±SESOI.
- The words are unstable: median recurrence 0.40 in design. In the sealed run it is 0,
  because the last refit selected no word.
- Each run's own MDE (2.8 SE) is tiny, because the list was empty in most years and the two
  forecasts barely differ. The relevant power statement is the power curve
  (PREREG_P3 §10).

### The words

| refits | words selected |
|---|---|
| 2016–2018 | none |
| 2019 and 2020 | the same five, all on the "big next move" side: *résultat*, *résultat net*, *net* (earnings headlines), *bloc pour*, *pour #* (block-trade notices) |
| 2021 and 2022 | none |

Eligible words grew from 96 to 373, so the screen had words to test; almost none were
selected.

### Every other family

| | design | sealed |
|---|---|---|
| head-to-head, MSE(words) − MSE(v3) | −5.3e-07 [−1.5e-06, +4.7e-07], z −1.05 | +4.0e-08 [−3.1e-07, +3.9e-07], z +0.22 |
| words vs F0 (Clark-West) | z +0.11 | z +0.12 |
| v3 vs F0 (Clark-West) | z +0.02 | z +0.44 |
| corporate-action words kept | identical to the primary (none were selected) | identical to the primary |
| issuer names kept | +0.015% of MSE, z +0.48 | −0.080% of MSE, z −1.88 (p 0.060) |
| L2 logistic on screened words | +0.021%, z +0.28 | +0.000%, z +0.15 |
| DMR (all eligible words) | +0.126%, z +0.90 | **+0.424% [+0.08%, +0.76%], z +2.43 (p 0.015)** |
| leave one year out | the gain comes from 2020 only (earlier lists were empty) | 2021 alone −1.7e-08; 2022 alone +2.3e-08 |
| contemporaneous check (Spearman, score vs same-session \|r\|) | +0.044 | not defined: the score is 0 for every sealed event |
| price-report placebo | 53 issuer price-report headlines: not estimable | — |

- **DMR.** It scores with every eligible word instead of the screened ones. In the sealed
  window its interval excludes 0: one of four robustness arms, unadjusted p 0.015.
- But its whole interval (0.08% to 0.76% of the MSE) lies inside the 2.5% SESOI. Under the
  primary rule it reads "no gain worth having".
- It is a hint of a very small content signal, not a channel.

### Deviations from the pre-registration

- The planted control missed the G0 band (70 against a floor of 72); the owner accepted it
  before the tag (PREREG_P3 §12).
- None other.

### Conclusion

**No word list worth having.** Letting price reactions pick the words gives no usable list
for Tunisian firm news at daily resolution.
- Until 2018 no word passed the card's screen.
- In 2019–2020 five words did (earnings results, block-trade notices), and then they
  vanished.
- Adding the list to the firm's own volatility and v3's negative share changed the
  forecast error by 0.009% in design and 0.001% sealed, against the 2.5% worth having.

**What survives** is P2's channel. Days with issuer news are followed by bigger moves. That
is news *presence*, not content that a word list or v3 can read.

**Next.** G3 failed, so ADR §3 says Exit: stop the content route, so P4–P6 do not run.
Write up the nulls with their MDEs, then W (the price-only early-warning write-up) or D1
(intraday timestamps, which needs approval).

## W. Price-only firm drawdown warning, calibrated (ADR-001 track W, 2026-10-06)

- **Choice.** The owner chose W after the G3 Exit. Decisions are in STATUS.md, "W decisions".
- **Model.** H3c's pre-registered price-only model (`h3.firm_panel`, `h3.FIRM_BASE`,
  `h3.walk_forward_panel`), unchanged. It predicts a firm drawdown beyond 12% within 20
  sessions.
  - Its PR-AUC reproduces exactly: 0.1789 over 92,380 predictions, 2018–2022 (§H3).
  - As an H3 replication it is exempt from the seals.
- **Code.** `preprocessing/w.py`; tests in `test_w.py` (`python3 -m pytest preprocessing`:
  148 passed).
- **Outputs.** `data/curated/w_results.json` and the figure
  `audit/figures/w_reliability.png`.
- **Screen (owner).** The headline numbers drop rows whose 20-session window holds a
  one-session drop beyond −10%, presumed unadjusted ex-dates (P2/P3's rule).
  - That is 2,485 of the 92,380 prediction rows. In the scored years those rows carry
    27.6% of the drawdown events (5,632 → 4,079).
  - H3c as published is reported alongside.
- **Calibration (owner).** Platt (a logistic on the logit of H3c's probability), with
  isotonic as a check.
  - Each 20-session block's calibrator is fitted only on earlier predictions whose outcome
    was known before that block.
  - The first 260 prediction sessions (2018) are warm-up.

### Headline: screened, 2019-01-24 → 2022-12-02, 71,171 firm-days, event rate 5.73%

| | H3c as published | Platt | isotonic |
|---|---|---|---|
| mean predicted probability | 0.448 | 0.070 | 0.067 |
| Brier score [95% CI, 20-date blocks] | 0.215 [0.201, 0.232] | **0.053** [0.043, 0.067] | 0.053 |
| log loss | 0.635 | 0.214 | 0.214 |
| PR-AUC | 0.119 [0.104, 0.140], 2.08× the event rate | 0.117 | 0.114 |

**Reliability (figure).**
- H3c's raw probabilities sit far right of the diagonal: the balanced class weights
  inflate them about eight-fold.
- Platt deciles run from 0.041 to 0.142 predicted, against 0.021 to 0.137 observed. They
  sit slightly high in the low deciles, because the calibrators learn from earlier years
  with more drawdowns.

| alarm rule | share of firm-days flagged | precision | recall | episodes warned | median lead, sessions (IQR) |
|---|---|---|---|---|---|
| H3c's (training 95th percentile) | 5.4% | 16.0% (2.80× base) | 15.2% | 122 of 611 | 15 (8–19) |
| Platt ≥ 10% | 8.3% | 14.3% | 20.7% | 165 of 611 | 16 (9–20) |
| Platt ≥ 15% | 2.1% | 20.4% | 7.4% | 58 of 611 | 16.5 (10–19.75) |
| Platt ≥ 20% | 0.8% | 27.4% | 4.0% | 23 of 611 | 14 (8.5–20) |

| year | event rate | PR-AUC | Brier, raw → Platt |
|---|---|---|---|
| 2019 | 6.4% | 0.136 | 0.207 → 0.060 |
| 2020 | 9.0% | 0.100 | 0.267 → 0.083 |
| 2021 | 3.5% | 0.182 | 0.186 → 0.033 |
| 2022 | 4.0% | 0.129 | 0.200 → 0.037 |

**As published** (no screen, same years, 73,099 firm-days, event rate 7.70%):
- PR-AUC 0.173 [0.147, 0.207], 2.25× the event rate;
- Brier 0.217 → 0.069 with Platt;
- H3c's alarm: precision 22.6%, recall 17.3%, 145 of 695 episodes warned, median lead 15.

### Reading

**What works.**
- Price history alone ranks firm-days by drawdown risk at about twice the base rate.
- An alarm is right 2.8 times as often as chance.
- After calibration, the output can be read as a probability: Brier falls from 0.215 to
  0.053.

**The limit.** The warning misses most drawdowns: H3c's alarm flags about 1 in 5 episodes
(122 of 611), about three weeks ahead.

**The screen.**
- More than a quarter of the "crashes" in H3c's data sit in windows with a one-session
  fall beyond 10%. That pattern looks like unadjusted ex-dates.
- Screening them out lowers the PR-AUC multiple only from 2.25× to 2.08×.

**Limits.**
- Closes are carried over non-trading sessions (ADR T7).
- Prices are unadjusted; the screen is the remedy.
- The model is H3c's, fixed in October 2026.
- Calibrated output covers 2019–2022 only.

### Summary of ADR-001 results

Regenerated by `w.py` from the result files (`summary_table` in `w_results.json`):

| phase | question | window | effect [95% CI] | MDE | SESOI | verdict |
|---|---|---|---|---|---|---|
| P0 | H1 rerun: v3 tone → next index return (Clark-West, 4 arms) | 2016-01-04..2026-09-16 | min Holm p 0.31 | — | none | INCONCLUSIVE |
| P1 | news flow → next index variance (Δ QLIKE vs noise) | 2018-01-08..2023-12-28 | -0.000691 [-0.00443, +0.00305] | 0.00534 | 0.0086 | NO EFFECT WORTH HAVING |
| P1 | news flow → next index variance (Δ QLIKE vs noise) | 2024-01-02..2026-09-15 | -0.000254 [-0.00395, +0.00345] | 0.00528 | 0.00904 | NO EFFECT WORTH HAVING |
| P2 | drift with news, next trade (c) | 2016-01-04..2020-12-31 | +0.0954 [+0.0455, +0.145] | 0.0712 | 0.2 | NO EFFECT WORTH HAVING |
| P2 | drift with news, 5 trades (c) | 2016-01-04..2020-12-31 | -0.003 [-0.124, +0.118] | 0.173 | 0.4 | NO EFFECT WORTH HAVING |
| P2 | news-day volatility (g) | 2016-01-04..2020-12-31 | +0.00158 [+0.00101, +0.00214] | 0.000807 | 0.0013 | CHANNEL |
| P2 | drift with news, next trade (c) | 2021-01-04..2022-12-30 | +0.0927 [+0.0171, +0.168] | 0.108 | 0.2 | NO EFFECT WORTH HAVING |
| P2 | drift with news, 5 trades (c) | 2021-01-04..2022-12-30 | -0.00361 [-0.143, +0.136] | 0.2 | 0.4 | NO EFFECT WORTH HAVING |
| P2 | news-day volatility (g) | 2021-01-04..2022-12-30 | +0.00222 [+0.00127, +0.00318] | 0.00136 | 0.00121 | CHANNEL |
| P3 | word list adds to v3 (Clark-West gain) | 2017-01-02..2020-12-30 | +1.64e-08 [-6.83e-08, +1.01e-07] | 1.21e-07 | 4.5e-06 | NO GAIN WORTH HAVING |
| P3 | word list adds to v3 (Clark-West gain) | 2021-01-04..2022-12-29 | +2.07e-09 [-3.1e-08, +3.52e-08] | 4.73e-08 | 5.17e-06 | NO GAIN WORTH HAVING |
| W | price-only 20-session drawdown warning: PR-AUC (event rate 0.0573) | 2019-01-24..2022-12-02 | 0.119 [+0.104, +0.14] | — | — | descriptive |

Windows: P1 design 2018 → 2023 and sealed 2024 →; P2 design 2016–2020 and sealed 2021–22;
P3 design 2017–2020 and sealed 2021–22. Every null is read against its MDE and its SESOI
(§P1–§P3).

### Conclusion

**News.** Across the ADR's waterfall, the answer to the project's question is narrow.
- French news adds one thing that prices do not: **on days with news about a firm, that
  firm's next move is bigger than its own recent swings predict** (P2, confirmed sealed,
  about 18% of an average move).
- What the headlines say adds nothing measurable beyond that, whether read by v3 or by a
  word list that price reactions choose (P3).
- Neither news flow nor tone helps forecast the index (P1, H1–H3).

**Prices.** On their own, prices give a modest, calibrated three-week drawdown warning at
the firm level (W).

**Next** (ADR §3): D1 (publication times, which needs approval) is the one lever left that
could sharpen the news result.

## P2t. P2's channel split by publication time (D1, ADR-001 §10, 2026-10-07)

- **D1 data.** The owner re-scraped ilboursa with publication times
  (`data/raw/ilboursa_d1/`, commit `4b465fc`).
  - The original raw file is kept, because the pipeline's row ids are positional
    (`io_raw.py:67`) and thousands of gold labels are keyed by them.
  - Audit, times only:
    - all 17,265 canonical ilboursa headlines are timed;
    - 67.6% were published on a weekday before 14:10;
    - there is no per-day cap (at most 26 articles a day);
    - 0.42% of article ids are back-dated;
    - 70.8% of the 2016–22 firm news is ilboursa.
- **Pre-registration.** `audit/PREREG_P2T.md`, at the annotated tag `prereg-p2t-v1`
  (`9ad24d4`). The design result was committed in `809a54a` before the sealed run. Code:
  `preprocessing/p2t.py`; tests: 150 passed.
- **Test.** P2's volatility model with the news flag split three ways:
  - *after-close*: published on the trade date at or after 14:10 (ADR §2);
  - *before-close*;
  - *untimed* (other outlets).
- **Decisive:** the two timed coefficients, Holm across them; SESOI 10% of the mean
  |AR_1| (P2's).

**Controls** (PREREG_P2T §7).
- Run 1: before-close stale news gave 10 false finds.
- Run 2: with the wider yardstick for both, after-close was over-powered (91 found).
- Owner: each test keeps the yardstick that passed all its own controls: P0's rule for
  before-close, the bootstrap SE alone for after-close.
- Run 3: all pass. Before-close 85 / 1 / 0, after-close 84 / 6 / 5 (planted found /
  shuffled / stale).

| run | flag | news days | effect (share of mean \|AR_1\|) [95% CI] | MDE | Holm p | verdict |
|---|---|---|---|---|---|---|
| design 2016–2020 | after-close | 576 | +0.00445 (+34.1%) [+0.00327, +0.00562] | 0.00167 | < 0.0001 | CHANNEL |
| design | before-close | 1,722 | +0.00056 (+4.3%) [−0.00023, +0.00136] | 0.00114 | 0.17 | INCONCLUSIVE |
| design | untimed (reported) | 971 | +0.00063 (+4.8%) [−0.00040, +0.00165] | 0.00147 | — | — |
| **sealed 2021–2022** | **after-close** | 151 | **+0.00574 (+47.4%)** [+0.00327, +0.00821] | 0.00353 | < 0.0001 | **CHANNEL** |
| **sealed** | before-close | 529 | +0.00113 (+9.4%) [−0.00060, +0.00287] | 0.00248 | 0.20 | INCONCLUSIVE |
| sealed | untimed (reported) | 235 | +0.00151 (+12.5%) [−0.00071, +0.00373] | 0.00317 | — | — |

**After-close minus before-close:** +0.00389 [+0.00264, +0.00513] in design and +0.00459
[+0.00193, +0.00725] sealed.

The same verdicts hold in every secondary:
- all headlines;
- corporate-action headlines removed;
- close at 14:00 or at 14:30.

Sealed after-close effects there range from +0.00505 to +0.00588.

**Reading: TIMING** (pre-registered; decided by the sealed run).
- P2's news-day volatility channel is the market's **first reaction to issuer news
  published after the close**, priced at the next trade.
- News published before the close shows no clear extra move at the next trade: a 4–9%
  point estimate, inconclusive.
- So there is no evidence of slow digestion. The sealed MDE (0.00248) is above the SESOI,
  though, so digestion of up to about a quarter of an average move cannot be excluded:
  the upper end is 0.00287 against a mean |AR_1| of 0.01211.

**Deviations from the pre-registration:** none.

**What it means.** After-close issuer headlines are a usable next-session volatility signal:
they are known before the next trade, and the effect is large (+34% to +47%). That signal is
the publication itself, not slowly absorbed content. This fits P3's null: what the headlines
say adds nothing.

---

## F. ADR-002 final replication: P2, P2t and W on firm prices from 2023 (2026-10-07)

Plan: ADR-002, option B (owner, 2026-10-07). Freeze the repo, collect firm prices for
2023–26 (D2), rerun P2, P2t and W once, unchanged, on that untouched window, then write up.

### F2.1 Power check from headline counts (no prices)

`python3 preprocessing/f.py --power` → `data/curated/f_power.json`.

**What was counted.** Issuer headlines with price reports excluded, using P2t's own flag
code (`p2t.timed_news`, `p2t.flags3`). They are mapped to BVMT calendar sessions, not firm
trades: there are no firm prices after 2022. The same proxy is used for every window. The
replication window is 2023-01-01 → 2026-09-15, the last canonical headline.

**Rule, written before the run.**
- GO if the larger projected g_post MDE is below the smaller lower 95% bound of g_post in
  the design and sealed runs.
- Projection: MDE share × √(anchor news sessions / new news sessions).

**Flagged (firm, session) pairs:**

| window | sessions | after close | before close | untimed | any news |
|---|---|---|---|---|---|
| design 2016–20 | 1,242 | 722 | 1,959 | 1,108 | 3,423 |
| sealed 2021–22 | 504 | 220 | 641 | 297 | 1,063 |
| F 2023 → 2026-09-15 | 915 | 442 | 873 | 792 | 1,892 |

**MDE as a share of the mean |AR_1|:**

| test | backtest: design → sealed, projected vs actual | projected for F (design / sealed anchor) | effect's lower 95% bound (design / sealed) |
|---|---|---|---|
| g_post (decisive) | 23.3% vs **29.1%** | 16.4% / **20.6%** | **25.1%** / 27.0% |
| g_pre | 15.3% vs 20.5% | 13.1% / 17.5% | −1.8% / −5.0% |
| P2 pooled (any news) | 11.1% vs 11.3% | 8.3% / 8.4% | 7.8% / 10.5% |

**Verdict: GO.** The projected g_post MDE is 20.6%, below the 25.1% bound.

**Reading:**
- **The margin is thinner than ADR-002 estimated.** ADR-002 projected 10–12.5%. That
  started from PREREG_P2T's *projected* sealed MDE (16.9%), not the sealed run's actual one
  (29.1%), and scaled by sessions rather than news.
- **The projection was optimistic for g_post in the backtest.** It predicted 23.3% and the
  sealed run gave 29.1%, a factor of 1.25. Applied to the sealed anchor, that factor gives
  about 26%, level with the bound.
  - At the effects actually seen (+34% design, +47% sealed), power stays high even then.
    With a 26% MDE the yardstick is 9.2%, so a +34% effect sits 3.7 yardsticks out.
- **g_pre stays underpowered.** Its projected MDE of 13–18% is above the 10% SESOI, so a
  null can only read INCONCLUSIVE (as ADR-002 expected).
- **P2's pooled test projects below the SESOI** (8.3–8.4%). This is the one test where a
  null could read NO EFFECT WORTH HAVING.
- **The news mix changes.** Untimed news rises from 28% of flagged pairs (sealed) to 42%
  (F), mostly lapresse from 2024. Untimed news has its own flag and never decides.
- W is price-only, so no news count bears on its power.

### F2.2 D2: firm prices from ilboursa, 2022-07-01 → 2026-09-15

- **Download.** `scrapers/scrape_tunindex.py --ticker <codes> --start 01/07/2022 --end 15/09/2026`
  wrote `data/raw/bvmt_d2/`. The codes are the 83 tickers that traded in 2022-H2. Owner
  approval: pilot 3, then all if the overlap matched.
- **Overlap with ALL_DATA on 2022-H2** (`python3 preprocessing/f.py --overlap` →
  `data/curated/f_d2_overlap.json`).
  - All 82 files have the same sessions as ALL_DATA.
  - 76 have identical closes and volumes.
  - Six (AB, DH, MPBS, SAH, SMART, STAR) are ALL_DATA × a constant: 0.758, 0.5, 0.5, 0.972,
    0.663, 0.231. That is ilboursa's back-adjustment for splits and free shares after 2022.
  - Dividend payers have a factor of exactly 1: cash dividends are not adjusted.
  - Owner: F puts those six tickers' ALL_DATA prices on D2's basis, which changes no return
    before 2023. `f.py --check` passed again afterwards.
- **Gaps.**
  - AMI returns 404; it has no issuer pattern, so it is unused.
  - 15 tickers had 85-day chunks returned as HTML: ranges with no trades. A re-download of
    14 of them was byte-identical.
- **Coverage.** 81 tickers, 52,562 rows from 2023. Only counts were looked at; no return
  statistic.

### F2.3 The replication path reproduces the sealed results

`OMP_NUM_THREADS=1 python3 preprocessing/f.py --check` → `data/curated/f_check.json`:
`{'p2_vol': True, 'p2t': True, 'w': True, 'pass': True}`.

The F runner reaches the tagged P2, P2t and W code by swapping the window constants and
serving `ALL_DATA.csv` reads from the joined prices. On the ADR-001 sealed window it
reproduces `p2_confirm.json`, `p2t_confirm.json` and `w_results.json` to 1e-9.

Pre-registration: `audit/PREREG_F.md`.

### F2.4 The replication: one run on 2023-01-01 → 2026-09-15 (`prereg-f-v1-a1`)

**Commands.**
- `OMP_NUM_THREADS=1 python3 preprocessing/f.py --confirm` → `data/curated/f_confirm.json`.
- W, by a guarded call of the tagged `f.w_run` (PREREG_F §9, a2) → `data/curated/f_w_confirm.json`.

**The W call** (a2), exactly as run on 2026-10-07. It runs inside `frozen_code_on`, the same
path as `--confirm`:

```bash
OMP_NUM_THREADS=1 python3 - <<'PY'
import json, sys
sys.path.insert(0, "preprocessing")
import f
from p3 import code_matches_tag
out = f.h3.CURATED / "f_w_confirm.json"
if not (f.bench.tag_exists(f.TAG) and code_matches_tag(f.TAG)) or out.exists():
    raise SystemExit("needs the tag, the tagged code, and no earlier W run")
with f.frozen_code_on(f.F_START, f.END):
    res = f.w_run(f.F_START, f.END)
print(res["rule"], "->", f.save("f_w_confirm", res))
PY
```

**Deviations** (PREREG_F §9). Neither changed a decisive test.
- **a1.** The first run under `prereg-f-v1` crashed on `log(0)` in the trading-gap secondary,
  before writing or printing anything. Zero gaps are now clipped at 1 session (owner).
- **a2.** The tagged runner did not call W. W was run once, separately, with its tagged code,
  after P2's and P2t's results had been seen. W's spec and rule have no free choice.

**What "frozen" covers.**
- The spec was frozen at `prereg-f-v1`, before any 2023+ return was looked at.
  - It was shaped on 2016–2022: P2t was written after P2's sealed 2021–22 result.
- The first `--confirm` under that tag read the 2023+ prices and finished P2 and P2t in
  memory, then crashed in a secondary without saving or printing anything. `a1` was tagged
  after that.
- The models are not trained on one period and tested on another. Each regression is
  estimated on 2023–26 itself: its coefficients, firm intercepts, bootstrap SE, random-flag
  centring and SESOI all come from that window.
  - Earlier prices enter only as lags (HAR terms, gaps, Dimson betas).
  - The 2022-H2 closes also set the six rescale factors (§F2.2).

**A small timing ambiguity.** 4 of D1's 26,697 headline-date keys carry two different
publication times. `p2t.timed_news` keeps the first one listed.

**Decisive family** (Holm across the three; each effect as a share of the run's mean
|AR_1|, 0.01251):

| test | effect | 95% interval | MDE | SESOI | Holm p | verdict |
|---|---|---|---|---|---|---|
| **P2t after close (g_post)** | **+43.0%** (+0.00539) | [+29.8%, +56.3%] | 19.0% | 10% | < 0.0001 | **CHANNEL** |
| P2 pooled news-day volatility | +15.5% (+0.00194) | [+9.3%, +21.7%] | 8.9% | 10% | < 0.0001 | CHANNEL |
| P2t before close (g_pre) | +6.4% (+0.00080) | [−4.8%, +17.6%] | 16.0% | 10% | 0.263 | INCONCLUSIVE |

**Reading: CONFIRMED.** After-close firm news is followed by a bigger next move, on data
nobody had analysed.

**Units.**
- P2t: 44,489 volatility units on 912 dates. Flagged days: 365 after close, 749 before
  close, 661 untimed.
- P2: 44,498 volatility units, from a pool of 47,304 firm trade days and 73 firms. P2t's
  count (44,489) differs because P2t drops phantom sessions and P2 keeps them, as each was
  tagged. Dropped from the pool (the reasons overlap, and rows whose HAR terms are not yet
  defined also leave through `p2.rows`):
  - previous trade more than 5 sessions back: 801;
  - next trade more than 5 sessions ahead: 861;
  - a move over 10% in the 1-trade window: 542;
  - a move over 10% in the 5-trade window: 1,337.

**Same tests, three windows:**

| | design 2016–20 | sealed 2021–22 | **F 2023–26** |
|---|---|---|---|
| g_post | +34.1% CHANNEL | +47.4% CHANNEL | **+43.0% CHANNEL** |
| g_pre | +4.3% INCONCLUSIVE | +9.4% INCONCLUSIVE | +6.4% INCONCLUSIVE |
| P2 pooled vol | about 12% CHANNEL | about 18% CHANNEL | +15.5% CHANNEL |

**Secondary** (never decisive):

| check | g_post | g_pre | P2 vol |
|---|---|---|---|
| all headlines (price reports in) | +43.0% [+29.8, +56.3] | +6.4% [−4.8, +17.6] | +15.5% [+9.3, +21.7] |
| corporate-action headlines removed | +42.4% [+28.5, +56.2] | +8.1% [−3.5, +19.7] | |
| close 14:00 / 14:30 | +43.3% / +45.4% | +5.6% / +6.6% | |
| + log trading gaps (a1) | +42.2% [+28.7, +55.6] | +8.0% [−3.2, +19.3] | +16.9% [+10.6, +23.1] |
| Dimson-beta target | | | +16.2% [+9.6, +22.8] |
| moves over 10% kept | | | +25.3% [+8.8, +41.9] |
| leave one firm out | | | +14.2% (without ARTES) to +17.4% (without TAIR) |

- g_untimed: +3.9% [−7.7%, +15.5%].
- g_post − g_pre: +0.00464 [+0.00300, +0.00627].
- P2's drift tests:
  - c1 +0.045 [−0.025, +0.114] against a SESOI of 0.20, and c5 +0.083 [−0.064, +0.229]
    against 0.40: both NO EFFECT WORTH HAVING, as in the sealed run;
  - the price-only arm has 6 news days, so it is INCONCLUSIVE.
- Dividend-adjusted returns: not run (owner).

**W on 2023+** (screened; calibrators fitted on earlier predictions only; scored 2023-01-02 →
2026-08-17):

| | ADR-001 W (2019–22) | **F (2023–26)** |
|---|---|---|
| PR-AUC [95%] | 0.119 [0.104, 0.140] | **0.104 [0.089, 0.122]** |
| event rate (lift) | 0.057 (2.08×) | 0.042 (**2.47×**) |
| Brier, raw → Platt | 0.215 → 0.053 | 0.203 → 0.040 |
| log loss, raw → Platt | 0.635 → 0.214 | 0.609 → 0.169 |
| alarms at H3c's threshold: precision / recall | 16.0% / 15.2% | 12.8% / 14.0% |
| episodes detected, median lead | 122 of 611, 15 sessions | 73 of 426, 15 sessions |

- **Rule: REPLICATES.** The lower bound, 0.089, is above the event rate, 0.042.
- Unscreened sample: PR-AUC 0.174 [0.149, 0.201] against an event rate of 0.068.
- By year, PR-AUC was 0.099, 0.100, 0.095 and 0.137 for 2023 to 2026.

**What it means.**
- **ADR-002's open weakness is closed.** The project's one positive result now holds on a
  window that no spec had touched:
  - after issuer news published after the 14:10 close, the stock's next trade moves more than
    its own recent volatility predicts, by about 43% of an average move;
  - news the market could already trade on the same day shows no such effect we can detect
    (MDE 16%, so a small effect is not excluded).
- **The content results stand as ADR-001 left them.** What the headlines say (v3 tone, P3's
  words) adds nothing; the effect is the publication itself.
- **Price history alone still warns of firm drawdowns** at about 2.5 times the base rate,
  about 15 sessions ahead, with usable calibrated probabilities.

### F3 After-close headlines by type (ADR-002 F3, descriptive only)

`python3 preprocessing/f.py --types` → `data/curated/f_types.json`.

**Method.**
- The headlines are issuer headlines with price reports excluded, one row per (headline,
  issuer), timed as in P2t against the BVMT calendar.
- Types come from keyword rules, applied in this order:
  1. *dividende* → dividends;
  2. *résultat, bénéfice, chiffre d'affaires, revenus, indicateurs d'activité, produit net
     bancaire, PNB, perte, déficit, états financiers, comptes* → earnings;
  3. everything else → other.

| window | after close: earnings / dividends / other (n) | before close (n) | untimed (n) |
|---|---|---|---|
| 2016–20 | 42% / 4% / 54% (734) | 47% / 4% / 49% (1,981) | 34% / 2% / 64% (1,167) |
| 2021–22 | 39% / 3% / 58% (222) | 53% / 2% / 46% (648) | 30% / 3% / 67% (320) |
| 2023–26 | 48% / 3% / 49% (444) | 40% / 2% / 58% (881) | 32% / 8% / 61% (874) |

Earnings news is not more common after the close than before it. The timing effect is
therefore not a by-product of after-close news being mostly results announcements.

The rules are coarse: "other" mixes governance, contracts and sector news. No test was run
on these types.

## TS. Close-only forecasts, anomalies and news titles (exploratory, 2026-12-23)

`tunindex_forecast_anomalies.ipynb` (run all cells) regenerates every number here.

**Status.** Exploratory, asked for by the owner outside ADR-001 and ADR-002. No
pre-registration. The index and firm data had been used by H1-H3, P1-P2t and F, so nothing
here confirms or replaces those results.

**Method.**
- The models see the Tunindex close only, as log returns. High and low serve once, to drop
  the 19 copied sessions (§8i.7).
- Orders are chosen by BIC on 2010-2018: ARMA(1,0), and GARCH(1,1) with Student-t errors.
- One-step walk-forward from 2014, refit every 60 sessions, scored from 2019. Rewriting day
  t onward leaves the forecast for day t unchanged.
- An index anomaly is a return with a two-sided probability under 1% in the forecast made
  the session before. A 5% label is used where 1% leaves too few days.

| Question | Result |
|---|---|
| ARMA(1,0) next return, 2019-2026 (1,917 sessions) | R² vs historical mean 0.093 [0.036, 0.139]; AUC 0.593; direction 57.9% vs 55.9% always up |
| same, 2024-2026 (665 sessions) | R² 0.096 [0.027, 0.152]; direction 60.3% vs 60.8% always up |
| GARCH(1,1) variance, QLIKE vs EWMA, 2019-2026 | −0.067 [−0.127, −0.016]; 95% range covers 94.9% |
| Index anomalies since 2014 | 21 of 3,160 sessions (0.66%); 5% label 150 (4.75%) |
| Title model (TF-IDF, yearly refits), six arms | AUC 0.47 to 0.54, none beyond the chance limit (about 0.55); planted word 0.74 |
| Central-bank titles before a 5%-label day | 1.44 times as common, Holm p = 0.045 over 36 tests; 1% label p = 0.096 |
| Firm titles after 14:10, unusual move at the next trade | rate ratio 4.7 [3.6, 6.0]; 1.1 [0.6, 1.7] ten trades later |
| same, corporate-action news, volatile stocks and long gaps removed | 4.5 [3.2, 6.0] |

**Reading.**
- The return result is the known autocorrelation (§8c), not a new signal.
- The firm result restates P2t's and F's after-close channel as a rate of unusual moves on
  overlapping data. About 95% of after-close news is still followed by an ordinary move.
- Firm news before the close also goes with unusual moves (2.9 [2.3, 3.6]). P2t and F found
  that arm inconclusive for the mean size of the move. Here the title may be reporting a move
  already under way.

**Choices made after seeing results.** The weekend stratum in the index theme tests, and the
firm filters. The central-bank pattern is a hypothesis for a pre-registered test on sessions
after 2026-09-16.

## TD. Company titles and the direction of the next move (2026-12-23)

`title_direction.ipynb` (run all cells) regenerates every number. Pre-registration:
`audit/PREREG_TITLES.md`, tag `prereg-titles-v1` (commit `cbc0689`), made before the
2023-2026 run. Asked for by the owner outside ADR-001 and ADR-002.

**Question.** P2, P2t, P3 and F measured the size of a stock's move after news. This asks
whether a results title that is clearly good or bad predicts its direction.

**Rule A (primary).** Results word + direction word in the title, published while the market
was shut (after 14:10, before 09:00, or a day off). Good = up, bad = down. No fitted parameter.

| | calls | moved | hit rate [95% CI] | balanced | right / flat / wrong | verdict |
|---|---|---|---|---|---|---|
| A, design 2014-2022 | 576 | 480 | 65.2% [60.8, 69.5] | 69.0% | 54 / 17 / 29% | |
| **A, final 2023-2026** | 140 | 112 | **70.5% [61.6, 79.5]** | 75.7% | 56 / 20 / 24% | **CONFIRMED** |
| B, text model, confident fifth, final | 226 | 182 | 71.4% [65.1, 78.1] | 73.6% | 58 / 19 / 23% | CONFIRMED |
| C, text model, confident tenth, final | 122 | 105 | 70.5% [61.9, 79.2] | 68.2% | 61 / 14 / 25% | CONFIRMED |
| control: A 10 trades later, final | 131 | 93 | 47.3% [36.6, 58.3] | | | chance |
| control: past prices only, final | 151 | 127 | 53.5% [45.1, 62.0] | | | chance |

**After the final test (not pre-registered).** Relative to the index 64.3% [56.5, 72.2].
Keeping moves beyond 10%: 71.1%. Dropping any one of 37 stocks: 68.6% to 71.8%. Resampling
stocks: [61.3, 78.2]. One trade later: 56.2% [47.4, 65.0]. A separate plain-Python
implementation of A gives the same 140 calls and 79 of 112.

**Reading.**
- Content matters for direction. This narrows "the content results stand" in §F: v3 tone and
  P3's words were tested on the size of firm moves and on the index, not on this.
- C led in design and does not beat A in the final run: part of its design lead was selection.
- Only 18 of the 112 moves followed bad news (15 right).

**Limits.** The final period was held out from building the rule but is not untouched (§F and
§TS measured move sizes in it). Moves are close to close; the opening price and costs were
not studied. All timed titles come from ilboursa. The text model uses more than two
text features, an exception to the project rule, logged in the pre-registration.

### TD.2 Working on the rule's limits (2026-12-23)

`title_direction_part2.ipynb`; `audit/PREREG_TITLES2.md`, tag `prereg-titles-v2` (commit
`961a2fc`). Chosen on 2014-2022, scored once on 2023-01-01 to 2026-09-15. Rule A had already
been scored on that period (§TD), so this is a second look, not an untouched test.

| rule | calls (a year) | moved | hit rate [95% CI] | best constant | frozen verdict |
|---|---|---|---|---|---|
| R1: A, figure above 30% | 22 (6) | 16 | 87.5% [68.8, 100] | 62.5% | HOLDS, 16 moves |
| R2: A or text model's confident fifth | 263 (71) | 212 | 70.8% [64.3, 77.0] | 56.1% | HOLDS |
| R3: A, stocks that usually move | 100 (27) | 86 | 70.9% [61.5, 80.5] | 58.1% | HOLDS (flat 20% to 14%) |
| R4: index, titles + prices | 166 | 166 | 74.1% [67.5, 80.7] | 71.1% | HOLDS by the letter |
| index, past prices only | 208 | 208 | 70.7% [64.4, 76.4] | 64.9% | |

**After the run (not pre-registered).**
- R2's calls that A did not make: 71.0% [62.7, 79.2] of 100 moves, best constant 52.0%.
- Ten trades later: R1 54.5% (11 moves), R2 48.6%, R3 45.8%.
- R4's hit rate minus "always up" on the same days: +14.3 points [4.8, 23.8] in 2018-2022, +3.0
  [−3.0, 9.0] in 2023-2026. With titles from the wrong days, 1 of 40 shifts does as well in
  2023-2026 (mean 70.2%). **R4 is a lead, not a finding:** the frozen rule compared point
  estimates and should have asked for an interval on the difference. §H1-§P1 stand.

**Opening price (2014-2020, descriptive).** Rule A's average gain of 0.69 points splits into
0.27 up to the open (60.4% right) and 0.43 from the open to the close (62.3% right). `open`
equals the close on 54% of stock-days in 2021 and on all of them in 2022, so later years cannot
be used.

**Fresh test: not run.** ilboursa answers automated requests with a block page and the exchange's
site did not respond. `preprocessing/extend_titles.py` reads price files saved by hand. One
change to the notebook after the tag: it skips the fresh section while those files are missing.

### TD.3 Fresh test: titles 2026-09-16 to 2026-12-22

Run after TD.2's "not run" note, under the frozen rules of `PREREG_TITLES2.md`
(`prereg-titles-v2`). `preprocessing/extend_titles.py`, then `title_direction_part2.ipynb`.

| rule | calls | moved | right | hit rate [95% CI] | verdict |
|---|---|---|---|---|---|
| **A** | 12 | 9 | 7 | 77.8% [50, 100] | **SUPPORTED** (rule: at least 60%) |
| R1 | 1 | 1 | 1 | | too few |
| R2 | 13 | 10 | 7 | 70.0% [37.5, 91.7] | incomplete, see below |
| R3 | 12 | 9 | 7 | 77.8% [50, 100] | |
| R4 index | 15 | 15 | 11 | 73.3% [46.7, 93.3] | past prices only 72.2%: no difference |

**What it cannot show.** All nine moved calls of A said "up" (Q3 results, all good news), so
the best constant guess also scores 77.8% and no bad-news call was tested. Post hoc: the same
12 stocks rose on 38% of their moving days from 16 September to 31 October (292 stock-days);
7 or more of 9 at that rate has probability 0.02.

**Deviations.**
- Price files were saved by hand from ilboursa's download page. Titles from 2026-10-06 were read
  from its news list in a browser, one requested day per page, so a very busy day may be
  incomplete, as with the scraper.
- Astree's first file shared only 2 days with the old data and was left out (11 calls, 6 of 8).
  A second file was added after that run.
- Prices were collected for the stocks A needs and ten others, not for every company named, so
  R2's text-model calls are incomplete.
- The notebook's fresh window now ends on 2026-12-22 as pre-registered (the code had no end).
