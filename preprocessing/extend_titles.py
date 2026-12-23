"""Extend the title and price exports past 2026-09-15 (audit/PREREG_TITLES2.md).

    python3 preprocessing/extend_titles.py    -> data/curated/export_2026q4/

Inputs, from the repository's scrapers:
  data/raw/ilboursa_fresh/ilboursa.csv   scrape_ilboursa.py, 2026-01-01 on
  data/raw/bvmt_fresh/<ticker>.csv       scrape_tunindex.py --ticker, 2026-08-01 on (PX1 = Tunindex)

The old export is kept as it is up to 2026-09-15 and only later rows are added. New prices are
put on the old basis with the ratio of the closes on the days both files share. Fresh titles
have no tone score. `rebuilt_2026.csv` holds January to September 2026 titles built this way,
to check the pipeline against the old export.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import h3
from config import PRICE_REPORT_PATTERN

DATA, OUT, CUT = h3.ROOT / "data", h3.CURATED / "export_2026q4", pd.Timestamp("2026-09-15")


def titles() -> pd.DataFrame:
    n = pd.read_csv(DATA / "raw" / "ilboursa_fresh" / "ilboursa.csv", sep=";", encoding="utf-8-sig", dtype=str)
    n["headline"] = n.headline.str.replace("’", "'").str.split().str.join(" ")
    n = n.drop_duplicates(["headline", "date"])
    low = n.headline.str.lower()
    names = pd.Series("", index=n.index)
    for ticker, pat in h3.issuer_patterns().items():
        hit = low.str.contains(pat)
        names[hit] = names[hit] + ";" + ticker
    n["companies"] = names.str.lstrip(";").replace("", np.nan)
    n["price_report"] = low.str.contains(PRICE_REPORT_PATTERN, regex=True)
    return n.assign(source="ilboursa", lang="fr")[["date", "published_at", "source", "lang", "headline", "price_report", "companies"]]


def rebase(old: pd.Series, new: pd.Series, name: str) -> pd.Series:
    """Rows of `new` after CUT, scaled to `old`; both are closes indexed by date."""
    both = pd.concat([old, new], axis=1, join="inner").dropna()
    both = both[both.index <= CUT]
    if len(both) < 3:
        print(f"  {name}: only {len(both)} shared days, left out")
        return new.iloc[:0]
    ratio = both.iloc[:, 0] / both.iloc[:, 1]
    if ratio.max() / ratio.min() > 1.002:
        print(f"  {name}: ratio moves from {ratio.min():.4f} to {ratio.max():.4f}, left out")
        return new.iloc[:0]
    if abs(ratio.median() - 1) > 1e-6:
        print(f"  {name}: rescaled by {ratio.median():.4f}")
    return new[new.index > CUT] * ratio.median()


def main() -> None:
    OUT.mkdir(exist_ok=True)
    old = pd.read_csv(h3.CURATED / "export" / "headlines.csv", low_memory=False)
    new = titles()
    new[new.date <= str(CUT.date())].to_csv(OUT / "rebuilt_2026.csv", index=False)
    fresh = new[new.date > str(CUT.date())]
    pd.concat([old, fresh], ignore_index=True).to_csv(OUT / "headlines.csv", index=False)

    px = pd.read_csv(h3.CURATED / "export" / "stock_prices.csv", parse_dates=["Date"])
    parts = [px]
    for path in sorted((DATA / "raw" / "bvmt_fresh").glob("*.csv")):
        if path.stem == "PX1":
            continue
        n = pd.read_csv(path, parse_dates=["date"]).set_index("date")
        o = px[px.Ticker == path.stem].drop_duplicates("Date").set_index("Date").Close
        c = rebase(o, n.close, path.stem)
        parts.append(pd.DataFrame({"Ticker": path.stem, "Date": c.index, "Close": c.to_numpy(), "Volume": n.volume.reindex(c.index).to_numpy()}))
    pd.concat(parts, ignore_index=True).to_csv(OUT / "stock_prices.csv", index=False)

    ix = pd.read_csv(h3.RAW / "tunindex_2010_today.csv")
    n = pd.read_csv(DATA / "raw" / "bvmt_fresh" / "PX1.csv")
    both = ix.merge(n, on="date")
    assert len(both) > 20 and np.allclose(both.close_x, both.close_y), "the index history changed"
    pd.concat([ix, n[n.date > ix.date.max()]], ignore_index=True).to_csv(OUT / "tunindex.csv", index=False)
    print(f"{len(fresh)} fresh titles, {fresh.companies.notna().sum()} naming a company; "
          f"{sum(len(p) for p in parts[1:])} fresh stock-days; index to {n.date.max()}")


if __name__ == "__main__":
    main()
