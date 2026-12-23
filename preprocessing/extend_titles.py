"""Extend the title and price exports past 2026-09-15 (audit/PREREG_TITLES2.md).

    python3 preprocessing/extend_titles.py    -> data/curated/export_2026q4/

Inputs:
  data/raw/ilboursa_d1/ilboursa_headlines.csv  titles up to 2026-10-07 (scrape_ilboursa.py)
  data/raw/ilboursa_fresh/ilboursa.csv         later titles (headline;date;published_at), read
                                               from ilboursa's news list in a browser
  data/raw/bvmt_fresh/*.csv                    price files as ilboursa's download page gives them,
                                               2026-08-01 on, any names; PX1 (Tunindex) is required
    python3 preprocessing/extend_titles.py --needed   lists the tickers with fresh titles

The old export is kept as it is up to 2026-09-15 and only later rows are added. New prices are
put on the old basis with the ratio of the closes on the days both files share. Fresh titles
have no tone score. `rebuilt_2026.csv` holds January to September 2026 titles built this way,
to check the pipeline against the old export.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import h3
from config import PRICE_REPORT_PATTERN

sys.path.insert(0, str(h3.ROOT / "scrapers"))
from scrape_tunindex import _clean  # noqa: E402

DATA, OUT, CUT = h3.ROOT / "data", h3.CURATED / "export_2026q4", pd.Timestamp("2026-09-15")


def titles() -> pd.DataFrame:
    paths = [DATA / "raw" / "ilboursa_d1" / "ilboursa_headlines.csv", DATA / "raw" / "ilboursa_fresh" / "ilboursa.csv"]
    n = pd.concat([pd.read_csv(p, sep=";", encoding="utf-8-sig", dtype=str) for p in paths if p.exists()], ignore_index=True)
    n["headline"] = n.headline.str.replace("’", "'").str.split().str.join(" ")
    n = n[n.date >= "2026-01-01"].drop_duplicates(["headline", "date"])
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


def prices() -> dict[str, pd.DataFrame]:
    """Every downloaded file, grouped by the stock code inside it. File names do not matter."""
    a = pd.concat([pd.read_csv(f, sep=";") for f in sorted((DATA / "raw" / "bvmt_fresh").glob("*.csv"))])
    return {t: _clean([g.drop(columns="symbole")]) for t, g in a.groupby("symbole")}


def main() -> None:
    if "--needed" in sys.argv:
        t = titles()
        t = t[(t.date > str(CUT.date())) & t.companies.notna() & ~t.price_report]
        print("PX1", *sorted(set(";".join(t.companies).split(";"))))
        return
    OUT.mkdir(exist_ok=True)
    old = pd.read_csv(h3.CURATED / "export" / "headlines.csv", low_memory=False)
    new = titles()
    new[new.date <= str(CUT.date())].to_csv(OUT / "rebuilt_2026.csv", index=False)
    fresh = new[new.date > str(CUT.date())]
    pd.concat([old, fresh], ignore_index=True).to_csv(OUT / "headlines.csv", index=False)

    px = pd.read_csv(h3.CURATED / "export" / "stock_prices.csv", parse_dates=["Date"])
    parts = [px]
    fresh_prices = prices()
    for ticker, n in fresh_prices.items():
        if ticker == "PX1":
            continue
        n = n.set_index("date")
        o = px[px.Ticker == ticker].drop_duplicates("Date").set_index("Date").Close
        c = rebase(o, n.close, ticker)
        parts.append(pd.DataFrame({"Ticker": ticker, "Date": c.index, "Close": c.to_numpy(), "Volume": n.volume.reindex(c.index).to_numpy()}))
    pd.concat(parts, ignore_index=True).to_csv(OUT / "stock_prices.csv", index=False)

    ix = pd.read_csv(h3.RAW / "tunindex_2010_today.csv")
    n = fresh_prices["PX1"].copy()
    n["date"] = n.date.dt.strftime("%Y-%m-%d")
    both = ix.merge(n, on="date")
    assert len(both) > 20 and np.allclose(both.close_x, both.close_y), "the index history changed"
    pd.concat([ix, n[n.date > ix.date.max()]], ignore_index=True).to_csv(OUT / "tunindex.csv", index=False)
    print(f"{len(fresh)} fresh titles, {fresh.companies.notna().sum()} naming a company; "
          f"{sum(len(p) for p in parts[1:])} fresh stock-days; index to {n.date.max()}")


if __name__ == "__main__":
    main()
