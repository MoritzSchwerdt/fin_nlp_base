"""Synthetic inputs in the formats of the real ones (MRN news, GLiNER proposals in two runs, entity lists and their
long table, FF5 + momentum neighbourhoods, wide abnormal / excess returns), with sentiment planted in the returns.
For the tests and for checking the whole pipeline on a laptop; never used for results.

    python tests/synthetic.py OUT_DIR [N_ARTICLES]   # writes the files and a config.yaml pointing at them
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

FIRMS = [  # factset_identifier, name, legal form, RIC, CEO, CFO, city, subsidiary
    ("AAPL-US", "Apple", "Inc", "AAPL.O", "Tim Cook", "Kevan Parekh", "Cupertino", "Beats Electronics"),
    ("MSFT-US", "Microsoft", "Corp", "MSFT.O", "Satya Nadella", "Amy Hood", "Redmond", "LinkedIn"),
    ("GOOGL-US", "Alphabet", "Inc", "GOOGL.O", "Sundar Pichai", "Anat Ashkenazi", "Mountain View", "YouTube"),
    ("AMZN-US", "Amazon", "Inc", "AMZN.O", "Andy Jassy", "Brian Olsavsky", "Seattle", "Whole Foods"),
    ("XOM-US", "Exxon Mobil", "Corp", "XOM.N", "Darren Woods", "Kathy Mikells", "Irving", "Imperial Oil"),
    ("CVX-US", "Chevron", "Corp", "CVX.N", "Mike Wirth", "Eimear Bonner", "San Ramon", "Hess Midstream"),
    ("JPM-US", "JPMorgan Chase", "& Co", "JPM.N", "Jamie Dimon", "Jeremy Barnum", "Manhattan", "Chase Bank"),
    ("GS-US", "Goldman Sachs", "Group Inc", "GS.N", "David Solomon", "Denis Coleman", "Lower Manhattan", "Marcus"),
    ("PFE-US", "Pfizer", "Inc", "PFE.N", "Albert Bourla", "David Denton", "Hudson Yards", "Seagen"),
    ("MRK-US", "Merck", "& Co", "MRK.N", "Robert Davis", "Caroline Litchfield", "Rahway", "Organon"),
    ("F-US", "Ford Motor", "Co", "F.N", "Jim Farley", "Sherry House", "Dearborn", "Ford Credit"),
    ("GM-US", "General Motors", "Co", "GM.N", "Mary Barra", "Paul Jacobson", "Detroit", "Cruise"),
    ("BA-US", "Boeing", "Co", "BA.N", "Kelly Ortberg", "Jay Malave", "Arlington", "Spirit AeroSystems"),
    ("WMT-US", "Walmart", "Inc", "WMT.N", "Doug McMillon", "John David Rainey", "Bentonville", "Sam's Club"),
    ("KO-US", "Coca-Cola", "Co", "KO.N", "James Quincey", "John Murphy", "Atlanta", "Costa Coffee"),
    ("INTC-US", "Intel", "Corp", "INTC.O", "Lip-Bu Tan", "David Zinsner", "Santa Clara", "Mobileye"),
]
SECTORS = {"AAPL-US": "Tech", "MSFT-US": "Tech", "GOOGL-US": "Tech", "AMZN-US": "Retail", "XOM-US": "Energy", "CVX-US": "Energy",
           "JPM-US": "Banks", "GS-US": "Banks", "PFE-US": "Pharma", "MRK-US": "Pharma", "F-US": "Autos", "GM-US": "Autos",
           "BA-US": "Industrials", "WMT-US": "Retail", "KO-US": "Staples", "INTC-US": "Tech"}
COUNTRIES = ["China", "Germany", "Brazil", "India", "Japan"]
TONE = {1: ("rose", "beat", "raised", "strong demand"), -1: ("fell", "missed", "cut", "weak demand"), 0: ("was flat", "matched", "kept", "steady demand")}


def article(rng, firms, tone, when):
    """(title, body, spans over title + '\\n\\n' + body) for firms (the first is the main firm)."""
    f = firms[0]
    up, beat, guide, demand = TONE[tone]
    pct, rev, country = round(float(rng.uniform(1, 30)), 1), round(float(rng.uniform(1, 90)), 1), COUNTRIES[rng.integers(len(COUNTRIES))]
    parts, spans = [], []

    def put(text, label=None):
        start = sum(map(len, parts))
        parts.append(text)
        if label:
            spans.append(dict(start=start, end=start + len(text), label=label, text=text, score=0.9))
    put(f"{f[1]} {f[2]}", "ORG"), put(" "), put(f"<{f[3]}>", "RIC"), put(f" {beat} estimates as quarterly "), put("profit", "FIN_TERM")
    put(f" {up}")
    title_len = sum(map(len, parts))
    put("\n\n"), put(f[6].upper(), "LOC"), put(", "), put(when.strftime("%B %d"), "DATE"), put(" (Reuters) - ")
    put(f"{f[1]} {f[2]}", "ORG"), put(" said on "), put(when.strftime("%A"), "DATE"), put(" its quarterly "), put("revenue", "FIN_TERM")
    put(f" {up} "), put(f"{pct}%", "FIN_VALUE"), put(" to "), put(f"${rev} billion", "FIN_VALUE"), put(f" on {demand} in ")
    put(country, "LOC"), put(". Chief Executive "), put(f[4], "PERS"), put(f" said the company {guide} its outlook. ")
    put(f[4].split()[-1], "PERS"), put(" added that "), put(f[7], "ORG"), put(f" {up} as well, and Chief Financial Officer ")
    put(f[5], "PERS"), put(" confirmed the figures. Shares of "), put(f[1], "ORG")
    put(f" {'gained' if tone > 0 else 'slipped' if tone < 0 else 'were unchanged'} in extended trading.")
    for g in firms[1:]:
        put(" Rival "), put(g[1], "ORG"), put(" "), put(f"<{g[3]}>", "RIC"), put(" reports next week.")
    put(" (Reporting by "), put("Jane Doe", "PERS"), put("; Editing by "), put("John Roe", "PERS"), put(")")
    text = "".join(parts)
    return text[:title_len], text[title_len + 2:], text, spans


def make(out, n=400, n_event=150, seed=0, years=(2018, 2022)):
    """Writes the inputs into `out` and returns the paths (also config.yaml there, pointing at them)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(f"{years[0]}-01-01", f"{years[1] + 1}-03-31")
    ids = [f[0] for f in FIRMS]
    rows, props = [], []
    for a in range(n):
        k = 2 if rng.random() < 0.15 else 1
        fs = [FIRMS[i] for i in rng.choice(len(FIRMS), k, replace=False)]
        ts = pd.Timestamp(f"{years[0]}-01-01", tz="UTC") + pd.Timedelta(seconds=int(rng.integers(0, (years[1] - years[0] + 1) * 365 * 86400)))
        tone = int(rng.choice([-1, 0, 1]))
        title, body, text, spans = article(rng, fs, tone, ts.tz_convert("America/New_York"))
        aid = f"nL{a:06d}"
        for f in fs:
            rows.append(dict(date=ts.tz_convert("America/New_York").normalize().tz_localize(None), permid=str(4295000000 + ids.index(f[0])),
                             article_id=aid, factset_identifier=f[0], factset_identifier_count=k, timestamp=ts, title=title,
                             body=body, text=text, tone=tone))
        if rng.random() < 0.95:
            shift = int(rng.random() < 0.1)   # some proposals with offsets of another text version
            sp = [dict(s, start=s["start"] + shift, end=s["end"] + shift) for s in spans if rng.random() < 0.92]
            props.append(dict(article_id=aid, title=title, body=body, text=text, spans=json.dumps(sp),
                              title_spans="[]", body_spans="[]", proposal_status="ok" if rng.random() < 0.97 else "failed",
                              proposal_model="gliner-x", threshold=0.4, words_per_chunk=200, overlap_words=40, run_id="r2"))
    news = pd.DataFrame(rows)
    P = pd.DataFrame(props)
    prior = P.sample(frac=0.5, random_state=seed).assign(spans="[]", run_id="r1")   # an older run, superseded
    # entity lists and the long table
    lists, long = [], []
    for f in FIRMS:
        e = dict(org=[f[1], f"{f[1]} {f[2]}", f[7], "Reuters"], ric=[f[3]], loc=[f[6], "U.S."], pers=[f[4], f[5]])
        lists.append(dict(permid=str(4295000000 + ids.index(f[0])), factset_identifier=f[0], **e))
        for col, lab in (("org", "ORG"), ("ric", "RIC"), ("loc", "LOC"), ("pers", "PERS")):
            for i, x in enumerate(e[col]):
                long.append(dict(permid=lists[-1]["permid"], factset_identifier=f[0], label=lab, entity=x, mentions=100 - 10 * i))
    # neighbourhoods: monthly, rank 1-10 among the other firms (same sector first)
    nb = []
    for d in pd.date_range(f"{years[0] - 1}-12-31", f"{years[1]}-12-31", freq="ME"):
        for f in ids:
            others = sorted((g for g in ids if g != f), key=lambda g: (SECTORS[g] != SECTORS[f], rng.random()))[:10]
            nb += [dict(Date=d, Ticker=f, Neighbor=g, rank=r + 1) for r, g in enumerate(others)]
    # returns: noise, plus the article's tone on day 0 and a little on day +1
    ab = pd.DataFrame(rng.normal(0, 0.015, (len(days), len(ids))), index=days, columns=ids)
    cal = days.values.astype("datetime64[ns]")
    for r in news.itertuples():
        t = r.timestamp.tz_convert("America/New_York").tz_localize(None)
        i = np.searchsorted(cal, t.normalize().to_datetime64())
        i += int(i < len(cal) and cal[i] == t.normalize().to_datetime64() and t.hour >= 16)
        if i + 1 < len(cal):
            ab.iloc[i, ids.index(r.factset_identifier)] += 0.02 * r.tone
            ab.iloc[i + 1, ids.index(r.factset_identifier)] += 0.004 * r.tone
    ab.iloc[5:9, 3] = np.nan
    mkt = pd.Series(rng.normal(0.0003, 0.01, len(days)), index=days)
    ex = ab.add(mkt, axis=0)
    paths = dict(news=out / "mrn.parquet", event=out / "event_study.parquet", proposals=out / "gliner_proposals.parquet",
                 prior=out / "gliner_proposals_prior.parquet", lists=out / "permid_entity_lists.parquet",
                 long=out / "permid_entities.parquet", neighbors=out / "neighbors.parquet", abnormal=out / "abnormal_returns.parquet",
                 excess=out / "excess_returns.parquet", sectors=out / "sectors.parquet")
    news.drop(columns="tone").to_parquet(paths["news"], index=False)
    ev_ids = news.article_id.drop_duplicates().sample(min(n_event, n), random_state=seed)
    news[news.article_id.isin(ev_ids)].drop(columns="tone").to_parquet(paths["event"], index=False)
    P.to_parquet(paths["proposals"], index=False)
    prior.to_parquet(paths["prior"], index=False)
    pd.DataFrame(lists).to_parquet(paths["lists"], index=False)
    pd.DataFrame(long).to_parquet(paths["long"], index=False)
    pd.DataFrame(nb).to_parquet(paths["neighbors"], index=False)
    ab.rename_axis("date").to_parquet(paths["abnormal"])
    ex.rename_axis("date").to_parquet(paths["excess"])
    pd.DataFrame({"factset_identifier": list(SECTORS), "sector": list(SECTORS.values())}).to_parquet(paths["sectors"], index=False)
    return paths


def config(paths, out, base):
    """The repository's config with the data paths pointing at `paths` and the samples' outputs in `out`."""
    cfg = yaml.safe_load(open(base))
    d = cfg["data"]
    d["news"]["path"] = str(paths["news"])
    d["proposals"]["paths"] = [str(paths["prior"]), str(paths["proposals"])]
    d["entities"].update(path=str(paths["lists"]), mentions=str(paths["long"]))
    d["neighbors"]["path"], d["sectors"]["path"] = str(paths["neighbors"]), str(paths["sectors"])
    d["returns"].update(abnormal=str(paths["abnormal"]), excess=str(paths["excess"]))
    d["factors"]["path"] = str(Path(base).parent / "data" / "external")
    cfg["samples"]["event_study"].update(news=str(paths["event"]), out=str(Path(out) / "event_study"))
    cfg["samples"]["full"].update(news=str(paths["news"]), out=str(Path(out) / "full"))
    cfg["paths"] = {"cache": str(Path(out) / "cache"), "results": str(Path(out) / "results")}
    return cfg


if __name__ == "__main__":
    out = Path(sys.argv[1])
    p = make(out / "input", n=int(sys.argv[2]) if len(sys.argv) > 2 else 400, n_event=int(sys.argv[3]) if len(sys.argv) > 3 else 150)
    cfg = config(p, out, Path(__file__).resolve().parents[1] / "config.yaml")
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, width=120))
    print(f"FINCF_CONFIG={out / 'config.yaml'}")
