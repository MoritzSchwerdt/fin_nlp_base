"""Synthetic inputs in the formats of the real ones (MRN news, GLiNER proposals in two runs, entity lists and their
long table, FF5 + momentum neighbourhoods, wide abnormal / excess returns, precomputed counterfactuals and their
sentiment scores), with sentiment planted in the returns.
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


FAMILIES = {"chrono_is": "2023-12-31", "chrono_oos": "2017-12-31", "dated_is": "2023-12-31", "dated_oos": "2017-12-31",
            "pit_is": "2023-12-31", "pit_oos": "2017-12-31", "finbert": None, "modernfinbert": None}   # cutoffs (model.json too)


def _forms(f):
    """(surface, label) of a firm's mentions in the synthetic articles; the same positions for every firm."""
    return [(f"{f[1]} {f[2]}", "ORG"), (f"<{f[3]}>", "RIC"), (f[4], "PERS"), (f[5], "PERS"), (f[1], "ORG"), (f[4].split()[-1], "PERS")]


def _swap(text, pairs):
    """`text` with each old surface of `pairs` [(old, new, label)] replaced (longest first) and the edits, offsets in
    the old and the new text."""
    import re
    new = {o: (n, lab) for o, n, lab in pairs}
    rx = re.compile(r"(?<!\w)(?:" + "|".join(re.escape(o) for o in sorted(new, key=len, reverse=True)) + r")(?!\w)")
    out, ed, last, shift = [], [], 0, 0
    for m in rx.finditer(text):
        n, lab = new[m.group(0)]
        out.append(text[last:m.start()] + n)
        ed.append(dict(label=lab, origin="entity_list", old=m.group(0), new=n, old_start=m.start(), old_end=m.end(),
                       new_start=m.start() + shift, new_end=m.start() + shift + len(n)))
        shift, last = shift + len(n) - len(m.group(0)), m.end()
    return "".join(out) + text[last:], ed


def precomputed(out, news, nb, k=3, seed=0):
    """Counterfactuals (out/counterfactual/<variant>/) and their scores by FAMILIES (out/counterfactual_sentiment/
    <family>/) for the article x firm rows of `news`, in the formats of the user's files. close: the first k neighbours
    not tagged in the article (cf_rank = their neighbourhood rank, so with gaps); far: k random non-neighbours. The
    scores read the planted tone; the *_is families read it more precisely from the original (the name): lookahead."""
    import hashlib
    rng, out = np.random.default_rng(seed), Path(out)
    by = {f[0]: f for f in FIRMS}
    masks = [("Company_1", "ORG"), ("<ticker_1>", "RIC"), ("name_1", "PERS"), ("name_2", "PERS"), ("Company_1", "ORG"), ("name_1", "PERS")]
    generic = ("GENERIC", "Generic", "Corp", "GNRC.N", "John Smith", "Jane Miller")
    nb = nb.assign(Date=pd.to_datetime(nb.Date)).sort_values(["Ticker", "Date", "rank"])
    tagged = news.groupby("article_id").factset_identifier.agg(set)
    rows, i = [], 0
    for r in news.itertuples(index=False):
        f, day = by[r.factset_identifier], pd.Timestamp(r.timestamp).tz_convert("America/New_York").tz_localize(None)
        own = nb[(nb.Ticker == f[0]) & (nb.Date <= day)]
        own = own[own.Date == own.Date.max()]
        close = [(g, int(rk)) for g, rk in zip(own.Neighbor, own["rank"]) if g not in tagged[r.article_id]][:k]
        others = [g for g in by if g not in set(own.Neighbor) | tagged[r.article_id]]
        far = [(g, j + 1) for j, g in enumerate(rng.permutation(others)[:k])]
        draws = [("original", None, 0, []), ("masked", None, 0, [(o, n, lab) for (o, lab), (n, _) in zip(_forms(f), masks)]),
                 ("generic", "GENERIC", 0, [(o, n, lab) for (o, lab), (n, _) in zip(_forms(f), _forms(generic))])]
        draws += [(v, g, rk, [(o, n, lab) for (o, lab), (n, _) in zip(_forms(f), _forms(by[g]))]) for v, d in (("close", close), ("far", far)) for g, rk in d]
        for v, g, rk, pairs in draws:
            res = {fld: _swap(getattr(r, fld), pairs) if pairs else (getattr(r, fld), []) for fld in ("title", "body", "text")}
            rows.append(dict(cf_row_id=i, article_id=r.article_id, factset_identifier=f[0], variant=v, cf_rank=rk,
                             replacement_factset_identifier=g, n_replacements=len(res["text"][1]), title=res["title"][0],
                             body=res["body"][0], text=res["text"][0], edits={fld: e for fld, (_, e) in res.items()}, tone=r.tone))
            i += 1
    CF = pd.DataFrame(rows)
    for v, g in CF.groupby("variant"):
        (out / "counterfactual" / v).mkdir(parents=True, exist_ok=True)
        g.drop(columns="tone").to_parquet(out / "counterfactual" / v / "part-00000.parquet", index=False)
    for fam, cut in FAMILIES.items():
        d = out / "counterfactual_sentiment" / fam
        d.mkdir(parents=True, exist_ok=True)
        (d / "model.json").write_text(json.dumps({"family": fam, "model": f"synthetic/{fam}", "revision": f"rev-{fam}",
                                                  **({"training": {"cutoff": cut}} if cut else {})}))
        for v, g in CF.groupby("variant"):
            sc = []
            for r in g.itertuples(index=False):
                for fld in ("title", "body", "text"):
                    z = 2 * r.tone + rng.normal(0, 0.3 if fam.endswith("_is") and v == "original" else 1.5)
                    q = np.exp([-z, 0.0, z]) / np.exp([-z, 0.0, z]).sum()
                    if rng.random() < 0.01:
                        q, status = np.full(3, np.nan), "error"
                    else:
                        status = "ok"
                    t = getattr(r, fld)
                    target = by.get(r.replacement_factset_identifier or r.factset_identifier, generic)
                    sc.append(dict(cf_row_id=r.cf_row_id, article_id=r.article_id, factset_identifier=r.factset_identifier,
                                   replacement_factset_identifier=r.replacement_factset_identifier,
                                   target_factset_identifier=r.replacement_factset_identifier or r.factset_identifier, variant=v,
                                   cf_rank=r.cf_rank, field=fld, family=fam, revision=f"rev-{fam}",
                                   target={"ORG": [target[1], f"{target[1]} {target[2]}"], "RIC": [target[3]]},
                                   counterfactual_status="ok" if r.n_replacements or v == "original" else "no_replacement",
                                   n_replacements=r.n_replacements, input_file=f"{v}/part-00000.parquet", input_batch=0,
                                   field_sha256=hashlib.sha256(t.encode()).hexdigest(), scoring_status=status,
                                   label=["negative", "neutral", "positive"][int(np.nanargmax(q))] if status == "ok" else None,
                                   q_negative=q[0], q_neutral=q[1], q_positive=q[2], log_q_negative=np.log(q[0]),
                                   log_q_neutral=np.log(q[1]), log_q_positive=np.log(q[2]), entropy_nats=-(q * np.log(q)).sum(),
                                   sentiment_score=q[2] - q[0], input_tokens=len(t) // 4 + 40, text_tokens=len(t) // 4,
                                   truncated=bool(len(t) // 4 > 150)))
            (d / v).mkdir(exist_ok=True)
            pd.DataFrame(sc).to_parquet(d / v / "part-00000.parquet", index=False)
    return out / "counterfactual", out / "counterfactual_sentiment"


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
    paths["counterfactuals"], paths["sentiment"] = precomputed(out, news[news.article_id.isin(ev_ids)], pd.DataFrame(nb), seed=seed)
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
    cfg["samples"]["precomputed"].update(news=str(paths["news"]), out=str(Path(out) / "precomputed"))   # the files pick the articles
    cfg["samples"]["precomputed"]["precomputed"].update(   # the synthetic events run 2018-2022: twins' cutoffs around them
        counterfactuals=str(paths["counterfactuals"]), sentiment=str(paths["sentiment"]),
        models={f: {"cutoff": c, "side": "is" if f.endswith("_is") else "oos"} if f.endswith(("_is", "_oos")) else {"side": "is"}
                for f, c in FAMILIES.items()})
    cfg["paths"] = {"cache": str(Path(out) / "cache"), "results": str(Path(out) / "results")}
    return cfg


if __name__ == "__main__":
    out = Path(sys.argv[1])
    p = make(out / "input", n=int(sys.argv[2]) if len(sys.argv) > 2 else 400, n_event=int(sys.argv[3]) if len(sys.argv) > 3 else 150)
    cfg = config(p, out, Path(__file__).resolve().parents[1] / "config.yaml")
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, width=120))
    print(f"FINCF_CONFIG={out / 'config.yaml'}")
