"""The treatments, the stored-results logic and the pipeline end to end on synthetic inputs (no real model: a stub
scores the texts)."""
import json

import numpy as np
import pandas as pd
import pytest

from fincf import counterfactuals as C
from fincf import events as V
from fincf import pipeline, store

LISTS = pd.DataFrame({"org": [["Apple", "Apple Inc", "Foxconn", "Reuters"], ["Microsoft", "Microsoft Corp", "LinkedIn", "Reuters"],
                              ["Alphabet", "Alphabet Inc", "Reuters"], ["Reuters"]],
                      "ric": [["AAPL.O"], ["MSFT.O"], ["GOOGL.O"], []], "loc": [["Cupertino"], ["Redmond"], [], []],
                      "pers": [["Tim Cook", "Luca Maestri"], ["Satya Nadella"], ["Sundar Pichai"], []]},
                     index=["AAPL-US", "MSFT-US", "GOOGL-US", "X-US"])
DESIGN = {"k": 3, "masks": {"mask_firm": {"labels": ["ORG", "RIC"], "focal": True}, "mask_entity": {"labels": ["ORG", "RIC", "PERS", "LOC"]}},
          "counterfactuals": {"cf_firm": ["ORG", "RIC"], "cf_entity": ["ORG", "RIC", "PERS"], "cf_all": ["ORG", "RIC", "PERS", "LOC"]}}


def span(text, t, label, nth=0):
    i = -1
    for _ in range(nth + 1):
        i = text.index(t, i + 1)
    return dict(start=i, end=i + len(t), label=label, text=t)


def test_counterfactual_replaces_every_focal_entity_in_its_form():
    E = C.Entities(LISTS, max_firms=3)
    text = ("APPLE INC <AAPL.O>: Apple's CEO Tim Cook said in Cupertino that sales rose 5%. Cook and Luca Maestri "
            "(NASDAQ: AAPL) thanked Foxconn. Reuters reported.")
    spans = [span(text, "Apple's", "ORG"), span(text, "Tim Cook", "PERS"), span(text, "Cupertino", "LOC"),
             span(text, "5%", "FIN_VALUE"), span(text, "Cook", "PERS", 1), span(text, "Reuters", "ORG")]
    rows = {(r["treatment"], r["k"]): r for r in C.treat(text, spans, "AAPL-US", ("GOOGL-US", "X-US", "MSFT-US"), {"AAPL-US"}, E,
                                                         DESIGN, ["original", "mask_firm", "mask_entity", "cf_firm", "cf_entity", "cf_all"])}
    cf = rows["cf_entity", 1]["text"]
    assert cf == ("ALPHABET INC <GOOGL.O>: Alphabet's CEO Sundar Pichai said in Cupertino that sales rose 5%. Pichai and Satya Nadella "
                  "(NASDAQ: GOOGL) thanked Foxconn. Reuters reported.")
    assert rows["cf_entity", 1]["neighbor"] == "GOOGL-US" and "Apple" not in cf and "APPLE" not in cf and "AAPL" not in cf
    assert "ALPHABET INC <GOOGL.O>" in cf and "Alphabet's CEO Sundar Pichai" in cf and "Pichai and" in cf and "(NASDAQ: GOOGL)" in cf
    assert "Tim Cook" not in cf and "Luca Maestri" not in cf and "Reuters reported" in cf and "5%" in cf   # second person: another firm's
    assert "Cupertino" in cf and "Cupertino" not in rows["cf_all", 2]["text"] and "Redmond" in rows["cf_all", 2]["text"]
    assert "Tim Cook" in rows["cf_firm", 1]["text"] and "Foxconn" not in rows["cf_firm", 2]["text"]
    assert [r[1] for r in rows if r[0] == "cf_firm"] == [1, 2]   # X-US has no name: only two neighbours qualify
    m = rows["mask_firm", 0]["text"]
    assert m.startswith("Company_1 ticker_1: Company_1's CEO Tim Cook") and "Company_2" in m and "Reuters reported" in m
    assert rows["mask_entity", 0]["text"].count("name_1") == 2 and "Company_3 reported" in rows["mask_entity", 0]["text"]


def test_neighbours_named_or_tagged_do_not_qualify_and_no_mention_keeps_the_text():
    E = C.Entities(LISTS, max_firms=3)
    text = "Apple and Microsoft agreed a deal."
    rows = C.treat(text, [], "AAPL-US", ("MSFT-US", "GOOGL-US"), {"AAPL-US"}, E, DESIGN, ["cf_firm"])
    assert [r["neighbor"] for r in rows] == ["GOOGL-US"]
    rows = C.treat(text, [], "AAPL-US", ("GOOGL-US",), {"AAPL-US", "GOOGL-US"}, E, DESIGN, ["cf_firm"])
    assert rows == [dict(treatment="cf_firm", k=1, text=text, edits=[], neighbor=None)]   # identity stays: reported
    rows = C.treat("Shares rose.", [], "AAPL-US", ("GOOGL-US",), {"AAPL-US"}, E, DESIGN, ["cf_firm"])
    assert rows[0]["neighbor"] is None and rows[0]["text"] == "Shares rose."


def test_surface_of_many_firms_identifies_none():
    E = C.Entities(LISTS, max_firms=3)
    assert ("org", "reuters") in E.ambiguous
    text = "Reuters reported on Apple."
    assert [s["text"] for s in E.focal("AAPL-US", text, [span(text, "Reuters", "ORG"), span(text, "Apple", "ORG")])] == ["Apple"]


def test_leftovers_name_what_the_treatment_left_and_why():
    E = C.Entities(LISTS.assign(org=[["Apple Inc", "Reuters"], *LISTS.org[1:]]), max_firms=3)   # no bare 'Apple' listed
    text = "Apple Inc said Apple's CEO Tim Cook ate an apple. Cook expects AAPL to gain, Reuters reported."
    rows = C.treat(text, [span(text, "Tim Cook", "PERS")], "AAPL-US", ("GOOGL-US",), {"AAPL-US"}, E, DESIGN, ["cf_entity"])
    cf = rows[0]["text"]
    assert cf.startswith("Alphabet Inc said Apple's CEO Sundar Pichai")
    left = {h["text"]: h["reason"] for h in E.leftovers("AAPL-US", cf, ["ORG", "RIC", "PERS"])}
    assert left == {"Apple": "name without its legal form", "Cook": "surname alone", "AAPL": "ticker without its exchange suffix"}
    assert {h["text"] for h in E.leftovers("AAPL-US", text, ["ORG"])} == {"Apple Inc", "Apple"}   # not 'Reuters' (many firms), not 'apple'


def test_short_forms_count_once_the_text_names_the_entity_in_full():
    lists = LISTS.assign(org=[["Apple Inc", "Reuters"], ["Microsoft Corp", "Reuters"], *LISTS.org[2:]])   # no bare names listed
    text = "Apple Inc said Apple's CEO Tim Cook ate an apple. Cook expects AAPL to gain, Reuters reported."
    for short in (True, False):
        E = C.Entities(lists, max_firms=3, short_forms=short)
        cf = C.treat(text, [], "AAPL-US", ("GOOGL-US",), {"AAPL-US"}, E, DESIGN, ["cf_entity"])[0]["text"]
        left = {h["text"] for h in E.leftovers("AAPL-US", cf, ["ORG", "PERS"])}
        assert left == (set() if short else {"Apple", "Cook"}), (short, cf)
    assert cf.startswith("Alphabet Inc said Apple's CEO Sundar Pichai")   # without short forms: 'Apple's' and 'Cook' stay
    E = C.Entities(lists, max_firms=3, short_forms=True)
    cf = C.treat(text, [], "AAPL-US", ("GOOGL-US",), {"AAPL-US"}, E, DESIGN, ["cf_entity"])[0]["text"]
    assert cf == "Alphabet Inc said Alphabet's CEO Sundar Pichai ate an apple. Pichai expects AAPL to gain, Reuters reported."
    assert not C.Entities(lists, short_forms=True).focal("AAPL-US", "Apple shares rose.", [])   # 'Apple' alone: GLiNER's to tag
    assert C.Entities(lists).qualifies("MSFT-US", "Apple Inc and Microsoft agreed.", {"AAPL-US"}, False)
    assert not E.qualifies("MSFT-US", "Apple Inc and Microsoft agreed.", {"AAPL-US"}, False)   # named by its short name


def test_align_spans_moves_trims_and_drops():
    text = "Apple Inc said Tim Cook left."
    spans = [dict(start=1, end=6, label="ORG", text="Apple"), dict(start=14, end=23, label="PERS", text=" Tim Cook"),
             dict(start=0, end=3, label="ORG", text="Zeta"), dict(start=0, end=9, label="ORG", text=None)]
    out, moved, dropped = C.align_spans(text, spans)
    assert [(s["text"], s["start"]) for s in out] == [("Apple Inc", 0), ("Tim Cook", 15)] and moved == 1 and dropped == 1


def test_placeholders_number_each_entity_per_label():
    text = "Apple and Apple Inc beat IBM; revenue rose 5% and 7%."
    sp = [dict(span(text, "Apple", "ORG"), entity="f"), dict(span(text, "Apple Inc", "ORG"), entity="f"), span(text, "IBM", "ORG"),
          span(text, "5%", "FIN_VALUE"), span(text, "7%", "FIN_VALUE")]
    assert C.placeholders(text, sp)[0] == "Company_1 and Company_1 beat Company_2; revenue rose number a and number b."


def test_stale_compares_with_the_same_firms_previous_days_only():
    E = np.array([[1, 0], [1, 0], [0.6, 0.8], [1, 0], [1, 0]], np.float32)
    t = pd.to_datetime(["2020-01-01", "2020-01-10", "2020-01-11", "2020-01-30", "2020-01-02"], utc=True)
    best, n = V.stale(["A", "A", "A", "A", "B"], t, E, days=14)
    assert np.isnan(best[0]) and best[1] == pytest.approx(1) and best[2] == pytest.approx(0.6) and np.isnan(best[3]) and np.isnan(best[4])
    assert n.tolist() == [0, 1, 2, 0, 0]


def test_store_reuses_only_what_was_written_for_the_same_key(tmp_path):
    f = tmp_path / "x.parquet"
    store.write(pd.DataFrame({"a": [1]}), f, store.key("s", 1))
    assert store.fresh(f, store.key("s", 1)) and not store.fresh(f, store.key("s", 2)) and not store.fresh(tmp_path / "y.parquet", "k")
    store.save_npz(tmp_path / "e.npz", "k1", X=np.zeros(2))
    assert store.fresh(tmp_path / "e.npz", "k1") and not store.fresh(tmp_path / "e.npz", "k2")


class Stub:
    """A sentiment 'model' that reads the planted tone words; counts what it is asked."""
    name, family, params, cutoff, kind, spec = "stub", "stub", 1, "2020-06-30", "stub", {"model": "stub"}
    calls = 0

    def fingerprint(self):
        return "0"

    def compute(self, texts, batch_size=None):
        Stub.calls += len(texts)
        s = np.array([(" rose" in t or " beat" in t) - (" fell" in t or " missed" in t) for t in texts], float)
        return np.c_[(s < 0) * 0.8 + 0.1, (s == 0) * 0.8 + 0.1, (s > 0) * 0.8 + 0.1]

    def unload(self):
        pass


def test_pipeline_end_to_end_resumes_and_reuses(syn, monkeypatch):
    from fincf import analysis as A
    from fincf.interfaces import embeddings
    monkeypatch.setattr(embeddings, "embed", lambda texts, spec, **kw: np.array([[len(t) % 7 + 1.0, 1.0] for t in texts], np.float32))
    for name in ("event_study", "full"):
        syn["samples"][name]["treatments"] = [t for t in syn["samples"][name]["treatments"] if t != "en"]
        syn["samples"][name].update(identification=False, diagnostics=False)
    monkeypatch.setattr("fincf.interfaces.models.load", lambda cfg, names=None, max_params=None: [Stub()])
    S = pipeline.run(syn, "event_study")
    T = pd.concat([S.texts(y) for y in S.years()])
    assert set(T.treatment) == {"original", "mask_firm", "mask_entity", "mask_all", "cf_firm", "cf_entity", "cf_all", "cf_random"}
    cal = pd.read_parquet(S.path("texts", "calibration"))
    assert Stub.calls == sum(S.texts(y).h.nunique() for y in S.years()) + cal.h.nunique()   # every distinct text of a part once
    ev = S.read("events")
    assert ev.day0.notna().mean() > 0.95 and ev.ab_car01.notna().mean() > 0.8
    calls = Stub.calls   # a second run computes nothing
    monkeypatch.setattr(C, "treat", lambda *a, **k: pytest.fail("stored treatments were recomputed"))
    pipeline.run(syn, "event_study")
    assert Stub.calls == calls
    monkeypatch.undo()
    monkeypatch.setattr(embeddings, "embed", lambda texts, spec, **kw: np.array([[len(t) % 7 + 1.0, 1.0] for t in texts], np.float32))
    monkeypatch.setattr("fincf.interfaces.models.load", lambda cfg, names=None, max_params=None: [Stub()])
    F = pipeline.run(syn, "full")   # the full sample reuses the event study's scores
    U = pd.concat([F.texts(y) for y in F.years()]).h.nunique()
    assert Stub.calls - calls < U and F.read("staleness").max_sim.notna().any()
    sig = A.signals(S, "stub")
    assert sig.J[sig.treatment == "original"].abs().max() < 1e-9 and (sig.J >= 0).all() and "cal" in set(sig.treatment)
    panel, cols = A.article_panel(S, ["stub"])
    fe = A.firm_events(panel, cols)
    info = A.information(fe, cols, "ab_car01")
    assert info.loc["stub|original", "slope"] > 0 and info.loc["stub|cf_entity", "slope"] > 0   # the planted tone
    assert len(A.contrasts(fe, [("stub|original", "stub|cf_entity")], "ab_car01", n=50))
    assert {"Q1", "spread"} <= set(A.sorts(fe, "stub|original", "ab_car01"))


class Scripted:
    """An LLM stub for entity neutering: masks by replacing the firm's name; identifies by looking for it."""
    def generate(self, chats, max_new_tokens=256, batch_size=None):
        out = []
        for s, u in chats:
            if "ANONYMIZE" in s:
                text = u.replace("Apple", "the firm")
            elif "paraphrase" in s.lower() or "PARAPHRASE" in s:
                text = u
            else:
                text = "Ticker Estimate: NA, Name Estimate: " + ("Apple Inc" if "Apple" in u else "NA") + ", Date Estimate: 1999-01-05, Industry Estimate: NA"
            out.append(dict(text=text, prompt_tokens=10, new_tokens=5))
        return out


def test_entity_neutering_flow_and_identification_rule():
    from fincf import neutering as N
    docs = pd.DataFrame(dict(id=["a", "b"], text=["Apple said sales rose.", "Shares rose."], name=["Apple Inc", "Apple Inc"],
                             ticker=["AAPL", "AAPL"], industry=["", ""], date=pd.to_datetime(["2015-03-02", "1999-01-01"])))
    res, log = N.neuter(Scripted(), docs, max_rounds=2)
    assert res.neutered[0] == "the firm said sales rose." and res["round"][0] == 0 and res.calls[0] == 2
    assert res["round"][1] == -1   # its date stays identifiable (within 7 days)
    assert N.name_similarity("Apple Inc.", "APPLE") == 100 and N.name_similarity("Apple", "Microsoft") < 75
    assert json.dumps(N.parse_guess("Ticker Estimate: AAPL, Name Estimate: Apple, Date Estimate: 2015-03-02, Industry Estimate: computers"))
