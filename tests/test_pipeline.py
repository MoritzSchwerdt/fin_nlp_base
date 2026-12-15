"""Pure functions of the counterfactual and return pipelines."""
import numpy as np
import pandas as pd

import fincf.matching as F
import fincf.portfolio as R


def test_filed_names_and_surface():
    assert F._filed("AMETEK INC/") == "AMETEK INC"
    assert F._filed("RUSH ENTERPRISES INC \\TX\\") == "RUSH ENTERPRISES INC"
    assert F._filed("CULLEN/FROST BANKERS, INC.") == "CULLEN/FROST BANKERS, INC."
    assert F.surface("Goldman Sachs Group Inc") == "Goldman Sachs Group" or F.surface("Goldman Sachs Group Inc").startswith("Goldman Sachs")


def test_firm_spans_longest_form_and_ticker():
    forms = F.name_forms("American Financial", "American Financial Group Inc")
    sp = F.firm_spans("American Financial Group Inc. (AFG) beats estimates", forms, "AFG")
    assert [(s["text"], s["label"]) for s in sp] == [("American Financial Group Inc.", "ORG"), ("AFG", "RIC")]
    assert F.firm_spans("Americans buy more", forms, "AFG") == []


def test_long_short_sign_and_sharpe_contrast():
    rng = np.random.default_rng(0)
    day = np.repeat(np.arange(300), 20)
    ret = rng.normal(scale=0.02, size=len(day))
    ls = R.long_short(day, ret, ret, q=0.2)                  # perfect foresight: always positive
    assert (ls > 0).all() and len(ls) == 300
    a = pd.Series(rng.normal(0.001, 0.01, 500))
    est, lo, hi = R.sharpe_diff(a, a, n=50)
    assert est == 0 and lo == 0 and hi == 0


def test_raw_outputs_round_trip(tmp_path):
    import fincf.results as Rs
    t = pd.DataFrame({"id": ["a", "b"], "variant": ["original", "firm_near"], "k": [0, 1], "text": ["x", "y"],
                      "edits": [[], [{"label": "ORG", "old": "A", "new": "B", "old_span": [0, 1]}]]})
    Rs.save_texts(t, tmp_path / "v.parquet")
    assert Rs.load_texts(tmp_path / "v.parquet").edits.tolist() == t.edits.tolist()
    p = {"m1": np.array([[0.1, 0.2, 0.7], [0.3, 0.3, 0.4]]), "m2": np.array([[1, 0, 0], [0, 0, 1.0]])}
    Rs.save_probs(p, tmp_path / "p.parquet")
    q = Rs.load_probs(tmp_path / "p.parquet")
    assert list(q) == ["m1", "m2"] and all(np.array_equal(p[k], q[k]) for k in p)


def test_results_notebooks_load_no_model():
    """The results stage must run without models: no model loading, scoring or embedding in notebooks 01-06."""
    import json
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / "notebooks"
    banned = ("predict_proba(", "load_models(", ".attribute(", "embed(", "gliner_spans(", "from_pretrained(", "models.load(", "models.get(",
              ".generate(", "token_states(")
    for nb in sorted(root.glob("0[1-6]_*.ipynb")):
        src = "\n".join("".join(c["source"]) for c in json.load(open(nb))["cells"] if c["cell_type"] == "code")
        assert not [b for b in banned if b in src], (nb.name, [b for b in banned if b in src])


def _swapper(cfg):
    from fincf.interfaces.firms import CHARS
    u = pd.DataFrame({"ticker": ["AAPL", "MSFT", "IBM", "XOM"], "name": ["APPLE INC", "MICROSOFT CORP", "IBM CORP", "EXXON MOBIL CORP"],
                      "surface": ["Apple", "Microsoft", "IBM", "Exxon Mobil"], "legal": ["Inc.", "Corp.", "Corp.", "Corp."],
                      "exchange": ["NASDAQ", "NASDAQ", "NYSE", "NYSE"], "ff12": ["BusEq"] * 3 + ["Enrgy"], "ff49": ["Hardw"] * 3 + ["Oil"],
                      **{c: [0.9, 0.8, 0.7, 0.9] for c in CHARS}}).set_index("ticker")
    u["key"] = u.surface.map(F._key)
    c = pd.DataFrame({"name": ["Finland", "Sweden", "Norway"], "income": ["High income"] * 3, "region": ["Europe & Central Asia"] * 3},
                     index=pd.Index(["FIN", "SWE", "NOR"], name="iso3"))
    c["aliases"] = [{F._ckey(n)} for n in c.name]
    return F.Swapper(cfg, firms=u, nations=c)


def test_entity_draws_replace_every_entity_consistently(cfg):
    text = "Apple (AAPL) opened an office in Finland; Apple CEO Tim Cook said 5% more staff."
    spans = F.firm_spans(text, {"Apple"}, "AAPL")
    at = lambda w, lab: dict(start=text.index(w), end=text.index(w) + len(w), text=w, label=lab)
    spans = [dict(s, target=True) for s in spans] + [at("Finland", "LOC"), at("Tim Cook", "PER")]
    lex = {"Jane Doe": {"label": "PER"}, "John Roe": {"label": "PER"}}
    d = _swapper(cfg).draws([dict(id="a", text=text, firm="AAPL", spans=spans)], lex, ["ORG", "RIC", "PER", "LOC"], k=4)
    assert len(d) == 4
    for t, e in zip(d.text, d.edits):
        sub = {x["orig"]: x["sub"] for x in e if x.get("orig")}
        assert sub["AAPL"] in ("MSFT", "IBM") and sub["FIN"] in ("SWE", "NOR")      # same industry, same income group
        assert "Apple" not in t and "AAPL" not in t and "Finland" not in t and "Tim Cook" not in t
        assert t.count({"MSFT": "Microsoft", "IBM": "IBM"}[sub["AAPL"]]) >= 2 and "5%" in t   # one substitute per entity


def test_placeholders_number_each_entity():
    from fincf.counterfactuals import placeholders
    text = "Apple and Microsoft; Apple rose 5% to $3 bn"
    spans = [dict(start=0, end=5, text="Apple", label="ORG"), dict(start=10, end=19, text="Microsoft", label="ORG"),
             dict(start=21, end=26, text="Apple", label="ORG"), dict(start=32, end=34, text="5%", label="FIN_VALUE"),
             dict(start=38, end=43, text="$3 bn", label="FIN_VALUE")]
    assert placeholders(text, spans, ["ORG"])[0] == "Company_1 and Company_2; Company_1 rose 5% to $3 bn"
    assert placeholders(text, spans, ["ORG", "FIN_VALUE"])[0] == "Company_1 and Company_2; Company_1 rose number a to number b"


def test_entity_neutering_flow_and_identification_rule():
    from fincf import neutering as N
    assert N.name_similarity("APPLE INC", "Apple Inc.") == 100 and N.name_similarity("APPLE INC", "Microsoft") < 75
    assert N.system("mask", dict(name="Apple Inc", ticker="AAPL", industry="Computers")).startswith(
        N.PROMPTS["mask_start"] + "The text you need to anonymize will be about the firm: Apple Inc whose ticker is: AAPL and is in the industry of: Computers.")

    class Stub:   # masks only when told it failed before; identifies Apple whenever the name is left
        def generate(self, chats, max_new_tokens):
            out = []
            for sys_, user in chats:
                if sys_ == N.PROMPTS["de_neuter_name"]:
                    a = "**Ticker Estimate: AAPL**,**Name Estimate: Apple Inc.**,**Industry Estimate: Computers**,**Date Estimate: 2001-01-01**" \
                        if "Apple" in user else "**Ticker Estimate: NA**,**Name Estimate: NA**,**Industry Estimate: NA**,**Date Estimate: 1999-01-05**"
                else:
                    a = user.replace("Apple", "Company_1") if "already" in sys_ else user
                out.append(dict(text=a, prompt_tokens=10, new_tokens=5))
            return out
    docs = pd.DataFrame(dict(id=["a", "b"], text=["Apple beats estimates", "Shares rose"], name=["APPLE INC", "X CORP"],
                             ticker=["AAPL", "X"], industry=["Computers", "Steel"], date=pd.to_datetime(["2015-03-02", "2010-01-01"])))
    res, log = N.neuter(Stub(), docs, max_rounds=2)
    a, b = res.iloc[0], res.iloc[1]
    assert (a["round"], a.step, a.masked, a.neutered, a.calls) == (1, "mask", "Apple beats estimates", "Company_1 beats estimates", 6)
    assert (b["round"], b.step, b.calls) == (0, "mask", 2)
    g = N.identify(Stub(), ["Shares of Company_1 rose"], [dict(name="X CORP", date=pd.Timestamp("1999-01-01"))])
    assert bool(g.date_ok[0]) and bool(g.identified[0]) and not bool(g.name_ok[0])   # the date alone identifies
