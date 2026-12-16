"""Span labels, the labeller's session logic and linking mentions to firms."""
import sys
from pathlib import Path

import pandas as pd
import pytest

from fincf import linking, spans

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "labeler"))
import session  # noqa: E402

LISTS = pd.DataFrame({"org": [["Apple", "Apple Inc"], ["Goldman Sachs", "Goldman Sachs Group"], ["Reuters", "Microsoft"], ["Reuters", "Alphabet"]],
                      "ric": [["AAPL.O"], ["GS.N"], ["MSFT.O"], ["GOOGL.O"]], "loc": [["Cupertino"], [], [], []],
                      "pers": [["Tim Cook"], ["David Solomon", "Tim Cook"], [], []]}, index=["AAPL-US", "GS-US", "MSFT-US", "GOOGL-US"])


def test_linking_methods_and_tag_resolution():
    ix = linking.Index(LISTS)
    assert ix.candidates("<AAPL.O>", "RIC") == ({"AAPL-US"}, "ric") and ix.candidates("NASDAQ: MSFT", "RIC") == ({"MSFT-US"}, "ric")
    assert ix.candidates("Apple Inc.", "ORG") == ({"AAPL-US"}, "exact") and ix.candidates("Goldman", "ORG") == ({"GS-US"}, "prefix")
    assert ix.candidates("Goldman Sacks", "ORG") == ({"GS-US"}, "fuzzy") and ix.candidates("Zeta", "ORG") == (set(), "none")
    assert ix.link("Reuters", "ORG") == (None, "exact", 2)                           # listed for two firms
    assert ix.link("Reuters", "ORG", {"MSFT-US"}) == ("MSFT-US", "exact+tag", 2)     # one of them tagged
    assert ix.link("Cook", "PERS", {"GS-US"}) == ("GS-US", "surname+tag", 2)


def test_clean_spans_validates_and_keeps_links():
    text = "Apple said Tim Cook left."
    out = spans.clean_spans(text, [dict(start=0, end=6, label="ORG", firm="AAPL-US"), dict(start=11, end=19, label="PERS")], ["ORG", "PERS"])
    assert out[0] == dict(start=0, end=5, text="Apple", label="ORG", firm="AAPL-US") and out[1]["firm"] == ""
    for bad in ([dict(start=0, end=5, label="XX")], [dict(start=0, end=5, label="ORG"), dict(start=3, end=8, label="ORG")],
                [dict(start=0, end=5, label="ORG", text="Pear")]):
        with pytest.raises(ValueError):
            spans.clean_spans(text, bad, ["ORG", "PERS"])


def test_windows_cover_long_articles_and_training_examples_keep_spans_inside():
    text = " ".join(f"w{i}" for i in range(500))
    w = spans.windows(text, 200, 40)
    assert w[0][0] == 0 and w[-1][1] == len(text) and all(b > a for a, b in w) and len(w) == 3
    cfg = {"labels": {"ORG": {"prompt": "company"}}, "ner": {"words_per_chunk": 200}}
    i = text.index("w250")
    ex = spans.finetune_examples([dict(text=text, spans=[dict(start=i, end=i + 4, label="ORG")])], cfg)
    assert len(ex) == 3 and ex[1]["ner"] == [[50, 50, "company"]] and ex[0]["ner"] == ex[2]["ner"] == []


def test_lexicon_keeps_only_unambiguous_surfaces_and_prf():
    recs = [dict(text="Target rose. Target said.", spans=[dict(start=0, end=6, text="Target", label="ORG", firm="TGT-US")]),
            dict(text="Apple rose.", spans=[dict(start=0, end=5, text="Apple", label="ORG", firm="")])]
    lex = spans.build_lexicon(recs, {"min_count": 1, "min_precision": 0.8})
    assert "Target" not in lex and lex["Apple"]["label"] == "ORG"   # 'Target' is labelled in 1 of its 2 occurrences
    gold = {"a": [dict(start=0, end=5, label="ORG")], "b": [dict(start=0, end=3, label="PERS")]}
    pred = {"a": [dict(start=0, end=5, label="ORG"), dict(start=6, end=9, label="ORG")]}
    t = spans.prf(pred, gold, ["ORG", "PERS"])
    assert t.loc["ORG", "precision"] == 0.5 and t.loc["ORG", "recall"] == 1 and t.loc["all", "recall"] == 0.5


def test_session_record_queue_and_store(cfg, tmp_path):
    cfg["labeler"].update(labels=str(tmp_path / "labels.jsonl"), lexicon=str(tmp_path / "lexicon.json"), per_firm_cap=1, overlap=0)
    art = dict(article_id="a1", firms=["AAPL-US"], text="Apple said Tim Cook left.")
    rec = session.make_record(cfg, art, dict(spans=[dict(start=0, end=5, label="ORG", firm="AAPL-US")], start_from="proposals",
                                             proposals=[dict(start=0, end=5, label="ORG", source="file")]), "me")
    with pytest.raises(ValueError):
        session.make_record(cfg, art, dict(spans=[]), "")
    store = spans.LabelStore(cfg)
    store.save([rec])
    assert store.latest()["a1"]["spans"][0]["firm"] == "AAPL-US" and "Apple" in store.lexicon()
    arts = pd.DataFrame({"article_id": ["a1", "a2", "a3", "a4"], "firms": [["AAPL-US"], ["AAPL-US"], ["GS-US"], ["GS-US"]]})
    assert session.queue_for(arts, cfg, "me", store.records()) in (["a3"], ["a4"])   # AAPL-US reached its cap of 1; one per firm
    assert spans.proposal_quality(store.records(), cfg).loc["file", "precision"] == 1


def test_link_evaluation():
    ix = linking.Index(LISTS)
    recs = [dict(firms=["MSFT-US"], spans=[dict(text="Apple", label="ORG", firm="AAPL-US"), dict(text="Reuters", label="ORG", firm=""),
                                          dict(text="Zeta", label="ORG", firm="Z-US")])]
    t = linking.evaluate_links(recs, ix)
    assert t.loc["all", "precision"] == 0.5 and t.loc["all", "recall"] == 0.5   # Reuters wrongly linked via the tag; Zeta unknown
