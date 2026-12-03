"""Counterfactual variants of validated documents, sentiment inference, and the comparison tables.

Variants of one document (entity = labels with role 'entity', content = role 'content'):
  original      unchanged
  mask          entity spans -> [LABEL]
  mask_token    entity spans -> the encoder's own pretraining mask token (`counterfactuals.mask_token`, [MASK] for
                BERT): the mask the model saw in pre-training, unlike [LABEL], which it splits into '[', 'or', '##g', ']'
  generic       entity spans -> the label's generic phrase ('the company')
  close         entity spans -> the entities of one other validated document (a real, co-occurring set:
                company, city, country, person and date were seen together, so their relations stay plausible)
  far           entity spans -> independent random draws from the lexicon, per label
  content_mask  content spans -> [LABEL]                  (influence of FIN_TERM / FIN_VALUE)
  content_swap  content spans -> random lexicon draws     (should change the sentiment; entity variants should not)
  far_<L>       only the spans of label(s) L (e.g. far_PER, far_ORG+PER+LOC) -> random lexicon draws
                (`counterfactuals.swap_labels`; which entity type moves the sentiment)
Controlled content probes (`content_probes`, config `probes`) are separate: they replace the financial term and
the reported change rate by a fixed grid, so the response can be compared with what the numbers mean financially.
Every substitution is recorded (old, new, label, source document), so each variant can be audited.
"""
import re
from collections import defaultdict
from functools import lru_cache

import numpy as np
import pandas as pd

from ner import device

CLASSES = ("negative", "neutral", "positive")


def _role(cfg, s):
    return cfg["labels"].get(s["label"], {}).get("role")


def _key(s, permid):
    """Mentions with the same key get the same substitute; spans marked as the article's firm share its permid."""
    return f"permid:{permid}" if s.get("target") and permid else s["text"]


def _apply(text, spans, new):
    """Edits keep their character span in the original (`old_span`) and in the new text (`new_span`)."""
    edits, out, pos, shift = [], [], 0, 0
    for s in sorted(spans, key=lambda s: s["start"]):
        n = new(s)
        if n is None or n == s["text"]:
            continue
        out += [text[pos:s["start"]], n]
        edits.append(dict(label=s["label"], old=s["text"], new=n, old_span=[s["start"], s["end"]],
                          new_span=[s["start"] + shift, s["start"] + shift + len(n)]))
        shift += len(n) - (s["end"] - s["start"])
        pos = s["end"]
    return "".join(out + [text[pos:]]), edits


def _generic(cfg, text, s):
    g = cfg["labels"][s["label"]]["generic"]
    return g[4:] if g.startswith("the ") and re.search(r"\b[Tt]he\s+$", text[:s["start"]]) else g


def _far(spans, permid, pool, exclude, rng):
    sub = {}
    for s in spans:
        k = _key(s, permid)
        if k not in sub:
            cand = [x for x in pool[s["label"]] if x not in exclude and x not in sub.values()]
            sub[k] = cand[rng.integers(len(cand))] if cand else None
    return lambda s: sub[_key(s, permid)]


def _close(rec, spans, donors, rng):
    """Map the k-th distinct entity of each label to the k-th distinct entity of that label in one donor document,
    chosen at random among the donors that cover the most entities. Uncovered entities stay unchanged."""
    need = defaultdict(list)
    for s in spans:
        k = _key(s, rec.get("permid"))
        if k not in need[s["label"]]:
            need[s["label"]].append(k)
    best, cover = [], -1
    for d in donors:
        if d["id"] == rec["id"]:
            continue
        have = defaultdict(list)
        for s in d["spans"]:
            if s["label"] in need and s["text"] not in have[s["label"]]:
                have[s["label"]].append(s["text"])
        c = sum(min(len(have[lab]), len(ks)) for lab, ks in need.items())
        if c > cover:
            best, cover = [(d["id"], have)], c
        elif c == cover:
            best.append((d["id"], have))
    if not best:  # no other validated document yet
        return (lambda s: None), None
    donor, have = best[rng.integers(len(best))]
    sub = {k: (have[lab][j] if j < len(have[lab]) else None) for lab, ks in need.items() for j, k in enumerate(ks)}
    return (lambda s: sub[_key(s, rec.get("permid"))]), donor


def variants(rec, cfg, lex, donors, k, rng, gold="", only=None, rng_x=None):
    """All variants of one record; `only` restricts them to the listed names. The `far_<L>` swaps draw from `rng_x`
    (default `rng`), so adding swap labels to the config leaves the other variants' draws unchanged."""
    text, permid, c = rec["text"], rec.get("permid"), cfg["counterfactuals"]
    want = lambda name: only is None or name in only
    ent = [s for s in rec["spans"] if _role(cfg, s) == "entity"]
    con = [s for s in rec["spans"] if _role(cfg, s) == "content"]
    pool = defaultdict(list)
    for sur, v in lex.items():
        pool[v["label"]].append(sur)
    exclude = {s["text"] for s in rec["spans"]}
    rows = [dict(variant="original", k=0, text=text, edits=[])]
    for name, spans, new in (("mask", ent, lambda s: f"[{s['label']}]"),
                             ("mask_token", ent, lambda s: c.get("mask_token", "[MASK]")),
                             ("generic", ent, lambda s: _generic(cfg, text, s)),
                             ("content_mask", con, lambda s: f"[{s['label']}]")):
        if want(name):
            t, e = _apply(text, spans, new)
            rows.append(dict(variant=name, k=0, text=t, edits=e))
    for j in range(1, k + 1):
        if want("close"):
            new, donor = _close(rec, ent, donors, rng)
            t, e = _apply(text, ent, new)
            rows.append(dict(variant="close", k=j, text=t, edits=[dict(x, donor=donor) for x in e]))
        for name, spans in (("far", ent), ("content_swap", con)):
            if want(name):
                t, e = _apply(text, spans, _far(spans, permid, pool, exclude, rng))
                rows.append(dict(variant=name, k=j, text=t, edits=e))
    for labs in c.get("swap_labels", []):
        name, spans = f"far_{labs}", [s for s in rec["spans"] if s["label"] in labs.split("+")]
        for j in range(1, k + 1) if want(name) else ():
            t, e = _apply(text, spans, _far(spans, permid, pool, exclude, rng_x or rng))
            rows.append(dict(variant=name, k=j, text=t, edits=e))
    return [dict(r, id=rec["id"], gold=gold) for r in rows]


def generate(records, cfg, lex, gold=None, k=None, seed=None, only=None):
    """gold: optional id -> sentiment label (kept out of the labelling records so annotators never see it).
    only: variant names to generate (default all)."""
    seed = cfg["counterfactuals"]["seed"] if seed is None else seed
    rng, rng_x = np.random.default_rng(seed), np.random.default_rng([seed, 1])
    k = cfg["counterfactuals"]["k"] if k is None else k
    records, m = list(records), cfg["counterfactuals"]["max_donors"]
    rows = []
    for r in records:  # `close` searches a random subset of donors, so large sets stay fast
        donors = records if len(records) <= m else [records[i] for i in rng.choice(len(records), m, replace=False)]
        rows += variants(r, cfg, lex, donors, k, rng, (gold or {}).get(r["id"], ""), only, rng_x)
    return pd.DataFrame(rows)


# ---------- controlled content probes: is the response to the financial content financially meaningful?
def _direction(text, p):
    """+1 the text reports an increase, -1 a decrease, 0 neither or both (regexes `probes.increase` / `decrease`)."""
    return int(bool(re.search(p["increase"], text, re.I))) - int(bool(re.search(p["decrease"], text, re.I)))


def _case(new, old):
    return new.upper() if old.isupper() and len(old) > 1 else new[:1].upper() + new[1:] if old[:1].isupper() else new


def content_probes(records, cfg, gold=None):
    """Two counterfactual grids over the financial content (config `probes`); everything else stays unchanged.

    term   the document's first financial term (all its mentions) -> each probe term. Probe terms carry an a-priori
           sign: + if an increase is good news for the firm (net sales), - if bad news (costs). direction = +1 / -1
           when the sentence reports an increase / a decrease, 0 when neither or both.
    value  the first reported change rate ('rose 5.2 %', '8 % growth': a percentage with a direction word within
           the surrounding 45 / 25 characters) -> each of `probes.levels`, under the document's own term (term '')
           and under each probe term (substituted for the nearest financial term). expect = the sign a financially
           consistent model gives to a larger change: direction x term sign, or for the own term the sign of the
           gold label (0 = no expectation).
    Columns: id, gold, probe, term, term_sign, level, direction, expect, text."""
    p = cfg["probes"]
    terms = [(t, 1) for t in p["terms"]["positive"]] + [(t, -1) for t in p["terms"]["negative"]]
    pct = re.compile(r"([-+]?)(\d+(?:[.,]\d+)?)(\s?(?:%|pct|percent|per cent))", re.I)
    rows = []
    for r in records:
        text, g = r["text"], (gold or {}).get(r["id"], "")
        base = dict(id=r["id"], gold=g)
        tspans = [s for s in r["spans"] if s["label"] == p["term_label"]]
        if tspans:
            same = [s for s in tspans if s["text"].lower() == tspans[0]["text"].lower()]
            d = _direction(text, p)
            for t, sg in terms:
                rows.append(dict(base, probe="term", term=t, term_sign=sg, level=np.nan, direction=d, expect=d * sg,
                                 text=_apply(text, same, lambda s, t=t: _case(t, s["text"]))[0]))
        for v in sorted((s for s in r["spans"] if s["label"] == p["value_label"]), key=lambda s: s["start"]):
            m = pct.fullmatch(v["text"].strip())
            d = _direction(text[max(0, v["start"] - 45):v["end"] + 25], p) if m else 0
            if not d:
                continue
            near = min(tspans, key=lambda s: abs(s["start"] - v["start"]), default=None)
            own = {"positive": 1, "negative": -1}.get(g, 0)
            for t, sg in [("", 0)] + (terms if near else []):
                for lv in p["levels"]:
                    val = lambda s, lv=lv: m.group(1) + f"{lv:g}" + m.group(3)
                    spans, new = ([v], val) if not t else ([v, near], lambda s, t=t, val=val: val(s) if s is v else _case(t, s["text"]))
                    rows.append(dict(base, probe="value", term=t, term_sign=sg, level=lv, direction=d,
                                     expect=d * sg if t else own, text=_apply(text, spans, new)[0]))
            break
    return pd.DataFrame(rows)


@lru_cache(maxsize=4)
def _classifier(name):
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, BertForSequenceClassification,
                              BertTokenizer)
    try:
        tok, m = AutoTokenizer.from_pretrained(name), AutoModelForSequenceClassification.from_pretrained(name)
    except ValueError:  # older checkpoints without model_type
        tok, m = BertTokenizer.from_pretrained(name), BertForSequenceClassification.from_pretrained(name)
    for p in m.parameters():  # TF-converted checkpoints load transposed views that MPS multiplies wrongly
        if not p.is_contiguous():
            p.data = p.data.contiguous()
    names = [m.config.id2label[i].lower() for i in range(m.config.num_labels)]
    order = [next(i for i, n in enumerate(names) if n.startswith(c[:3])) for c in CLASSES]
    return tok, m.to(device()).eval(), order


def score(name, texts, batch_size=32):
    """(n, 3) probabilities in the order negative, neutral, positive."""
    import torch
    tok, m, order = _classifier(name)
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            b = tok(list(texts[i:i + batch_size]), padding=True, truncation=True, max_length=128,
                    pad_to_multiple_of=16, return_tensors="pt").to(m.device)  # MPS sdpa is wrong on unpadded batches <= 8 tokens
            out.append(torch.softmax(m(**b).logits.float(), -1)[:, order].cpu().numpy())
    return np.concatenate(out)
