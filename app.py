"""streamlit run app.py   —   Label · Counterfactuals   (analysis: analysis.ipynb)"""
import html

import numpy as np
import pandas as pd
import streamlit as st

import cf
import ner

st.set_page_config(page_title="FinCF", layout="wide")
cfg = ner.load_config()
LABELS = list(cfg["labels"])
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
COLOR = {lab: cfg["labels"][lab].get("color", PALETTE[i % len(PALETTE)]) for i, lab in enumerate(LABELS)}
arts = ner.load_articles(cfg)
labelled = ner.load_labels(cfg)
lex = ner.load_lexicon(cfg)
gold = dict(zip(arts.id, arts.label)) if "label" in arts else {}
user = st.sidebar.text_input("Annotator")
st.sidebar.caption(f"{len(labelled)} / {len(arts)} documents validated · lexicon {len(lex)} surfaces")


def show(text, spans):
    out, pos = [], 0
    for s in sorted(spans, key=lambda s: s["start"]):
        c = COLOR.get(s["label"], "#888888")
        out += [html.escape(text[pos:s["start"]]), f'<span style="background:{c}22;border-bottom:3px solid {c};'
                f'padding:1px 3px">{html.escape(text[s["start"]:s["end"]])}<sub> {s["label"]}</sub></span>']
        pos = s["end"]
    st.markdown(f'<div style="line-height:2.2">{"".join(out)}{html.escape(text[pos:])}</div>', unsafe_allow_html=True)


def resolve(text, rows):
    """Editor rows -> spans. A row's start is kept if it still points at its text, else the first free occurrence."""
    spans = []
    for r in rows:
        if not r.get("text") or r.get("label") not in LABELS:
            continue
        s = int(r["start"]) if pd.notna(r.get("start")) else -1
        if text[s:s + len(r["text"])] != r["text"]:
            free = [i for i in range(len(text)) if text.startswith(r["text"], i)
                    and not any(i < x["end"] and x["start"] < i + len(r["text"]) for x in spans)]
            if not free:
                st.warning(f"'{r['text']}' not found in the text")
                continue
            s = free[0]
        spans.append(dict(start=s, end=s + len(r["text"]), text=r["text"], label=r["label"], target=bool(r.get("target"))))
    return ner.merge(spans)


def label_tab():
    q = ner.queue(arts, labelled, cfg["sampling"]["per_permid_cap"], cfg["sampling"]["seed"])
    redo = st.selectbox("Re-open a validated document (optional)", [""] + sorted(labelled))
    if not q and not redo:
        return st.success("Queue empty: every firm has reached its cap. Raise `per_permid_cap` to continue.")
    doc = arts.set_index("id").loc[redo or q[0]]
    did, text = doc.name, doc.text
    st.caption(f"`{did}` · permid {doc.get('permid') or '–'} · {len(q)} in queue (firm-stratified, cap "
               f"{cfg['sampling']['per_permid_cap']} per permid)")
    blind = st.toggle("Blind mode (no model proposals: avoids anchoring)", value=False)
    start = labelled[did]["spans"] if redo else [] if blind else ner.propose([text], cfg, lex)[0]
    show(text, start)
    rows = st.data_editor(pd.DataFrame([dict(text=s["text"], label=s["label"], target=s.get("target", False),
                                             start=s["start"]) for s in start],
                                       columns=["text", "label", "target", "start"]),
                          num_rows="dynamic", use_container_width=True, key=f"ed_{did}_{blind}",
                          column_config={"label": st.column_config.SelectboxColumn(options=LABELS, required=True),
                                         "target": st.column_config.CheckboxColumn(help="this span is the permid's firm")})
    spans = resolve(text, rows.to_dict("records"))
    show(text, spans)
    if st.button("Save validated labels", type="primary", disabled=not user):
        ner.save_label(cfg, dict(id=did, permid=doc.get("permid", ""), text=text, spans=spans, user=user,
                                 proposals_shown=not blind and not redo))
        st.rerun()
    if not user:
        st.caption("Enter an annotator name in the sidebar to save.")
    disc = ner.discovery(labelled.values(), cfg)
    if len(disc) > 5:
        st.caption("New-entity rate per validated document (rolling mean of 20). Saturation means the lexicon covers "
                   "the corpus, so counterfactual substitutes are representative.")
        st.line_chart(disc.rolling(20, min_periods=1).mean())
    with st.expander(f"Lexicon ({len(lex)} surfaces)"):
        st.dataframe(pd.DataFrame(lex).T, use_container_width=True)


def cf_tab():
    if not labelled:
        return st.info("Validate documents first.")
    did = st.selectbox("Document", sorted(labelled))
    k = st.slider("Samples per stochastic variant", 1, 20, 3)
    rng = np.random.default_rng(cfg["counterfactuals"]["seed"])
    for r in cf.variants(labelled[did], cfg, lex, list(labelled.values()), k, rng, gold.get(did, "")):
        st.markdown(f"**{r['variant']}{'' if r['k'] == 0 else ' #' + str(r['k'])}** — {html.escape(r['text'])}")
        if r["edits"]:
            st.caption(" · ".join(f"{e['label']}: {e['old']} → {e['new']}" + (f" (from {e['donor']})" if "donor" in e else "")
                                  for e in r["edits"]))
    if st.button("Generate the set for all validated documents"):
        allrows = cf.generate(labelled.values(), cfg, lex, gold)
        path = cfg["paths"]["results"] / "variants.jsonl"
        allrows.to_json(path, orient="records", lines=True, force_ascii=False)
        st.success(f"{len(allrows)} texts → {path}")


for tab, fn in zip(st.tabs(["Label", "Counterfactuals"]), (label_tab, cf_tab)):
    with tab:
        fn()
