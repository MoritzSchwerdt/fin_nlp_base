"""streamlit run labeler/app.py   —   Label · Progress · Counterfactuals

The Label tab embeds labeler/web (plain HTML/CSS/JS) as a Streamlit component: span editing and all shortcuts run in
the browser without reruns; Python gets one event per save / skip / previous and picks the next document
(labeler/session.py). Labels are appended to the corpus's label file (config `data.corpus.labels`).
"""
import html
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]   # without `pip install -e .`
import session  # noqa: E402

import fincf  # noqa: E402
from fincf import counterfactuals as cf  # noqa: E402
from fincf import spans  # noqa: E402
from fincf.interfaces import source  # noqa: E402

st.set_page_config(page_title="FinCF", layout="wide")
labeler = components.declare_component("labeler", path=str(Path(__file__).resolve().parent / "web"))
cfg = fincf.load_config()
corpus = source(cfg, "corpus")
arts = corpus.articles()
by_id = arts.set_index("id", drop=False)
gold = dict(zip(arts.id, arts.label)) if "label" in arts else {}
ss = st.session_state
for k, v in dict(current=None, history=[], skipped=set(), event=None, msg=None, seq=0, shown=[]).items():
    ss.setdefault(f"lab_{k}", v)
user = st.sidebar.text_input("Annotator", key="user").strip()


@st.cache_resource
def proposal_cache(key):
    """One cache per proposal setup (labels, patterns, layers, models): a config change starts a fresh one."""
    return session.ProposalCache(cfg)


pcache = proposal_cache(json.dumps({k: cfg.get(k) for k in ("labels", "patterns", "ner")}, sort_keys=True, default=str))


def go(current):
    """Switch the document; `seq` makes the page load it even if the same id comes back."""
    ss.lab_current, ss.lab_seq = current, ss.lab_seq + 1


def handle(ev):
    """One event from the labelling page (saved in session_state['labeler'] by the component)."""
    cur = ss.lab_current
    if ev["action"] == "save":
        try:
            rec = session.make_record(cfg, by_id.loc[ev["id"]].to_dict(), {**ev, "proposals": ss.lab_shown}, user)
        except (KeyError, ValueError) as e:
            ss.lab_msg = dict(text=f"not saved: {e}", error=True)
            return
        corpus.save_labels([rec], cfg["lexicon"])
        ss.lab_msg = dict(text=f"saved {ev['id']} ({len(rec['spans'])} spans)", error=False)
        ss.lab_history.append(dict(id=ev["id"], reopen=True))
        go(None)
    elif ev["action"] == "skip":
        ss.lab_skipped.add(ev["id"])
        ss.lab_history.append(cur)
        go(None)
    elif ev["action"] == "prev":
        if ss.lab_history:
            go(ss.lab_history.pop())
        else:
            ss.lab_msg = dict(text="no previous document in this session", error=True)


ev = ss.get("labeler")
if ev and ev.get("event") != ss.lab_event:
    ss.lab_event = ev["event"]
    handle(ev)

records = corpus.records()
labelled = {r["id"]: r for r in records}
lex = corpus.lexicon()
st.sidebar.caption(f"{len(labelled)} / {len(arts)} documents validated · lexicon {len(lex)} surfaces")


def label_tab():
    q = [i for i in session.queue_for(arts, cfg, user, records) if i not in ss.lab_skipped]
    c1, c2, c3 = st.columns([3, 1, 2], vertical_alignment="bottom")
    find = c1.text_input("Open a document (id or text)", placeholder="e.g. fpb_100 or Nokia", key="lab_find").strip()
    if find:
        hits = [find] if find in by_id.index else \
            arts[arts.text.str.contains(find, case=False, regex=False)].id.head(50).tolist()
        pick = c1.selectbox("Matches", hits, format_func=lambda i: f"{'✓ ' if i in labelled else ''}{i}: "
                            f"{by_id.loc[i, 'text'][:90]}", label_visibility="collapsed") if hits else None
        if pick and c2.button("Open", use_container_width=True):
            ss.lab_history.append(ss.lab_current)
            go(dict(id=pick, reopen=True))
    blind = c2.toggle("Blind", key="lab_blind", help="Hide model proposals (avoids anchoring; saved with the record)")
    c3.caption(f"{len(q)} in your queue · firm-stratified, cap {cfg['sampling']['per_permid_cap']} per permid"
               + (f" · agreement overlap {cfg['sampling']['overlap']:.0%}" if cfg["sampling"].get("overlap") else ""))

    if ss.lab_current is None and q:
        go(dict(id=q[0], reopen=False))
    cur = ss.lab_current
    args = dict(config=dict(labels=session.label_spec(cfg), layers=cfg["ner"]["layers"], can_save=bool(user),
                            snap_to_words=cfg.get("labeler", {}).get("snap_to_words", True),
                            low_confidence=cfg.get("labeler", {}).get("low_confidence", 0.6)),
                message=ss.lab_msg or (None if user else dict(text="enter your annotator name in the sidebar", error=True)))
    ss.lab_msg = None
    if cur is None:
        return labeler(**args, doc=None, empty="Queue empty: every firm has reached its cap (raise "
                       "sampling.per_permid_cap) or every document is validated.", key="labeler", default=None)

    a, rec = by_id.loc[cur["id"]], labelled.get(cur["id"])
    proposals, banner = [], []
    if cur["reopen"] and rec:
        start = "record"
        banner.append(f"Re-opened: validated by {rec.get('user')} on {pd.to_datetime(rec['ts'], unit='s'):%Y-%m-%d %H:%M}. "
                      "Saving adds a new version; earlier ones stay in labels.jsonl.")
    else:
        start = "blank" if blind else "proposals"
        if rec:
            banner.append("Already validated by another annotator: label it independently (agreement sample).")
        if not blind:
            proposals = pcache.get({a.id: a.text}, lex)[a.id]
            if a.id in pcache.errors:
                banner.append(f"Proposals unavailable ({pcache.errors[a.id]}): label from scratch.")
    ss.lab_shown = proposals
    k = q.index(a.id) + 1 if a.id in q else 0   # compute the next documents' proposals while this one is labelled
    if not blind:
        pcache.prefetch({i: by_id.loc[i, "text"] for i in q[k:k + cfg.get("labeler", {}).get("prefetch", 3)]}, lex)
    doc = dict(id=a.id, text=a.text, nonce=f"{a.id}|{start}|{ss.lab_seq}", start_from=start, proposals=proposals,
               record={k: rec.get(k) for k in ("spans", "flag", "note")} if start == "record" else None,
               banner=" ".join(banner), meta={c: v for c, v in a.items() if c not in ("id", "text", "label") and v != ""})
    labeler(**args, doc=doc, lexicon={m["text"]: m["label"] for m in spans.match_lexicon(a.text, lex)},
            key="labeler", default=None)


def progress_tab():
    if not records:
        return st.info("No validated documents yet.")
    rec = pd.DataFrame([dict(id=r["id"], user=r.get("user", ""), ts=pd.to_datetime(r["ts"], unit="s"),
                             seconds=r.get("seconds"), spans=len(r["spans"]), flag=r.get("flag", False),
                             start_from=r.get("start_from", "proposals" if r.get("proposals_shown") else "blank"))
                        for r in records])
    c = st.columns(4)
    c[0].metric("validated documents", len(labelled))
    c[1].metric("annotators", rec.user.nunique())
    c[2].metric("flagged (latest version)", sum(bool(r.get("flag")) for r in labelled.values()))
    c[3].metric("median seconds / document", f"{rec.seconds.median():.0f}" if rec.seconds.notna().any() else "–")

    st.subheader("Annotators")
    st.dataframe(rec.groupby("user").agg(records=("id", "size"), documents=("id", "nunique"),
                                         median_seconds=("seconds", "median"), spans_per_doc=("spans", "mean"),
                                         flagged=("flag", "sum"), blind_share=("start_from", lambda s: (s == "blank").mean()),
                                         last=("ts", "max")), use_container_width=True)

    st.subheader("Lexicon saturation")
    disc = spans.discovery(labelled.values(), cfg)
    if len(disc) > 5:
        st.caption("Share of new entity surfaces per validated document (rolling mean of 20). Near 0: the lexicon covers "
                   "the corpus, so counterfactual substitutes are representative.")
        st.line_chart(disc.rolling(20, min_periods=1).mean())

    st.subheader("Proposal quality (anchoring check)")
    pq = spans.proposal_quality(records, cfg)
    if pq.empty:
        st.caption("Available once documents are saved with proposals shown in the Label tab.")
    else:
        st.caption("Against the saved spans: precision = share of shown proposals kept unchanged, recall = share of saved "
                   "spans that were proposed. Unbiased model scores come from blind documents (notebooks/01, NER comparison).")
        st.dataframe(pq.round(3), use_container_width=True)

    st.subheader("Inter-annotator agreement")
    ag = spans.agreement(records, cfg["labels"])
    if ag.empty:
        st.caption("Set `sampling.overlap` (e.g. 0.1) in config.yaml: that share of validated documents is then served to "
                   "every other annotator, and the exact span + label F1 between annotators appears here.")
    else:
        st.dataframe(ag.round(3), use_container_width=True)

    flagged = [r for r in labelled.values() if r.get("flag")]
    if flagged:
        with st.expander(f"Flagged documents ({len(flagged)})"):
            st.dataframe(pd.DataFrame([dict(id=r["id"], user=r.get("user"), note=r.get("note", "")) for r in flagged]),
                         use_container_width=True)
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
        path = cfg["paths"]["results"] / "variants_app.jsonl"
        allrows.to_json(path, orient="records", lines=True, force_ascii=False)
        st.success(f"{len(allrows)} texts → {path}")


for tab, fn in zip(st.tabs(["Label", "Progress", "Counterfactuals"]), (label_tab, progress_tab, cf_tab)):
    with tab:
        fn()
