"""streamlit run labeler/app.py   (or: python run.py label)   —   Label · Progress · Treatments

Labels spans in MRN articles and links each mention to the firm it identifies (factset_identifier). The Label tab
embeds labeler/web (plain HTML/CSS/JS) as a Streamlit component: span editing and all shortcuts run in the browser;
Python gets one event per save / skip / previous and picks the next article (labeler/session.py). Records are
appended to `labeler.labels`; GLiNER is fine-tuned on them with `python run.py finetune`.
"""
import html
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]   # without `pip install -e .`
import session  # noqa: E402

import fincf  # noqa: E402
from fincf import counterfactuals as C  # noqa: E402
from fincf import spans  # noqa: E402
from fincf.linking import Index  # noqa: E402
from fincf.pipeline import NOT_TEXTS, Sample, local_time, pools  # noqa: E402

st.set_page_config(page_title="FinCF labels", layout="wide")
labeler = components.declare_component("labeler", path=str(Path(__file__).resolve().parent / "web"))
cfg = fincf.load_config()


@st.cache_resource
def setup():
    """The articles to label, the firms' entity lists (names, linking index); loaded once per server."""
    S = Sample(cfg, cfg["labeler"]["sample"])
    with st.spinner(f"reading the articles of sample {S.name} ..."):
        arts = spans.articles(S)
    E = S.entities() if S.available("entities") else None
    return S, arts, E, Index(E.L) if E is not None else None


S, arts, E, index = setup()
by_id = arts.set_index("article_id", drop=False)
store = spans.LabelStore(cfg)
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
    """Switch the article; `seq` makes the page load it even if the same id comes back."""
    ss.lab_current, ss.lab_seq = current, ss.lab_seq + 1


def handle(ev):
    cur = ss.lab_current
    if ev["action"] == "save":
        try:
            rec = session.make_record(cfg, by_id.loc[ev["id"]].to_dict(), {**ev, "proposals": ss.lab_shown}, user)
        except (KeyError, ValueError) as e:
            ss.lab_msg = dict(text=f"not saved: {e}", error=True)
            return
        store.save([rec])
        ss.lab_msg = dict(text=f"saved {ev['id']} ({len(rec['spans'])} spans, {sum(bool(s['firm']) for s in rec['spans'])} linked)", error=False)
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
            ss.lab_msg = dict(text="no previous article in this session", error=True)


ev = ss.get("labeler")
if ev and ev.get("event") != ss.lab_event:
    ss.lab_event = ev["event"]
    handle(ev)

records = store.records()
labelled = {r["article_id"]: r for r in records}
lex = store.lexicon()
ctx = dict(lex=lex, entities=E, index=index)
st.sidebar.caption(f"{len(labelled)} / {len(arts):,} articles validated · lexicon {len(lex)} surfaces · "
                   f"sample `{S.name}` · layers {' > '.join(cfg['ner']['layers'])}")


def doc_of(a):
    return dict(id=a.article_id, text=a.text, spans=a.spans, firms=list(a.firms))


def label_tab():
    q = [i for i in session.queue_for(arts, cfg, user, records) if i not in ss.lab_skipped]
    c1, c2, c3 = st.columns([3, 1, 2], vertical_alignment="bottom")
    find = c1.text_input("Open an article (id, text or firm)", placeholder="e.g. nL1N2X or Apple or AAPL-US", key="lab_find").strip()
    if find:
        hits = [find] if find in by_id.index else \
            arts[arts.text.str.contains(find, case=False, regex=False) | arts.firms.map(lambda f: find in f)].article_id.head(50).tolist()
        pick = c1.selectbox("Matches", hits, format_func=lambda i: f"{'✓ ' if i in labelled else ''}{i}: {by_id.loc[i, 'text'][:90]}",
                            label_visibility="collapsed") if hits else None
        if pick and c2.button("Open", use_container_width=True):
            ss.lab_history.append(ss.lab_current)
            go(dict(id=pick, reopen=True))
    blind = c2.toggle("Blind", key="lab_blind", help="Hide proposals (avoids anchoring; saved with the record)")
    c3.caption(f"{len(q):,} in your queue · firm-stratified, cap {cfg['labeler']['per_firm_cap']} per firm"
               + (f" · agreement overlap {cfg['labeler']['overlap']:.0%}" if cfg["labeler"].get("overlap") else ""))
    if ss.lab_current is None and q:
        go(dict(id=q[0], reopen=False))
    cur = ss.lab_current
    args = dict(config=dict(labels=session.label_spec(cfg), layers=cfg["ner"]["layers"], can_save=bool(user),
                            snap_to_words=cfg["labeler"].get("snap_to_words", True), low_confidence=cfg["labeler"].get("low_confidence", 0.6)),
                message=ss.lab_msg or (None if user else dict(text="enter your annotator name in the sidebar", error=True)))
    ss.lab_msg = None
    if cur is None:
        return labeler(**args, doc=None, empty="Queue empty: every firm has reached its cap (raise labeler.per_firm_cap) "
                       "or every article is validated.", key="labeler", default=None)
    a, rec = by_id.loc[cur["id"]], labelled.get(cur["id"])
    proposals, banner = [], []
    if cur["reopen"] and rec:
        start = "record"
        banner.append(f"Re-opened: validated by {rec.get('user')} on {pd.to_datetime(rec['ts'], unit='s'):%Y-%m-%d %H:%M}. "
                      "Saving adds a new version; earlier ones stay in the label file.")
    else:
        start = "blank" if blind else "proposals"
        if rec:
            banner.append("Already validated by another annotator: label it independently (agreement sample).")
        if not blind:
            proposals = pcache.get({a.article_id: doc_of(a)}, ctx)[a.article_id]
            if a.article_id in pcache.errors:
                banner.append(f"Proposals unavailable ({pcache.errors[a.article_id]}): label from scratch.")
    ss.lab_shown = proposals
    k = q.index(a.article_id) + 1 if a.article_id in q else 0   # the next articles' proposals while this one is labelled
    if not blind:
        pcache.prefetch({i: doc_of(by_id.loc[i]) for i in q[k:k + cfg["labeler"].get("prefetch", 3)]}, ctx)
    spans_now = rec["spans"] if start == "record" else proposals
    candidates = sorted(set(a.firms) | {s.get("firm") for s in spans_now if s.get("firm")}
                        | {f for s in spans_now if s["label"] in ("ORG", "RIC", "PERS") and index is not None
                           for f in index.candidates(s["text"], s["label"])[0]})
    names = {f: (E.name(f) if E is not None else None) or "" for f in a.firms}
    meta = {"published (New York)": f"{local_time([a.timestamp])[0]:%Y-%m-%d %H:%M}", **{f"firm {f}": n for f, n in names.items()}}
    doc = dict(id=a.article_id, text=a.text, nonce=f"{a.article_id}|{start}|{ss.lab_seq}", start_from=start, proposals=proposals,
               record={k: rec.get(k) for k in ("spans", "flag", "note")} if start == "record" else None,
               banner=" ".join(banner), meta=meta, firms=list(a.firms), candidates=candidates)
    labeler(**args, doc=doc, lexicon={m["text"]: m["label"] for m in spans.match_lexicon(a.text, lex)}, key="labeler", default=None)


def progress_tab():
    if not records:
        return st.info("No validated articles yet.")
    rec = pd.DataFrame([dict(article_id=r["article_id"], user=r.get("user", ""), ts=pd.to_datetime(r["ts"], unit="s"),
                             seconds=r.get("seconds"), spans=len(r["spans"]), linked=sum(bool(s.get("firm")) for s in r["spans"]),
                             flag=r.get("flag", False), start_from=r.get("start_from")) for r in records])
    c = st.columns(4)
    c[0].metric("validated articles", len(labelled))
    c[1].metric("annotators", rec.user.nunique())
    c[2].metric("flagged (latest version)", sum(bool(r.get("flag")) for r in labelled.values()))
    c[3].metric("median seconds / article", f"{rec.seconds.median():.0f}" if rec.seconds.notna().any() else "–")
    st.subheader("Annotators")
    st.dataframe(rec.groupby("user").agg(records=("article_id", "size"), articles=("article_id", "nunique"),
                                         median_seconds=("seconds", "median"), spans_per_article=("spans", "mean"),
                                         linked_per_article=("linked", "mean"), flagged=("flag", "sum"),
                                         blind_share=("start_from", lambda s: (s == "blank").mean()), last=("ts", "max")),
                 use_container_width=True)
    st.subheader("Proposals against what was saved")
    pq = spans.proposal_quality(records, cfg)
    if pq.empty:
        st.caption("Available once articles are saved with proposals shown.")
    else:
        st.caption("precision = share of shown proposals kept unchanged, recall = share of saved spans that were proposed "
                   "(anchoring inflates both: compare with blind articles; held-out evaluation: notebooks/03_entity_matching).")
        st.dataframe(pq.round(3), use_container_width=True)
    st.subheader("Inter-annotator agreement")
    ag = spans.agreement(records, cfg["labels"])
    if ag.empty:
        st.caption("Set `labeler.overlap` (e.g. 0.1): that share of validated articles is served to every other annotator.")
    else:
        st.dataframe(ag.round(3), use_container_width=True)
    disc = spans.discovery(labelled.values())
    if len(disc) > 5:
        st.subheader("New entities per validated article")
        st.line_chart(disc.rolling(20, min_periods=1).mean())
    flagged = [r for r in labelled.values() if r.get("flag")]
    if flagged:
        with st.expander(f"Flagged articles ({len(flagged)})"):
            st.dataframe(pd.DataFrame([dict(article_id=r["article_id"], user=r.get("user"), note=r.get("note", "")) for r in flagged]),
                         use_container_width=True)
    with st.expander(f"Lexicon ({len(lex)} surfaces)"):
        st.dataframe(pd.DataFrame(lex).T, use_container_width=True)


def treatments_tab():
    if not labelled or E is None:
        return st.info("Validate articles first (and configure data.entities).")
    aid = st.selectbox("Article", sorted(labelled))
    r = labelled[aid]
    firm = st.selectbox("Focal firm", r["firms"] or ["(none tagged)"])
    want = [t for t in S.wanted if t not in NOT_TEXTS]
    nbs, _, rnd = pools(S, pd.DataFrame({"article_id": [aid], "firm": [firm], "timestamp": [by_id.loc[aid, "timestamp"]]}), want)
    st.caption("The treatments of the pipeline built on the validated spans (the pipeline itself uses the GLiNER proposals).")
    for x in C.treat(r["text"], r["spans"], E.resolve(firm), nbs[0], set(r["firms"]), E, S.T, want, key=aid, random=rnd[0]):
        st.markdown(f"**{x['treatment']}{'' if x['k'] == 0 else ' #' + str(x['k'])}**{' · neighbour ' + x['neighbor'] if x['neighbor'] else ''}")
        st.text(x["text"][:3000])
        if x["edits"]:
            st.caption(" · ".join(f"{e['label']}: {html.escape(e['old'])} → {html.escape(e['new'])}" for e in x["edits"]))


for tab, fn in zip(st.tabs(["Label", "Progress", "Treatments"]), (label_tab, progress_tab, treatments_tab)):
    with tab:
        fn()
