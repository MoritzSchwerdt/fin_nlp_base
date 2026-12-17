"""Compute stage (`python run.py experiments --sample NAME`): everything one sample needs from data and models,
partitioned by year and stored under the sample's `out` folder. A rerun computes only what is missing or was
computed from other inputs or settings (fincf.store); an interrupted run resumes.

  articles/<year>.parquet      the sample's news rows with their GLiNER spans, offsets checked against the text
  texts/<year>.parquet         the treatments of every article x firm (fincf.counterfactuals): text, hash h, edits,
                               neighbour
  texts/calibration.parquet    if `cal` is a treatment: every firm written into host articles (fincf.calibration)
  neutering/<year>.parquet     entity neutering of every article x firm, if `en` is a treatment: text, rounds, LLM
                               calls and tokens, seconds; neutering_log/: every masking / paraphrasing step
  events/<year>.parquet        day 0, day 1 and the cumulative abnormal (ab_*) and excess (ex_*) returns over the
                               event windows
  embeddings/<year>.npz        article embeddings (staleness encoder)
  staleness/<year>.parquet     per article x firm: the highest cosine similarity (centred embeddings) with the firm's
                               articles of the previous `staleness.days` days, and how many there were
  scores/<model>__<fingerprint>/<year>/part-*.parquet   class probabilities per distinct text (h); a text scored for
                               another sample with the same model and settings is copied, not recomputed
                               (<year> = calibration: the calibration texts)
  identification/<llm>.parquet whether an LLM names the firm from each treatment of a sample of article x firm rows
  diagnostics/rows.parquet, diagnostics/<encoder>.npz   embeddings of each treatment of a sample of rows
  cost.json, meta.json         seconds per article for every treatment and model; the design, inputs and models

Stages: articles -> treatments -> calibration -> neutering -> events -> staleness -> scores -> identification ->
diagnostics; each
reads only the stored outputs of earlier stages. The results stage (fincf.analysis, notebooks) never loads a model.
"""
import copy
import json
import shutil
import time
import zlib

import numpy as np
import pandas as pd

import fincf
from fincf import counterfactuals as C
from fincf import events as V
from fincf import precomputed as PC
from fincf import store
from fincf.interfaces import file_id, source
from fincf.interfaces.models.base import CLASSES, _key

STAGES = ["articles", "treatments", "calibration", "neutering", "events", "staleness", "scores", "identification", "diagnostics"]
NOT_TEXTS = ("en", "cal")   # treatments not made by fincf.counterfactuals.treat (an LLM's rewrite; a score correction)


def _texts_schema():
    import pyarrow as pa
    s = pa.string()
    return pa.schema([("article_id", s), ("firm", s), ("neighborhood", pa.timestamp("ns")), ("treatment", s), ("k", pa.int64()),
                      ("text", s), ("edits", s), ("neighbor", s), ("h", s)])


TEXTS = _texts_schema()


class Sample:
    """A sample's design (config `samples.<name>`, with the `quick` block over it in a quick run) and its outputs."""

    def __init__(self, cfg, name, quick=False):
        if name not in cfg["samples"]:
            raise KeyError(f"unknown sample {name!r}; config `samples` has {list(cfg['samples'])}")
        self.cfg, self.name, self.quick = cfg, name, quick
        q = cfg.get("quick", {}) if quick else {}
        self.P = copy.deepcopy(cfg["samples"][name])
        self.T = {**cfg["treatments"], **{k: q[k] for k in ("k",) if k in q}}
        self.N = {**cfg.get("neutering", {}), **q.get("neutering", {})}
        self.I = {**cfg.get("identification", {}), **q.get("identification", {})}
        self.D = {**cfg.get("diagnostics", {}), **q.get("diagnostics", {})}
        self.Cal = {**cfg.get("calibration", {}), **q.get("calibration", {})}
        self.out = fincf.path(self.P["out"]) / ("quick" if quick else "")
        self.wanted = list(self.P["treatments"])
        self._src = {}

    def source(self, role):
        if role not in self._src:
            news = self.P.get("news")
            self._src[role] = source(self.cfg, "news", **({"path": news} if isinstance(news, str) else news or {})) \
                if role == "news" else source(self.cfg, role)
        return self._src[role]

    def available(self, role):
        s = self.source(role)
        return s is not None and s.available()

    def key(self, stage):
        fp = lambda role: self.source(role).fingerprint() if self.available(role) else None
        q = self.cfg.get("quick", {}) if self.quick else {}
        art = store.key("articles", fp("news"), fp("proposals"), q.get("articles"), q.get("seed"),
                        *([file_id(PC.spec(self)["counterfactuals"])] if self.P.get("precomputed") else []))
        return {"articles": lambda: art,
                "treatments": lambda: store.key(art, *(PC.key(PC.spec(self), self.wanted) if self.P.get("precomputed") else
                                                       (fp("entities"), fp("neighbors"), self.T, [t for t in self.wanted if t not in NOT_TEXTS]))),
                "calibration": lambda: store.key(art, fp("entities"), self.Cal),
                "neutering": lambda: store.key(art, fp("entities"), fp("sectors"), self.N),
                "events": lambda: store.key(art, fp("returns"), self.cfg["event_study"]["windows"]),
                "staleness": lambda: store.key(art, self.cfg["staleness"]["encoder"], self.cfg["staleness"]["days"], "centred"),
                "identification": lambda: store.key(self.key("treatments"), self.key("neutering"), self.I.get("n"), self.I.get("seed", 0)),
                "diagnostics": lambda: store.key(self.key("treatments"), self.key("neutering"), self.D),
                }[stage]()

    def path(self, stage, year):
        return self.out / stage / f"{year}.parquet"

    def text_parts(self):
        """The parts of the texts to score: the years, and `calibration` where its texts exist."""
        return self.years() + (["calibration"] if "cal" in self.wanted and self.path("texts", "calibration").exists() else [])

    def years(self):
        done = store.read_json(self.out / "articles" / "_done.json")
        if not done:
            raise FileNotFoundError(f"{self.out}: no articles yet; run the stage `articles` first")
        return done["years"]

    def read(self, stage, years=None, columns=None):
        parts = [self.path(stage, y) for y in (self.years() if years is None else years)]
        parts = [p for p in parts if p.exists()]
        if not parts:
            raise FileNotFoundError(f"{self.out / stage}: nothing stored; run the stage `{stage}`")
        if columns is not None:   # optional columns (permid, title ...) may be absent from the input
            import pyarrow.parquet as pq
            columns = [c for c in columns if c in pq.read_schema(parts[0]).names]
        return pd.concat([pd.read_parquet(p, columns=columns) for p in parts], ignore_index=True)

    def texts(self, year, columns=("article_id", "firm", "treatment", "k", "h", "text")):
        """The texts of a year: the span-based treatments, plus entity neutering's where it was run."""
        T = pd.read_parquet(self.path("texts", year), columns=list(columns))
        if "en" in self.wanted and self.path("neutering", year).exists():
            N = pd.read_parquet(self.path("neutering", year), columns=["article_id", "firm", "neutered"])
            N = N.rename(columns={"neutered": "text"}).assign(treatment="en", k=0)
            N["h"] = N.text.map(_key)
            T = pd.concat([T, N[list(columns)]], ignore_index=True)
        return T

    def iter_texts(self, year, columns=("h", "text"), batch_size=20_000):
        """`texts` of a year in batches (bounded memory)."""
        import pyarrow.parquet as pq
        for b in pq.ParquetFile(self.path("texts", year)).iter_batches(batch_size, columns=[c for c in columns if c != "h"] + ["h"]):
            yield b.to_pandas()
        if "en" in self.wanted and self.path("neutering", year).exists():
            yield self.texts(year, ("article_id", "firm", "treatment", "k", "h", "text")).query("treatment == 'en'")[list(columns)]

    def entities(self):
        if not hasattr(self, "_E"):
            self._E = C.Entities(self.source("entities").load(), self.T.get("max_firms", 3), self.T.get("short_forms", False))
        return self._E

    def cost(self, **parts):
        f = self.out / "cost.json"
        c = store.read_json(f)
        for k, v in parts.items():
            c[k] = {**c.get(k, {}), **v}
        store.save_json(f, {k: v for k, v in c.items() if k != "key"})


def local_time(ts):
    """UTC timestamps -> US-Eastern wall-clock time (tz-naive)."""
    return pd.to_datetime(pd.Series(np.asarray(ts)), utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)


# ---------------------------------------------------------------- stages
def articles(S, force=False):
    """The sample's news rows (a random subset of articles in a quick run), split by year, with their spans. A sample
    with `precomputed` counterfactuals: the articles they cover."""
    done, k = S.out / "articles" / "_done.json", S.key("articles")
    if not force and store.fresh(done, k):
        return
    news, props = S.source("news"), S.source("proposals")
    ids = np.asarray(PC.article_ids(PC.spec(S))) if S.P.get("precomputed") else None
    if S.quick:
        q = S.cfg["quick"]
        every = ids if ids is not None else pd.concat([b.article_id for b in news.batches(["article_id"])]).unique()
        ids = np.random.default_rng(q.get("seed", 0)).choice(np.sort(every), min(q["articles"], len(every)), replace=False)
    tmp = S.out / "articles" / "_split"
    shutil.rmtree(tmp, ignore_errors=True)
    for i, b in enumerate(news.batches(ids=ids)):
        b = b.dropna(subset=["timestamp"]).assign(text=lambda x: x.text.fillna("").astype(str))
        for y, g in b.groupby(b.timestamp.dt.year):
            store.write(g, tmp / str(y) / f"{i:06d}.parquet")
    stats = {}
    for d in sorted(tmp.iterdir(), key=lambda p: int(p.name)):
        y = int(d.name)
        A = pd.concat([pd.read_parquet(f) for f in sorted(d.glob("*.parquet"))], ignore_index=True)
        A = A.drop_duplicates(["article_id", "firm"]).sort_values(["timestamp", "article_id", "firm"], kind="stable")
        raw = props.load(ids=A.article_id.unique()) if props is not None and props.available() else {}
        spans, moved, dropped = {}, 0, 0
        for a, t in A.drop_duplicates("article_id")[["article_id", "text"]].itertuples(index=False):
            sp, mv, dr = C.align_spans(t, raw.get(a, []))
            spans[a], moved, dropped = json.dumps(sp), moved + mv, dropped + dr
        A["spans"], A["has_spans"] = A.article_id.map(spans), A.article_id.isin(raw)
        store.write(A, S.path("articles", y), k)
        stats[y] = dict(rows=len(A), articles=int(A.article_id.nunique()), firms=int(A.firm.nunique()),
                        with_spans=int(A.drop_duplicates("article_id").has_spans.sum()), spans_moved=moved, spans_dropped=dropped)
        print(f"  articles {y}: {stats[y]}", flush=True)
    shutil.rmtree(tmp)
    store.save_json(done, {"years": sorted(stats), "stats": stats}, k)


def random_pool(universe, date, key, k):
    """Candidates of the random placebo for one article x firm: up to 20 k firms of the universe of the neighbourhood
    date (Neighbors.universe), in an order fixed by `key` (article|firm). None of the firm's neighbours is used."""
    u = universe.get(pd.Timestamp(date)) if universe is not None and date == date else None
    if u is None or not len(u):
        return ()
    return u[np.random.default_rng(zlib.crc32(key.encode())).choice(len(u), min(len(u), 20 * k), replace=False)]


def pools(S, A, wanted):
    """Per row of A: (neighbours by rank, neighbourhood date, random-placebo candidates)."""
    NB = S.source("neighbors")
    nbs, ndate = NB.lookup(A.firm.values, local_time(A.timestamp).values)
    cf = S.T["counterfactuals"]
    U = NB.universe() if any(C.cf_spec(cf[t])[1] == "random" for t in wanted if t in cf) else None
    rnd = [random_pool(U, d, f"{a}|{f}", S.T["k"]) for a, f, d in zip(A.article_id, A.firm, ndate)]
    return nbs, ndate, rnd


def treatments(S, force=False):
    """Masks and counterfactuals of every article x firm (fincf.counterfactuals.treat); a sample with `precomputed`
    counterfactuals imports them instead (fincf.precomputed)."""
    if S.P.get("precomputed"):
        return PC.texts(S, force)
    k, wanted = S.key("treatments"), [t for t in S.wanted if t not in NOT_TEXTS]
    todo = [y for y in S.years() if force or not store.fresh(S.path("texts", y), k)]
    if not todo:
        return
    E = S.entities()
    for y in todo:
        A = S.read("articles", [y])
        nbs, ndate, rnd = pools(S, A, wanted)
        tagged = A.groupby("article_id").firm.agg(set)
        rows, n, t0 = [], 0, time.time()
        with store.Writer(S.path("texts", y), TEXTS, k) as w:
            for i, (r, nb, nd, rn) in enumerate(zip(A.itertuples(index=False), nbs, ndate, rnd)):
                fk = E.resolve(r.firm, getattr(r, "permid", None))
                for x in C.treat(r.text, json.loads(r.spans), fk, nb, tagged[r.article_id] | {fk}, E, S.T, wanted, key=r.article_id, random=rn):
                    rows.append(dict(article_id=r.article_id, firm=r.firm, neighborhood=nd, **x))
                if len(rows) >= 100_000 or i == len(A) - 1:   # written in chunks: a year of full articles exceeds memory
                    T = pd.DataFrame(rows)
                    T["edits"], T["h"] = T.edits.map(json.dumps), T.text.map(_key)
                    w.write(T[TEXTS.names])
                    n, rows = n + len(T), []
        S.cost(treatments={str(y): dict(rows=len(A), seconds=time.time() - t0)})
        print(f"  texts {y}: {len(A):,} article x firm rows -> {n:,} texts in {time.time() - t0:.0f}s", flush=True)
    bench(S, A)


def bench(S, A, n=500):
    """Seconds per article x firm row of each span-based treatment alone (no model; CPU), on up to n rows."""
    E, A = S.entities(), A.head(n)
    wanted = [t for t in S.wanted if t not in NOT_TEXTS + ("original",)]
    nbs, _, rnd = pools(S, A, wanted)
    tagged, out = A.groupby("article_id").firm.agg(set), {}
    for t in wanted:
        t0 = time.time()
        for r, nb, rn in zip(A.itertuples(index=False), nbs, rnd):
            C.treat(r.text, json.loads(r.spans), r.firm, nb, tagged[r.article_id], E, S.T, [t], key=r.article_id, random=rn)
        out[t] = (time.time() - t0) / max(len(A), 1)
    S.cost(seconds_per_row=out)


def _cal_schema():
    import pyarrow as pa
    s, i = pa.string(), pa.int64()
    return pa.schema([("article_id", s), ("host_firm", s), ("firm", s), ("j", i), ("text", s), ("n_edits", i), ("h", s)])


def calibration(S, force=False):
    """The texts of the per-firm calibration (treatment `cal`; fincf.calibration): `calibration.hosts` random articles
    that tag one firm and name it, every firm of the sample written into `per_firm` of them. The stage `scores`
    scores them; the results stage fits the offsets."""
    if "cal" not in S.wanted:
        return
    from fincf import calibration as CAL
    f, k = S.path("texts", "calibration"), S.key("calibration")
    if not force and store.fresh(f, k):
        return
    E, P, t0 = S.entities(), S.Cal, time.time()
    labels = P.get("labels", ["ORG", "RIC", "PERS"])
    R = S.read("articles", columns=["article_id", "firm", "permid"])
    R["key"] = [E.resolve(a, b) for a, b in zip(R.firm, R.permid if "permid" in R else [None] * len(R))]
    single = R.groupby("article_id").firm.transform("size").values == 1
    cand = R[single & R.key.map(E.has).values].sample(frac=1, random_state=P.get("seed", 0))
    cand = cand.head(5 * P["hosts"]).set_index("article_id").key
    hosts = []
    for y in S.years() if len(cand) else ():
        A = pd.read_parquet(S.path("articles", y), columns=["article_id", "text", "spans"], filters=[("article_id", "in", list(cand.index))])
        for a, t, sp in A.itertuples(index=False):
            focal = [s for s in E.focal(cand[a], t, json.loads(sp)) if s["label"] in labels]
            if any(s["label"] == "ORG" for s in focal):
                hosts.append(dict(article_id=a, firm=cand[a], text=t, focal=focal, order=cand.index.get_loc(a)))
    H = pd.DataFrame(hosts).sort_values("order").head(P["hosts"]) if hosts else pd.DataFrame(columns=["article_id", "firm", "text", "focal"])
    firms = dict(R[R.key.map(E.has).values].drop_duplicates("firm")[["firm", "key"]].itertuples(index=False))
    n, rows, per = 0, [], {}
    with store.Writer(f, _cal_schema(), k) as w:
        for x in CAL.texts(H, firms, E, labels, P["per_firm"], P.get("seed", 0)):
            rows.append(x)
            per[x["firm"]] = x["j"]
            if len(rows) >= 50_000:
                w.write(pd.DataFrame(rows).assign(h=lambda d: d.text.map(_key)))
                n, rows = n + len(rows), []
        if rows:
            w.write(pd.DataFrame(rows).assign(h=lambda d: d.text.map(_key)))
            n += len(rows)
    short = sum(v < P["per_firm"] for v in per.values()) + len(firms) - len(per)
    S.cost(calibration=dict(hosts=len(H), firms=len(firms), texts=n, seconds=time.time() - t0, firms_short=short))
    print(f"  calibration: {len(H):,} hosts, {len(firms):,} firms -> {n:,} texts ({short:,} firms in fewer than "
          f"{P['per_firm']} hosts) in {time.time() - t0:.0f}s", flush=True)


def neutering(S, force=False):
    """Entity neutering (fincf.neutering) of every article x firm with the configured LLM."""
    if "en" not in S.wanted:
        return
    from fincf.interfaces.models.decoder import HFDecoder
    from fincf.neutering import neuter
    k, llm = S.key("neutering"), None
    sectors = S.source("sectors").load() if S.available("sectors") else pd.Series(dtype=str)
    for y in S.years():
        if not force and store.fresh(S.path("neutering", y), k):
            continue
        E = S.entities()
        A = S.read("articles", [y], ["article_id", "firm", "permid", "timestamp", "text"])
        fk = [E.resolve(f, p) for f, p in zip(A.firm, A.permid if "permid" in A else [None] * len(A))]
        docs = pd.DataFrame(dict(id=(A.article_id + "|" + A.firm).values, text=A.text.values,
                                 name=[E.name(f) or f for f in fk], ticker=[E.ticker(f) or f for f in fk],
                                 industry=[sectors.get(f, "") for f in A.firm], date=local_time(A.timestamp).dt.normalize().values))
        llm = llm or HFDecoder(S.N["llm"], S.cfg)
        res, log = neuter(llm, docs, S.N.get("max_rounds", 8), S.N.get("max_new_tokens", 4096))
        res = res.assign(article_id=A.article_id.values, firm=A.firm.values, seconds=res.attrs["seconds"] / max(len(res), 1))
        store.write(res, S.path("neutering", y), k)
        store.write(log.astype({c: str for c in log.columns if log[c].dtype == object}), S.path("neutering_log", y), k)
        S.cost(neutering={str(y): dict(rows=len(res), seconds=res.attrs["seconds"], calls=int(res.calls.sum()),
                                       prompt_tokens=int(res.prompt_tokens.sum()), new_tokens=int(res.new_tokens.sum()))})
        print(f"  neutering {y}: {len(res):,} rows, {res.attrs['seconds']:.0f}s, never neutered {(res['round'] < 0).mean():.1%}", flush=True)
    if llm is not None:
        llm.unload()


def events(S, force=False):
    """Day 0 of every article x firm and its cumulative returns over the event windows (fincf.events)."""
    k, R = S.key("events"), None
    for y in S.years():
        if not force and store.fresh(S.path("events", y), k):
            continue
        if R is None:
            ret = S.source("returns")
            R = {w: ret.load(w) for w in ("abnormal", "excess") if ret.available(w)}
            if "abnormal" not in R:
                raise FileNotFoundError("data.returns.abnormal is needed for the events")
        A = S.read("articles", [y], ["article_id", "firm", "timestamp"])
        cal = R["abnormal"].index
        pos = V.event_days(A.timestamp, cal)
        day = lambda p: np.where(p < len(cal), cal.values[np.minimum(p, len(cal) - 1)], np.datetime64("NaT"))
        ev = A[["article_id", "firm"]].assign(day0=day(pos), day1=day(pos + 1))   # day 1: the portfolio's holding day
        for w, Rw in R.items():
            W = V.windows(Rw, A.firm.values, V.event_days(A.timestamp, Rw.index), S.cfg["event_study"]["windows"])
            ev = ev.join(W.add_prefix({"abnormal": "ab_", "excess": "ex_"}[w]))
        store.write(ev, S.path("events", y), k)


def staleness(S, force=False):
    """Highest cosine similarity of each article x firm with the firm's articles of the previous `days` days. The
    embeddings are centred on the sample's mean embedding first: raw embeddings of BERT-type encoders share a large
    common direction (any two articles have a cosine of ~0.99), which would make every article look stale."""
    if not S.P.get("staleness"):
        return
    from fincf.interfaces.embeddings import embed
    St, k, years = S.cfg["staleness"], S.key("staleness"), S.years()
    todo = [y for y in years if force or not store.fresh(S.path("staleness", y), k)]
    if not todo:
        return
    ke = store.key(k, "embeddings")

    def raw(y):   # the year's article embeddings, stored
        f = S.out / "embeddings" / f"{y}.npz"
        if not store.fresh(f, ke):
            U = S.read("articles", [y], ["article_id", "text"]).drop_duplicates("article_id")
            store.save_npz(f, ke, ids=U.article_id.values.astype(str), X=embed(U.text.tolist(), St["encoder"]).astype(np.float16))
            print(f"  embedded {len(U):,} articles of {y}", flush=True)
        return f
    files = {y: raw(y) for y in years}
    total, n = 0.0, 0
    for f in files.values():
        with np.load(f) as z:
            total, n = total + z["X"].astype(np.float64).sum(0), n + len(z["X"])
    mu = total / n

    def unit(y):   # (article x firm rows, their centred unit-length embeddings)
        A = S.read("articles", [y], ["article_id", "firm", "timestamp"])
        with np.load(files[y]) as z:
            X = z["X"].astype(np.float32)[pd.Series(np.arange(len(z["ids"])), index=z["ids"])[A.article_id].values] - mu
        return A, (X / np.linalg.norm(X, axis=1, keepdims=True).clip(1e-12)).astype(np.float32)
    tail = lambda A, X: (A[(A.timestamp >= A.timestamp.max() - pd.Timedelta(days=St["days"])).values],
                         X[(A.timestamp >= A.timestamp.max() - pd.Timedelta(days=St["days"])).values])
    for i, y in enumerate(years):
        if y not in todo:
            continue
        A, X = unit(y)
        A0, X0 = tail(*unit(years[i - 1])) if i > 0 and years[i - 1] == y - 1 else (A.iloc[:0], X[:0])
        best, count = V.stale(np.r_[A0.firm.values, A.firm.values], np.r_[A0.timestamp.values, A.timestamp.values], np.vstack([X0, X]), St["days"])
        store.write(A[["article_id", "firm"]].assign(max_sim=best[len(A0):], n_prior=count[len(A0):]), S.path("staleness", y), k)
    fincf.free()


def score_dir(S, m):
    return S.out / "scores" / f"{m.name.replace('/', '__')}__{m.fingerprint()}"


def stored_scores(d, pattern="*/part-*.parquet", columns=None):
    """The probabilities stored in a model's score folder (all years; pattern 'part-*.parquet' for one year's)."""
    parts = sorted(d.glob(pattern)) if d.exists() else []
    return pd.concat([pd.read_parquet(p, columns=columns) for p in parts], ignore_index=True) if parts \
        else pd.DataFrame(columns=columns or ["h", *CLASSES])


def scores(S, models, force=False, chunk=20_000):
    """Class probabilities of every distinct text of the sample, per sentiment model, in parts of `chunk` texts. A text
    already scored by the same model with the same settings for another sample (or its quick run) is copied, not
    recomputed. A sample with `precomputed` scores imports them first (fincf.precomputed); `models` then score the same
    texts too."""
    if S.P.get("precomputed"):
        PC.scores(S, force)
    for m in models:
        d, t_all, n_all = score_dir(S, m), 0.0, 0
        if force:
            shutil.rmtree(d, ignore_errors=True)
        known = None
        for y in S.text_parts():
            yd = d / str(y)
            done = set(stored_scores(yd, "part-*.parquet", ["h"]).h)
            n, reused = len(list(yd.glob("part-*.parquet"))) if yd.exists() else 0, 0
            for U in S.iter_texts(y, ("h", "text"), chunk):
                U = U.drop_duplicates("h")
                U = U[~U.h.isin(done)]
                if not len(U):
                    continue
                if known is None:
                    others = {Sample(S.cfg, s, q).out / "scores" / d.name for s in S.cfg["samples"] for q in (False, True)} - {d}
                    known = [k for k in (stored_scores(o) for o in sorted(others)) if len(k)]
                    known = pd.concat(known, ignore_index=True).drop_duplicates("h").set_index("h") if known else stored_scores(d).set_index("h")
                old = U.h.isin(known.index).values
                new = pd.DataFrame({"h": U.h.values[~old]})
                if (~old).any():
                    t0 = time.time()
                    p = m.compute(U.text.values[~old].tolist())
                    t_all, n_all = t_all + time.time() - t0, n_all + len(new)
                    new = new.assign(**{c: p[:, j] for j, c in enumerate(CLASSES)})
                part = pd.concat([x for x in (known.loc[U.h.values[old]].reset_index(), new) if len(x)], ignore_index=True)
                store.write(part[["h", *CLASSES]], yd / f"part-{n:05d}.parquet")
                done |= set(part.h)
                n, reused = n + 1, reused + int(old.sum())
                print(f"  {m.name} {y}: {len(done):,} texts stored ({reused:,} copied from other samples)", flush=True)
        if n_all:
            S.cost(scoring={m.name: dict(texts=n_all, seconds=t_all, params=m.params)})
        m.unload()
        fincf.free()


def _rows(S, n, seed):
    """A random sample of n article x firm rows (all years) with each treatment's text (counterfactuals: draw 1)."""
    T = pd.concat([S.texts(y, ("article_id", "firm", "treatment", "k", "text")) for y in S.years()], ignore_index=True)
    T = T[T.k <= 1]
    keys = T[["article_id", "firm"]].drop_duplicates()
    keys = keys.sample(min(n, len(keys)), random_state=seed)
    return T.merge(keys, on=["article_id", "firm"]).sort_values(["article_id", "firm", "treatment"]).reset_index(drop=True)


def identification(S, force=False):
    """Whether an LLM names the firm (or the date) from each treatment's text: neutering's identification call and
    rule (fincf.neutering.identify), on `identification.n` rows, with each LLM of `identification.llms` (default:
    the neutering LLM)."""
    if not S.P.get("identification"):
        return
    from fincf.interfaces.models.decoder import HFDecoder
    from fincf.neutering import identify
    k, R = S.key("identification"), None
    for spec in S.I.get("llms") or [S.N["llm"]]:
        f = S.out / "identification" / f"{spec['model'].replace('/', '__')}.parquet"
        if not force and store.fresh(f, k):
            continue
        if R is None:
            R = _rows(S, S.I["n"], S.I.get("seed", 0))
            A = pd.concat([S.read("articles", [y], ["article_id", "firm", "permid", "timestamp"]) for y in S.years()])
            R = R.merge(A, on=["article_id", "firm"], how="left")
            E = S.entities()
            fk = [E.resolve(f, p) for f, p in zip(R.firm, R.permid if "permid" in R else [None] * len(R))]
            firms = [dict(name=E.name(f) or f, date=d) for f, d in zip(fk, local_time(R.timestamp).dt.normalize())]
        llm = HFDecoder(spec, S.cfg)
        out = identify(llm, R.text.tolist(), firms)
        llm.unload()
        store.write(pd.concat([R[["article_id", "firm", "treatment"]], out], axis=1), f, k)
        print(f"  identification by {spec['model']}: {out.identified.mean():.1%} of {len(out):,} texts", flush=True)


def diagnostics(S, force=False):
    """Embeddings (`diagnostics.encoder`) of each treatment of `diagnostics.n` rows: distortion probes and the
    sector probe of the results stage."""
    if not S.P.get("diagnostics"):
        return
    from fincf.interfaces.embeddings import as_spec, embed
    k, spec = S.key("diagnostics"), as_spec(S.D["encoder"])
    f = S.out / "diagnostics" / f"{spec['model'].replace('/', '__')}.npz"
    if not force and store.fresh(f, k):
        return
    R = _rows(S, S.D["n"], S.D.get("seed", 0))
    store.write(R.drop(columns="text"), S.out / "diagnostics" / "rows.parquet", k)
    store.save_npz(f, k, X=embed(R.text.tolist(), spec).astype(np.float16))
    fincf.free()


def run(cfg, sample, quick=False, models=None, max_params=None, stages=None, force=()):
    """Every stage of `sample` (or `stages`); `force`: stages to recompute although stored; `models`: names of the
    sentiment models (default: the sample's `models`, else every enabled one)."""
    from fincf.interfaces import models as M
    S = Sample(cfg, sample, quick)
    names = models if models is not None else S.P.get("models")
    ms = M.load(cfg, names, max_params) if names is None or len(names) else []   # `models: []`: none
    for st in stages or STAGES:
        if st not in STAGES:
            raise ValueError(f"unknown stage {st!r}; stages: {STAGES}")
        t0 = time.time()
        print(f"== {sample}{' (quick)' if quick else ''}: {st}", flush=True)
        scores(S, ms, st in force) if st == "scores" else globals()[st](S, st in force)
        print(f"== {st} done in {time.time() - t0:.0f}s", flush=True)
    meta = store.read_json(S.out / "meta.json")
    meta.update(sample=sample, quick=quick, treatments=S.wanted, design={"treatments": S.T, "neutering": S.N,
                "identification": S.I, "diagnostics": S.D, "calibration": S.Cal, "event_study": cfg["event_study"],
                "staleness": cfg["staleness"]},
                inputs={r: S.source(r).fingerprint() if S.available(r) else None
                        for r in ("news", "proposals", "entities", "neighbors", "sectors", "returns", "factors")},
                written=time.strftime("%Y-%m-%d %H:%M:%S"))
    if stages is None or "scores" in stages:   # the models scored so far, by name (a rerun with other models adds them)
        old = meta.get("models", {})   # context: tokens the model read (known once it was loaded)
        meta["models"] = {**old, **{m.name: dict(family=m.family, params=m.params, kind=m.kind,
                          cutoff=str(m.cutoff) if m.cutoff else None, revision=m.spec.get("revision"), scores=score_dir(S, m).name,
                          context=getattr(m, "context", None) or old.get(m.name, {}).get("context")) for m in ms}}
    store.save_json(S.out / "meta.json", {k: v for k, v in meta.items() if k != "key"})
    return S
