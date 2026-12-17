"""Counterfactual texts and sentiment scores computed outside this pipeline, imported and transformed into a sample's
stored results (config `samples.<name>.precomputed`), so that every notebook and fincf.analysis read them as their own.
Each notebook calls `prepare` first (notebooks/00_precomputed checks the files in detail); a sample without
`precomputed` (the large run) computes the same stored results with `python run.py experiments` instead.

Your files:
  <counterfactuals>/<variant>/*.parquet   one row per article x firm x variant x draw: cf_row_id, article_id,
        factset_identifier, variant, cf_rank, replacement_factset_identifier, n_replacements, title, body, text, edits
        ({title, body, text: [{label, origin, old, new, old_start, old_end, new_start, new_end}]})
  <sentiment>/<family>/<variant>/*.parquet   one row per cf_row_id x field (title, body, text): q_negative, q_neutral,
        q_positive, scoring_status, ... (model.json beside them is shown, not used)
  config `precomputed.models.<family>`: cutoff (YYYY-MM-DD) and side: is (may have seen the events) | oos (trained
        before them); <base>_is and <base>_oos are twins

What they become (the format of fincf.analysis.FORMAT):
  articles  the news rows (samples.<name>.news) of the articles your counterfactuals cover: timestamps, text, n_firms
  texts     texts/<year>.parquet: treatment = `variants`[variant]; text and edits of `field`; neighbor = the
            replacement; k = the draw's place among its article x firm's draws by cf_rank (1, 2, ...; 0 for variants
            without draws); h = '<variant>:<cf_row_id>' (scores are joined by row, not by text: a scorer told its
            target firm may score one text differently for each firm of an article)
  scores    scores/<family>__<field>/<year>/part-00000.parquet: h and the class probabilities of the rows of `field`
  models    meta.json: per family its cutoff, side and twin
  events    computed from your returns at the articles' timestamps, as for any sample
"""
import json
import shutil
from collections import Counter
from contextlib import ExitStack

import numpy as np
import pandas as pd

import fincf
from fincf import store
from fincf.interfaces import file_id
from fincf.interfaces.models.base import CLASSES

CF = ["cf_row_id", "article_id", "factset_identifier", "variant", "cf_rank", "replacement_factset_identifier",
      "n_replacements", "title", "body", "text", "edits"]
SENT = ["cf_row_id", "article_id", "factset_identifier", "replacement_factset_identifier", "target_factset_identifier",
        "variant", "cf_rank", "field", "family", "revision", "target", "counterfactual_status", "n_replacements",
        "input_file", "input_batch", "field_sha256", "scoring_status", "label", "q_negative", "q_neutral", "q_positive",
        "log_q_negative", "log_q_neutral", "log_q_positive", "entropy_nats", "sentiment_score", "input_tokens",
        "text_tokens", "truncated"]
Q = ["q_negative", "q_neutral", "q_positive"]   # the order of CLASSES
VARIANTS = {"original": "original", "masked": "masked", "generic": "generic", "close": "cf_close", "far": "cf_far"}


def spec(S):
    """The sample's `precomputed` block with its defaults, paths resolved."""
    P = dict(S.P["precomputed"])
    P["counterfactuals"], P["sentiment"] = fincf.path(P["counterfactuals"]), fincf.path(P["sentiment"])
    P["field"], P["variants"] = P.get("field") or "title", P.get("variants") or dict(VARIANTS)
    P["status"], P["models"] = P.get("status"), P.get("models") or {}
    return P


def key(P, wanted):
    """What the imported texts depend on (Sample.key('treatments') of such a sample)."""
    return [file_id(P["counterfactuals"]), P["field"], {v: t for v, t in P["variants"].items() if t in wanted}]


def files(d):
    return sorted(d.rglob("*.parquet")) if d.exists() else []


def batches(d, columns, batch_size=50_000):
    """pyarrow record batches of every parquet file under d, with those of `columns` the file has."""
    import pyarrow.parquet as pq
    for f in files(d):
        pf = pq.ParquetFile(f)
        cols = [c for c in columns if c in pf.schema_arrow.names]
        yield from pf.iter_batches(batch_size, columns=cols)


def article_ids(P):
    """The articles your counterfactuals cover (those of the original variant, else of every variant): the sample."""
    ids = set()
    for v in [v for v in P["variants"] if v == "original"] or list(P["variants"]):
        for b in batches(P["counterfactuals"] / v, ["article_id"], 500_000):
            ids.update(map(str, b.column("article_id").to_pylist()))
    return sorted(ids)


def families(P):
    d = P["sentiment"]
    return sorted(x.name for x in d.iterdir() if x.is_dir() and next(x.rglob("*.parquet"), None)) if d.exists() else []   # one file suffices


def info(P, family):
    f = P["sentiment"] / family / "model.json"
    return json.loads(f.read_text()) if f.exists() else {}


def flat(x, path=""):
    """{'a.b': value} of a nested dict."""
    if isinstance(x, dict):
        return {k: v for kk, vv in x.items() for k, v in flat(vv, f"{path}.{kk}" if path else str(kk)).items()}
    return {path: x}


def cutoff(P, family):
    """The family's knowledge cutoff (YYYY-MM-DD) from config `precomputed.models.<family>.cutoff`, else None."""
    c = (P["models"].get(family) or {}).get("cutoff")
    return str(pd.Timestamp(str(c)).date()) if c else None


def sides(P, names):
    """{family: 'is' | 'oos' | None}: config `precomputed.models.<family>.side`, else the name's suffix _is / _oos."""
    return {f: (P["models"].get(f) or {}).get("side") or next((s for s in ("is", "oos") if f.endswith("_" + s)), None) for f in names}


def twins(P, names):
    """{family: (twin, side)}: families of the same base name (without _is / _oos), one on each side."""
    sd, base = sides(P, names), lambda f: f.rsplit("_", 1)[0] if f.endswith(("_is", "_oos")) else f
    return {f: (g, sd[f]) for f in names for g in names if g != f and base(f) == base(g) and {sd[f], sd[g]} == {"is", "oos"}}


def edits(col, field):
    """The edits of `field` per row as JSON lists, from a struct, map or JSON-string column."""
    import pyarrow as pa
    if pa.types.is_struct(col.type):
        rows = col.field(field).to_pylist() if col.type.get_field_index(field) >= 0 else [None] * len(col)
    else:
        rows = []
        for x in col.to_pylist():
            x = json.loads(x) if isinstance(x, str) else dict(x) if isinstance(x, list) else x or {}
            rows.append(x.get(field) if isinstance(x, dict) else None)
    return [json.dumps(r or [], default=str) for r in rows]


def _str(s):
    return s.map(lambda v: str(v) if v is not None and v == v else None)


def _draws(d):
    """cf_row_id -> the draw's place (1, 2, ...) among the rows of its article x firm, by cf_rank."""
    I = pd.concat([b.to_pandas() for b in batches(d, ["cf_row_id", "article_id", "factset_identifier", "cf_rank"])], ignore_index=True)
    I["cf_rank"] = pd.to_numeric(I.cf_rank, errors="coerce")
    I = I.sort_values(["article_id", "factset_identifier", "cf_rank"], kind="stable")
    k = pd.Series(I.groupby(["article_id", "factset_identifier"]).cumcount().values + 1, index=I.cf_row_id.astype(str).values)
    return k[~k.index.duplicated()]


def prepare(S):
    """Import and transform the sample's precomputed files into its stored results (stages articles, treatments,
    events and scores of fincf.pipeline; no model is loaded). Stored with their inputs' key, so a rerun only checks
    that they are current; changed files or settings are imported again."""
    from fincf.pipeline import run
    return run(S.cfg, S.name, S.quick, models=[], stages=["articles", "treatments", "events", "scores"])


def mapping(S):
    """Your files -> the stored results the notebooks read, as a table."""
    P, f = spec(S), spec(S)["field"]
    rows = [("articles", f"news rows ({S.P['news']}) of the articles your counterfactuals cover", "timestamp, text, n_firms from the news file"),
            ("texts.treatment", "counterfactual folder <variant>", ", ".join(f"{v} -> {t}" for v, t in P["variants"].items() if t in S.wanted)),
            ("texts.text, texts.edits", f"`{f}` and edits.{f}", "precomputed.field (title | body | text)"),
            ("texts.k", "cf_rank", "numbered 1, 2, ... within an article x firm; 0 for variants without draws"),
            ("texts.neighbor", "replacement_factset_identifier", ""),
            ("texts.h", "<variant>:<cf_row_id>", "scores are joined by row"),
            ("scores (one model per family)", f"<family>/<variant>: q_negative, q_neutral, q_positive of the rows with field = {f}",
             "rows with non-finite probabilities dropped" + (f"; scoring_status in {P['status']}" if P["status"] else "")),
            ("models: cutoff, side, twin", "config precomputed.models", "twins: <base>_is (trained after the events) and <base>_oos (before)"),
            ("events", "your returns (data.returns)", "computed at the articles' timestamps, as for any sample")]
    return pd.DataFrame(rows, columns=["stored result", "from your files", "how"]).set_index("stored result")


def texts(S, force=False):
    """Stage `treatments` of a sample with precomputed counterfactuals: texts/<year>.parquet from them (the article x
    firm rows of the sample's news only)."""
    from fincf.pipeline import TEXTS
    P, k, years = spec(S), S.key("treatments"), S.years()
    if not force and all(store.fresh(S.path("texts", y), k) for y in years):
        return
    A = S.read("articles", columns=["article_id", "firm", "timestamp"])
    year = A.drop_duplicates("article_id").set_index("article_id").timestamp.dt.year
    inside = pd.Index(A.article_id + "|" + A.firm)
    stats = {}
    with ExitStack() as stack:
        W = {y: stack.enter_context(store.Writer(S.path("texts", y), TEXTS, k)) for y in years}
        for v, t in P["variants"].items():
            if t not in S.wanted:
                continue
            d, n = P["counterfactuals"] / v, Counter()
            draw = _draws(d) if t.startswith("cf_") else None
            for b in batches(d, ["cf_row_id", "article_id", "factset_identifier", "replacement_factset_identifier", P["field"], "edits"]):
                ids = b.select([c for c in b.schema.names if c not in (P["field"], "edits")]).to_pandas()
                row = ids.cf_row_id.astype(str)
                x = pd.DataFrame({"article_id": ids.article_id.astype(str).values, "firm": ids.factset_identifier.astype(str).values,
                                  "neighborhood": pd.Series(pd.NaT, index=ids.index, dtype="datetime64[ns]").values, "treatment": t,
                                  "k": draw.reindex(row).fillna(1).astype(int).values if draw is not None else 0,
                                  "text": pd.Series(b.column(P["field"]).to_pylist(), dtype=object).fillna("").astype(str).values,
                                  "edits": edits(b.column("edits"), P["field"]) if "edits" in b.schema.names else "[]",
                                  "neighbor": _str(ids.replacement_factset_identifier).values if "replacement_factset_identifier" in ids else None,
                                  "h": (v + ":" + row).values})
                ok = (x.article_id + "|" + x.firm).isin(inside).values
                n.update(rows=len(x), outside_sample=int((~ok).sum()), empty_text=int((x.text[ok].str.strip() == "").sum()))
                x = x[ok]
                for y, g in x.groupby(year.reindex(x.article_id).values):
                    W[int(y)].write(g[TEXTS.names])
            stats[v] = dict(treatment=t, **n)
            print(f"  imported {v} -> {t}: {n['rows'] - n['outside_sample']:,} rows ({n['outside_sample']:,} without a news row)", flush=True)
    store.save_json(S.out / "texts" / "_precomputed.json", {"field": P["field"], "variants": stats}, k)


def scores(S, force=False):
    """Stage `scores` of a sample with precomputed scores: every family's class probabilities of the imported texts
    (their `field`; `status`: scoring_status values kept, null: all with finite probabilities), and its meta.json entry."""
    P, kt = spec(S), S.key("treatments")
    names = families(P)
    sd, tw, hy = sides(P, names), twins(P, names), None
    meta = store.read_json(S.out / "meta.json")
    models = meta.get("models", {})
    for fam in names:
        name, n = f"{fam}__{P['field']}", Counter()
        d, k = S.out / "scores" / name, store.key(kt, file_id(P["sentiment"] / fam), P["field"], P["status"])
        if force or not store.fresh(d / "_done.json", k):
            if hy is None:   # text key -> year of the imported texts
                hy = pd.concat([pd.read_parquet(S.path("texts", y), columns=["h"]).assign(year=y) for y in S.years()])
                hy = hy.drop_duplicates("h").set_index("h").year
            shutil.rmtree(d, ignore_errors=True)
            parts, revisions = [], set()
            for v, t in P["variants"].items():
                if t not in S.wanted:
                    continue
                for b in batches(P["sentiment"] / fam / v, ["cf_row_id", "field", "scoring_status", "revision", *Q]):
                    x = b.to_pandas()
                    x = x[x.field.astype(str) == P["field"]]
                    revisions |= set(x.revision.dropna().astype(str)) if "revision" in x else set()
                    kept = x.scoring_status.isin(P["status"]).values if P["status"] is not None and "scoring_status" in x else np.ones(len(x), bool)
                    fin = np.isfinite(x[Q].to_numpy(float)).all(1)
                    n.update(rows=len(x), status_dropped=int((~kept).sum()), not_finite=int((kept & ~fin).sum()))
                    x = x[kept & fin]
                    parts.append(pd.DataFrame({"h": (v + ":" + x.cf_row_id.astype(str)).values,
                                               **{c: x[q].to_numpy(float) for c, q in zip(CLASSES, Q)}}))
            X = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["h", *CLASSES])
            n["duplicates"] = int(X.h.duplicated().sum())
            X = X.drop_duplicates("h")
            X["year"] = hy.reindex(X.h).values
            n.update(outside_texts=int(X.year.isna().sum()), texts=int(X.year.notna().sum()), texts_without_score=int((~hy.index.isin(X.h)).sum()))
            for y, g in X.dropna(subset=["year"]).groupby("year"):
                store.write(g[["h", *CLASSES]], d / str(int(y)) / "part-00000.parquet")
            store.save_json(d / "_done.json", dict(n, revisions=sorted(revisions)), k)
            print(f"  {fam}: {n['texts']:,} texts scored ({n['texts_without_score']:,} without a score)", flush=True)
        models[fam] = dict(family=fam.rsplit("_", 1)[0] if fam in tw else fam, params=None, kind="precomputed", cutoff=cutoff(P, fam),
                           side=sd[fam], twin=tw.get(fam, (None,))[0], field=P["field"], scores=name, context=None,
                           revision=", ".join(store.read_json(d / "_done.json").get("revisions", [])) or None, info=info(P, fam))
    meta["models"] = models
    store.save_json(S.out / "meta.json", {k: v for k, v in meta.items() if k != "key"})
