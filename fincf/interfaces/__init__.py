"""Every input behind a small interface with a column contract, so other files need a config change, not new code.
config.yaml `data:` describes each input: `path` (parquet file or folder; csv and jsonl work for small files),
`columns` ({ours: yours}) where your column names differ, `kind` (default `file`, or `package.module:Class` for your
own reader). Other keys of the entry go to the class.

| role       | class (module)            | one row per                                    | needed by                    |
|------------|---------------------------|------------------------------------------------|------------------------------|
| news       | News (news.py)            | article x tagged firm (Reuters MRN)            | everything                   |
| proposals  | Proposals (entities.py)   | article: GLiNER spans                          | masks, counterfactuals       |
| entities   | EntityLists (entities.py) | firm: its names, RICs, places, persons         | counterfactuals              |
| neighbors  | Neighbors (entities.py)   | firm x date x neighbour (rank 1 = closest)     | counterfactuals              |
| sectors    | Sectors (entities.py)     | firm: sector (optional)                        | sector diagnostics           |
| returns    | WideReturns (returns.py)  | trading day x firm (abnormal, excess; wide)    | event study, portfolios      |
| factors    | Factors (returns.py)      | trading day: FF5 + momentum (optional)         | portfolio alphas             |

Sentiment models and text encoders have their own registries (interfaces/models, interfaces/embeddings).
"""
from importlib import import_module

import pandas as pd

import fincf

REGISTRY = {}


class Table:
    """Base of the tabular inputs. `COLUMNS` (our name -> meaning) is the contract, `DEFAULT` the column names of
    the files this study was written for ({ours: theirs}), overridden by the config's `columns`."""
    role, COLUMNS, DEFAULT = "", {}, {}

    def __init__(self, path=None, columns=None):
        self.path, self.columns = (fincf.path(path) if path else None), {**self.DEFAULT, **(columns or {})}

    def available(self):
        return self.path is not None and self.path.exists()

    def fingerprint(self):
        """Name and size of the input: a changed input invalidates what was computed from it (fincf.store)."""
        return file_id(self.path)

    def load(self, **kw):
        if not self.available():
            raise FileNotFoundError(f"data.{self.role}: no file at {self.path} (config.yaml `data.{self.role}.path`)")
        return self.check(read_table(self.path, self.columns, **kw))

    def check(self, df):
        missing = [c for c in self.COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"data.{self.role} ({type(self).__name__}): missing columns "
                             + "; ".join(f"{c} ({self.COLUMNS[c]})" for c in missing)
                             + f". Found {list(df.columns)[:20]}; map yours with `columns` ({{ours: yours}}).")
        return df


def file_id(p):
    """[name, total size in bytes] of a file or folder (None if absent): survives copying the data to another machine."""
    if p is None or not p.exists():
        return None
    files = [p] if p.is_file() else sorted(f for f in p.rglob("*") if f.is_file())
    return [p.name, sum(f.stat().st_size for f in files)]


def parquet_names(path):
    import pyarrow.dataset as ds
    return ds.dataset(fincf.path(path), format="parquet").schema.names


def read_table(path, columns=None, select=None):
    """A csv (all columns as strings), jsonl or parquet file / folder with `columns` ({ours: yours}) renamed to ours.
    `select`: the columns to read, in our names (those absent from the file are skipped)."""
    p, ren = fincf.path(path), dict(columns or {})
    if p.suffix in (".jsonl", ".json"):
        df = pd.read_json(p, lines=p.suffix == ".jsonl")
    elif p.suffix == ".csv":
        df = pd.read_csv(p, dtype=str, keep_default_na=False)
    else:
        cols = None
        if select is not None:
            have = set(parquet_names(p))
            cols = [ren.get(c, c) for c in select if ren.get(c, c) in have]
        df = pd.read_parquet(p, columns=cols)
    df = df.rename(columns={v: k for k, v in ren.items()})
    return df[[c for c in select if c in df.columns]] if select is not None else df


def batches(path, columns=None, select=None, ids=None, id_column="article_id", batch_size=50_000):
    """DataFrames of up to `batch_size` rows of a parquet file / folder, columns renamed to ours ({ours: yours}),
    restricted to the columns `select` (ours; absent ones skipped) and to the rows whose `id_column` is in `ids`.
    Reads one batch at a time, so the file may be larger than memory. csv / jsonl files are read whole."""
    import pyarrow as pa
    import pyarrow.dataset as ds
    p, ren = fincf.path(path), dict(columns or {})
    if p.suffix in (".csv", ".jsonl", ".json"):
        df = read_table(p, ren, select)
        if ids is not None:
            df = df[df[id_column].isin(set(ids))]
        for i in range(0, len(df), batch_size):
            yield df.iloc[i:i + batch_size]
        return
    d = ds.dataset(p, format="parquet")
    cols = None if select is None else [ren.get(c, c) for c in select if ren.get(c, c) in d.schema.names]
    flt = None
    if ids is not None:
        f = ren.get(id_column, id_column)
        flt = ds.field(f).isin(pa.array(list(ids)).cast(d.schema.field(f).type))
    for b in d.to_batches(columns=cols, filter=flt, batch_size=batch_size):
        if b.num_rows:
            yield b.to_pandas().rename(columns={v: k for k, v in ren.items()})


def register(role, kind):
    """Class decorator: make `kind` available as `data.<role>.kind` in the config."""
    def deco(cls):
        REGISTRY[role, kind] = cls
        cls.role = role
        return cls
    return deco


def source(cfg, role, **override):
    """The configured implementation of a data role (None if the config has no entry for an optional role), e.g.
    source(cfg, "returns").load("abnormal")."""
    for m in ("news", "entities", "returns"):   # registers the built-in implementations
        import_module(f"fincf.interfaces.{m}")
    if cfg["data"].get(role) is None:
        return None
    spec = {**cfg["data"][role], **override}
    kind = spec.pop("kind", "file")
    if (role, kind) in REGISTRY:
        cls = REGISTRY[role, kind]
    elif ":" in kind:
        mod, name = kind.split(":")
        cls = getattr(import_module(mod), name)
    else:
        raise ValueError(f"data.{role}: unknown kind {kind!r}; registered: "
                         f"{sorted(k for r, k in REGISTRY if r == role)}, or 'package.module:Class'")
    return cls(**spec)
