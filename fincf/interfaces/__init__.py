"""Every input of the study behind one small interface, so a port to other data replaces one class, not the study.

| role            | interface (module)            | one row per                | used by                     |
|-----------------|-------------------------------|----------------------------|-----------------------------|
| corpus          | Corpus (corpus.py)            | labelled text unit         | labeller, all experiments   |
| news            | News (news.py)                | dated, firm-tagged story   | returns; name surfaces      |
| firms           | Firms (firms.py)              | firm                       | matching universe           |
| characteristics | Characteristics (firms.py)    | firm x year (June ranks)   | matching, point-in-time     |
| countries       | Countries (firms.py)          | country                    | location swaps              |
| returns         | Returns (returns.py)          | firm x trading day         | returns; event timing       |
| factors         | Factors (returns.py)          | trading day                | returns (alphas)            |
| sentiment model | SentimentModel (models.py)    | config `models` entry      | all experiments             |
| text encoder    | Encoder (encoders.py)         | config encoder spec        | drift probes, returns       |

config.yaml `data:` names the implementation of each role: `kind` is a registered name (e.g. `fnspid`), `file` (a csv /
parquet / jsonl with the interface's columns, renamed by `columns`), or `package.module:Class` for your own class.
The other keys of the entry are passed to the class. Sentiment models and encoders have their own registries
(`models.kind`, `encoders.kind`); see their modules.
"""
from importlib import import_module

import pandas as pd

import fincf

REGISTRY = {}


class Table:
    """Base of the tabular interfaces. `COLUMNS` (required column -> meaning) is the contract. The base implementation
    (kind `file`) reads a csv / parquet / jsonl file or parquet folder at `path`, renames `columns` ({ours: yours}) and
    checks the contract; an implementation that builds the table another way overrides `load`."""
    role, COLUMNS = "", {}

    def __init__(self, path=None, columns=None):
        self.path, self.columns = (fincf.path(path) if path else None), dict(columns or {})

    def available(self):
        return self.path is not None and self.path.exists()

    def load(self):
        if self.path is None:
            raise ValueError(f"data.{self.role}: kind 'file' needs a `path`")
        return self.check(read_table(self.path, self.columns))

    def check(self, df):
        missing = [c for c in self.COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"data.{self.role} ({type(self).__name__}): missing columns "
                             + "; ".join(f"{c} ({self.COLUMNS[c]})" for c in missing) + ". Map yours with `columns`.")
        return df


def read_table(path, columns=None, **kw):
    """csv (all columns as strings), parquet (file or folder) or jsonl; `columns` {ours: yours} renamed to ours."""
    p = fincf.path(path)
    if p.suffix in (".jsonl", ".json"):
        df = pd.read_json(p, lines=p.suffix == ".jsonl", **kw)
    elif p.suffix == ".csv":
        df = pd.read_csv(p, dtype=str, keep_default_na=False, **kw)
    else:
        df = pd.read_parquet(p, **kw)
    return df.rename(columns={v: k for k, v in (columns or {}).items()})


def register(role, kind):
    """Class decorator: make `kind` available as `data.<role>.kind` in the config."""
    def deco(cls):
        REGISTRY[role, kind] = cls
        cls.role = role
        return cls
    return deco


def source(cfg, role, **override):
    """The configured implementation of a data role, e.g. source(cfg, "returns").load(permnos)."""
    for m in ("corpus", "firms", "news", "returns"):   # registers the built-in implementations
        import_module(f"fincf.interfaces.{m}")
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
