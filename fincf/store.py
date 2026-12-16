"""Stored results: a stage writes its output once, and later runs read it instead of recomputing, as long as it was
written for the same inputs and settings. The `key` of an output hashes the settings it depends on and the name and
size of each input file (interfaces.file_id), so copying the data to another machine keeps it valid, while a new
input file or a changed setting makes the stage compute again. A parquet file carries its key in its metadata, an npz
file as an array, a json file as a field. Writes go to a temporary file first: an interrupted run never leaves a
half-written output that looks complete.
"""
import hashlib
import json

import numpy as np
import pandas as pd


def key(*parts):
    return hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:12]


def fresh(path, k):
    """Whether `path` exists and was written for key `k`."""
    if not path.exists():
        return False
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq
        return (pq.read_schema(path).metadata or {}).get(b"fincf_key", b"").decode() == k
    if path.suffix == ".npz":
        with np.load(path) as z:
            return "key" in z.files and str(z["key"]) == k
    return json.loads(path.read_text()).get("key") == k


def write(df, path, k=""):
    import pyarrow as pa
    import pyarrow.parquet as pq
    path.parent.mkdir(parents=True, exist_ok=True)
    t = pa.Table.from_pandas(pd.DataFrame(df).reset_index(drop=True), preserve_index=False)
    t = t.replace_schema_metadata({**(t.schema.metadata or {}), b"fincf_key": k.encode()})
    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(t, tmp)
    tmp.replace(path)


class Writer:
    """A parquet file written in chunks (bounded memory): `with Writer(path, schema, key) as w: w.write(df)`. The
    file appears only when the block ends without an error."""

    def __init__(self, path, schema, k=""):
        import pyarrow.parquet as pq
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path, self.tmp, self.schema = path, path.with_name(path.name + ".tmp"), schema.with_metadata({b"fincf_key": k.encode()})
        self.w = pq.ParquetWriter(self.tmp, self.schema)

    def write(self, df):
        import pyarrow as pa
        self.w.write_table(pa.Table.from_pandas(df, schema=self.schema, preserve_index=False))

    def __enter__(self):
        return self

    def __exit__(self, error, *_):
        self.w.close()
        if error is None:
            self.tmp.replace(self.path)
        else:
            self.tmp.unlink(missing_ok=True)


def save_npz(path, k="", **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, key=np.array(k), **arrays)
    tmp.replace(path)


def save_json(path, obj, k=""):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps({**obj, "key": k}, indent=1, default=str))
    tmp.replace(path)


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else {}
