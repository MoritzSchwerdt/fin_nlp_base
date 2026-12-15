"""The data inputs: every configured source satisfies its interface's contract (run before a long experiment run; a
source whose files are absent is skipped), and the adapters map their formats correctly."""
import numpy as np
import pandas as pd
import pytest

from fincf.interfaces import REGISTRY, source
from fincf.interfaces.firms import CHARS


@pytest.mark.parametrize("role", ["corpus", "news", "firms", "characteristics", "returns", "factors", "countries"])
def test_configured_source_meets_contract(cfg, role):
    src = source(cfg, role)
    if not src.available():
        pytest.skip(f"data.{role}: input not present on this machine")
    if role == "returns":   # a few firms of the universe are enough
        firms = source(cfg, "firms")
        d = src.load(firms.load().permno.head(5).tolist() if firms.available() else None)
    else:
        d = src.load()
    assert len(d) > 0
    cols = set(d.columns) | {d.index.name}
    assert set(src.COLUMNS) <= cols, set(src.COLUMNS) - cols
    if role == "characteristics":
        assert d[CHARS].stack().between(0, 1).all()
    if role == "corpus":
        assert d.id.is_unique and not d.id.str.contains("#").any() or d.doc.ne(d.id).any()


def test_file_kind_renames_and_checks(cfg, tmp_path):
    f = tmp_path / "ret.csv"
    pd.DataFrame({"PERMNO": [1, 1, 2], "date": ["2020-01-02", "2020-01-03", "2020-01-02"], "RET_X": [0.01, -0.02, 0.0]}).to_csv(f, index=False)
    cfg["data"]["returns"] = {"kind": "file", "path": str(f), "columns": {"permno": "PERMNO", "ret_excess": "RET_X"}}
    d = source(cfg, "returns").load([1])
    assert list(d.columns) == ["permno", "date", "ret_excess"] and len(d) == 2 and d.ret_excess.sum() == pytest.approx(-0.01)
    cfg["data"]["returns"]["columns"] = {}
    with pytest.raises(ValueError, match="ret_excess"):
        source(cfg, "returns").load([1])


def test_mrn_adapter(cfg, tmp_path):
    """First English takes only, one row per tagged RIC, ticker from the RIC, UTC -> US-Eastern calendar day."""
    items = pd.DataFrame([
        dict(firstCreated="2020-03-02T22:30:00.000Z", headline="Apple to buy a startup", subjects=["R:AAPL.O", "N2:US"], language="en", takeSequence=1),
        dict(firstCreated="2020-03-02T22:31:00.000Z", headline="Apple to buy a startup - update", subjects=["R:AAPL.O"], language="en", takeSequence=2),
        dict(firstCreated="2020-03-03T01:00:00.000Z", headline="IBM and Microsoft sign pact", subjects=["R:IBM.N", "R:MSFT.O"], language="en", takeSequence=1),
        dict(firstCreated="2020-03-03T01:00:00.000Z", headline="Siemens wächst", subjects=["R:SIEGn.DE"], language="de", takeSequence=1)])
    f = tmp_path / "mrn.jsonl"
    items.to_json(f, orient="records", lines=True)
    cfg["data"]["news"] = {"kind": "mrn", "path": str(f)}
    d = source(cfg, "news").load()
    assert sorted(d.firm) == ["AAPL", "IBM", "MSFT"] and ("news", "mrn") in REGISTRY
    assert (d.date.dt.strftime("%Y-%m-%d") == ["2020-03-02", "2020-03-02", "2020-03-02"]).all()   # 01:00 UTC = 20:00 ET


def test_returns_raw_with_rf_delisting_and_percent(cfg, tmp_path):
    """Raw returns in percent with a risk-free rate and CRSP delisting returns become decimal excess returns."""
    f = tmp_path / "crsp.csv"
    pd.DataFrame({"PERMNO": [1, 1, 1], "DATE": ["2020-01-02", "2020-01-03", "2020-01-06"], "RET": ["1.0", "C", ""],
                  "DLRET": ["", "", "-30.0"], "RF": ["0.01", "0.01", "0.01"]}).to_csv(f, index=False)
    cfg["data"]["returns"] = {"kind": "file", "path": str(f), "unit": "percent",
                              "columns": {"permno": "PERMNO", "date": "DATE", "ret": "RET", "dlret": "DLRET", "rf": "RF"}}
    d = source(cfg, "returns").load([1], start="2020-01-01")
    assert d.ret_excess.round(6).tolist()[0] == 0.0099 and np.isnan(d.ret_excess.iloc[1])
    assert d.ret_excess.round(6).iloc[2] == -0.3001
