"""Journal-style tables: estimates with significance stars and t-statistics (or intervals) beneath, panels, notes;
written as LaTeX (booktabs) and as csv with the raw numbers.

    tables.save(out, "table3_information", {"Panel A: CAR[0,1]": dfA, "Panel B: CAR[2,5]": dfB}, caption, notes, raw)
"""
import numpy as np
import pandas as pd
from scipy.stats import norm


def stars(t):
    p = 2 * norm.sf(abs(t)) if t == t else 1
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""


def num(x, d=2):
    return "" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:,.{d}f}" if isinstance(x, (float, np.floating)) else str(x)


def coef(b, t, d=2):
    """'1.23***' over '(2.71)': a cell pair for an estimate and its t-statistic."""
    return (num(b, d) + stars(t), f"({num(t, 2)})" if t == t else "")


def interval(est, lo, hi, d=3):
    """'0.123**' over '[0.010, 0.240]': stars from the interval (** when it excludes 0)."""
    s = "**" if lo == lo and (lo > 0 or hi < 0) else ""
    return (num(est, d) + s, f"[{num(lo, d)}, {num(hi, d)}]" if lo == lo else "")


def stack(cells, columns=None):
    """{row label: {column: (top, bottom)}} -> a frame with the bottom lines (t-statistics) as extra unlabelled rows."""
    rows, idx = [], []
    for r, cols in cells.items():
        rows.append({c: v[0] if isinstance(v, tuple) else v for c, v in cols.items()})
        idx.append(r)
        if any(isinstance(v, tuple) and v[1] for v in cols.values()):
            rows.append({c: v[1] if isinstance(v, tuple) else "" for c, v in cols.items()})
            idx.append("")
    return pd.DataFrame(rows, index=idx, columns=columns).fillna("")


def latex(panels, caption="", label="", notes=""):
    """panels: a frame of strings, or {panel title: frame} with the same columns."""
    panels = panels if isinstance(panels, dict) else {"": panels}
    first = next(iter(panels.values()))
    esc = lambda s: str(s).replace("&", r"\&").replace("%", r"\%").replace("_", r"\_").replace("#", r"\#")
    n = first.shape[1]
    out = [r"\begin{table}[!htbp]\centering\small", rf"\caption{{{esc(caption)}}}" if caption else "", rf"\label{{{label}}}" if label else "",
           rf"\begin{{tabular}}{{l{'c' * n}}}", r"\toprule", " & ".join([""] + [esc(c) for c in first.columns]) + r" \\", r"\midrule"]
    for i, (title, df) in enumerate(panels.items()):
        if title:
            if i:
                out.append(r"\midrule")
            out.append(rf"\multicolumn{{{n + 1}}}{{l}}{{\textit{{{esc(title)}}}}} \\")
        for r, row in df.iterrows():
            out.append(" & ".join([esc(r)] + [esc(v) for v in row.values]) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    if notes:
        out.append(rf"\par\vspace{{2pt}}\begin{{minipage}}{{0.95\linewidth}}\footnotesize \textit{{Notes:}} {esc(notes)}\end{{minipage}}")
    out.append(r"\end{table}")
    return "\n".join(x for x in out if x)


def save(folder, name, panels, caption="", notes="", raw=None):
    """<folder>/<name>.tex (formatted panels) and <name>.csv (`raw`: the numbers behind it, else the panels)."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.tex").write_text(latex(panels, caption, f"tab:{name}", notes))
    if raw is None:
        raw = pd.concat(panels if isinstance(panels, dict) else {"": panels}, names=["panel", "row"])
    raw.to_csv(folder / f"{name}.csv")
    return panels
